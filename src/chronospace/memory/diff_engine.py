"""可解释的基线变化检测与版本差异计算。

位置判断严格限定在同一固定机位、相同机位标识的两个版本之间，并且只使用归一化
检测框中心点的二维欧氏距离。它不是三维位移，也不是物体真实世界坐标。
"""

from __future__ import annotations

import math
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from uuid import UUID, uuid4

from chronospace.domain.entity import Entity
from chronospace.domain.enums import (
    ChangeEventType,
    EventSource,
    MatchingStatus,
    ViewType,
)
from chronospace.domain.event import ChangeEvent
from chronospace.domain.evidence import Evidence
from chronospace.domain.observation import Observation, bounding_box_center
from chronospace.domain.snapshot import Snapshot
from chronospace.errors import ConflictError, NotFoundError
from chronospace.memory.base import ChangeDetector, DiffContext
from chronospace.storage.repositories import Repositories
from chronospace.utils.time import utc_now

BASELINE_DIFF_VERSION = "baseline-fixed-view-center-v0.1"
_EVENT_ORDER = {event_type: index for index, event_type in enumerate(ChangeEventType)}


def _normalize_view_id(value: str) -> str:
    return unicodedata.normalize("NFKC", value).strip().casefold()


def _view_comparability(previous: Snapshot, current: Snapshot) -> tuple[bool, str]:
    """判断两个版本是否可做位置变化比较，并返回中文原因。"""

    if previous.view_type != ViewType.FIXED:
        return False, "历史版本不是固定机位，无法与当前版本直接比较画面位置"
    if current.view_type != ViewType.FIXED:
        return False, "当前版本不是固定机位，无法可靠判断画面位置变化"
    if _normalize_view_id(previous.view_id) != _normalize_view_id(current.view_id):
        return (
            False,
            f"两个版本的固定机位标识不同（{previous.view_id} ≠ {current.view_id}）",
        )
    return True, "两个版本均为固定机位且机位标识一致"


def _representative(observations: list[Observation]) -> Observation:
    """同一实体在一个版本中出现多条观测时，选择置信度最高且 ID 稳定的一条。

    仅用于展示证据与计算位置；若同一版本同一实体存在多条观测，位置判定会返回
    UNCERTAIN，而不会静默选择其中一条作为唯一位置。
    """

    return sorted(observations, key=lambda item: (-item.confidence, str(item.id)))[0]


class BaselineChangeDetector(ChangeDetector):
    """V0.1 基线变化检测器。

    所有判断均为简单、可解释的规则基线，不是原创算法，也不使用生成式模型。
    """

    algorithm_version = BASELINE_DIFF_VERSION

    def __init__(self, movement_threshold: float = 0.05) -> None:
        if isinstance(movement_threshold, bool) or not isinstance(movement_threshold, (int, float)):
            raise ValueError("移动阈值必须为数值")
        numeric = float(movement_threshold)
        if not math.isfinite(numeric) or numeric < 0.0 or numeric > math.sqrt(2.0):
            raise ValueError("移动阈值必须为 0 到 √2 之间的有限数值（归一化图像坐标）")
        self.movement_threshold = numeric

    def detect(self, context: DiffContext) -> list[ChangeEvent]:
        """基于两版本观测与历史记录计算基线变化事件。

        规则摘要：
        - 当前版本有、此前从未记录 → FIRST_OBSERVED（不代表“刚刚出现”）；
        - 上一对比版本有、当前版本有且视角可比 → 比较归一化中心点距离：
          大于阈值 MOVED，否则 UNCHANGED；视角不可比或多条观测冲突 → UNCERTAIN；
        - 上一对比版本有、当前版本无 → NOT_OBSERVED（不代表“不存在/被移除”）；
        - 上一对比版本无、当前版本有，但更早版本曾记录 → REAPPEARED；
        - 尚未关联实体的观测不参与实体级事件，由上层作为待处理观测单独提示。
        """

        previous_snapshot = context.previous_snapshot
        current_snapshot = context.current_snapshot
        if previous_snapshot is not None:
            if previous_snapshot.space_id != context.space.id or current_snapshot.space_id != context.space.id:
                raise ValueError("DiffContext 中包含不属于当前空间的快照")
            if previous_snapshot.version_number >= current_snapshot.version_number:
                raise ValueError("变化检测要求历史版本号小于当前版本号")
        elif context.current_snapshot.space_id != context.space.id:
            raise ValueError("DiffContext 中包含不属于当前空间的快照")

        entity_map = {entity.id: entity for entity in context.entities}
        previous_by_entity = self._group_linked(context.previous_observations)
        current_by_entity = self._group_linked(context.current_observations)
        prior_by_entity = self._group_linked(context.prior_observations)

        event_records: list[tuple[ChangeEvent, str, str]] = []
        # 已知实体包括：上一对比版本、当前版本与更早历史中出现过的实体。
        # 只有把更早历史中的实体也纳入，才能在每个后续版本持续给出“本次未观测”
        # 的记录，而不是在连续未观测后静默消失。
        entity_ids = sorted(
            set(previous_by_entity) | set(current_by_entity) | set(prior_by_entity),
            key=lambda item: str(item),
        )
        for entity_id in entity_ids:
            previous_list = previous_by_entity.get(entity_id, [])
            current_list = current_by_entity.get(entity_id, [])
            label = self._entity_label(entity_id, entity_map, previous_list, current_list)
            entity_name = label.casefold()

            if current_list and not previous_list:
                current_rep = _representative(current_list)
                prior_list = prior_by_entity.get(entity_id, [])
                if prior_list:
                    # 更早版本曾出现，而紧邻的对比版本没有出现 → 再次观测。
                    latest_prior = sorted(
                        prior_list, key=lambda item: (item.observed_at, str(item.id))
                    )[-1]
                    details = {
                        "rule": "reappeared_with_prior_evidence",
                        "current_observation_id": str(current_rep.id),
                        "prior_observation_id": str(latest_prior.id),
                        "current_observation_count": len(current_list),
                        "note": "此前有观测记录，但上一对比版本未记录到该实体；不推断期间状态。",
                    }
                    description = (
                        f"“{label}”在本次版本中再次被记录。它未出现在上一对比版本，"
                        "但更早版本有观测记录；这不代表它期间的位置或状态。"
                    )
                    event = self._make_event(
                        context=context,
                        entity_id=entity_id,
                        event_type=ChangeEventType.REAPPEARED,
                        confidence=current_rep.confidence,
                        description=description,
                        details=details,
                    )
                    event_records.append((event, entity_name, str(entity_id)))
                else:
                    details = {
                        "rule": "first_recorded_not_just_appeared",
                        "current_observation_id": str(current_rep.id),
                        "current_observation_count": len(current_list),
                        "not_just_appeared": True,
                    }
                    description = (
                        f"首次在记录中观测到“{label}”。这只表示它首次进入已保存的观测记录，"
                        "不代表物体刚刚出现。"
                    )
                    event = self._make_event(
                        context=context,
                        entity_id=entity_id,
                        event_type=ChangeEventType.FIRST_OBSERVED,
                        confidence=current_rep.confidence,
                        description=description,
                        details=details,
                    )
                    event_records.append((event, entity_name, str(entity_id)))
                continue

            if previous_list and not current_list:
                previous_rep = _representative(previous_list)
                details = {
                    "rule": "not_observed_not_removed",
                    "previous_observation_id": str(previous_rep.id),
                    "absence_is_not_removal": True,
                    "current_observation_count": 0,
                }
                description = (
                    f"本次版本未记录到“{label}”的观测。未观测不等于不存在，"
                    "也不能据此判定物体已被移除；证据为上一次已记录的观测。"
                )
                event = self._make_event(
                    context=context,
                    entity_id=entity_id,
                    event_type=ChangeEventType.NOT_OBSERVED,
                    confidence=1.0,
                    description=description,
                    details=details,
                )
                event_records.append((event, entity_name, str(entity_id)))
                continue

            if not previous_list and not current_list:
                # 上一对比版本与当前版本都没有记录，但更早版本曾经观测到：
                # 当前版本仍然是一条“本次未观测”的记录，证据指向最近一次历史观测。
                prior_list = prior_by_entity.get(entity_id, [])
                latest_prior = sorted(
                    prior_list, key=lambda item: (item.observed_at, str(item.id))
                )[-1]
                details = {
                    "rule": "not_observed_not_removed",
                    "prior_observation_id": str(latest_prior.id),
                    "absence_is_not_removal": True,
                    "current_observation_count": 0,
                    "also_absent_in_previous_snapshot": True,
                }
                description = (
                    f"本次版本未记录到“{label}”的观测，上一对比版本也未记录到它；"
                    "更早版本曾有观测记录。未观测不等于不存在，也不能据此判定物体已被移除。"
                )
                event = self._make_event(
                    context=context,
                    entity_id=entity_id,
                    event_type=ChangeEventType.NOT_OBSERVED,
                    confidence=1.0,
                    description=description,
                    details=details,
                )
                event_records.append((event, entity_name, str(entity_id)))
                continue

            # 两个版本都观测到该实体：尝试做固定视角位置比较。
            previous_rep = _representative(previous_list)
            current_rep = _representative(current_list)
            previous_center = bounding_box_center(previous_rep.bounding_box)
            current_center = bounding_box_center(current_rep.bounding_box)
            distance = math.dist(previous_center, current_center)
            base_details = {
                "rule": "fixed_view_normalized_center_distance",
                "previous_observation_id": str(previous_rep.id),
                "current_observation_id": str(current_rep.id),
                "previous_center": [round(previous_center[0], 8), round(previous_center[1], 8)],
                "current_center": [round(current_center[0], 8), round(current_center[1], 8)],
                "distance": round(distance, 8),
                "threshold": self.movement_threshold,
                "coordinate_space": "normalized_image_2d",
                "is_3d_displacement": False,
            }

            if len(previous_list) > 1 or len(current_list) > 1:
                details = {
                    **base_details,
                    "rule": "uncertain_multiple_associations",
                    "reason_code": "MULTIPLE_OBSERVATIONS_PER_ENTITY",
                    "reason": (
                        "同一实体在历史或当前版本中存在多条已关联观测，"
                        "无法唯一确定用于比较的位置"
                    ),
                    "previous_observation_count": len(previous_list),
                    "current_observation_count": len(current_list),
                }
                description = (
                    f"“{label}”所在版本存在多条已关联观测，无法唯一确定比较位置，"
                    "因此位置变化状态标记为不确定；这不代表物体未移动。"
                )
                event = self._make_event(
                    context=context,
                    entity_id=entity_id,
                    event_type=ChangeEventType.UNCERTAIN,
                    confidence=min(previous_rep.confidence, current_rep.confidence),
                    description=description,
                    details=details,
                )
                event_records.append((event, entity_name, str(entity_id)))
                continue

            comparable, view_reason = _view_comparability(previous_snapshot, current_snapshot)
            if not comparable:
                details = {
                    **base_details,
                    "rule": "uncertain_view_not_comparable",
                    "reason_code": "VIEW_NOT_COMPARABLE",
                    "reason": view_reason,
                }
                description = (
                    f"无法可靠判断“{label}”的位置变化：{view_reason}。"
                    "因此状态标记为不确定；这不代表物体未移动。"
                )
                event = self._make_event(
                    context=context,
                    entity_id=entity_id,
                    event_type=ChangeEventType.UNCERTAIN,
                    confidence=min(previous_rep.confidence, current_rep.confidence),
                    description=description,
                    details=details,
                )
                event_records.append((event, entity_name, str(entity_id)))
                continue

            if distance > self.movement_threshold:
                event_type = ChangeEventType.MOVED
                description = (
                    f"“{label}”在同一固定机位下的归一化检测框中心点位移为 {distance:.4f}，"
                    f"超过阈值 {self.movement_threshold:.4f}。这仅表示画面位置发生变化，"
                    "不是现实世界三维位移。"
                )
            else:
                event_type = ChangeEventType.UNCHANGED
                description = (
                    f"“{label}”在同一固定机位下的归一化检测框中心点位移为 {distance:.4f}，"
                    f"未超过阈值 {self.movement_threshold:.4f}；仅表示未检测到明显画面位置变化。"
                )
            event = self._make_event(
                context=context,
                entity_id=entity_id,
                event_type=event_type,
                confidence=min(previous_rep.confidence, current_rep.confidence),
                description=description,
                details=base_details,
            )
            event_records.append((event, entity_name, str(entity_id)))

        event_records.sort(key=lambda item: (_EVENT_ORDER[item[0].event_type], item[1], item[2]))
        return [item[0] for item in event_records]

    @staticmethod
    def _group_linked(observations: tuple[Observation, ...] | list[Observation]) -> dict[UUID, list[Observation]]:
        grouped: dict[UUID, list[Observation]] = defaultdict(list)
        for observation in observations:
            if observation.entity_id is not None:
                grouped[observation.entity_id].append(observation)
        return grouped

    @staticmethod
    def _entity_label(
        entity_id: UUID,
        entities: dict[UUID, Entity],
        previous_list: list[Observation],
        current_list: list[Observation],
    ) -> str:
        if entity_id in entities:
            return entities[entity_id].name
        if current_list:
            return _representative(current_list).label
        if previous_list:
            return _representative(previous_list).label
        return "未知实体"

    def _make_event(
        self,
        *,
        context: DiffContext,
        entity_id: UUID,
        event_type: ChangeEventType,
        confidence: float,
        description: str,
        details: dict[str, object],
    ) -> ChangeEvent:
        return ChangeEvent(
            id=uuid4(),
            space_id=context.space.id,
            entity_id=entity_id,
            previous_snapshot_id=(
                context.previous_snapshot.id if context.previous_snapshot is not None else None
            ),
            current_snapshot_id=context.current_snapshot.id,
            event_type=event_type,
            confidence=confidence,
            description=description,
            created_at=utc_now(),
            source=EventSource.RULE_BASELINE,
            algorithm_version=self.algorithm_version,
            details=dict(details),
            is_active=True,
            superseded_at=None,
        )


@dataclass
class DiffResult:
    """一次版本比较的结果与关联证据。

    ``unresolved_*`` 是尚未关联实体的观测：它们保留原始记录，但不参与实体级
    变化事件，界面必须明确提示，避免被误读为“不存在”。
    """

    events: tuple[ChangeEvent, ...] = ()
    unresolved_previous_observations: tuple[Observation, ...] = ()
    unresolved_current_observations: tuple[Observation, ...] = ()
    evidence_by_event: dict[UUID, tuple[Evidence, ...]] = field(default_factory=dict)
    reused_existing: bool = False

    def evidence_for(self, event_id: UUID) -> tuple[Evidence, ...]:
        return self.evidence_by_event.get(event_id, ())


class DiffEngine:
    """加载上下文、调用可替换 ``ChangeDetector``、持久化事件与证据。"""

    def __init__(self, change_detector: ChangeDetector) -> None:
        self.change_detector = change_detector

    def compare(
        self,
        space_id: UUID,
        previous_snapshot_id: UUID | None,
        current_snapshot_id: UUID,
        repos: Repositories,
        *,
        persist: bool = True,
    ) -> DiffResult:
        """比较两个版本。

        Args:
            space_id: 所属空间；两个版本都必须属于该空间。
            previous_snapshot_id: 历史版本；None 表示首次登记（仅由保存首个版本时使用）。
            current_snapshot_id: 当前版本。
            repos: 当前事务内的仓储集合。
            persist: 为 True 时复用/写入活动事件、证据与版本对登记；为 False 时只计算。

        Returns:
            ``DiffResult``，包含活动事件、未关联观测与逐事件证据。
        """

        space = repos.spaces.get(space_id)
        if space is None:
            raise NotFoundError("空间不存在，无法比较版本。")
        current = repos.snapshots.get(current_snapshot_id, space_id=space_id)
        if current is None:
            raise NotFoundError("当前版本不存在或不属于当前空间。")
        previous: Snapshot | None = None
        if previous_snapshot_id is not None:
            previous = repos.snapshots.get(previous_snapshot_id, space_id=space_id)
            if previous is None:
                raise NotFoundError("历史版本不存在或不属于当前空间。")
            if previous.id == current.id:
                raise ConflictError("不能将同一版本与自身比较，请选择两个不同版本。")
            if previous.version_number >= current.version_number:
                raise ConflictError("历史版本的版本号必须小于当前版本，请调整比较方向。")

        previous_observations = (
            tuple(repos.observations.list_by_snapshot(previous.id, space_id=space_id))
            if previous is not None
            else ()
        )
        current_observations = tuple(
            repos.observations.list_by_snapshot(current.id, space_id=space_id)
        )

        if persist:
            existing = repos.events.list_active(space_id, previous_snapshot_id, current_snapshot_id)
            if existing:
                event_ids = [event.id for event in existing]
                evidence_map = repos.evidence.list_by_events(event_ids)
                return DiffResult(
                    events=tuple(existing),
                    unresolved_previous_observations=tuple(
                        item for item in previous_observations if item.entity_id is None
                    ),
                    unresolved_current_observations=tuple(
                        item for item in current_observations if item.entity_id is None
                    ),
                    evidence_by_event={
                        event_id: tuple(evidence_map.get(event_id, [])) for event_id in event_ids
                    },
                    reused_existing=True,
                )

        excluded_snapshot_ids = {current.id}
        if previous is not None:
            excluded_snapshot_ids.add(previous.id)
        prior_observations = tuple(
            repos.observations.list_prior_linked(
                space_id,
                before_version=current.version_number,
                exclude_snapshot_ids=excluded_snapshot_ids,
            )
        )
        context = DiffContext(
            space=space,
            previous_snapshot=previous,
            current_snapshot=current,
            entities=tuple(repos.entities.list_by_space(space_id)),
            previous_observations=previous_observations,
            current_observations=current_observations,
            prior_observations=prior_observations,
        )
        events = tuple(self.change_detector.detect(context))
        evidence_by_event = self._build_evidence(
            events=events,
            previous_observations=previous_observations,
            current_observations=current_observations,
            prior_observations=prior_observations,
            repos=repos,
            space_id=space_id,
        )

        if persist:
            if events:
                repos.events.add_many(events)
                all_evidence = [
                    evidence
                    for event in events
                    for evidence in evidence_by_event.get(event.id, ())
                ]
                repos.evidence.add_many(all_evidence)
            repos.diff_runs.record(
                space_id,
                previous_snapshot_id,
                current_snapshot_id,
                computed_at=utc_now(),
                algorithm_version=getattr(
                    self.change_detector, "algorithm_version", "custom-change-detector"
                ),
            )
            repos.session.flush()

        return DiffResult(
            events=events,
            unresolved_previous_observations=tuple(
                item for item in previous_observations if item.entity_id is None
            ),
            unresolved_current_observations=tuple(
                item for item in current_observations if item.entity_id is None
            ),
            evidence_by_event=evidence_by_event,
            reused_existing=False,
        )

    @staticmethod
    def _build_evidence(
        *,
        events: tuple[ChangeEvent, ...],
        previous_observations: tuple[Observation, ...],
        current_observations: tuple[Observation, ...],
        prior_observations: tuple[Observation, ...],
        repos: Repositories,
        space_id: UUID,
    ) -> dict[UUID, tuple[Evidence, ...]]:
        """根据事件 details 中记录的原始观测 ID 建立不可变证据关联。"""

        references: dict[UUID, Observation] = {}
        for observation in (*previous_observations, *current_observations, *prior_observations):
            references[observation.id] = observation
        # 证据展示顺序：历史版本 → 更早的最近观测 → 本次版本。
        details_roles = (
            ("previous", "previous_observation_id"),
            ("last_observed", "prior_observation_id"),
            ("current", "current_observation_id"),
        )
        snapshot_cache: dict[UUID, Snapshot] = {}
        result: dict[UUID, tuple[Evidence, ...]] = {}
        for event in events:
            evidence_items: list[Evidence] = []
            for role, detail_key in details_roles:
                raw_id = event.details.get(detail_key)
                if not raw_id:
                    continue
                try:
                    observation_id = UUID(str(raw_id))
                except ValueError as exc:
                    raise ConflictError("变化事件中的证据引用格式无效，无法建立证据关联。") from exc
                observation = references.get(observation_id)
                if observation is None:
                    raise ConflictError("变化事件引用了不存在的原始观测，无法建立证据关联。")
                snapshot = snapshot_cache.get(observation.snapshot_id)
                if snapshot is None:
                    snapshot = repos.snapshots.get(observation.snapshot_id, space_id=space_id)
                    if snapshot is None:
                        raise ConflictError("证据观测所属的快照不存在，无法建立证据关联。")
                    snapshot_cache[snapshot.id] = snapshot
                evidence_items.append(
                    Evidence(
                        id=uuid4(),
                        change_event_id=event.id,
                        snapshot_id=observation.snapshot_id,
                        observation_id=observation.id,
                        image_path=snapshot.image_path,
                        bounding_box=observation.bounding_box,
                        role=role,
                        created_at=event.created_at,
                    )
                )
            result[event.id] = tuple(evidence_items)
        return result
