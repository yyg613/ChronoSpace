"""观测导入、场景版本保存与人工身份关联用例。"""

from __future__ import annotations

from datetime import datetime
from uuid import UUID, uuid4

from chronospace.config.settings import Settings
from chronospace.domain.entity import Entity
from chronospace.domain.enums import (
    MatchingMethod,
    MatchingStatus,
    ObservationSource,
    ViewType,
)
from chronospace.domain.observation import Observation, ObservationAssociationHistory
from chronospace.domain.snapshot import Snapshot
from chronospace.errors import (
    ChronoSpaceError,
    InvalidAssociationError,
    NotFoundError,
    ObservationImportError,
)
from chronospace.memory.diff_engine import DiffEngine
from chronospace.memory.version_manager import SaveSnapshotResult, VersionManager
from chronospace.perception.schema import (
    DetectedObject,
    ObservationImportPayload,
    parse_observations_json,
)
from chronospace.storage.database import Database
from chronospace.storage.repositories import Repositories
from chronospace.utils.logger import get_logger
from chronospace.utils.time import utc_now

_ACTIONS = {"bind_existing", "create_new", "defer"}
_MAX_REASON_LENGTH = 300


class ObservationService:
    """场景观测的业务入口。

    - 保存：图片校验、幂等令牌、事务提交、基线与证据生成均在版本管理器内完成；
    - 人工关联：允许确认已有实体、创建新实体、改绑或暂缓；原始观测与旧推断
      永不覆盖，关联变更写入追加式历史，必要时重算已登记的版本对。
    """

    def __init__(
        self,
        database: Database,
        settings: Settings,
        version_manager: VersionManager,
        diff_engine: DiffEngine,
    ) -> None:
        self.database = database
        self.settings = settings
        self.version_manager = version_manager
        self.diff_engine = diff_engine
        self._logger = get_logger("observation_service")

    @staticmethod
    def parse_observations_json(raw: str | bytes) -> ObservationImportPayload:
        """严格解析观测 JSON；失败时抛出带中文逐项说明的 ``ObservationImportError``。"""

        return parse_observations_json(raw)

    def save_snapshot(
        self,
        *,
        space_id: UUID,
        image_bytes: bytes,
        filename: str,
        captured_at: datetime,
        description: str = "",
        objects: list[DetectedObject] | tuple[DetectedObject, ...],
        source: ObservationSource = ObservationSource.MANUAL,
        view_type: ViewType = ViewType.FIXED,
        view_id: str = "desk-front",
        submission_token: str | None = None,
        is_demo_payload: bool = False,
    ) -> SaveSnapshotResult:
        """保存一个场景版本；详细契约见 ``VersionManager.save``。"""

        return self.version_manager.save(
            space_id=space_id,
            image_bytes=image_bytes,
            filename=filename,
            captured_at=captured_at,
            description=description,
            objects=objects,
            source=source,
            view_type=view_type,
            view_id=view_id,
            submission_token=submission_token,
            is_demo_payload=is_demo_payload,
        )

    def save_from_json(
        self,
        *,
        space_id: UUID,
        raw_json: str | bytes,
        image_bytes: bytes,
        filename: str,
        captured_at: datetime,
        description: str = "",
        view_type: ViewType = ViewType.FIXED,
        view_id: str = "desk-front",
        submission_token: str | None = None,
    ) -> SaveSnapshotResult:
        """先严格校验观测 JSON，再保存版本。

        演示 JSON（``is_demo=true``）只能进入演示数据域；真实空间会在任何数据库
        写入前被拒绝，并收到中文错误说明。
        """

        payload = parse_observations_json(raw_json)
        source = ObservationSource.DEMO if payload.is_demo else ObservationSource.JSON_IMPORT
        return self.save_snapshot(
            space_id=space_id,
            image_bytes=image_bytes,
            filename=filename,
            captured_at=captured_at,
            description=description,
            objects=payload.objects,
            source=source,
            view_type=view_type,
            view_id=view_id,
            submission_token=submission_token,
            is_demo_payload=payload.is_demo,
        )

    def resolve_observation(
        self,
        space_id: UUID,
        observation_id: UUID,
        *,
        action: str,
        entity_id: UUID | None = None,
        reason: str | None = None,
    ) -> Observation:
        """人工确认、改绑、创建新实体或暂缓关联一条观测。

        Args:
            space_id: 当前空间；观测、目标实体都必须属于该空间。
            observation_id: 要处理的观测。
            action: ``bind_existing``（关联/改绑到已有实体）、``create_new``（创建新
                实体并关联）、``defer``（暂缓关联，仅限当前未关联的观测）。
            entity_id: ``bind_existing`` 时必填，目标实体 UUID。
            reason: 可选的变更说明，记入追加式关联历史，最长 300 字符。

        Returns:
            关联更新后的观测。原始标签、检测框、置信度、观测时间与来源保持不变。

        Raises:
            InvalidAssociationError: 操作不合法或缺少目标实体。
            NotFoundError: 空间、观测或目标实体不存在，或不属于当前空间。
        """

        if action not in _ACTIONS:
            raise InvalidAssociationError("不支持的关联操作，仅支持 bind_existing、create_new 或 defer。")
        custom_reason = ""
        if reason is not None:
            if not isinstance(reason, str):
                raise InvalidAssociationError("关联说明必须为文本。")
            custom_reason = reason.strip()
            if len(custom_reason) > _MAX_REASON_LENGTH:
                raise InvalidAssociationError(f"关联说明不能超过 {_MAX_REASON_LENGTH} 个字符。")

        with self.database.session_scope() as session:
            repos = Repositories(session)
            space = repos.spaces.get(space_id)
            if space is None:
                raise NotFoundError("空间不存在，无法处理观测关联。")
            observation = repos.observations.get(observation_id, space_id=space_id)
            if observation is None:
                raise NotFoundError("观测不存在，或不属于当前空间。")
            snapshot = repos.snapshots.get(observation.snapshot_id, space_id=space_id)
            if snapshot is None:
                raise NotFoundError("观测所属的场景版本不存在，无法处理关联。")

            observation_belongs_to_space = self._snapshot_belongs_to_space(
                repos, snapshot.id, space_id
            )
            if not observation_belongs_to_space:
                raise NotFoundError("观测不属于当前空间。")

            now = utc_now()
            new_entity: Entity | None = None
            target: Entity | None = None
            event_assignment_changed = False

            if action == "defer":
                if observation.entity_id is not None:
                    raise InvalidAssociationError(
                        "该观测已经关联实体，不能暂缓关联；如需更改身份，请改绑到其他实体或创建新实体。"
                    )
                if observation.matching_status == MatchingStatus.DEFERRED:
                    return observation
                updated = observation.model_copy(
                    update={
                        "matching_status": MatchingStatus.DEFERRED,
                        "matching_confidence": None,
                        "matching_method": MatchingMethod.NONE,
                    }
                )
                default_reason = "人工选择暂缓关联，保留未关联状态；未猜测物体身份。"
            elif action == "bind_existing":
                if entity_id is None:
                    raise InvalidAssociationError("请选择要关联或改绑到的已有实体。")
                target = repos.entities.get(entity_id, space_id=space_id)
                if target is None:
                    raise InvalidAssociationError("目标实体不存在，或不属于当前空间。")
                if (
                    observation.entity_id == target.id
                    and observation.matching_status == MatchingStatus.MANUAL_CONFIRMED
                ):
                    return observation
                updated = observation.model_copy(
                    update={
                        "entity_id": target.id,
                        "matching_status": MatchingStatus.MANUAL_CONFIRMED,
                        "matching_confidence": 1.0,
                        "matching_method": MatchingMethod.MANUAL,
                        "matching_candidates": (),
                    }
                )
                event_assignment_changed = observation.entity_id != target.id
                default_reason = "人工确认将该观测关联到已有实体；置信度 1.0 表示人工确认，不是算法概率。"
            else:  # create_new
                new_entity = Entity(
                    id=uuid4(),
                    space_id=space_id,
                    name=observation.label,
                    category=observation.category,
                    attributes=dict(observation.attributes),
                    first_seen_at=observation.observed_at,
                    last_seen_at=observation.observed_at,
                    created_at=now,
                )
                target = new_entity
                repos.entities.add(new_entity)
                updated = observation.model_copy(
                    update={
                        "entity_id": new_entity.id,
                        "matching_status": MatchingStatus.MANUAL_CONFIRMED,
                        "matching_confidence": 1.0,
                        "matching_method": MatchingMethod.MANUAL,
                        "matching_candidates": (),
                    }
                )
                event_assignment_changed = observation.entity_id != new_entity.id
                default_reason = "人工创建新的独立实体并关联该观测；不把新实体推断为任何历史实体。"

            history = ObservationAssociationHistory(
                id=uuid4(),
                observation_id=observation.id,
                previous_entity_id=observation.entity_id,
                new_entity_id=updated.entity_id,
                previous_status=observation.matching_status,
                new_status=updated.matching_status,
                previous_method=observation.matching_method,
                new_method=updated.matching_method,
                previous_confidence=observation.matching_confidence,
                new_confidence=updated.matching_confidence,
                reason=(custom_reason or default_reason)[: _MAX_REASON_LENGTH],
                actor="user",
                created_at=now,
            )
            repos.observations.update_association(updated)
            repos.associations.add(history)
            session.flush()

            affected_entity_ids: set[UUID] = set()
            if observation.entity_id is not None:
                affected_entity_ids.add(observation.entity_id)
            if updated.entity_id is not None:
                affected_entity_ids.add(updated.entity_id)
            for affected_id in affected_entity_ids:
                first_seen, last_seen = repos.observations.get_seen_bounds(affected_id)
                repos.entities.update_seen(affected_id, first_seen, last_seen)

            if event_assignment_changed:
                # 找到所有包含该快照、已经计算过的版本对；先保留旧事件为历史，
                # 再按新关联重新计算，避免把旧推断静默覆盖。
                pairs = repos.diff_runs.list_pairs_for_snapshot(space_id, snapshot.id)
                for previous_id, current_id in pairs:
                    repos.events.supersede_active_for_pair(
                        space_id, previous_id, current_id, now
                    )
                session.flush()
                for previous_id, current_id in pairs:
                    self.diff_engine.compare(
                        space_id, previous_id, current_id, repos, persist=True
                    )
                session.flush()
                self._logger.info(
                    "人工关联变更：space=%s observation=%s action=%s recomputed_pairs=%s",
                    space_id,
                    observation_id,
                    action,
                    len(pairs),
                )
            return updated

    @staticmethod
    def _snapshot_belongs_to_space(
        repos: Repositories, snapshot_id: UUID, space_id: UUID
    ) -> bool:
        snapshot = repos.snapshots.get(snapshot_id, space_id=space_id)
        return snapshot is not None
