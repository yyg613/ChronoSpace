"""场景版本保存编排：幂等、事务、身份关联、失败回滚与差异事件落库。"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from uuid import UUID, uuid4

from sqlalchemy.exc import IntegrityError

from chronospace.config.settings import Settings
from chronospace.domain.entity import Entity
from chronospace.domain.enums import (
    EventSource,
    MatchingMethod,
    MatchingStatus,
    ObservationSource,
    ViewType,
)
from chronospace.domain.event import ChangeEvent
from chronospace.domain.observation import Observation, ObservationAssociationHistory
from chronospace.domain.snapshot import Snapshot
from chronospace.domain.space import Space
from chronospace.errors import (
    ConflictError,
    DemoIsolationError,
    DuplicateSnapshotError,
    IdempotencyConflictError,
    NotFoundError,
    ObservationImportError,
)
from chronospace.matching.base import EntityMatcher
from chronospace.memory.diff_engine import DiffEngine
from chronospace.perception.schema import DetectedObject
from chronospace.storage.database import Database
from chronospace.storage.repositories import Repositories
from chronospace.utils.image_utils import (
    PreparedImage,
    prepare_image,
    save_prepared_image,
)
from chronospace.utils.logger import get_logger
from chronospace.utils.time import utc_now

_MAX_OBJECTS = 500
_SUBMISSION_USER = "system:baseline-v0.1"


@dataclass(frozen=True)
class SaveSnapshotResult:
    """保存结果；``created=False`` 表示相同提交被幂等保护而未重复创建。"""

    snapshot: Snapshot
    created: bool
    observations: tuple[Observation, ...]
    events: tuple[ChangeEvent, ...]
    unresolved_observations: tuple[Observation, ...]
    new_entity_ids: tuple[UUID, ...] = ()

    @property
    def unresolved_count(self) -> int:
        return len(self.unresolved_observations)

    @property
    def new_entity_count(self) -> int:
        return len(self.new_entity_ids)


class VersionManager:
    """管理不可变场景版本的创建。

    一次保存在单个数据库事务中完成：版本、观测、身份关联、关联历史、差异事件、
    证据与事件重算登记要么全部提交，要么全部回滚。图片写入失败或数据库失败时，
    本次写入的文件会被清理，不会留下不完整的场景版本。
    """

    def __init__(
        self,
        database: Database,
        settings: Settings,
        matcher: EntityMatcher,
        diff_engine: DiffEngine,
    ) -> None:
        self.database = database
        self.settings = settings
        self.matcher = matcher
        self.diff_engine = diff_engine
        self._logger = get_logger("version_manager")

    def save(
        self,
        *,
        space_id: UUID,
        image_bytes: bytes,
        filename: str,
        captured_at: datetime,
        description: str,
        objects: Sequence[DetectedObject],
        source: ObservationSource,
        view_type: ViewType = ViewType.FIXED,
        view_id: str = "desk-front",
        submission_token: str | None = None,
        is_demo_payload: bool = False,
    ) -> SaveSnapshotResult:
        """保存一个新场景版本。

        Args:
            space_id: 所属空间。
            image_bytes: 上传图片原始字节。
            filename: 原始文件名，仅用于扩展名校验。
            captured_at: 实际拍摄时间（带时区）。
            description: 版本描述。
            objects: 人工录入或导入的检测结果。
            source: 观测来源；演示数据域内统一记为 demo。
            view_type: 固定机位或自由视角。
            view_id: 固定机位标识；只有相同标识的两个固定机位版本比较位置。
            submission_token: 本次表单提交的幂等令牌；缺省时生成新的 UUID。
            is_demo_payload: 导入 JSON 是否明确声明 ``is_demo=true``。

        Returns:
            ``SaveSnapshotResult``。同一令牌且请求指纹相同时返回既有版本，
            ``created`` 为 False。

        Raises:
            DuplicateSnapshotError: 同一空间已保存内容完全相同的照片。
            IdempotencyConflictError: 同一令牌被用于不同请求。
            DemoIsolationError: 真实空间试图导入演示数据。
            ImageValidationError / ObservationImportError / ConflictError 等业务异常。
        """

        prepared = prepare_image(image_bytes, filename, self.settings.max_upload_mb)
        captured_utc = self._normalize_captured_at(captured_at)
        view_type_enum = self._normalize_view_type(view_type)
        description_text = self._normalize_description(description)
        view_id_text = self._normalize_view_id(view_id)
        if view_type_enum == ViewType.FIXED and not view_id_text:
            raise ConflictError("固定视角版本必须填写机位标识（例如 desk-front）。")
        token = self._normalize_token(submission_token)
        object_list = self._normalize_objects(objects)
        source_enum = source if isinstance(source, ObservationSource) else ObservationSource(source)

        written_path: Path | None = None
        try:
            with self.database.session_scope() as session:
                repos = Repositories(session)
                space = repos.spaces.get(space_id)
                if space is None:
                    raise NotFoundError("所选空间不存在，保存已取消。")

                # 数据域隔离：真实空间绝不接受演示数据；演示域内的所有观测统一记为演示来源。
                if space.is_demo:
                    effective_source = ObservationSource.DEMO
                else:
                    if is_demo_payload or source_enum == ObservationSource.DEMO:
                        raise DemoIsolationError(
                            "该观测被标记为演示数据（is_demo=true），只能保存到演示数据域；"
                            "真实空间未写入任何内容。"
                        )
                    effective_source = source_enum

                fingerprint = self._fingerprint(
                    space_id=space_id,
                    prepared=prepared,
                    captured_at=captured_utc,
                    description=description_text,
                    view_type=view_type_enum,
                    view_id=view_id_text,
                    objects=object_list,
                    source=effective_source,
                    is_demo_payload=is_demo_payload,
                )

                existing_by_token = repos.snapshots.get_by_token(token)
                if existing_by_token is not None:
                    if existing_by_token.submission_fingerprint == fingerprint:
                        self._logger.info(
                            "幂等重放：space=%s snapshot=%s version=v%s",
                            space_id,
                            existing_by_token.id,
                            existing_by_token.version_number,
                        )
                        return self._existing_result(repos, existing_by_token)
                    raise IdempotencyConflictError(
                        "该提交令牌已用于另一次不同的保存请求，本次保存被拒绝；请刷新表单后重试。"
                    )

                existing_by_image = repos.snapshots.get_by_image_sha256(space_id, prepared.sha256)
                if existing_by_image is not None:
                    raise DuplicateSnapshotError(
                        f"该照片已保存为该空间的版本 v{existing_by_image.version_number}，"
                        "未重复创建，也未改动任何历史记录。"
                    )

                now = utc_now()
                version_number = repos.snapshots.next_version_number(space_id)
                image_rel = f"{now:%Y/%m}/{uuid4().hex}.{prepared.extension}"
                snapshot = Snapshot(
                    id=uuid4(),
                    space_id=space_id,
                    version_number=version_number,
                    image_path=image_rel,
                    image_sha256=prepared.sha256,
                    captured_at=captured_utc,
                    created_at=now,
                    description=description_text,
                    view_type=view_type_enum,
                    view_id=view_id_text,
                    submission_token=token,
                    submission_fingerprint=fingerprint,
                )
                observations, new_entities, association_reasons = self._associate_observations(
                    space=space,
                    snapshot=snapshot,
                    objects=object_list,
                    source=effective_source,
                    existing_entities=repos.entities.list_by_space(space_id),
                    now=now,
                )

                repos.entities.add_many(new_entities)
                repos.snapshots.add(snapshot)
                # 显式分阶段 flush，保证外键父记录先于子记录写入：
                # 空间 → 实体/快照 → 观测 → 关联历史。
                session.flush()
                repos.observations.add_many(observations)
                session.flush()
                for observation, reason in self._history_entries(observations, association_reasons):
                    repos.associations.add(
                        ObservationAssociationHistory(
                            observation_id=observation.id,
                            previous_entity_id=None,
                            new_entity_id=observation.entity_id,
                            previous_status=MatchingStatus.PENDING,
                            new_status=observation.matching_status,
                            previous_method=MatchingMethod.NONE,
                            new_method=observation.matching_method,
                            previous_confidence=None,
                            new_confidence=observation.matching_confidence,
                            reason=reason,
                            actor=_SUBMISSION_USER,
                            created_at=now,
                        )
                    )

                written_path = save_prepared_image(
                    self.settings.image_dir, snapshot.image_path, prepared
                )
                session.flush()

                # 依据真实关联记录重算受影响实体的首次/最后观测时间。
                locked_entity_ids = {
                    observation.entity_id
                    for observation in observations
                    if observation.entity_id is not None
                }
                for entity_id in locked_entity_ids:
                    first_seen, last_seen = repos.observations.get_seen_bounds(entity_id)
                    repos.entities.update_seen(entity_id, first_seen, last_seen)

                previous_snapshot = repos.snapshots.get_latest_before_version(
                    space_id, version_number
                )
                diff_result = self.diff_engine.compare(
                    space_id,
                    previous_snapshot.id if previous_snapshot is not None else None,
                    snapshot.id,
                    repos,
                    persist=True,
                )
                session.flush()

                result = SaveSnapshotResult(
                    snapshot=snapshot,
                    created=True,
                    observations=tuple(observations),
                    events=tuple(diff_result.events),
                    unresolved_observations=tuple(
                        item for item in observations if item.entity_id is None
                    ),
                    new_entity_ids=tuple(entity.id for entity in new_entities),
                )
            written_path = None  # 事务已提交，文件属于已保存版本，不再清理。
            self._logger.info(
                "保存场景版本：space=%s snapshot=%s version=v%s observations=%s events=%s",
                space_id,
                result.snapshot.id,
                result.snapshot.version_number,
                len(result.observations),
                len(result.events),
            )
            return result
        except IntegrityError as exc:
            raise ConflictError(
                "保存时发生数据库唯一约束冲突，可能由重复提交或并发写入引起；"
                "未创建不完整版本，请刷新后重试。"
            ) from exc
        except Exception as exc:
            self._logger.warning(
                "保存场景版本失败并回滚：space=%s error=%s", space_id, type(exc).__name__
            )
            raise
        finally:
            if written_path is not None:
                written_path.unlink(missing_ok=True)

    @staticmethod
    def _normalize_captured_at(value: datetime) -> datetime:
        from chronospace.utils.time import to_utc

        return to_utc(value)

    @staticmethod
    def _normalize_view_type(value: ViewType | str) -> ViewType:
        if isinstance(value, ViewType):
            return value
        try:
            return ViewType(value)
        except ValueError as exc:
            raise ConflictError("拍摄视角类型无效，仅支持 fixed（固定机位）或 free（自由视角）。") from exc

    @staticmethod
    def _normalize_description(value: object) -> str:
        if value is None:
            return ""
        if not isinstance(value, str):
            raise ConflictError("版本描述必须为文本。")
        text = value.strip()
        if len(text) > 500:
            raise ConflictError("版本描述不能超过 500 个字符。")
        return text

    @staticmethod
    def _normalize_view_id(value: object) -> str:
        if value is None:
            return ""
        if not isinstance(value, str):
            raise ConflictError("机位标识必须为文本。")
        text = value.strip()
        if len(text) > 80:
            raise ConflictError("机位标识不能超过 80 个字符。")
        return text

    @staticmethod
    def _normalize_token(value: str | None) -> str:
        if value is None:
            return f"auto-{uuid4()}"
        if not isinstance(value, str):
            raise ConflictError("提交令牌必须为字符串。")
        token = value.strip()
        if not token or len(token) > 128:
            raise ConflictError("提交令牌无效：不能为空且不能超过 128 个字符。")
        return token

    @staticmethod
    def _normalize_objects(objects: Sequence[DetectedObject]) -> tuple[DetectedObject, ...]:
        if not isinstance(objects, (list, tuple)):
            raise ObservationImportError(["objects：必须为检测结果数组"])
        if not objects:
            raise ObservationImportError(["objects：至少需要 1 条物体观测"])
        if len(objects) > _MAX_OBJECTS:
            raise ObservationImportError([f"objects：单个版本最多导入 {_MAX_OBJECTS} 条观测"])
        for index, item in enumerate(objects):
            if not isinstance(item, DetectedObject):
                raise ObservationImportError([f"objects[{index}]：必须为通过校验的检测结果对象"])
        return tuple(objects)

    @staticmethod
    def _fingerprint(
        *,
        space_id: UUID,
        prepared: PreparedImage,
        captured_at: datetime,
        description: str,
        view_type: ViewType,
        view_id: str,
        objects: tuple[DetectedObject, ...],
        source: ObservationSource,
        is_demo_payload: bool,
    ) -> str:
        payload = {
            "space_id": str(space_id),
            "image_sha256": prepared.sha256,
            "captured_at": captured_at.isoformat(),
            "description": description,
            "view_type": view_type.value,
            "view_id": view_id,
            "source": source.value,
            "is_demo_payload": bool(is_demo_payload),
            "objects": [item.model_dump(mode="json") for item in objects],
        }
        canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _associate_observations(
        self,
        *,
        space: Space,
        snapshot: Snapshot,
        objects: tuple[DetectedObject, ...],
        source: ObservationSource,
        existing_entities: list[Entity],
        now: datetime,
    ) -> tuple[list[Observation], list[Entity], dict[UUID, str]]:
        """把匹配器的结论转换为持久化观测与新实体。

        匹配器对 UNMATCHED（无任何同名同类别候选且当前组唯一）的观测不会自行创建
        身份；编排层将其登记为新实体并标为 NEW_ENTITY。歧义观测保持未关联。
        """

        transient = [
            Observation(
                id=uuid4(),
                snapshot_id=snapshot.id,
                entity_id=None,
                label=item.label,
                category=item.category,
                attributes=dict(item.attributes),
                bounding_box=item.bounding_box,
                confidence=item.confidence,
                observed_at=snapshot.captured_at,
                source=source,
                matching_status=MatchingStatus.PENDING,
                matching_confidence=None,
                matching_method=MatchingMethod.NONE,
                created_at=now,
            )
            for item in objects
        ]
        match_result = self.matcher.match(existing_entities, transient)
        existing_map = {entity.id: entity for entity in existing_entities}
        new_entities: list[Entity] = []
        observations: list[Observation] = []
        association_reasons: dict[UUID, str] = {}
        for observation in transient:
            try:
                matched = match_result.for_observation(observation.id)
            except KeyError as exc:
                raise ConflictError("实体匹配器未返回完整的逐条匹配结果，保存已中止。") from exc

            if matched.status == MatchingStatus.UNMATCHED:
                new_entity = Entity(
                    id=uuid4(),
                    space_id=space.id,
                    name=observation.label,
                    category=observation.category,
                    attributes=dict(observation.attributes),
                    first_seen_at=observation.observed_at,
                    last_seen_at=observation.observed_at,
                    created_at=now,
                )
                new_entities.append(new_entity)
                existing_map[new_entity.id] = new_entity
                linked = observation.model_copy(
                    update={
                        "entity_id": new_entity.id,
                        "matching_status": MatchingStatus.NEW_ENTITY,
                        "matching_confidence": None,
                        "matching_method": MatchingMethod.BASELINE_NEW_ENTITY,
                        "matching_candidates": (),
                    }
                )
                association_reasons[observation.id] = (
                    f"{matched.reason} 已由基线流程登记为新的独立实体。"
                )
            elif matched.status == MatchingStatus.MATCHED:
                if matched.entity_id not in existing_map:
                    raise ConflictError("实体匹配器返回了不属于当前空间的实体，保存已中止。")
                linked = observation.model_copy(
                    update={
                        "entity_id": matched.entity_id,
                        "matching_status": MatchingStatus.MATCHED,
                        "matching_confidence": matched.confidence,
                        "matching_method": MatchingMethod.BASELINE_RULE,
                        "matching_candidates": (),
                    }
                )
                association_reasons[observation.id] = matched.reason or (
                    "基线唯一规则：历史与当前均只有一个同名同类别候选，按规则绑定。"
                )
            elif matched.status == MatchingStatus.AMBIGUOUS:
                linked = observation.model_copy(
                    update={
                        "entity_id": None,
                        "matching_status": MatchingStatus.AMBIGUOUS,
                        "matching_confidence": None,
                        "matching_method": MatchingMethod.NONE,
                        "matching_candidates": tuple(
                            candidate.entity_id for candidate in matched.candidates
                        ),
                    }
                )
                association_reasons[observation.id] = matched.reason or (
                    "基线无法确定唯一身份，未自动绑定。"
                )
            else:
                raise ConflictError(
                    "实体匹配器返回了不支持的状态；保存已中止，未创建不完整版本。"
                )
            observations.append(linked)
        return observations, new_entities, association_reasons

    @staticmethod
    def _history_entries(
        observations: Sequence[Observation],
        association_reasons: dict[UUID, str],
    ) -> list[tuple[Observation, str]]:
        """为每条初始关联记录保留匹配器给出的可追溯理由（最长 300 字符）。"""

        entries: list[tuple[Observation, str]] = []
        for observation in observations:
            reason = association_reasons.get(observation.id, "基线流程未提供额外理由。")
            entries.append((observation, reason[:300]))
        return entries

    def _existing_result(self, repos: Repositories, snapshot: Snapshot) -> SaveSnapshotResult:
        """构造幂等重放结果；不重新匹配、不写入、不改变任何历史。"""

        observations = tuple(repos.observations.list_by_snapshot(snapshot.id, snapshot.space_id))
        previous = repos.snapshots.get_latest_before_version(
            snapshot.space_id, snapshot.version_number
        )
        events = tuple(
            repos.events.list_active(
                snapshot.space_id,
                previous.id if previous is not None else None,
                snapshot.id,
            )
        )
        return SaveSnapshotResult(
            snapshot=snapshot,
            created=False,
            observations=observations,
            events=events,
            unresolved_observations=tuple(item for item in observations if item.entity_id is None),
            new_entity_ids=(),
        )
