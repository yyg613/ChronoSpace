"""仓储层：把领域对象映射到 SQLAlchemy ORM，并封装空间范围查询。

仓储不负责提交事务，事务边界由服务层的 ``Database.session_scope`` 管理。
所有按空间查询的方法都显式接收 ``space_id``，避免跨空间读取。
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from chronospace.domain.entity import Entity
from chronospace.domain.event import ChangeEvent
from chronospace.domain.evidence import Evidence
from chronospace.domain.observation import Observation, ObservationAssociationHistory
from chronospace.domain.snapshot import Snapshot
from chronospace.domain.space import Space
from chronospace.errors import NotFoundError
from chronospace.storage.models import (
    AssociationHistoryRow,
    ChangeEventRow,
    DiffRunRow,
    EntityRow,
    EvidenceRow,
    ObservationRow,
    SnapshotRow,
    SpaceRow,
)


class SpaceRepository:
    """空间仓储。"""

    def __init__(self, session: Session) -> None:
        self.session = session

    def add(self, space: Space) -> None:
        self.session.add(
            SpaceRow(
                id=str(space.id),
                name=space.name,
                description=space.description,
                is_demo=space.is_demo,
                created_at=space.created_at,
                updated_at=space.updated_at,
            )
        )

    def get(self, space_id: UUID) -> Space | None:
        row = self.session.get(SpaceRow, str(space_id))
        return Space.model_validate(row) if row is not None else None

    def get_by_name(self, name: str) -> Space | None:
        row = self.session.scalar(select(SpaceRow).where(SpaceRow.name == name.strip()))
        return Space.model_validate(row) if row is not None else None

    def list(self) -> list[Space]:
        rows = self.session.scalars(
            select(SpaceRow).order_by(SpaceRow.created_at.asc(), SpaceRow.id.asc())
        ).all()
        return [Space.model_validate(row) for row in rows]

    def update_metadata(self, space: Space) -> None:
        """只允许更新名称、描述与更新时间；空间标识与创建时间不可变。"""

        row = self.session.get(SpaceRow, str(space.id))
        if row is None:
            raise NotFoundError("要更新的空间不存在。")
        row.name = space.name
        row.description = space.description
        row.updated_at = space.updated_at


class EntityRepository:
    """实体仓储。所有读取都可限定空间，且不存在按名称唯一的约束。"""

    def __init__(self, session: Session) -> None:
        self.session = session

    def add(self, entity: Entity) -> None:
        self.session.add(
            EntityRow(
                id=str(entity.id),
                space_id=str(entity.space_id),
                name=entity.name,
                category=entity.category,
                attributes=dict(entity.attributes),
                first_seen_at=entity.first_seen_at,
                last_seen_at=entity.last_seen_at,
                created_at=entity.created_at,
            )
        )

    def add_many(self, entities: list[Entity] | tuple[Entity, ...]) -> None:
        for entity in entities:
            self.add(entity)

    def get(self, entity_id: UUID, space_id: UUID | None = None) -> Entity | None:
        query = select(EntityRow).where(EntityRow.id == str(entity_id))
        if space_id is not None:
            query = query.where(EntityRow.space_id == str(space_id))
        row = self.session.scalar(query)
        return Entity.model_validate(row) if row is not None else None

    def list_by_space(self, space_id: UUID) -> list[Entity]:
        rows = self.session.scalars(
            select(EntityRow)
            .where(EntityRow.space_id == str(space_id))
            .order_by(EntityRow.created_at.asc(), EntityRow.id.asc())
        ).all()
        return [Entity.model_validate(row) for row in rows]

    def update_seen(
        self,
        entity_id: UUID,
        first_seen_at: datetime | None,
        last_seen_at: datetime | None,
    ) -> None:
        """依据当前已关联观测重算首次/最后观测时间，不修改身份或名称。"""

        row = self.session.get(EntityRow, str(entity_id))
        if row is None:
            raise NotFoundError("要更新观测时间的实体不存在。")
        row.first_seen_at = first_seen_at
        row.last_seen_at = last_seen_at


class SnapshotRepository:
    """场景版本仓储。没有更新或删除方法，历史版本只能追加。"""

    def __init__(self, session: Session) -> None:
        self.session = session

    def add(self, snapshot: Snapshot) -> None:
        self.session.add(
            SnapshotRow(
                id=str(snapshot.id),
                space_id=str(snapshot.space_id),
                version_number=snapshot.version_number,
                image_path=snapshot.image_path,
                image_sha256=snapshot.image_sha256,
                captured_at=snapshot.captured_at,
                created_at=snapshot.created_at,
                description=snapshot.description,
                view_type=snapshot.view_type.value,
                view_id=snapshot.view_id,
                submission_token=snapshot.submission_token,
                submission_fingerprint=snapshot.submission_fingerprint,
            )
        )

    def get(self, snapshot_id: UUID, space_id: UUID | None = None) -> Snapshot | None:
        query = select(SnapshotRow).where(SnapshotRow.id == str(snapshot_id))
        if space_id is not None:
            query = query.where(SnapshotRow.space_id == str(space_id))
        row = self.session.scalar(query)
        return Snapshot.model_validate(row) if row is not None else None

    def list_by_space(self, space_id: UUID) -> list[Snapshot]:
        rows = self.session.scalars(
            select(SnapshotRow)
            .where(SnapshotRow.space_id == str(space_id))
            .order_by(SnapshotRow.version_number.asc(), SnapshotRow.id.asc())
        ).all()
        return [Snapshot.model_validate(row) for row in rows]

    def count_by_space(self, space_id: UUID) -> int:
        return int(
            self.session.scalar(
                select(func.count()).select_from(SnapshotRow).where(
                    SnapshotRow.space_id == str(space_id)
                )
            )
            or 0
        )

    def next_version_number(self, space_id: UUID) -> int:
        maximum = self.session.scalar(
            select(func.max(SnapshotRow.version_number)).where(
                SnapshotRow.space_id == str(space_id)
            )
        )
        return int(maximum or 0) + 1

    def get_latest_by_version(self, space_id: UUID) -> Snapshot | None:
        row = self.session.scalar(
            select(SnapshotRow)
            .where(SnapshotRow.space_id == str(space_id))
            .order_by(SnapshotRow.version_number.desc())
            .limit(1)
        )
        return Snapshot.model_validate(row) if row is not None else None

    def get_latest_before_version(self, space_id: UUID, version_number: int) -> Snapshot | None:
        row = self.session.scalar(
            select(SnapshotRow)
            .where(
                SnapshotRow.space_id == str(space_id),
                SnapshotRow.version_number < version_number,
            )
            .order_by(SnapshotRow.version_number.desc())
            .limit(1)
        )
        return Snapshot.model_validate(row) if row is not None else None

    def get_by_token(self, submission_token: str) -> Snapshot | None:
        row = self.session.scalar(
            select(SnapshotRow).where(SnapshotRow.submission_token == submission_token)
        )
        return Snapshot.model_validate(row) if row is not None else None

    def get_by_image_sha256(self, space_id: UUID, image_sha256: str) -> Snapshot | None:
        row = self.session.scalar(
            select(SnapshotRow).where(
                SnapshotRow.space_id == str(space_id),
                SnapshotRow.image_sha256 == image_sha256,
            )
        )
        return Snapshot.model_validate(row) if row is not None else None


class ObservationRepository:
    """观测仓储。``update_association`` 是唯一更新入口，且只改关联字段。"""

    def __init__(self, session: Session) -> None:
        self.session = session

    def add(self, observation: Observation) -> None:
        self.session.add(
            ObservationRow(
                id=str(observation.id),
                snapshot_id=str(observation.snapshot_id),
                entity_id=str(observation.entity_id) if observation.entity_id else None,
                label=observation.label,
                category=observation.category,
                attributes=dict(observation.attributes),
                bounding_box=list(observation.bounding_box),
                confidence=observation.confidence,
                observed_at=observation.observed_at,
                source=observation.source.value,
                matching_status=observation.matching_status.value,
                matching_confidence=observation.matching_confidence,
                matching_method=observation.matching_method.value,
                matching_candidates=[str(item) for item in observation.matching_candidates],
                created_at=observation.created_at,
            )
        )

    def add_many(self, observations: list[Observation] | tuple[Observation, ...]) -> None:
        for observation in observations:
            self.add(observation)

    def get(self, observation_id: UUID, space_id: UUID | None = None) -> Observation | None:
        query = (
            select(ObservationRow)
            .join(SnapshotRow, ObservationRow.snapshot_id == SnapshotRow.id)
            .where(ObservationRow.id == str(observation_id))
        )
        if space_id is not None:
            query = query.where(SnapshotRow.space_id == str(space_id))
        row = self.session.scalar(query)
        return Observation.model_validate(row) if row is not None else None

    def list_by_snapshot(self, snapshot_id: UUID, space_id: UUID | None = None) -> list[Observation]:
        query = (
            select(ObservationRow)
            .join(SnapshotRow, ObservationRow.snapshot_id == SnapshotRow.id)
            .where(ObservationRow.snapshot_id == str(snapshot_id))
        )
        if space_id is not None:
            query = query.where(SnapshotRow.space_id == str(space_id))
        rows = self.session.scalars(
            query.order_by(
                ObservationRow.created_at.asc(),
                ObservationRow.label.asc(),
                ObservationRow.id.asc(),
            )
        ).all()
        return [Observation.model_validate(row) for row in rows]

    def list_by_entity(self, entity_id: UUID, space_id: UUID | None = None) -> list[Observation]:
        query = (
            select(ObservationRow)
            .join(SnapshotRow, ObservationRow.snapshot_id == SnapshotRow.id)
            .where(ObservationRow.entity_id == str(entity_id))
        )
        if space_id is not None:
            query = query.where(SnapshotRow.space_id == str(space_id))
        rows = self.session.scalars(
            query.order_by(
                ObservationRow.observed_at.asc(),
                ObservationRow.created_at.asc(),
                ObservationRow.id.asc(),
            )
        ).all()
        return [Observation.model_validate(row) for row in rows]

    def list_by_space(self, space_id: UUID) -> list[Observation]:
        rows = self.session.scalars(
            select(ObservationRow)
            .join(SnapshotRow, ObservationRow.snapshot_id == SnapshotRow.id)
            .where(SnapshotRow.space_id == str(space_id))
            .order_by(ObservationRow.observed_at.asc(), ObservationRow.id.asc())
        ).all()
        return [Observation.model_validate(row) for row in rows]

    def list_prior_linked(
        self,
        space_id: UUID,
        *,
        before_version: int,
        exclude_snapshot_ids: set[UUID] | None = None,
    ) -> list[Observation]:
        """读取当前版本之前、已关联实体的历史观测，用于判断再次观测。"""

        query = (
            select(ObservationRow)
            .join(SnapshotRow, ObservationRow.snapshot_id == SnapshotRow.id)
            .where(
                SnapshotRow.space_id == str(space_id),
                SnapshotRow.version_number < before_version,
                ObservationRow.entity_id.is_not(None),
            )
        )
        if exclude_snapshot_ids:
            query = query.where(
                ObservationRow.snapshot_id.not_in([str(item) for item in exclude_snapshot_ids])
            )
        rows = self.session.scalars(
            query.order_by(
                SnapshotRow.version_number.asc(),
                ObservationRow.observed_at.asc(),
                ObservationRow.id.asc(),
            )
        ).all()
        return [Observation.model_validate(row) for row in rows]

    def update_association(self, observation: Observation) -> None:
        """只更新身份关联字段；原始检测结果保持原样。"""

        row = self.session.get(ObservationRow, str(observation.id))
        if row is None:
            raise NotFoundError("要更新关联的观测不存在。")
        row.entity_id = str(observation.entity_id) if observation.entity_id else None
        row.matching_status = observation.matching_status.value
        row.matching_confidence = observation.matching_confidence
        row.matching_method = observation.matching_method.value
        row.matching_candidates = [str(item) for item in observation.matching_candidates]

    def get_seen_bounds(self, entity_id: UUID) -> tuple[datetime | None, datetime | None]:
        """按已关联观测直接计算首次与最后观测时间（以观测时间为准）。"""

        observed_values = list(
            self.session.scalars(
                select(ObservationRow.observed_at).where(
                    ObservationRow.entity_id == str(entity_id)
                )
            ).all()
        )
        if not observed_values:
            return (None, None)
        return (min(observed_values), max(observed_values))

    def latest_observed_at(self, space_id: UUID) -> datetime | None:
        return self.session.scalar(
            select(func.max(ObservationRow.observed_at))
            .join(SnapshotRow, ObservationRow.snapshot_id == SnapshotRow.id)
            .where(SnapshotRow.space_id == str(space_id))
        )

    def count_by_space(self, space_id: UUID) -> int:
        return int(
            self.session.scalar(
                select(func.count())
                .select_from(ObservationRow)
                .join(SnapshotRow, ObservationRow.snapshot_id == SnapshotRow.id)
                .where(SnapshotRow.space_id == str(space_id))
            )
            or 0
        )


class ChangeEventRepository:
    """变化事件仓储。旧事件通过标记为非活动来保留，不执行删除。"""

    def __init__(self, session: Session) -> None:
        self.session = session

    def add_many(self, events: list[ChangeEvent] | tuple[ChangeEvent, ...]) -> None:
        for event in events:
            self.session.add(
                ChangeEventRow(
                    id=str(event.id),
                    space_id=str(event.space_id),
                    entity_id=str(event.entity_id),
                    previous_snapshot_id=(
                        str(event.previous_snapshot_id) if event.previous_snapshot_id else None
                    ),
                    current_snapshot_id=str(event.current_snapshot_id),
                    event_type=event.event_type.value,
                    confidence=event.confidence,
                    description=event.description,
                    created_at=event.created_at,
                    source=event.source.value,
                    algorithm_version=event.algorithm_version,
                    details=dict(event.details),
                    is_active=event.is_active,
                    superseded_at=event.superseded_at,
                )
            )

    def get(self, event_id: UUID, space_id: UUID | None = None) -> ChangeEvent | None:
        query = select(ChangeEventRow).where(ChangeEventRow.id == str(event_id))
        if space_id is not None:
            query = query.where(ChangeEventRow.space_id == str(space_id))
        row = self.session.scalar(query)
        return ChangeEvent.model_validate(row) if row is not None else None

    def list_active(
        self,
        space_id: UUID,
        previous_snapshot_id: UUID | None,
        current_snapshot_id: UUID,
    ) -> list[ChangeEvent]:
        previous_condition = (
            ChangeEventRow.previous_snapshot_id.is_(None)
            if previous_snapshot_id is None
            else ChangeEventRow.previous_snapshot_id == str(previous_snapshot_id)
        )
        rows = self.session.scalars(
            select(ChangeEventRow)
            .where(
                ChangeEventRow.space_id == str(space_id),
                previous_condition,
                ChangeEventRow.current_snapshot_id == str(current_snapshot_id),
                ChangeEventRow.is_active.is_(True),
            )
            .order_by(ChangeEventRow.created_at.asc(), ChangeEventRow.id.asc())
        ).all()
        return [ChangeEvent.model_validate(row) for row in rows]

    def list_active_by_current(self, space_id: UUID, current_snapshot_id: UUID) -> list[ChangeEvent]:
        rows = self.session.scalars(
            select(ChangeEventRow)
            .where(
                ChangeEventRow.space_id == str(space_id),
                ChangeEventRow.current_snapshot_id == str(current_snapshot_id),
                ChangeEventRow.is_active.is_(True),
            )
            .order_by(ChangeEventRow.created_at.asc(), ChangeEventRow.id.asc())
        ).all()
        return [ChangeEvent.model_validate(row) for row in rows]

    def list_by_space(self, space_id: UUID, *, active_only: bool = True) -> list[ChangeEvent]:
        query = select(ChangeEventRow).where(ChangeEventRow.space_id == str(space_id))
        if active_only:
            query = query.where(ChangeEventRow.is_active.is_(True))
        rows = self.session.scalars(
            query.order_by(ChangeEventRow.created_at.desc(), ChangeEventRow.id.asc())
        ).all()
        return [ChangeEvent.model_validate(row) for row in rows]

    def list_active_pairs_for_snapshot(
        self, space_id: UUID, snapshot_id: UUID
    ) -> list[tuple[UUID | None, UUID]]:
        """列出包含指定快照的活动事件版本对，用于关联修正后的重算。"""

        rows = self.session.execute(
            select(
                ChangeEventRow.previous_snapshot_id,
                ChangeEventRow.current_snapshot_id,
            )
            .where(
                ChangeEventRow.space_id == str(space_id),
                ChangeEventRow.is_active.is_(True),
                or_(
                    ChangeEventRow.previous_snapshot_id == str(snapshot_id),
                    ChangeEventRow.current_snapshot_id == str(snapshot_id),
                ),
            )
            .distinct()
        ).all()
        pairs = [
            (UUID(previous) if previous else None, UUID(current)) for previous, current in rows
        ]
        pairs.sort(key=lambda pair: (pair[1].int, -1 if pair[0] is None else pair[0].int))
        return pairs

    def supersede_active_for_pair(
        self,
        space_id: UUID,
        previous_snapshot_id: UUID | None,
        current_snapshot_id: UUID,
        superseded_at: datetime,
    ) -> int:
        """把某版本对的所有活动事件标记为历史推断，保留事件与证据原文。"""

        active = self.list_active(space_id, previous_snapshot_id, current_snapshot_id)
        for event in active:
            row = self.session.get(ChangeEventRow, str(event.id))
            if row is None:
                continue
            row.is_active = False
            row.superseded_at = superseded_at
        return len(active)


class EvidenceRepository:
    """证据仓储：追加写入、按事件或观测读取。"""

    _ROLE_ORDER = {"previous": 0, "last_observed": 1, "current": 2}

    def __init__(self, session: Session) -> None:
        self.session = session

    def add_many(self, evidence_items: list[Evidence] | tuple[Evidence, ...]) -> None:
        for evidence in evidence_items:
            self.session.add(
                EvidenceRow(
                    id=str(evidence.id),
                    change_event_id=str(evidence.change_event_id),
                    snapshot_id=str(evidence.snapshot_id),
                    observation_id=(
                        str(evidence.observation_id) if evidence.observation_id else None
                    ),
                    image_path=evidence.image_path,
                    bounding_box=(
                        list(evidence.bounding_box) if evidence.bounding_box is not None else None
                    ),
                    role=evidence.role,
                    created_at=evidence.created_at,
                )
            )

    def get(self, evidence_id: UUID) -> Evidence | None:
        row = self.session.get(EvidenceRow, str(evidence_id))
        return Evidence.model_validate(row) if row is not None else None

    def list_by_event(self, change_event_id: UUID) -> list[Evidence]:
        rows = self.session.scalars(
            select(EvidenceRow)
            .where(EvidenceRow.change_event_id == str(change_event_id))
            .order_by(EvidenceRow.created_at.asc(), EvidenceRow.id.asc())
        ).all()
        evidence_items = [Evidence.model_validate(row) for row in rows]
        # 同一事件的证据按“历史版本 → 更早最近观测 → 本次版本”的稳定顺序返回；
        # SQLite 中同一毫秒写入的多条证据不能依赖随机 UUID 的字典序。
        evidence_items.sort(
            key=lambda item: (
                self._ROLE_ORDER.get(item.role, 99),
                item.created_at,
                str(item.id),
            )
        )
        return evidence_items

    def list_by_events(self, event_ids: list[UUID] | tuple[UUID, ...]) -> dict[UUID, list[Evidence]]:
        result: dict[UUID, list[Evidence]] = defaultdict(list)
        if not event_ids:
            return result
        rows = self.session.scalars(
            select(EvidenceRow)
            .where(EvidenceRow.change_event_id.in_([str(item) for item in event_ids]))
            .order_by(EvidenceRow.created_at.asc(), EvidenceRow.id.asc())
        ).all()
        for row in rows:
            evidence = Evidence.model_validate(row)
            result[evidence.change_event_id].append(evidence)
        for evidence_items in result.values():
            evidence_items.sort(
                key=lambda item: (
                    self._ROLE_ORDER.get(item.role, 99),
                    item.created_at,
                    str(item.id),
                )
            )
        return result

    def list_by_space(self, space_id: UUID) -> list[Evidence]:
        rows = self.session.scalars(
            select(EvidenceRow)
            .join(ChangeEventRow, EvidenceRow.change_event_id == ChangeEventRow.id)
            .where(ChangeEventRow.space_id == str(space_id))
            .order_by(EvidenceRow.created_at.asc(), EvidenceRow.id.asc())
        ).all()
        return [Evidence.model_validate(row) for row in rows]


class AssociationHistoryRepository:
    """关联变更历史仓储：只追加，不提供修改或删除方法。"""

    def __init__(self, session: Session) -> None:
        self.session = session

    def add(self, history: ObservationAssociationHistory) -> None:
        self.session.add(
            AssociationHistoryRow(
                id=str(history.id),
                observation_id=str(history.observation_id),
                previous_entity_id=(
                    str(history.previous_entity_id) if history.previous_entity_id else None
                ),
                new_entity_id=str(history.new_entity_id) if history.new_entity_id else None,
                previous_status=history.previous_status.value,
                new_status=history.new_status.value,
                previous_method=history.previous_method.value,
                new_method=history.new_method.value,
                previous_confidence=history.previous_confidence,
                new_confidence=history.new_confidence,
                reason=history.reason,
                actor=history.actor,
                created_at=history.created_at,
            )
        )

    def list_by_observation(self, observation_id: UUID) -> list[ObservationAssociationHistory]:
        rows = self.session.scalars(
            select(AssociationHistoryRow)
            .where(AssociationHistoryRow.observation_id == str(observation_id))
            .order_by(AssociationHistoryRow.created_at.asc(), AssociationHistoryRow.id.asc())
        ).all()
        return [ObservationAssociationHistory.model_validate(row) for row in rows]


class DiffRunRepository:
    """已计算版本对的登记表，用于在身份关联变化后定位需要重算的版本对。"""

    def __init__(self, session: Session) -> None:
        self.session = session

    @staticmethod
    def _pair_key(previous_snapshot_id: UUID | None, current_snapshot_id: UUID) -> str:
        return f"{previous_snapshot_id or 'none'}:{current_snapshot_id}"

    def record(
        self,
        space_id: UUID,
        previous_snapshot_id: UUID | None,
        current_snapshot_id: UUID,
        *,
        computed_at: datetime,
        algorithm_version: str,
    ) -> None:
        pair_key = self._pair_key(previous_snapshot_id, current_snapshot_id)
        row = self.session.scalar(select(DiffRunRow).where(DiffRunRow.pair_key == pair_key))
        if row is None:
            self.session.add(
                DiffRunRow(
                    id=str(uuid4()),
                    pair_key=pair_key,
                    space_id=str(space_id),
                    previous_snapshot_id=(
                        str(previous_snapshot_id) if previous_snapshot_id else None
                    ),
                    current_snapshot_id=str(current_snapshot_id),
                    computed_at=computed_at,
                    algorithm_version=algorithm_version,
                )
            )
            return
        row.computed_at = computed_at
        row.algorithm_version = algorithm_version

    def list_pairs_for_snapshot(
        self, space_id: UUID, snapshot_id: UUID
    ) -> list[tuple[UUID | None, UUID]]:
        rows = self.session.execute(
            select(DiffRunRow.previous_snapshot_id, DiffRunRow.current_snapshot_id)
            .where(
                DiffRunRow.space_id == str(space_id),
                or_(
                    DiffRunRow.previous_snapshot_id == str(snapshot_id),
                    DiffRunRow.current_snapshot_id == str(snapshot_id),
                ),
            )
            .distinct()
        ).all()
        pairs = [
            (UUID(previous) if previous else None, UUID(current)) for previous, current in rows
        ]
        pairs.sort(key=lambda pair: (pair[1].int, -1 if pair[0] is None else pair[0].int))
        return pairs

    def list_by_space(self, space_id: UUID) -> list[tuple[UUID | None, UUID]]:
        rows = self.session.execute(
            select(DiffRunRow.previous_snapshot_id, DiffRunRow.current_snapshot_id)
            .where(DiffRunRow.space_id == str(space_id))
            .order_by(DiffRunRow.current_snapshot_id.asc())
        ).all()
        return [
            (UUID(previous) if previous else None, UUID(current)) for previous, current in rows
        ]


class Repositories:
    """绑定到同一个 Session 的仓储集合，便于在单个事务内协作。"""

    def __init__(self, session: Session) -> None:
        self.session = session
        self.spaces = SpaceRepository(session)
        self.entities = EntityRepository(session)
        self.snapshots = SnapshotRepository(session)
        self.observations = ObservationRepository(session)
        self.events = ChangeEventRepository(session)
        self.evidence = EvidenceRepository(session)
        self.associations = AssociationHistoryRepository(session)
        self.diff_runs = DiffRunRepository(session)
