"""实体历史与检索服务：首次/最后观测、历史位置、未观测记录和证据记录。"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from chronospace.domain.entity import Entity
from chronospace.domain.observation import Observation, bounding_box_center
from chronospace.domain.snapshot import Snapshot
from chronospace.domain.space import Space
from chronospace.errors import NotFoundError
from chronospace.storage.repositories import Repositories


@dataclass(frozen=True)
class ObservationRecord:
    """一次已关联观测及其所属版本，供历史展示与证据定位。"""

    observation: Observation
    snapshot: Snapshot
    center: tuple[float, float]


@dataclass(frozen=True)
class NotObservedRecord:
    """某个后续版本中没有记录到该实体的观测。

    这只是一个记录事实，不是“物体不存在”“物体已移除”的结论。
    """

    snapshot: Snapshot
    note: str = "该版本未记录到此实体的观测；未观测不等于不存在，也不代表已被移除。"


@dataclass(frozen=True)
class EntitySummary:
    """实体检索摘要。

    “最后观测位置”只来自最后一次已关联的观测。系统没有连续感知能力，因此
    “当前位置”始终为未知；``current_position_known`` 恒为 False。
    """

    entity: Entity
    first_observed_at: datetime | None
    last_observed_at: datetime | None
    last_observation: ObservationRecord | None
    observation_count: int
    current_position_known: bool = False

    @property
    def last_observed_position(self) -> tuple[float, float] | None:
        return self.last_observation.center if self.last_observation is not None else None

    @property
    def current_position(self) -> tuple[float, float] | None:
        """当前位置：V0.1 未知。不要把最后观测位置当作当前位置。"""

        return None


@dataclass(frozen=True)
class EntityHistory:
    """一个实体的完整可追溯历史。"""

    entity: Entity
    observations: tuple[ObservationRecord, ...]
    not_observed_records: tuple[NotObservedRecord, ...]
    first_observed_at: datetime | None
    last_observed_at: datetime | None

    @property
    def last_observation(self) -> ObservationRecord | None:
        return self.observations[-1] if self.observations else None

    @property
    def last_observed_position(self) -> tuple[float, float] | None:
        last = self.last_observation
        return last.center if last is not None else None


class HistoryService:
    """基于当前事务仓储构建只读历史视图。"""

    def __init__(self, repos: Repositories) -> None:
        self.repos = repos

    def get_entity_history(self, space_id: UUID, entity_id: UUID) -> EntityHistory:
        """查询某个实体的历史。

        首次/最后观测时间直接由已关联观测的 ``observed_at`` 计算；历史位置是
        归一化检测框中心点，不是现实世界三维位置。未观测记录仅列出该实体首次
        被记录之后、没有关联观测的版本。
        """

        space = self.repos.spaces.get(space_id)
        if space is None:
            raise NotFoundError("空间不存在，无法查询实体历史。")
        entity = self.repos.entities.get(entity_id, space_id=space_id)
        if entity is None:
            raise NotFoundError("未找到该空间中的实体，或该实体不属于当前空间。")

        snapshots = self.repos.snapshots.list_by_space(space_id)
        snapshot_map = {snapshot.id: snapshot for snapshot in snapshots}
        observations = self.repos.observations.list_by_entity(entity_id, space_id=space_id)
        records: list[ObservationRecord] = []
        for observation in observations:
            snapshot = snapshot_map.get(observation.snapshot_id)
            if snapshot is None:
                # 外键与空间过滤保证不会发生；若发生数据损坏则显式报错，不静默跳过证据。
                raise NotFoundError("实体观测所属的版本缺失，历史数据不完整。")
            records.append(
                ObservationRecord(
                    observation=observation,
                    snapshot=snapshot,
                    center=bounding_box_center(observation.bounding_box),
                )
            )
        records.sort(
            key=lambda record: (
                record.observation.observed_at,
                record.snapshot.version_number,
                str(record.observation.id),
            )
        )

        linked_snapshot_ids = {record.snapshot.id for record in records}
        not_observed: list[NotObservedRecord] = []
        if records:
            first_version = min(record.snapshot.version_number for record in records)
            for snapshot in sorted(snapshots, key=lambda item: item.version_number):
                if snapshot.version_number > first_version and snapshot.id not in linked_snapshot_ids:
                    not_observed.append(NotObservedRecord(snapshot=snapshot))

        first_observed_at = records[0].observation.observed_at if records else None
        last_observed_at = records[-1].observation.observed_at if records else None
        return EntityHistory(
            entity=entity,
            observations=tuple(records),
            not_observed_records=tuple(not_observed),
            first_observed_at=first_observed_at,
            last_observed_at=last_observed_at,
        )

    def search_summaries(
        self,
        space_id: UUID,
        query: str = "",
        category: str | None = None,
    ) -> tuple[EntitySummary, ...]:
        """按名称包含关系检索实体；同名实体作为不同身份分别返回。

        空查询返回当前空间的全部实体。名称比较使用 NFKC 与大小写折叠，以兼容
        全角/半角字符；它不会把同名实体合并。
        """

        space = self.repos.spaces.get(space_id)
        if space is None:
            raise NotFoundError("空间不存在，无法检索实体。")
        normalized_query = unicodedata.normalize("NFKC", (query or "").strip()).casefold()
        normalized_category = (
            unicodedata.normalize("NFKC", category.strip()).casefold() if category else None
        )
        entities = self.repos.entities.list_by_space(space_id)
        snapshots = {snapshot.id: snapshot for snapshot in self.repos.snapshots.list_by_space(space_id)}
        summaries: list[EntitySummary] = []
        for entity in entities:
            normalized_name = unicodedata.normalize("NFKC", entity.name).casefold()
            if normalized_query and normalized_query not in normalized_name:
                continue
            if normalized_category and unicodedata.normalize("NFKC", entity.category).casefold() != normalized_category:
                continue
            observations = self.repos.observations.list_by_entity(entity.id, space_id=space_id)
            records: list[ObservationRecord] = []
            for observation in observations:
                snapshot = snapshots.get(observation.snapshot_id)
                if snapshot is None:
                    raise NotFoundError("实体观测所属的版本缺失，历史数据不完整。")
                records.append(
                    ObservationRecord(
                        observation=observation,
                        snapshot=snapshot,
                        center=bounding_box_center(observation.bounding_box),
                    )
                )
            records.sort(
                key=lambda record: (
                    record.observation.observed_at,
                    record.snapshot.version_number,
                    str(record.observation.id),
                )
            )
            summaries.append(
                EntitySummary(
                    entity=entity,
                    first_observed_at=records[0].observation.observed_at if records else None,
                    last_observed_at=records[-1].observation.observed_at if records else None,
                    last_observation=records[-1] if records else None,
                    observation_count=len(records),
                )
            )
        summaries.sort(
            key=lambda item: (
                unicodedata.normalize("NFKC", item.entity.name).casefold(),
                item.entity.created_at,
                str(item.entity.id),
            )
        )
        return tuple(summaries)
