"""只读查询用例：工作台、时间线、版本对比与物体检索。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from uuid import UUID

from chronospace.config.settings import Settings
from chronospace.domain.entity import Entity
from chronospace.domain.enums import ChangeEventType
from chronospace.domain.event import ChangeEvent
from chronospace.domain.evidence import Evidence
from chronospace.domain.observation import Observation, ObservationAssociationHistory
from chronospace.domain.snapshot import Snapshot
from chronospace.domain.space import Space
from chronospace.errors import NotFoundError
from chronospace.memory.diff_engine import DiffEngine, DiffResult
from chronospace.memory.history_service import EntityHistory, HistoryService
from chronospace.storage.database import Database
from chronospace.storage.repositories import Repositories


@dataclass(frozen=True)
class DashboardData:
    """工作台展示数据。"""

    space: Space
    version_count: int
    entity_count: int
    latest_observation_at: datetime | None
    latest_snapshot: Snapshot | None
    latest_observations: tuple[Observation, ...]
    latest_events: tuple[ChangeEvent, ...]


@dataclass(frozen=True)
class TimelineData:
    """历史时间线某版本的完整展示数据。"""

    space: Space
    snapshots: tuple[Snapshot, ...]
    selected: Snapshot
    observations: tuple[Observation, ...]
    events: tuple[ChangeEvent, ...]
    evidence_by_event: dict[UUID, tuple[Evidence, ...]]
    association_histories: dict[UUID, tuple[ObservationAssociationHistory, ...]]
    entities: tuple[Entity, ...]
    snapshots_by_id: dict[UUID, Snapshot]


@dataclass(frozen=True)
class CompareData:
    """版本对比页展示数据。"""

    previous: Snapshot
    current: Snapshot
    previous_observations: tuple[Observation, ...]
    current_observations: tuple[Observation, ...]
    entities: dict[UUID, Entity]
    snapshots_by_id: dict[UUID, Snapshot]
    diff: DiffResult


class QueryService:
    """界面查询入口；所有查询都显式限定空间，比较会按需持久化基线条目与证据。"""

    def __init__(self, database: Database, settings: Settings, diff_engine: DiffEngine) -> None:
        self.database = database
        self.settings = settings
        self.diff_engine = diff_engine

    def dashboard(self, space_id: UUID) -> DashboardData:
        """工作台统计：版本数、实体数、最近观测时间、最近照片与最近事件。"""

        with self.database.session_scope() as session:
            repos = Repositories(session)
            space = repos.spaces.get(space_id)
            if space is None:
                raise NotFoundError("空间不存在，无法加载工作台。")
            snapshots = repos.snapshots.list_by_space(space_id)
            latest = snapshots[-1] if snapshots else None
            latest_observations = (
                tuple(repos.observations.list_by_snapshot(latest.id, space_id=space_id))
                if latest is not None
                else ()
            )
            latest_events: tuple[ChangeEvent, ...] = ()
            if latest is not None:
                previous_latest = repos.snapshots.get_latest_before_version(
                    space_id, latest.version_number
                )
                latest_events = tuple(
                    repos.events.list_active(
                        space_id,
                        previous_latest.id if previous_latest is not None else None,
                        latest.id,
                    )
                )
            return DashboardData(
                space=space,
                version_count=len(snapshots),
                entity_count=len(repos.entities.list_by_space(space_id)),
                latest_observation_at=repos.observations.latest_observed_at(space_id),
                latest_snapshot=latest,
                latest_observations=latest_observations,
                latest_events=latest_events,
            )

    def list_snapshots(self, space_id: UUID) -> tuple[Snapshot, ...]:
        """按版本号列出快照，供版本选择和排序。"""

        with self.database.session_scope() as session:
            repos = Repositories(session)
            if repos.spaces.get(space_id) is None:
                raise NotFoundError("空间不存在，无法列出场景版本。")
            return tuple(repos.snapshots.list_by_space(space_id))

    def list_entities(self, space_id: UUID) -> tuple[Entity, ...]:
        """列出当前空间全部实体。"""

        with self.database.session_scope() as session:
            repos = Repositories(session)
            if repos.spaces.get(space_id) is None:
                raise NotFoundError("空间不存在，无法列出实体。")
            return tuple(repos.entities.list_by_space(space_id))

    def timeline(self, space_id: UUID, snapshot_id: UUID | None = None) -> TimelineData:
        """读取时间线：版本列表与指定版本（默认最新版本号）的观测/事件/证据。"""

        with self.database.session_scope() as session:
            repos = Repositories(session)
            space = repos.spaces.get(space_id)
            if space is None:
                raise NotFoundError("空间不存在，无法加载历史时间线。")
            snapshots = repos.snapshots.list_by_space(space_id)
            if not snapshots:
                raise NotFoundError("当前空间尚未保存任何场景版本。")
            selected = (
                snapshots[-1]
                if snapshot_id is None
                else repos.snapshots.get(snapshot_id, space_id=space_id)
            )
            if selected is None:
                raise NotFoundError("所选历史版本不存在，或不属于当前空间。")
            observations = tuple(
                repos.observations.list_by_snapshot(selected.id, space_id=space_id)
            )
            # 时间线只展示“上一个版本 → 本版本”的连续对比事件。
            # 用户在版本对比页查看的非相邻版本对会单独保存，但不能混入本版本的默认事件列表。
            previous_snapshot = repos.snapshots.get_latest_before_version(
                space_id, selected.version_number
            )
            events = tuple(
                repos.events.list_active(
                    space_id,
                    previous_snapshot.id if previous_snapshot is not None else None,
                    selected.id,
                )
            )
            evidence_map = repos.evidence.list_by_events([event.id for event in events])
            histories = {
                observation.id: tuple(
                    repos.associations.list_by_observation(observation.id)
                )
                for observation in observations
            }
            entities = tuple(repos.entities.list_by_space(space_id))
            return TimelineData(
                space=space,
                snapshots=tuple(snapshots),
                selected=selected,
                observations=observations,
                events=events,
                evidence_by_event={
                    event.id: tuple(evidence_map.get(event.id, [])) for event in events
                },
                association_histories=histories,
                entities=entities,
                snapshots_by_id={snapshot.id: snapshot for snapshot in snapshots},
            )

    def compare_versions(
        self, space_id: UUID, previous_snapshot_id: UUID, current_snapshot_id: UUID
    ) -> CompareData:
        """对比两个版本；首次对比时持久化事件与证据，重复查看复用活动事件。"""

        with self.database.session_scope() as session:
            repos = Repositories(session)
            space = repos.spaces.get(space_id)
            if space is None:
                raise NotFoundError("空间不存在，无法比较版本。")
            previous = repos.snapshots.get(previous_snapshot_id, space_id=space_id)
            current = repos.snapshots.get(current_snapshot_id, space_id=space_id)
            if previous is None or current is None:
                raise NotFoundError("所选版本不存在，或不属于当前空间。")
            diff = self.diff_engine.compare(
                space_id, previous.id, current.id, repos, persist=True
            )
            previous_observations = tuple(
                repos.observations.list_by_snapshot(previous.id, space_id=space_id)
            )
            current_observations = tuple(
                repos.observations.list_by_snapshot(current.id, space_id=space_id)
            )
            entity_map = {entity.id: entity for entity in repos.entities.list_by_space(space_id)}
            snapshots_by_id = {previous.id: previous, current.id: current}
            for evidence_items in diff.evidence_by_event.values():
                for evidence in evidence_items:
                    if evidence.snapshot_id not in snapshots_by_id:
                        snapshot = repos.snapshots.get(evidence.snapshot_id, space_id=space_id)
                        if snapshot is not None:
                            snapshots_by_id[snapshot.id] = snapshot
            return CompareData(
                previous=previous,
                current=current,
                previous_observations=previous_observations,
                current_observations=current_observations,
                entities=entity_map,
                snapshots_by_id=snapshots_by_id,
                diff=diff,
            )

    def search(self, space_id: UUID, query: str = "") -> tuple[EntityHistory, ...]:
        """按名称检索实体，返回每个身份的完整历史与证据定位信息。

        名称相同但实体 UUID 不同的对象始终分别返回，不合并身份。
        """

        with self.database.session_scope() as session:
            repos = Repositories(session)
            if repos.spaces.get(space_id) is None:
                raise NotFoundError("空间不存在，无法检索。")
            history_service = HistoryService(repos)
            summaries = history_service.search_summaries(space_id, query)
            return tuple(
                history_service.get_entity_history(space_id, summary.entity.id)
                for summary in summaries
            )

    def search_summaries(self, space_id: UUID, query: str = ""):
        """仅返回检索摘要（供轻量调用或测试）。"""

        with self.database.session_scope() as session:
            repos = Repositories(session)
            if repos.spaces.get(space_id) is None:
                raise NotFoundError("空间不存在，无法检索。")
            return HistoryService(repos).search_summaries(space_id, query)

    def get_event_evidence(self, event_id: UUID, space_id: UUID) -> tuple[Evidence, ...]:
        """查询某个变化事件关联的全部原始视觉证据；严格限定事件所属空间。"""

        with self.database.session_scope() as session:
            repos = Repositories(session)
            event = repos.events.get(event_id, space_id=space_id)
            if event is None:
                raise NotFoundError("变化事件不存在，或不属于当前空间。")
            return tuple(repos.evidence.list_by_event(event.id))

    @staticmethod
    def event_type_order(event_type: ChangeEventType) -> int:
        """界面对事件类型的稳定展示顺序。"""

        return list(ChangeEventType).index(event_type)
