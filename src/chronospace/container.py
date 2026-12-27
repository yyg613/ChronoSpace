"""组合根：根据集中配置装配数据库、算法模块与业务服务。"""

from __future__ import annotations

from dataclasses import dataclass

from chronospace.config.settings import Settings, get_settings
from chronospace.matching.base import EntityMatcher
from chronospace.matching.baseline_matcher import BaselineEntityMatcher
from chronospace.memory.base import ChangeDetector
from chronospace.memory.diff_engine import BaselineChangeDetector, DiffEngine
from chronospace.memory.version_manager import VersionManager
from chronospace.services.observation_service import ObservationService
from chronospace.services.query_service import QueryService
from chronospace.services.space_service import SpaceService
from chronospace.storage.database import Database


@dataclass
class ApplicationContainer:
    """应用依赖容器；界面只持有该容器并调用三个业务服务。"""

    settings: Settings
    database: Database
    matcher: EntityMatcher
    change_detector: ChangeDetector
    diff_engine: DiffEngine
    space_service: SpaceService
    observation_service: ObservationService
    query_service: QueryService

    def close(self) -> None:
        """释放数据库连接；供脚本与测试清理使用。"""

        self.database.dispose()


def build_container(
    settings: Settings | None = None,
    *,
    matcher: EntityMatcher | None = None,
    change_detector: ChangeDetector | None = None,
) -> ApplicationContainer:
    """构建应用容器并创建缺失的数据表。

    算法模块可通过 ``matcher`` 与 ``change_detector`` 注入；未注入时使用 V0.1
    基线实现。数据库与图片目录由配置决定，真实域与演示域物理隔离。
    """

    resolved = settings or get_settings()
    resolved.ensure_directories()
    database = Database(resolved.resolved_database_url)
    database.create_all()
    resolved_matcher: EntityMatcher = matcher or BaselineEntityMatcher(
        unique_match_score=resolved.baseline_match_score
    )
    resolved_detector: ChangeDetector = change_detector or BaselineChangeDetector(
        movement_threshold=resolved.move_threshold
    )
    diff_engine = DiffEngine(resolved_detector)
    version_manager = VersionManager(
        database=database,
        settings=resolved,
        matcher=resolved_matcher,
        diff_engine=diff_engine,
    )
    return ApplicationContainer(
        settings=resolved,
        database=database,
        matcher=resolved_matcher,
        change_detector=resolved_detector,
        diff_engine=diff_engine,
        space_service=SpaceService(database, resolved),
        observation_service=ObservationService(
            database=database,
            settings=resolved,
            version_manager=version_manager,
            diff_engine=diff_engine,
        ),
        query_service=QueryService(database, resolved, diff_engine),
    )
