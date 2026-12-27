"""变化检测算法接口。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from chronospace.domain.entity import Entity
from chronospace.domain.event import ChangeEvent
from chronospace.domain.observation import Observation
from chronospace.domain.snapshot import Snapshot
from chronospace.domain.space import Space


@dataclass(frozen=True)
class DiffContext:
    """一次版本比较所需的全部关联信息。

    Attributes:
        space: 所属空间。
        previous_snapshot: 历史版本；为 None 表示“空间初始化/无更早版本”的首次登记。
        current_snapshot: 当前版本，版本号必须大于历史版本。
        entities: 该空间内已有实体，用于把实体标识映射为规范名称。
        previous_observations: 历史版本的全部观测（包括尚未关联实体的观测）。
        current_observations: 当前版本的全部观测（包括尚未关联实体的观测）。
        prior_observations: 版本号早于当前版本、但不属于 previous/current 的已关联
            观测，用于区分 FIRST_OBSERVED 与 REAPPEARED。
    """

    space: Space
    previous_snapshot: Snapshot | None
    current_snapshot: Snapshot
    entities: tuple[Entity, ...]
    previous_observations: tuple[Observation, ...]
    current_observations: tuple[Observation, ...]
    prior_observations: tuple[Observation, ...] = ()


class ChangeDetector(ABC):
    """版本变化检测接口（可替换算法模块）。

    输入两个场景版本及其观测、实体关联信息，输出变化事件列表。实现只能基于输入
    中的观测证据与规则做出判断，不得编造未在输入中出现的历史事件。
    """

    algorithm_version: str = "待实现"

    @abstractmethod
    def detect(self, context: DiffContext) -> list[ChangeEvent]:
        """比较 historical/current 两个版本并返回变化事件。

        Args:
            context: 版本、实体与观测上下文。

        Returns:
            变化事件列表；每条事件应包含可追溯的原始观测 ID 于 ``details`` 中，
            供上层建立视觉证据关联。没有观测证据时不得生成肯定结论。
        """

        raise NotImplementedError
