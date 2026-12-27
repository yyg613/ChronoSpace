"""实体身份匹配与相似度计算接口。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

import numpy as np

from chronospace.domain.entity import Entity
from chronospace.domain.enums import MatchingStatus
from chronospace.domain.observation import Observation


@dataclass(frozen=True)
class CandidateEntity:
    """歧义情况下返回的候选实体。

    ``score`` 为 ``None`` 表示算法不给出可比较的数值分数，绝不伪造排序分数。
    """

    entity_id: UUID
    name: str
    category: str
    score: float | None = None
    reason: str = ""


@dataclass(frozen=True)
class ObservationMatch:
    """单条当前观测的匹配结论。"""

    observation_id: UUID
    status: MatchingStatus
    entity_id: UUID | None = None
    confidence: float | None = None
    candidates: tuple[CandidateEntity, ...] = ()
    reason: str = ""


@dataclass(frozen=True)
class MatchResult:
    """一次批量匹配的完整输出。

    每条输入观测恰好对应一个 ``ObservationMatch``；已匹配、未匹配与存在歧义的
    观测分别可通过对应属性取得。存在歧义的观测不会绑定任何实体。
    """

    matches: tuple[ObservationMatch, ...]

    def for_observation(self, observation_id: UUID) -> ObservationMatch:
        for match in self.matches:
            if match.observation_id == observation_id:
                return match
        raise KeyError(f"匹配结果中缺少观测 {observation_id}")

    @property
    def matched(self) -> tuple[ObservationMatch, ...]:
        return tuple(item for item in self.matches if item.status == MatchingStatus.MATCHED)

    @property
    def unmatched(self) -> tuple[ObservationMatch, ...]:
        return tuple(item for item in self.matches if item.status == MatchingStatus.UNMATCHED)

    @property
    def ambiguous(self) -> tuple[ObservationMatch, ...]:
        return tuple(item for item in self.matches if item.status == MatchingStatus.AMBIGUOUS)


class EntityMatcher(ABC):
    """跨时间物体身份关联接口（可替换算法模块）。

    调用方需保证传入的 ``existing_entities`` 属于同一个空间，且
    ``current_observations`` 来自该空间的一个新版本；算法实现不得跨空间绑定。
    """

    algorithm_name: str = "待实现"

    @abstractmethod
    def match(
        self,
        existing_entities: Sequence[Entity],
        current_observations: Sequence[Observation],
    ) -> MatchResult:
        """把当前观测与已有实体进行身份匹配。

        Args:
            existing_entities: 已有现实实体（同一空间内）。
            current_observations: 当前版本中尚待关联的观测；不应预先绑定实体。

        Returns:
            每条观测的匹配状态、已匹配实体、匹配分数及歧义候选实体。
            对存在歧义的观测必须返回 ``AMBIGUOUS`` 且 ``entity_id=None``。
        """

        raise NotImplementedError


class SimilarityCalculator(ABC):
    """特征相似度计算接口。"""

    algorithm_name: str = "待实现"

    @abstractmethod
    def calculate(self, first: np.ndarray, second: np.ndarray) -> float:
        """计算两个一维特征向量的相似度。

        Args:
            first: 第一个一维数值特征向量。
            second: 第二个一维数值特征向量，维度必须与 ``first`` 一致。

        Returns:
            相似度分数；具体取值范围由实现定义，余弦相似度为 [-1, 1]。

        Raises:
            ValueError: 输入为空、非一维、含非有限值、维度不一致或无法计算时。
        """

        raise NotImplementedError
