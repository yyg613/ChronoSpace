"""可解释的基线实体匹配器：仅在同名同类别且两侧都唯一时绑定。"""

from __future__ import annotations

import math
import unicodedata
from collections import defaultdict
from collections.abc import Sequence
from uuid import UUID

from chronospace.domain.entity import Entity
from chronospace.domain.enums import MatchingStatus
from chronospace.domain.observation import Observation
from chronospace.matching.base import (
    CandidateEntity,
    EntityMatcher,
    MatchResult,
    ObservationMatch,
)


def normalize_identity_key(value: str) -> str:
    """用于规则比较的名称/类别规范化：NFKC、去首尾空白、大小写折叠。"""

    return unicodedata.normalize("NFKC", value).strip().casefold()


class BaselineEntityMatcher(EntityMatcher):
    """V0.1 基线身份规则，不是原创算法，也不使用视觉特征。

    规则：
    1. 按规范化后的“名称 + 类别”分组；不同类别不会匹配；
    2. 历史实体与当前观测都恰好只有一个时，绑定到该唯一历史实体，并标记
       ``MATCHED``、来源为基线规则；分数是固定规则分，不是校准概率；
    3. 历史存在多个同名同类别实体时，返回 ``AMBIGUOUS``，列出全部候选，不绑定；
    4. 当前批次出现多条同名同类别观测时，即使历史只有一个实体也返回
       ``AMBIGUOUS``，不随意挑选其中一条；
    5. 没有任何同名同类别历史实体且当前组唯一时返回 ``UNMATCHED``，由上层决定
       是否登记新实体；
    6. 当前组有多条同名同类别观测且没有历史实体时同样返回 ``AMBIGUOUS``，避免把
       可能属于同一实体的重复检测拆成多个身份。
    """

    algorithm_name = "baseline-unique-rule-v0.1"

    def __init__(self, unique_match_score: float = 0.6) -> None:
        if isinstance(unique_match_score, bool) or not isinstance(unique_match_score, (int, float)):
            raise ValueError("基线唯一匹配分数必须为数值")
        numeric = float(unique_match_score)
        if not math.isfinite(numeric) or numeric <= 0.0 or numeric > 1.0:
            raise ValueError("基线唯一匹配分数必须在 (0, 1] 之间")
        self.unique_match_score = numeric

    def match(
        self,
        existing_entities: Sequence[Entity],
        current_observations: Sequence[Observation],
    ) -> MatchResult:
        """按“同名同类别唯一”规则匹配，歧义时拒绝绑定。

        Args:
            existing_entities: 同一空间内已有实体。
            current_observations: 当前快照的新观测。

        Returns:
            与输入观测顺序一致、逐条可追溯的匹配结果。
        """

        entities_by_key: dict[tuple[str, str], list[Entity]] = defaultdict(list)
        for entity in existing_entities:
            key = (normalize_identity_key(entity.name), normalize_identity_key(entity.category))
            entities_by_key[key].append(entity)

        observations_by_key: dict[tuple[str, str], list[Observation]] = defaultdict(list)
        for observation in current_observations:
            key = (
                normalize_identity_key(observation.label),
                normalize_identity_key(observation.category),
            )
            observations_by_key[key].append(observation)

        results: dict[UUID, ObservationMatch] = {}
        for key, observations in observations_by_key.items():
            entities = sorted(
                entities_by_key.get(key, []),
                key=lambda entity: (entity.created_at, str(entity.id)),
            )
            observation_count = len(observations)
            entity_count = len(entities)

            if entity_count == 1 and observation_count == 1:
                observation = observations[0]
                entity = entities[0]
                results[observation.id] = ObservationMatch(
                    observation_id=observation.id,
                    status=MatchingStatus.MATCHED,
                    entity_id=entity.id,
                    confidence=self.unique_match_score,
                    candidates=(),
                    reason=(
                        "历史记录与当前观测中均只有一个同名同类别物体，"
                        "按基线唯一规则绑定；这是规则推断，不是视觉身份确认。"
                    ),
                )
                continue

            if entity_count > 1:
                candidates = tuple(
                    CandidateEntity(
                        entity_id=entity.id,
                        name=entity.name,
                        category=entity.category,
                        score=None,
                        reason="同名同类别历史实体候选；基线不为候选排序。",
                    )
                    for entity in entities
                )
                reason = (
                    f"历史中存在 {entity_count} 个同名同类别实体，无法在不猜测的情况下绑定；"
                    "请人工确认身份或暂缓关联。"
                )
                for observation in observations:
                    results[observation.id] = ObservationMatch(
                        observation_id=observation.id,
                        status=MatchingStatus.AMBIGUOUS,
                        entity_id=None,
                        confidence=None,
                        candidates=candidates,
                        reason=reason,
                    )
                continue

            if entity_count == 1 and observation_count > 1:
                entity = entities[0]
                candidate = CandidateEntity(
                    entity_id=entity.id,
                    name=entity.name,
                    category=entity.category,
                    score=None,
                    reason="唯一历史实体，但当前版本存在多条同名同类别观测。",
                )
                reason = (
                    f"当前版本中存在 {observation_count} 条同名同类别观测，"
                    "无法确定哪一条对应历史实体，因此没有自动绑定。"
                )
                for observation in observations:
                    results[observation.id] = ObservationMatch(
                        observation_id=observation.id,
                        status=MatchingStatus.AMBIGUOUS,
                        entity_id=None,
                        confidence=None,
                        candidates=(candidate,),
                        reason=reason,
                    )
                continue

            if entity_count == 0 and observation_count == 1:
                observation = observations[0]
                results[observation.id] = ObservationMatch(
                    observation_id=observation.id,
                    status=MatchingStatus.UNMATCHED,
                    entity_id=None,
                    confidence=None,
                    candidates=(),
                    reason="未找到同名同类别历史实体；未推断为任何已有实体。",
                )
                continue

            # entity_count == 0 and observation_count > 1
            reason = (
                f"当前版本中存在 {observation_count} 条同名同类别观测，"
                "且没有历史实体可供区分；为避免重复登记或错误合并，未自动创建身份。"
            )
            for observation in observations:
                results[observation.id] = ObservationMatch(
                    observation_id=observation.id,
                    status=MatchingStatus.AMBIGUOUS,
                    entity_id=None,
                    confidence=None,
                    candidates=(),
                    reason=reason,
                )

        ordered = tuple(results[observation.id] for observation in current_observations)
        return MatchResult(matches=ordered)
