"""身份匹配层：可替换的实体匹配器与相似度计算器。"""

from chronospace.matching.base import (
    CandidateEntity,
    EntityMatcher,
    MatchResult,
    ObservationMatch,
    SimilarityCalculator,
)
from chronospace.matching.baseline_matcher import BaselineEntityMatcher
from chronospace.matching.similarity import CosineSimilarityCalculator, InvalidFeatureVectorError

__all__ = [
    "BaselineEntityMatcher",
    "CandidateEntity",
    "CosineSimilarityCalculator",
    "EntityMatcher",
    "InvalidFeatureVectorError",
    "MatchResult",
    "ObservationMatch",
    "SimilarityCalculator",
]
