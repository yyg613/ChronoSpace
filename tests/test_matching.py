"""身份匹配基线、相似度计算与匹配来源标记。"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from uuid import uuid4

import numpy as np
import pytest

from chronospace.domain.entity import Entity
from chronospace.domain.enums import MatchingMethod, MatchingStatus
from chronospace.domain.observation import Observation
from chronospace.matching.baseline_matcher import BaselineEntityMatcher
from chronospace.matching.similarity import (
    CosineSimilarityCalculator,
    InvalidFeatureVectorError,
)
from tests.support import make_object

NOW = datetime(2026, 12, 24, 1, 0, tzinfo=timezone.utc)


def _entity(name: str = "白色水杯", category: str = "cup", index: int = 0) -> Entity:
    return Entity(
        space_id=uuid4(),
        name=name,
        category=category,
        attributes={"color": "white"},
        first_seen_at=NOW,
        last_seen_at=NOW,
        created_at=NOW,
    )


def _observation(label: str = "白色水杯", category: str = "cup", index: int = 0) -> Observation:
    return Observation(
        snapshot_id=uuid4(),
        label=label,
        category=category,
        attributes={"color": "white"},
        bounding_box=[0.1 + 0.01 * index, 0.2, 0.3 + 0.01 * index, 0.5],
        confidence=0.9,
        observed_at=NOW,
        source="manual",
    )


def test_unique_name_and_category_matches_with_baseline_source():
    entity = _entity()
    observation = _observation()
    result = BaselineEntityMatcher(unique_match_score=0.62).match([entity], [observation])
    assert len(result.matches) == 1
    match = result.for_observation(observation.id)
    assert match.status == MatchingStatus.MATCHED
    assert match.entity_id == entity.id
    assert match.confidence == 0.62
    assert match.candidates == ()
    assert "基线唯一规则" in match.reason
    assert result.matched[0] is match
    assert result.ambiguous == ()
    assert result.unmatched == ()


def test_no_history_candidate_is_unmatched_and_never_guessed():
    observation = _observation()
    result = BaselineEntityMatcher(0.6).match([], [observation])
    match = result.for_observation(observation.id)
    assert match.status == MatchingStatus.UNMATCHED
    assert match.entity_id is None
    assert match.confidence is None
    assert match.candidates == ()
    assert result.unmatched == (match,)


def test_multiple_same_name_entities_are_ambiguous_with_all_candidates():
    first = _entity(index=0)
    second = _entity(index=1)
    observation = _observation()
    result = BaselineEntityMatcher(0.6).match([first, second], [observation])
    match = result.for_observation(observation.id)
    assert match.status == MatchingStatus.AMBIGUOUS
    assert match.entity_id is None
    assert match.confidence is None
    assert {candidate.entity_id for candidate in match.candidates} == {first.id, second.id}
    assert all(candidate.score is None for candidate in match.candidates)
    assert "2 个同名同类别实体" in match.reason
    assert result.matched == ()


def test_multiple_current_same_name_observations_are_not_bound_to_unique_history():
    entity = _entity()
    first = _observation(index=0)
    second = _observation(index=1)
    result = BaselineEntityMatcher(0.6).match([entity], [first, second])
    for observation in (first, second):
        match = result.for_observation(observation.id)
        assert match.status == MatchingStatus.AMBIGUOUS
        assert match.entity_id is None
        assert match.confidence is None
        assert [candidate.entity_id for candidate in match.candidates] == [entity.id]
        assert "2 条同名同类别观测" in match.reason
    assert result.matched == ()


def test_multiple_current_observations_without_history_stay_ambiguous():
    first = _observation()
    second = _observation()
    result = BaselineEntityMatcher(0.6).match([], [first, second])
    for observation in (first, second):
        match = result.for_observation(observation.id)
        assert match.status == MatchingStatus.AMBIGUOUS
        assert match.entity_id is None
        assert match.candidates == ()
        assert "未自动创建身份" in match.reason


def test_different_category_or_name_does_not_match():
    entity = _entity(name="白色水杯", category="cup")
    other_category = _observation(label="白色水杯", category="bottle")
    other_name = _observation(label="玻璃杯", category="cup")
    matcher = BaselineEntityMatcher(0.6)
    for observation in (other_category, other_name):
        match = matcher.match([entity], [observation]).for_observation(observation.id)
        assert match.status == MatchingStatus.UNMATCHED
        assert match.entity_id is None


def test_identity_key_normalizes_width_case_and_outer_whitespace():
    entity = _entity(name="  Ｃｕｐ  ", category="CUP")
    observation = _observation(label="cup", category="cup")
    match = BaselineEntityMatcher(0.6).match([entity], [observation]).for_observation(observation.id)
    assert match.status == MatchingStatus.MATCHED
    assert match.entity_id == entity.id


def test_matcher_validates_score_and_result_shape():
    with pytest.raises(ValueError):
        BaselineEntityMatcher(0.0)
    with pytest.raises(ValueError):
        BaselineEntityMatcher(float("nan"))
    with pytest.raises(ValueError):
        BaselineEntityMatcher(True)  # type: ignore[arg-type]
    observation = _observation()
    result = BaselineEntityMatcher(0.6).match([], [observation])
    with pytest.raises(KeyError):
        result.for_observation(uuid4())


def test_first_snapshot_registers_new_entities_and_next_snapshot_uses_baseline_rule(space, harness):
    first = harness.save(space.id, [make_object("白色水杯", "cup", (0.1, 0.2, 0.3, 0.5))])
    assert first.created is True
    assert first.snapshot.version_number == 1
    assert len(first.new_entity_ids) == 1
    observation_v1 = first.observations[0]
    assert observation_v1.matching_status == MatchingStatus.NEW_ENTITY
    assert observation_v1.matching_method == MatchingMethod.BASELINE_NEW_ENTITY
    assert observation_v1.matching_confidence is None
    assert observation_v1.entity_id == first.new_entity_ids[0]

    second = harness.save(space.id, [make_object("白色水杯", "cup", (0.12, 0.2, 0.32, 0.5))])
    observation_v2 = second.observations[0]
    assert observation_v2.entity_id == observation_v1.entity_id
    assert observation_v2.matching_status == MatchingStatus.MATCHED
    assert observation_v2.matching_method == MatchingMethod.BASELINE_RULE
    assert observation_v2.matching_confidence == 0.6
    assert second.new_entity_ids == ()
    histories = harness.app.query_service.search(space.id, "白色水杯")
    assert len(histories) == 1
    assert len(histories[0].observations) == 2
    assert histories[0].first_observed_at == observation_v1.observed_at
    assert histories[0].last_observed_at == observation_v2.observed_at


def test_cosine_similarity_basic_and_opposite_vectors():
    calc = CosineSimilarityCalculator()
    assert calc.calculate(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == pytest.approx(1.0)
    assert calc.calculate(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(0.0)
    assert calc.calculate(np.array([1.0, 0.0]), np.array([-2.0, 0.0])) == pytest.approx(-1.0)
    assert calc.calculate(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0])) == pytest.approx(1.0)
    expected = (1 * 2 + 2 * 3) / (math.sqrt(5) * math.sqrt(13))
    assert calc.calculate(np.array([1.0, 2.0]), np.array([2.0, 3.0])) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        (np.array([0.0, 0.0]), np.array([0.0, 0.0]), "第一个特征向量为零向量"),
        (np.array([1.0, 2.0]), np.array([0.0, 0.0]), "第二个特征向量为零向量"),
        (np.array([1.0, 2.0]), np.array([1.0, 2.0, 3.0]), "维度不一致"),
        (np.array([1.0, float("nan")]), np.array([1.0, 2.0]), "NaN 或无穷大"),
        (np.array([]), np.array([]), "不能为空向量"),
        (np.array([[1.0, 2.0]]), np.array([1.0, 2.0]), "必须为一维特征向量"),
    ],
)
def test_cosine_similarity_rejects_invalid_vectors(first, second, expected):
    with pytest.raises(InvalidFeatureVectorError, match=expected):
        CosineSimilarityCalculator().calculate(first, second)
    assert issubclass(InvalidFeatureVectorError, ValueError)


def test_cosine_similarity_does_not_mutate_inputs():
    first = np.array([1.0, 2.0])
    second = np.array([3.0, 4.0])
    CosineSimilarityCalculator().calculate(first, second)
    assert np.array_equal(first, np.array([1.0, 2.0]))
    assert np.array_equal(second, np.array([3.0, 4.0]))
