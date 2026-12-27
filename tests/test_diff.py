"""版本差异：首次观测、移动、未变化、未观测、再次观测、不确定与证据。"""

from __future__ import annotations

import math

import pytest
from sqlalchemy import func, select

from chronospace.config.settings import Settings
from chronospace.container import build_container
from chronospace.domain.enums import ChangeEventType, EventSource, MatchingStatus, ViewType
from chronospace.storage.models import ChangeEventRow, EvidenceRow
from tests.support import Harness, make_image, make_object


def _event(result, event_type: ChangeEventType, entity_id=None):
    matches = [
        event
        for event in result.events
        if event.event_type == event_type and (entity_id is None or event.entity_id == entity_id)
    ]
    assert len(matches) == 1, [(event.event_type, event.entity_id) for event in result.events]
    return matches[0]


def test_first_version_emits_first_observed_with_current_evidence_only(space, harness, app, settings):
    result = harness.save(space.id, [make_object("白色水杯", "cup", (0.1, 0.2, 0.3, 0.5), 0.93)])
    observation = result.observations[0]
    event = _event(result, ChangeEventType.FIRST_OBSERVED)
    assert event.previous_snapshot_id is None
    assert event.current_snapshot_id == result.snapshot.id
    assert event.space_id == space.id
    assert event.entity_id == observation.entity_id
    assert event.confidence == pytest.approx(0.93)
    assert event.source == EventSource.RULE_BASELINE
    assert event.is_active is True
    assert "不代表物体刚刚出现" in event.description
    assert event.details["not_just_appeared"] is True
    assert event.details["current_observation_id"] == str(observation.id)

    evidence = app.query_service.get_event_evidence(event.id, space.id)
    assert len(evidence) == 1
    assert evidence[0].role == "current"
    assert evidence[0].snapshot_id == result.snapshot.id
    assert evidence[0].observation_id == observation.id
    assert evidence[0].bounding_box == observation.bounding_box
    assert evidence[0].image_path == result.snapshot.image_path
    assert (settings.image_dir / evidence[0].image_path).is_file()
    assert "evidence_by_event" not in event.model_dump()

    # 对照检查：同一实体在下一版本再次出现且位置未变时，不是再次“首次观测”。
    second = harness.save(space.id, [make_object("白色水杯", "cup", (0.1, 0.2, 0.3, 0.5))])
    event2 = _event(second, ChangeEventType.UNCHANGED)
    assert event2.previous_snapshot_id == result.snapshot.id
    assert event2.current_snapshot_id == second.snapshot.id


def test_fixed_view_moved_and_unchanged_by_normalized_center_distance(space, harness, app, settings):
    cup = make_object("白色水杯", "cup", (0.10, 0.10, 0.20, 0.20), 0.95)
    mouse = make_object("黑色鼠标", "mouse", (0.65, 0.45, 0.75, 0.55), 0.91)
    first = harness.save(space.id, [cup, mouse])
    moved_cup = make_object("白色水杯", "cup", (0.60, 0.60, 0.70, 0.70), 0.90)
    steady_mouse = make_object("黑色鼠标", "mouse", (0.655, 0.45, 0.755, 0.55), 0.89)
    second = harness.save(space.id, [moved_cup, steady_mouse])
    cup_entity = first.observations[0].entity_id
    mouse_entity = first.observations[1].entity_id
    assert second.observations[0].entity_id == cup_entity
    assert second.observations[1].entity_id == mouse_entity

    moved = _event(second, ChangeEventType.MOVED, cup_entity)
    unchanged = _event(second, ChangeEventType.UNCHANGED, mouse_entity)
    distance = math.dist((0.65, 0.65), (0.15, 0.15))
    assert moved.details["distance"] == pytest.approx(distance, abs=1e-6)
    assert moved.details["threshold"] == pytest.approx(0.05)
    assert moved.details["is_3d_displacement"] is False
    assert moved.details["coordinate_space"] == "normalized_image_2d"
    assert moved.confidence == pytest.approx(min(0.95, 0.90))
    assert "归一化" in moved.description and "不是现实世界三维位移" in moved.description
    assert unchanged.details["distance"] == pytest.approx(0.005, abs=1e-8)
    assert unchanged.confidence == pytest.approx(min(0.91, 0.89))
    assert "未超过阈值" in unchanged.description
    # 被移动的阈值边界：距离 > 阈值才是 MOVED；此处 0.005 <= 0.05。

    for event, expected_roles in ((moved, ["previous", "current"]), (unchanged, ["previous", "current"])):
        evidence = app.query_service.get_event_evidence(event.id, space.id)
        assert [item.role for item in evidence] == expected_roles
        assert evidence[0].snapshot_id == first.snapshot.id
        assert evidence[1].snapshot_id == second.snapshot.id
        assert evidence[0].image_path == first.snapshot.image_path
        assert evidence[1].image_path == second.snapshot.image_path
        assert all((settings.image_dir / item.image_path).is_file() for item in evidence)
        assert evidence[0].bounding_box == event_evidence_box(first, evidence[0].observation_id)
        assert evidence[1].bounding_box == event_evidence_box(second, evidence[1].observation_id)


def event_evidence_box(result, observation_id):
    return next(item.bounding_box for item in result.observations if item.id == observation_id)


def test_movement_threshold_is_configurable(tmp_path):
    settings = Settings(data_dir=tmp_path / "threshold", data_mode="real", move_threshold=0.8)
    strict = Settings(data_dir=tmp_path / "strict", data_mode="real", move_threshold=0.01)
    for configured, expected in ((settings, ChangeEventType.UNCHANGED), (strict, ChangeEventType.MOVED)):
        app = build_container(configured)
        try:
            space = app.space_service.create_space("阈值测试")
            harness = Harness(app)
            first = harness.save(space.id, [make_object("白色水杯", "cup", (0.1, 0.1, 0.2, 0.2))])
            second = harness.save(space.id, [make_object("白色水杯", "cup", (0.6, 0.6, 0.7, 0.7))])
            event = _event(second, expected, first.observations[0].entity_id)
            assert event.details["distance"] == pytest.approx(math.sqrt(0.5), abs=1e-6)
            assert event.details["threshold"] == configured.move_threshold
        finally:
            app.close()


def test_not_observed_is_not_removal_and_keeps_original_evidence(space, harness, app, settings):
    keys_box = (0.80, 0.30, 0.92, 0.45)
    cup_box = (0.10, 0.20, 0.23, 0.62)
    first = harness.save(
        space.id,
        [make_object("银色钥匙", "keys", keys_box, 0.88), make_object("白色水杯", "cup", cup_box, 0.95)],
    )
    keys_entity = next(
        item.entity_id for item in first.observations if item.label == "银色钥匙"
    )
    second = harness.save(space.id, [make_object("白色水杯", "cup", (0.12, 0.20, 0.25, 0.62))])
    event = _event(second, ChangeEventType.NOT_OBSERVED, keys_entity)
    assert event.previous_snapshot_id == first.snapshot.id
    assert event.current_snapshot_id == second.snapshot.id
    assert event.confidence == 1.0
    assert event.details["absence_is_not_removal"] is True
    assert "未观测不等于不存在" in event.description
    assert "不能据此判定物体已被移除" in event.description
    evidence = app.query_service.get_event_evidence(event.id, space.id)
    assert [item.role for item in evidence] == ["previous"]
    assert evidence[0].snapshot_id == first.snapshot.id
    assert evidence[0].bounding_box == keys_box
    assert (settings.image_dir / evidence[0].image_path).read_bytes() == (
        settings.image_dir / first.snapshot.image_path
    ).read_bytes()

    # 连续第二个版本仍未观测到钥匙：仍然保留“本次未观测”的记录，
    # 证据指向最近一次历史观测，而不是静默消失或推断为已移除。
    third = harness.save(space.id, [make_object("白色水杯", "cup", (0.12, 0.20, 0.25, 0.62))])
    event3 = _event(third, ChangeEventType.NOT_OBSERVED, keys_entity)
    assert event3.details["also_absent_in_previous_snapshot"] is True
    assert event3.details["absence_is_not_removal"] is True
    evidence3 = app.query_service.get_event_evidence(event3.id, space.id)
    assert [item.role for item in evidence3] == ["last_observed"]
    assert evidence3[0].snapshot_id == first.snapshot.id
    assert evidence3[0].bounding_box == keys_box
    histories = app.query_service.search(space.id, "银色钥匙")
    assert len(histories) == 1
    assert histories[0].last_observed_at == first.observations[0].observed_at
    # 该实体在 v2、v3 都没有已关联观测：两条未观测记录（不把 v1 当未观测）。
    assert [record.snapshot.version_number for record in histories[0].not_observed_records] == [2, 3]


def test_reappeared_after_absence_then_unchanged_after_presence(space, harness, app):
    keys_box = (0.80, 0.30, 0.92, 0.45)
    first = harness.save(
        space.id,
        [make_object("银色钥匙", "keys", keys_box), make_object("白色水杯", "cup", (0.10, 0.20, 0.23, 0.62))],
    )
    keys_entity = next(item.entity_id for item in first.observations if item.label == "银色钥匙")
    second = harness.save(space.id, [make_object("白色水杯", "cup", (0.12, 0.20, 0.25, 0.62))])
    assert _event(second, ChangeEventType.NOT_OBSERVED, keys_entity)
    third = harness.save(
        space.id,
        [make_object("银色钥匙", "keys", (0.82, 0.62, 0.94, 0.77)), make_object("白色水杯", "cup", (0.12, 0.20, 0.25, 0.62))],
    )
    keys_obs_v3 = next(item for item in third.observations if item.label == "银色钥匙")
    assert keys_obs_v3.entity_id == keys_entity
    reappeared = _event(third, ChangeEventType.REAPPEARED, keys_entity)
    assert reappeared.current_snapshot_id == third.snapshot.id
    assert reappeared.previous_snapshot_id == second.snapshot.id
    assert "再次被记录" in reappeared.description
    assert "不代表它期间的位置或状态" in reappeared.description
    evidence = app.query_service.get_event_evidence(reappeared.id, space.id)
    assert [item.role for item in evidence] == ["last_observed", "current"]
    assert evidence[0].snapshot_id == first.snapshot.id
    assert evidence[0].bounding_box == keys_box
    assert evidence[1].snapshot_id == third.snapshot.id
    assert evidence[1].bounding_box == (0.82, 0.62, 0.94, 0.77)

    # 下一版本钥匙仍在（即使位置变了也只做位置比较），不再重复 REAPPEARED。
    fourth = harness.save(
        space.id,
        [make_object("银色钥匙", "keys", (0.82, 0.62, 0.94, 0.77)), make_object("白色水杯", "cup", (0.12, 0.20, 0.25, 0.62))],
    )
    events = [event for event in fourth.events if event.entity_id == keys_entity]
    assert [event.event_type for event in events] == [ChangeEventType.UNCHANGED]


@pytest.mark.parametrize(
    ("view_type", "view_id", "reason_fragment"),
    [
        (ViewType.FREE, "side-handheld", "当前版本不是固定机位"),
        (ViewType.FIXED, "desk-left", "固定机位标识不同"),
    ],
)
def test_view_mismatch_returns_uncertain_instead_of_moved_or_unchanged(
    space, harness, app, view_type, view_id, reason_fragment
):
    first = harness.save(space.id, [make_object("白色水杯", "cup", (0.10, 0.10, 0.20, 0.20))], view_id="desk-front")
    second = harness.save(
        space.id,
        [make_object("白色水杯", "cup", (0.70, 0.70, 0.80, 0.80))],
        view_type=view_type,
        view_id=view_id,
    )
    entity_id = first.observations[0].entity_id
    assert second.observations[0].entity_id == entity_id
    events = second.events
    assert len(events) == 1
    event = events[0]
    assert event.event_type == ChangeEventType.UNCERTAIN
    assert event.details["reason_code"] == "VIEW_NOT_COMPARABLE"
    assert reason_fragment in event.details["reason"]
    assert "无法可靠判断" in event.description
    assert "不代表物体未移动" in event.description
    assert event.details["is_3d_displacement"] is False
    assert event.confidence == pytest.approx(0.9)
    evidence = app.query_service.get_event_evidence(event.id, space.id)
    assert [item.role for item in evidence] == ["previous", "current"]
    assert evidence[0].snapshot_id == first.snapshot.id
    assert evidence[1].snapshot_id == second.snapshot.id


def test_first_observed_for_new_object_in_later_version_has_previous_snapshot_reference(space, harness):
    first = harness.save(space.id, [make_object("白色水杯", "cup")])
    second = harness.save(
        space.id,
        [make_object("白色水杯", "cup", (0.2, 0.2, 0.4, 0.5)), make_object("棕色钱包", "wallet", (0.6, 0.6, 0.8, 0.8))],
    )
    cup_entity = first.observations[0].entity_id
    wallet_obs = next(item for item in second.observations if item.label == "棕色钱包")
    first_event = _event(second, ChangeEventType.FIRST_OBSERVED, wallet_obs.entity_id)
    assert first_event.previous_snapshot_id == first.snapshot.id
    assert first_event.current_snapshot_id == second.snapshot.id
    assert "不代表物体刚刚出现" in first_event.description


def test_comparison_reuses_persisted_events_without_duplicates(space, harness, app):
    first = harness.save(space.id, [make_object("白色水杯", "cup", (0.10, 0.10, 0.20, 0.20))])
    second = harness.save(
        space.id,
        [make_object("白色水杯", "cup", (0.60, 0.60, 0.70, 0.70)), make_object("黑色鼠标", "mouse", (0.3, 0.3, 0.4, 0.5))],
    )
    with app.database.session_scope() as session:
        before = session.scalar(select(func.count()).select_from(ChangeEventRow))
    result1 = app.query_service.compare_versions(space.id, first.snapshot.id, second.snapshot.id)
    result2 = app.query_service.compare_versions(space.id, first.snapshot.id, second.snapshot.id)
    assert result1.diff.reused_existing is True
    assert result2.diff.reused_existing is True
    assert {event.id for event in result1.diff.events} == {event.id for event in second.events}
    assert {event.id for event in result2.diff.events} == {event.id for event in result1.diff.events}
    assert len(result1.diff.evidence_for(result1.diff.events[0].id)) >= 1
    with app.database.session_scope() as session:
        after = session.scalar(select(func.count()).select_from(ChangeEventRow))
    assert after == before

    # 非相邻版本对首次比较时按需持久化，重复查看复用同一批事件与证据。
    third = harness.save(space.id, [make_object("白色水杯", "cup", (0.10, 0.10, 0.20, 0.20))])
    cross1 = app.query_service.compare_versions(space.id, first.snapshot.id, third.snapshot.id)
    cross2 = app.query_service.compare_versions(space.id, first.snapshot.id, third.snapshot.id)
    assert cross1.diff.reused_existing is False
    assert cross2.diff.reused_existing is True
    assert {event.id for event in cross1.diff.events} == {event.id for event in cross2.diff.events}
    # v1 与 v3 中水杯回到同一画面位置（UNCHANGED），而中间版本出现过的鼠标在
    # v1 与 v3 都没有被观测到，按当前对比口径是 NOT_OBSERVED。
    assert any(event.event_type == ChangeEventType.UNCHANGED for event in cross1.diff.events)
    assert any(event.event_type == ChangeEventType.NOT_OBSERVED for event in cross1.diff.events)
    assert app.query_service.compare_versions(space.id, first.snapshot.id, second.snapshot.id).diff.events
    with app.database.session_scope() as session:
        evidence_count = session.scalar(select(func.count()).select_from(EvidenceRow))
    assert evidence_count >= 4


def test_reversed_same_or_cross_space_comparison_is_rejected(space, harness, app):
    first = harness.save(space.id, [make_object("白色水杯", "cup")])
    second = harness.save(space.id, [make_object("白色水杯", "cup", (0.2, 0.2, 0.4, 0.4))])
    from chronospace.errors import ConflictError, NotFoundError

    with pytest.raises(ConflictError, match="早于|小于"):
        app.query_service.compare_versions(space.id, second.snapshot.id, first.snapshot.id)
    with pytest.raises(ConflictError, match="同一版本"):
        app.query_service.compare_versions(space.id, first.snapshot.id, first.snapshot.id)

    other = app.space_service.create_space("另一个空间")
    foreign = harness.save(other.id, [make_object("白色水杯", "cup")], image_bytes=make_image(999))
    with pytest.raises(NotFoundError):
        app.query_service.compare_versions(space.id, first.snapshot.id, foreign.snapshot.id)


def test_non_consecutive_comparison_does_not_pollute_default_timeline_or_dashboard(space, harness, app):
    first = harness.save(space.id, [make_object("白色水杯", "cup", (0.10, 0.10, 0.20, 0.20))])
    second = harness.save(space.id, [make_object("白色水杯", "cup", (0.60, 0.60, 0.70, 0.70))])
    third = harness.save(space.id, [make_object("白色水杯", "cup", (0.10, 0.10, 0.20, 0.20))])
    consecutive_ids = {event.id for event in third.events}
    assert [event.event_type for event in third.events] == [ChangeEventType.MOVED]

    # 用户额外比较 v1 与 v3：得到一个独立的非相邻版本对事件（水杯位置回到 v1 处）。
    cross = app.query_service.compare_versions(space.id, first.snapshot.id, third.snapshot.id)
    cross_ids = {event.id for event in cross.diff.events}
    assert [event.event_type for event in cross.diff.events] == [ChangeEventType.UNCHANGED]
    assert cross_ids.isdisjoint(consecutive_ids)

    # 时间线和仪表盘仍只展示“上一个版本 → 本版本”的连续事件，不混入额外版本对。
    timeline = app.query_service.timeline(space.id, third.snapshot.id)
    assert {event.id for event in timeline.events} == consecutive_ids
    dashboard = app.query_service.dashboard(space.id)
    assert {event.id for event in dashboard.latest_events} == consecutive_ids

    # 额外版本对仍然可以在“版本对比”中按所选版本对取回。
    again = app.query_service.compare_versions(space.id, first.snapshot.id, third.snapshot.id)
    assert again.diff.reused_existing is True
    assert {event.id for event in again.diff.events} == cross_ids
