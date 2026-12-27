"""实体历史、未观测记录、同名实体歧义、人工关联修正与证据追溯。"""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import func, select
from PIL import Image

from chronospace.domain.enums import MatchingMethod, MatchingStatus
from chronospace.errors import InvalidAssociationError, NotFoundError
from chronospace.storage.models import ChangeEventRow, EvidenceRow
from tests.support import make_object


def _histories(app, space_id, query):
    return app.query_service.search(space_id, query)


def test_entity_history_positions_not_observed_and_last_observed_not_current(space, harness, app, settings):
    first = harness.save(space.id, [make_object("白色水杯", "cup", (0.10, 0.20, 0.23, 0.62))])
    entity_id = first.observations[0].entity_id
    second = harness.save(space.id, [make_object("黑色鼠标", "mouse", (0.60, 0.50, 0.70, 0.65))])
    third = harness.save(space.id, [make_object("白色水杯", "cup", (0.68, 0.18, 0.81, 0.60))])
    history = _histories(app, space.id, "白色水杯")
    assert len(history) == 1
    cup = history[0]
    assert cup.entity.id == entity_id
    assert [record.snapshot.version_number for record in cup.observations] == [1, 3]
    assert [record.observation.bounding_box for record in cup.observations] == [
        (0.10, 0.20, 0.23, 0.62),
        (0.68, 0.18, 0.81, 0.60),
    ]
    assert cup.first_observed_at == first.observations[0].observed_at
    assert cup.last_observed_at == third.observations[0].observed_at
    assert cup.last_observed_position == pytest.approx((0.745, 0.39))
    assert [record.snapshot.version_number for record in cup.not_observed_records] == [2]
    assert "未观测不等于不存在" in cup.not_observed_records[0].note
    assert "不代表已被移除" in cup.not_observed_records[0].note

    summary = app.query_service.search_summaries(space.id, "白色水杯")[0]
    assert summary.current_position_known is False
    assert summary.current_position is None
    assert summary.last_observed_position == pytest.approx((0.745, 0.39))
    assert summary.observation_count == 2
    # “最后观测位置”与“当前位置”在模型中是两个不同概念。
    assert summary.current_position != summary.last_observed_position

    # 每条历史观测的证据即对应版本原始照片与原始检测框，并且文件真实存在。
    for record in cup.observations:
        image_path = settings.image_dir / record.snapshot.image_path
        assert image_path.is_file()
        with Image.open(image_path) as image:
            assert image.size[0] > 0 and image.size[1] > 0
        assert record.center == pytest.approx(
            (
                (record.observation.bounding_box[0] + record.observation.bounding_box[2]) / 2,
                (record.observation.bounding_box[1] + record.observation.bounding_box[3]) / 2,
            )
        )

    # 部分名称、空查询与大小写/全半角规范化。
    assert [item.entity.id for item in _histories(app, space.id, "水杯")] == [entity_id]
    assert len(_histories(app, space.id, "")) == 2
    assert _histories(app, space.id, "不存在") == ()
    assert [item.entity.name for item in _histories(app, space.id, "  水杯  ")] == ["白色水杯"]


def test_multiple_same_name_observations_stay_ambiguous_until_manual_resolution(space, harness, app):
    first = harness.save(
        space.id,
        [
            make_object("白色水杯", "cup", (0.10, 0.20, 0.23, 0.62), attributes={"color": "white"}),
            make_object("白色水杯", "cup", (0.60, 0.20, 0.73, 0.62), attributes={"color": "white"}),
        ],
    )
    assert first.new_entity_ids == ()
    assert first.events == ()
    assert first.unresolved_count == 2
    assert [item.matching_status for item in first.observations] == [
        MatchingStatus.AMBIGUOUS,
        MatchingStatus.AMBIGUOUS,
    ]
    assert all(item.entity_id is None for item in first.observations)
    assert app.query_service.search(space.id, "白色水杯") == ()
    assert app.query_service.dashboard(space.id).entity_count == 0
    with app.database.session_scope() as session:
        from chronospace.storage.repositories import Repositories

        repos = Repositories(session)
        # 即使没有任何事件，版本对也必须被登记，才能在未来人工确认身份后重算。
        assert repos.diff_runs.list_by_space(space.id) == [(None, first.snapshot.id)]
        assert repos.events.list_by_space(space.id, active_only=False) == []
    detail = app.query_service.timeline(space.id, first.snapshot.id)
    assert len(detail.observations) == 2
    assert all(len(detail.association_histories[item.id]) == 1 for item in detail.observations)
    first_obs, second_obs = first.observations
    assert first_obs.matching_candidates == ()
    assert "同名同类别" in detail.association_histories[first_obs.id][0].reason

    # 人工选择暂缓关联：不创建实体、不推断变化事件，但追加关联历史。
    deferred = app.observation_service.resolve_observation(
        space.id, first_obs.id, action="defer", reason="现在无法判断，先保留未关联"
    )
    assert deferred.entity_id is None
    assert deferred.matching_status == MatchingStatus.DEFERRED
    assert deferred.matching_method == MatchingMethod.NONE
    assert deferred.matching_confidence is None
    assert app.query_service.search(space.id, "白色水杯") == ()
    assert app.query_service.timeline(space.id, first.snapshot.id).events == ()
    detail = app.query_service.timeline(space.id, first.snapshot.id)
    assert len(detail.association_histories[first_obs.id]) == 2
    assert detail.association_histories[first_obs.id][-1].previous_status == MatchingStatus.AMBIGUOUS
    assert detail.association_histories[first_obs.id][-1].new_status == MatchingStatus.DEFERRED
    assert detail.association_histories[first_obs.id][-1].reason == "现在无法判断，先保留未关联"

    # 为第一条观测人工创建新实体：此前没有事件的版本对被重算并出现首次观测事件。
    resolved_first = app.observation_service.resolve_observation(
        space.id, first_obs.id, action="create_new", reason="这是左边的杯子"
    )
    first_entity = resolved_first.entity_id
    assert first_entity is not None
    assert resolved_first.matching_status == MatchingStatus.MANUAL_CONFIRMED
    assert resolved_first.matching_confidence == 1.0
    assert resolved_first.matching_method == MatchingMethod.MANUAL
    detail = app.query_service.timeline(space.id, first.snapshot.id)
    assert [event.event_type.value for event in detail.events] == ["first_observed"]
    old_event_id = detail.events[0].id
    assert detail.events[0].entity_id == first_entity
    assert len(detail.association_histories[first_obs.id]) == 3
    assert detail.association_histories[first_obs.id][-1].previous_status == MatchingStatus.DEFERRED
    assert detail.association_histories[first_obs.id][-1].new_status == MatchingStatus.MANUAL_CONFIRMED

    # 为第二条观测创建另一个同名实体：两个身份独立，旧事件保留为非活动历史。
    resolved_second = app.observation_service.resolve_observation(
        space.id, second_obs.id, action="create_new", reason="这是右边的杯子，与左边不是同一个实体"
    )
    second_entity = resolved_second.entity_id
    assert second_entity is not None
    assert second_entity != first_entity
    detail = app.query_service.timeline(space.id, first.snapshot.id)
    assert len(detail.events) == 2
    assert {event.entity_id for event in detail.events} == {first_entity, second_entity}
    assert all(event.event_type.value == "first_observed" for event in detail.events)
    assert old_event_id not in {event.id for event in detail.events}
    with app.database.session_scope() as session:
        old_event = session.get(ChangeEventRow, str(old_event_id))
        assert old_event is not None
        assert old_event.is_active is False
        assert old_event.superseded_at is not None
        old_evidence_count = session.scalar(
            select(func.count()).select_from(EvidenceRow).where(
                EvidenceRow.change_event_id == str(old_event_id)
            )
        )
        assert old_evidence_count == 1
        active_count = session.scalar(
            select(func.count()).select_from(ChangeEventRow).where(
                ChangeEventRow.space_id == str(space.id), ChangeEventRow.is_active.is_(True)
            )
        )
        assert active_count == 2
    assert len(app.query_service.get_event_evidence(old_event_id, space.id)) == 1

    histories = detail.association_histories
    assert len(histories[first_obs.id]) == 3
    assert len(histories[second_obs.id]) == 2
    assert histories[second_obs.id][-1].new_entity_id == second_entity
    results = _histories(app, space.id, "白色水杯")
    assert len(results) == 2
    assert {item.entity.id for item in results} == {first_entity, second_entity}
    assert len({item.entity.id for item in results}) == 2
    assert all(item.entity.name == "白色水杯" and item.entity.category == "cup" for item in results)
    assert all(item.entity.attributes.get("color") == "white" for item in results)
    assert all(item.entity.created_at is not None for item in results)
    # 两个同名实体都只有各自的一条历史观测，位置分别保留原始检测框。
    assert {item.entity.id: item.observations[0].observation.bounding_box for item in results} == {
        first_entity: (0.10, 0.20, 0.23, 0.62),
        second_entity: (0.60, 0.20, 0.73, 0.62),
    }


def test_manual_rebinding_keeps_old_inference_and_history(space, harness, app):
    first = harness.save(
        space.id,
        [
            make_object("白色水杯", "cup", (0.10, 0.10, 0.20, 0.20)),
            make_object("黑色鼠标", "mouse", (0.70, 0.70, 0.80, 0.80)),
        ],
    )
    old_cup_entity = first.observations[0].entity_id
    mouse_entity = first.observations[1].entity_id
    second = harness.save(space.id, [make_object("白色水杯", "cup", (0.60, 0.60, 0.70, 0.70))])
    v2_obs = second.observations[0]
    assert v2_obs.entity_id == old_cup_entity
    assert v2_obs.matching_status == MatchingStatus.MATCHED
    old_moved = next(
        event for event in second.events
        if event.event_type.value == "moved" and event.entity_id == old_cup_entity
    )
    v1_first_ids = {event.id for event in first.events}

    resolved = app.observation_service.resolve_observation(
        space.id,
        v2_obs.id,
        action="create_new",
        reason="人工复核：这是另一只杯子，不应沿用旧身份",
    )
    new_cup_entity = resolved.entity_id
    assert new_cup_entity is not None and new_cup_entity != old_cup_entity
    assert resolved.matching_status == MatchingStatus.MANUAL_CONFIRMED
    assert resolved.matching_method == MatchingMethod.MANUAL
    assert resolved.matching_confidence == 1.0
    assert resolved.label == "白色水杯"
    assert resolved.bounding_box == (0.60, 0.60, 0.70, 0.70)
    assert resolved.matching_candidates == ()

    compare = app.query_service.compare_versions(space.id, first.snapshot.id, second.snapshot.id)
    # 人工改绑发生时，业务服务已经重算过受影响的版本对；这里读到的是重算后的活动事件。
    assert compare.diff.reused_existing is True
    active_by_entity = {event.entity_id: event for event in compare.diff.events}
    assert set(active_by_entity) == {old_cup_entity, mouse_entity, new_cup_entity}
    assert active_by_entity[old_cup_entity].event_type.value == "not_observed"
    assert active_by_entity[mouse_entity].event_type.value == "not_observed"
    assert active_by_entity[new_cup_entity].event_type.value == "first_observed"
    assert all(event.id != old_moved.id for event in compare.diff.events)

    # 旧推断没有被删除或静默覆盖：仍可查到正文、证据与非活动标记。
    with app.database.session_scope() as session:
        old_row = session.get(ChangeEventRow, str(old_moved.id))
        assert old_row is not None and old_row.is_active is False
        assert old_row.superseded_at is not None
        assert old_row.description == old_moved.description
    old_evidence = app.query_service.get_event_evidence(old_moved.id, space.id)
    assert len(old_evidence) == 2
    assert {item.role for item in old_evidence} == {"previous", "current"}

    # v1 的事件没有被 touched，v2 仍只有 3 条活动事件；总数包含旧推断。
    v1_detail = app.query_service.timeline(space.id, first.snapshot.id)
    assert {event.id for event in v1_detail.events} == v1_first_ids
    v2_detail = app.query_service.timeline(space.id, second.snapshot.id)
    assert len(v2_detail.events) == 3
    history = v2_detail.association_histories[v2_obs.id]
    assert len(history) == 2
    last_change = history[-1]
    assert last_change.previous_entity_id == old_cup_entity
    assert last_change.new_entity_id == new_cup_entity
    assert last_change.previous_status == MatchingStatus.MATCHED
    assert last_change.new_status == MatchingStatus.MANUAL_CONFIRMED
    assert last_change.previous_method == MatchingMethod.BASELINE_RULE
    assert last_change.new_method == MatchingMethod.MANUAL
    assert last_change.reason == "人工复核：这是另一只杯子，不应沿用旧身份"
    assert last_change.actor == "user"

    histories = _histories(app, space.id, "白色水杯")
    assert len(histories) == 2
    by_id = {item.entity.id: item for item in histories}
    assert set(by_id) == {old_cup_entity, new_cup_entity}
    assert [record.snapshot.version_number for record in by_id[old_cup_entity].observations] == [1]
    assert [record.snapshot.version_number for record in by_id[new_cup_entity].observations] == [2]
    assert by_id[old_cup_entity].last_observed_at == first.observations[0].observed_at
    assert by_id[new_cup_entity].first_observed_at == second.observations[0].observed_at
    assert by_id[new_cup_entity].entity.name == "白色水杯"
    assert by_id[new_cup_entity].entity.id != by_id[old_cup_entity].entity.id

    # 再次执行同一人工决策应是幂等的，不重复追加关联历史。
    again = app.observation_service.resolve_observation(
        space.id, v2_obs.id, action="bind_existing", entity_id=new_cup_entity
    )
    assert again == resolved
    assert len(app.query_service.timeline(space.id, second.snapshot.id).association_histories[v2_obs.id]) == 2


def test_manual_bind_existing_recomputes_event_and_clears_ambiguity(space, harness, app):
    first = harness.save(space.id, [make_object("白色水杯", "cup", (0.10, 0.10, 0.20, 0.20))])
    entity_id = first.observations[0].entity_id
    second = harness.save(
        space.id,
        [
            make_object("白色水杯", "cup", (0.60, 0.60, 0.70, 0.70)),
            make_object("白色水杯", "cup", (0.30, 0.30, 0.40, 0.40)),
        ],
    )
    assert all(item.entity_id is None for item in second.observations)
    assert all(item.matching_status == MatchingStatus.AMBIGUOUS for item in second.observations)
    assert [event.event_type.value for event in second.events] == ["not_observed"]
    assert all(set(item.matching_candidates) == {entity_id} for item in second.observations)
    target_obs = second.observations[0]
    before = app.query_service.compare_versions(space.id, first.snapshot.id, second.snapshot.id)
    old_not_observed = before.diff.events[0]

    resolved = app.observation_service.resolve_observation(
        space.id, target_obs.id, action="bind_existing", entity_id=entity_id, reason="人工确认是同一只杯子"
    )
    assert resolved.entity_id == entity_id
    assert resolved.matching_status == MatchingStatus.MANUAL_CONFIRMED
    assert resolved.matching_method == MatchingMethod.MANUAL
    assert resolved.matching_confidence == 1.0
    assert resolved.matching_candidates == ()
    after = app.query_service.compare_versions(space.id, first.snapshot.id, second.snapshot.id)
    assert len(after.diff.events) == 1
    event = after.diff.events[0]
    assert event.entity_id == entity_id
    assert event.event_type.value == "moved"
    assert event.id != old_not_observed.id
    assert after.diff.unresolved_current_observations == (second.observations[1],)
    timeline = app.query_service.timeline(space.id, second.snapshot.id)
    history = timeline.association_histories[target_obs.id]
    assert len(history) == 2
    assert history[-1].previous_entity_id is None
    assert history[-1].new_entity_id == entity_id
    assert history[-1].previous_status == MatchingStatus.AMBIGUOUS
    assert history[-1].new_status == MatchingStatus.MANUAL_CONFIRMED
    assert history[-1].previous_confidence is None
    assert history[-1].new_confidence == 1.0
    assert history[-1].reason == "人工确认是同一只杯子"
    # 另一个同名观测仍保持未关联，不能因为一次人工确认而被一起绑定。
    other_observation = next(
        item for item in timeline.observations if item.id == second.observations[1].id
    )
    assert other_observation.entity_id is None
    assert other_observation.matching_status == MatchingStatus.AMBIGUOUS


def test_association_validation_and_bad_actions(space, harness, app):
    first = harness.save(space.id, [make_object("白色水杯", "cup")])
    observation = first.observations[0]
    with pytest.raises(InvalidAssociationError, match="已经关联实体"):
        app.observation_service.resolve_observation(space.id, observation.id, action="defer")
    with pytest.raises(InvalidAssociationError, match="目标实体不存在"):
        from uuid import uuid4

        app.observation_service.resolve_observation(
            space.id, observation.id, action="bind_existing", entity_id=uuid4()
        )
    with pytest.raises(InvalidAssociationError, match="关联说明"):
        app.observation_service.resolve_observation(
            space.id, observation.id, action="bind_existing", entity_id=observation.entity_id, reason="x" * 301
        )
    with pytest.raises(InvalidAssociationError, match="请选择"):
        app.observation_service.resolve_observation(space.id, observation.id, action="bind_existing", entity_id=None)
    assert app.query_service.timeline(space.id, first.snapshot.id).selected.id == first.snapshot.id
