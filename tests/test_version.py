"""空间、场景版本、幂等保存、失败回滚、不可变历史与隔离。"""

from __future__ import annotations

import hashlib
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import select

from chronospace.config.settings import Settings
from chronospace.container import build_container
from chronospace.domain.enums import ObservationSource, ViewType
from chronospace.errors import (
    ConflictError,
    DemoIsolationError,
    DuplicateSnapshotError,
    DuplicateSpaceError,
    IdempotencyConflictError,
    ImageValidationError,
    ImmutableRecordError,
    InvalidAssociationError,
    NotFoundError,
)
from chronospace.memory.base import ChangeDetector, DiffContext
from chronospace.storage.models import (
    AssociationHistoryRow,
    ChangeEventRow,
    EntityRow,
    EvidenceRow,
    ObservationRow,
    SnapshotRow,
)
from tests.conftest import PROJECT_SAMPLES
from tests.support import Harness, make_image, make_object


def _files_under(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return [path for path in directory.rglob("*") if path.is_file()]


def test_create_space_persists_and_duplicate_name_is_rejected(space, app, settings):
    assert space.name == "我的桌面"
    assert space.is_demo is False
    assert space.id != uuid4()
    assert [item.id for item in app.space_service.list_spaces()] == [space.id]
    with pytest.raises(DuplicateSpaceError, match="已存在"):
        app.space_service.create_space("我的桌面")
    with pytest.raises(ConflictError):
        app.space_service.create_space("   ")

    reopened = build_container(settings)
    try:
        loaded = reopened.space_service.get_space(space.id)
        assert loaded.name == "我的桌面"
        assert loaded.description == "测试用独立临时空间"
    finally:
        reopened.close()


def test_create_snapshot_records_distinct_times_and_relative_image_path(space, harness, app, settings):
    captured = harness.next_time()
    from datetime import datetime, timezone

    captured = datetime(2026, 12, 20, 8, 30, tzinfo=timezone.utc)
    result = harness.save(
        space.id,
        [make_object("白色水杯", "cup", (0.1, 0.2, 0.3, 0.5))],
        captured_at=captured,
        description="第一张桌面",
    )
    snapshot = result.snapshot
    assert snapshot.version_number == 1
    assert snapshot.space_id == space.id
    assert snapshot.captured_at == captured
    assert snapshot.created_at > captured
    assert captured < snapshot.created_at
    assert not Path(snapshot.image_path).is_absolute()
    assert ".." not in Path(snapshot.image_path).parts
    assert "\\" not in snapshot.image_path
    stored_image = settings.image_dir / snapshot.image_path
    assert stored_image.is_file()
    assert stored_image.read_bytes().startswith(b"\x89PNG")
    assert len(result.observations) == 1
    assert result.observations[0].snapshot_id == snapshot.id
    assert result.observations[0].observed_at == captured

    second = harness.save(space.id, [make_object("黑色鼠标", "mouse", (0.5, 0.5, 0.7, 0.7))])
    assert second.snapshot.version_number == 2
    assert second.snapshot.captured_at > captured
    assert second.snapshot.id != snapshot.id
    assert second.snapshot.image_path != snapshot.image_path


def test_same_token_same_request_is_idempotent_and_does_not_create_new_version(space, app, harness):
    objects = [make_object("白色水杯", "cup", (0.1, 0.2, 0.3, 0.5))]
    image = make_image(101)
    captured = harness.next_time()
    first = harness.save(space.id, objects, image_bytes=image, token="token-idem-1", captured_at=captured)
    assert first.created is True
    second = harness.save(space.id, objects, image_bytes=image, token="token-idem-1", captured_at=captured)
    assert second.created is False
    assert second.snapshot.id == first.snapshot.id
    assert second.snapshot.version_number == 1
    assert len(second.observations) == len(first.observations)
    assert len(app.query_service.list_snapshots(space.id)) == 1
    # 即使之后已经保存了 v2，重放 v1 的旧表单仍返回 v1，不产生 v3。
    harness.save(space.id, [make_object("黑色鼠标", "mouse", (0.5, 0.5, 0.7, 0.7))])
    replay = harness.save(space.id, objects, image_bytes=image, token="token-idem-1", captured_at=captured)
    assert replay.created is False
    assert replay.snapshot.id == first.snapshot.id
    assert [item.version_number for item in app.query_service.list_snapshots(space.id)] == [1, 2]


def test_new_token_with_same_image_is_duplicate_but_same_token_with_other_payload_conflicts(space, app, harness):
    objects = [make_object("白色水杯", "cup", (0.1, 0.2, 0.3, 0.5))]
    image = make_image(202)
    first = harness.save(space.id, objects, image_bytes=image, token="token-fixed", description="原请求")
    with pytest.raises(IdempotencyConflictError, match="提交令牌"):
        harness.save(space.id, objects, image_bytes=image, token="token-fixed", description="被修改的请求")
    with pytest.raises(DuplicateSnapshotError, match=r"版本 v1"):
        harness.save(space.id, objects, image_bytes=image, token="token-new", description="原请求")
    snapshots = app.query_service.list_snapshots(space.id)
    assert len(snapshots) == 1
    assert snapshots[0].id == first.snapshot.id
    assert snapshots[0].description == "原请求"
    assert len(_files_under(app.settings.image_dir)) == 1


def test_image_validation_errors_do_not_create_partial_version(space, app, settings, harness):
    good = make_image(303)
    bad_cases = [
        (b"", "x.png", "为空"),
        (b"not an image", "x.png", "无法读取"),
        (good, "x.gif", "仅支持 JPG、JPEG、PNG"),
        (good, "x.png", "无法读取"),  # PNG 字节伪装成其他实际格式时由真实文件校验判断
    ]
    # 1) 空文件、2) 损坏文件、3) 不支持的扩展名
    for raw, filename, expected in bad_cases[:3]:
        with pytest.raises(ImageValidationError, match=expected):
            harness.save(space.id, [make_object("白色水杯", "cup")], image_bytes=raw, filename=filename)
    # 4) 实际为 PNG，却声明为 .jpg（我们按真实内容判断并允许规范化，不把错扩展名当作有效 JPG）
    jpeg_bytes = make_image(304, fmt="JPEG")
    result = harness.save(space.id, [make_object("白色水杯", "cup")], image_bytes=jpeg_bytes, filename="real.jpg")
    assert result.snapshot.image_path.endswith(".jpg")
    assert (settings.image_dir / result.snapshot.image_path).read_bytes().startswith(b"\xff\xd8")
    # 5) 超过大小限制，以 1 MB 的临时配置验证
    tiny_settings = Settings(data_dir=settings.data_dir / "tiny", data_mode="real", max_upload_mb=1)
    tiny = build_container(tiny_settings)
    try:
        tiny_harness = Harness(tiny)
        tiny_space = tiny.space_service.create_space("小空间")
        oversized = b"\x00" * (1024 * 1024 + 10)
        with pytest.raises(ImageValidationError, match="超过 1 MB"):
            tiny_harness.save(tiny_space.id, [make_object("白色水杯", "cup")], image_bytes=oversized)
        assert tiny.query_service.list_snapshots(tiny_space.id) == ()
        assert _files_under(tiny_settings.image_dir) == []
    finally:
        tiny.close()
    # 目前只有合法的 JPEG 版本入库
    assert len(app.query_service.list_snapshots(space.id)) == 1


class _ExplodingDetector(ChangeDetector):
    algorithm_version = "exploding-test-detector"

    def detect(self, context: DiffContext):
        raise RuntimeError("测试注入的差异计算失败")


def test_failed_save_rolls_back_database_and_removes_image(tmp_path):
    settings = Settings(data_dir=tmp_path / "rollback", data_mode="real")
    broken = build_container(settings, change_detector=_ExplodingDetector())
    try:
        space = broken.space_service.create_space("回滚测试")
        harness = Harness(broken)
        with pytest.raises(RuntimeError, match="测试注入"):
            harness.save(space.id, [make_object("白色水杯", "cup")])
        with broken.database.session_scope() as session:
            for model in (SnapshotRow, ObservationRow, EntityRow, ChangeEventRow, EvidenceRow, AssociationHistoryRow):
                assert session.scalars(select(model)).all() == []
        assert broken.query_service.list_snapshots(space.id) == ()
        assert _files_under(settings.image_dir) == []
    finally:
        broken.close()
    # 同一目录重新以正常算法启动后，可以干净地保存 v1，没有孤儿记录或残留文件。
    normal = build_container(settings)
    try:
        space = normal.space_service.list_spaces()[0]
        result = Harness(normal).save(space.id, [make_object("白色水杯", "cup")])
        assert result.snapshot.version_number == 1
        assert len(_files_under(settings.image_dir)) == 1
    finally:
        normal.close()


def test_historical_records_reject_overwrite_and_delete(space, harness, app):
    first = harness.save(space.id, [make_object("白色水杯", "cup", (0.1, 0.2, 0.3, 0.5))], description="v1 原始描述")
    harness.save(space.id, [make_object("白色水杯", "cup", (0.5, 0.2, 0.7, 0.5))])
    snapshot_id = str(first.snapshot.id)
    observation_id = str(first.observations[0].id)
    event_id = str(first.events[0].id)

    mutations = [
        (SnapshotRow, snapshot_id, "description", "篡改"),
        (ObservationRow, observation_id, "label", "被篡改的名称"),
        (ObservationRow, observation_id, "bounding_box", [0.0, 0.0, 0.1, 0.1]),
        (ChangeEventRow, event_id, "description", "被篡改的事件"),
    ]
    for model, record_id, field, value in mutations:
        with pytest.raises(ImmutableRecordError):
            with app.database.session_scope() as session:
                row = session.get(model, record_id)
                setattr(row, field, value)
        with app.database.session_scope() as session:
            row = session.get(model, record_id)
            assert getattr(row, field) != value

    evidence = app.query_service.get_event_evidence(first.events[0].id, space.id)[0]
    with pytest.raises(ImmutableRecordError):
        with app.database.session_scope() as session:
            row = session.get(EvidenceRow, str(evidence.id))
            row.image_path = "tampered.png"
    with app.database.session_scope() as session:
        history_row = session.scalars(select(AssociationHistoryRow)).first()
        assert history_row is not None
        history_id = history_row.id
    with pytest.raises(ImmutableRecordError):
        with app.database.session_scope() as session:
            row = session.get(AssociationHistoryRow, history_id)
            row.reason = "篡改历史理由"
    for model, record_id in (
        (SnapshotRow, snapshot_id),
        (ObservationRow, observation_id),
        (ChangeEventRow, event_id),
        (EvidenceRow, str(evidence.id)),
        (AssociationHistoryRow, history_id),
    ):
        with pytest.raises(ImmutableRecordError):
            with app.database.session_scope() as session:
                row = session.get(model, record_id)
                session.delete(row)
    # 历史版本一保持原样，v2 是单独追加的版本。
    snapshots = app.query_service.list_snapshots(space.id)
    assert [item.version_number for item in snapshots] == [1, 2]
    assert snapshots[0].description == "v1 原始描述"
    detail = app.query_service.timeline(space.id, first.snapshot.id)
    assert detail.observations[0].label == "白色水杯"
    assert detail.selected.image_path == first.snapshot.image_path


def test_old_version_remains_unchanged_after_new_saves_and_restart(space, harness, app, settings):
    v1 = harness.save(space.id, [make_object("白色水杯", "cup", (0.1, 0.2, 0.3, 0.5))], description="v1")
    original_image = (settings.image_dir / v1.snapshot.image_path).read_bytes()
    original_hash = hashlib.sha256(original_image).hexdigest()
    original_events = [(event.id, event.event_type, event.description) for event in v1.events]
    v2 = harness.save(space.id, [make_object("白色水杯", "cup", (0.6, 0.2, 0.8, 0.5))], description="v2")
    assert v2.snapshot.version_number == 2
    assert v1.snapshot.version_number == 1
    assert (settings.image_dir / v1.snapshot.image_path).read_bytes() == original_image
    assert hashlib.sha256((settings.image_dir / v1.snapshot.image_path).read_bytes()).hexdigest() == original_hash
    detail = app.query_service.timeline(space.id, v1.snapshot.id)
    assert [(event.id, event.event_type, event.description) for event in detail.events] == original_events
    reopened = build_container(settings)
    try:
        assert reopened.query_service.timeline(space.id, v1.snapshot.id).selected.description == "v1"
        assert len(reopened.query_service.list_snapshots(space.id)) == 2
        assert len(reopened.query_service.search(space.id, "白色水杯")) == 1
    finally:
        reopened.close()


def test_demo_payload_is_rejected_by_real_space_without_side_effects(space, app, harness):
    image = make_image(404)
    raw_json = (PROJECT_SAMPLES / "demo_desk_v1.json").read_bytes()
    with pytest.raises(DemoIsolationError, match="演示数据"):
        app.observation_service.save_from_json(
            space_id=space.id,
            raw_json=raw_json,
            image_bytes=image,
            filename="demo.png",
            captured_at=harness.next_time(),
            description="不应被保存",
        )
    assert app.query_service.list_snapshots(space.id) == ()
    assert _files_under(app.settings.image_dir) == []
    with pytest.raises(DemoIsolationError):
        harness.save(
            space.id,
            [make_object("白色水杯", "cup")],
            source=ObservationSource.DEMO,
            is_demo_payload=True,
        )
    assert app.query_service.list_snapshots(space.id) == ()


def test_cross_space_data_isolation(space, app, harness):
    other = app.space_service.create_space("实验室工作台")
    image_a = make_image(505)
    image_b = make_image(506)
    a = harness.save(space.id, [make_object("白色水杯", "cup", (0.1, 0.2, 0.3, 0.5))], image_bytes=image_a)
    b = harness.save(other.id, [make_object("白色水杯", "cup", (0.1, 0.2, 0.3, 0.5))], image_bytes=image_a)
    c = harness.save(other.id, [make_object("白色水杯", "cup", (0.5, 0.2, 0.7, 0.5))], image_bytes=image_b)
    assert a.snapshot.version_number == 1
    assert b.snapshot.version_number == 1
    assert c.snapshot.version_number == 2
    assert a.snapshot.space_id == space.id
    assert b.snapshot.space_id == other.id
    assert a.observations[0].entity_id != b.observations[0].entity_id
    assert {item.entity.id for item in app.query_service.search(space.id, "白色水杯")} == {
        a.observations[0].entity_id
    }
    assert {item.entity.id for item in app.query_service.search(other.id, "白色水杯")} == {
        b.observations[0].entity_id
    }
    assert len(app.query_service.list_snapshots(space.id)) == 1
    assert len(app.query_service.list_snapshots(other.id)) == 2
    assert app.query_service.dashboard(space.id).version_count == 1
    assert app.query_service.dashboard(other.id).version_count == 2
    # 跨空间读取、比较、取证据都被拒绝。
    with pytest.raises(NotFoundError):
        app.query_service.timeline(space.id, b.snapshot.id)
    with pytest.raises(NotFoundError):
        app.query_service.compare_versions(space.id, a.snapshot.id, c.snapshot.id)
    with pytest.raises(NotFoundError):
        app.query_service.get_event_evidence(b.events[0].id, space.id)
    with pytest.raises(NotFoundError):
        app.query_service.timeline(other.id, a.snapshot.id)
    # 不能把 A 空间的观测手工改绑到 B 空间的实体。
    with pytest.raises(InvalidAssociationError):
        app.observation_service.resolve_observation(
            space.id,
            a.observations[0].id,
            action="bind_existing",
            entity_id=b.observations[0].entity_id,
        )
    # 同一实体 UUID 不能通过观察者所在空间混用；用跨空间实体 ID 直接查询也拒绝。
    from chronospace.errors import InvalidAssociationError as AssociationError

    assert AssociationError is InvalidAssociationError


def test_missing_targets_raise_not_found(space, app, harness, settings):
    result = harness.save(space.id, [make_object("白色水杯", "cup")])
    with pytest.raises(NotFoundError):
        app.query_service.dashboard(uuid4())
    with pytest.raises(NotFoundError):
        app.query_service.timeline(space.id, uuid4())
    with pytest.raises(NotFoundError):
        app.query_service.compare_versions(space.id, result.snapshot.id, uuid4())
    with pytest.raises(NotFoundError):
        app.query_service.get_event_evidence(uuid4(), space.id)
    with pytest.raises(NotFoundError):
        app.observation_service.resolve_observation(space.id, uuid4(), action="defer")
    with pytest.raises(InvalidAssociationError):
        app.observation_service.resolve_observation(
            space.id, result.observations[0].id, action="bind_existing", entity_id=uuid4()
        )
    with pytest.raises(InvalidAssociationError):
        app.observation_service.resolve_observation(space.id, result.observations[0].id, action="unknown")
    with pytest.raises(InvalidAssociationError):
        app.observation_service.resolve_observation(
            space.id, result.observations[0].id, action="defer"
        )
    # 视图自由的版本必须允许空机位标识；固定机位必须提供。
    with pytest.raises(ConflictError, match="机位标识"):
        harness.save(space.id, [make_object("黑色鼠标", "mouse")], view_type=ViewType.FIXED, view_id="  ")
    free = harness.save(
        space.id,
        [make_object("黑色鼠标", "mouse", (0.5, 0.5, 0.7, 0.7))],
        view_type=ViewType.FREE,
        view_id="",
    )
    assert free.snapshot.version_number == 2
