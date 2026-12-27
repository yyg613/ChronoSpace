"""演示数据：合成声明、关联脚本、独立数据域与真实数据零污染。"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from PIL import Image
from sqlalchemy import func, select

from chronospace.config.settings import Settings
from chronospace.container import build_container
from chronospace.demo import DEMO_SCENARIOS, DEMO_SPACE_NAME, seed_demo
from chronospace.domain.enums import ObservationSource
from chronospace.errors import ConflictError, DemoIsolationError
from chronospace.storage.models import ObservationRow
from tests.conftest import PROJECT_SAMPLES
from tests.support import Harness, make_object


def _copy_json_only(tmp_path: Path) -> Path:
    sample_dir = tmp_path / "samples-copy"
    sample_dir.mkdir()
    for path in PROJECT_SAMPLES.glob("demo_*.json"):
        shutil.copy2(path, sample_dir / path.name)
    return sample_dir


def test_seed_demo_builds_related_versions_in_isolated_demo_domain(tmp_path):
    data_dir = tmp_path / "data"
    real_settings = Settings(data_dir=data_dir, data_mode="real")
    real_app = build_container(real_settings)
    try:
        real_space = real_app.space_service.create_space("真实空间（不应被演示种子触碰）")
        real_result = Harness(real_app).save(
            real_space.id, [make_object("真实水杯", "cup")]
        )
        real_before = {
            "space": real_settings.database_path.read_bytes(),
            "image": (real_settings.image_dir / real_result.snapshot.image_path).read_bytes(),
        }
    finally:
        real_app.close()

    sample_dir = _copy_json_only(tmp_path)
    demo_settings = Settings(data_dir=data_dir, data_mode="demo")
    assert demo_settings.database_path != real_settings.database_path
    assert demo_settings.image_dir != real_settings.image_dir
    assert demo_settings.database_path.name == "demo.db"
    result = seed_demo(demo_settings, sample_dir=sample_dir, reset=False)
    assert result.space_name == DEMO_SPACE_NAME
    assert result.versions == (1, 2, 3, 4)
    assert result.entity_count == 5
    assert result.event_type_counts == {
        "first_observed": 5,
        "not_observed": 4,
        "moved": 2,
        "unchanged": 3,
        "reappeared": 1,
        "uncertain": 4,
    }
    # 图片是脚本生成的合成 PNG，并且四张样本图片都已被生成。
    for scenario in DEMO_SCENARIOS:
        generated = sample_dir / "images" / scenario.image_file
        assert generated.is_file()
        with Image.open(generated) as image:
            assert image.format == "PNG"
            assert image.size == (1280, 800)
    # 真实库与真实图片目录完全未变。
    assert real_settings.database_path.read_bytes() == real_before["space"]
    assert (real_settings.image_dir / real_result.snapshot.image_path).read_bytes() == real_before["image"]
    assert not list((real_settings.image_dir).glob("*.png"))
    # 演示库独立，且所有观测标记为演示来源。
    assert demo_settings.database_path.is_file()
    demo_app = build_container(demo_settings)
    try:
        spaces = demo_app.space_service.list_spaces()
        assert len(spaces) == 1 and spaces[0].is_demo is True
        assert spaces[0].name == DEMO_SPACE_NAME
        snapshots = demo_app.query_service.list_snapshots(spaces[0].id)
        assert [snapshot.version_number for snapshot in snapshots] == [1, 2, 3, 4]
        assert snapshots[0].description.startswith("演示：")
        assert snapshots[-1].view_type.value == "free"
        ids = [entity.id for entity in demo_app.query_service.list_entities(spaces[0].id)]
        assert len(ids) == 5
        observations = []
        for snapshot in snapshots:
            observations.extend(
                demo_app.query_service.timeline(spaces[0].id, snapshot.id).observations
            )
        assert len(observations) == 15
        assert all(item.source == ObservationSource.DEMO for item in observations)
        assert all(item.entity_id is not None for item in observations)
        all_events = []
        for snapshot in snapshots:
            all_events.extend(demo_app.query_service.timeline(spaces[0].id, snapshot.id).events)
        assert {event.event_type.value for event in all_events} == {
            "first_observed",
            "moved",
            "unchanged",
            "not_observed",
            "reappeared",
            "uncertain",
        }
        for event in all_events:
            evidence = demo_app.query_service.get_event_evidence(event.id, spaces[0].id)
            assert evidence
            assert all((demo_settings.image_dir / item.image_path).is_file() for item in evidence)
        # 直接访问真实库：仍然只有真实数据，没有演示空间或演示观测。
        real_again = build_container(real_settings)
        try:
            real_spaces = real_again.space_service.list_spaces()
            assert [item.name for item in real_spaces] == ["真实空间（不应被演示种子触碰）"]
            assert len(real_again.query_service.list_snapshots(real_spaces[0].id)) == 1
            assert len(real_again.query_service.search(real_spaces[0].id, "")) == 1
            assert real_again.query_service.search(real_spaces[0].id, "白色水杯") == ()
        finally:
            real_again.close()
        with demo_app.database.session_scope() as session:
            assert session.scalar(
                select(func.count()).select_from(ObservationRow).where(ObservationRow.source != "demo")
            ) == 0
    finally:
        demo_app.close()
    # 真实数据库在重新 seed --reset 后仍保持不变。
    reset_result = seed_demo(demo_settings, sample_dir=sample_dir, reset=True)
    assert reset_result.versions == (1, 2, 3, 4)
    assert reset_result.event_type_counts == result.event_type_counts
    assert real_settings.database_path.read_bytes() == real_before["space"]
    assert (real_settings.image_dir / real_result.snapshot.image_path).read_bytes() == real_before["image"]


def test_seed_demo_refuses_real_domain_and_duplicate_seed_without_reset(tmp_path):
    real_settings = Settings(data_dir=tmp_path / "data", data_mode="real")
    sample_dir = _copy_json_only(tmp_path)
    with pytest.raises(DemoIsolationError, match="演示数据域"):
        seed_demo(real_settings, sample_dir=sample_dir)
    demo_settings = Settings(data_dir=tmp_path / "data", data_mode="demo")
    first = seed_demo(demo_settings, sample_dir=sample_dir)
    with pytest.raises(ConflictError, match="--reset"):
        seed_demo(demo_settings, sample_dir=sample_dir)
    # 失败的重跑没有删除或改变已有的演示数据。
    app = build_container(demo_settings)
    try:
        spaces = app.space_service.list_spaces()
        assert len(spaces) == 1 and spaces[0].id == first.space_id
        assert len(app.query_service.list_snapshots(spaces[0].id)) == 4
    finally:
        app.close()


def test_seed_demo_reset_refuses_path_overrides(tmp_path):
    sample_dir = _copy_json_only(tmp_path)
    # 覆盖型设置不允许被 --reset 自动清理，避免错误删除外部目录。
    overridden = Settings(
        data_dir=tmp_path / "data",
        data_mode="demo",
        image_root=tmp_path / "somewhere-else",
    )
    with pytest.raises(DemoIsolationError, match="覆盖"):
        seed_demo(overridden, sample_dir=sample_dir, reset=True)
