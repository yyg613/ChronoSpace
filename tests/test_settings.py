"""集中配置：默认路径、环境变量覆盖、参数校验与数据域隔离。"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from chronospace.config.settings import PROJECT_ROOT, Settings


def test_default_paths_are_relative_to_project_and_domains_are_separate():
    real = Settings()
    demo = Settings(data_mode="demo")
    assert real.data_dir == (PROJECT_ROOT / "data").resolve()
    assert real.database_path.name == "chronospace.db"
    assert real.image_dir == real.data_dir / "images" / "real"
    assert demo.database_path.name == "demo.db"
    assert demo.image_dir == demo.data_dir / "images" / "demo"
    assert real.database_path != demo.database_path
    assert real.image_dir != demo.image_dir
    assert real.resolved_database_url.startswith("sqlite:///")
    assert ":memory:" not in real.resolved_database_url
    assert real.is_demo is False and demo.is_demo is True


def test_from_env_reads_chronospace_variables(monkeypatch, tmp_path):
    data_dir = tmp_path / "cn-data"
    monkeypatch.setenv("CHRONOSPACE_DATA_MODE", "demo")
    monkeypatch.setenv("CHRONOSPACE_DATA_DIR", str(data_dir))
    monkeypatch.setenv("CHRONOSPACE_MOVE_THRESHOLD", "0.125")
    monkeypatch.setenv("CHRONOSPACE_BASELINE_MATCH_SCORE", "0.72")
    monkeypatch.setenv("CHRONOSPACE_MAX_UPLOAD_MB", "8")
    monkeypatch.setenv("CHRONOSPACE_LOG_LEVEL", "debug")
    monkeypatch.setenv("CHRONOSPACE_DISPLAY_TIMEZONE", "Asia/Shanghai")
    monkeypatch.setenv("CHRONOSPACE_DATABASE_URL", "sqlite:///:memory:")
    monkeypatch.setenv("CHRONOSPACE_IMAGE_ROOT", str(tmp_path / "override-images"))
    configured = Settings.from_env()
    assert configured.data_mode == "demo" and configured.is_demo is True
    assert configured.data_dir == data_dir.resolve()
    assert configured.move_threshold == 0.125
    assert configured.baseline_match_score == 0.72
    assert configured.max_upload_mb == 8
    assert configured.log_level == "DEBUG"
    assert configured.resolved_database_url == "sqlite:///:memory:"
    assert configured.image_dir == (tmp_path / "override-images").resolve()

    # 种子脚本式调用：强制演示域并忽略路径覆盖，防止误写真实数据。
    forced = Settings.from_env(data_mode="demo", include_path_overrides=False)
    assert forced.data_mode == "demo"
    assert forced.database_url is None and forced.image_root is None
    assert forced.database_path.name == "demo.db"
    assert forced.database_path.parent.parent == data_dir.resolve()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"move_threshold": -0.01}, "移动阈值"),
        ({"move_threshold": 1.5}, "移动阈值"),
        ({"move_threshold": float("nan")}, "移动阈值"),
        ({"baseline_match_score": 0.0}, "基线匹配分数"),
        ({"baseline_match_score": 1.01}, "基线匹配分数"),
        ({"max_upload_mb": 0}, "上传上限"),
        ({"max_upload_mb": 201}, "上传上限"),
        ({"display_timezone": "Mars/Olympus"}, "展示时区"),
        ({"data_mode": "production"}, "data_mode"),
        ({"log_level": "LOUD"}, "日志级别"),
    ],
)
def test_invalid_settings_are_rejected(kwargs, message):
    with pytest.raises(ValidationError, match=message):
        Settings(**kwargs)


def test_relative_data_dir_is_resolved_against_project_root():
    relative = Settings(data_dir=Path("data"), data_mode="real")
    assert relative.data_dir == (PROJECT_ROOT / "data").resolve()
    assert relative.database_path.is_absolute()
