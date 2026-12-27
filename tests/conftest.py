"""Pytest 公共夹具：每个测试使用独立临时目录、数据库与图片目录。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from chronospace.config.settings import Settings  # noqa: E402
from chronospace.container import build_container  # noqa: E402
from tests.support import Harness  # noqa: E402

PROJECT_SAMPLES = PROJECT_ROOT / "data" / "samples"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """真实数据域配置，所有存储均位于临时目录，绝不接触项目真实数据库。"""

    return Settings(data_dir=tmp_path / "data", data_mode="real")


@pytest.fixture
def app(settings: Settings):
    container = build_container(settings)
    try:
        yield container
    finally:
        container.close()


@pytest.fixture
def harness(app) -> Harness:
    return Harness(app)


@pytest.fixture
def space(app):
    return app.space_service.create_space("我的桌面", "测试用独立临时空间")
