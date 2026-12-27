"""集中配置管理。

所有路径都从配置推导，不把绝对路径写死在业务代码中。默认数据位于项目根目录
``data/`` 下；真实数据与演示数据使用不同数据库和不同图片目录。
"""

from __future__ import annotations

import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, field_validator

PROJECT_ROOT: Path = Path(__file__).resolve().parents[3]


def _resolve_path(value: str | Path) -> Path:
    """展开用户目录；相对路径相对项目根目录解析。"""

    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


class Settings(BaseModel):
    """ChronoSpace 运行配置。字段可通过 ``CHRONOSPACE_*`` 环境变量覆盖。"""

    model_config = ConfigDict(frozen=True, extra="forbid", validate_default=True)

    data_dir: Path = Field(default=PROJECT_ROOT / "data")
    data_mode: Literal["real", "demo"] = "real"
    database_url: str | None = None
    image_root: Path | None = None
    move_threshold: float = 0.05
    baseline_match_score: float = 0.6
    max_upload_mb: int = 15
    log_level: str = "INFO"
    display_timezone: str = "Asia/Shanghai"

    @field_validator("data_dir", "image_root", mode="after")
    @classmethod
    def _validate_paths(cls, value: Path | None) -> Path | None:
        if value is None:
            return None
        return _resolve_path(value)

    @field_validator("move_threshold", mode="after")
    @classmethod
    def _validate_move_threshold(cls, value: float) -> float:
        if not math.isfinite(value) or value < 0.0 or value > math.sqrt(2.0):
            raise ValueError("移动阈值必须为 0 到 √2 之间的有限数值（归一化图像坐标）")
        return float(value)

    @field_validator("baseline_match_score", mode="after")
    @classmethod
    def _validate_match_score(cls, value: float) -> float:
        if not math.isfinite(value) or value <= 0.0 or value > 1.0:
            raise ValueError("基线匹配分数必须为 (0, 1] 之间的有限数值")
        return float(value)

    @field_validator("max_upload_mb", mode="after")
    @classmethod
    def _validate_upload_size(cls, value: int) -> int:
        if value < 1 or value > 200:
            raise ValueError("单张图片上传上限必须为 1 到 200 MB")
        return value

    @field_validator("log_level", mode="after")
    @classmethod
    def _validate_log_level(cls, value: str) -> str:
        level = value.strip().upper()
        if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("日志级别必须是 DEBUG、INFO、WARNING、ERROR 或 CRITICAL")
        return level

    @field_validator("display_timezone", mode="after")
    @classmethod
    def _validate_timezone(cls, value: str) -> str:
        name = value.strip()
        try:
            ZoneInfo(name)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"无法识别展示时区：{name}") from exc
        return name

    @property
    def is_demo(self) -> bool:
        """当前是否处于演示数据域。"""

        return self.data_mode == "demo"

    @property
    def database_path(self) -> Path:
        """默认 SQLite 文件路径；真实域与演示域文件名不同。"""

        filename = "demo.db" if self.is_demo else "chronospace.db"
        return self.data_dir / "database" / filename

    @property
    def resolved_database_url(self) -> str:
        """生效的数据库连接地址；测试或高级用户可显式覆盖。"""

        if self.database_url:
            return self.database_url
        return f"sqlite:///{self.database_path.as_posix()}"

    @property
    def image_dir(self) -> Path:
        """当前数据域的图片目录；路径相对于该目录存储到数据库。"""

        if self.image_root is not None:
            return self.image_root
        return self.data_dir / "images" / ("demo" if self.is_demo else "real")

    @property
    def samples_dir(self) -> Path:
        """演示 JSON 与合成演示图片所在目录（永远不是用户照片目录）。"""

        return self.data_dir / "samples"

    @property
    def log_dir(self) -> Path:
        return self.data_dir / "logs"

    def ensure_directories(self) -> None:
        """创建运行所需目录；不创建任何数据库记录。"""

        for directory in (self.data_dir, self.database_path.parent, self.image_dir, self.log_dir):
            directory.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(
        cls,
        *,
        data_mode: Literal["real", "demo"] | None = None,
        include_path_overrides: bool = True,
    ) -> "Settings":
        """从环境变量与项目根目录 ``.env`` 读取配置。

        Args:
            data_mode: 显式指定数据域时忽略环境变量中的模式，供演示种子脚本使用。
            include_path_overrides: 是否允许数据库 URL 与图片根目录覆盖；种子脚本
                关闭该选项，避免因外部覆盖而误写真实数据域。
        """

        load_dotenv(PROJECT_ROOT / ".env", override=False)
        env = os.environ

        def read(name: str) -> str | None:
            raw = env.get(name)
            if raw is None or not raw.strip():
                return None
            return raw.strip()

        values: dict[str, object] = {}
        mode = data_mode or read("CHRONOSPACE_DATA_MODE") or "real"
        values["data_mode"] = mode
        if data_dir := read("CHRONOSPACE_DATA_DIR"):
            values["data_dir"] = Path(data_dir)
        if threshold := read("CHRONOSPACE_MOVE_THRESHOLD"):
            values["move_threshold"] = threshold
        if score := read("CHRONOSPACE_BASELINE_MATCH_SCORE"):
            values["baseline_match_score"] = score
        if max_mb := read("CHRONOSPACE_MAX_UPLOAD_MB"):
            values["max_upload_mb"] = max_mb
        if log_level := read("CHRONOSPACE_LOG_LEVEL"):
            values["log_level"] = log_level
        if timezone := read("CHRONOSPACE_DISPLAY_TIMEZONE"):
            values["display_timezone"] = timezone
        if include_path_overrides:
            if database_url := read("CHRONOSPACE_DATABASE_URL"):
                values["database_url"] = database_url
            if image_root := read("CHRONOSPACE_IMAGE_ROOT"):
                values["image_root"] = Path(image_root)
        return cls(**values)  # type: ignore[arg-type]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """返回进程级缓存配置。修改环境变量或测试时请直接构造 ``Settings``。"""

    return Settings.from_env()
