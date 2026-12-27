"""初始化当前数据域的 SQLite 数据库（不写入任何演示内容或用户数据）。

用法：
    .\\.venv\\Scripts\\python.exe scripts\\init_db.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from chronospace.config.settings import Settings  # noqa: E402
from chronospace.container import build_container  # noqa: E402
from chronospace.utils.logger import configure_logging  # noqa: E402


def main() -> int:
    settings = Settings.from_env()
    settings.ensure_directories()
    configure_logging(settings)
    container = build_container(settings)
    try:
        mode_label = "演示数据域" if settings.is_demo else "真实数据域"
        print(f"数据库已就绪（{mode_label}）：{settings.database_path}")
        print(f"生效连接：{settings.resolved_database_url}")
        print(f"图片目录：{settings.image_dir}")
        print("未写入任何演示或用户数据。")
    finally:
        container.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
