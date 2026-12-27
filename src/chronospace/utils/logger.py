"""日志配置。

日志只记录标识符、数量、状态与异常类型，不记录原始图片、观测属性、密钥或环境
变量内容。应用异常由界面给出中文提示，调试细节进入本地日志文件。
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler

from chronospace.config.settings import Settings


def configure_logging(settings: Settings) -> logging.Logger:
    """配置项目命名空间日志；重复调用不会叠加处理器。"""

    settings.log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("chronospace")
    logger.setLevel(settings.log_level)
    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = RotatingFileHandler(
        settings.log_dir / "chronospace.log",
        maxBytes=1_000_000,
        backupCount=3,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def get_logger(name: str) -> logging.Logger:
    """获取 chronospace 命名空间下的子日志器。"""

    return logging.getLogger(f"chronospace.{name}")
