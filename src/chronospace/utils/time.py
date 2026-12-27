"""时区与时间工具。

存储层统一使用带时区的 UTC 时间；界面按配置时区展示。领域模型拒绝无时区时间，
避免同一历史记录在不同机器上被解释成不同瞬间。
"""

from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo


def utc_now() -> datetime:
    """当前 UTC 时间（带时区）。"""

    return datetime.now(timezone.utc)


def to_utc(value: datetime) -> datetime:
    """把带时区时间换算为 UTC；无时区时间直接报错。"""

    if not isinstance(value, datetime):
        raise TypeError("时间必须为 datetime 对象")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("时间必须包含时区信息；无时区时间无法确定历史瞬间")
    return value.astimezone(timezone.utc)


def attach_timezone(local_naive: datetime, timezone_name: str) -> datetime:
    """把界面日期时间控件得到的本地无时区时间转换为 UTC。"""

    if local_naive.tzinfo is not None:
        return to_utc(local_naive)
    return local_naive.replace(tzinfo=ZoneInfo(timezone_name)).astimezone(timezone.utc)


def local_now(timezone_name: str) -> datetime:
    """返回指定时区的当前时间，供界面默认值使用。"""

    return datetime.now(ZoneInfo(timezone_name))


def format_local(value: datetime | None, timezone_name: str, fmt: str = "%Y-%m-%d %H:%M:%S") -> str:
    """以配置时区格式化时间；空值显示为长横线。"""

    if value is None:
        return "—"
    return to_utc(value).astimezone(ZoneInfo(timezone_name)).strftime(fmt)


def parse_iso_datetime(value: str, default_timezone: str = "Asia/Shanghai") -> datetime:
    """解析 ISO 8601 字符串；没有时区时按展示时区解释，再换算为 UTC。"""

    parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=ZoneInfo(default_timezone))
    return parsed.astimezone(timezone.utc)
