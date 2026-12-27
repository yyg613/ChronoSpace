"""领域模型公共配置与通用校验器。"""

from __future__ import annotations

import math
import re
from datetime import datetime, timezone
from pathlib import PurePosixPath
from typing import Annotated

from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict

from chronospace.utils.time import to_utc


def ensure_utc(value: datetime) -> datetime:
    """要求时间包含时区，并统一换算为 UTC。"""

    return to_utc(value)


AwareDateTime = Annotated[datetime, AfterValidator(ensure_utc)]


def validate_relative_image_path(value: str) -> str:
    """校验写入数据库的图片路径必须是安全的相对 POSIX 路径。"""

    if not isinstance(value, str) or not value.strip():
        raise ValueError("图片路径不能为空")
    if "\\" in value or "\x00" in value:
        raise ValueError("图片路径必须使用相对 POSIX 路径，不能包含反斜杠")
    if re.match(r"^[A-Za-z]:", value):
        raise ValueError("数据库只能保存图片的相对路径，不能保存盘符路径")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError("图片路径必须是相对于图片根目录的安全相对路径")
    if len(value) > 500:
        raise ValueError("图片相对路径不能超过 500 个字符")
    return value


class DomainModel(BaseModel):
    """领域模型基类：不可变、禁止未知字段、支持从 ORM 对象读取。"""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        validate_default=True,
        from_attributes=True,
        str_strip_whitespace=True,
    )


def validate_confidence(value: object) -> float:
    """将任意输入校验为 [0, 1] 内的有限数值。"""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("置信度必须为数值")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError("置信度必须为有限数值")
    if numeric < 0.0 or numeric > 1.0:
        raise ValueError("置信度必须在 0 到 1 之间")
    return numeric


StrictConfidence = Annotated[float, BeforeValidator(validate_confidence)]
