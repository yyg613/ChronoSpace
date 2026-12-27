"""物体观测 JSON 的严格 Schema 与中文错误提示。"""

from __future__ import annotations

import json
import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from chronospace.domain.observation import NormalizedBox, validate_normalized_box
from chronospace.errors import ObservationImportError

MAX_OBJECTS_PER_VERSION = 500


class DetectedObject(BaseModel):
    """单条检测/人工录入结果。

    检测框统一为归一化坐标 ``[x_min, y_min, x_max, y_max]``，取值范围 0 到 1；
    它不能直接解释为现实世界三维坐标。
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    label: str = Field(min_length=1, max_length=120)
    category: str = Field(min_length=1, max_length=80)
    attributes: dict[str, Any] = Field(default_factory=dict)
    bounding_box: NormalizedBox
    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)

    @field_validator("label", mode="before")
    @classmethod
    def _validate_label(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("物体名称必须为非空字符串")
        label = value.strip()
        if not label:
            raise ValueError("物体名称不能为空")
        if len(label) > 120:
            raise ValueError("物体名称不能超过 120 个字符")
        return label

    @field_validator("category", mode="before")
    @classmethod
    def _validate_category(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("物体类别必须为非空字符串")
        category = value.strip()
        if not category:
            raise ValueError("物体类别不能为空")
        if len(category) > 80:
            raise ValueError("物体类别不能超过 80 个字符")
        return category

    @field_validator("attributes", mode="before")
    @classmethod
    def _validate_attributes(cls, value: object) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise ValueError("attributes 必须为 JSON 对象（键值映射）")
        return value

    @field_validator("bounding_box", mode="before")
    @classmethod
    def _validate_box(cls, value: object) -> tuple[float, float, float, float]:
        # 先由公共校验器给出具体中文原因；Pydantic 随后仍会执行 NormalizedBox 校验。
        return validate_normalized_box(value)

    @field_validator("confidence", mode="before")
    @classmethod
    def _validate_confidence(cls, value: object) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("置信度必须为数值（不能是字符串或布尔值）")
        numeric = float(value)
        if not math.isfinite(numeric):
            raise ValueError("置信度必须为有限数值")
        if numeric < 0.0 or numeric > 1.0:
            raise ValueError("置信度必须在 0 到 1 之间")
        return numeric


class ObservationImportPayload(BaseModel):
    """观测 JSON 顶层结构。

    除兼容参考格式的 ``objects`` 外，增加了 ``schema_version``、``is_demo`` 与
    ``notice``。后两者用于明确标记演示数据，真实空间拒绝导入 ``is_demo=true``
    的演示观测。默认严格禁止未知字段，避免拼写错误被静默忽略。
    """

    model_config = ConfigDict(extra="forbid", strict=True)

    objects: list[DetectedObject] = Field(min_length=1, max_length=MAX_OBJECTS_PER_VERSION)
    schema_version: Literal["1.0"] = "1.0"
    is_demo: bool = False
    notice: str | None = Field(default=None, max_length=500)

    @field_validator("objects", mode="before")
    @classmethod
    def _validate_objects_type(cls, value: object) -> object:
        if not isinstance(value, list):
            raise ValueError("必须为数组")
        return value

    @field_validator("schema_version", mode="before")
    @classmethod
    def _validate_schema_version(cls, value: object) -> object:
        if value != "1.0":
            raise ValueError("仅支持 schema_version 为 \"1.0\" 的观测 JSON")
        return value

    @field_validator("is_demo", mode="before")
    @classmethod
    def _validate_is_demo(cls, value: object) -> object:
        if not isinstance(value, bool):
            raise ValueError("is_demo 必须为布尔值 true 或 false")
        return value

    @field_validator("notice", mode="before")
    @classmethod
    def _validate_notice(cls, value: object) -> object:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("notice 必须为字符串")
        if len(value) > 500:
            raise ValueError("notice 不能超过 500 个字符")
        return value


_FIELD_NAMES: dict[str, str] = {
    "objects": "objects",
    "label": "label（物体名称）",
    "category": "category（物体类别）",
    "attributes": "attributes（属性）",
    "bounding_box": "bounding_box（检测框）",
    "confidence": "confidence（置信度）",
    "schema_version": "schema_version",
    "is_demo": "is_demo",
    "notice": "notice",
}


def _format_path(location: tuple[object, ...]) -> str:
    if not location:
        return "根对象"
    parts: list[str] = []
    for item in location:
        if isinstance(item, int):
            if parts:
                parts[-1] = f"{parts[-1]}[{item}]"
            else:
                parts.append(f"[{item}]")
        else:
            name = str(item)
            parts.append(_FIELD_NAMES.get(name, name))
    return ".".join(parts)


def _format_validation_error(exc: ValidationError) -> list[str]:
    messages: list[str] = []
    for error in exc.errors(include_url=False):
        error_type = error.get("type", "")
        location = tuple(error.get("loc", ()))
        path = _format_path(location)
        context = error.get("ctx", {}) or {}
        limit = context.get("limit_value") or context.get("max_length") or context.get("min_length")
        if error_type == "missing":
            detail = "缺少必填字段"
        elif error_type == "extra_forbidden":
            detail = f"不允许的字段“{location[-1] if location else '未知'}”"
        elif error_type in {"model_type", "dict_type", "model_attributes_type"}:
            detail = "必须为 JSON 对象"
        elif error_type in {"list_type", "tuple_type"}:
            detail = "必须为数组"
        elif error_type in {"string_type", "str_type"}:
            detail = "必须为字符串"
        elif error_type in {"bool_type", "bool_parsing"}:
            detail = "必须为布尔值 true 或 false"
        elif error_type in {"int_type", "int_parsing", "int_from_float"}:
            detail = "必须为整数"
        elif error_type in {"float_type", "float_parsing", "finite_number"}:
            detail = "必须为有限数值"
        elif error_type.startswith("string_too_long") or error_type in {"too_long"}:
            detail = f"长度不能超过 {limit} 个字符" if limit is not None else "内容过长"
        elif error_type.startswith("string_too_short") or error_type in {"too_short"}:
            if limit == 1:
                detail = "至少需要 1 项"
            elif limit is not None:
                detail = f"至少需要 {limit} 项/个字符"
            else:
                detail = "内容过短"
        elif error_type == "literal_error":
            detail = "取值不受支持，当前仅支持 \"1.0\""
        elif error_type == "value_error":
            reason = context.get("error")
            detail = str(reason) if reason is not None else error.get("msg", "取值不符合要求")
        else:
            detail = "数据格式不符合要求"
        if error_type == "model_type" and not location:
            messages.append("顶层结构必须为 JSON 对象（包含 objects 数组）")
        else:
            messages.append(f"{path}：{detail}")
    # 去除完全重复的提示，保持可读性。
    return list(dict.fromkeys(messages))


def parse_observations_json(raw: str | bytes) -> ObservationImportPayload:
    """解析并严格校验观测 JSON。

    Args:
        raw: UTF-8 JSON 文本或原始字节。

    Returns:
        通过校验的 ``ObservationImportPayload``。

    Raises:
        ObservationImportError: JSON 语法错误、结构错误、字段缺失、类型错误、
            检测框非法或置信度越界；消息中逐项给出中文原因。
    """

    if isinstance(raw, bytes):
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ObservationImportError(["文件不是有效的 UTF-8 文本，请使用 UTF-8 编码保存 JSON"]) from exc
    elif isinstance(raw, str):
        text = raw.lstrip("\ufeff")
    else:
        raise ObservationImportError(["JSON 内容必须为文本或 UTF-8 字节"])

    if not text.strip():
        raise ObservationImportError(["JSON 内容为空，请粘贴或上传观测结果"])

    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ObservationImportError(
            [f"JSON 语法错误（第 {exc.lineno} 行，第 {exc.colno} 列）：{exc.msg}"]
        ) from exc

    try:
        return ObservationImportPayload.model_validate(data)
    except ValidationError as exc:
        raise ObservationImportError(_format_validation_error(exc)) from exc
