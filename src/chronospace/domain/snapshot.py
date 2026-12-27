"""Snapshot：一次场景观测形成的历史版本。"""

from __future__ import annotations

import re
from uuid import UUID, uuid4

from pydantic import Field, field_validator, model_validator

from chronospace.domain.base import (
    AwareDateTime,
    DomainModel,
    validate_relative_image_path,
)
from chronospace.domain.enums import ViewType
from chronospace.utils.time import utc_now

_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class Snapshot(DomainModel):
    """场景版本。

    - ``captured_at`` 是拍摄时间，``created_at`` 是系统录入时间，两者严格区分；
    - ``version_number`` 在同一空间内唯一，创建后不可修改；
    - ``image_path`` 是相对于当前数据域图片根目录的路径，绝不存绝对路径；
    - ``view_type`` 与 ``view_id`` 共同决定两个版本是否可以做位置变化比较。
    """

    id: UUID = Field(default_factory=uuid4)
    space_id: UUID
    version_number: int = Field(ge=1)
    image_path: str
    image_sha256: str
    captured_at: AwareDateTime
    created_at: AwareDateTime = Field(default_factory=utc_now)
    description: str = Field(default="", max_length=500)
    view_type: ViewType = ViewType.FIXED
    view_id: str = Field(default="desk-front", min_length=0, max_length=80)
    submission_token: str = Field(min_length=1, max_length=128)
    submission_fingerprint: str = Field(min_length=1, max_length=64)

    @field_validator("image_path", mode="after")
    @classmethod
    def _validate_image_path(cls, value: str) -> str:
        return validate_relative_image_path(value)

    @field_validator("image_sha256", mode="after")
    @classmethod
    def _validate_sha256(cls, value: str) -> str:
        if not _SHA256_PATTERN.match(value):
            raise ValueError("图片 SHA-256 必须为 64 位小写十六进制字符串")
        return value

    @field_validator("description", mode="before")
    @classmethod
    def _validate_description(cls, value: object) -> str:
        if value is None:
            return ""
        if not isinstance(value, str):
            raise ValueError("版本描述必须为字符串")
        description = value.strip()
        if len(description) > 500:
            raise ValueError("版本描述不能超过 500 个字符")
        return description

    @field_validator("view_id", mode="before")
    @classmethod
    def _validate_view_id(cls, value: object) -> str:
        if value is None:
            return ""
        if not isinstance(value, str):
            raise ValueError("机位标识必须为字符串")
        return value.strip()

    @model_validator(mode="after")
    def _validate_fixed_view_id(self) -> "Snapshot":
        if self.view_type == ViewType.FIXED and not self.view_id:
            raise ValueError("固定视角版本必须提供机位标识（view_id）")
        return self
