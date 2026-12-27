"""Space：独立管理的现实空间（如宿舍桌面、实验室工作台）。"""

from __future__ import annotations

from datetime import datetime
from uuid import UUID, uuid4

from pydantic import Field, field_validator

from chronospace.domain.base import AwareDateTime, DomainModel
from chronospace.utils.time import utc_now


class Space(DomainModel):
    """现实空间。名称用于界面展示，稳定标识始终是 UUID。"""

    id: UUID = Field(default_factory=uuid4)
    name: str = Field(min_length=1, max_length=80)
    description: str = Field(default="", max_length=500)
    is_demo: bool = False
    created_at: AwareDateTime = Field(default_factory=utc_now)
    updated_at: AwareDateTime = Field(default_factory=utc_now)

    @field_validator("name", mode="before")
    @classmethod
    def _validate_name(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("空间名称必须为字符串")
        name = value.strip()
        if not name:
            raise ValueError("空间名称不能为空")
        if len(name) > 80:
            raise ValueError("空间名称不能超过 80 个字符")
        return name

    @field_validator("description", mode="before")
    @classmethod
    def _validate_description(cls, value: object) -> str:
        if value is None:
            return ""
        if not isinstance(value, str):
            raise ValueError("空间描述必须为字符串")
        description = value.strip()
        if len(description) > 500:
            raise ValueError("空间描述不能超过 500 个字符")
        return description
