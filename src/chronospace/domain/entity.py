"""Entity：具有持久化身份的现实实体。"""

from __future__ import annotations

from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from pydantic import Field, field_validator, model_validator

from chronospace.domain.base import AwareDateTime, DomainModel
from chronospace.utils.time import utc_now


class Entity(DomainModel):
    """现实实体。

    身份由独立的 UUID 表示，绝不使用名称作为唯一标识。同一空间允许存在多个
    同名同类别实体；名称只是业务属性。
    """

    id: UUID = Field(default_factory=uuid4)
    space_id: UUID
    name: str = Field(min_length=1, max_length=120)
    category: str = Field(min_length=1, max_length=80)
    attributes: dict[str, Any] = Field(default_factory=dict)
    first_seen_at: AwareDateTime | None = None
    last_seen_at: AwareDateTime | None = None
    created_at: AwareDateTime = Field(default_factory=utc_now)

    @field_validator("name", mode="before")
    @classmethod
    def _validate_name(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("实体名称必须为字符串")
        name = value.strip()
        if not name:
            raise ValueError("实体名称不能为空")
        if len(name) > 120:
            raise ValueError("实体名称不能超过 120 个字符")
        return name

    @field_validator("category", mode="before")
    @classmethod
    def _validate_category(cls, value: object) -> str:
        if not isinstance(value, str):
            raise ValueError("实体类别必须为字符串")
        category = value.strip()
        if not category:
            raise ValueError("实体类别不能为空")
        if len(category) > 80:
            raise ValueError("实体类别不能超过 80 个字符")
        return category

    @model_validator(mode="after")
    def _validate_seen_range(self) -> "Entity":
        if self.first_seen_at and self.last_seen_at and self.last_seen_at < self.first_seen_at:
            raise ValueError("实体最后观测时间不能早于首次观测时间")
        return self
