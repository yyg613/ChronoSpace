"""Evidence：将变化判断关联回原始照片与检测框。"""

from __future__ import annotations

from uuid import UUID, uuid4

from pydantic import Field, field_validator

from chronospace.domain.base import (
    AwareDateTime,
    DomainModel,
    validate_relative_image_path,
)
from chronospace.domain.observation import OptionalNormalizedBox
from chronospace.utils.time import utc_now


class Evidence(DomainModel):
    """视觉证据记录。

    ``image_path`` 与 ``bounding_box`` 来自原始观测时的照片和检测框，不重新生成
    图像内容。``role`` 标识证据在判断中的角色：previous / current /
    last_observed。
    """

    id: UUID = Field(default_factory=uuid4)
    change_event_id: UUID
    snapshot_id: UUID
    observation_id: UUID | None = None
    image_path: str
    bounding_box: OptionalNormalizedBox = None
    role: str = Field(default="current", max_length=40)
    created_at: AwareDateTime = Field(default_factory=utc_now)

    @field_validator("image_path", mode="after")
    @classmethod
    def _validate_image_path(cls, value: str) -> str:
        return validate_relative_image_path(value)
