"""ChangeEvent：两个场景版本之间由观测证据支持的变化判断。"""

from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

from pydantic import Field, model_validator

from chronospace.domain.base import AwareDateTime, DomainModel, StrictConfidence
from chronospace.domain.enums import ChangeEventType, EventSource
from chronospace.utils.time import utc_now


class ChangeEvent(DomainModel):
    """变化事件。

    V0.1 中这些事件是“相对于两个已记录版本的基线推断”，不是物理世界的事实
    断言。``confidence`` 的含义随事件类型变化，详见 ``docs/database.md``。
    重新计算时旧事件只标记为非活动并保留，绝不删除。
    """

    id: UUID = Field(default_factory=uuid4)
    space_id: UUID
    entity_id: UUID
    previous_snapshot_id: UUID | None = None
    current_snapshot_id: UUID
    event_type: ChangeEventType
    confidence: StrictConfidence
    description: str = Field(min_length=1, max_length=1000)
    created_at: AwareDateTime = Field(default_factory=utc_now)
    source: EventSource = EventSource.RULE_BASELINE
    algorithm_version: str = Field(default="baseline-fixed-view-center-v0.1", max_length=80)
    details: dict[str, Any] = Field(default_factory=dict)
    is_active: bool = True
    superseded_at: AwareDateTime | None = None

    @model_validator(mode="after")
    def _validate_snapshots(self) -> "ChangeEvent":
        if self.previous_snapshot_id is not None and self.previous_snapshot_id == self.current_snapshot_id:
            raise ValueError("变化事件的前后版本不能是同一个快照")
        if self.previous_snapshot_id is None and self.event_type not in {
            ChangeEventType.FIRST_OBSERVED,
            ChangeEventType.REAPPEARED,
        }:
            raise ValueError("只有首次观测或再次观测事件允许没有前一版本")
        if not self.is_active and self.superseded_at is None:
            raise ValueError("非活动的历史事件必须记录 superseded_at")
        return self
