"""Observation：某次场景照片中的一次物体观测。

观测与实体严格分离：观测保存原始检测内容，身份关联字段可被人工修正并保留
变更历史；原始检测内容、图片路径与观测时间不可被修改。
"""

from __future__ import annotations

import math
from datetime import datetime
from typing import Annotated, Any
from uuid import UUID, uuid4

from pydantic import BeforeValidator, Field, model_validator

from chronospace.domain.base import (
    AwareDateTime,
    DomainModel,
    StrictConfidence,
    validate_confidence,
)
from chronospace.domain.enums import MatchingMethod, MatchingStatus, ObservationSource
from chronospace.utils.time import utc_now

MIN_BOX_SIDE: float = 0.001
"""归一化检测框宽、高的最小边长。用于拒绝退化框，同时保留小目标检测空间。"""


def validate_normalized_box(value: object) -> tuple[float, float, float, float]:
    """校验归一化检测框 ``[x_min, y_min, x_max, y_max]``。

    规则：
    - 必须恰好包含 4 个有限数值，布尔值与字符串不接受；
    - 每个坐标位于 [0, 1]；
    - ``x_max > x_min`` 且 ``y_max > y_min``；
    - 宽和高均不得小于 ``MIN_BOX_SIDE``。
    """

    if not isinstance(value, (list, tuple)):
        raise ValueError("检测框必须为 [x_min, y_min, x_max, y_max] 四个数值组成的数组")
    if len(value) != 4:
        raise ValueError("检测框必须恰好包含 4 个数值：[x_min, y_min, x_max, y_max]")
    coordinates: list[float] = []
    for item in value:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError("检测框的每个坐标必须为数值（不能是布尔值或字符串）")
        numeric = float(item)
        if not math.isfinite(numeric):
            raise ValueError("检测框坐标必须为有限数值")
        if numeric < 0.0 or numeric > 1.0:
            raise ValueError("检测框坐标必须在 0 到 1 之间")
        coordinates.append(numeric)
    x_min, y_min, x_max, y_max = coordinates
    if x_max <= x_min or y_max <= y_min:
        raise ValueError("检测框无效：x_max 必须大于 x_min，且 y_max 必须大于 y_min")
    if (x_max - x_min) < MIN_BOX_SIDE or (y_max - y_min) < MIN_BOX_SIDE:
        raise ValueError("检测框过小：宽度和高度均不得小于 0.001（归一化坐标）")
    return (x_min, y_min, x_max, y_max)


NormalizedBox = Annotated[
    tuple[float, float, float, float],
    BeforeValidator(validate_normalized_box),
]

OptionalNormalizedBox = Annotated[
    tuple[float, float, float, float] | None,
    BeforeValidator(
        lambda value: None if value is None else validate_normalized_box(value)
    ),
]


def bounding_box_center(box: tuple[float, float, float, float]) -> tuple[float, float]:
    """返回归一化检测框中心点；仅表示画面坐标，不是现实世界三维坐标。"""

    x_min, y_min, x_max, y_max = box
    return ((x_min + x_max) / 2.0, (y_min + y_max) / 2.0)


class Observation(DomainModel):
    """单条原始物体观测。

    ``entity_id`` 为空表示该观测尚未关联任何已有实体；关联状态与候选实体必须
    明确记录，禁止为了填满字段而随意绑定。``matching_confidence`` 为 ``None``
    表示没有可用的数值分数（例如规则新建身份或存在歧义），不是 0 分。
    """

    id: UUID = Field(default_factory=uuid4)
    snapshot_id: UUID
    entity_id: UUID | None = None
    label: str = Field(min_length=1, max_length=120)
    category: str = Field(min_length=1, max_length=80)
    attributes: dict[str, Any] = Field(default_factory=dict)
    bounding_box: NormalizedBox
    confidence: StrictConfidence
    observed_at: AwareDateTime
    source: ObservationSource = ObservationSource.MANUAL
    matching_status: MatchingStatus = MatchingStatus.PENDING
    matching_confidence: StrictConfidence | None = None
    matching_method: MatchingMethod = MatchingMethod.NONE
    matching_candidates: tuple[UUID, ...] = ()
    created_at: AwareDateTime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def _validate_association_consistency(self) -> "Observation":
        linked_statuses = {
            MatchingStatus.MATCHED,
            MatchingStatus.NEW_ENTITY,
            MatchingStatus.MANUAL_CONFIRMED,
        }
        if self.entity_id is not None and self.matching_status not in linked_statuses:
            raise ValueError("观测已关联实体时，关联状态必须为已匹配、规则新建或人工确认")
        if self.entity_id is None and self.matching_status in linked_statuses:
            raise ValueError("关联状态表示已建立身份时必须提供 entity_id")
        return self


class ObservationAssociationHistory(DomainModel):
    """观测身份关联的追加式变更历史。

    每条记录保存关联前、后的实体与状态。任何自动关联、人工确认、改绑或暂缓
    都会追加一条新记录，旧记录永不更新或删除。
    """

    id: UUID = Field(default_factory=uuid4)
    observation_id: UUID
    previous_entity_id: UUID | None = None
    new_entity_id: UUID | None = None
    previous_status: MatchingStatus
    new_status: MatchingStatus
    previous_method: MatchingMethod = MatchingMethod.NONE
    new_method: MatchingMethod = MatchingMethod.NONE
    previous_confidence: StrictConfidence | None = None
    new_confidence: StrictConfidence | None = None
    reason: str = Field(default="", max_length=300)
    actor: str = Field(default="user", max_length=40)
    created_at: AwareDateTime = Field(default_factory=utc_now)
