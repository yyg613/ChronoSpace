"""界面纯辅助函数：手动录入转换、标注构造、短编号与转义。"""

from __future__ import annotations

import pandas as pd
import pytest

from chronospace.config.settings import Settings
from chronospace.domain.enums import ObservationSource
from chronospace.ui.capture import _MANUAL_COLUMNS, _manual_error, _manual_objects
from chronospace.ui.components import (
    badge,
    esc,
    observation_annotations,
    short_entity_id,
    status_badge,
)
from chronospace.domain.enums import ChangeEventType, MatchingStatus
from tests.support import make_object


def _row(**updates):
    row = {
        "名称": "白色水杯",
        "类别": "cup",
        "颜色": "white",
        "x_min": 0.1,
        "y_min": 0.2,
        "x_max": 0.3,
        "y_max": 0.5,
        "置信度": 0.9,
    }
    row.update(updates)
    return row


def test_manual_empty_table_is_not_an_error_and_cannot_be_saved():
    empty = pd.DataFrame([{column: None for column in _MANUAL_COLUMNS}])
    assert _manual_objects(empty) == ([], None)
    empty_strings = pd.DataFrame([{column: "" for column in _MANUAL_COLUMNS}])
    assert _manual_objects(empty_strings) == ([], None)
    assert _manual_objects(pd.DataFrame(columns=_MANUAL_COLUMNS)) == ([], None)


def test_manual_rows_convert_to_detected_objects_with_attributes_and_dynamic_blank_rows():
    frame = pd.DataFrame(
        [
            _row(),
            {column: None for column in _MANUAL_COLUMNS},
            _row(**{"名称": "黑色鼠标", "类别": "mouse", "颜色": "", "x_min": 0.6, "x_max": 0.75, "置信度": 0.8}),
        ]
    )
    objects, error = _manual_objects(frame)
    assert error is None
    assert [item.label for item in objects] == ["白色水杯", "黑色鼠标"]
    first = objects[0]
    assert first.category == "cup"
    assert first.attributes == {"color": "white"}
    assert first.bounding_box == pytest.approx((0.1, 0.2, 0.3, 0.5))
    assert first.confidence == 0.9
    assert objects[1].attributes == {}
    assert objects[1].bounding_box == pytest.approx((0.6, 0.2, 0.75, 0.5))
    assert objects[1].confidence == 0.8


def test_manual_invalid_rows_report_row_number_and_chinese_reason():
    objects, error = _manual_objects(pd.DataFrame([_row(**{"x_max": 0.05})]))
    assert objects == []
    assert error is not None
    assert error.startswith("手动录入校验失败：")
    assert "第 1 行" in error
    assert "检测框无效" in error

    objects, error = _manual_objects(
        pd.DataFrame([_row(), _row(**{"名称": "黑色鼠标", "类别": "mouse", "置信度": None})])
    )
    assert objects == []
    assert error is not None
    assert "第 2 行" in error
    assert "置信度" in error and "必须为数值" in error


def test_manual_error_path_rewrites_objects_index_to_row_number():
    assert _manual_error("objects[0].label（物体名称）：缺少必填字段") == "第 1 行 · label（物体名称）：缺少必填字段"
    assert _manual_error("objects[12].bounding_box（检测框）：检测框坐标必须在 0 到 1 之间") == (
        "第 13 行 · bounding_box（检测框）：检测框坐标必须在 0 到 1 之间"
    )
    assert _manual_error("其他错误") == "其他错误"


def test_annotation_helpers_mark_identity_and_escape_user_content():
    # 使用真实观测对象验证“未关联用灰蓝色、已关联用深蓝”的视觉语义。
    from datetime import datetime, timezone
    from uuid import uuid4

    from chronospace.domain.observation import Observation

    now = datetime(2026, 12, 24, 1, 0, tzinfo=timezone.utc)
    common = dict(
        snapshot_id=uuid4(),
        label="白色水杯",
        category="cup",
        bounding_box=(0.1, 0.2, 0.3, 0.5),
        confidence=0.95,
        observed_at=now,
        source=ObservationSource.MANUAL,
    )
    unlinked = Observation(**common)
    linked_obs = Observation(
        **common,
        entity_id=uuid4(),
        matching_status=MatchingStatus.MANUAL_CONFIRMED,
        matching_confidence=1.0,
    )
    annotations = observation_annotations([unlinked, linked_obs])
    assert annotations[0].color == "#64748B"
    assert annotations[1].color == "#1D4ED8"
    assert annotations[0].label == "白色水杯 · 95%"
    assert annotations[1].bounding_box == (0.1, 0.2, 0.3, 0.5)
    assert esc("<script>alert(1)</script>") == "&lt;script&gt;alert(1)&lt;/script&gt;"
    assert "首次观测" in badge(ChangeEventType.FIRST_OBSERVED)
    assert "身份歧义" in status_badge(MatchingStatus.AMBIGUOUS)
    assert short_entity_id("ff77f40e-1234-5678-9abc-def012345678") == "E-FF77F40E"
