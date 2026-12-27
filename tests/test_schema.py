"""观测 JSON Schema：合法样例、非法结构与中文错误提示。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from chronospace.errors import ObservationImportError
from chronospace.perception.schema import parse_observations_json
from tests.conftest import PROJECT_SAMPLES


def _raw(objects: list[dict] | None = None, **extra: object) -> str:
    payload: dict[str, object] = {
        "objects": objects
        if objects is not None
        else [
            {
                "label": "白色水杯",
                "category": "cup",
                "attributes": {"color": "white"},
                "bounding_box": [0.1, 0.2, 0.3, 0.5],
                "confidence": 0.9,
            }
        ]
    }
    payload.update(extra)
    return json.dumps(payload, ensure_ascii=False)


def test_valid_payload_defaults_and_minimal_fields():
    payload = parse_observations_json(
        _raw(
            [
                {
                    "label": "  白色水杯 ",
                    "category": " cup ",
                    "bounding_box": [0, 0.1, 1, 1],
                    "confidence": 1,
                }
            ]
        )
    )
    assert payload.schema_version == "1.0"
    assert payload.is_demo is False
    assert payload.notice is None
    item = payload.objects[0]
    assert item.label == "白色水杯"
    assert item.category == "cup"
    assert item.attributes == {}
    assert item.bounding_box == (0.0, 0.1, 1.0, 1.0)
    assert item.confidence == 1.0


@pytest.mark.parametrize("path", sorted(PROJECT_SAMPLES.glob("demo_*.json")))
def test_all_bundled_samples_are_valid_and_marked_demo(path: Path):
    payload = parse_observations_json(path.read_bytes())
    assert payload.is_demo is True
    assert payload.notice and "演示数据" in payload.notice
    assert len(payload.objects) >= 3
    for item in payload.objects:
        x_min, y_min, x_max, y_max = item.bounding_box
        assert 0.0 <= x_min < x_max <= 1.0
        assert 0.0 <= y_min < y_max <= 1.0
        assert 0.0 <= item.confidence <= 1.0


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("{", "JSON 语法错误"),
        ("", "JSON 内容为空"),
        ("[]", "顶层结构必须为 JSON 对象"),
        (json.dumps({}), "objects：缺少必填字段"),
        (json.dumps({"objects": []}), "objects：至少需要 1 项"),
        (json.dumps({"objects": "白色水杯"}), "objects：必须为数组"),
    ],
)
def test_malformed_documents_have_chinese_errors(raw: str, expected: str):
    with pytest.raises(ObservationImportError) as error:
        parse_observations_json(raw)
    assert expected in str(error.value)


@pytest.mark.parametrize(
    ("mutate", "expected"),
    [
        (lambda item: item.pop("label"), "label（物体名称）：缺少必填字段"),
        (lambda item: item.pop("category"), "category（物体类别）：缺少必填字段"),
        (lambda item: item.pop("bounding_box"), "bounding_box（检测框）：缺少必填字段"),
        (lambda item: item.pop("confidence"), "confidence（置信度）：缺少必填字段"),
        (lambda item: item.update(label=123), "label（物体名称）：物体名称必须为非空字符串"),
        (lambda item: item.update(label="   "), "物体名称不能为空"),
        (lambda item: item.update(category=[]), "object_category_placeholder"),
        (lambda item: item.update(attributes=["color"]), "attributes 必须为 JSON 对象"),
        (lambda item: item.update(confidence="0.9"), "置信度必须为数值"),
        (lambda item: item.update(confidence=True), "置信度必须为数值"),
        (lambda item: item.update(confidence=-0.01), "置信度必须在 0 到 1 之间"),
        (lambda item: item.update(confidence=1.01), "置信度必须在 0 到 1 之间"),
        (lambda item: item.update(confidence=float("nan")), "置信度必须为有限数值"),
        (lambda item: item.update(bounding_box=[0.1, 0.2, 0.3]), "检测框必须恰好包含 4 个数值"),
        (lambda item: item.update(bounding_box=[0.1, 0.2, "0.3", 0.4]), "检测框的每个坐标必须为数值"),
        (lambda item: item.update(bounding_box=[True, 0.2, 0.3, 0.4]), "检测框的每个坐标必须为数值"),
        (lambda item: item.update(bounding_box=[-0.01, 0.2, 0.3, 0.4]), "检测框坐标必须在 0 到 1 之间"),
        (lambda item: item.update(bounding_box=[0.1, 0.2, 1.01, 0.4]), "检测框坐标必须在 0 到 1 之间"),
        (lambda item: item.update(bounding_box=[0.4, 0.2, 0.3, 0.4]), "x_max 必须大于 x_min"),
        (lambda item: item.update(bounding_box=[0.1, 0.4, 0.3, 0.4]), "y_max 必须大于 y_min"),
        (lambda item: item.update(bounding_box=[0.1, 0.2, 0.1002, 0.4]), "检测框过小"),
        (lambda item: item.update(bounding_box="0.1,0.2,0.3,0.4"), "检测框必须为"),
        (lambda item: item.update(bounding_box=[0.1, float("inf"), 0.3, 0.4]), "检测框坐标必须为有限数值"),
        (lambda item: item.update(extra_field=1), "不允许的字段"),
    ],
)
def test_invalid_object_fields_report_precise_chinese_errors(mutate, expected: str):
    item = {
        "label": "白色水杯",
        "category": "cup",
        "attributes": {"color": "white"},
        "bounding_box": [0.1, 0.2, 0.3, 0.5],
        "confidence": 0.9,
    }
    mutate(item)
    with pytest.raises(ObservationImportError) as error:
        parse_observations_json(json.dumps({"objects": [item]}, ensure_ascii=False))
    text = str(error.value)
    if expected == "object_category_placeholder":
        assert "objects[0].category" in text
        assert "必须为非空字符串" in text
    else:
        assert expected in text
    assert "objects[0]" in text


def test_top_level_flags_and_unknown_fields_are_strict():
    with pytest.raises(ObservationImportError, match="仅支持 schema_version"):
        parse_observations_json(_raw(schema_version="2.0"))
    with pytest.raises(ObservationImportError, match="is_demo 必须为布尔值"):
        parse_observations_json(_raw(is_demo="yes"))
    with pytest.raises(ObservationImportError, match="不允许的字段"):
        parse_observations_json(_raw(unknown_key="x"))
    with pytest.raises(ObservationImportError, match="顶层结构"):
        parse_observations_json("null")


def test_non_utf8_bytes_and_non_text_input_are_rejected():
    with pytest.raises(ObservationImportError, match="UTF-8"):
        parse_observations_json(b"\xff\xfe\x00")
    with pytest.raises(ObservationImportError, match="文本或 UTF-8 字节"):
        parse_observations_json(123)  # type: ignore[arg-type]
