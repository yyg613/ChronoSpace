"""视觉实验的纯逻辑测试：中文类别映射与 DetectedObject 转换（不需要 torch）。"""

from __future__ import annotations

import json

import pytest

from chronospace.errors import ObservationImportError
from chronospace.perception.schema import parse_observations_json
from chronospace.vision.taxonomy import (
    DEFAULT_TEXT_PROMPT,
    TARGET_CLASSES,
    TargetClass,
    convert_predictions,
    match_target,
    normalize_label_text,
)


def test_eight_priority_targets_keep_order_chinese_labels_and_existing_categories():
    assert [(item.category, item.label) for item in TARGET_CLASSES] == [
        ("cup", "水杯"),
        ("keyboard", "键盘"),
        ("mouse", "鼠标"),
        ("phone", "手机"),
        ("book", "书本"),
        ("bottle", "瓶子"),
        ("wallet", "钱包"),
        ("keys", "钥匙串"),
    ]
    assert DEFAULT_TEXT_PROMPT == "cup. keyboard. mouse. cell phone. book. bottle. wallet. keys."
    assert len({item.category for item in TARGET_CLASSES}) == 8
    assert len(set(DEFAULT_TEXT_PROMPT.split(". "))) == 8


def test_normalize_label_text_handles_case_punctuation_underscores_and_unicode_width():
    assert normalize_label_text("  A  White_Coffee-Cup!! ") == "a white coffee cup"
    assert normalize_label_text("ＣＥＬＬ　ＰＨＯＮＥ") == "cell phone"
    with pytest.raises(TypeError):
        normalize_label_text(None)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("raw_label", "category", "label"),
    [
        ("cup", "cup", "水杯"),
        ("cup.", "cup", "水杯"),
        ("a white coffee cup on the desk", "cup", "水杯"),
        ("mug", "cup", "水杯"),
        ("KeyBoard", "keyboard", "键盘"),
        ("a computer_keyboard", "keyboard", "键盘"),
        ("computer mouse", "mouse", "鼠标"),
        ("wireless mouse", "mouse", "鼠标"),
        ("cell phone", "phone", "手机"),
        ("smartphone", "phone", "手机"),
        ("mobile phone on table", "phone", "手机"),
        ("book", "book", "书本"),
        ("books", "book", "书本"),
        ("notebook", "book", "书本"),
        ("water bottle", "bottle", "瓶子"),
        ("a plastic bottle", "bottle", "瓶子"),
        ("leather wallet", "wallet", "钱包"),
        ("purse", "wallet", "钱包"),
        ("keys", "keys", "钥匙串"),
        ("key chain", "keys", "钥匙串"),
        ("keychain", "keys", "钥匙串"),
    ],
)
def test_match_target_maps_prompt_and_common_aliases(raw_label, category, label):
    target = match_target(raw_label)
    assert target is not None
    assert target.category == category
    assert target.label == label


@pytest.mark.parametrize(
    "raw_label",
    ["", "   ", "laptop", "cat", "headphones", "cupboard", "mousepad", "water", "钱包"],
)
def test_match_target_does_not_guess_unknown_or_partial_word_labels(raw_label):
    # "headphones" 不能因包含 "phone" 就映射为手机；"cupboard" 也不能映射为水杯。
    assert match_target(raw_label) is None


def test_convert_predictions_returns_existing_detected_objects_with_normalized_boxes_and_order():
    outcome = convert_predictions(
        [
            ("cup", 0.61, [0.10, 0.20, 0.30, 0.60]),
            ("a coffee cup", 0.91, [0.50, 0.25, 0.80, 0.85]),
            ("cell phone", 0.75, [0.12, 0.13, 0.22, 0.33]),
        ]
    )
    assert [item.category for item in outcome.detections] == ["cup", "phone", "cup"]
    first, second, third = outcome.detections
    assert first.label == "水杯" and first.confidence == pytest.approx(0.91)
    assert first.bounding_box == pytest.approx((0.50, 0.25, 0.80, 0.85))
    assert first.attributes == {"raw_label": "a coffee cup"}
    assert second.label == "手机" and second.category == "phone"
    assert third.confidence == pytest.approx(0.61)
    assert outcome.skipped_unmapped == 0 and outcome.skipped_invalid == 0
    # 返回值类型正是现有感知 Schema 的 DetectedObject，并保留严格字段。
    from chronospace.perception.schema import DetectedObject

    assert all(isinstance(item, DetectedObject) for item in outcome.detections)
    assert set(first.model_dump().keys()) == {
        "label",
        "category",
        "attributes",
        "bounding_box",
        "confidence",
    }


def test_convert_predictions_clamps_boxes_and_records_unmapped_invalid_and_truncated():
    outcome = convert_predictions(
        [
            ("laptop", 0.99, [0.1, 0.1, 0.5, 0.5]),
            ("cat", 0.95, [0.1, 0.1, 0.5, 0.5]),
            ("cup", 0.80, [-0.01, 0.20, 0.30, 0.60]),
            ("mouse", 0.70, [0.5, 0.2, 0.5, 0.6]),  # 宽度为 0 的退化框
            ("keyboard", 0.72, [0.20, 0.30, 0.60, 0.70]),
            ("book", 0.65, [0.1, 0.1, 0.2, 0.2]),
            ("book", float("nan"), [0.1, 0.1, 0.2, 0.2]),
        ],
        max_detections=2,
    )
    assert [item.category for item in outcome.detections] == ["cup", "keyboard"]
    assert outcome.detections[0].bounding_box == pytest.approx((0.0, 0.20, 0.30, 0.60))
    assert outcome.unmapped_labels == ("laptop", "cat")
    assert outcome.skipped_unmapped == 2
    assert outcome.skipped_invalid == 2
    # 通过校验的候选为 cup / keyboard / book，共 3 个；只保留 2 个，因此截断 1 个。
    assert outcome.truncated == 1
    assert len(outcome.detections) == 2


def test_target_hints_resolve_multi_category_raw_phrase_without_guessing():
    # Grounding DINO 的原始短语可能跨越多个类别；检测器会传入 token 概率选出的 hint。
    wallet = next(item for item in TARGET_CLASSES if item.category == "wallet")
    phone = next(item for item in TARGET_CLASSES if item.category == "phone")
    raw = ("cell phone wallet", 0.3941, [0.1815, 0.6047, 0.3781, 0.7983])
    hinted = convert_predictions([raw], target_hints=[wallet])
    assert [item.category for item in hinted.detections] == ["wallet"]
    assert hinted.detections[0].label == "钱包"
    # 保留真实模型短语以便审计，而不是改写为单一别名。
    assert hinted.detections[0].attributes["raw_label"] == "cell phone wallet"
    # 明确传入 None 表示该预测不应被猜测为任何类别。
    rejected = convert_predictions([raw], target_hints=[None])
    assert rejected.detections == ()
    assert rejected.unmapped_labels == ("cell phone wallet",)
    assert rejected.skipped_unmapped == 1
    other = convert_predictions([raw], target_hints=[phone])
    assert other.detections[0].category == "phone"
    with pytest.raises(ValueError, match="一一对应"):
        convert_predictions([raw], target_hints=[])


def test_convert_predictions_empty_input_and_custom_taxonomy():
    empty = convert_predictions([])
    assert empty.detections == ()
    assert empty.skipped_invalid == 0 and empty.truncated == 0
    custom = (
        TargetClass(
            category="monitor",
            label="显示器",
            prompt="monitor",
            aliases=("screen",),
            color="#000000",
        ),
    )
    custom_result = convert_predictions(
        [("screen", 0.88, [0.1, 0.1, 0.9, 0.9]), ("cup", 0.9, [0.1, 0.1, 0.2, 0.2])],
        target_classes=custom,
    )
    assert [item.category for item in custom_result.detections] == ["monitor"]
    assert custom_result.detections[0].label == "显示器"
    assert custom_result.unmapped_labels == ("cup",)
    with pytest.raises(ValueError):
        convert_predictions([], max_detections=0)
    with pytest.raises(ValueError):
        convert_predictions([], max_detections=True)  # type: ignore[arg-type]


def test_conversion_json_roundtrips_through_existing_observation_import_schema():
    outcome = convert_predictions(
        [
            ("cup", 0.912345, [0.125, 0.25, 0.3, 0.65]),
            ("keys", 0.8789, [0.76, 0.30, 0.92, 0.45]),
        ]
    )
    payload = {
        "schema_version": "1.0",
        "is_demo": False,
        "notice": "本地零样本模型输出，待人工核验。",
        "objects": [item.model_dump(mode="json") for item in outcome.detections],
    }
    parsed = parse_observations_json(json.dumps(payload, ensure_ascii=False))
    assert len(parsed.objects) == 2
    assert [item.label for item in parsed.objects] == ["水杯", "钥匙串"]
    assert [item.category for item in parsed.objects] == ["cup", "keys"]
    assert parsed.objects[0].bounding_box == pytest.approx((0.125, 0.25, 0.3, 0.65))
    assert parsed.objects[0].confidence == pytest.approx(0.912345)
    assert parsed.objects[1].attributes["raw_label"] == "keys"
    with pytest.raises(ObservationImportError):
        parse_observations_json(json.dumps({"objects": []}))


def test_runtime_model_path_resolution_respects_explicit_and_environment(tmp_path, monkeypatch):
    from chronospace.vision import runtime

    default = runtime.resolve_model_dir(None)
    assert default == runtime.DEFAULT_MODEL_DIR
    explicit = tmp_path / "my-model"
    assert runtime.resolve_model_dir(explicit) == explicit.resolve()
    monkeypatch.setenv("CHRONOSPACE_VISION_MODEL_DIR", str(tmp_path / "env-model"))
    assert runtime.resolve_model_dir(None) == (tmp_path / "env-model").resolve()
    assert runtime.resolve_model_dir(explicit) == explicit.resolve()
    assert runtime.MODEL_REPO_ID == "IDEA-Research/grounding-dino-tiny"
    assert len(runtime.MODEL_REVISION) == 40
    assert "pytorch_model.bin" not in runtime.MODEL_ALLOW_PATTERNS
    assert "model.safetensors" in runtime.MODEL_REQUIRED_FILES
