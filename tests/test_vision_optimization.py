"""Task 003 纯逻辑测试：扩展词表、NMS、演示数据来源判定。"""

from __future__ import annotations

import shutil

import pytest

from chronospace.perception.schema import DetectedObject
from chronospace.vision.postprocess import apply_class_aware_nms, box_iou
from chronospace.vision.provenance import is_demo_image_path
from chronospace.vision.taxonomy import (
    DEFAULT_TEXT_PROMPT,
    EXTENDED_TARGET_CLASSES,
    EXTENDED_TEXT_PROMPT,
    EXTRA_TARGET_CLASSES,
    TARGET_CLASSES,
    build_text_prompt,
    convert_predictions,
    match_target,
)


def _det(category: str, box: list[float], confidence: float) -> DetectedObject:
    return DetectedObject(
        label={"mouse": "鼠标", "cup": "水杯", "book": "书本"}.get(category, category),
        category=category,
        attributes={"raw_label": category},
        bounding_box=box,
        confidence=confidence,
    )


def test_expanded_taxonomy_adds_six_classes_without_changing_original_eight():
    assert len(TARGET_CLASSES) == 8
    assert len(EXTRA_TARGET_CLASSES) == 6
    assert len(EXTENDED_TARGET_CLASSES) == 14
    assert [(t.category, t.label) for t in EXTRA_TARGET_CLASSES] == [
        ("glasses", "眼镜"),
        ("earbuds_case", "耳机盒"),
        ("laptop", "笔记本电脑"),
        ("monitor", "显示器"),
        ("cable", "线缆"),
        ("speaker", "音箱"),
    ]
    assert DEFAULT_TEXT_PROMPT == "cup. keyboard. mouse. cell phone. book. bottle. wallet. keys."
    assert EXTENDED_TEXT_PROMPT == (
        "cup. keyboard. mouse. cell phone. book. bottle. wallet. keys. "
        "glasses. earbuds case. laptop. monitor. cable. speaker."
    )
    assert build_text_prompt(TARGET_CLASSES) == DEFAULT_TEXT_PROMPT
    assert build_text_prompt(EXTENDED_TARGET_CLASSES) == EXTENDED_TEXT_PROMPT
    with pytest.raises(ValueError):
        build_text_prompt(())


@pytest.mark.parametrize(
    ("raw", "category"),
    [
        ("glasses", "glasses"),
        ("a pair of eyeglasses", "glasses"),
        ("spectacles on desk", "glasses"),
        ("earbuds case", "earbuds_case"),
        ("a white earbud case", "earbuds_case"),
        ("wireless earbuds case", "earbuds_case"),
        ("laptop", "laptop"),
        ("a silver laptop computer", "laptop"),
        ("computer monitor", "monitor"),
        ("monitor", "monitor"),
        ("usb cable", "cable"),
        ("charging cable", "cable"),
        ("bluetooth speaker", "speaker"),
        ("speaker", "speaker"),
    ],
)
def test_expanded_aliases_map_to_new_categories(raw, category):
    target = match_target(raw, EXTENDED_TARGET_CLASSES)
    assert target is not None and target.category == category


def test_original_taxonomy_does_not_map_new_categories_and_vice_versa():
    assert match_target("glasses", TARGET_CLASSES) is None
    assert match_target("laptop", TARGET_CLASSES) is None
    assert match_target("cup", EXTENDED_TARGET_CLASSES).category == "cup"
    # "notebook" 在原始映射是书本；扩展仍保留该别名，不因新增 laptop 而冲突。
    assert match_target("notebook", EXTENDED_TARGET_CLASSES).category == "book"


def test_convert_predictions_accepts_extended_targets_and_no_truncation():
    outcome = convert_predictions(
        [
            ("glasses", 0.91, [0.36, 0.26, 0.73, 0.41]),
            ("a laptop computer", 0.80, [0.4, 0.5, 0.9, 0.9]),
        ],
        target_classes=EXTENDED_TARGET_CLASSES,
        max_detections=None,
    )
    assert [d.category for d in outcome.detections] == ["glasses", "laptop"]
    assert [d.label for d in outcome.detections] == ["眼镜", "笔记本电脑"]
    assert outcome.truncated == 0


def test_box_iou_basic_and_degenerate():
    assert box_iou([0, 0, 1, 1], [0, 0, 1, 1]) == pytest.approx(1.0)
    assert box_iou([0, 0, 1, 1], [0, 0, 1, 0.5]) == pytest.approx(0.5)
    assert box_iou([0, 0, 0.1, 0.1], [0.9, 0.9, 1, 1]) == 0.0
    assert box_iou([0, 0, 0, 0], [0, 0, 1, 1]) == 0.0


def test_nms_suppresses_only_same_category_and_records_audit_metadata():
    dets = [
        _det("mouse", [0.10, 0.10, 0.30, 0.30], 0.90),
        _det("mouse", [0.11, 0.10, 0.30, 0.30], 0.80),  # 与 0.90 同类高 IoU -> 抑制
        _det("cup", [0.10, 0.10, 0.30, 0.30], 0.70),  # 异类重叠 -> 保留
        _det("mouse", [0.70, 0.70, 0.90, 0.90], 0.60),  # 同类但无重叠 -> 保留
        _det("mouse", [0.10, 0.10, 0.30, 0.30], 0.50),  # 被 0.90 抑制
    ]
    result = apply_class_aware_nms(dets, iou_threshold=0.45, max_detections=50)
    assert [(d.category, d.confidence) for d in result.detections] == [
        ("mouse", 0.90),
        ("cup", 0.70),
        ("mouse", 0.60),
    ]
    candidates = result.candidates
    assert [c.kept for c in candidates] == [True, False, True, True, False]
    assert [c.included for c in candidates] == [True, False, True, True, False]
    assert candidates[1].suppressed_by == 0 and candidates[1].iou_with_suppressor > 0.45
    assert candidates[4].suppressed_by == 0
    assert result.truncated == 0
    # 不修改输入列表/对象
    assert dets[0].bounding_box == (0.10, 0.10, 0.30, 0.30)


def test_nms_threshold_is_configurable_and_boundary_is_strict_greater():
    a = _det("mouse", [0.0, 0.0, 1.0, 1.0], 0.9)
    b = _det("mouse", [0.0, 0.0, 1.0, 0.5], 0.8)  # IoU == 0.5
    assert box_iou(a.bounding_box, b.bounding_box) == pytest.approx(0.5)
    # 阈值等于 IoU 时不抑制（仅 IoU > threshold 才抑制）
    equal_threshold = apply_class_aware_nms([a, b], iou_threshold=0.5)
    assert len(equal_threshold.detections) == 2 and all(c.kept for c in equal_threshold.candidates)
    stricter = apply_class_aware_nms([a, b], iou_threshold=0.49)
    assert len(stricter.detections) == 1 and not stricter.candidates[1].kept
    loose = apply_class_aware_nms([a, b], iou_threshold=0.95)
    assert len(loose.detections) == 2
    disabled = apply_class_aware_nms([a, b], iou_threshold=None)
    assert len(disabled.detections) == 2 and all(c.kept for c in disabled.candidates)
    with pytest.raises(ValueError):
        apply_class_aware_nms([a], iou_threshold=0.0)
    with pytest.raises(ValueError):
        apply_class_aware_nms([a], iou_threshold=1.1)


def test_nms_max_detections_truncates_after_suppression_and_keeps_raw_flags():
    dets = [
        _det("mouse", [0.1, 0.1, 0.2, 0.2], 0.9),
        _det("cup", [0.3, 0.3, 0.4, 0.4], 0.8),
        _det("book", [0.5, 0.5, 0.6, 0.6], 0.7),
    ]
    result = apply_class_aware_nms(dets, iou_threshold=0.45, max_detections=2)
    assert [d.category for d in result.detections] == ["mouse", "cup"]
    assert [c.kept for c in result.candidates] == [True, True, True]
    assert [c.included for c in result.candidates] == [True, True, False]
    assert result.truncated == 1


def test_provenance_marks_demo_samples_even_when_copied_but_not_real_photos(tmp_path):
    project_root = __import__("pathlib").Path(__file__).resolve().parents[1]
    demo = project_root / "data" / "samples" / "images" / "demo_desk_v2.png"
    assert is_demo_image_path(demo, project_root=project_root) is True
    copied = tmp_path / "renamed_copy.png"
    shutil.copyfile(demo, copied)
    assert is_demo_image_path(copied) is True
    # 真实桌面数据集（若存在）不应被误判为演示数据
    real = project_root / "experiments" / "datasets" / "desktop" / "MVIMG_20270101_172038.jpg"
    if real.exists():
        assert is_demo_image_path(real) is False
    # 临时目录里新建的非演示图片
    from PIL import Image

    real_like = tmp_path / "photo.jpg"
    Image.new("RGB", (64, 48), (120, 140, 160)).save(real_like, format="JPEG")
    assert is_demo_image_path(real_like) is False
