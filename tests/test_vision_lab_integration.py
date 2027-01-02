r"""Task 003 真实模型集成测试（仅在安装 torch + 本地权重的 .venv-vision 中运行）。

在主应用 .venv 中因缺少 torch 自动跳过；在视觉环境中可用：
    .\.venv-vision\Scripts\python.exe -m pytest -q tests\test_vision_lab_integration.py
"""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, ImageOps

pytest.importorskip("torch")

from chronospace.vision.detector import GroundingDinoDetector  # noqa: E402
from chronospace.vision.postprocess import box_iou  # noqa: E402
from chronospace.vision.runtime import DEFAULT_MODEL_DIR, missing_model_files  # noqa: E402
from chronospace.vision.taxonomy import (  # noqa: E402
    EXTENDED_TARGET_CLASSES,
    EXTENDED_TEXT_PROMPT,
)
from chronospace.vision_lab.service import LabService  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DESKTOP_DIR = PROJECT_ROOT / "experiments" / "datasets" / "desktop"


@pytest.fixture(scope="module")
def real_images() -> list[Path]:
    if missing_model_files(DEFAULT_MODEL_DIR):
        pytest.skip("本地 Grounding DINO Tiny 权重不完整，跳过真实模型测试")
    images = sorted(DESKTOP_DIR.glob("*.jpg"))
    if not images:
        pytest.skip("experiments/datasets/desktop 中没有真实照片")
    return images


def _load_image(path: Path) -> Image.Image:
    with Image.open(path) as opened:
        return ImageOps.exif_transpose(opened).convert("RGB")


def test_detector_runtime_vocab_thresholds_and_nms_are_configurable_without_reload(real_images):
    detector = GroundingDinoDetector(
        DEFAULT_MODEL_DIR,
        device="auto",
        box_threshold=0.30,
        text_threshold=0.25,
        nms_iou_threshold=0.45,
        max_detections=50,
        target_classes=EXTENDED_TARGET_CLASSES,
        text_prompt=EXTENDED_TEXT_PROMPT,
    )
    image = _load_image(real_images[0])
    outcome = detector.detect_image(image, box_threshold=0.30, text_threshold=0.25, nms_iou_threshold=0.45)
    assert outcome.box_threshold == 0.30 and outcome.text_threshold == 0.25
    assert outcome.nms_iou_threshold == 0.45
    assert len(outcome.raw_candidates) == len(outcome.nms_kept) == len(outcome.nms_included)
    assert len(outcome.detections) == sum(outcome.nms_included)
    for i, first in enumerate(outcome.detections):
        for second in outcome.detections[i + 1 :]:
            if first.category == second.category:
                assert box_iou(first.bounding_box, second.bounding_box) <= 0.45 + 1e-9
    # 扩展词表在真实桌面图 172038 上实际检出眼镜（模型真实输出，非硬编码结果）
    glasses = [d for d in outcome.detections if d.category == "glasses"]
    assert glasses and glasses[0].confidence > 0.8
    # 动态提高阈值可减少/改变输出，且不改变模型权重或词表
    strict_outcome = detector.detect_image(image, box_threshold=0.90, text_threshold=0.25, nms_iou_threshold=0.45)
    assert strict_outcome.box_threshold == 0.90
    assert len(strict_outcome.detections) <= len(outcome.detections)
    # 关闭 NMS 的这次调用不会抑制，实例默认设置仍保持不变
    no_nms = detector.detect_image(image, box_threshold=0.30, text_threshold=0.25, nms_iou_threshold=None)
    assert no_nms.nms_iou_threshold is None and no_nms.nms_suppressed_count == 0
    assert detector.nms_iou_threshold == 0.45
    # 切换到词表子集不重载权重
    detector.set_vocabulary(
        [t for t in EXTENDED_TARGET_CLASSES if t.category in {"mouse", "keyboard"}]
    )
    assert "glasses" not in detector.text_prompt
    subset = detector.detect_image(image, box_threshold=0.30, text_threshold=0.25)
    assert all(d.category in {"mouse", "keyboard"} for d in subset.detections)


def test_lab_service_real_batch_loads_model_once_and_original_vs_extended_records(real_images, tmp_path):
    service = LabService(
        dataset_dir=DESKTOP_DIR,
        data_dir=tmp_path / "lab",
        model_dir=DEFAULT_MODEL_DIR,
        device="auto",
        warmup=True,
    )
    try:
        images = service.list_images()
        assert len(images) == 4 and all(not image.is_demo for image in images)
        first_key = "MVIMG_20270101_172038.jpg" if any(i.image_key == "MVIMG_20270101_172038.jpg" for i in images) else images[0].image_key
        second_key = next(i.image_key for i in images if i.image_key != first_key)
        original_batch = service.run_batch([first_key, second_key], "original", box_threshold=0.30, text_threshold=0.25, nms_enabled=True, nms_iou_threshold=0.45)
        assert not original_batch["errors"] and len(original_batch["runs"]) == 2
        loads_after_original = service.model_load_count
        assert loads_after_original == 1
        extended_batch = service.run_batch([first_key, second_key], "extended", box_threshold=0.30, text_threshold=0.25, nms_enabled=True, nms_iou_threshold=0.45)
        assert not extended_batch["errors"] and len(extended_batch["runs"]) == 2
        assert service.model_load_count == 1
        original_run = original_batch["runs"][0]
        extended_run = extended_batch["runs"][0]
        assert original_run["config_id"] != extended_run["config_id"]
        assert len(original_run["vocabulary"]) == 8 and len(extended_run["vocabulary"]) == 14
        assert original_run["timing"]["inference_ms"] > 0
        assert original_run["memory"]["cuda_active"] == (str(service._detector.device).startswith("cuda"))
        if original_run["memory"]["cuda_active"]:
            assert original_run["memory"]["peak_allocated_mib"] > 500
        # 原始预测全部保留，NMS 仅标记 kept/included，不删除被抑制候选
        assert len(original_run["raw_predictions"]) >= sum(1 for p in original_run["raw_predictions"] if p["included_in_final"])
        extended_final = [p for p in extended_run["raw_predictions"] if p["included_in_final"]]
        assert any(p["category"] == "glasses" for p in extended_final)
        # 未确认人工标注时绝不生成 P/R/F1
        comparisons = service.config_comparisons()
        assert len(comparisons) == 2
        assert all(c["status"] == "no_confirmed_annotations" and c["precision"] is None for c in comparisons)
    finally:
        # 不删除 tmp_path 里的实验数据（pytest 管理）；显式释放模型引用以便其他测试。
        service._detector = None
