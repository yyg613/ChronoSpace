"""Task 004 真实模型集成测试（仅在 .venv-vision 运行）：DINO 框 → SAM 2.1 Tiny 掩码 → 保存/重载/裁剪/导出。

主环境 .venv 没有 torch，本模块会被跳过；视觉环境使用 --noconftest 运行。
"""

from __future__ import annotations

import io
import shutil
import zipfile
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from PIL import Image  # noqa: E402

from chronospace.vision.runtime import sha256_file  # noqa: E402
from chronospace.vision_lab.masks import load_mask  # noqa: E402
from chronospace.vision_lab.segmentation_service import SegmentationService  # noqa: E402
from chronospace.vision_lab.service import LabService  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_PHOTO = PROJECT_ROOT / "experiments" / "datasets" / "desktop" / "MVIMG_20270101_172038.jpg"


def test_real_dino_to_sam_pipeline_cache_save_reload_crops_export(tmp_path: Path) -> None:
    if not SOURCE_PHOTO.is_file():
        pytest.skip("真实桌面验收照片不存在")
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    shutil.copy2(SOURCE_PHOTO, dataset / SOURCE_PHOTO.name)
    data_dir = tmp_path / "lab"
    lab = LabService(dataset_dir=dataset, data_dir=data_dir, device="auto")
    image = lab.list_images()[0]
    spec = next(spec for spec in lab.list_vocabularies() if spec.vocab_id == "extended")
    run = lab.run_inference(
        image.image_key,
        spec,
        box_threshold=0.30,
        text_threshold=0.25,
        nms_enabled=True,
        nms_iou_threshold=0.45,
        max_detections=50,
    )
    final_preds = [pred for pred in run["raw_predictions"] if pred["included_in_final"]]
    assert len(final_preds) >= 2

    service = SegmentationService(
        lab,
        device="auto",
        max_cached_images=4,
        warmup=True,
    )
    assert service.model_info()["license"] == "Apache-2.0"
    assert service.model_info()["revision"] == "de431c4043854a71d8101e17995dfe596bf101a5"
    assert service.status()["loaded"] is False  # 惰性加载
    result = service.segment_auto(image.image_key)
    assert len(result["segments"]) == len(final_preds)
    assert result["skipped"] == 0
    assert service.model_load_count == 1
    assert service.status()["loaded"] is True
    status = service.status()
    if torch.cuda.is_available():
        assert str(status["actual_device"]).startswith("cuda")
    else:
        assert status["actual_device"] == "cpu"

    first = result["segments"][0]
    assert first["source"] == "auto_box"
    assert first["run_id"] == run["run_id"]
    assert first["detection_box"] == final_preds[0]["bounding_box"]
    assert first["positive_points"] == [] and first["negative_points"] == []
    assert first["width"] == image.width and first["height"] == image.height
    assert first["mask_area_px"] > 0
    assert 0.0 <= float(first["predicted_iou"]) <= 1.0 + 1e-6
    assert first["timing"]["cached_embedding"] is False
    assert (data_dir / first["raw_mask_path"]).is_file()
    raw_mask = load_mask(data_dir / first["raw_mask_path"])
    assert raw_mask.shape == (image.height, image.width)
    assert int(raw_mask.sum()) == first["mask_area_px"]
    for seg in result["segments"][1:]:
        assert seg["timing"]["cached_embedding"] is True
        assert seg["timing"]["encode_ms"] == 0.0
        assert seg["timing"]["decode_ms"] > 0
    if torch.cuda.is_available():
        assert first["memory"]["peak_allocated_mib"] is not None
        assert first["memory"]["peak_allocated_mib"] > 0
    assert status["cached_images"] == 1

    # 同一张图片后续交互点击不应重复编码
    existing_keys = {(seg["run_id"], int(seg["prediction_ordinal"])) for seg in result["segments"]}
    repeated = service.segment_auto(image.image_key, run["run_id"], existing_keys=existing_keys)
    assert repeated["segments"] == [] and repeated["skipped"] == len(final_preds)

    work = [service.work_from_segment(seg) for seg in result["segments"]]
    work[0]["confirmed"] = True
    saved = service.save_mask_work(image.image_key, work, note="集成测试初版")
    assert saved["saved"] == len(work) and saved["deactivated"] == 0
    active = {rev["mask_id"]: rev for rev in saved["revisions"]}
    first_work = work[0]
    first_rev = active[first_work["mask_id"]]
    assert first_rev["status"] == "confirmed" and first_rev["active"] is True
    assert first_rev["human_edited"] is False
    assert sha256_file(data_dir / first_rev["human_mask_path"]) == sha256_file(data_dir / first["raw_mask_path"])
    assert (data_dir / first_rev["crops"]["files"]["tight"]).is_file()
    assert (data_dir / first_rev["crops"]["files"]["context"]).is_file()
    assert (data_dir / first_rev["crops"]["files"]["cutout"]).is_file()
    cutout = Image.open(data_dir / first_rev["crops"]["files"]["cutout"])
    assert cutout.mode == "RGBA"
    assert cutout.width <= image.width and cutout.height <= image.height
    assert abs(cutout.width / cutout.height - (first["mask_bbox"][2] - first["mask_bbox"][0]) * image.width / ((first["mask_bbox"][3] - first["mask_bbox"][1]) * image.height)) < 0.01

    # 真实交互修正（正点+排除点，复用同一图像嵌入）
    ref = work[1]
    refined = service.segment_interactive(
        image.image_key,
        category=ref["category"],
        label=ref["label"],
        positive_points=[[0.23, 0.35]],
        negative_points=[[0.52, 0.20]],
        box_prompt=ref["box_prompt"],
        detection_meta={
            "run_id": ref["run_id"],
            "prediction_ordinal": ref["prediction_ordinal"],
            "prediction_id": ref["prediction_id"],
            "detection_box": ref["detection_box"],
            "detection_confidence": ref["detection_confidence"],
            "image_sha256": image.sha256,
        },
    )
    assert refined["source"] == "interactive_points_box"
    assert refined["timing"]["cached_embedding"] is True and refined["timing"]["encode_ms"] == 0.0
    assert refined["positive_points"] == [[0.23, 0.35]]
    assert refined["negative_points"] == [[0.52, 0.20]]
    assert refined["mask_area_px"] > 0
    ref.update(
        {
            "segmentation_id": refined["segmentation_id"],
            "mask_path": refined["raw_mask_path"],
            "raw_mask_sha256": refined["raw_mask_sha256"],
            "positive_points": refined["positive_points"],
            "negative_points": refined["negative_points"],
            "source": refined["source"],
            "predicted_iou": refined["predicted_iou"],
            "quality_scores": refined["quality_scores"],
            "mask_area_px": refined["mask_area_px"],
            "bbox": refined["detection_box"] or refined["mask_bbox"],
            "confirmed": False,
            "saved": False,
        }
    )
    refined_saved = service.save_mask_work(image.image_key, work, note="点修正")
    ref_revs = [rev for rev in refined_saved["revisions"] if rev["mask_id"] == ref["mask_id"]]
    assert len(ref_revs) == 1 and ref_revs[0]["revision_number"] == 2
    assert ref_revs[0]["human_edited"] is True and ref_revs[0]["human_edited"] == 1
    assert ref_revs[0]["segmentation_id"] == refined["segmentation_id"]
    assert active[ref["mask_id"]]["human_mask_path"] != ref_revs[0]["human_mask_path"]

    loaded_work = service.get_segmentation_work(image.image_key)
    by_id = {item["mask_id"]: item for item in loaded_work}
    assert len(by_id) == len(work)
    assert by_id[first_work["mask_id"]]["confirmed"] is True
    assert by_id[ref["mask_id"]]["segmentation_id"] == refined["segmentation_id"]
    assert by_id[ref["mask_id"]]["positive_points"] == [[0.23, 0.35]]
    assert by_id[ref["mask_id"]]["negative_points"] == [[0.52, 0.20]]
    model_count_before = service.model_load_count
    archive_bytes, count = service.build_export_zip(image.image_key)
    assert count == len(work) and service.model_load_count == model_count_before
    archive = zipfile.ZipFile(io.BytesIO(archive_bytes))
    manifest = __import__("json").loads(archive.read("manifest.json"))
    assert len(manifest["masks"]) == len(work)
    confirmed = [item for item in manifest["masks"] if item["human_confirmed"]]
    assert len(confirmed) == 1 and confirmed[0]["mask_id"] == first_work["mask_id"]
    assert any(item["human_edited"] and not item["human_confirmed"] for item in manifest["masks"])
    assert "manifest.json" in archive.namelist()

    # 评分字段与人工确认状态相互独立；真实采样预测质量分不会自动等于人工确认
    rec_objects = service.list_recognition_objects(image.image_key, only_confirmed=True)
    assert len(rec_objects) == 1 and rec_objects[0]["object_id"] == first_work["mask_id"]
    assert rec_objects[0]["human_confirmed"] is True
    assert rec_objects[0]["human_edited"] is False
    assert by_id[ref["mask_id"]]["confirmed"] is False
    assert lab.store.list_annotation_revisions(image.image_key) == []
