"""Task 004 纯逻辑测试：掩码/裁剪/坐标/迁移备份/追加式版本/导出/识别接口（不加载 SAM）。"""

from __future__ import annotations

import io
import json
import sqlite3
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from chronospace.vision.runtime import sha256_file
from chronospace.vision_lab.masks import (
    build_crop_set,
    crop_context,
    crop_tight,
    expand_box_normalized,
    load_mask,
    load_oriented_rgb,
    make_cutout,
    mask_bbox_normalized,
    mask_bbox_pixels,
    normalize_box,
    normalize_point,
    render_mask_overlays,
    save_mask_png,
)
from chronospace.vision_lab.segmentation_service import SegmentationService
from chronospace.vision_lab.service import LabService
from chronospace.vision_lab.storage import ExperimentStore, utc_now


def _synthetic_mask(width: int = 160, height: int = 100) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width]
    outer = (xx >= 30) & (xx < 110) & (yy >= 20) & (yy < 80)
    hole = (xx >= 60) & (xx < 80) & (yy >= 40) & (yy < 60)
    return outer & ~hole


def _fake_segment(image, mask_path: Path, mask: np.ndarray, *, category="mouse", label="鼠标", source="auto_box", run_id="run1", ordinal=0, seg_id="seg-1") -> dict:
    return {
        "segmentation_id": seg_id,
        "image_key": image.image_key,
        "image_sha256": image.sha256,
        "is_demo": bool(image.is_demo),
        "source": source,
        "run_id": run_id if source == "auto_box" else None,
        "prediction_ordinal": ordinal if source == "auto_box" else None,
        "prediction_id": "pred-1" if source == "auto_box" else None,
        "category": category,
        "label": label,
        "detection_confidence": 0.88 if source == "auto_box" else None,
        "detection_box": [0.15, 0.15, 0.75, 0.85] if source == "auto_box" else None,
        "box_prompt": [0.15, 0.15, 0.75, 0.85] if source == "auto_box" else None,
        "positive_points": [] if source == "auto_box" else [[0.3, 0.4]],
        "negative_points": [] if source == "auto_box" else [[0.9, 0.9]],
        "mask_bbox": mask_bbox_normalized(mask),
        "raw_mask_path": mask_path.relative_to(image.data_dir if hasattr(image, "data_dir") else mask_path.parents[0]).as_posix()
        if False
        else mask_path.as_posix(),
        "raw_mask_sha256": sha256_file(mask_path),
        "width": image.width,
        "height": image.height,
        "mask_area_px": int(mask.sum()),
        "predicted_iou": 0.91,
        "quality_scores": [0.7, 0.91, 0.8],
        "selected_mask_index": 1,
        "model": {"name": "fake-sam2.1", "repo_id": "facebook/sam2.1-hiera-tiny", "revision": "rev", "license": "Apache-2.0", "weights_sha256": "abc"},
        "params": {"multimask_output": True},
        "timing": {"encode_ms": 1.0, "decode_ms": 2.0, "total_ms": 3.0, "cached_embedding": False},
        "memory": {"cuda_active": False, "peak_allocated_mib": None, "peak_reserved_mib": None},
        "created_at": utc_now(),
    }


def test_mask_and_crop_utilities_keep_original_resolution_and_alpha(tmp_path: Path):
    image = Image.new("RGB", (160, 100), (30, 60, 90))
    draw = ImageDraw.Draw(image)
    for x in range(0, 160, 10):
        draw.line([(x, 0), (x, 99)], fill=(200, 100, 50), width=1)
    mask = _synthetic_mask()
    assert mask_bbox_pixels(mask) == (30, 20, 110, 80)
    assert mask_bbox_normalized(mask) == [0.1875, 0.2, 0.6875, 0.8]

    tight, pixel_box = crop_tight(image, [0.2, 0.2, 0.7, 0.8])
    assert tight.size == (80, 60) and pixel_box == [32, 20, 112, 80]
    assert tight.getpixel((0, 0)) == image.getpixel((32, 20))
    assert tight.size[0] / tight.size[1] == pytest.approx(80 / 60)

    expanded = expand_box_normalized([0.2, 0.2, 0.7, 0.8], 0.12)
    assert expanded[0] < 0.2 and expanded[2] > 0.7
    context, context_box, _ = crop_context(image, [0.2, 0.2, 0.7, 0.8], 0.12)
    assert context.width > tight.width and context.height > tight.height
    assert context.size == (context_box[2] - context_box[0], context_box[3] - context_box[1])

    cutout, cutout_box = make_cutout(image, mask)
    assert cutout.mode == "RGBA" and cutout_box == [30, 20, 110, 80]
    assert cutout.getpixel((0, 0))[3] == 255
    assert cutout.getpixel((30, 20))[3] == 0  # 掩码内部空洞保持透明
    rgba = np.asarray(cutout)
    assert int((rgba[..., 3] == 0).sum()) > 0
    assert int((rgba[..., 3] == 255).sum()) == int(mask.sum())
    assert cutout.getpixel((0, 0))[:3] == image.getpixel((30, 20))

    crop_set = build_crop_set(image, mask, [0.15, 0.15, 0.75, 0.85])
    assert set(crop_set) == {"tight", "context", "cutout"}
    assert crop_set["tight"]["size"] == [96, 70]
    assert crop_set["cutout"]["mode"] == "RGBA"
    assert crop_set["cutout"]["size"] == [80, 60]

    saved_mask = tmp_path / "m.png"
    save_mask_png(mask, saved_mask)
    assert np.array_equal(load_mask(saved_mask), mask)
    fill, contour = render_mask_overlays(mask, "#16A34A", (160, 100))
    fill_img = Image.open(io.BytesIO(fill))
    contour_img = Image.open(io.BytesIO(contour))
    assert fill_img.size == (160, 100) and fill_img.mode == "RGBA"
    assert contour_img.size == (160, 100) and contour_img.mode == "RGBA"
    fill_arr = np.asarray(fill_img)
    assert fill_arr[50, 40, 3] > 0 and fill_arr[50, 70, 3] == 0
    assert fill_arr[50, 40, :3].tolist() == [0x16, 0xA3, 0x4A]


def test_exif_orientation_mapping_and_validation(tmp_path: Path):
    stored = Image.new("RGB", (40, 20), (255, 0, 0))
    stored.paste(Image.new("RGB", (20, 20), (0, 0, 255)), (20, 0))
    exif = Image.Exif()
    exif[0x0112] = 6  # 顺时针旋转 90°
    path = tmp_path / "rotated.jpg"
    stored.save(path, format="JPEG", exif=exif, quality=95)
    oriented = load_oriented_rgb(path)
    assert oriented.size == (20, 40)
    # 顺时针旋转后，原左侧红色位于上方，原右侧蓝色位于下方。
    assert oriented.getpixel((10, 5))[0] > 200 and oriented.getpixel((10, 5))[2] < 80
    assert oriented.getpixel((10, 35))[2] > 200 and oriented.getpixel((10, 35))[0] < 80
    crop, box = crop_tight(oriented, [0.0, 0.0, 1.0, 0.5])
    assert crop.size == (20, 20) and box == [0, 0, 20, 20]
    crop_top = np.asarray(crop)
    assert crop_top[..., 0].mean() > 180  # 上部是红色

    with pytest.raises(ValueError):
        normalize_box([0.2, 0.2, 0.2, 0.5])
    with pytest.raises(ValueError):
        normalize_box([0.0, 0.0, float("nan"), 1.0])
    with pytest.raises(ValueError):
        normalize_box([0.0, 0.0, 1.0])
    with pytest.raises(ValueError):
        normalize_point([1.2, 0.2])
    with pytest.raises(ValueError):
        normalize_point([0.2])
    with pytest.raises(ValueError):
        expand_box_normalized([0.1, 0.1, 0.4, 0.4], float("nan"))


def test_task003_db_upgrade_creates_single_backup_and_preserves_old_tables(tmp_path: Path):
    db = tmp_path / "lab.sqlite"
    legacy = sqlite3.connect(db)
    legacy.executescript(
        """
        CREATE TABLE runs (
            run_id TEXT PRIMARY KEY, batch_id TEXT, image_key TEXT NOT NULL, image_sha256 TEXT NOT NULL,
            is_demo INTEGER NOT NULL, config_id TEXT NOT NULL, config_name TEXT NOT NULL, vocabulary_name TEXT NOT NULL,
            config_json TEXT NOT NULL, vocabulary_json TEXT NOT NULL, model_json TEXT NOT NULL, diagnostics_json TEXT NOT NULL,
            timing_json TEXT NOT NULL, memory_json TEXT NOT NULL, software_json TEXT NOT NULL, created_at TEXT NOT NULL
        );
        CREATE TABLE annotation_revisions (
            revision_id TEXT PRIMARY KEY, image_key TEXT NOT NULL, image_sha256 TEXT NOT NULL, revision_number INTEGER NOT NULL,
            created_at TEXT NOT NULL, status TEXT NOT NULL, confirmed_at TEXT, source_run_id TEXT, note TEXT NOT NULL DEFAULT '',
            snapshot_json TEXT NOT NULL, change_count INTEGER NOT NULL DEFAULT 0, UNIQUE (image_key, revision_number)
        );
        INSERT INTO runs VALUES ('old-run-1', NULL, 'a.jpg', 'sha', 0, 'cfg', '旧配置', '旧词表', '{}', '{}', '{}', '{}', '{}', '{}', '{}', '2027-01-01T00:00:00+00:00');
        INSERT INTO annotation_revisions VALUES ('old-ann-1', 'a.jpg', 'sha', 1, '2027-01-01T00:00:00+00:00', 'confirmed', NULL, NULL, '', '[]', 0);
        """
    )
    legacy.commit()
    legacy.close()

    store = ExperimentStore(db)
    assert store.schema_version == 2
    assert store.last_backup_path is not None and store.last_backup_path.is_file()
    backup = sqlite3.connect(store.last_backup_path)
    assert backup.execute("SELECT run_id FROM runs").fetchall() == [("old-run-1",)]
    assert backup.execute("SELECT revision_id FROM annotation_revisions").fetchall() == [("old-ann-1",)]
    assert backup.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='segmentations'").fetchone()[0] == 0
    backup.close()
    check = sqlite3.connect(db)
    assert check.execute("PRAGMA user_version").fetchone()[0] == 2
    assert check.execute("SELECT run_id FROM runs").fetchall() == [("old-run-1",)]
    assert check.execute("SELECT revision_id FROM annotation_revisions").fetchall() == [("old-ann-1",)]
    for table in ("segmentations", "mask_revisions", "mask_history"):
        assert check.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()[0] == 1
    check.close()

    reopened = ExperimentStore(db)
    assert reopened.last_backup_path is None
    assert len(list((tmp_path / "backups").glob("lab_before_task004_*.sqlite"))) == 1


def test_segmentation_revision_append_only_history_immutability_crops_and_export(tmp_path: Path):
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    image_path = dataset / "sample.png"
    img = Image.new("RGB", (160, 100), (225, 225, 225))
    ImageDraw.Draw(img).rectangle([25, 15, 115, 85], fill=(190, 80, 40))
    img.save(image_path)

    data_dir = tmp_path / "lab"
    lab = LabService(dataset_dir=dataset, data_dir=data_dir, device="cpu")
    image = lab.list_images()[0]
    mask = _synthetic_mask()
    seg1_id = "seg-model-1"
    mask_rel = f"masks/model/{image.sha256[:12]}/{seg1_id}.png"
    mask_path = data_dir / mask_rel
    save_mask_png(mask, mask_path)
    seg = _fake_segment(image, mask_path, mask, seg_id=seg1_id)
    seg["raw_mask_path"] = mask_rel
    lab.store.insert_segmentation(seg)
    loaded = lab.store.get_segmentation(seg1_id)
    assert loaded is not None and loaded["source"] == "auto_box" and loaded["predicted_iou"] == 0.91
    assert loaded["model"]["license"] == "Apache-2.0" and loaded["raw_mask_path"] == mask_rel

    service = SegmentationService(lab, device="cpu")
    assert service.get_segmentation_work(image.image_key) == []
    work = service.work_from_segment(loaded)
    assert work["auto_segmentation_id"] == seg1_id and work["confirmed"] is False

    result = service.save_mask_work(image.image_key, [work], note="初版草稿")
    assert result["saved"] == 1 and result["deactivated"] == 0
    rev1 = result["revisions"][0]
    assert rev1["revision_number"] == 1 and rev1["status"] == "draft" and rev1["active"] is True
    assert rev1["human_edited"] is False  # 纯自动掩码未修改
    human_file = data_dir / rev1["human_mask_path"]
    assert human_file.is_file() and sha256_file(human_file) == sha256_file(mask_path)
    crops = rev1["crops"]
    assert set(crops["files"]) == {"tight", "context", "cutout"}
    for kind, rel in crops["files"].items():
        assert (data_dir / rel).is_file(), kind
    assert crops["sizes"]["cutout"] == [80, 60] and crops["sizes"]["tight"] == [96, 70]
    assert crops["sizes"]["mask"] == [160, 100]
    assert crops["resolution"] == "original_exif_oriented"
    cutout = Image.open(data_dir / crops["files"]["cutout"])
    assert cutout.mode == "RGBA" and cutout.size == (80, 60)

    # 重复保存未变化：不追加版本
    unchanged = service.save_mask_work(image.image_key, service.get_segmentation_work(image.image_key))
    assert unchanged["saved"] == 0 and unchanged["skipped"] == 1
    assert len(lab.store.list_mask_revisions(image.image_key)) == 1

    # 交互式修正：新模型掩码与人工版本分别保存，人工版本标记 human_edited
    mask2 = _synthetic_mask()
    mask2[40:60, 60:80] = True  # 填上鼻梁/空洞作为不同掩码
    seg2_id = "seg-model-2"
    mask2_rel = f"masks/model/{image.sha256[:12]}/{seg2_id}.png"
    save_mask_png(mask2, data_dir / mask2_rel)
    seg2 = _fake_segment(image, data_dir / mask2_rel, mask2, source="interactive_points", category="earbuds_case", label="耳机盒", seg_id=seg2_id)
    seg2["raw_mask_path"] = mask2_rel
    lab.store.insert_segmentation(seg2)
    loaded2 = lab.store.get_segmentation(seg2_id)
    assert loaded2["positive_points"] == [[0.3, 0.4]] and loaded2["negative_points"] == [[0.9, 0.9]]
    work["mask_id"] = rev1["mask_id"]
    work["segmentation_id"] = seg2_id
    work["mask_path"] = mask2_rel
    work["raw_mask_sha256"] = sha256_file(data_dir / mask2_rel)
    work["category"] = "earbuds_case"
    work["label"] = "耳机盒"
    work["positive_points"] = loaded2["positive_points"]
    work["negative_points"] = loaded2["negative_points"]
    work["confirmed"] = True
    result2 = service.save_mask_work(image.image_key, [work], note="交互修正并确认")
    rev2 = result2["revisions"][0]
    assert result2["saved"] == 1 and rev2["revision_number"] == 2 and rev2["status"] == "confirmed"
    # 交互修正自动掩码后保留初始自动分割为“重置”基线；模型掩码/人工版本仍分文件保存。
    assert rev2["human_edited"] is True and rev2["auto_segmentation_id"] == "seg-model-1"
    assert sha256_file(data_dir / rev2["human_mask_path"]) == sha256_file(data_dir / mask2_rel)
    # 原始模型掩码文件与内容未被覆盖
    assert sha256_file(mask_path) == loaded["raw_mask_sha256"]
    assert sha256_file(data_dir / mask2_rel) == loaded2["raw_mask_sha256"]
    assert lab.store.get_segmentation(seg1_id)["raw_mask_sha256"] == loaded["raw_mask_sha256"]
    assert len(list(data_dir.glob("masks/model/**/*.png"))) == 2
    assert len(lab.store.list_mask_revisions(image.image_key)) == 2

    work_list = service.get_segmentation_work(image.image_key)
    assert len(work_list) == 1 and work_list[0]["confirmed"] is True and work_list[0]["label"] == "耳机盒"
    live = service.render_work_crops(image.image_key, work_list[0])
    # 交互式独立分割没有 DINO 矩形框，原始矩形裁剪采用掩码紧致框（仍为原分辨率）。
    assert live["tight"]["size"] == [80, 60] and live["cutout"]["size"] == [80, 60]

    records = service.list_recognition_objects(image.image_key, only_confirmed=True)
    assert len(records) == 1
    rec = records[0]
    assert rec["object_id"] == rev1["mask_id"] and rec["human_confirmed"] is True and rec["human_edited"] is True
    assert rec["detection_confidence"] is None and rec["predicted_iou"] == 0.91
    assert rec["cutout_rgba_path"] == rev2["crops"]["files"]["cutout"]
    assert rec["image_sha256"] == image.sha256 and rec["is_demo"] is False
    assert service.list_recognition_objects(image.image_key, only_confirmed=False)[0]["human_confirmed"] is True

    zip1, count1 = service.build_export_zip(image.image_key)
    zip2, count2 = service.build_export_zip(image.image_key)
    assert count1 == count2 == 1 and zip1 == zip2  # 同版本导出字节稳定
    archive = zipfile.ZipFile(io.BytesIO(zip1))
    names = archive.namelist()
    assert "manifest.json" in names and len(names) == 6  # 1 raw + 1 human + 3 crops + manifest
    manifest = json.loads(archive.read("manifest.json"))
    entry = manifest["masks"][0]
    assert entry["mask_id"] == rev1["mask_id"] and entry["human_confirmed"] is True
    assert entry["predicted_iou"] == 0.91 and entry["detection_confidence"] is None
    assert entry["category"] == "earbuds_case" and len(entry["files"]) == 5
    assert entry["image_sha256"] == image.sha256

    # 停用/移除：追加 tombstone 版本，不删除历史/文件/模型记录
    removed = service.save_mask_work(image.image_key, [], note="移除")
    assert removed["deactivated"] == 1 and removed["saved"] == 0
    assert service.get_segmentation_work(image.image_key) == []
    all_revs = lab.store.list_mask_revisions(image.image_key)
    assert len(all_revs) == 3 and all_revs[0]["active"] is False
    assert len(lab.store.list_mask_history(image.image_key)) == 3
    assert [h["action"] for h in lab.store.list_mask_history(image.image_key)] == [
        "deactivate_mask",
        "refine_mask",
        "create_mask_revision",
    ]
    assert service.list_recognition_objects(image.image_key, only_confirmed=True) == []
    # 原模型掩码与裁剪文件均保留
    for rev in all_revs:
        assert (data_dir / rev["human_mask_path"]).is_file()
        for rel in rev["crops"]["files"].values():
            assert (data_dir / rel).is_file()
    with pytest.raises(ValueError):
        service.build_export_zip(image.image_key)

    # 触发器禁止更新/删除追加式记录
    with sqlite3.connect(data_dir / "lab.sqlite") as conn:
        statements = [
            "UPDATE segmentations SET label='篡改' WHERE segmentation_id='seg-model-1'",
            "DELETE FROM segmentations WHERE segmentation_id='seg-model-1'",
            f"UPDATE mask_revisions SET status='confirmed' WHERE mask_id='{rev1['mask_id']}'",
            f"DELETE FROM mask_revisions WHERE mask_id='{rev1['mask_id']}'",
            "UPDATE mask_history SET action='篡改'",
            "DELETE FROM mask_history",
        ]
        for statement in statements:
            with pytest.raises(sqlite3.DatabaseError):
                conn.execute(statement)
        conn.rollback()
