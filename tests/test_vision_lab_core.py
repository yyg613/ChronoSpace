"""Task 003 实验平台纯逻辑/存储/服务编排测试（不需要 torch 或真实模型）。"""

from __future__ import annotations

import csv
import io
import json
import shutil
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from chronospace.perception.schema import DetectedObject
from chronospace.vision_lab.evaluation import evaluate_confirmed_annotations, match_boxes_one_to_one
from chronospace.vision_lab.reporting import comparison_to_csv, per_class_to_csv, raw_runs_to_csv
from chronospace.vision_lab.service import LabService, normalize_annotation_boxes
from chronospace.vision_lab.storage import ExperimentStore
from chronospace.vision_lab.vocabulary import (
    VocabularyValidationError,
    builtin_vocabularies,
    builtin_vocabulary,
    make_vocabulary_spec,
    parse_editor_rows,
)


def _box(category: str, bbox: list[float], label: str | None = None) -> dict:
    return {
        "id": f"box-{category}-{len(str(bbox))}",
        "category": category,
        "label": label or {"mouse": "鼠标", "cup": "水杯", "book": "书本"}.get(category, category),
        "bounding_box": bbox,
        "confidence": None,
        "source": "manual",
        "attributes": {},
    }


# ----------------------------------------------------------------- vocabulary
def test_builtin_vocabularies_and_vocab_row_validation():
    specs = builtin_vocabularies()
    assert [s.vocab_id for s in specs] == ["original", "extended"]
    assert len(specs[0].entries) == 8 and len(specs[1].entries) == 14
    assert builtin_vocabulary("original").text_prompt.startswith("cup. keyboard. mouse.")
    assert "earbuds case" in builtin_vocabulary("extended").text_prompt
    rows = parse_editor_rows(
        [
            {"category": "Cup", "label": " 水杯 ", "prompt": "  Coffee Cup "},
            {"category": "earbuds_case", "label": "耳机盒", "prompt": "earbuds  case"},
            {"category": "", "label": "", "prompt": ""},  # 空行忽略
        ]
    )
    assert [(r.category, r.label, r.prompt) for r in rows] == [
        ("cup", "水杯", "coffee cup"),
        ("earbuds_case", "耳机盒", "earbuds case"),
    ]
    spec = make_vocabulary_spec("custom-x", "我的词表", rows)
    assert spec.text_prompt == "coffee cup. earbuds case."
    assert spec.to_targets()[0].color.startswith("#")
    assert make_vocabulary_spec("custom-x", "我的词表", rows).to_rows()[0]["label"] == "水杯"


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [{"category": "Bad Code", "label": "有效", "prompt": "valid"}],
        [{"category": "cup", "label": "", "prompt": "cup"}],
        [{"category": "cup", "label": "水杯", "prompt": "cup. keyboard"}],
        [{"category": "cup", "label": "水杯", "prompt": "中文提示"}],
        [
            {"category": "cup", "label": "水杯", "prompt": "cup"},
            {"category": "cup", "label": "另一个", "prompt": "mug"},
        ],
        [
            {"category": "cup", "label": "水杯", "prompt": "cup"},
            {"category": "mug", "label": "马克杯", "prompt": "CUP"},
        ],
    ],
)
def test_vocab_rejects_invalid_rows(rows):
    with pytest.raises(VocabularyValidationError):
        parse_editor_rows(rows)
    with pytest.raises(VocabularyValidationError):
        make_vocabulary_spec("custom-x", "名称", ())


# ------------------------------------------------------------------ storage
def _run_record(run_id: str = "run-1", config_id: str = "cfg-1", raw_count: int = 2) -> dict:
    return {
        "run_id": run_id,
        "batch_id": "batch-1",
        "image_key": "desk_a.jpg",
        "image_sha256": "a" * 64,
        "is_demo": False,
        "config_id": config_id,
        "config_name": "原始词表（8类） · box 0.30 / text 0.25 · NMS 0.45",
        "vocabulary_name": "原始词表（8类）",
        "config": {"config_id": config_id, "box_threshold": 0.30, "text_threshold": 0.25},
        "vocabulary": [{"category": "mouse", "label": "鼠标", "prompt": "mouse"}],
        "model": {"repo_id": "IDEA-Research/grounding-dino-tiny", "revision": "abc"},
        "diagnostics": {"raw_prediction_count": raw_count, "mapped_candidate_count": raw_count},
        "timing": {"inference_ms": 560.5},
        "memory": {"peak_allocated_mib": 1768.5, "peak_reserved_mib": 1900.0},
        "software": {"python": "3.11.15"},
        "created_at": "2027-01-01T10:00:00.000+00:00",
    }


def _raw_pred(ordinal: int, category: str = "mouse", included: bool = True, kept: bool = True) -> dict:
    return {
        "ordinal": ordinal,
        "category": category,
        "label": {"mouse": "鼠标", "cup": "水杯"}[category],
        "raw_label": category,
        "bounding_box": [0.10 + ordinal * 0.02, 0.10, 0.30 + ordinal * 0.02, 0.30],
        "confidence": 0.9 - ordinal * 0.1,
        "nms_kept": kept,
        "included_in_final": included,
        "suppressed_by_ordinal": 0 if not kept else None,
        "nms_iou": 0.8 if not kept else None,
        "attributes": {"raw_label": category},
    }


def test_store_keeps_raw_runs_immutable_and_decodes_predictions(tmp_path):
    store = ExperimentStore(tmp_path / "lab.sqlite")
    raw = [_raw_pred(0), _raw_pred(1, kept=False, included=False)]
    store.insert_run(_run_record(), raw)
    run = store.get_run("run-1")
    assert run is not None and len(run["raw_predictions"]) == 2
    assert run["raw_predictions"][1]["nms_kept"] is False
    assert store.get_raw_predictions("run-1", included_only=True)[0]["ordinal"] == 0
    assert len(store.list_runs()) == 1
    assert len(store.get_raw_predictions("run-1")) == 2
    conn = sqlite3.connect(store.db_path)
    try:
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("UPDATE raw_predictions SET confidence=0.1 WHERE run_id='run-1'")
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("DELETE FROM raw_predictions WHERE run_id='run-1'")
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("UPDATE runs SET config_name='hacked' WHERE run_id='run-1'")
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("DELETE FROM runs WHERE run_id='run-1'")
    finally:
        conn.close()
    assert store.get_run("run-1")["config_name"].startswith("原始词表")
    assert [p["confidence"] for p in store.get_raw_predictions("run-1")] == [0.9, 0.8]


def test_store_annotation_versions_and_history_are_append_only(tmp_path):
    store = ExperimentStore(tmp_path / "lab.sqlite")
    boxes = [_box("mouse", [0.1, 0.1, 0.3, 0.3]), _box("cup", [0.5, 0.5, 0.7, 0.7])]
    rev1 = store.save_annotation_revision(
        image_key="desk_a.jpg",
        image_sha256="a" * 64,
        boxes=boxes,
        status="draft",
        note="初稿",
        source_run_id="run-1",
        pending_changes=[{"action": "add_box", "box_id": boxes[0]["id"], "before": None, "after": boxes[0]}],
    )
    assert rev1["revision_number"] == 1 and rev1["status"] == "draft"
    rev2 = store.save_annotation_revision(
        image_key="desk_a.jpg",
        image_sha256="a" * 64,
        boxes=[boxes[0]],
        status="confirmed",
        note="确认",
        source_run_id="run-1",
        pending_changes=[{"action": "delete_box", "box_id": boxes[1]["id"], "before": boxes[1], "after": None}],
    )
    assert rev2["revision_number"] == 2 and rev2["status"] == "confirmed"
    latest = store.get_latest_annotation("desk_a.jpg")
    assert latest["revision_number"] == 2 and len(latest["snapshot"]) == 1
    assert [r["revision_number"] for r in store.list_annotation_revisions("desk_a.jpg")] == [2, 1]
    history = store.list_history("desk_a.jpg")
    actions = [h["action"] for h in history]
    assert "add_box" in actions and "delete_box" in actions and "status_change" in actions
    assert any(h["action"] == "status_change" and h["after"]["status"] == "confirmed" for h in history)
    # 再保存一次未改动确认版本 -> 新版本（不覆盖 r2）+ 历史 save_revision 事件
    rev3 = store.save_annotation_revision(
        image_key="desk_a.jpg", image_sha256="a" * 64, boxes=[boxes[0]], status="confirmed", note="原样再确认"
    )
    assert rev3["revision_number"] == 3
    assert sum(1 for h in store.list_history("desk_a.jpg") if h["revision_number"] == 3 and h["action"] == "save_revision") == 1
    conn = sqlite3.connect(store.db_path)
    try:
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("UPDATE annotation_revisions SET status='draft' WHERE revision_number=2")
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("DELETE FROM annotation_revisions WHERE revision_number=1")
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("UPDATE annotation_history SET action='x' WHERE revision_number=2")
        with pytest.raises(sqlite3.DatabaseError):
            conn.execute("DELETE FROM annotation_history WHERE revision_number=2")
    finally:
        conn.close()
    assert store.get_latest_annotation("desk_a.jpg")["snapshot"][0]["id"] == boxes[0]["id"]


def test_store_custom_vocab_crud_and_image_metadata(tmp_path):
    store = ExperimentStore(tmp_path / "lab.sqlite")
    rows = [{"category": "cup", "label": "水杯", "prompt": "cup"}]
    created = store.create_vocabulary("我的词表", rows)
    assert created["id"].startswith("custom-")
    with pytest.raises(ValueError):
        store.create_vocabulary("我的词表", rows)
    store.update_vocabulary(created["id"], "我的词表2", [{"category": "mug", "label": "杯", "prompt": "mug"}])
    listed = store.list_custom_vocabularies()
    assert listed[0]["name"] == "我的词表2" and listed[0]["rows"][0]["category"] == "mug"
    store.delete_vocabulary(created["id"])
    assert store.list_custom_vocabularies() == []
    with pytest.raises(ValueError):
        store.delete_vocabulary("original")
    store.upsert_image({"image_key": "a.jpg", "name": "a.jpg", "sha256": "b" * 64, "width": 320, "height": 240, "is_demo": False})
    store.upsert_image({"image_key": "a.jpg", "name": "a.jpg", "sha256": "b" * 64, "width": 320, "height": 240, "is_demo": True})
    images = store.list_images()
    assert len(images) == 1 and images[0]["is_demo"] is True


# --------------------------------------------------------------- evaluation
def test_iou_half_boundary_one_to_one_same_class_and_class_mismatch():
    gt = [{"category": "mouse", "bounding_box": [0.2, 0.2, 0.6, 0.6]}]
    # 预测框与 GT 的 IoU 正好 0.5，应匹配
    pred_half = [{"category": "mouse", "bounding_box": [0.2, 0.2, 0.6, 0.4]}]
    result = match_boxes_one_to_one(pred_half, gt)
    assert result.tp == 1 and result.fp == 0 and result.fn == 0
    assert result.matched[0].iou == pytest.approx(0.5)
    # 低于 0.5（只重叠 1/3）不匹配
    low = match_boxes_one_to_one([{"category": "mouse", "bounding_box": [0.2, 0.2, 0.6, 0.3333333]}], gt)
    assert low.tp == 0 and low.fp == 1 and low.fn == 1
    # 类别不一致，即使框完全重合也不匹配 -> 预测 FP、真值 FN
    mismatch = match_boxes_one_to_one([{"category": "cup", "bounding_box": [0.2, 0.2, 0.6, 0.6]}], gt)
    assert mismatch.tp == 0 and mismatch.fp == 1 and mismatch.fn == 1
    # 两个预测争一个 GT：一对一，一个 TP 一个 FP
    duplicate = match_boxes_one_to_one(
        [
            {"category": "mouse", "bounding_box": [0.2, 0.2, 0.6, 0.6]},
            {"category": "mouse", "bounding_box": [0.21, 0.2, 0.61, 0.6]},
        ],
        gt,
    )
    assert duplicate.tp == 1 and duplicate.fp == 1 and duplicate.fn == 0
    # 一个预测不能匹配两个 GT：一个 TP 一个 FN
    two_gt = match_boxes_one_to_one(
        [{"category": "mouse", "bounding_box": [0.2, 0.2, 0.6, 0.6]}],
        [
            {"category": "mouse", "bounding_box": [0.2, 0.2, 0.6, 0.6]},
            {"category": "mouse", "bounding_box": [0.21, 0.2, 0.61, 0.6]},
        ],
    )
    assert two_gt.tp == 1 and two_gt.fp == 0 and two_gt.fn == 1


def test_evaluation_metrics_per_class_and_no_fabrication_without_confirmed_items():
    items = [
        {
            "image_key": "a.jpg",
            "predictions": [
                {"category": "mouse", "bounding_box": [0.2, 0.2, 0.6, 0.6]},
                {"category": "cup", "bounding_box": [0.7, 0.7, 0.9, 0.9]},
            ],
            "ground_truths": [
                {"category": "mouse", "bounding_box": [0.2, 0.2, 0.6, 0.6]},
                {"category": "book", "bounding_box": [0.1, 0.1, 0.3, 0.3]},
            ],
            "extra": {"inference_ms": 500.0},
        }
    ]
    result = evaluate_confirmed_annotations(items, categories=["mouse", "cup", "book"], category_labels={"mouse": "鼠标", "cup": "水杯", "book": "书本"})
    assert result["status"] == "evaluated" and result["evaluated_images"] == 1
    assert (result["tp"], result["fp"], result["fn"]) == (1, 1, 1)
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(0.5)
    assert result["f1"] == pytest.approx(0.5)
    per_class = {item["category"]: item for item in result["per_class"]}
    assert per_class["mouse"]["tp"] == 1 and per_class["mouse"]["fp"] == 0 and per_class["mouse"]["fn"] == 0
    assert per_class["cup"]["tp"] == 0 and per_class["cup"]["fp"] == 1 and per_class["cup"]["fn"] == 0
    assert per_class["book"]["tp"] == 0 and per_class["book"]["fp"] == 0 and per_class["book"]["fn"] == 1
    assert per_class["cup"]["precision"] == 0.0 and per_class["cup"]["recall"] is None
    assert per_class["book"]["precision"] is None and per_class["book"]["recall"] == 0.0
    assert result["per_image"][0]["inference_ms"] == 500.0

    empty = evaluate_confirmed_annotations([], categories=["mouse", "cup"], category_labels={"mouse": "鼠标"})
    assert empty["status"] == "no_confirmed_annotations"
    assert empty["evaluated_images"] == 0
    assert empty["precision"] is None and empty["recall"] is None and empty["f1"] is None
    assert empty["tp"] is None and empty["per_class"] == []


def test_csv_export_uses_blank_cells_when_metrics_unavailable_and_raw_export():
    row = {
        "config_id": "cfg-1",
        "config_name": "原始词表（8类） · box 0.30 / text 0.25 · NMS 0.45",
        "vocabulary_name": "原始词表（8类）",
        "vocab_size": 8,
        "box_threshold": 0.30,
        "text_threshold": 0.25,
        "nms_enabled": True,
        "nms_iou_threshold": 0.45,
        "runs_for_current_images": 4,
        "confirmed_real_images": 0,
        "evaluated_images": 0,
        "excluded_unconfirmed_images": 4,
        "excluded_demo_images": 0,
        "missing_runs_for_confirmed": 0,
        "tp": None, "fp": None, "fn": None,
        "precision": None, "recall": None, "f1": None,
        "mean_inference_ms": 555.5,
        "min_inference_ms": 540.0,
        "max_inference_ms": 580.0,
        "max_peak_allocated_mib": 1780.0,
        "status": "no_confirmed_annotations",
    }
    csv_text = comparison_to_csv([row])
    parsed = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(parsed) == 1
    assert parsed[0]["precision"] == "" and parsed[0]["recall"] == "" and parsed[0]["f1"] == ""
    assert parsed[0]["mean_inference_ms"] == "555.5"
    assert parsed[0]["status"] == "no_confirmed_annotations"
    assert "mouse" not in per_class_to_csv([row])
    evaluated_row = {
        **row,
        "status": "evaluated",
        "evaluated_images": 1,
        "per_class": [
            {"category": "mouse", "label": "鼠标", "tp": 1, "fp": 0, "fn": 0, "precision": 1.0, "recall": 1.0, "f1": 1.0}
        ],
    }
    per_class_parsed = list(csv.DictReader(io.StringIO(per_class_to_csv([evaluated_row]))))
    assert len(per_class_parsed) == 1 and per_class_parsed[0]["category"] == "mouse"
    assert per_class_parsed[0]["tp"] == "1" and per_class_parsed[0]["f1"] == "1"
    raw_csv = raw_runs_to_csv([_run_record()])
    raw_parsed = list(csv.DictReader(io.StringIO(raw_csv)))
    assert raw_parsed[0]["run_id"] == "run-1" and raw_parsed[0]["inference_ms"] == "560.5"


# ---------------------------------------------------------- fake service flow
class FakeDetector:
    def __init__(self, *args, **kwargs):
        self.device = "cpu"
        self.max_detections = kwargs.get("max_detections", 50)
        self.vocab = []
        self.detect_calls = 0

    def set_vocabulary(self, targets):
        self.vocab = list(targets)

    def detect_image(self, image, *, box_threshold=None, text_threshold=None, nms_iou_threshold=None):
        self.detect_calls += 1
        mouse = DetectedObject(
            label="鼠标", category="mouse", attributes={"raw_label": "mouse"},
            bounding_box=[0.10, 0.10, 0.30, 0.30], confidence=0.90,
        )
        mouse_dup = DetectedObject(
            label="鼠标", category="mouse", attributes={"raw_label": "mouse"},
            bounding_box=[0.11, 0.10, 0.30, 0.30], confidence=0.80,
        )
        cup = DetectedObject(
            label="水杯", category="cup", attributes={"raw_label": "cup"},
            bounding_box=[0.60, 0.60, 0.80, 0.80], confidence=0.70,
        )
        return SimpleNamespace(
            detections=(mouse, cup),
            raw_prediction_count=5,
            unmapped_labels=(),
            skipped_unmapped=0,
            skipped_invalid=0,
            truncated=0,
            text_prompt=". ".join(t.prompt for t in self.vocab) + ".",
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            image_width=320,
            image_height=240,
            raw_candidates=(mouse, mouse_dup, cup),
            nms_kept=(True, False, True),
            nms_included=(True, False, True),
            nms_suppressed_by=(None, 0, None),
            nms_iou=(None, 0.82, None),
            nms_iou_threshold=nms_iou_threshold,
            nms_suppressed_count=1,
        )


def _make_dataset(tmp_path: Path) -> tuple[Path, Path, Path]:
    dataset = tmp_path / "desktop"
    dataset.mkdir()
    for name, color in [("a_real.jpg", (190, 100, 80)), ("b_real.jpg", (80, 120, 190))]:
        Image.new("RGB", (320, 240), color).save(dataset / name, "JPEG")
    project_root = Path(__file__).resolve().parents[1]
    demo = project_root / "data" / "samples" / "images" / "demo_desk_v2.png"
    shutil.copyfile(demo, dataset / "z_demo.png")
    return dataset, tmp_path / "lab", tmp_path / "model"


def test_service_batch_loads_model_once_and_raw_results_stay_separate_from_annotations(tmp_path):
    dataset, lab_dir, model_dir = _make_dataset(tmp_path)
    created: list[FakeDetector] = []

    def factory(*args, **kwargs):
        detector = FakeDetector(*args, **kwargs)
        created.append(detector)
        return detector

    service = LabService(dataset_dir=dataset, data_dir=lab_dir, model_dir=model_dir, detector_factory=factory, warmup=False)
    images = service.list_images()
    assert [image.image_key for image in images] == ["a_real.jpg", "b_real.jpg", "z_demo.png"]
    assert [image.is_demo for image in images] == [False, False, True]
    batch = service.run_batch(None, "original", box_threshold=0.30, text_threshold=0.25, nms_enabled=True, nms_iou_threshold=0.45)
    assert len(batch["runs"]) == 3 and batch["errors"] == []
    assert service.model_load_count == 1 and len(created) == 1
    assert created[0].detect_calls == 3
    original_run = batch["runs"][0]
    assert original_run["diagnostics"]["mapped_candidate_count"] == 3
    assert original_run["diagnostics"]["nms_suppressed_count"] == 1
    assert [p["included_in_final"] for p in original_run["raw_predictions"]] == [True, False, True]
    # 第二次运行另一个配置/参数，仍只加载一次模型
    run_ext = service.run_inference("a_real.jpg", "extended", box_threshold=0.40, text_threshold=0.30, nms_enabled=True, nms_iou_threshold=0.5)
    assert service.model_load_count == 1 and len(created) == 1 and created[0].detect_calls == 4
    assert run_ext["config_id"] != original_run["config_id"]
    assert len(run_ext["vocabulary"]) == 14
    assert created[0].vocab and len(created[0].vocab) == 14

    # 无人工确认前：禁止产出任何 Precision/Recall/F1
    comparisons = service.config_comparisons()
    assert len(comparisons) == 2
    for comparison in comparisons:
        assert comparison["status"] == "no_confirmed_annotations"
        assert comparison["evaluated_images"] == 0
        assert comparison["precision"] is None and comparison["recall"] is None and comparison["f1"] is None
        assert comparison["per_class"] == [] and comparison["per_image"] == []
        assert comparison["excluded_unconfirmed_images"] == 2 and comparison["excluded_demo_images"] == 1
    csv_rows = list(csv.DictReader(io.StringIO(comparison_to_csv(comparisons))))
    assert all(row["precision"] == row["recall"] == row["f1"] == "" for row in csv_rows)

    # 保存模型预测 -> 仅工作副本；随后保存为人工确认标注 r1（真实图片 a_real）
    final_predictions = [p for p in original_run["raw_predictions"] if p["included_in_final"]]
    human_boxes = [
        {
            "id": f"human-{pred['ordinal']}", "category": pred["category"], "label": pred["label"],
            "bounding_box": pred["bounding_box"], "confidence": pred["confidence"],
            "source": "model", "attributes": pred["attributes"],
        }
        for pred in final_predictions
    ]
    raw_before = service.store.get_raw_predictions(original_run["run_id"])
    invalid_draft = service.save_annotations("a_real.jpg", human_boxes, confirmed=False, note="草稿", pending_changes=[{"action": "add_box", "box_id": "human-0", "before": None, "after": human_boxes[0]}])
    assert invalid_draft["revision_number"] == 1 and invalid_draft["status"] == "draft"
    # 草稿不计入指标
    draft_eval = service.evaluate_config(original_run["config_id"])
    assert draft_eval["status"] == "no_confirmed_annotations" and draft_eval["precision"] is None
    # 确认 r2
    confirmed = service.save_annotations("a_real.jpg", human_boxes, confirmed=True, note="确认", source_run_id=original_run["run_id"])
    assert confirmed["revision_number"] == 2 and confirmed["status"] == "confirmed"
    # 演示图片也暂存确认标注：应被排除出真实指标
    service.save_annotations("z_demo.png", human_boxes, confirmed=True, note="演示确认")
    # 原始预测记录完全没有被标注保存动作改变
    assert service.store.get_raw_predictions(original_run["run_id"]) == raw_before
    evaluation = service.evaluate_config(original_run["config_id"])
    assert evaluation["confirmed_real_images"] == 1
    assert evaluation["evaluated_images"] == 1
    assert evaluation["excluded_unconfirmed_images"] == 1
    assert evaluation["excluded_demo_images"] == 1
    assert evaluation["status"] == "evaluated"
    assert (evaluation["tp"], evaluation["fp"], evaluation["fn"]) == (2, 0, 0)
    assert evaluation["precision"] == evaluation["recall"] == evaluation["f1"] == pytest.approx(1.0)
    per_class = {item["category"]: item for item in evaluation["per_class"]}
    assert per_class["mouse"]["tp"] == 1 and per_class["cup"]["tp"] == 1
    assert evaluation["per_image"][0]["run_id"] == original_run["run_id"]
    assert evaluation["mean_inference_ms"] is not None and evaluation["max_peak_allocated_mib"] is None  # 假检测器为 CPU 路径
    # 修改并保存为草稿 r3 -> 最新版本未确认，不再计入指标，即使历史上有确认版本
    changed = [dict(human_boxes[0]), dict(human_boxes[1])]
    changed[1] = {**changed[1], "category": "book", "label": "书本"}
    draft_again = service.save_annotations("a_real.jpg", changed, confirmed=False, note="改错类为书本，但仍需人工确认", pending_changes=[{"action": "reclassify", "box_id": changed[1]["id"], "before": human_boxes[1], "after": changed[1]}])
    assert draft_again["revision_number"] == 3
    after_draft = service.evaluate_config(original_run["config_id"])
    assert after_draft["status"] == "no_confirmed_annotations" and after_draft["evaluated_images"] == 0
    assert after_draft["precision"] is None
    # 重新确认 r4（改为鼠标 TP + 水杯 GT 被漏检；书本预测为误检）
    service.save_annotations("a_real.jpg", [human_boxes[0], {**human_boxes[1], "category": "cup", "label": "水杯"}], confirmed=True, note="确认修正后版本")
    final_eval = service.evaluate_config(original_run["config_id"])
    assert final_eval["status"] == "evaluated" and final_eval["evaluated_images"] == 1
    # 原始预测未变
    assert service.store.get_raw_predictions(original_run["run_id"]) == raw_before
    # 历史版本全部保留且只追加
    revisions = service.annotation_revisions("a_real.jpg")
    assert [r["revision_number"] for r in revisions] == [4, 3, 2, 1]
    assert service.annotation_history("a_real.jpg")
    # 自定义词表 CRUD 接入服务
    spec = service.save_custom_vocabulary("测试词表", [{"category": "glasses", "label": "眼镜", "prompt": "glasses"}])
    assert spec.vocab_id.startswith("custom-") and any(v.vocab_id == spec.vocab_id for v in service.list_vocabularies())
    service.save_custom_vocabulary("测试词表-改", [{"category": "glasses", "label": "眼镜", "prompt": "eyeglasses"}], vocab_id=spec.vocab_id)
    assert service.get_vocabulary(spec.vocab_id).entries[0].prompt == "eyeglasses"
    service.delete_custom_vocabulary(spec.vocab_id)
    with pytest.raises(KeyError):
        service.get_vocabulary(spec.vocab_id)


def test_service_runs_and_history_do_not_touch_any_main_database(tmp_path):
    dataset, lab_dir, model_dir = _make_dataset(tmp_path)
    service = LabService(dataset_dir=dataset, data_dir=lab_dir, model_dir=model_dir, detector_factory=FakeDetector, warmup=False)
    assert service.store.db_path == (lab_dir / "lab.sqlite").resolve()
    service.run_inference("a_real.jpg", "original")
    assert (lab_dir / "lab.sqlite").is_file()
    assert not (dataset / "lab.sqlite").exists()
    # 主应用库路径不应被实验服务创建（这里只验证实验库路径完全在独立目录内）
