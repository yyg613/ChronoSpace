"""溯界 ChronoSpace · 视觉识别实验台（Task 003/004 独立 Streamlit 页面入口）。

启动（使用独立视觉环境，不要用主应用 .venv）：
    .\.venv-vision\Scripts\python.exe -m streamlit run vision_lab.py --server.port 8503
或：
    powershell -ExecutionPolicy Bypass -File .\start_vision_lab.ps1

本页面只读写 experiments/vision_lab/ 下的独立实验库与
experiments/datasets/desktop/ 中的本地图片；不访问主应用数据库、业务服务或界面。
"""

from __future__ import annotations

import base64
import copy
import html
import io
import os
import re
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4

PROJECT_ROOT = Path(__file__).resolve().parent
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

for _variable in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ.setdefault(_variable, "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
import streamlit.components.v1 as components  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402

from chronospace.vision_lab.reporting import (  # noqa: E402
    comparison_to_csv,
    per_class_to_csv,
    raw_runs_to_csv,
)
from chronospace.vision_lab.segmentation_service import SegmentationService  # noqa: E402
from chronospace.vision_lab.service import (  # noqa: E402
    DEFAULT_PARAMS,
    DatasetImage,
    LabService,
    normalize_annotation_boxes,
)
from chronospace.vision_lab.masks import (  # noqa: E402
    CONTEXT_MARGIN_DEFAULT,
    build_crop_set,
    load_mask,
    load_oriented_rgb,
    normalize_box,
    render_mask_overlays,
)
from chronospace.vision.taxonomy import EXTENDED_TARGET_CLASSES  # noqa: E402
from chronospace.vision_lab.vocabulary import (  # noqa: E402
    VocabEntry,
    VocabularySpec,
    VocabularyValidationError,
    color_for_category,
    make_vocabulary_spec,
    parse_editor_rows,
)

FRONTEND_DIR = SRC / "chronospace" / "vision_lab" / "frontend"
FRONTEND_SEG_DIR = SRC / "chronospace" / "vision_lab" / "frontend_segmenter"

st.set_page_config(
    page_title="视觉识别实验台 · ChronoSpace",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# ============================================================================
# 样式与资源
# ============================================================================
def inject_css() -> None:
    st.markdown(
        """
        <style>
        :root { --cs-navy:#123B6D; --cs-blue:#2563EB; --cs-ink:#172033; --cs-muted:#64748B; --cs-line:#DCE5F0; --cs-bg:#F4F6F9; }
        .stApp { background: var(--cs-bg); color: var(--cs-ink); }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stToolbar"] { display: none !important; }
        [data-testid="stDecoration"] { display: none !important; }
        [data-testid="stAppViewContainer"] > .main { background: var(--cs-bg); }
        .block-container { padding-top: 1.0rem !important; padding-bottom: 2.2rem !important; padding-left: 1.1rem !important; padding-right: 1.1rem !important; max-width: 1900px; }
        html, body, [class*="css"] { font-family: "Segoe UI","Microsoft YaHei","PingFang SC",system-ui,sans-serif; }
        h1,h2,h3,h4 { color: var(--cs-ink); letter-spacing: -0.01em; }
        .cs-lab-header { display:flex; align-items:center; justify-content:space-between; gap:16px; background:linear-gradient(112deg,#123B6D 0%,#1E4F8A 58%,#2B6CB0 100%); color:#fff; border-radius:16px; padding:18px 24px 17px; margin-bottom:10px; box-shadow:0 8px 24px rgba(18,59,109,.16); }
        .cs-brand { display:flex; align-items:center; gap:13px; min-width:0; }
        .cs-logo { width:42px; height:42px; border-radius:12px; background:rgba(255,255,255,.14); border:1px solid rgba(255,255,255,.25); display:flex; align-items:center; justify-content:center; font-size:23px; flex:0 0 auto; }
        .cs-kicker { font-size:10px; letter-spacing:.18em; opacity:.72; font-weight:600; }
        .cs-title { font-size:23px; font-weight:650; line-height:1.23; }
        .cs-subtitle { font-size:12px; opacity:.78; margin-top:1px; }
        .cs-header-pills { display:flex; flex-wrap:wrap; justify-content:flex-end; gap:7px; }
        .cs-hpill { font-size:11px; padding:5px 10px; border-radius:999px; background:rgba(255,255,255,.11); border:1px solid rgba(255,255,255,.22); color:#fff; white-space:nowrap; }
        .cs-hpill.light { background:rgba(255,255,255,.95); color:#123B6D; border-color:transparent; font-weight:600; }
        .cs-meta-line { display:flex; flex-wrap:wrap; align-items:center; gap:8px; margin:2px 2px 10px; color:var(--cs-muted); font-size:12px; }
        .cs-pill { display:inline-flex; align-items:center; gap:5px; border-radius:999px; padding:4px 10px; font-size:11.5px; font-weight:600; background:#fff; border:1px solid var(--cs-line); color:#334155; white-space:nowrap; }
        .cs-pill.blue { background:#EAF2FF; color:#1D4ED8; border-color:#C9DCFF; }
        .cs-pill.green { background:#E9F8F0; color:#047857; border-color:#B7E6CE; }
        .cs-pill.amber { background:#FFF6E5; color:#B45309; border-color:#F5DCAD; }
        .cs-pill.red { background:#FDECEC; color:#B91C1C; border-color:#F3C4C4; }
        .cs-pill.demo { background:#FFF1D6; color:#9A5B00; border-color:#E9CD98; }
        .cs-pill.gray { background:#F1F5F9; color:#475569; border-color:#DDE5EE; }
        .cs-panel-title { display:flex; align-items:center; gap:7px; font-size:14px; font-weight:700; color:#123B6D; margin:1px 0 8px; }
        .cs-panel-title .bar { width:3px; height:14px; border-radius:2px; background:#2563EB; display:inline-block; }
        .cs-muted { color:var(--cs-muted); font-size:12px; line-height:1.65; }
        .cs-tiny { color:var(--cs-muted); font-size:11px; line-height:1.5; }
        .cs-model-card { border:1px solid var(--cs-line); background:#F8FAFD; border-radius:10px; padding:10px 11px; margin-bottom:9px; font-size:12px; line-height:1.7; color:#334155; }
        .cs-model-card b { color:#123B6D; }
        .cs-canvas-head { display:flex; align-items:flex-start; justify-content:space-between; gap:12px; padding:2px 2px 9px; }
        .cs-canvas-title { font-weight:650; font-size:15px; color:#172033; overflow-wrap:anywhere; }
        .cs-canvas-sub { font-size:11.5px; color:var(--cs-muted); margin-top:2px; }
        .cs-raw-list { display:flex; flex-direction:column; gap:6px; margin:6px 0 4px; }
        .cs-raw-item { display:flex; gap:8px; align-items:flex-start; background:#F8FAFD; border:1px solid #E5ECF5; border-radius:8px; padding:7px 8px; }
        .cs-dot { width:8px; height:8px; border-radius:50%; margin-top:4px; flex:0 0 auto; }
        .cs-raw-main { min-width:0; flex:1; }
        .cs-raw-name { font-size:12.5px; font-weight:650; color:#1E293B; }
        .cs-raw-name .score { color:#123B6D; background:#EAF2FF; border-radius:5px; padding:1px 5px; font-size:10.5px; margin-left:4px; font-weight:650; }
        .cs-raw-meta { font-size:10.5px; color:#64748B; line-height:1.5; margin-top:1px; overflow-wrap:anywhere; }
        .cs-empty-box { border:1px dashed #CBD5E1; border-radius:10px; padding:16px 12px; text-align:center; color:#64748B; background:#FAFCFE; font-size:12px; line-height:1.7; }
        .cs-anno-row { display:flex; align-items:center; gap:7px; padding:5px 0; border-bottom:1px solid #EDF2F7; font-size:12px; }
        .cs-stat-grid { display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:10px; margin:4px 0 12px; }
        .cs-stat { background:#fff; border:1px solid var(--cs-line); border-radius:12px; padding:12px 14px; box-shadow:0 2px 8px rgba(15,23,42,.03); }
        .cs-stat .num { font-size:22px; font-weight:700; color:#123B6D; line-height:1.1; }
        .cs-stat .lbl { font-size:11.5px; color:var(--cs-muted); margin-top:4px; }
        .cs-section { font-size:16px; font-weight:700; color:#172033; margin:12px 0 4px; }
        .cs-history-item { font-size:11.5px; color:#475569; padding:5px 0; border-bottom:1px dashed #E2E8F0; line-height:1.6; }
        .cs-history-item b { color:#123B6D; font-weight:600; }
        [data-testid="stVerticalBlockBorderWrapper"] { background:#fff; border-radius:12px; }
        [data-baseweb="tab-list"] { gap: 6px; }
        [data-baseweb="tab"] { height: 38px; padding-left:16px; padding-right:16px; border-radius:9px 9px 0 0; }
        [data-baseweb="tab"][aria-selected="true"] { background:#fff; color:#123B6D; font-weight:600; }
        .stButton > button { border-radius:9px; font-weight:550; }
        .stButton > button[kind="primary"] { background:#123B6D; border-color:#123B6D; }
        .stButton > button[kind="primary"]:hover { background:#1E4F8A; border-color:#1E4F8A; }
        [data-testid="stDataFrame"] { border-radius:10px; }
        @media (max-width: 1100px) { .cs-header-pills { display:none; } .cs-stat-grid { grid-template-columns:repeat(2,minmax(0,1fr)); } }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def get_service() -> LabService:
    return LabService(
        dataset_dir=os.environ.get("CHRONOSPACE_LAB_DATASET_DIR") or None,
        data_dir=os.environ.get("CHRONOSPACE_LAB_DATA_DIR") or None,
        device=os.environ.get("CHRONOSPACE_LAB_DEVICE") or "auto",
    )


@st.cache_resource(show_spinner=False)
def get_annotator() -> Any:
    return components.declare_component("chronospace_vision_annotator", path=str(FRONTEND_DIR))


@st.cache_resource(show_spinner=False)
def get_segmentation_component() -> Any:
    return components.declare_component("chronospace_vision_segmenter", path=str(FRONTEND_SEG_DIR))


@st.cache_resource(show_spinner=False)
def get_segmenter() -> SegmentationService:
    """深度学习分割服务与 LabService 共享独立实验库/图片；SAM 模型在首次真实分割时才加载。"""

    return SegmentationService(get_service(), device=os.environ.get("CHRONOSPACE_LAB_DEVICE") or None)


@st.cache_data(show_spinner=False)
def make_preview_data_url(path_text: str, mtime_ns: int) -> str:
    """生成用于画布的本地预览 data URL；仅缩小用于交互显示，不修改原图。"""

    with Image.open(path_text) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
        image.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=88, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


@st.cache_data(show_spinner=False)
def preview_pixel_size(path_text: str, mtime_ns: int) -> tuple[int, int]:
    with Image.open(path_text) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
        image.thumbnail((1800, 1800), Image.Resampling.LANCZOS)
        return image.size


@st.cache_data(show_spinner=False)
def cached_mask_overlays(mask_path_text: str, mask_sha256: str, color: str, pw: int, ph: int) -> tuple[bytes, bytes]:
    mask = load_mask(mask_path_text)
    return render_mask_overlays(mask, color, (pw, ph))


@st.cache_data(show_spinner=False)
def cached_live_crop_pngs(
    image_path_text: str,
    image_mtime_ns: int,
    mask_path_text: str,
    mask_sha256: str,
    box: tuple[float, float, float, float],
    margin: float,
) -> dict[str, Any]:
    """工作区掩码的三类实时裁剪（按原图/掩码/框缓存 PNG 字节，下载均原分辨率）。"""

    rgb = load_oriented_rgb(image_path_text)
    mask = load_mask(mask_path_text)
    crops = build_crop_set(rgb, mask, box, context_margin=margin)
    result: dict[str, Any] = {}
    for kind in ("tight", "context", "cutout"):
        image_obj = crops[kind]["image"]
        buffer = io.BytesIO()
        image_obj.save(buffer, format="PNG")
        result[kind] = {"png": buffer.getvalue(), "size": list(image_obj.size)}
    return result


# ============================================================================
# 状态与通用小工具
# ============================================================================
def set_flash(kind: str, message: str) -> None:
    st.session_state["lab_flash"] = (kind, message)


def render_flash() -> None:
    flash = st.session_state.pop("lab_flash", None)
    if not flash:
        return
    kind, message = flash
    if kind == "success":
        st.success(message)
    elif kind == "error":
        st.error(message)
    elif kind == "warning":
        st.warning(message)
    else:
        st.info(message)


def _next_seq() -> int:
    value = int(st.session_state.get("lab_seq", 0)) + 1
    st.session_state["lab_seq"] = value
    return value


def _stripped(box: dict[str, Any]) -> dict[str, Any]:
    attributes = box.get("attributes")
    return {
        "id": str(box["id"]),
        "category": str(box["category"]),
        "label": str(box["label"]),
        "bounding_box": [round(float(v), 6) for v in box["bounding_box"]],
        "confidence": None if box.get("confidence") is None else float(box["confidence"]),
        "source": str(box.get("source") or "manual"),
        "attributes": copy.deepcopy(attributes) if isinstance(attributes, dict) else {},
    }


def _colored(box: dict[str, Any]) -> dict[str, Any]:
    clean = _stripped(box)
    clean["color"] = color_for_category(clean["category"])
    return clean


def _clean_list(boxes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [_stripped(box) for box in boxes]


def _canon(boxes: list[dict[str, Any]]) -> str:
    items = sorted((_stripped(box) for box in boxes), key=lambda item: item["id"])
    import json

    return json.dumps(items, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _is_modified(work: dict[str, Any]) -> bool:
    return _canon(work["annotations"]) != _canon(work["baseline"])


def _diff_changes(old: list[dict[str, Any]], new: list[dict[str, Any]]) -> list[dict[str, Any]]:
    old_map = {item["id"]: _stripped(item) for item in old}
    new_map = {item["id"]: _stripped(item) for item in new}
    changes: list[dict[str, Any]] = []
    for box_id, before in old_map.items():
        if box_id not in new_map:
            changes.append({"action": "delete_box", "box_id": box_id, "before": before, "after": None})
    for box_id, after in new_map.items():
        if box_id not in old_map:
            changes.append({"action": "add_box", "box_id": box_id, "before": None, "after": after})
            continue
        before = old_map[box_id]
        if before == after:
            continue
        bbox_changed = before["bounding_box"] != after["bounding_box"]
        class_changed = (before["category"], before["label"]) != (after["category"], after["label"])
        if bbox_changed and not class_changed:
            action = "adjust_box"
        elif class_changed and not bbox_changed:
            action = "reclassify"
        else:
            action = "update_box"
        changes.append({"action": action, "box_id": box_id, "before": before, "after": after})
    return changes


def _raw_boxes_from_run(run: dict[str, Any]) -> list[dict[str, Any]]:
    boxes: list[dict[str, Any]] = []
    for pred in run.get("raw_predictions", []):
        if not pred.get("included_in_final"):
            continue
        attributes = dict(pred.get("attributes") or {})
        boxes.append(
            {
                "id": f"pred-{run['run_id'][:8]}-{int(pred['ordinal']):02d}",
                "category": str(pred["category"]),
                "label": str(pred["label"]),
                "bounding_box": [round(float(v), 6) for v in pred["bounding_box"]],
                "confidence": float(pred["confidence"]),
                "source": "model",
                "attributes": attributes,
                "color": color_for_category(str(pred["category"])),
            }
        )
    return boxes


def _make_work_for_image(service: LabService, image_key: str) -> dict[str, Any]:
    latest = service.latest_annotation(image_key)
    if latest is not None:
        snapshot = normalize_annotation_boxes(latest["snapshot"])
        annotations = [_colored(box) for box in snapshot]
        return {
            "annotations": annotations,
            "baseline": snapshot,
            "saved_revision": int(latest["revision_number"]),
            "saved_status": str(latest["status"]),
            "selected_id": None,
            "source_run_id": latest.get("source_run_id"),
            "human_edited": False,
            "pending_changes": [],
            "edit_epoch": 0,
            "state_key": _next_seq(),
        }
    run = service.latest_run_for_image(image_key)
    boxes = _raw_boxes_from_run(run) if run is not None else []
    return {
        "annotations": boxes,
        "baseline": [],
        "saved_revision": None,
        "saved_status": None,
        "selected_id": None,
        "source_run_id": run["run_id"] if run is not None else None,
        "human_edited": False,
        "pending_changes": [],
        "edit_epoch": 0,
        "state_key": _next_seq(),
    }


def ensure_work(service: LabService, image_key: str) -> dict[str, Any]:
    works = st.session_state.setdefault("lab_works", {})
    if image_key not in works:
        works[image_key] = _make_work_for_image(service, image_key)
    return works[image_key]


def _bump_work(work: dict[str, Any]) -> None:
    work["state_key"] = _next_seq()
    work["edit_epoch"] = int(work.get("edit_epoch", 0)) + 1


def _apply_component_event(result: Any, work: dict[str, Any]) -> bool:
    if not isinstance(result, dict):
        return False
    nonce = str(result.get("nonce") or "")
    if not nonce or nonce == st.session_state.get("lab_last_nonce"):
        return False
    st.session_state["lab_last_nonce"] = nonce
    try:
        normalized = normalize_annotation_boxes(result.get("annotations") or [])
    except ValueError as exc:
        set_flash("error", f"画布事件中的标注框无效，已忽略：{exc}")
        return False
    new_annotations = [_colored(box) for box in normalized]
    old_annotations = work["annotations"]
    changes = _diff_changes(old_annotations, new_annotations)
    selected = result.get("selected_id")
    if selected not in {box["id"] for box in new_annotations}:
        selected = None
    action = str(result.get("action") or "")
    if changes:
        work["annotations"] = new_annotations
        work["pending_changes"] = list(work.get("pending_changes", [])) + changes
        work["human_edited"] = True
        work["selected_id"] = selected
        _bump_work(work)
        return True
    if action == "select" and selected != work.get("selected_id"):
        work["selected_id"] = selected
        return True
    return False


def _on_new_run(service: LabService, run: dict[str, Any]) -> None:
    """新运行完成：更新运行下拉；未保存且未被人工编辑的标注工作区自动跟随新预测。"""

    key = run["image_key"]
    st.session_state[f"lab_run_select_{key}"] = run["run_id"]
    works = st.session_state.setdefault("lab_works", {})
    if key in works:
        work = works[key]
        if work.get("saved_revision") is None and not work.get("human_edited"):
            works[key] = _make_work_for_image(service, key)


def _load_predictions_into_work(service: LabService, image_key: str, run: dict[str, Any], work: dict[str, Any]) -> int:
    new_annotations = _raw_boxes_from_run(run)
    changes = _diff_changes(work["annotations"], new_annotations)
    if changes:
        work["pending_changes"] = list(work.get("pending_changes", [])) + changes
    work["annotations"] = new_annotations
    work["selected_id"] = None
    work["human_edited"] = True
    work["source_run_id"] = run["run_id"]
    _bump_work(work)
    return len(changes)


def _short_name(name: str) -> str:
    match = re.match(r"^MVIMG_\d{8}_(\d{6})(\.[A-Za-z0-9]+)$", name)
    if match:
        return match.group(1) + match.group(2)
    if len(name) > 21:
        return name[:9] + "…" + name[-9:]
    return name


def _human_time(value: str) -> str:
    try:
        from datetime import datetime

        parsed = datetime.fromisoformat(value)
        return parsed.astimezone().strftime("%m-%d %H:%M:%S")
    except Exception:
        return value[:19].replace("T", " ")


def _status_info(work: dict[str, Any]) -> tuple[str, str]:
    """返回 (徽章文字, CSS 类)。"""

    rev = work.get("saved_revision")
    status = work.get("saved_status")
    modified = _is_modified(work)
    if rev is None:
        if work.get("human_edited"):
            if work["annotations"]:
                return ("未保存 · 有人工修改，待保存", "amber")
            return ("未保存 · 人工标注为空", "amber")
        if work["annotations"]:
            return ("未保存 · 由模型预测初始化，待人工核对", "amber")
        return ("未保存 · 空标注", "gray")
    if status == "confirmed":
        if modified:
            return (f"已确认 r{rev} · 有未保存修改", "amber")
        return (f"已确认 r{rev}", "green")
    if modified:
        return (f"草稿 r{rev} · 有未保存修改", "amber")
    return (f"草稿 r{rev} · 未确认", "amber")


def _format_range(box: dict[str, Any]) -> str:
    x1, y1, x2, y2 = box["bounding_box"]
    return f"({x1:.3f}, {y1:.3f}) – ({x2:.3f}, {y2:.3f})"


def _describe_history(event: dict[str, Any]) -> str:
    action = event.get("action")
    before = event.get("before") or {}
    after = event.get("after") or {}
    if action == "add_box":
        return f"新增框 · {after.get('label', '')} [{_format_range(after)}]"
    if action == "delete_box":
        return f"删除框 · {before.get('label', '')} [{_format_range(before)}]"
    if action == "adjust_box":
        return f"调整位置/大小 · {after.get('label', '')}：{_format_range(before)} → {_format_range(after)}"
    if action == "reclassify":
        return (
            f"修改类别/名称 · “{before.get('label', '')}（{before.get('category', '')}）”"
            f" → “{after.get('label', '')}（{after.get('category', '')}）”"
        )
    if action == "update_box":
        return f"更新框 · {before.get('label', '')} → {after.get('label', '')}"
    if action == "status_change":
        return f"确认状态 · {before.get('status', '')} → {after.get('status', '')}"
    if action == "save_revision":
        return f"保存版本 · 状态 {after.get('status', '')}，{after.get('annotation_count', 0)} 个框"
    return str(action)


# ============================================================================
# 左侧：模型参数、识别词表、运行按钮、图片列表
# ============================================================================
def render_left(service: LabService, images: list[DatasetImage], selected_key: str) -> tuple[VocabularySpec | None, list[VocabEntry], dict[str, Any]]:
    vocab_specs = service.list_vocabularies()
    vocab_by_id = {spec.vocab_id: spec for spec in vocab_specs}
    valid_ids = list(vocab_by_id.keys())
    if st.session_state.get("lab_vocab_id") not in valid_ids:
        st.session_state["lab_vocab_id"] = valid_ids[0]
    versions = st.session_state.setdefault("lab_vocab_versions", {})
    selected_vocab_id = st.session_state["lab_vocab_id"]
    spec = vocab_by_id[selected_vocab_id]
    version = int(versions.get(selected_vocab_id, 0))

    params = {
        "box_threshold": 0.30,
        "text_threshold": 0.25,
        "nms_enabled": True,
        "nms_iou_threshold": 0.45,
        "max_detections": 50,
    }
    working_spec: VocabularySpec | None = None
    entries: list[VocabEntry] = []

    with st.container(border=True):
        st.markdown('<div class="cs-panel-title"><span class="bar"></span>模型与参数</div>', unsafe_allow_html=True)
        info = service.model_info()
        st.markdown(
            f'<div class="cs-model-card"><b>Grounding DINO Tiny</b><br>'
            f'<span>本地离线 · 固定提交 {html.escape(str(info.get("revision", ""))[:12])}…</span><br>'
            f'<span>设备优先 CUDA，CPU 备用；词表/阈值可动态调整</span></div>',
            unsafe_allow_html=True,
        )
        box_t = st.slider("检测框置信度阈值", min_value=0.05, max_value=0.95, value=0.30, step=0.01, key="lab_box_threshold")
        text_t = st.slider("文本匹配阈值", min_value=0.05, max_value=0.95, value=0.25, step=0.01, key="lab_text_threshold")
        nms_enabled = st.checkbox("启用同类别 NMS", value=True, key="lab_nms_enabled", help="仅在同一类别内抑制重复框；不同类别不互相抑制。")
        nms_iou = st.slider("NMS IoU 阈值", min_value=0.10, max_value=0.95, value=0.45, step=0.05, key="lab_nms_iou", disabled=not nms_enabled)
        params = {
            "box_threshold": float(box_t),
            "text_threshold": float(text_t),
            "nms_enabled": bool(nms_enabled),
            "nms_iou_threshold": float(nms_iou),
            "max_detections": 50,
        }

        st.markdown('<div class="cs-panel-title" style="margin-top:12px"><span class="bar"></span>识别词表</div>', unsafe_allow_html=True)
        selected_vocab_id = st.selectbox(
            "选择词表",
            options=valid_ids,
            index=valid_ids.index(selected_vocab_id),
            format_func=lambda vid: vocab_by_id[vid].name,
            key="lab_vocab_select",
            label_visibility="collapsed",
        )
        if selected_vocab_id != st.session_state.get("lab_vocab_id"):
            st.session_state["lab_vocab_id"] = selected_vocab_id
            st.rerun()
        spec = vocab_by_id.get(st.session_state["lab_vocab_id"], spec)
        selected_vocab_id = spec.vocab_id
        version = int(versions.get(selected_vocab_id, 0))
        initial_rows = spec.to_rows()
        editor_key = f"lab_vocab_editor_{selected_vocab_id}_{version}"
        edited_df = st.data_editor(
            pd.DataFrame(initial_rows, columns=["category", "label", "prompt"]),
            num_rows="dynamic",
            hide_index=True,
            width="stretch",
            height=min(430, max(170, 36 * len(initial_rows) + 40)),
            column_config={
                "category": st.column_config.TextColumn("类别代码", help="小写英文/数字/下划线，如 glasses；在标注中保持稳定", max_chars=40, width=96),
                "label": st.column_config.TextColumn("中文名称", help="显示与写入标注的中文标签", max_chars=60, width=76),
                "prompt": st.column_config.TextColumn("英文提示词", help="送入 Grounding DINO 的英文短语；请用英文小写、不含句点", max_chars=80, width=122),
            },
            key=editor_key,
        )
        records = edited_df.to_dict("records")
        vocab_error: str | None = None
        if not isinstance(records, list):
            records = []
        try:
            entries = list(parse_editor_rows(records))
            working_name = spec.name if tuple(entries) == spec.entries else f"{spec.name}（已编辑）"
            working_spec = make_vocabulary_spec(spec.vocab_id, working_name, tuple(entries), builtin=spec.builtin)
        except VocabularyValidationError as exc:
            vocab_error = str(exc)
            entries = []
        if vocab_error:
            st.error(f"词表校验未通过：{vocab_error}")
        else:
            st.caption(f"共 {len(entries)} 类 · 提示词按行顺序以 “. ” 连接送入模型")
            prompt_text = " ".join(f"{e.prompt}." for e in entries)
            st.markdown(f'<div class="cs-tiny" style="word-break:break-word">Prompt：{html.escape(prompt_text)}</div>', unsafe_allow_html=True)

        with st.expander("保存 / 管理自定义词表", expanded=False):
            name_key = f"lab_vocab_save_name_{selected_vocab_id}_{version}"
            default_name = "" if spec.builtin else spec.name
            save_name = st.text_input("词表名称", value=default_name, key=name_key, placeholder="例如：桌面细粒度-加眼镜")
            save_disabled = working_spec is None
            if spec.builtin:
                if st.button("另存为自定义词表", key=f"lab_vocab_save_new_{selected_vocab_id}_{version}", disabled=save_disabled, width="stretch"):
                    try:
                        saved_spec = service.save_custom_vocabulary(save_name, records)
                        st.session_state["lab_vocab_id"] = saved_spec.vocab_id
                        st.session_state["lab_vocab_select"] = saved_spec.vocab_id
                        set_flash("success", f"已保存自定义词表「{saved_spec.name}」，共 {len(saved_spec.entries)} 类。")
                        st.rerun()
                    except (VocabularyValidationError, ValueError) as exc:
                        st.error(str(exc))
            else:
                col_save, col_delete = st.columns(2)
                if col_save.button("更新当前词表", key=f"lab_vocab_update_{selected_vocab_id}_{version}", disabled=save_disabled, width="stretch"):
                    try:
                        updated_spec = service.save_custom_vocabulary(save_name, records, vocab_id=selected_vocab_id)
                        versions[selected_vocab_id] = version + 1
                        st.session_state["lab_vocab_id"] = selected_vocab_id
                        set_flash("success", f"已更新自定义词表「{updated_spec.name}」。")
                        st.rerun()
                    except (VocabularyValidationError, ValueError) as exc:
                        st.error(str(exc))
                if col_delete.button("删除当前词表", key=f"lab_vocab_delete_{selected_vocab_id}", width="stretch"):
                    try:
                        service.delete_custom_vocabulary(selected_vocab_id)
                        st.session_state["lab_vocab_id"] = "original"
                        st.session_state["lab_vocab_select"] = "original"
                        versions.pop(selected_vocab_id, None)
                        set_flash("success", f"已删除自定义词表「{spec.name}」。")
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))
                if st.button("另存为新的自定义词表", key=f"lab_vocab_clone_{selected_vocab_id}_{version}", disabled=save_disabled, width="stretch"):
                    try:
                        saved_spec = service.save_custom_vocabulary(save_name, records)
                        st.session_state["lab_vocab_id"] = saved_spec.vocab_id
                        st.session_state["lab_vocab_select"] = saved_spec.vocab_id
                        set_flash("success", f"已另存为自定义词表「{saved_spec.name}」。")
                        st.rerun()
                    except (VocabularyValidationError, ValueError) as exc:
                        st.error(str(exc))

        st.markdown('<div class="cs-panel-title" style="margin-top:12px"><span class="bar"></span>运行推理</div>', unsafe_allow_html=True)
        run_disabled = working_spec is None
        col_run1, col_run2 = st.columns(2)
        if col_run1.button("运行当前图片", type="primary", width="stretch", key="lab_run_current", disabled=run_disabled):
            with st.spinner("正在本地推理当前图片…"):
                try:
                    run = service.run_inference(
                        selected_key,
                        working_spec,
                        box_threshold=params["box_threshold"],
                        text_threshold=params["text_threshold"],
                        nms_enabled=params["nms_enabled"],
                        nms_iou_threshold=params["nms_iou_threshold"],
                        max_detections=params["max_detections"],
                    )
                    _on_new_run(service, run)
                    final_n = sum(1 for p in run["raw_predictions"] if p["included_in_final"])
                    suppressed = int(run["diagnostics"].get("nms_suppressed_count", 0))
                    set_flash(
                        "success",
                        f"当前图片推理完成：{_short_name(service.get_image(selected_key).name)}，最终 {final_n} 个检测，NMS 抑制 {suppressed} 个；耗时 {run['timing']['inference_ms']:.1f} ms。原始预测已写入实验库。",
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"推理失败：{type(exc).__name__}: {exc}")
        if col_run2.button("运行全部图片", width="stretch", key="lab_run_all", disabled=run_disabled):
            with st.spinner(f"正在本地批量推理 {len(images)} 张图片（模型只加载一次）…"):
                try:
                    batch = service.run_batch(
                        None,
                        working_spec,
                        box_threshold=params["box_threshold"],
                        text_threshold=params["text_threshold"],
                        nms_enabled=params["nms_enabled"],
                        nms_iou_threshold=params["nms_iou_threshold"],
                        max_detections=params["max_detections"],
                    )
                    for run in batch["runs"]:
                        _on_new_run(service, run)
                    if batch["errors"]:
                        detail = "；".join(f"{e['image_key']}: {e['error']}" for e in batch["errors"])
                        set_flash("warning", f"批量推理完成 {len(batch['runs'])}/{len(images)} 张；失败：{detail}")
                    else:
                        set_flash("success", f"批量推理完成：{len(batch['runs'])} 张图片，模型权重只加载一次（本进程累计加载 {service.model_load_count} 次）。")
                    st.rerun()
                except Exception as exc:
                    st.error(f"批量推理失败：{type(exc).__name__}: {exc}")
        st.markdown(
            f'<div class="cs-tiny">当前配置：box {params["box_threshold"]:.2f} / text {params["text_threshold"]:.2f} · NMS '
            f'{"%.2f" % params["nms_iou_threshold"] if params["nms_enabled"] else "关闭"} · 最大 50 框<br>'
            f'模型加载：本进程 {service.model_load_count} 次 · 累计 {service.model_load_ms_total:.0f} ms（仅在首次推理前加载并预热）</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="cs-panel-title" style="margin-top:13px"><span class="bar"></span>图片列表</div>', unsafe_allow_html=True)
        latest_annotations = service.store.latest_annotations_by_image()
        works = st.session_state.setdefault("lab_works", {})
        st.markdown('<div class="cs-tiny" style="margin-bottom:5px">✓ 已确认 · ◐ 草稿 · ○ 未标注 · * 有未保存修改</div>', unsafe_allow_html=True)
        for index, image in enumerate(images, start=1):
            latest = latest_annotations.get(image.image_key)
            mark = "○"
            if latest is not None:
                mark = "✓" if latest["status"] == "confirmed" else "◐"
            work = works.get(image.image_key)
            if work is not None and (work.get("saved_revision") is None or _is_modified(work)):
                mark += "*"
            label = f"{mark}  {index:02d} · {_short_name(image.name)}"
            if image.is_demo:
                label += " · DEMO"
            if st.button(
                label,
                key=f"lab_image_btn_{image.image_key}",
                type="primary" if image.image_key == selected_key else "secondary",
                width="stretch",
                help=f"{image.name} · {image.width}×{image.height} · {'演示图片' if image.is_demo else '真实照片'}",
            ):
                st.session_state["lab_selected_image"] = image.image_key
                st.rerun()
        st.markdown(
            f'<div class="cs-tiny" style="margin-top:6px">当前：{html.escape(service.get_image(selected_key).name)}</div>',
            unsafe_allow_html=True,
        )
    return working_spec, entries, params


# ============================================================================
# 中间：大图画布
# ============================================================================
def render_center(service: LabService, image: DatasetImage, work: dict[str, Any], entries: list[VocabEntry]) -> None:
    preview = make_preview_data_url(str(image.path), int(image.path.stat().st_mtime_ns))
    status_text, status_class = _status_info(work)
    data_pill = '<span class="cs-pill demo">DEMO · 合成演示图片</span>' if image.is_demo else '<span class="cs-pill gray">真实照片</span>'
    st.markdown(
        f'<div class="cs-canvas-head"><div><div class="cs-canvas-title">{html.escape(image.name)}</div>'
        f'<div class="cs-canvas-sub">{image.width}×{image.height} px · 归一化二维坐标 · 原图只读不覆盖</div></div>'
        f'<div style="display:flex;gap:6px;flex-wrap:wrap;justify-content:flex-end">{data_pill}'
        f'<span class="cs-pill {status_class}">{html.escape(status_text)}</span></div></div>',
        unsafe_allow_html=True,
    )
    # 新画框默认类别：若已选中某框，沿用其类别；否则用当前词表第一类。
    selected = next((b for b in work["annotations"] if b["id"] == work.get("selected_id")), None)
    default_category = selected["category"] if selected else (entries[0].category if entries else "object")
    label_lookup = {entry.category: entry.label for entry in entries}
    default_label = selected["label"] if selected else label_lookup.get(default_category, default_category)
    default_color = color_for_category(default_category)
    annotator = get_annotator()
    result = annotator(
        image_data_url=preview,
        annotations=[_colored(box) for box in work["annotations"]],
        selected_id=work.get("selected_id"),
        default_category=default_category,
        default_label=default_label,
        default_color=default_color,
        state_key=work.get("state_key", 0),
        empty_text="暂无可标注图片。",
        key="lab_annotator",
        height=720,
    )
    if _apply_component_event(result, work):
        st.rerun()
    all_images = service.list_images()
    image_index = next((i for i, item in enumerate(all_images) if item.image_key == image.image_key), 0)
    nav_prev, nav_next, nav_info = st.columns([1, 1, 3.2])
    if nav_prev.button("← 上一张", key="lab_prev_image", width="stretch", disabled=len(all_images) < 2):
        st.session_state["lab_selected_image"] = all_images[(image_index - 1) % len(all_images)].image_key
        st.rerun()
    if nav_next.button("下一张 →", key="lab_next_image", width="stretch", disabled=len(all_images) < 2):
        st.session_state["lab_selected_image"] = all_images[(image_index + 1) % len(all_images)].image_key
        st.rerun()
    nav_info.markdown(
        f'<div class="cs-tiny" style="padding-top:7px;text-align:right">第 {image_index + 1} / {len(all_images)} 张 · '
        f'下一张：{html.escape(_short_name(all_images[(image_index + 1) % len(all_images)].name))}</div>',
        unsafe_allow_html=True,
    )
    st.caption("画布中显示的是当前工作标注（首次进入且无已保存标注时，由最新一次模型预测初始化，仍需人工核对/修改）。原始预测单独保存在实验库，不会被这里的操作覆盖。")


# ============================================================================
# 右侧：模型原始检测、标注列表、编辑/删除/保存/重载
# ============================================================================
def render_right(
    service: LabService,
    image: DatasetImage,
    work: dict[str, Any],
    entries: list[VocabEntry],
    working_spec: VocabularySpec | None,
) -> None:
    key = image.image_key
    label_lookup = {entry.category: entry.label for entry in entries}

    # ---------------------------------------------------------- raw detections
    with st.container(border=True):
        st.markdown('<div class="cs-panel-title"><span class="bar"></span>模型原始检测</div>', unsafe_allow_html=True)
        runs = service.list_runs(key)
        selected_run: dict[str, Any] | None = None
        if not runs:
            st.markdown('<div class="cs-empty-box">这张图片尚未运行模型。<br>在左侧点击「运行当前图片」或「运行全部图片」后，这里会显示只读的模型原始预测。</div>', unsafe_allow_html=True)
        else:
            runs_by_id = {run["run_id"]: run for run in runs}
            widget_key = f"lab_run_select_{key}"
            if st.session_state.get(widget_key) not in runs_by_id:
                st.session_state[widget_key] = runs[0]["run_id"]
            selected_run_id = st.selectbox(
                "查看模型运行",
                options=list(runs_by_id.keys()),
                format_func=lambda rid: f"{_human_time(runs_by_id[rid]['created_at'])[6:]} · {runs_by_id[rid]['config_name']}",
                key=widget_key,
            )
            selected_run = service.get_run(selected_run_id)
            if selected_run is None:
                st.error("所选运行记录无法从实验库读取，请重新运行模型。")
                return
            final_preds = [p for p in selected_run["raw_predictions"] if p["included_in_final"]]
            suppressed_preds = [p for p in selected_run["raw_predictions"] if not p["nms_kept"]]
            diag = selected_run["diagnostics"]
            timing = selected_run["timing"]
            memory = selected_run["memory"]
            stale = selected_run["image_sha256"] != image.sha256
            if stale:
                st.warning("该运行对应的图片内容已变化（SHA-256 不一致），仅供查看，不参与指标评测。")
            peak_mib = memory.get("peak_allocated_mib")
            peak_text = "—" if peak_mib is None else f"{float(peak_mib):.1f} MiB"
            meta = (
                f"原始候选 {diag.get('mapped_candidate_count', len(selected_run['raw_predictions']))} · "
                f"NMS 抑制 {diag.get('nms_suppressed_count', 0)} · 最终 {len(final_preds)} · "
                f"推理 {float(timing.get('inference_ms') or 0):.1f} ms · 峰值显存 {peak_text}"
            )
            st.markdown(f'<div class="cs-tiny" style="margin-bottom:4px">{html.escape(meta)}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="cs-tiny">运行 ID：{html.escape(selected_run["run_id"])} · 配置：{html.escape(selected_run["config_name"])}</div>', unsafe_allow_html=True)
            if final_preds:
                items_html = []
                for pred in final_preds:
                    raw_label = str(pred.get("raw_label") or "")
                    raw_suffix = f" · 模型短语“{raw_label}”" if raw_label.casefold() != str(pred["label"]).casefold() and raw_label else ""
                    color = color_for_category(pred["category"])
                    items_html.append(
                        f'<div class="cs-raw-item"><span class="cs-dot" style="background:{color}"></span><div class="cs-raw-main">'
                        f'<div class="cs-raw-name">{html.escape(pred["label"])} <span style="font-weight:400;color:#64748B">· {html.escape(pred["category"])}</span>'
                        f'<span class="score">{float(pred["confidence"]):.3f}</span></div>'
                        f'<div class="cs-raw-meta">{html.escape(_format_range(pred))}{html.escape(raw_suffix)}</div></div></div>'
                    )
                st.markdown('<div class="cs-raw-list">' + "".join(items_html) + "</div>", unsafe_allow_html=True)
            else:
                st.markdown('<div class="cs-empty-box">当前配置下没有超过阈值的最终检测。</div>', unsafe_allow_html=True)
            if suppressed_preds:
                with st.expander(f"NMS 抑制的候选（{len(suppressed_preds)} 个，只读）", expanded=False):
                    for pred in suppressed_preds:
                        suppressor = pred.get("suppressed_by_ordinal")
                        iou = pred.get("nms_iou")
                        st.markdown(
                            f'<div class="cs-history-item"><b>{html.escape(pred["label"])}</b> {float(pred["confidence"]):.3f} · '
                            f'被 #{int(suppressor) + 1 if suppressor is not None else "?"} 抑制 · IoU {float(iou):.3f}</div>' if iou is not None else
                            f'<div class="cs-history-item"><b>{html.escape(pred["label"])}</b> {float(pred["confidence"]):.3f} · 被抑制</div>',
                            unsafe_allow_html=True,
                        )
            if st.button("载入该运行预测为标注起点", key=f"lab_load_preds_{selected_run['run_id']}", width="stretch"):
                n = _load_predictions_into_work(service, key, selected_run, work)
                set_flash("info", f"已将运行 {selected_run['run_id']} 的最终预测载入工作区（{len(work['annotations'])} 个框，产生 {n} 项修改记录）；尚未保存，原始预测保持不变。")
                st.rerun()

    # ------------------------------------------------------------- annotations
    with st.container(border=True):
        status_text, status_class = _status_info(work)
        st.markdown(
            f'<div class="cs-panel-title"><span class="bar"></span>人工标注结果'
            f'<span class="cs-pill {status_class}" style="margin-left:auto;font-weight:600">{html.escape(status_text)}</span></div>',
            unsafe_allow_html=True,
        )
        annotations = work["annotations"]
        if annotations:
            for index, box in enumerate(annotations, start=1):
                selected = box["id"] == work.get("selected_id")
                score = f" · {float(box['confidence']):.2f}" if box.get("confidence") is not None else " · 人工"
                mark = "●" if selected else "○"
                if st.button(
                    f"{mark} {index:02d}  {box['label']} · {box['category']}{score}",
                    key=f"lab_select_box_{box['id']}",
                    type="primary" if selected else "secondary",
                    width="stretch",
                ):
                    work["selected_id"] = box["id"]
                    st.rerun()
        else:
            st.markdown('<div class="cs-empty-box">当前工作区没有标注框。<br>可在画布拖拽绘制，或点击下方「新增空白框」后在右侧编辑。</div>', unsafe_allow_html=True)

        selected_box = next((box for box in annotations if box["id"] == work.get("selected_id")), None)
        epoch = int(work.get("edit_epoch", 0))
        if selected_box is not None:
            st.markdown('<div class="cs-tiny" style="margin:10px 0 4px">编辑选中框 · 可直接修改名称、类别和坐标</div>', unsafe_allow_html=True)
            cat_options = [entry.category for entry in entries]
            if selected_box["category"] not in cat_options:
                cat_options.append(selected_box["category"])
            if not cat_options:
                cat_options = [selected_box["category"]]
            form_key = f"lab_edit_form_{selected_box['id']}_{epoch}"
            with st.form(key=form_key, clear_on_submit=False):
                cat_index = cat_options.index(selected_box["category"])
                current_labels = dict(label_lookup)
                current_labels.setdefault(selected_box["category"], selected_box["label"])
                new_category = st.selectbox(
                    "类别",
                    options=cat_options,
                    index=cat_index,
                    format_func=lambda c: f"{current_labels.get(c, c)}（{c}）",
                    key=f"lab_edit_cat_{selected_box['id']}_{epoch}",
                )
                new_label = st.text_input(
                    "中文名称",
                    value=selected_box["label"],
                    key=f"lab_edit_label_{selected_box['id']}_{epoch}",
                )
                c1, c2 = st.columns(2)
                x1 = c1.number_input("x1", min_value=0.0, max_value=1.0, value=float(selected_box["bounding_box"][0]), step=0.005, format="%.4f", key=f"lab_edit_x1_{selected_box['id']}_{epoch}")
                y1 = c2.number_input("y1", min_value=0.0, max_value=1.0, value=float(selected_box["bounding_box"][1]), step=0.005, format="%.4f", key=f"lab_edit_y1_{selected_box['id']}_{epoch}")
                c3, c4 = st.columns(2)
                x2 = c3.number_input("x2", min_value=0.0, max_value=1.0, value=float(selected_box["bounding_box"][2]), step=0.005, format="%.4f", key=f"lab_edit_x2_{selected_box['id']}_{epoch}")
                y2 = c4.number_input("y2", min_value=0.0, max_value=1.0, value=float(selected_box["bounding_box"][3]), step=0.005, format="%.4f", key=f"lab_edit_y2_{selected_box['id']}_{epoch}")
                submitted = st.form_submit_button("应用修改", type="primary", width="stretch")
                if submitted:
                    candidate_label = str(new_label).strip()
                    if new_category != selected_box["category"] and candidate_label == selected_box["label"]:
                        candidate_label = label_lookup.get(new_category, current_labels.get(new_category, candidate_label))
                    try:
                        normalized = normalize_annotation_boxes(
                            [
                                {
                                    **selected_box,
                                    "category": new_category,
                                    "label": candidate_label,
                                    "bounding_box": [float(x1), float(y1), float(x2), float(y2)],
                                }
                            ]
                        )[0]
                    except ValueError as exc:
                        st.error(f"修改无效：{exc}")
                    else:
                        updated = _colored(normalized)
                        if _stripped(updated) == _stripped(selected_box):
                            st.info("没有检测到修改。")
                        else:
                            changes = _diff_changes([selected_box], [updated])
                            work["annotations"] = [_colored(updated if b["id"] == selected_box["id"] else b) for b in annotations]
                            work["pending_changes"] = list(work.get("pending_changes", [])) + changes
                            work["human_edited"] = True
                            work["selected_id"] = selected_box["id"]
                            _bump_work(work)
                            set_flash("success", f"已修改标注框：{selected_box['label']} → {updated['label']}（{updated['category']}），记得保存。")
                            st.rerun()
            col_del, col_add = st.columns(2)
            if col_del.button("删除选中框", key=f"lab_delete_box_{selected_box['id']}", width="stretch"):
                index = annotations.index(selected_box)
                remaining = [b for b in annotations if b["id"] != selected_box["id"]]
                work["pending_changes"] = list(work.get("pending_changes", [])) + [
                    {"action": "delete_box", "box_id": selected_box["id"], "before": _stripped(selected_box), "after": None}
                ]
                work["annotations"] = remaining
                work["selected_id"] = remaining[min(index, len(remaining) - 1)]["id"] if remaining else None
                work["human_edited"] = True
                _bump_work(work)
                set_flash("success", f"已删除标注框「{selected_box['label']}」；这是一项待保存的修改，模型原始预测未受影响。")
                st.rerun()
        else:
            col_del = None
            st.markdown('<div class="cs-tiny" style="margin:8px 0 2px">点击上方列表或在画布点选一个框，即可编辑名称、类别、坐标或删除。</div>', unsafe_allow_html=True)

        col_add1, col_add2 = st.columns(2)
        add_cat = selected_box["category"] if selected_box is not None else (entries[0].category if entries else "object")
        add_label = selected_box["label"] if selected_box is not None else label_lookup.get(add_cat, add_cat)
        if col_add1.button("新增空白框", key=f"lab_add_box_{key}", width="stretch", disabled=working_spec is None):
            new_id = f"manual-{uuid4().hex[:10]}"
            new_box = _colored(
                {
                    "id": new_id,
                    "category": add_cat,
                    "label": add_label,
                    "bounding_box": [0.36, 0.36, 0.60, 0.60],
                    "confidence": None,
                    "source": "manual",
                    "attributes": {},
                }
            )
            work["annotations"] = list(annotations) + [new_box]
            work["pending_changes"] = list(work.get("pending_changes", [])) + [
                {"action": "add_box", "box_id": new_id, "before": None, "after": _stripped(new_box)}
            ]
            work["selected_id"] = new_id
            work["human_edited"] = True
            _bump_work(work)
            set_flash("info", "已在画面中央新增空白人工框；请在右侧改为正确类别并拖拽/输入坐标调整，尚未保存。")
            st.rerun()
        # 占位一个按钮宽度，保持左右对齐时可放置重载
        if col_add2.button("重新加载已保存标注", key=f"lab_reload_{key}", width="stretch"):
            latest = service.latest_annotation(key)
            if latest is not None:
                snapshot = normalize_annotation_boxes(latest["snapshot"])
                work["annotations"] = [_colored(b) for b in snapshot]
                work["baseline"] = snapshot
                work["saved_revision"] = int(latest["revision_number"])
                work["saved_status"] = str(latest["status"])
                work["source_run_id"] = latest.get("source_run_id")
                set_flash("success", f"已从实验库重新加载最新保存标注 r{latest['revision_number']}（{latest['status']}，{len(snapshot)} 个框）。")
            else:
                work["annotations"] = []
                work["baseline"] = []
                work["saved_revision"] = None
                work["saved_status"] = None
                work["source_run_id"] = None
                set_flash("info", "这张图片还没有保存过的人工标注；已清空工作区。可从原始检测载入预测或直接在画布绘制。")
            work["selected_id"] = None
            work["pending_changes"] = []
            work["human_edited"] = False
            _bump_work(work)
            st.rerun()

        st.markdown('<div class="cs-tiny" style="margin-top:8px">保存不会覆盖原始模型预测：每次保存都追加一个新标注版本，并记录人工修改历史。</div>', unsafe_allow_html=True)
        note = st.text_input("保存说明（可选）", key=f"lab_save_note_{key}", placeholder="例如：补画眼镜，删除重复鼠标框")
        save_draft = st.button("保存为草稿", key=f"lab_save_draft_{key}", width="stretch")
        save_confirm = st.button("保存并确认为人工标注", type="primary", key=f"lab_save_confirm_{key}", width="stretch")
        if save_draft or save_confirm:
            try:
                revision = service.save_annotations(
                    key,
                    work["annotations"],
                    confirmed=bool(save_confirm),
                    note=note,
                    pending_changes=work.get("pending_changes", []),
                    source_run_id=work.get("source_run_id"),
                )
            except ValueError as exc:
                st.error(f"保存失败：{exc}")
            else:
                snapshot = normalize_annotation_boxes(revision["snapshot"])
                work["annotations"] = [_colored(b) for b in snapshot]
                work["baseline"] = snapshot
                work["saved_revision"] = int(revision["revision_number"])
                work["saved_status"] = str(revision["status"])
                work["pending_changes"] = []
                work["human_edited"] = False
                work["source_run_id"] = revision.get("source_run_id")
                _bump_work(work)
                if revision["status"] == "confirmed":
                    set_flash("success", f"已保存并确认为人工标注 r{revision['revision_number']}（{len(snapshot)} 个框）。该版本现在可用于真实指标评测。")
                else:
                    set_flash("success", f"已保存为草稿 r{revision['revision_number']}（{len(snapshot)} 个框）；草稿不计入 Precision/Recall/F1，确认后才会纳入。")
                st.rerun()
        st.markdown('<div class="cs-tiny" style="margin-top:4px">「保存为草稿」或带修改的保存会使最新版本处于未确认状态，需要重新「保存并确认为人工标注」后才计入指标。</div>', unsafe_allow_html=True)

        history = service.annotation_history(key)
        if history:
            with st.expander(f"最近人工修改历史（{len(history)} 条）", expanded=False):
                for event in history[:6]:
                    st.markdown(
                        f'<div class="cs-history-item"><b>r{event["revision_number"]} · {html.escape(_human_time(event["created_at"]))}</b> · '
                        f'{html.escape(_describe_history(event))}</div>',
                        unsafe_allow_html=True,
                    )


# ============================================================================
# Task 004：实例分割、智能抠图与物体裁剪工作模式
# ============================================================================
def _seg_category_map(entries: list[VocabEntry], masks: list[dict[str, Any]] | None = None) -> dict[str, str]:
    """中文名称 ↔ 标准英文代码；标准 14 类优先，词表和已有掩码可扩展自定义类别。"""

    mapping: dict[str, str] = {}
    for target in EXTENDED_TARGET_CLASSES:
        mapping[target.category] = target.label
    for entry in entries:
        mapping[entry.category] = entry.label
    for mask in masks or []:
        category = str(mask.get("category") or "").strip()
        if category and category not in mapping:
            mapping[category] = str(mask.get("label") or category)
    return mapping


def _seg_signature(masks: list[dict[str, Any]]) -> tuple[Any, ...]:
    rows: list[tuple[Any, ...]] = []
    for mask in masks:
        if not mask.get("active", True):
            continue
        raw_box = mask.get("bbox")
        box_tuple: tuple[float, ...] | None
        try:
            box_tuple = tuple(round(float(v), 6) for v in normalize_box(raw_box)) if raw_box is not None else None
        except ValueError:
            box_tuple = None
        rows.append(
            (
                str(mask.get("mask_id")),
                str(mask.get("segmentation_id")),
                mask.get("auto_segmentation_id"),
                str(mask.get("category")),
                str(mask.get("label")),
                box_tuple,
                bool(mask.get("confirmed")),
            )
        )
    return tuple(sorted(rows, key=lambda row: row[0]))


def _seg_dirty(state: dict[str, Any]) -> bool:
    return _seg_signature(state.get("masks") or []) != _seg_signature(state.get("baseline") or [])


def _seg_ensure_state(seg_service: SegmentationService, image_key: str) -> dict[str, Any]:
    works = st.session_state.setdefault("lab_mask_works", {})
    if image_key not in works:
        fresh = seg_service.get_segmentation_work(image_key)
        works[image_key] = {
            "masks": fresh,
            "selected_id": fresh[0]["mask_id"] if fresh else None,
            "undo": [],
            "baseline": copy.deepcopy(fresh),
        }
    return works[image_key]


def _seg_reload_state(seg_service: SegmentationService, state: dict[str, Any], image_key: str, keep_selected: bool = True) -> None:
    previous = state.get("selected_id") if keep_selected else None
    fresh = seg_service.get_segmentation_work(image_key)
    active_ids = {item["mask_id"] for item in fresh}
    state.clear()
    state.update(
        {
            "masks": fresh,
            "selected_id": previous if previous in active_ids else (fresh[0]["mask_id"] if fresh else None),
            "undo": [],
            "baseline": copy.deepcopy(fresh),
        }
    )


def _seg_push_undo(state: dict[str, Any]) -> None:
    undo = state.setdefault("undo", [])
    undo.append({"masks": copy.deepcopy(state.get("masks") or []), "selected_id": state.get("selected_id")})
    if len(undo) > 25:
        del undo[:-25]


def _seg_undo_state(state: dict[str, Any]) -> bool:
    undo = state.get("undo") or []
    if not undo:
        return False
    snapshot = undo.pop()
    state["masks"] = snapshot["masks"]
    state["selected_id"] = snapshot["selected_id"]
    valid_ids = {item["mask_id"] for item in state["masks"]}
    if state["selected_id"] not in valid_ids:
        state["selected_id"] = state["masks"][0]["mask_id"] if state["masks"] else None
    return True


def _seg_selected(state: dict[str, Any]) -> dict[str, Any] | None:
    selected_id = state.get("selected_id")
    return next((item for item in state.get("masks") or [] if item["mask_id"] == selected_id), None)


def _seg_detection_meta(work: dict[str, Any], image: DatasetImage) -> dict[str, Any]:
    return {
        "run_id": work.get("run_id"),
        "prediction_ordinal": work.get("prediction_ordinal"),
        "prediction_id": work.get("prediction_id"),
        "detection_box": work.get("detection_box"),
        "detection_confidence": work.get("detection_confidence"),
        "image_sha256": image.sha256,
        "auto_segmentation_id": work.get("auto_segmentation_id"),
    }


def _seg_update_work_from_segment(work: dict[str, Any], segment: dict[str, Any]) -> dict[str, Any]:
    detection_box = segment.get("detection_box") or work.get("detection_box")
    work.update(
        {
            "segmentation_id": segment["segmentation_id"],
            "category": segment["category"],
            "label": segment["label"],
            "bbox": list(detection_box or segment.get("mask_bbox") or segment.get("box_prompt") or work.get("bbox")),
            "detection_box": detection_box,
            "positive_points": [list(p) for p in segment.get("positive_points") or []],
            "negative_points": [list(p) for p in segment.get("negative_points") or []],
            "box_prompt": segment.get("box_prompt"),
            "predicted_iou": segment.get("predicted_iou"),
            "quality_scores": list(segment.get("quality_scores") or []),
            "mask_area_px": int(segment.get("mask_area_px") or 0),
            "mask_path": segment["raw_mask_path"],
            "raw_mask_sha256": segment["raw_mask_sha256"],
            "source": segment["source"],
            "run_id": segment.get("run_id"),
            "prediction_ordinal": segment.get("prediction_ordinal"),
            "prediction_id": segment.get("prediction_id"),
            "detection_confidence": segment.get("detection_confidence"),
            "width": segment.get("width"),
            "height": segment.get("height"),
            "confirmed": False,
            "status": "draft",
            "saved": False,
            "saved_revision": None,
            "revision_number": None,
            "human_edited": True,
            "human_mask_path": None,
            "human_mask_sha256": None,
            "crops": {},
        }
    )
    return work


def _seg_apply_event(
    result: Any,
    state: dict[str, Any],
    seg_service: SegmentationService,
    image: DatasetImage,
    entries: list[VocabEntry],
) -> bool:
    """处理分割画布事件；返回 True 时调用方触发 st.rerun。"""

    if not isinstance(result, dict) or not result.get("nonce"):
        return False
    nonce = str(result["nonce"])
    if nonce == st.session_state.get("lab_seg_last_nonce"):
        return False
    st.session_state["lab_seg_last_nonce"] = nonce
    action = str(result.get("action") or "")
    key = image.image_key

    if action == "select":
        mask_id = result.get("mask_id")
        new_selected = mask_id if any(item["mask_id"] == mask_id for item in state["masks"]) else None
        if new_selected != state.get("selected_id"):
            state["selected_id"] = new_selected
            return True
        return False

    if action == "undo":
        if _seg_undo_state(state):
            set_flash("info", "已撤销上一步分割操作（工作区已恢复；原始模型掩码记录仍保留在实验库）。")
        else:
            set_flash("info", "没有可撤销的分割操作。")
        return True

    if action not in {"point", "box"}:
        return False

    target_id = result.get("mask_id")
    existing = next((item for item in state["masks"] if item["mask_id"] == target_id), None)
    cats = _seg_category_map(entries, state["masks"])
    if existing is None:
        stored_cat = st.session_state.get(f"lab_seg_new_cat_{key}")
        category = stored_cat if stored_cat in cats else ("glasses" if "glasses" in cats else next(iter(cats)))
        label = cats.get(category, category)
        positives: list[list[float]] = []
        negatives: list[list[float]] = []
        box_prompt: list[float] | None = None
        detection_meta: dict[str, Any] | None = None
    else:
        category = existing["category"]
        label = existing["label"]
        positives = [list(p) for p in existing.get("positive_points") or []]
        negatives = [list(p) for p in existing.get("negative_points") or []]
        box_prompt = list(existing["box_prompt"]) if existing.get("box_prompt") is not None else None
        detection_meta = _seg_detection_meta(existing, image)

    try:
        if action == "point":
            raw_point = result.get("point")
            if not isinstance(raw_point, (list, tuple)) or len(raw_point) != 2:
                raise ValueError("提示点坐标格式无效")
            px, py = max(0.0, min(1.0, float(raw_point[0]))), max(0.0, min(1.0, float(raw_point[1])))
            point = [round(px, 6), round(py, 6)]
            sign = int(result.get("sign") or 1)
            if existing is None and sign < 0:
                set_flash("warning", "新建物体需要先用左键点击物体添加正向提示点，或先用矩形框工具绘制提示框，再添加排除点。")
                return True
            if sign > 0:
                positives.append(point)
            else:
                negatives.append(point)
        else:
            raw_box = result.get("box")
            if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
                raise ValueError("提示框格式无效")
            box_prompt = normalize_box([float(v) for v in raw_box])
    except (TypeError, ValueError) as exc:
        set_flash("error", f"提示无效：{exc}")
        return True

    try:
        segment = seg_service.segment_interactive(
            key,
            category=category,
            label=label,
            positive_points=positives,
            negative_points=negatives,
            box_prompt=box_prompt,
            detection_meta=detection_meta,
        )
    except Exception as exc:  # 模型/提示错误均反馈给用户，不改动工作区
        set_flash("error", f"交互式分割失败：{type(exc).__name__}: {exc}")
        return True

    _seg_push_undo(state)  # 推理成功后才记录撤销快照；状态尚未改动
    if existing is None:
        work = seg_service.work_from_segment(segment)
        work["human_edited"] = True
        state["masks"].append(work)
        state["selected_id"] = work["mask_id"]
    else:
        _seg_update_work_from_segment(existing, segment)
        state["selected_id"] = existing["mask_id"]
    return True


def _seg_auto_append(
    seg_service: SegmentationService,
    state: dict[str, Any],
    image_key: str,
    *,
    run_id: str | None = None,
    only_ordinals: set[int] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    existing_keys = {
        (str(item["run_id"]), int(item["prediction_ordinal"]))
        for item in state["masks"]
        if item.get("run_id") is not None and item.get("prediction_ordinal") is not None
    }
    result = seg_service.segment_auto(
        image_key,
        run_id,
        existing_keys=existing_keys,
        only_ordinals=only_ordinals,
    )
    new_works = [seg_service.work_from_segment(segment) for segment in result["segments"]]
    if new_works:
        _seg_push_undo(state)
        state["masks"].extend(new_works)
        state["selected_id"] = new_works[0]["mask_id"]
    return result, new_works


def _seg_crop_preview_image(png_bytes: bytes, *, checker: bool = False, max_size: tuple[int, int] = (540, 340)) -> Image.Image:
    image = Image.open(io.BytesIO(png_bytes))
    if checker:
        image = image.convert("RGBA")
        width, height = image.size
        board = Image.new("RGB", (width, height), (244, 246, 249))
        tile = 16
        for yy in range(0, height, tile):
            for xx in range(0, width, tile):
                if ((xx // tile) + (yy // tile)) % 2 == 0:
                    board.paste((226, 232, 240), (xx, yy, min(xx + tile, width), min(yy + tile, height)))
        board.paste(image, (0, 0), image)
        preview = board
    else:
        preview = image.convert("RGB")
    preview = preview.copy()
    preview.thumbnail(max_size, Image.Resampling.LANCZOS)
    return preview


def render_seg_center(
    service: LabService,
    seg_service: SegmentationService,
    image: DatasetImage,
    state: dict[str, Any],
    entries: list[VocabEntry],
) -> None:
    key = image.image_key
    masks = [item for item in state["masks"] if item.get("mask_path")]
    confirmed_n = sum(1 for item in masks if item.get("confirmed"))
    dirty = _seg_dirty(state)
    status_text = "有未保存修改" if dirty else ("已保存" if masks else "尚未分割")
    status_class = "amber" if dirty else ("green" if masks else "gray")
    data_pill = '<span class="cs-pill demo">DEMO · 合成演示图片</span>' if image.is_demo else '<span class="cs-pill gray">真实照片</span>'
    st.markdown(
        f'<div class="cs-canvas-head"><div><div class="cs-canvas-title">{html.escape(image.name)}</div>'
        f'<div class="cs-canvas-sub">{image.width}×{image.height} px · 原图只读 · 坐标相对 EXIF 校正后的原分辨率</div></div>'
        f'<div style="display:flex;gap:6px;flex-wrap:wrap;justify-content:flex-end">{data_pill}'
        f'<span class="cs-pill blue">掩码 {len(masks)}</span><span class="cs-pill green">已确认 {confirmed_n}</span>'
        f'<span class="cs-pill {status_class}">{status_text}</span></div></div>',
        unsafe_allow_html=True,
    )
    preview_path = str(image.path)
    preview = make_preview_data_url(preview_path, int(image.path.stat().st_mtime_ns))
    pw, ph = preview_pixel_size(preview_path, int(image.path.stat().st_mtime_ns))
    payload_masks: list[dict[str, Any]] = []
    for item in state["masks"]:
        if not item.get("mask_path"):
            continue
        mask_path = seg_service.data_dir / item["mask_path"]
        if not mask_path.is_file():
            continue
        color = color_for_category(item["category"])
        try:
            fill_bytes, contour_bytes = cached_mask_overlays(
                str(mask_path), item.get("raw_mask_sha256") or "", color, pw, ph
            )
        except Exception:
            continue
        payload_masks.append(
            {
                "id": item["mask_id"],
                "label": item["label"],
                "category": item["category"],
                "color": color,
                "bbox": list(item.get("bbox") or [0.0, 0.0, 1.0, 1.0]),
                "fill_url": "data:image/png;base64," + base64.b64encode(fill_bytes).decode("ascii"),
                "contour_url": "data:image/png;base64," + base64.b64encode(contour_bytes).decode("ascii"),
                "positive_points": [list(p) for p in item.get("positive_points") or []],
                "negative_points": [list(p) for p in item.get("negative_points") or []],
                "box_prompt": item.get("box_prompt"),
                "predicted_iou": item.get("predicted_iou"),
                "confirmed": bool(item.get("confirmed")),
                "source": item.get("source"),
            }
        )
    component = get_segmentation_component()
    result = component(
        image_key=image.image_key,
        image_data_url=preview,
        masks=payload_masks,
        selected_id=state.get("selected_id"),
        key="lab_segmenter",
        height=760,
    )
    if _seg_apply_event(result, state, seg_service, image, entries):
        st.rerun()
    all_images = service.list_images()
    image_index = next((i for i, item in enumerate(all_images) if item.image_key == key), 0)
    nav_prev, nav_next, nav_info = st.columns([1, 1, 3.2])
    if nav_prev.button("← 上一张", key="lab_seg_prev_image", width="stretch", disabled=len(all_images) < 2):
        st.session_state["lab_selected_image"] = all_images[(image_index - 1) % len(all_images)].image_key
        st.rerun()
    if nav_next.button("下一张 →", key="lab_seg_next_image", width="stretch", disabled=len(all_images) < 2):
        st.session_state["lab_selected_image"] = all_images[(image_index + 1) % len(all_images)].image_key
        st.rerun()
    nav_info.markdown(
        f'<div class="cs-tiny" style="padding-top:7px;text-align:right">第 {image_index + 1} / {len(all_images)} 张 · '
        f'分割掩码与裁剪独立保存，不覆盖 DINO 原始预测或历史标注</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "分割模式：滚轮缩放；空格/中键或切到「平移」工具+拖拽平移；「点提示」左键正向、右键排除；「画框」拖拽矩形提示；Ctrl+Z 撤销工作区上一步。分割结果先进入工作区，点击右侧「保存分割结果」后追加版本并恢复。"
    )


def render_seg_right(
    service: LabService,
    seg_service: SegmentationService,
    image: DatasetImage,
    state: dict[str, Any],
    entries: list[VocabEntry],
) -> None:
    key = image.image_key
    label_map = _seg_category_map(entries, state.get("masks") or [])
    latest_run = service.latest_run_for_image(key)
    model_info = seg_service.model_info()
    status_info = seg_service.status()

    # ------------------------------------------------------ SAM 自动分割控制
    with st.container(border=True):
        st.markdown('<div class="cs-panel-title"><span class="bar"></span>SAM 2.1 Tiny · 自动分割</div>', unsafe_allow_html=True)
        device_text = status_info.get("actual_device") or "未加载（首次分割时加载）"
        cache_text = f'{status_info.get("cached_images", 0)} / {status_info.get("max_cached_images", 4)} 张'
        st.markdown(
            f'<div class="cs-model-card"><b>{html.escape(model_info["repo_id"])}</b> · 本地离线<br>'
            f'<span>提交 {html.escape(str(model_info["revision"])[:12])}… · 许可证 {html.escape(model_info["license"])}</span><br>'
            f'<span>设备 {html.escape(str(device_text))} · 图像特征缓存 {cache_text}</span><br>'
            f'<span>模型本进程加载 {status_info["model_load_count"]} 次 · 检测分数与分割质量预测分数分开记录</span></div>',
            unsafe_allow_html=True,
        )
        if status_info.get("fallback_reason"):
            st.caption(str(status_info["fallback_reason"]))
        if latest_run is None:
            st.info("当前图片尚无 DINO 检测运行。请先在左侧「运行当前图片」生成检测框，再使用自动分割；也可直接在画布用点/框独立分割漏检物体。")
        else:
            st.caption(f"当前图最新检测：{latest_run['config_name']} · 最终 {sum(1 for p in latest_run['raw_predictions'] if p.get('included_in_final'))} 个框")
            col_a, col_b = st.columns(2)
            if col_a.button("自动分割当前图", type="primary", key=f"lab_seg_auto_cur_{key}", width="stretch", disabled=not latest_run):
                with st.spinner("SAM 正在按 DINO 检测框生成掩码…"):
                    try:
                        result, new_works = _seg_auto_append(seg_service, state, key)
                    except Exception as exc:
                        st.error(f"自动分割失败：{type(exc).__name__}: {exc}")
                    else:
                        if new_works:
                            last = new_works[-1]
                            set_flash(
                                "success",
                                f"自动分割完成：新增 {len(new_works)} 个掩码（跳过已有 {result['skipped']} 个）。"
                                f"模型推理 {sum(float(s['timing']['total_ms']) for s in result['segments']):.0f} ms；结果尚未保存，请检查后保存。",
                            )
                        else:
                            set_flash("info", f"当前图片的最终检测框均已有自动掩码（跳过 {result['skipped']} 个），未重复生成。")
                        st.rerun()
            if col_b.button("自动分割全部图片", key="lab_seg_auto_all", width="stretch"):
                with st.spinner(f"SAM 正在批量自动分割 {len(service.list_images())} 张图片（图像特征逐张缓存）…"):
                    all_images = service.list_images()
                    total_new = 0
                    total_skip = 0
                    errors: list[str] = []
                    for img in all_images:
                        img_state = _seg_ensure_state(seg_service, img.image_key)
                        try:
                            _result, new_items = _seg_auto_append(seg_service, img_state, img.image_key)
                            total_new += len(new_items)
                            total_skip += int(_result.get("skipped", 0))
                        except ValueError as exc:
                            errors.append(f"{_short_name(img.name)}: {exc}")
                        except Exception as exc:
                            errors.append(f"{_short_name(img.name)}: {type(exc).__name__}: {exc}")
                    message = f"批量自动分割完成：新增 {total_new} 个掩码，跳过已有 {total_skip} 个；结果进入各图工作区，尚未保存，请逐图检查并保存。"
                    if errors:
                        set_flash("warning", message + " 未分割：" + "；".join(errors))
                    else:
                        set_flash("success", message)
                    st.rerun()
            final_preds = [p for p in latest_run["raw_predictions"] if p.get("included_in_final")]
            if final_preds:
                ord_options = [int(p["ordinal"]) for p in final_preds]
                pred_by_ord = {int(p["ordinal"]): p for p in final_preds}
                pred_sel_key = f"lab_seg_single_pred_{key}_{latest_run['run_id']}"
                chosen_ord = st.selectbox(
                    "单个物体分割：选择 DINO 检测框",
                    options=ord_options,
                    key=pred_sel_key,
                    format_func=lambda o: f"#{o + 1} {pred_by_ord[o]['label']} · {pred_by_ord[o]['category']} · 检测 {float(pred_by_ord[o]['confidence']):.3f}",
                )
                if st.button("仅分割所选检测框", key=f"lab_seg_auto_one_{key}", width="stretch"):
                    with st.spinner("SAM 正在分割所选单个检测框…"):
                        try:
                            _result, new_items = _seg_auto_append(
                                seg_service, state, key, run_id=latest_run["run_id"], only_ordinals={int(chosen_ord)}
                            )
                        except Exception as exc:
                            st.error(f"单框分割失败：{type(exc).__name__}: {exc}")
                        else:
                            if new_items:
                                set_flash("success", f"已分割单个检测框 #{int(chosen_ord) + 1}；结果尚未保存。")
                            else:
                                set_flash("info", "所选检测框已有自动掩码，未重复生成；可在画布选中后继续点提示/改框优化。")
                            st.rerun()

    # --------------------------------------------------- 右侧实时裁剪预览
    selected = _seg_selected(state)
    with st.container(border=True):
        st.markdown('<div class="cs-panel-title"><span class="bar"></span>物体裁剪预览 · 原分辨率</div>', unsafe_allow_html=True)
        if selected is None or not selected.get("mask_path"):
            st.markdown('<div class="cs-empty-box">在画布中选择一个带掩码的物体，右侧会实时显示：<br>原始矩形框裁剪 · 扩展 12% 环境裁剪 · 透明背景抠图。</div>', unsafe_allow_html=True)
        else:
            mask_file = seg_service.data_dir / selected["mask_path"]
            if not mask_file.is_file():
                st.error("当前掩码文件缺失，无法生成预览。")
            else:
                try:
                    segment = seg_service.store.get_segmentation(selected["segmentation_id"])
                    if segment is None:
                        raise ValueError("找不到模型分割记录")
                    crop_box = normalize_box(segment.get("detection_box") or segment.get("mask_bbox") or selected.get("bbox"))
                    images_for_crop = cached_live_crop_pngs(
                        str(image.path),
                        int(image.path.stat().st_mtime_ns),
                        str(mask_file),
                        selected.get("raw_mask_sha256") or "",
                        tuple(crop_box),
                        CONTEXT_MARGIN_DEFAULT,
                    )
                except Exception as exc:
                    st.error(f"裁剪预览失败：{type(exc).__name__}: {exc}")
                else:
                    st.markdown(
                        f'<div class="cs-tiny" style="margin-bottom:5px">选中：<b>{html.escape(selected["label"])}</b> · {html.escape(selected["category"])} · '
                        f'原图 {image.width}×{image.height} px · 裁剪基准框 {[round(float(v), 3) for v in crop_box]}</div>',
                        unsafe_allow_html=True,
                    )
                    stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", Path(image.name).stem)[:40]
                    specs = [
                        ("tight", "① 原始检测矩形裁剪", "按原始矩形框直接裁剪；不缩放、不拉伸，保持原始宽高比。", False),
                        ("context", "② 扩展环境裁剪（+12%）", "以原始框为中心四周各扩展 12%；保留少量周围环境与原始宽高比。", False),
                        ("cutout", "③ 透明背景抠图（PNG）", "按当前分割掩码生成 RGBA 透明背景，裁剪到掩码紧致框；空洞保留透明。", True),
                    ]
                    for kind, title, desc, checker in specs:
                        data = images_for_crop[kind]
                        width_px, height_px = int(data["size"][0]), int(data["size"][1])
                        st.markdown(f'<div class="cs-tiny" style="margin-top:7px"><b style="color:#123B6D">{title}</b> · {width_px}×{height_px} px</div>', unsafe_allow_html=True)
                        preview_img = _seg_crop_preview_image(data["png"], checker=checker)
                        st.image(preview_img, width="stretch")
                        st.download_button(
                            f"下载{title.split('（')[0]} PNG",
                            data=data["png"],
                            file_name=f"{stem}_{selected['mask_id'][-6:]}_{kind}.png",
                            mime="image/png",
                            key=f"lab_seg_dl_{selected['mask_id']}_{selected['segmentation_id']}_{kind}",
                            width="stretch",
                        )
                        st.caption(desc + " 预览缩放显示，下载为原分辨率。")
                    st.caption(f"当前分割质量预测分数（IoU 估计）{float(selected.get('predicted_iou') or 0):.3f}；该分数不是人工确认，也不是概率校准值。")

    # --------------------------------------------------- 掩码列表/编辑/保存
    with st.container(border=True):
        dirty = _seg_dirty(state)
        st.markdown(
            f'<div class="cs-panel-title"><span class="bar"></span>分割掩码与人工版本'
            f'<span class="cs-pill {"amber" if dirty else "green"}" style="margin-left:auto;font-weight:600">{"未保存" if dirty else "与已保存一致"}</span></div>',
            unsafe_allow_html=True,
        )
        masks = state.get("masks") or []
        if not masks:
            st.markdown('<div class="cs-empty-box">当前图片还没有分割掩码。<br>可在上方自动分割 DINO 框，或在画布选择「点提示/画框」工具独立分割。</div>', unsafe_allow_html=True)
        for index, item in enumerate(masks, start=1):
            is_sel = item["mask_id"] == state.get("selected_id")
            if item.get("saved"):
                status_mark = "✓" if item.get("confirmed") else "◐"
            else:
                status_mark = "○*"
            quality = f" · Q {float(item['predicted_iou']):.2f}" if item.get("predicted_iou") is not None else ""
            if st.button(
                f"{'●' if is_sel else '○'} {status_mark} {index:02d} {item['label']} · {item['category']}{quality}",
                key=f"lab_seg_pick_{item['mask_id']}",
                type="primary" if is_sel else "secondary",
                width="stretch",
            ):
                state["selected_id"] = item["mask_id"]
                st.rerun()
        st.markdown('<div class="cs-tiny" style="margin-top:4px">✓ 已确认 · ◐ 已保存草稿 · ○* 未保存的新分割/修改</div>', unsafe_allow_html=True)

        if selected is not None:
            st.markdown('<div class="cs-panel-title" style="font-size:13px;margin-top:11px"><span class="bar"></span>选中掩码</div>', unsafe_allow_html=True)
            det_score = selected.get("detection_confidence")
            det_text = "无（交互式独立分割）" if det_score is None else f"{float(det_score):.3f}（DINO 检测置信度）"
            q_score = selected.get("predicted_iou")
            q_text = "—" if q_score is None else f"{float(q_score):.3f}（SAM 质量预测分数）"
            st.markdown(
                f'<div class="cs-model-card" style="margin-bottom:6px">'
                f'<span>检测置信度：{html.escape(det_text)}</span><br>'
                f'<span>分割质量预测：{html.escape(q_text)}</span><br>'
                f'<span>人工确认：{"是" if selected.get("confirmed") else "否"} · 来源 {html.escape(str(selected.get("source") or ""))}</span><br>'
                f'<span>正向点 {len(selected.get("positive_points") or [])} · 排除点 {len(selected.get("negative_points") or [])} · 掩码面积 {int(selected.get("mask_area_px") or 0):,} px</span></div>',
                unsafe_allow_html=True,
            )
            cat_options = list(label_map.keys())
            if selected["category"] not in cat_options:
                cat_options.append(selected["category"])
            form_key = f"lab_seg_edit_form_{selected['mask_id']}_{selected['segmentation_id']}"
            with st.form(key=form_key, clear_on_submit=False):
                cat_index = cat_options.index(selected["category"])
                new_category = st.selectbox(
                    "类别（中文名称优先，自动匹配英文代码）",
                    options=cat_options,
                    index=cat_index,
                    format_func=lambda c: f"{label_map.get(c, selected.get('label') if c == selected['category'] else c)}（{c}）",
                    key=f"lab_seg_edit_cat_{selected['mask_id']}_{selected['segmentation_id']}",
                )
                new_label = st.text_input(
                    "中文名称",
                    value=selected["label"],
                    key=f"lab_seg_edit_label_{selected['mask_id']}_{selected['segmentation_id']}",
                )
                submitted = st.form_submit_button("应用类别 / 名称", width="stretch")
                if submitted:
                    candidate_label = str(new_label).strip()
                    if new_category != selected["category"] and candidate_label == selected["label"]:
                        candidate_label = label_map.get(new_category, candidate_label)
                    if not candidate_label:
                        st.error("中文名称不能为空。")
                    elif new_category == selected["category"] and candidate_label == selected["label"]:
                        st.info("类别与名称没有变化。")
                    else:
                        _seg_push_undo(state)
                        selected["category"] = new_category
                        selected["label"] = candidate_label
                        selected["confirmed"] = False
                        selected["status"] = "draft"
                        selected["saved"] = False
                        selected["human_edited"] = True
                        set_flash("success", f"已更新掩码类别/名称：{candidate_label}（{new_category}）；需保存并重新确认。")
                        st.rerun()
            if selected.get("confirmed"):
                if st.button(
                    "取消人工确认（恢复为草稿）",
                    key=f"lab_seg_unconfirm_{selected['mask_id']}_{selected['segmentation_id']}",
                    width="stretch",
                    help="人工确认状态独立于检测置信度与 SAM 质量预测分数；取消后需保存生效。",
                ):
                    _seg_push_undo(state)
                    selected["confirmed"] = False
                    selected["status"] = "draft"
                    selected["saved"] = False
                    set_flash("info", "已取消人工确认（工作区草稿）；点击「保存分割结果」后生效。")
                    st.rerun()
            else:
                if st.button(
                    "人工确认此掩码（独立于检测分数与质量预测）",
                    key=f"lab_seg_confirm_{selected['mask_id']}_{selected['segmentation_id']}",
                    width="stretch",
                    help="确认后点击「保存分割结果」会追加一条已确认人工版本；任何再次修改都会自动取消确认并要求重新确认。",
                ):
                    _seg_push_undo(state)
                    selected["confirmed"] = True
                    selected["status"] = "confirmed"
                    selected["saved"] = False
                    set_flash("info", "已标记为人工确认（工作区）；点击「保存分割结果」后生效。")
                    st.rerun()
            c_undo, c_reset, c_reseg, c_del = st.columns(4)
            if c_undo.button("撤销", key=f"lab_seg_undo_{key}", width="stretch", disabled=not (state.get("undo") or []), help="撤销工作区上一步（Ctrl+Z）；原始模型掩码不删除"):
                if _seg_undo_state(state):
                    set_flash("info", "已撤销上一步分割操作。")
                st.rerun()
            if c_reset.button("重置", key=f"lab_seg_reset_{selected['mask_id']}_{selected['segmentation_id']}", width="stretch", help="恢复该物体的初始自动掩码并清除交互提示；若为独立新建则移除该工作掩码"):
                _seg_push_undo(state)
                auto_id = selected.get("auto_segmentation_id")
                auto_seg = seg_service.store.get_segmentation(auto_id) if auto_id else None
                if auto_seg is not None:
                    restored = seg_service.work_from_segment(auto_seg, mask_id=selected["mask_id"], confirmed=False, auto_segmentation_id=auto_id)
                    restored["saved"] = False
                    state["masks"] = [restored if m["mask_id"] == selected["mask_id"] else m for m in state["masks"]]
                    state["selected_id"] = selected["mask_id"]
                    set_flash("info", "已重置为初始自动掩码（交互提示已清除）；需保存后生效。")
                else:
                    remaining = [m for m in state["masks"] if m["mask_id"] != selected["mask_id"]]
                    state["masks"] = remaining
                    state["selected_id"] = remaining[0]["mask_id"] if remaining else None
                    set_flash("info", "已移除该独立交互掩码（可撤销）；原始模型推理记录仍保留在实验库。")
                st.rerun()
            prompt_available = bool(selected.get("box_prompt") is not None or selected.get("positive_points") or selected.get("negative_points"))
            if c_reseg.button("重新分割", key=f"lab_seg_reseg_{selected['mask_id']}_{selected['segmentation_id']}", width="stretch", disabled=not prompt_available, help="用当前提示点/框重新运行 SAM（图像特征命中缓存时不重复编码）"):
                try:
                    segment = seg_service.segment_interactive(
                        key,
                        category=selected["category"],
                        label=selected["label"],
                        positive_points=selected.get("positive_points") or [],
                        negative_points=selected.get("negative_points") or [],
                        box_prompt=selected.get("box_prompt"),
                        detection_meta=_seg_detection_meta(selected, image),
                    )
                except Exception as exc:
                    st.error(f"重新分割失败：{type(exc).__name__}: {exc}")
                else:
                    _seg_push_undo(state)
                    _seg_update_work_from_segment(selected, segment)
                    set_flash("success", f"已按当前提示重新分割；缓存命中：{'是' if segment['timing']['cached_embedding'] else '否'}，掩码预测质量 {float(segment.get('predicted_iou') or 0):.3f}；尚未保存。")
                    st.rerun()
            if c_del.button("删除", key=f"lab_seg_delete_{selected['mask_id']}", width="stretch", help="从工作区移除；保存后追加停用版本，不删除模型原始掩码与历史"):
                _seg_push_undo(state)
                index = next((i for i, item in enumerate(state["masks"]) if item["mask_id"] == selected["mask_id"]), 0)
                remaining = [m for m in state["masks"] if m["mask_id"] != selected["mask_id"]]
                state["masks"] = remaining
                state["selected_id"] = remaining[min(index, len(remaining) - 1)]["mask_id"] if remaining else None
                set_flash("info", "已从工作区移除该掩码；点击保存后生效（可撤销），原始模型掩码仍保留。")
                st.rerun()

        st.markdown('<div class="cs-panel-title" style="font-size:13px;margin-top:11px"><span class="bar"></span>新建独立物体 / 漏检分割</div>', unsafe_allow_html=True)
        new_cat_key = f"lab_seg_new_cat_{key}"
        new_cat_options = list(label_map.keys())
        if new_cat_key in st.session_state and st.session_state.get(new_cat_key) not in new_cat_options:
            st.session_state.pop(new_cat_key, None)
        default_cat = "glasses" if "glasses" in new_cat_options else new_cat_options[0]
        new_cat_current = st.session_state.get(new_cat_key, default_cat)
        if new_cat_current not in new_cat_options:
            new_cat_current = default_cat
        new_cat = st.selectbox(
            "新物体类别",
            options=new_cat_options,
            index=new_cat_options.index(new_cat_current),
            format_func=lambda c: f"{label_map.get(c, c)}（{c}）",
            key=new_cat_key,
        )
        st.caption("在画布切到「点提示」左键点击/「画框」拖拽前，可先点下面按钮清除当前选中；新掩码使用此处类别。")
        if st.button("新建独立物体（清除当前选择）", key=f"lab_seg_new_object_{key}", width="stretch"):
            state["selected_id"] = None
            set_flash("info", f"已清除选择。在画布选择「点提示」左键点击物体或「画框」拖拽矩形，将以「{label_map.get(new_cat, new_cat)}」类别独立分割；反向提示可继续用右键添加排除点。")
            st.rerun()

        st.markdown('<div class="cs-panel-title" style="font-size:13px;margin-top:11px"><span class="bar"></span>保存 / 重载 / 导出</div>', unsafe_allow_html=True)
        note = st.text_input(
            "保存说明（可选）",
            key=f"lab_seg_note_{key}",
            placeholder="例如：补充排除点去掉桌面；调整类别为耳机盒",
        )
        save_disabled = not _seg_dirty(state)
        if st.button("保存分割结果（按各掩码确认状态）", type="primary", key=f"lab_seg_save_{key}", width="stretch", disabled=save_disabled):
            try:
                saved_result = seg_service.save_mask_work(key, state["masks"], note=note)
            except Exception as exc:
                st.error(f"保存分割结果失败：{type(exc).__name__}: {exc}")
            else:
                _seg_reload_state(seg_service, state, key, keep_selected=True)
                set_flash(
                    "success",
                    f"分割结果已保存：追加/更新 {saved_result['saved']} 个掩码版本，停用 {saved_result['deactivated']} 个，未变更 {saved_result['skipped']} 个。"
                    "原始 SAM 掩码与旧版本保留；草稿不计为人工确认。",
                )
                st.rerun()
        if st.button("重新加载已保存分割（丢弃未保存修改）", key=f"lab_seg_reload_{key}", width="stretch", disabled=not _seg_dirty(state)):
            _seg_reload_state(seg_service, state, key, keep_selected=True)
            set_flash("info", "已从实验库重新加载该图片最新 active 掩码版本；未保存修改已丢弃。")
            st.rerun()
        st.caption("保存为追加式：原始模型掩码（masks/model）不变；每次保存生成人工版本/确认副本（masks/human）与三类原分辨率裁剪（crops/），修改历史见「标注历史」页。")

        scope_key = f"lab_seg_export_scope_{key}"
        scope = st.radio("导出范围", ["当前图片", "全部图片"], horizontal=True, key=scope_key, label_visibility="collapsed")
        zip_scope = key if scope == "当前图片" else None
        saved_for_zip = seg_service.store.latest_mask_revisions(zip_scope, active_only=True)
        saved_count = len(saved_for_zip)
        if saved_count:
            export_key = f"lab_seg_zip_{key}_{'cur' if zip_scope else 'all'}"
            export_token = tuple((rev["revision_id"], rev["revision_number"]) for rev in saved_for_zip)
            stored_export = st.session_state.get(export_key)
            if stored_export and stored_export.get("token") != export_token:
                st.session_state.pop(export_key, None)
                stored_export = None
            if st.button(
                f"生成批量导出包（{saved_count} 个已保存对象）",
                key=f"lab_seg_zipgen_{key}_{'cur' if zip_scope else 'all'}",
                width="stretch",
                help="按需生成 ZIP，包含原始模型掩码、人工版本掩码、三类原分辨率裁剪与 manifest.json；同一版本不重复生成。",
            ):
                with st.spinner("正在打包已保存的掩码、裁剪与清单（原分辨率，可能需要片刻）…"):
                    try:
                        zip_bytes, zip_count = seg_service.build_export_zip(zip_scope)
                    except Exception as exc:
                        st.error(f"导出包生成失败：{type(exc).__name__}: {exc}")
                    else:
                        st.session_state[export_key] = {"token": export_token, "data": zip_bytes, "count": zip_count}
                        st.rerun()
            if stored_export and stored_export.get("token") == export_token:
                st.download_button(
                    f"下载裁剪与掩码 ZIP（{stored_export['count']} 个对象，{len(stored_export['data']) / (1024 ** 2):.1f} MiB）",
                    data=stored_export["data"],
                    file_name=f"chronospace_task004_{'current' if zip_scope else 'all'}_crops_masks.zip",
                    mime="application/zip",
                    key=f"lab_seg_export_zip_{key}_{'cur' if zip_scope else 'all'}",
                    width="stretch",
                )
                st.caption("ZIP 含每个已保存对象的原始模型掩码、人工版本掩码、三类裁剪 PNG 与 manifest.json；不含原始照片。")
            else:
                st.caption("点击「生成批量导出包」后，下方会出现下载按钮；按需打包，避免每次调整都重建大文件。")
        else:
            st.caption("当前范围尚无已保存的 active 分割掩码可批量导出（未保存工作掩码请先保存）。")


# ============================================================================
# 实验对比与分析
# ============================================================================
def _fmt_metric(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_analysis(service: LabService) -> None:
    comparisons = service.config_comparisons()
    all_runs = service.list_all_runs()
    images = service.list_images()
    latest_annotations = service.store.latest_annotations_by_image()
    confirmed_images = sum(
        1
        for image in images
        if not image.is_demo
        and (ann := latest_annotations.get(image.image_key)) is not None
        and ann["status"] == "confirmed"
        and ann["image_sha256"] == image.sha256
    )
    evaluated_configs = [c for c in comparisons if c["status"] == "evaluated" and c["evaluated_images"] > 0]
    real_n = sum(1 for image in images if not image.is_demo)
    demo_n = len(images) - real_n
    st.markdown(
        f'<div class="cs-section">实验分析 · 人工确认标注上的真实评测</div>'
        f'<div class="cs-tiny" style="margin-bottom:8px">匹配规则：同类别、IoU ≥ 0.5、一对一贪心匹配。仅使用被明确保存为「已确认」且非演示的真实人工标注；'
        f'未确认草稿、演示图片、与当前图片 SHA-256 不一致的运行均不计入。指标期间没有任何模型训练。</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""<div class="cs-stat-grid">
        <div class="cs-stat"><div class="num">{real_n}</div><div class="lbl">真实照片（数据集）</div></div>
        <div class="cs-stat"><div class="num">{confirmed_images}</div><div class="lbl">已确认人工标注照片</div></div>
        <div class="cs-stat"><div class="num">{len(comparisons)}</div><div class="lbl">已运行配置（词表/阈值/NMS）</div></div>
        <div class="cs-stat"><div class="num">{len(all_runs)}</div><div class="lbl">原始推理运行记录</div></div>
        <div class="cs-stat"><div class="num">{len(evaluated_configs)}</div><div class="lbl">可计算指标的配置</div></div>
        </div>""",
        unsafe_allow_html=True,
    )
    if not comparisons:
        st.info("还没有任何推理运行记录。请在「标注工作台」左侧选择词表和参数，点击「运行全部图片」；原始预测会保留在这里用于对比。")
        return
    if evaluated_configs:
        st.success(f"已有 {confirmed_images} 张真实照片被人工确认，可对 {len(evaluated_configs)} 个配置计算 Precision / Recall / F1；所有数值来自真实匹配结果。")
    else:
        st.info("当前没有可用的已人工确认真实标注，因此本页不生成 Precision / Recall / F1（显示为“—”）。请先在标注工作台完成标注并点击「保存并确认为人工标注」；未确认前，下方只展示真实原始运行记录与检出计数（不是准确率）。")
    if demo_n:
        st.caption(f"数据集中有 {demo_n} 张演示图片，已从真实指标中排除。")

    st.markdown('<div class="cs-section" style="font-size:15px">配置对比</div>', unsafe_allow_html=True)
    display_rows = []
    for c in comparisons:
        nms_text = f"{c['nms_iou_threshold']:.2f}" if c.get("nms_enabled") else "关闭"
        display_rows.append(
            {
                "配置": c["config_name"],
                "词表": c["vocabulary_name"],
                "类别数": c["vocab_size"],
                "box": c["box_threshold"],
                "text": c["text_threshold"],
                "NMS": nms_text,
                "运行图片": c["runs_for_current_images"],
                "参与评测图片": c["evaluated_images"],
                "Precision": _fmt_metric(c.get("precision")),
                "Recall": _fmt_metric(c.get("recall")),
                "F1": _fmt_metric(c.get("f1")),
                "TP / FP / FN": f"{_fmt_metric(c.get('tp'))} / {_fmt_metric(c.get('fp'))} / {_fmt_metric(c.get('fn'))}",
                "平均推理 ms": _fmt_metric(c.get("mean_inference_ms"), 1),
                "最大峰值显存 MiB": _fmt_metric(c.get("max_peak_allocated_mib"), 1),
                "状态": "已评测" if c["status"] == "evaluated" else "待人工确认真值",
            }
        )
    st.dataframe(pd.DataFrame(display_rows), hide_index=True, width="stretch")
    dl1, dl2, dl3 = st.columns(3)
    dl1.download_button(
        "导出配置对比 CSV",
        data=("\ufeff" + comparison_to_csv(comparisons)).encode("utf-8"),
        file_name="vision_lab_config_comparison.csv",
        mime="text/csv",
        width="stretch",
        key="lab_download_comparison",
        help="包含所有已运行配置；未确认的指标单元格为空，不会填充任何估算值。",
    )
    dl2.download_button(
        "导出各类别误检/漏检 CSV",
        data=("\ufeff" + per_class_to_csv(comparisons)).encode("utf-8"),
        file_name="vision_lab_per_class_metrics.csv",
        mime="text/csv",
        width="stretch",
        key="lab_download_per_class",
        disabled=not evaluated_configs,
        help="仅在至少有一张已人工确认的真实标注时可用。",
    )
    dl3.download_button(
        "导出原始运行记录 CSV",
        data=("\ufeff" + raw_runs_to_csv(all_runs)).encode("utf-8"),
        file_name="vision_lab_raw_runs.csv",
        mime="text/csv",
        width="stretch",
        key="lab_download_raw_runs",
        help="只读原始预测运行记录与耗时/显存，不是准确率指标。",
    )

    config_ids = [c["config_id"] for c in comparisons]
    config_by_id = {c["config_id"]: c for c in comparisons}
    chosen_id = st.selectbox(
        "选择配置查看明细",
        options=config_ids,
        format_func=lambda cid: config_by_id[cid]["config_name"],
        key="lab_analysis_config",
    )
    chosen = config_by_id[chosen_id]
    col_a, col_b = st.columns([1.15, 1.0])
    with col_a:
        st.markdown('<div class="cs-section" style="font-size:15px">各类别误检与漏检</div>', unsafe_allow_html=True)
        if chosen["status"] == "evaluated" and chosen.get("per_class"):
            per_class_rows = [
                {
                    "类别": item["label"],
                    "category": item["category"],
                    "TP": item["tp"],
                    "FP（误检）": item["fp"],
                    "FN（漏检）": item["fn"],
                    "Precision": _fmt_metric(item.get("precision")),
                    "Recall": _fmt_metric(item.get("recall")),
                    "F1": _fmt_metric(item.get("f1")),
                }
                for item in chosen["per_class"]
            ]
            st.dataframe(pd.DataFrame(per_class_rows), hide_index=True, width="stretch")
        else:
            st.info("该配置暂无已人工确认的真实标注参与评测，不能生成各类别 TP/FP/FN 与 P/R/F1。")
    with col_b:
        st.markdown('<div class="cs-section" style="font-size:15px">原始检出计数（未经人工核对）</div>', unsafe_allow_html=True)
        count_rows = [
            {"类别": item["label"], "category": item["category"], "最终候选检出次数": item["count"]}
            for item in chosen["raw_detection_counts"]
        ]
        st.dataframe(pd.DataFrame(count_rows), hide_index=True, width="stretch", height=350)
        st.caption(f"统计范围：当前图片集合中该配置最近一次运行的最终保留框（NMS 后）；共 {chosen['runs_for_current_images']} 张已运行图片。这里只是原始计数，不是 TP/FP 或准确率。")
    if chosen["status"] == "evaluated" and chosen.get("per_image"):
        st.markdown('<div class="cs-section" style="font-size:15px">逐图评测与耗时/显存</div>', unsafe_allow_html=True)
        per_image_rows = [
            {
                "图片": _short_name(str(item.get("image_key", ""))),
                "标注版本": f"r{item.get('annotation_revision', '—')}",
                "运行 ID": item.get("run_id", ""),
                "预测数": item.get("predictions_count"),
                "真值数": item.get("ground_truths_count"),
                "TP": item.get("tp"),
                "FP": item.get("fp"),
                "FN": item.get("fn"),
                "Precision": _fmt_metric(item.get("precision")),
                "Recall": _fmt_metric(item.get("recall")),
                "F1": _fmt_metric(item.get("f1")),
                "推理 ms": _fmt_metric(item.get("inference_ms"), 1),
                "峰值显存 MiB": _fmt_metric(item.get("peak_allocated_mib"), 1),
            }
            for item in chosen["per_image"]
        ]
        st.dataframe(pd.DataFrame(per_image_rows), hide_index=True, width="stretch")
    st.caption(
        f"排除统计：未确认真实照片 {chosen['excluded_unconfirmed_images']} · 演示图片 {chosen['excluded_demo_images']} · "
        f"已确认但该配置缺少运行 {chosen['missing_runs_for_confirmed']} · 与当前图片不一致的过期运行 {chosen['stale_runs_excluded']}。"
    )

    with st.expander(f"全部原始运行记录（{len(all_runs)} 条，只读）", expanded=False):
        if all_runs:
            run_rows = []
            for run in all_runs:
                diag = run["diagnostics"]
                run_rows.append(
                    {
                        "时间": _human_time(run["created_at"]),
                        "图片": _short_name(Path(run["image_key"]).name),
                        "数据性质": "演示 DEMO" if run["is_demo"] else "真实照片",
                        "配置": run["config_name"],
                        "原始候选": diag.get("mapped_candidate_count"),
                        "NMS 抑制": diag.get("nms_suppressed_count"),
                        "最终检出": diag.get("final_detection_count"),
                        "推理 ms": _fmt_metric(run["timing"].get("inference_ms"), 1),
                        "峰值显存 MiB": _fmt_metric(run["memory"].get("peak_allocated_mib"), 1),
                        "run_id": run["run_id"],
                    }
                )
            st.dataframe(pd.DataFrame(run_rows), hide_index=True, width="stretch")
        else:
            st.caption("暂无运行记录。")


# ============================================================================
# 标注历史
# ============================================================================
def render_history(service: LabService) -> None:
    images = service.list_images()
    revisions = service.annotation_revisions()
    history = service.annotation_history()
    st.markdown('<div class="cs-section">标注版本与人工修改历史</div>', unsafe_allow_html=True)
    st.markdown('<div class="cs-tiny" style="margin-bottom:8px">每次保存都追加新版本；旧版本、原始模型预测与历史记录不可覆盖或删除。点击标注工作台的「重新加载已保存标注」会载入该图片最新版本。</div>', unsafe_allow_html=True)
    if not revisions:
        st.info("尚未保存任何人工标注版本。草稿保存后也会出现在这里，但只有已确认的真实标注参与指标。")
    else:
        revision_rows = [
            {
                "图片": _short_name(Path(rev["image_key"]).name),
                "版本": f"r{rev['revision_number']}",
                "状态": "已确认" if rev["status"] == "confirmed" else "草稿",
                "保存时间": _human_time(rev["created_at"]),
                "框数": len(rev["snapshot"]),
                "修改记录数": rev.get("change_count", 0),
                "来源运行": rev.get("source_run_id") or "—",
                "保存说明": rev.get("note") or "",
            }
            for rev in revisions
        ]
        st.dataframe(pd.DataFrame(revision_rows), hide_index=True, width="stretch")
        st.markdown('<div class="cs-section" style="font-size:15px">标注操作级历史</div>', unsafe_allow_html=True)
        history_rows = [
            {
                "图片": _short_name(Path(ev["image_key"]).name),
                "版本": f"r{ev['revision_number']}",
                "时间": _human_time(ev["created_at"]),
                "操作": _describe_history(ev),
                "备注": ev.get("note") or "",
            }
            for ev in history
        ]
        st.dataframe(pd.DataFrame(history_rows), hide_index=True, width="stretch")

    st.markdown('<div class="cs-section">实例分割掩码版本与修改历史</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="cs-tiny" style="margin-bottom:8px">Task 004：每次保存按各掩码的确认状态追加版本。'
        '「原始 SAM 掩码」位于 masks/model/，只增不改；人工确认/修正副本位于 masks/human/；历史版本与停用记录不可更新或删除。</div>',
        unsafe_allow_html=True,
    )
    mask_revisions = service.store.list_mask_revisions()
    mask_history = service.store.list_mask_history()
    mask_action_names = {
        "create_mask_revision": "保存新掩码草稿",
        "save_mask_revision": "保存掩码版本",
        "confirm_mask": "保存并人工确认掩码",
        "unconfirm_mask": "取消人工确认",
        "refine_mask": "交互式重新分割并保存",
        "update_mask_class": "修改掩码类别/名称",
        "update_mask_revision": "更新掩码版本",
        "deactivate_mask": "停用/移除掩码",
    }
    if not mask_revisions:
        st.info("尚未保存任何分割掩码版本。自动/交互分割产生的原始 SAM 掩码已记录在实验库；点击「保存分割结果」后会在这里出现版本与三类裁剪记录。")
    else:
        seg_rows = []
        for rev in mask_revisions:
            seg = service.store.get_segmentation(rev["segmentation_id"])
            crops = rev.get("crops") or {}
            seg_rows.append(
                {
                    "图片": _short_name(Path(rev["image_key"]).name),
                    "掩码 ID": rev["mask_id"],
                    "版本": f"r{rev['revision_number']}",
                    "状态": "已移除" if not rev["active"] else ("已人工确认" if rev["status"] == "confirmed" else "草稿"),
                    "当前生效": "是" if rev["active"] else "否",
                    "类别": f"{rev['label']} · {rev['category']}",
                    "来源": (seg or {}).get("source") or "—",
                    "人工修改": "是" if rev["human_edited"] else "否",
                    "质量预测 IoU": None if not seg or seg.get("predicted_iou") is None else round(float(seg["predicted_iou"]), 3),
                    "分割 ID": rev["segmentation_id"][:12],
                    "保存时间": _human_time(rev["created_at"]),
                    "裁剪记录": "三类裁剪 PNG" if crops.get("files") else "—",
                    "保存说明": rev.get("note") or "",
                }
            )
        st.dataframe(pd.DataFrame(seg_rows), hide_index=True, width="stretch")
        mask_history_rows = [
            {
                "图片": _short_name(Path(ev["image_key"]).name),
                "时间": _human_time(ev["created_at"]),
                "操作": mask_action_names.get(str(ev["action"]), str(ev["action"])),
                "掩码 ID": ev.get("mask_id") or "—",
                "版本": f"r{ev['revision_number']}" if ev.get("revision_number") is not None else "—",
                "备注": ev.get("note") or "",
            }
            for ev in mask_history
        ]
        if mask_history_rows:
            st.markdown('<div class="cs-section" style="font-size:15px">分割操作级历史</div>', unsafe_allow_html=True)
            st.dataframe(pd.DataFrame(mask_history_rows), hide_index=True, width="stretch")
    st.caption("实验库文件位于 experiments/vision_lab/lab.sqlite（与主应用数据库完全分离，已忽略，不提交 Git）；分割模型原始推理、人工版本与掩码/裁剪文件分别保存。")


# ============================================================================
# 主入口
# ============================================================================
def main() -> None:
    inject_css()
    render_flash()
    service = get_service()
    images = service.list_images()
    if not images:
        st.markdown(
            '<div class="cs-lab-header"><div class="cs-brand"><div class="cs-logo">◈</div><div>'
            '<div class="cs-kicker">CHRONOSPACE · VISION LAB</div><div class="cs-title">视觉识别实验台</div></div></div></div>',
            unsafe_allow_html=True,
        )
        st.error(
            "数据集目录中没有图片。请将真实照片放入 experiments/datasets/desktop/（或通过 CHRONOSPACE_LAB_DATASET_DIR 指定目录），再刷新本页。"
        )
        st.stop()
    image_keys = [image.image_key for image in images]
    if st.session_state.get("lab_selected_image") not in image_keys:
        st.session_state["lab_selected_image"] = image_keys[0]
    st.session_state.setdefault("lab_works", {})
    st.session_state.setdefault("lab_vocab_versions", {})
    st.session_state.setdefault("lab_vocab_id", "original")
    st.session_state.setdefault("lab_mask_works", {})
    selected_key = st.session_state["lab_selected_image"]

    real_n = sum(1 for image in images if not image.is_demo)
    st.markdown(
        f"""<div class="cs-lab-header">
        <div class="cs-brand"><div class="cs-logo">◈</div><div>
        <div class="cs-kicker">CHRONOSPACE · VISION LAB</div>
        <div class="cs-title">视觉识别实验台</div>
        <div class="cs-subtitle">Grounding DINO Tiny 本地检测 · SAM 2.1 Tiny 实例分割与智能裁剪 · 可追溯实验</div>
        </div></div>
        <div class="cs-header-pills">
        <span class="cs-hpill light">TASK 004</span>
        <span class="cs-hpill">独立实验 · 不写主库</span>
        <span class="cs-hpill">GPU 优先 / CPU 备用</span>
        <span class="cs-hpill">离线推理 · 不上传照片</span>
        </div></div>
        <div class="cs-meta-line"><span class="cs-pill blue">数据集 · experiments/datasets/desktop</span>
        <span class="cs-pill">真实照片 {real_n} 张</span><span class="cs-pill">实验库 · experiments/vision_lab</span>
        <span class="cs-pill blue">DINO + SAM 2.1</span>
        <span class="cs-pill gray">原始预测只追加 · 人工标注与掩码分版本</span></div>""",
        unsafe_allow_html=True,
    )
    tab_work, tab_eval, tab_history = st.tabs(["标注工作台", "实验对比与分析", "标注历史"])
    with tab_work:
        mode = st.radio(
            "工作模式",
            options=["检测标注", "实例分割与裁剪"],
            horizontal=True,
            key="lab_work_mode",
            label_visibility="collapsed",
            help="检测标注模式用于修正 DINO 框；实例分割模式增加 SAM 掩码、智能抠图与物体裁剪。",
        )
        if mode == "实例分割与裁剪":
            left, center, right = st.columns([1.12, 2.55, 1.52], gap="medium")
            with left:
                _working_spec, entries, _params = render_left(service, images, selected_key)
            seg_service = get_segmenter()
            with center:
                image = service.get_image(selected_key)
                mask_state = _seg_ensure_state(seg_service, selected_key)
                render_seg_center(service, seg_service, image, mask_state, entries)
            with right:
                image = service.get_image(selected_key)
                mask_state = _seg_ensure_state(seg_service, selected_key)
                render_seg_right(service, seg_service, image, mask_state, entries)
        else:
            left, center, right = st.columns([1.25, 2.55, 1.20], gap="medium")
            with left:
                working_spec, entries, _params = render_left(service, images, selected_key)
            with center:
                image = service.get_image(selected_key)
                work = ensure_work(service, selected_key)
                render_center(service, image, work, entries)
            with right:
                image = service.get_image(selected_key)
                work = ensure_work(service, selected_key)
                render_right(service, image, work, entries, working_spec)
    with tab_eval:
        render_analysis(service)
    with tab_history:
        render_history(service)


if __name__ == "__main__":
    main()
