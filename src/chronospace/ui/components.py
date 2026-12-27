"""界面公共组件、样式与只读展示辅助函数。"""
from __future__ import annotations

import html
import json
from collections.abc import Sequence
from uuid import UUID

import streamlit as st
import streamlit.components.v1 as streamlit_components
from PIL import Image

from chronospace.config.settings import Settings
from chronospace.domain.enums import (
    ChangeEventType,
    MatchingMethod,
    MatchingStatus,
    ObservationSource,
    ViewType,
)
from chronospace.domain.event import ChangeEvent
from chronospace.domain.evidence import Evidence
from chronospace.domain.observation import Observation
from chronospace.errors import ChronoSpaceError
from chronospace.perception.schema import DetectedObject
from chronospace.utils.image_utils import (
    BoxAnnotation,
    load_image,
    render_annotations,
)
from chronospace.utils.time import format_local

PAGE_NAMES: tuple[str, ...] = (
    "工作台",
    "场景采集",
    "历史时间线",
    "版本对比",
    "物体检索",
    "实验中心",
)

EVENT_META: dict[ChangeEventType, dict[str, str]] = {
    ChangeEventType.FIRST_OBSERVED: {
        "label": "首次观测",
        "css": "first",
        "color": "#1D4ED8",
    },
    ChangeEventType.MOVED: {"label": "位置变化", "css": "moved", "color": "#B45309"},
    ChangeEventType.UNCHANGED: {
        "label": "未见明显变化",
        "css": "unchanged",
        "color": "#0F766E",
    },
    ChangeEventType.NOT_OBSERVED: {
        "label": "本次未观测",
        "css": "not-observed",
        "color": "#64748B",
    },
    ChangeEventType.REAPPEARED: {
        "label": "再次观测",
        "css": "reappeared",
        "color": "#6D28D9",
    },
    ChangeEventType.UNCERTAIN: {
        "label": "状态不确定",
        "css": "uncertain",
        "color": "#B91C1C",
    },
}

STATUS_LABELS: dict[MatchingStatus, str] = {
    MatchingStatus.PENDING: "待匹配",
    MatchingStatus.MATCHED: "基线规则匹配",
    MatchingStatus.NEW_ENTITY: "规则新建身份",
    MatchingStatus.AMBIGUOUS: "身份歧义（未绑定）",
    MatchingStatus.UNMATCHED: "未匹配",
    MatchingStatus.DEFERRED: "暂缓关联",
    MatchingStatus.MANUAL_CONFIRMED: "人工确认关联",
}

SOURCE_LABELS: dict[ObservationSource, str] = {
    ObservationSource.MANUAL: "人工录入",
    ObservationSource.JSON_IMPORT: "JSON 导入",
    ObservationSource.DEMO: "合成演示数据",
    ObservationSource.DETECTOR: "检测器",
}

METHOD_LABELS: dict[MatchingMethod, str] = {
    MatchingMethod.NONE: "无算法关联",
    MatchingMethod.BASELINE_RULE: "基线唯一规则",
    MatchingMethod.BASELINE_NEW_ENTITY: "基线新建身份",
    MatchingMethod.MANUAL: "人工判断",
}

ROLE_LABELS: dict[str, str] = {
    "previous": "历史版本观测",
    "current": "本次版本观测",
    "last_observed": "更早的最近一次观测",
}

ROLE_COLORS: dict[str, str] = {
    "previous": "#64748B",
    "current": "#1D4ED8",
    "last_observed": "#0F766E",
}

VIEW_LABELS: dict[ViewType, str] = {
    ViewType.FIXED: "固定机位",
    ViewType.FREE: "自由视角",
}

ASSOCIATION_ACTION_LABELS: dict[str, str] = {
    "keep": "保持当前关联",
    "bind_existing": "关联 / 改绑到已有实体",
    "create_new": "创建新实体并关联",
    "defer": "暂缓关联",
}


def esc(value: object) -> str:
    """转义写入 HTML 的用户数据，避免名称/描述被解释为标签。"""

    return html.escape(str(value), quote=True)


def short_entity_id(entity_id: UUID | str) -> str:
    """人类可读的实体短编号；完整 UUID 仍在界面与数据库中保留。"""

    return f"E-{str(entity_id).split('-')[0].upper()}"


def short_observation_id(observation_id: UUID | str) -> str:
    return f"O-{str(observation_id).split('-')[0].upper()}"


def fmt_time(value: object, settings: Settings, fmt: str = "%Y-%m-%d %H:%M:%S") -> str:
    """按配置时区格式化时间。"""

    if value is None:
        return "—"
    try:
        return format_local(value, settings.display_timezone, fmt)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return "时间无效"


def view_label(view_type: ViewType | str) -> str:
    try:
        return VIEW_LABELS[ViewType(view_type)]
    except ValueError:
        return str(view_type)


def event_label(event_type: ChangeEventType | str) -> str:
    try:
        return EVENT_META[ChangeEventType(event_type)]["label"]
    except (ValueError, KeyError):
        return str(event_type)


def event_color(event_type: ChangeEventType | str) -> str:
    try:
        return EVENT_META[ChangeEventType(event_type)]["color"]
    except (ValueError, KeyError):
        return "#64748B"


def badge(event_type: ChangeEventType | str, label: str | None = None) -> str:
    """返回事件类型徽标的 HTML。"""

    try:
        meta = EVENT_META[ChangeEventType(event_type)]
        css = meta["css"]
        text = label or meta["label"]
    except (ValueError, KeyError):
        css = "not-observed"
        text = label or str(event_type)
    return f'<span class="cs-badge cs-badge--{css}">{esc(text)}</span>'


def status_badge(status: MatchingStatus | str) -> str:
    try:
        key = MatchingStatus(status)
    except ValueError:
        return f'<span class="cs-badge cs-badge--neutral">{esc(status)}</span>'
    css_map = {
        MatchingStatus.MATCHED: "first",
        MatchingStatus.NEW_ENTITY: "unchanged",
        MatchingStatus.AMBIGUOUS: "uncertain",
        MatchingStatus.DEFERRED: "not-observed",
        MatchingStatus.MANUAL_CONFIRMED: "reappeared",
        MatchingStatus.UNMATCHED: "not-observed",
        MatchingStatus.PENDING: "not-observed",
    }
    return f'<span class="cs-badge cs-badge--{css_map.get(key, "neutral")}">{esc(STATUS_LABELS.get(key, str(key)))}</span>'


def push_flash(kind: str, message: str) -> None:
    """暂存一次性消息，供 ``st.rerun`` 之后展示。"""

    st.session_state.setdefault("_cs_flash_messages", []).append(
        {"kind": kind, "message": message}
    )


def show_flash() -> None:
    """展示并清除暂存消息。"""

    messages = st.session_state.pop("_cs_flash_messages", [])
    for item in messages:
        kind = item.get("kind", "info")
        message = str(item.get("message", ""))
        if kind == "success":
            st.success(message)
        elif kind == "warning":
            st.warning(message)
        elif kind == "error":
            st.error(message)
        else:
            st.info(message)


def inject_global_css() -> None:
    """注入统一视觉样式：浅灰背景、白色卡片、深蓝强调、克制排版。"""

    st.markdown(
        """
<style>
:root {
  --cs-navy: #0B2545;
  --cs-blue: #1D4ED8;
  --cs-blue-dark: #123B6D;
  --cs-ink: #0F172A;
  --cs-text: #1E293B;
  --cs-muted: #64748B;
  --cs-line: #E2E8F0;
  --cs-bg: #F4F6F9;
  --cs-soft: #EEF4FB;
  --cs-white: #FFFFFF;
}
html, body, .stApp {
  font-family: "Segoe UI", "Microsoft YaHei UI", "Microsoft YaHei", "PingFang SC", "Noto Sans SC", sans-serif;
}
[data-testid="stMarkdownContainer"], [data-testid="stText"], .stButton button, .stDownloadButton button,
.stFormSubmitButton button, input, textarea, button, [data-baseweb="select"] {
  font-family: "Segoe UI", "Microsoft YaHei UI", "Microsoft YaHei", "PingFang SC", "Noto Sans SC", sans-serif;
}
.stApp { background: var(--cs-bg); color: var(--cs-text); }
[data-testid="stHeader"] { background: #F4F6F9; }
[data-testid="stToolbar"] { right: 1rem; }
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
.block-container {
  max-width: 1260px;
  padding-top: 2.1rem;
  padding-left: 2.4rem;
  padding-right: 2.4rem;
  padding-bottom: 4.5rem;
}
h1, h2, h3, h4 { color: var(--cs-navy); letter-spacing: -0.012em; }
h3 { font-size: 1.2rem; font-weight: 700; }
p, li { line-height: 1.72; }
a { color: var(--cs-blue-dark); }
hr { border-color: var(--cs-line); }

/* ---------- 侧边栏 ---------- */
[data-testid="stSidebar"] {
  background: var(--cs-white);
  border-right: 1px solid var(--cs-line);
  min-width: 286px;
  max-width: 286px;
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1.55rem; padding-left: 1.15rem; padding-right: 1.15rem; }
.cs-brand { padding: 0.1rem 0.35rem 0.9rem 0.35rem; border-bottom: 1px solid var(--cs-line); margin-bottom: 1.05rem; }
.cs-brand-mark { display: flex; align-items: center; gap: 0.65rem; }
.cs-brand-symbol { width: 34px; height: 34px; border-radius: 9px; background: var(--cs-navy); color: #fff; display: flex; align-items: center; justify-content: center; flex: 0 0 auto; }
.cs-brand-symbol svg { display: block; }
.cs-brand-name { font-size: 1.34rem; font-weight: 750; color: var(--cs-navy); letter-spacing: 0.01em; line-height: 1.2; white-space: nowrap; }
.cs-brand-sub { font-size: 0.78rem; color: var(--cs-muted); margin-top: 0.42rem; letter-spacing: 0.04em; padding-left: 0.1rem; }
.cs-nav-label { font-size: 0.72rem; color: #94A3B8; letter-spacing: 0.12em; padding: 0.85rem 0.4rem 0.35rem 0.4rem; font-weight: 600; }
[data-testid="stSidebar"] [role="radiogroup"] { gap: 0.18rem; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"] {
  padding: 0.48rem 0.65rem;
  border-radius: 9px;
  margin: 0;
  min-height: 0;
  transition: background 0.12s ease;
}
[data-testid="stSidebar"] label[data-testid="stRadioOption"]:hover { background: #F1F5F9; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] { background: var(--cs-soft); }
[data-testid="stSidebar"] label[data-testid="stRadioOption"][data-selected="true"] p { color: var(--cs-blue-dark); font-weight: 700; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"] p { font-size: 0.94rem; color: #334155; margin: 0; line-height: 1.4; }
[data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:first-child { display: none; }
[data-testid="stAppDeployButton"] { display: none !important; }
[data-testid="stSidebar"] [data-testid="stSelectbox"] label p { font-size: 0.78rem; color: var(--cs-muted); font-weight: 500; }
.cs-side-empty { background: #F8FAFC; border: 1px dashed #CBD5E1; border-radius: 10px; padding: 0.75rem 0.85rem; color: #475569; font-size: 0.86rem; margin-bottom: 0.4rem; }
.cs-side-empty span { font-size: 0.78rem; color: #94A3B8; }
.cs-side-foot { margin-top: 1.55rem; padding: 0.95rem 0.35rem 0.4rem 0.35rem; border-top: 1px solid var(--cs-line); color: #64748B; font-size: 0.76rem; line-height: 1.7; }
.cs-mode-chip { display: inline-flex; align-items: center; gap: 0.4rem; border: 1px solid var(--cs-line); background: #F8FAFC; color: #334155; border-radius: 999px; padding: 0.18rem 0.62rem; font-size: 0.72rem; font-weight: 600; margin-bottom: 0.42rem; }
.cs-mode-dot { width: 7px; height: 7px; border-radius: 50%; display: inline-block; background: #0F766E; }
.cs-mode-chip--demo .cs-mode-dot { background: #B45309; }
.cs-side-foot .cs-version { color: #94A3B8; display: block; margin-top: 0.2rem; }

/* ---------- 页头与版式 ---------- */
.cs-page-head { margin: 0.15rem 0 1.35rem 0; }
.cs-eyebrow { color: var(--cs-blue-dark); font-size: 0.75rem; font-weight: 700; letter-spacing: 0.13em; text-transform: uppercase; margin-bottom: 0.42rem; }
.cs-page-title { font-size: 1.92rem; line-height: 1.3; font-weight: 750; color: var(--cs-navy); margin: 0; letter-spacing: -0.02em; }
.cs-page-subtitle { color: var(--cs-muted); font-size: 0.94rem; margin: 0.48rem 0 0 0; max-width: 780px; line-height: 1.7; }
.cs-section-head { margin: 1.55rem 0 0.75rem 0; }
.cs-section-title { color: var(--cs-navy); font-size: 1.15rem; font-weight: 700; margin: 0; letter-spacing: -0.01em; }
.cs-section-sub { color: var(--cs-muted); font-size: 0.84rem; margin-top: 0.25rem; line-height: 1.6; }
.cs-muted { color: var(--cs-muted); font-size: 0.84rem; line-height: 1.65; }
.cs-tiny { color: #94A3B8; font-size: 0.76rem; line-height: 1.6; }
.cs-mono { font-family: "Cascadia Code", "SFMono-Regular", Consolas, "Liberation Mono", monospace; font-size: 0.82em; letter-spacing: 0; }
.cs-spacer-sm { height: 0.35rem; }
.cs-spacer { height: 0.9rem; }

/* ---------- 统计卡片 ---------- */
.cs-stat-grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.9rem; margin: 0.35rem 0 1rem 0; }
.cs-stat { background: var(--cs-white); border: 1px solid var(--cs-line); border-radius: 13px; padding: 1rem 1.05rem 0.92rem 1.05rem; min-width: 0; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03); }
.cs-stat-label { color: var(--cs-muted); font-size: 0.78rem; font-weight: 550; letter-spacing: 0.02em; }
.cs-stat-value { color: var(--cs-navy); font-size: 1.52rem; font-weight: 750; line-height: 1.45; margin-top: 0.18rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.cs-stat-value--time { font-size: 1.02rem; padding: 0.34rem 0 0.32rem 0; font-weight: 650; }
.cs-stat-note { color: #94A3B8; font-size: 0.76rem; line-height: 1.5; margin-top: 0.06rem; }

/* ---------- 卡片、空状态、提示 ---------- */
.cs-card { background: var(--cs-white); border: 1px solid var(--cs-line); border-radius: 14px; padding: 1.15rem 1.25rem; box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03); margin-bottom: 0.8rem; }
.cs-card--flat { box-shadow: none; }
.cs-card--soft { background: #F8FAFC; box-shadow: none; }
.cs-card-title { font-size: 1.02rem; font-weight: 700; color: var(--cs-navy); margin-bottom: 0.3rem; }
.cs-card-sub { color: var(--cs-muted); font-size: 0.84rem; line-height: 1.65; }
.cs-empty { background: var(--cs-white); border: 1px dashed #CBD5E1; border-radius: 14px; padding: 2.25rem 1.5rem; text-align: center; margin: 0.65rem 0 0.9rem 0; }
.cs-empty-title { color: var(--cs-navy); font-size: 1.06rem; font-weight: 700; margin-bottom: 0.35rem; }
.cs-empty-body { color: var(--cs-muted); font-size: 0.89rem; line-height: 1.75; max-width: 600px; margin: 0 auto; }
.cs-callout { border-radius: 11px; padding: 0.82rem 1rem; margin: 0.55rem 0 0.9rem 0; border: 1px solid var(--cs-line); background: #F8FAFC; }
.cs-callout-title { font-weight: 700; font-size: 0.88rem; color: var(--cs-navy); margin-bottom: 0.18rem; }
.cs-callout-body { font-size: 0.85rem; line-height: 1.7; color: #475569; }
.cs-callout--info { background: #F2F7FD; border-color: #CFE0F5; }
.cs-callout--info .cs-callout-title { color: #123B6D; }
.cs-callout--warn { background: #FFF8EE; border-color: #F3D9B5; }
.cs-callout--warn .cs-callout-title { color: #92400E; }
.cs-callout--danger { background: #FEF3F2; border-color: #F5C9C4; }
.cs-callout--danger .cs-callout-title { color: #991B1B; }
.cs-callout--plain { background: #F8FAFC; }

/* ---------- 徽标 ---------- */
.cs-badge { display: inline-flex; align-items: center; gap: 0.32rem; border-radius: 999px; padding: 0.18rem 0.62rem; font-size: 0.75rem; font-weight: 650; line-height: 1.6; white-space: nowrap; border: 1px solid transparent; }
.cs-badge::before { content: ""; width: 6px; height: 6px; border-radius: 50%; background: currentColor; opacity: 0.85; flex: 0 0 auto; }
.cs-badge--first { background: #EEF4FF; color: #1D4ED8; border-color: #D6E2FB; }
.cs-badge--moved { background: #FFF6E8; color: #B45309; border-color: #F5DEBF; }
.cs-badge--unchanged { background: #ECFDF7; color: #0F766E; border-color: #CCEFE4; }
.cs-badge--not-observed { background: #F1F5F9; color: #475569; border-color: #E2E8F0; }
.cs-badge--reappeared { background: #F5F0FF; color: #6D28D9; border-color: #E4D8FB; }
.cs-badge--uncertain { background: #FEF2F1; color: #B91C1C; border-color: #F6D5D2; }
.cs-badge--neutral { background: #F1F5F9; color: #475569; border-color: #E2E8F0; }
.cs-tag { display: inline-block; background: #F1F5F9; color: #475569; border-radius: 6px; padding: 0.1rem 0.45rem; font-size: 0.74rem; line-height: 1.6; margin-right: 0.25rem; }

/* ---------- 仪表盘事件与列表 ---------- */
.cs-event { background: var(--cs-white); border: 1px solid var(--cs-line); border-radius: 11px; padding: 0.72rem 0.85rem; margin-bottom: 0.55rem; }
.cs-event-head { display: flex; align-items: center; flex-wrap: wrap; gap: 0.45rem; margin-bottom: 0.25rem; }
.cs-event-name { font-weight: 650; color: #0F172A; font-size: 0.9rem; }
.cs-event-desc { color: #475569; font-size: 0.82rem; line-height: 1.68; }
.cs-event-meta { color: #94A3B8; font-size: 0.74rem; margin-top: 0.25rem; }
.cs-row { display: flex; align-items: center; justify-content: space-between; gap: 0.8rem; flex-wrap: wrap; }
.cs-row-gap { gap: 0.5rem; }
.cs-kv { display: grid; grid-template-columns: 112px minmax(0, 1fr); gap: 0.35rem 0.75rem; margin: 0.2rem 0; }
.cs-kv dt { color: var(--cs-muted); font-size: 0.83rem; margin: 0; }
.cs-kv dd { color: #1E293B; font-size: 0.86rem; margin: 0; word-break: break-word; line-height: 1.65; }

/* ---------- 时间线条 ---------- */
.cs-timeline { display: flex; gap: 0.7rem; overflow-x: auto; padding: 0.25rem 0.1rem 0.65rem 0.1rem; margin-bottom: 0.4rem; }
.cs-timeline-item { flex: 0 0 auto; min-width: 168px; max-width: 220px; background: var(--cs-white); border: 1px solid var(--cs-line); border-radius: 11px; padding: 0.62rem 0.8rem; position: relative; }
.cs-timeline-item--active { border-color: #93B4E8; background: #F5F9FF; box-shadow: 0 0 0 2px rgba(29, 78, 216, 0.07); }
.cs-timeline-item--demo { border-style: solid; }
.cs-timeline-ver { font-weight: 750; color: var(--cs-navy); font-size: 0.92rem; }
.cs-timeline-time { font-size: 0.76rem; color: var(--cs-muted); margin-top: 0.18rem; }
.cs-timeline-desc { font-size: 0.77rem; color: #64748B; margin-top: 0.25rem; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

/* ---------- 搜索与实体 ---------- */
.cs-entity-head { display: flex; flex-wrap: wrap; align-items: flex-start; justify-content: space-between; gap: 0.6rem; margin-bottom: 0.55rem; }
.cs-entity-name { font-size: 1.16rem; font-weight: 750; color: var(--cs-navy); line-height: 1.4; }
.cs-entity-code { display: inline-flex; align-items: center; background: #EEF4FB; color: #123B6D; border-radius: 6px; padding: 0.12rem 0.48rem; font-family: "Cascadia Code", Consolas, monospace; font-size: 0.77rem; font-weight: 700; margin-left: 0.5rem; vertical-align: 2px; }
.cs-entity-current { font-size: 0.8rem; color: #991B1B; background: #FEF2F1; border: 1px solid #F6D5D2; border-radius: 8px; padding: 0.28rem 0.65rem; white-space: nowrap; }
.cs-entity-metrics { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 0.65rem; margin: 0.55rem 0 0.35rem 0; }
.cs-entity-metric { background: #F8FAFC; border: 1px solid #EEF2F6; border-radius: 9px; padding: 0.55rem 0.65rem; min-width: 0; }
.cs-entity-metric-label { color: var(--cs-muted); font-size: 0.73rem; }
.cs-entity-metric-value { color: #0F172A; font-size: 0.86rem; font-weight: 650; margin-top: 0.14rem; line-height: 1.5; word-break: break-word; }
.cs-history-note { color: #92400E; font-size: 0.83rem; line-height: 1.7; background: #FFF8EE; border: 1px solid #F3D9B5; border-radius: 9px; padding: 0.55rem 0.75rem; margin: 0.45rem 0 0.65rem 0; }

/* ---------- Streamlit 控件微调 ---------- */
div[data-testid="stVerticalBlockBorderWrapper"] { --border-color: var(--cs-line); }
[data-testid="stVerticalBlockBorderWrapper"] > div:first-child { border-radius: 14px; }
[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 14px; }
.stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
  border-radius: 9px;
  font-weight: 600;
  min-height: 2.35rem;
  transition: background 0.12s ease, border-color 0.12s ease;
}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {
  background: var(--cs-blue-dark);
  border: 1px solid var(--cs-blue-dark);
  color: #FFFFFF;
}
.stButton > button[kind="primary"]:hover, .stFormSubmitButton > button[kind="primary"]:hover {
  background: #0D2E55;
  border-color: #0D2E55;
  color: #FFFFFF;
}
.stButton > button[kind="secondary"], .stDownloadButton > button[kind="secondary"], .stFormSubmitButton > button[kind="secondary"] {
  background: #FFFFFF;
  border: 1px solid #CBD5E1;
  color: #1E293B;
}
.stButton > button[kind="secondary"]:hover { border-color: #94A3B8; background: #F8FAFC; color: #0F172A; }
[data-testid="stFileUploaderDropzone"] {
  background: #F8FAFC;
  border: 1px dashed #B8C6D9;
  border-radius: 11px;
  padding: 0.9rem 1rem;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: #7FA3D7; background: #F4F8FD; }
[data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p { font-size: 0 !important; }
[data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p::after { content: "选择文件"; font-size: 0.86rem; font-weight: 600; }
[data-testid="stFileUploaderDropzoneInstructions"] > div > span { font-size: 0 !important; }
[data-testid="stFileUploaderDropzoneInstructions"] > div > span::after { content: "仅支持 JPG、JPEG、PNG · 图片仅保存在本机"; font-size: 0.78rem; color: #64748B; }
[data-testid="stExpander"] details {
  border: 1px solid var(--cs-line);
  border-radius: 11px;
  background: #FFFFFF;
}
[data-testid="stExpander"] summary { font-size: 0.9rem; font-weight: 600; color: #1E293B; }
[data-testid="stExpander"] summary:hover { color: var(--cs-blue-dark); }
[data-testid="stAlert"] { border-radius: 11px; }
[data-testid="stDataFrame"] { border: 1px solid var(--cs-line); border-radius: 11px; overflow: hidden; }
[data-testid="stDataEditor"] { border-radius: 11px; }
[data-testid="stCaptionContainer"] { color: var(--cs-muted); }
[data-testid="stSidebar"] [data-baseweb="select"] > div { border-radius: 8px; border-color: #CBD5E1; font-size: 0.88rem; min-height: 2.3rem; }
.stTextInput input, .stTextArea textarea, .stDateInput input, .stTimeInput input {
  border-radius: 8px;
}
.stTabs [data-baseweb="tab-list"] { gap: 0.3rem; }
.stTabs [data-baseweb="tab"] { border-radius: 8px; padding: 0.45rem 0.85rem; }
.stTabs [aria-selected="true"] { background: var(--cs-soft); color: var(--cs-blue-dark); }
.stMarkdown code { background: #EEF2F7; color: #123B6D; border-radius: 5px; padding: 0.08rem 0.3rem; }

@media (max-width: 1050px) {
  .cs-stat-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .cs-entity-metrics { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 760px) {
  .block-container { padding: 1.25rem 1rem 3rem 1rem; }
  .cs-page-title { font-size: 1.62rem; }
  .cs-stat-grid { grid-template-columns: 1fr; }
}
</style>
""",
        unsafe_allow_html=True,
    )


def page_header(title: str, subtitle: str, eyebrow: str = "溯界 ChronoSpace") -> None:
    st.markdown(
        f'<div class="cs-page-head"><div class="cs-eyebrow">{esc(eyebrow)}</div>'
        f'<h1 class="cs-page-title">{esc(title)}</h1>'
        f'<p class="cs-page-subtitle">{esc(subtitle)}</p></div>',
        unsafe_allow_html=True,
    )


def section_header(title: str, subtitle: str | None = None) -> None:
    sub = f'<div class="cs-section-sub">{esc(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f'<div class="cs-section-head"><div class="cs-section-title">{esc(title)}</div>{sub}</div>',
        unsafe_allow_html=True,
    )


def callout(title: str, body: str, tone: str = "info") -> None:
    st.markdown(
        f'<div class="cs-callout cs-callout--{esc(tone)}"><div class="cs-callout-title">{esc(title)}</div>'
        f'<div class="cs-callout-body">{esc(body)}</div></div>',
        unsafe_allow_html=True,
    )


def empty_state(title: str, body: str) -> None:
    st.markdown(
        f'<div class="cs-empty"><div class="cs-empty-title">{esc(title)}</div>'
        f'<div class="cs-empty-body">{esc(body)}</div></div>',
        unsafe_allow_html=True,
    )


def stat_grid(items: Sequence[tuple[str, str, str]]) -> None:
    """渲染统计卡片网格；每项为 ``(标签, 数值, 说明)``。"""

    cells: list[str] = []
    for label, value, note in items:
        long_class = " cs-stat-value--time" if len(str(value)) > 12 else ""
        cells.append(
            '<div class="cs-stat">'
            f'<div class="cs-stat-label">{esc(label)}</div>'
            f'<div class="cs-stat-value{long_class}">{esc(value)}</div>'
            f'<div class="cs-stat-note">{esc(note)}</div></div>'
        )
    st.markdown(f'<div class="cs-stat-grid">{"".join(cells)}</div>', unsafe_allow_html=True)


def observation_annotations(
    observations: Sequence[Observation] | Sequence[DetectedObject],
    *,
    unlinked_color: str = "#64748B",
) -> list[BoxAnnotation]:
    """把观测转换为叠加标注；未关联身份的观测使用灰蓝色以作区分。"""

    annotations: list[BoxAnnotation] = []
    for item in observations:
        if isinstance(item, Observation):
            color = "#1D4ED8" if item.entity_id is not None else unlinked_color
            label = f"{item.label} · {int(round(item.confidence * 100))}%"
            annotations.append(BoxAnnotation(item.bounding_box, label, color))
        else:
            annotations.append(
                BoxAnnotation(
                    item.bounding_box,
                    f"{item.label} · {int(round(item.confidence * 100))}%",
                    "#1D4ED8",
                )
            )
    return annotations


def show_image(
    settings: Settings,
    relative_path: str,
    annotations: Sequence[BoxAnnotation] | None = None,
    caption: str | None = None,
) -> bool:
    """安全读取并展示本地图片；失败时给出中文提示，不伪造图片。"""

    try:
        image: Image.Image = load_image(settings.image_dir, relative_path)
        if annotations:
            image = render_annotations(image, annotations)
        st.image(image, caption=caption, width="stretch")
        return True
    except ChronoSpaceError as exc:
        st.warning(str(exc))
        return False


def show_evidence_image(
    settings: Settings,
    evidence: Evidence,
    caption: str,
) -> None:
    """展示证据原图及该证据对应的原始检测框。"""

    annotations: list[BoxAnnotation] = []
    if evidence.bounding_box is not None:
        role_label = ROLE_LABELS.get(evidence.role, evidence.role)
        annotations.append(
            BoxAnnotation(
                evidence.bounding_box,
                role_label,
                ROLE_COLORS.get(evidence.role, "#1D4ED8"),
            )
        )
    show_image(settings, evidence.image_path, annotations, caption=caption)


def render_sidebar(container) -> tuple[str, object | None]:
    """渲染品牌、空间切换与导航；返回 (当前页面, 当前空间或 None)。"""

    with st.sidebar:
        st.markdown(
            """
<div class="cs-brand">
  <div class="cs-brand-mark">
    <div class="cs-brand-symbol" aria-hidden="true">
      <svg width="21" height="21" viewBox="0 0 24 24" fill="none">
        <path d="M12 3.2 20 7.5v9L12 20.8 4 16.5v-9L12 3.2Z" stroke="#FFFFFF" stroke-width="1.5" stroke-linejoin="round"/>
        <path d="M4.4 7.6 12 11.7l7.6-4.1M12 11.7v8.8" stroke="#FFFFFF" stroke-width="1.5" stroke-linejoin="round"/>
        <path d="m8.2 5.2 7.8 4.2" stroke="#8FB5EA" stroke-width="1.5" stroke-linecap="round"/>
      </svg>
    </div>
    <div class="cs-brand-name">溯界 ChronoSpace</div>
  </div>
  <div class="cs-brand-sub">让现实世界拥有记忆</div>
</div>
""",
            unsafe_allow_html=True,
        )

        spaces = container.space_service.list_spaces()
        current_space = None
        if spaces:
            by_id = {space.id: space for space in spaces}
            space_ids = list(by_id)
            if st.session_state.get("current_space_id") not in by_id:
                st.session_state["current_space_id"] = space_ids[0]

            def _format_space(space_id: UUID) -> str:
                space = by_id[space_id]
                return f"{space.name} · 演示" if space.is_demo else space.name

            selected_id = st.selectbox(
                "当前空间",
                options=space_ids,
                format_func=_format_space,
                key="current_space_id",
            )
            current_space = by_id[selected_id]
        else:
            st.markdown(
                '<div class="cs-side-empty">尚未创建空间<br><span>请先在“工作台”创建第一个现实空间</span></div>',
                unsafe_allow_html=True,
            )

        st.markdown('<div class="cs-nav-label">工作区导航</div>', unsafe_allow_html=True)
        page = st.radio(
            "工作区导航",
            options=list(PAGE_NAMES),
            key="current_page",
            label_visibility="collapsed",
        )

        is_demo = container.settings.is_demo
        mode_label = "演示数据域" if is_demo else "真实数据域"
        mode_note = "合成演示数据 · 与真实数据物理隔离" if is_demo else "仅保存在本机 · 不自动上传照片"
        mode_class = " cs-mode-chip--demo" if is_demo else ""
        st.markdown(
            f'<div class="cs-side-foot">'
            f'<div class="cs-mode-chip{mode_class}"><span class="cs-mode-dot"></span>{mode_label}</div>'
            f'<div>{esc(mode_note)}</div>'
            f'<span class="cs-version">ChronoSpace V0.1.0 · 本地研发框架</span>'
            f'</div>',
            unsafe_allow_html=True,
        )
    return page, current_space


def scroll_to_top_if_context_changed(page: str, space_id: object | None) -> None:
    """切换到不同页面/空间时把 Streamlit 主滚动区复位到顶部。

    同一页面内的控件交互（例如编辑表格）不会触发复位，避免打断用户输入。
    若运行环境禁止脚本访问父页面，此函数静默不做任何事，不影响功能。
    """

    context = f"{page}:{space_id}"
    if st.session_state.get("_cs_scroll_context") == context:
        return
    st.session_state["_cs_scroll_context"] = context
    streamlit_components.html(
        # 把上下文写入脚本，确保 iframe srcdoc 随页面变化而重新加载并执行脚本。
        f"""
<script>
const csContext = {json.dumps(context, ensure_ascii=False)};
function csResetScroll() {{
  try {{
    const main = window.parent.document.querySelector('main[data-testid="stMain"]');
    if (main) {{ main.scrollTop = 0; }}
  }} catch (err) {{}}
}}
// 等待 Streamlit 完成本轮 DOM 更新后再复位，避免旧滚动位置被框架回填。
setTimeout(csResetScroll, 60);
setTimeout(csResetScroll, 320);
</script>
""",
        height=0,
    )
