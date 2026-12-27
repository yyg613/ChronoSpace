"""工作台页面：空间概览、最近照片与最近变化事件。"""

from __future__ import annotations

import streamlit as st

from chronospace.errors import ChronoSpaceError
from chronospace.ui import components as ui
from chronospace.utils.logger import get_logger

_logger = get_logger("ui.dashboard")


def render(container, space) -> None:
    ui.show_flash()
    ui.page_header(
        "工作台",
        "为现实空间建立可追溯的记忆：保存场景版本，比较观测证据，查询物品的历史记录。",
        eyebrow="概览 · OVERVIEW",
    )
    if space is None:
        ui.empty_state(
            "还没有现实空间",
            "先创建一个空间，例如“我的桌面”或“实验室工作台”。空间是数据隔离的基本单位，"
            "不同空间之间的照片、实体与历史不会混合。",
        )
        ui.callout(
            "数据只保存在本机",
            "ChronoSpace V0.1.0 不接入在线大模型，也不会自动上传照片。"
            "真实数据写入本地 data/database/chronospace.db；演示数据使用独立的演示数据库。",
            tone="info",
        )
        _render_create_form(container)
        return

    try:
        data = container.query_service.dashboard(space.id)
    except ChronoSpaceError as exc:
        st.error(str(exc))
        return

    settings = container.settings
    latest_time = ui.fmt_time(data.latest_observation_at, settings, "%Y-%m-%d %H:%M")
    ui.stat_grid(
        [
            ("当前空间", space.name, "演示数据域" if space.is_demo else "真实数据域"),
            ("场景版本", f"{data.version_count} 个", "版本号按保存顺序递增且不可覆盖"),
            ("已建立实体", f"{data.entity_count} 个", "同名物体保留不同的稳定身份编号"),
            ("最近观测时间", latest_time, "按实际拍摄时间统计，不按录入时间"),
        ]
    )
    if space.description:
        st.caption(f"空间说明：{space.description}")

    left, right = st.columns([1.48, 1.0], gap="large")
    with left:
        ui.section_header("最近一次场景照片", "照片来自版本号最新的场景版本；检测框为导入或人工录入的原始观测框。")
        latest = data.latest_snapshot
        if latest is None:
            ui.empty_state(
                "尚未保存场景版本",
                "前往“场景采集”，上传第一张 JPG/JPEG/PNG 照片，手动录入或导入物体观测 JSON，"
                "即可保存 v1 并生成首次观测记录。",
            )
        else:
            ui.show_image(
                settings,
                latest.image_path,
                ui.observation_annotations(data.latest_observations),
                caption=(
                    f"v{latest.version_number} · 拍摄于 {ui.fmt_time(latest.captured_at, settings)} · "
                    f"{ui.view_label(latest.view_type)}"
                ),
            )
            description = latest.description or "未填写版本描述"
            st.markdown(
                f'<div class="cs-card cs-card--flat"><div class="cs-row">'
                f'<div><div class="cs-card-title">v{latest.version_number} · {ui.esc(description)}</div>'
                f'<div class="cs-card-sub">本版本记录 {len(data.latest_observations)} 条观测；'
                f'固定机位标识：{ui.esc(latest.view_id or "—")}；录入时间：{ui.esc(ui.fmt_time(latest.created_at, settings))}</div></div>'
                f'<div>{ui.badge("first_observed", "最新版本") if latest.version_number == 1 else ""}</div>'
                f'</div></div>',
                unsafe_allow_html=True,
            )

    with right:
        ui.section_header("最近变化事件", "来自最新版本与上一版本的基线规则比较。")
        if latest is None:
            st.markdown('<div class="cs-card cs-card--soft"><div class="cs-card-sub">保存版本后，这里会出现可追溯的变化记录。</div></div>', unsafe_allow_html=True)
        elif not data.latest_events:
            st.markdown(
                '<div class="cs-card cs-card--soft"><div class="cs-card-title">暂无可判断的实体变化事件</div>'
                '<div class="cs-card-sub">可能因为该版本的全部观测尚未关联身份。请前往“历史时间线”确认身份或暂缓关联；'
                '未关联的观测不会被猜测为某个实体。</div></div>',
                unsafe_allow_html=True,
            )
        else:
            events = sorted(data.latest_events, key=lambda event: container.query_service.event_type_order(event.event_type))
            for event in events[:6]:
                desc = event.description
                if len(desc) > 118:
                    desc = desc[:118] + "…"
                st.markdown(
                    f'<div class="cs-event"><div class="cs-event-head">'
                    f'{ui.badge(event.event_type)}'
                    f'<span class="cs-event-name">规则置信度 {event.confidence:.2f}</span></div>'
                    f'<div class="cs-event-desc">{ui.esc(desc)}</div>'
                    f'<div class="cs-event-meta">来源：可解释基线规则 · 算法版本 {ui.esc(event.algorithm_version)}</div></div>',
                    unsafe_allow_html=True,
                )
            if len(events) > 6:
                st.caption(f"另有 {len(events) - 6} 条变化事件，请在“版本对比”中查看完整列表与原始证据。")
        st.caption("提示：未观测不等于不存在；规则推断不等于确证。所有变化事件都可回到版本对比页查看原始照片与检测框。")

    with st.expander("新建另一个空间", expanded=False):
        _render_create_form(container, inside_expander=True)


def _render_create_form(container, *, inside_expander: bool = False) -> None:
    """创建空间。成功后切换当前空间并清空表单，不依赖页面刷新去重。"""

    nonce_key = "dashboard_create_nonce"
    if nonce_key not in st.session_state:
        st.session_state[nonce_key] = 0
    nonce = st.session_state[nonce_key]
    form_key = f"create_space_form_{nonce}"
    with st.form(form_key, clear_on_submit=False):
        if not inside_expander:
            st.markdown("#### 创建第一个现实空间")
        name = st.text_input(
            "空间名称",
            placeholder="例如：我的桌面",
            max_chars=80,
            key=f"create_space_name_{nonce}",
        )
        description = st.text_area(
            "空间说明（可选）",
            placeholder="例如：书桌正面固定机位，主要记录桌面物品的变化。",
            max_chars=500,
            height=76,
            key=f"create_space_desc_{nonce}",
        )
        submitted = st.form_submit_button("创建空间", type="primary")
    if not submitted:
        return
    try:
        space = container.space_service.create_space(name, description)
    except ChronoSpaceError as exc:
        st.error(str(exc))
        return
    except Exception as exc:  # pragma: no cover - 防御性兜底，真实错误写入本地日志
        _logger.exception("创建空间出现未预期错误：%s", type(exc).__name__)
        st.error("创建空间失败，未写入任何数据。请查看本地日志后重试。")
        return
    st.session_state["current_space_id"] = space.id
    st.session_state[nonce_key] = nonce + 1
    ui.push_flash("success", f"已创建空间“{space.name}”。现在可以前往“场景采集”上传第一张场景照片。")
    st.rerun()
