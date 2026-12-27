"""物体检索页面：按名称查询实体历史，区分最后观测位置与当前位置。"""

from __future__ import annotations

import streamlit as st

from chronospace.errors import ChronoSpaceError
from chronospace.memory.history_service import EntityHistory, ObservationRecord
from chronospace.ui import components as ui


def render(container, space) -> None:
    ui.show_flash()
    ui.page_header(
        "物体检索",
        "按名称查找历史物体，查看每一个独立身份的最后观测位置、历史记录与原始证据图片。",
        eyebrow="检索 · RETRIEVE",
    )
    if space is None:
        ui.empty_state("请先创建空间", "请前往“工作台”创建现实空间，再保存版本并查询物体历史。")
        return

    settings = container.settings
    ui.callout(
        "最后观测位置 ≠ 当前位置",
        "系统只记录照片拍摄时的观测。页面上展示的是最后一次被确认记录的位置（归一化画面坐标），"
        "不是物体现在的位置。ChronoSpace V0.1.0 没有连续感知能力，当前位置始终标记为“未知”。"
        "最后观测位置使用归一化图像坐标，不是现实世界三维坐标。",
        tone="warn",
    )

    query = st.text_input(
        "按物体名称检索",
        placeholder="例如：水杯、钥匙、鼠标；留空显示当前空间全部实体",
        key=f"search_query_{space.id}",
        help="使用名称包含关系匹配，不区分 ASCII 大小写与全角/半角形式；同名但身份不同的实体始终分别展示。",
    )
    try:
        results = container.query_service.search(space.id, query)
    except ChronoSpaceError as exc:
        st.error(str(exc))
        return
    except Exception as exc:  # pragma: no cover
        from chronospace.utils.logger import get_logger

        get_logger("ui.search").exception("物体检索失败：%s", type(exc).__name__)
        st.error("物体检索失败。请查看本地日志后重试。")
        return

    cleaned_query = (query or "").strip()
    if results:
        if cleaned_query:
            st.caption(f"找到 {len(results)} 个身份与“{cleaned_query}”匹配。每个身份编号都是独立的现实实体。")
        else:
            st.caption(f"当前空间共有 {len(results)} 个独立实体身份。输入名称可缩小范围。")
    else:
        if cleaned_query:
            ui.empty_state(
                "没有找到匹配的物体",
                f"当前空间没有名称包含“{cleaned_query}”的实体。请尝试更短的关键词（如“杯”），"
                "或前往“历史时间线”检查是否有观测尚未关联身份。",
            )
        else:
            ui.empty_state(
                "当前空间还没有实体",
                "保存场景版本并完成物体观测后，系统会为可唯一确定的新物体登记独立实体身份。"
                "身份存在歧义的观测需要先在“历史时间线”手动确认或暂缓关联。",
            )
        return

    for history in results:
        _render_history_card(history, settings)


def _render_history_card(history: EntityHistory, settings) -> None:
    entity = history.entity
    code = ui.short_entity_id(entity.id)
    last_position = history.last_observed_position
    last_position_text = (
        f"({last_position[0]:.3f}, {last_position[1]:.3f})" if last_position is not None else "无已关联观测"
    )
    metrics = [
        ("首次被观测", ui.fmt_time(history.first_observed_at, settings, "%Y-%m-%d %H:%M")),
        ("最后被观测", ui.fmt_time(history.last_observed_at, settings, "%Y-%m-%d %H:%M")),
        ("最后观测位置（x, y）", last_position_text),
        ("历史观测条数", f"{len(history.observations)} 条"),
    ]
    metric_html = "".join(
        f'<div class="cs-entity-metric"><div class="cs-entity-metric-label">{ui.esc(label)}</div>'
        f'<div class="cs-entity-metric-value">{ui.esc(value)}</div></div>'
        for label, value in metrics
    )
    with st.container(border=True):
        st.markdown(
            f'<div class="cs-entity-head"><div>'
            f'<div class="cs-entity-name">{ui.esc(entity.name)}'
            f'<span class="cs-entity-code">{ui.esc(code)}</span></div>'
            f'<div class="cs-tiny">完整实体标识：<span class="cs-mono">{ui.esc(entity.id)}</span> · 类别：{ui.esc(entity.category)}</div>'
            f'</div><div class="cs-entity-current">当前位置：未知</div></div>'
            f'<div class="cs-entity-metrics">{metric_html}</div>'
            f'<div class="cs-history-note">最后观测位置是最后一次已记录观测中检测框的中心点，'
            f'不代表物体当前所在位置；当前位置未知。保存版本后，若该实体未被观测，系统只记录“本次未观测”，'
            f'不会推断物体已被移动或移除。</div>',
            unsafe_allow_html=True,
        )
        with st.expander(f"历史记录与证据图片 · {entity.name} · {code}", expanded=False):
            if not history.observations:
                st.info("该实体目前没有任何已关联的观测记录。")
            else:
                st.markdown("**历史观测（按观测时间升序）**")
                for index, record in enumerate(history.observations, start=1):
                    _render_observation_record(record, index, settings)
            st.markdown("**未观测记录**")
            if history.not_observed_records:
                for missing in history.not_observed_records:
                    st.markdown(
                        f'<div class="cs-event"><div class="cs-event-head">{ui.badge("not_observed")}'
                        f'<span class="cs-event-name">v{missing.snapshot.version_number} · '
                        f'{ui.esc(ui.fmt_time(missing.snapshot.captured_at, settings))}</span></div>'
                        f'<div class="cs-event-desc">{ui.esc(missing.note)}</div></div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("在首次观测之后的历史版本中，没有“该实体未被观测”的记录；这不代表其他时间物体的状态。")
            st.caption(
                "证据图片为保存版本时的本地原始照片，检测框为该次观测的原始归一化检测框。"
                "没有观测记录的版本不会生成虚构图片或虚构位置。"
            )


def _render_observation_record(record: ObservationRecord, index: int, settings) -> None:
    observation = record.observation
    snapshot = record.snapshot
    x_min, y_min, x_max, y_max = observation.bounding_box
    left, right = st.columns([1.05, 1.0], gap="large")
    with left:
        st.markdown(
            f'<div class="cs-card-sub" style="margin-bottom:0.35rem"><strong>记录 {index} · '
            f'v{snapshot.version_number}</strong> · {ui.esc(ui.fmt_time(observation.observed_at, settings))}</div>',
            unsafe_allow_html=True,
        )
        ui.show_image(
            settings,
            snapshot.image_path,
            ui.observation_annotations([observation]),
            caption=f"原始证据 · v{snapshot.version_number} · {observation.label}",
        )
    with right:
        status = ui.STATUS_LABELS.get(observation.matching_status, str(observation.matching_status))
        method = ui.METHOD_LABELS.get(observation.matching_method, str(observation.matching_method))
        source = ui.SOURCE_LABELS.get(observation.source, str(observation.source))
        st.markdown(
            f'<dl class="cs-kv" style="margin-top:0.2rem">'
            f'<dt>所属版本</dt><dd>v{snapshot.version_number} · 拍摄于 {ui.esc(ui.fmt_time(snapshot.captured_at, settings))}</dd>'
            f'<dt>观测编号</dt><dd class="cs-mono">{ui.esc(observation.id)}</dd>'
            f'<dt>检测框</dt><dd class="cs-mono">[{x_min:.4f}, {y_min:.4f}, {x_max:.4f}, {y_max:.4f}]</dd>'
            f'<dt>中心点（归一化）</dt><dd>({record.center[0]:.4f}, {record.center[1]:.4f})</dd>'
            f'<dt>观测置信度</dt><dd>{observation.confidence:.2f}</dd>'
            f'<dt>关联状态</dt><dd>{ui.esc(status)}</dd>'
            f'<dt>关联方式</dt><dd>{ui.esc(method)}</dd>'
            f'<dt>数据来源</dt><dd>{ui.esc(source)}</dd>'
            f'</dl>',
            unsafe_allow_html=True,
        )
        if snapshot.description:
            st.caption(f"版本描述：{snapshot.description}")
