"""版本对比页面：并排查看两个版本，列出变化事件并展开原始视觉证据。"""

from __future__ import annotations

import streamlit as st

from chronospace.errors import ChronoSpaceError
from chronospace.ui import components as ui


def render(container, space) -> None:
    ui.show_flash()
    ui.page_header(
        "版本对比",
        "选择历史版本与当前版本，并排查看场景照片，再逐条核对由基线规则得到的变化事件与原始证据。",
        eyebrow="比较 · COMPARE",
    )
    if space is None:
        ui.empty_state("请先创建空间", "请前往“工作台”创建现实空间，并至少保存两个场景版本。")
        return

    settings = container.settings
    try:
        snapshots = list(container.query_service.list_snapshots(space.id))
    except ChronoSpaceError as exc:
        st.error(str(exc))
        return
    if len(snapshots) < 2:
        ui.empty_state(
            "至少需要两个场景版本才能比较",
            "当前空间只有一个版本或尚无版本。请前往“场景采集”再保存一个版本，然后回到这里选择历史版本与当前版本。",
        )
        return

    snapshots.sort(key=lambda snapshot: snapshot.version_number)
    by_id = {snapshot.id: snapshot for snapshot in snapshots}

    def _format_snapshot(snapshot_id) -> str:
        snapshot = by_id[snapshot_id]
        desc = snapshot.description or "未填写描述"
        if len(desc) > 24:
            desc = desc[:24] + "…"
        return (
            f"v{snapshot.version_number} · 拍摄 {ui.fmt_time(snapshot.captured_at, settings, '%Y-%m-%d %H:%M')} · "
            f"{desc}"
        )

    base_key = f"compare_base_{space.id}"
    current_key = f"compare_current_{space.id}"
    valid_ids = set(by_id)
    if st.session_state.get(base_key) not in valid_ids:
        st.session_state[base_key] = snapshots[-2].id
    if st.session_state.get(current_key) not in valid_ids:
        st.session_state[current_key] = snapshots[-1].id

    selector_col, hint_col = st.columns([1.0, 1.0], gap="large")
    with selector_col:
        previous_id = st.selectbox(
            "历史场景（左侧）",
            options=[snapshot.id for snapshot in snapshots],
            format_func=_format_snapshot,
            key=base_key,
        )
    with hint_col:
        current_id = st.selectbox(
            "当前场景（右侧）",
            options=[snapshot.id for snapshot in snapshots],
            format_func=_format_snapshot,
            key=current_key,
        )
    if previous_id == current_id:
        st.warning("历史场景与当前场景选择了同一个版本，请选择两个不同版本后再比较。")
        return
    previous_snapshot = by_id[previous_id]
    current_snapshot = by_id[current_id]
    if previous_snapshot.version_number > current_snapshot.version_number:
        st.error("历史版本必须早于当前版本。请调整两个选择，或点击下方按钮交换比较方向。")
        if st.button("交换历史 / 当前版本", key=f"compare_swap_{space.id}"):
            st.session_state[base_key], st.session_state[current_key] = current_id, previous_id
            st.rerun()
        return

    try:
        data = container.query_service.compare_versions(space.id, previous_id, current_id)
    except ChronoSpaceError as exc:
        st.error(str(exc))
        return
    except Exception as exc:  # pragma: no cover
        from chronospace.utils.logger import get_logger

        get_logger("ui.comparison").exception("版本对比失败：%s", type(exc).__name__)
        st.error("版本对比失败，未写入任何不完整结果。请查看本地日志后重试。")
        return

    diff = data.diff
    unresolved_total = len(diff.unresolved_previous_observations) + len(diff.unresolved_current_observations)
    ui.stat_grid(
        [
            (
                "历史场景",
                f"v{data.previous.version_number}",
                ui.fmt_time(data.previous.captured_at, settings, "%Y-%m-%d %H:%M"),
            ),
            (
                "当前场景",
                f"v{data.current.version_number}",
                ui.fmt_time(data.current.captured_at, settings, "%Y-%m-%d %H:%M"),
            ),
            ("变化事件", f"{len(diff.events)} 条", "来自规则基线的活动推断"),
            ("未关联观测", f"{unresolved_total} 条", "历史与当前合计，不参与实体级判断"),
        ]
    )

    left, right = st.columns(2, gap="large")
    with left:
        ui.section_header(
            f"历史场景 · v{data.previous.version_number}",
            f"{ui.fmt_time(data.previous.captured_at, settings)} · {ui.view_label(data.previous.view_type)} · 机位 {data.previous.view_id or '—'}",
        )
        ui.show_image(
            settings,
            data.previous.image_path,
            ui.observation_annotations(data.previous_observations),
            caption=(
                f"历史场景 v{data.previous.version_number} · {len(data.previous_observations)} 条观测 · "
                f"{ui.fmt_time(data.previous.captured_at, settings)}"
            ),
        )
    with right:
        ui.section_header(
            f"当前场景 · v{data.current.version_number}",
            f"{ui.fmt_time(data.current.captured_at, settings)} · {ui.view_label(data.current.view_type)} · 机位 {data.current.view_id or '—'}",
        )
        ui.show_image(
            settings,
            data.current.image_path,
            ui.observation_annotations(data.current_observations),
            caption=(
                f"当前场景 v{data.current.version_number} · {len(data.current_observations)} 条观测 · "
                f"{ui.fmt_time(data.current.captured_at, settings)}"
            ),
        )

    if unresolved_total:
        details: list[str] = []
        if diff.unresolved_previous_observations:
            details.append(
                "历史版本未关联："
                + "、".join(
                    f"“{item.label}”({ui.short_observation_id(item.id)})"
                    for item in diff.unresolved_previous_observations
                )
            )
        if diff.unresolved_current_observations:
            details.append(
                "当前版本未关联："
                + "、".join(
                    f"“{item.label}”({ui.short_observation_id(item.id)})"
                    for item in diff.unresolved_current_observations
                )
            )
        ui.callout(
            "部分观测没有参与实体级变化判断",
            "；".join(details)
            + "。这些观测保留原始记录，但系统不会在身份未确定时推断其变化。"
            "请前往“历史时间线”人工确认身份或暂缓关联；确认后相关比较会按新证据重算，旧推断保留。",
            tone="warn",
        )

    ui.section_header(
        "变化列表",
        "每张卡片是一条规则基线判断；展开证据可查看对应原始照片、检测框与观测角色。"
        "“未观测”不是“不存在”，“未见明显变化”仅指同一固定机位下归一化中心点位移未超过阈值。",
    )
    if not diff.events:
        st.markdown(
            '<div class="cs-card cs-card--soft"><div class="cs-card-title">暂无可判断的实体变化事件</div>'
            '<div class="cs-card-sub">可能因为两个版本中的观测都尚未关联身份。请先到“历史时间线”完成人工关联；'
            '系统不会用名称猜测身份，也不会在没有观测证据时生成事件。</div></div>',
            unsafe_allow_html=True,
        )
        return

    events = sorted(
        diff.events,
        key=lambda event: (
            container.query_service.event_type_order(event.event_type),
            (data.entities[event.entity_id].name.casefold() if event.entity_id in data.entities else ""),
            str(event.entity_id),
        ),
    )
    for event in events:
        entity = data.entities.get(event.entity_id)
        entity_name = entity.name if entity is not None else "未知实体"
        entity_code = ui.short_entity_id(event.entity_id)
        evidence_items = diff.evidence_for(event.id)
        st.markdown(
            f'<div class="cs-event"><div class="cs-event-head">{ui.badge(event.event_type)}'
            f'<span class="cs-event-name">{ui.esc(entity_name)} · {ui.esc(entity_code)}</span></div>'
            f'<div class="cs-event-desc">{ui.esc(event.description)}</div>'
            f'<div class="cs-event-meta">规则置信度 {event.confidence:.2f} · 来源：可解释基线规则 · '
            f'算法版本 {ui.esc(event.algorithm_version)} · 事件编号 {ui.esc(ui.short_observation_id(event.id))}</div></div>',
            unsafe_allow_html=True,
        )
        if evidence_items:
            with st.expander(
                f"查看原始照片与检测框 · {entity_name}（{len(evidence_items)} 张证据）", expanded=False
            ):
                columns = st.columns(len(evidence_items))
                for column, evidence in zip(columns, evidence_items):
                    with column:
                        snapshot = data.snapshots_by_id.get(evidence.snapshot_id)
                        role = ui.ROLE_LABELS.get(evidence.role, evidence.role)
                        if snapshot is not None:
                            caption = (
                                f"{role} · v{snapshot.version_number} · "
                                f"{ui.fmt_time(snapshot.captured_at, settings)}"
                            )
                        else:
                            caption = role
                        ui.show_evidence_image(settings, evidence, caption)
        else:
            st.caption("该事件没有可展示的原始证据（请检查数据完整性）。")
