"""历史时间线页面：浏览历史版本、观测详情、身份关联与变化证据。"""

from __future__ import annotations

import streamlit as st

from chronospace.domain.enums import MatchingMethod, MatchingStatus
from chronospace.domain.entity import Entity
from chronospace.domain.observation import Observation, ObservationAssociationHistory
from chronospace.errors import ChronoSpaceError
from chronospace.ui import components as ui
from chronospace.utils.logger import get_logger

_logger = get_logger("ui.timeline")


def render(container, space) -> None:
    ui.show_flash()
    ui.page_header(
        "历史时间线",
        "按实际拍摄时间浏览场景版本，查看每个物体观测的原始信息、身份关联依据与历史变化证据。",
        eyebrow="记忆 · TIMELINE",
    )
    if space is None:
        ui.empty_state("请先创建空间", "请前往“工作台”创建现实空间，并至少保存一个场景版本。")
        return

    settings = container.settings
    try:
        snapshots = container.query_service.list_snapshots(space.id)
    except ChronoSpaceError as exc:
        st.error(str(exc))
        return
    if not snapshots:
        ui.empty_state(
            "尚未保存任何场景版本",
            "前往“场景采集”上传第一张照片并保存 v1。之后这里会按拍摄时间展示历史版本、观测详情与证据。",
        )
        return

    ordered = sorted(snapshots, key=lambda snapshot: (snapshot.captured_at, snapshot.version_number))
    selected_key = f"timeline_snapshot_{space.id}"
    valid_ids = {snapshot.id for snapshot in ordered}
    if st.session_state.get(selected_key) not in valid_ids:
        st.session_state[selected_key] = ordered[-1].id
    initial_selected = st.session_state[selected_key]

    def _snapshot_label(snapshot_id) -> str:
        snapshot = next(item for item in ordered if item.id == snapshot_id)
        captured = ui.fmt_time(snapshot.captured_at, settings, "%Y-%m-%d %H:%M")
        desc = snapshot.description or "未填写描述"
        if len(desc) > 20:
            desc = desc[:20] + "…"
        return f"v{snapshot.version_number} · {captured} · {desc}"

    _render_timeline_strip(ordered, initial_selected, settings)
    selected_id = st.selectbox(
        "选择要查看的历史版本",
        options=[snapshot.id for snapshot in ordered],
        format_func=_snapshot_label,
        key=selected_key,
        help="版本列表按实际拍摄时间升序排列；版本号按保存顺序生成。",
    )
    try:
        data = container.query_service.timeline(space.id, selected_id)
    except ChronoSpaceError as exc:
        st.error(str(exc))
        return

    selected = data.selected
    snapshot_map = data.snapshots_by_id
    entity_map = {entity.id: entity for entity in data.entities}
    unresolved_count = sum(1 for observation in data.observations if observation.entity_id is None)

    photo_col, info_col = st.columns([1.46, 1.0], gap="large")
    with photo_col:
        show_boxes = st.toggle(
            "在原始照片上显示检测框",
            value=True,
            key=f"timeline_show_boxes_{space.id}",
            help="检测框来自保存时的原始观测，不会随身份关联变化而移动或重画。",
        )
        ui.show_image(
            settings,
            selected.image_path,
            ui.observation_annotations(data.observations) if show_boxes else [],
            caption=(
                f"v{selected.version_number} · 拍摄于 {ui.fmt_time(selected.captured_at, settings)} · "
                f"{ui.view_label(selected.view_type)} · 录入于 {ui.fmt_time(selected.created_at, settings)}"
            ),
        )
        st.caption("图片为本地保存的原始照片；灰色检测框表示尚未关联实体的观测。")
    with info_col:
        view_extra = (
            f"{ui.view_label(selected.view_type)} · 机位标识 <span class='cs-mono'>{ui.esc(selected.view_id or '—')}</span>"
        )
        st.markdown(
            f'<div class="cs-card"><div class="cs-row" style="margin-bottom:0.45rem">'
            f'<div class="cs-card-title" style="font-size:1.2rem">v{selected.version_number}</div>'
            f'<div>{ui.badge("first_observed", "当前浏览版本")}</div></div>'
            f'<dl class="cs-kv">'
            f'<dt>版本描述</dt><dd>{ui.esc(selected.description or "未填写描述")}</dd>'
            f'<dt>实际拍摄时间</dt><dd>{ui.esc(ui.fmt_time(selected.captured_at, settings))}</dd>'
            f'<dt>系统录入时间</dt><dd>{ui.esc(ui.fmt_time(selected.created_at, settings))}</dd>'
            f'<dt>拍摄视角</dt><dd>{view_extra}</dd>'
            f'<dt>原始观测</dt><dd>{len(data.observations)} 条</dd>'
            f'<dt>已关联身份</dt><dd>{len(data.observations) - unresolved_count} 条</dd>'
            f'<dt>变化事件</dt><dd>{len(data.events)} 条（以本版本为对比目标）</dd>'
            f'<dt>版本编号</dt><dd class="cs-mono">{ui.esc(selected.id)}</dd>'
            f'</dl></div>',
            unsafe_allow_html=True,
        )
        if unresolved_count:
            ui.callout(
                "有观测尚未完成身份关联",
                f"本版本有 {unresolved_count} 条观测处于未绑定状态（身份歧义或暂缓）。"
                "它们会保留原始记录，但不会参与实体级变化判断，也不会被猜测为某个实体。请在下方观测详情中人工确认或暂缓。",
                tone="warn",
            )
        else:
            ui.callout(
                "关于解释边界",
                "“首次观测”不代表物体刚刚出现；“本次未观测”不代表不存在或已被移除。"
                "最后观测位置也不等于当前位置。",
                tone="plain",
            )

    # ------------------------------------------------------------------ 观测列表与详情
    ui.section_header(
        "本版本物体观测",
        "原始标签、类别、属性、检测框、置信度与来源保持只读；只有身份关联可以修正，并会追加审计记录。",
    )
    if data.observations:
        rows = []
        for observation in data.observations:
            entity = entity_map.get(observation.entity_id) if observation.entity_id else None
            rows.append(
                {
                    "物体名称": observation.label,
                    "类别": observation.category,
                    "实体身份": ui.short_entity_id(entity.id) if entity else "未关联",
                    "关联状态": ui.STATUS_LABELS.get(observation.matching_status, str(observation.matching_status)),
                    "置信度": round(observation.confidence, 3),
                    "检测框中心 (x, y)": (
                        f"({(observation.bounding_box[0] + observation.bounding_box[2]) / 2:.3f}, "
                        f"{(observation.bounding_box[1] + observation.bounding_box[3]) / 2:.3f})"
                    ),
                    "来源": ui.SOURCE_LABELS.get(observation.source, str(observation.source)),
                }
            )
        st.dataframe(rows, hide_index=True, width="stretch")
    else:
        st.info("本版本没有可展示的观测记录。")

    for observation in data.observations:
        entity = entity_map.get(observation.entity_id) if observation.entity_id else None
        identity_text = (
            f"{entity.name} · {ui.short_entity_id(entity.id)}" if entity else "未关联身份"
        )
        expander_title = (
            f"{observation.label} · {ui.short_observation_id(observation.id)} · "
            f"{ui.STATUS_LABELS.get(observation.matching_status, str(observation.matching_status))}"
        )
        with st.expander(expander_title, expanded=False):
            _render_observation_detail(
                observation,
                entity,
                data.association_histories.get(observation.id, ()),
                settings,
            )
            _render_association_controls(container, space, observation, data.entities, identity_text)

    # ------------------------------------------------------------------ 变化事件与证据
    ui.section_header(
        "以本版本为对比目标的变化事件",
        "每一条事件都由规则基线根据观测证据得到；重新计算时旧推断会保留为非活动历史，不会被静默删除。",
    )
    if not data.events:
        st.markdown(
            '<div class="cs-card cs-card--soft"><div class="cs-card-title">本版本暂无活动变化事件</div>'
            '<div class="cs-card-sub">如果本版本的全部观测尚未关联身份，基线不会猜测实体变化。'
            '请先确认身份；确认后，已登记的版本对会根据新证据自动重算。'
            '若本版本是初始版本，也可能会因观测身份歧义而暂时没有事件。</div></div>',
            unsafe_allow_html=True,
        )
        return

    events = sorted(
        data.events,
        key=lambda event: (
            container.query_service.event_type_order(event.event_type),
            (entity_map[event.entity_id].name.casefold() if event.entity_id in entity_map else ""),
            str(event.entity_id),
        ),
    )
    for event in events:
        entity = entity_map.get(event.entity_id)
        entity_name = entity.name if entity is not None else "未知实体"
        entity_code = ui.short_entity_id(event.entity_id)
        st.markdown(
            f'<div class="cs-event"><div class="cs-event-head">{ui.badge(event.event_type)}'
            f'<span class="cs-event-name">{ui.esc(entity_name)} · {ui.esc(entity_code)}</span></div>'
            f'<div class="cs-event-desc">{ui.esc(event.description)}</div>'
            f'<div class="cs-event-meta">规则置信度 {event.confidence:.2f} · 来源：可解释基线规则 · '
            f'算法版本 {ui.esc(event.algorithm_version)} · 事件编号 {ui.esc(ui.short_observation_id(event.id))}</div></div>',
            unsafe_allow_html=True,
        )
        evidence_items = data.evidence_by_event.get(event.id, ())
        if evidence_items:
            with st.expander(f"查看原始证据 · {entity_name}（{len(evidence_items)} 张）", expanded=False):
                _render_evidence_row(evidence_items, snapshot_map, settings)


def _render_timeline_strip(ordered, selected_id, settings) -> None:
    items: list[str] = []
    for snapshot in ordered:
        active = " cs-timeline-item--active" if snapshot.id == selected_id else ""
        description = snapshot.description or "未填写描述"
        if len(description) > 22:
            description = description[:22] + "…"
        items.append(
            f'<div class="cs-timeline-item{active}">'
            f'<div class="cs-timeline-ver">v{snapshot.version_number}</div>'
            f'<div class="cs-timeline-time">{ui.esc(ui.fmt_time(snapshot.captured_at, settings, "%Y-%m-%d %H:%M"))}</div>'
            f'<div class="cs-timeline-desc">{ui.esc(description)}</div></div>'
        )
    st.markdown(f'<div class="cs-timeline">{"".join(items)}</div>', unsafe_allow_html=True)


def _render_observation_detail(
    observation: Observation,
    entity: Entity | None,
    history: tuple[ObservationAssociationHistory, ...],
    settings,
) -> None:
    bbox = ", ".join(f"{value:.4f}" for value in observation.bounding_box)
    center_x = (observation.bounding_box[0] + observation.bounding_box[2]) / 2
    center_y = (observation.bounding_box[1] + observation.bounding_box[3]) / 2
    candidate_text = (
        "、".join(ui.short_entity_id(candidate) for candidate in observation.matching_candidates)
        if observation.matching_candidates
        else "无"
    )
    entity_line = (
        f"{ui.esc(entity.name)} · {ui.esc(ui.short_entity_id(entity.id))} "
        f'<span class="cs-tiny cs-mono">{ui.esc(entity.id)}</span>'
        if entity is not None
        else "未关联任何实体"
    )
    observed_text = ui.fmt_time(observation.observed_at, settings)
    matching_confidence = (
        f"{observation.matching_confidence:.2f}" if observation.matching_confidence is not None else "无（不伪造数值）"
    )
    attributes = ", ".join(f"{key}={value}" for key, value in observation.attributes.items()) or "无"
    st.markdown(
        f'<dl class="cs-kv">'
        f'<dt>观测编号</dt><dd class="cs-mono">{ui.esc(observation.id)}</dd>'
        f'<dt>原始名称</dt><dd>{ui.esc(observation.label)}</dd>'
        f'<dt>类别 / 属性</dt><dd>{ui.esc(observation.category)} · {ui.esc(attributes)}</dd>'
        f'<dt>检测框</dt><dd class="cs-mono">[{ui.esc(bbox)}]</dd>'
        f'<dt>中心点</dt><dd>({center_x:.4f}, {center_y:.4f}) · 归一化画面坐标</dd>'
        f'<dt>观测置信度</dt><dd>{observation.confidence:.2f}</dd>'
        f'<dt>观测时间</dt><dd>{ui.esc(observed_text)}</dd>'
        f'<dt>数据来源</dt><dd>{ui.esc(ui.SOURCE_LABELS.get(observation.source, str(observation.source)))}</dd>'
        f'<dt>关联状态</dt><dd>{ui.STATUS_LABELS.get(observation.matching_status, str(observation.matching_status))}</dd>'
        f'<dt>关联方式</dt><dd>{ui.esc(ui.METHOD_LABELS.get(observation.matching_method, str(observation.matching_method)))}</dd>'
        f'<dt>关联分数</dt><dd>{ui.esc(matching_confidence)}</dd>'
        f'<dt>候选实体</dt><dd>{ui.esc(candidate_text)}</dd>'
        f'<dt>当前实体</dt><dd>{entity_line}</dd>'
        f'</dl>',
        unsafe_allow_html=True,
    )
    st.caption("说明：观测置信度来自录入/导入；关联分数在没有可用数值时显示为“无”。人工确认的 1.0 仅表示人工判断，不是算法概率。")
    if history:
        st.markdown("**关联变更历史（只追加）**")
        for entry in history:
            previous_identity = ui.short_entity_id(entry.previous_entity_id) if entry.previous_entity_id else "未关联"
            new_identity = ui.short_entity_id(entry.new_entity_id) if entry.new_entity_id else "未关联"
            previous_status = ui.STATUS_LABELS.get(entry.previous_status, str(entry.previous_status))
            new_status = ui.STATUS_LABELS.get(entry.new_status, str(entry.new_status))
            st.markdown(
                f'<div class="cs-card cs-card--soft" style="padding:0.55rem 0.75rem;margin-bottom:0.4rem">'
                f'<div class="cs-row"><span class="cs-mono cs-tiny">{ui.esc(ui.fmt_time(entry.created_at, settings))}</span>'
                f'<span class="cs-tag">{ui.esc(entry.actor)}</span></div>'
                f'<div class="cs-event-desc">{ui.esc(previous_status)}（{ui.esc(previous_identity)}） → '
                f'{ui.esc(new_status)}（{ui.esc(new_identity)}）</div>'
                f'<div class="cs-tiny">原因：{ui.esc(entry.reason)}</div></div>',
                unsafe_allow_html=True,
            )
    else:
        st.caption("暂无关联变更历史。")


def _render_association_controls(container, space, observation: Observation, entities: tuple[Entity, ...], identity_text: str) -> None:
    """人工确认、改绑、创建新实体或暂缓关联；提交后由业务服务保全旧事件并重算。"""

    st.markdown("**人工身份关联**")
    st.caption(
        f"当前：{identity_text}。人工操作不会改动原始检测框或原始图片；如果改变实体归属，"
        "系统会保留旧推断并重算包含本快照的已登记版本对。"
    )
    other_entities = [entity for entity in entities if entity.id != observation.entity_id]
    if observation.entity_id is None:
        options = ["defer", "create_new"] + (["bind_existing"] if entities else [])
        default_index = 0
    else:
        options = ["keep", "create_new"] + (["bind_existing"] if other_entities else [])
        default_index = 0

    action = st.radio(
        "关联决策",
        options=options,
        index=default_index,
        format_func=lambda value: ui.ASSOCIATION_ACTION_LABELS[value],
        key=f"assoc_action_{observation.id}",
        horizontal=True,
    )
    target_entity: Entity | None = None
    if action == "bind_existing":
        choices = other_entities if observation.entity_id is not None else list(entities)
        # 基线候选优先展示；其余同一空间实体仍可由用户明确选择，但不会被自动绑定。
        candidate_order = {candidate: index for index, candidate in enumerate(observation.matching_candidates)}
        choices = sorted(choices, key=lambda entity: (candidate_order.get(entity.id, len(candidate_order)), entity.name.casefold(), str(entity.id)))
        target_id = st.selectbox(
            "目标已有实体",
            options=[entity.id for entity in choices],
            format_func=lambda entity_id: _entity_option_label(next(entity for entity in choices if entity.id == entity_id)),
            key=f"assoc_target_{observation.id}",
        )
        target_entity = next(entity for entity in choices if entity.id == target_id)
    reason = st.text_input(
        "关联说明（可选，记入变更历史）",
        max_chars=300,
        placeholder="例如：根据杯身划痕判断为同一只杯子",
        key=f"assoc_reason_{observation.id}",
    )
    disabled = action == "keep" or (action == "bind_existing" and target_entity is None)
    clicked = st.button(
        "应用关联决策",
        type="secondary",
        key=f"assoc_submit_{observation.id}",
        disabled=disabled,
    )
    if not clicked:
        return
    try:
        container.observation_service.resolve_observation(
            space.id,
            observation.id,
            action=action,
            entity_id=target_entity.id if target_entity is not None else None,
            reason=reason or None,
        )
    except ChronoSpaceError as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        _logger.exception("人工关联决策失败：%s", type(exc).__name__)
        st.error("保存关联决策失败，关联关系未改变。请查看本地日志后重试。")
        return
    ui.push_flash(
        "success",
        "已保存人工关联决策并追加关联变更历史。若实体归属发生变化，相关版本对的旧事件已保留并完成重算。",
    )
    st.rerun()


def _entity_option_label(entity: Entity) -> str:
    return f"{entity.name} · {entity.category} · {ui.short_entity_id(entity.id)}"


def _render_evidence_row(evidence_items, snapshot_map, settings) -> None:
    columns = st.columns(len(evidence_items))
    for column, evidence in zip(columns, evidence_items):
        with column:
            snapshot = snapshot_map.get(evidence.snapshot_id)
            role = ui.ROLE_LABELS.get(evidence.role, evidence.role)
            if snapshot is not None:
                caption = f"{role} · v{snapshot.version_number} · {ui.fmt_time(snapshot.captured_at, settings)}"
            else:
                caption = role
            ui.show_evidence_image(settings, evidence, caption)
