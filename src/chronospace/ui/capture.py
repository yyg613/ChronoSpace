"""场景采集页面：上传照片、录入或导入观测、预览检测框并保存不可变版本。"""

from __future__ import annotations

import io
import json
import re
from datetime import datetime
from uuid import uuid4

import pandas as pd
import streamlit as st
from PIL import Image

from chronospace.demo import DEMO_SCENARIOS
from chronospace.domain.enums import ObservationSource, ViewType
from chronospace.errors import ChronoSpaceError, ObservationImportError
from chronospace.perception.schema import DetectedObject, parse_observations_json
from chronospace.ui import components as ui
from chronospace.utils.image_utils import render_annotations
from chronospace.utils.logger import get_logger
from chronospace.utils.time import attach_timezone, local_now

_logger = get_logger("ui.capture")

_MANUAL_COLUMNS = ["名称", "类别", "颜色", "x_min", "y_min", "x_max", "y_max", "置信度"]


def render(container, space) -> None:
    ui.show_flash()
    ui.page_header(
        "场景采集",
        "上传一张场景照片，输入当时的物体观测，保存为不可覆盖的历史版本。保存前可以预览检测框。",
        eyebrow="采集 · CAPTURE",
    )
    if space is None:
        ui.empty_state(
            "请先创建空间",
            "场景版本必须属于一个现实空间。请前往“工作台”创建空间，再回到这里上传照片。",
        )
        return

    settings = container.settings
    nonce_key = f"capture_nonce_{space.id}"
    if nonce_key not in st.session_state:
        st.session_state[nonce_key] = 0
    nonce = int(st.session_state[nonce_key])
    ns = f"{str(space.id)[:8]}_{nonce}"
    token_key = f"capture_token_{ns}"
    st.session_state.setdefault(token_key, f"capture-{uuid4()}")

    ui.callout(
        "保存前请确认",
        "拍摄时间与系统录入时间会分别记录；检测框是归一化画面坐标 [x_min, y_min, x_max, y_max]，"
        "只用于定位，不代表现实世界三维坐标。保存后原始照片、观测与版本号不可被覆盖。",
        tone="info",
    )

    # ------------------------------------------------------------------ 01 照片与拍摄信息
    ui.section_header("01 · 照片与拍摄信息", "支持 JPG、JPEG、PNG；图片仅保存在本机，不会自动上传到外部服务。")
    photo_col, meta_col = st.columns([1.08, 1.0], gap="large")
    with photo_col:
        uploaded = st.file_uploader(
            "上传场景照片",
            type=["jpg", "jpeg", "png"],
            key=f"capture_upload_{ns}",
            help=f"单张图片不超过 {settings.max_upload_mb} MB；不接受 GIF、动图或伪装扩展名的文件。",
        )
        image_bytes: bytes | None = None
        image_name = ""
        if uploaded is not None:
            image_bytes = uploaded.getvalue()
            image_name = uploaded.name
            try:
                with Image.open(io.BytesIO(image_bytes)) as opened:
                    opened.load()
                    raw_preview = opened.convert("RGB")
                st.image(raw_preview, caption=f"原始照片预览 · {uploaded.name}", width="stretch")
            except Exception:
                st.warning("图片暂时无法预览，可能不是有效的 JPG/PNG 文件；保存时仍会执行严格校验并拒绝损坏文件。")
        else:
            st.markdown(
                '<div class="cs-card cs-card--soft"><div class="cs-card-sub">尚未选择照片。上传后将在此显示图片预览，'
                '并在页面下方叠加检测框预览。</div></div>',
                unsafe_allow_html=True,
            )

    with meta_col:
        now_local = local_now(settings.display_timezone)
        date_value = st.date_input(
            "拍摄日期",
            value=now_local.date(),
            key=f"capture_date_{ns}",
            help="照片实际拍摄的日期；默认是当前本地日期，可按需要修改。",
        )
        time_value = st.time_input(
            "拍摄时间",
            value=now_local.time().replace(second=0, microsecond=0),
            step=60,
            key=f"capture_time_{ns}",
            help="照片实际拍摄的时间，与系统录入时间分开保存。",
        )
        description = st.text_input(
            "版本描述（可选）",
            placeholder="例如：周一上午，桌面初始状态",
            max_chars=500,
            key=f"capture_description_{ns}",
        )
        view_type_value = st.selectbox(
            "拍摄视角",
            options=[ViewType.FIXED.value, ViewType.FREE.value],
            format_func=ui.view_label,
            index=0,
            key=f"capture_view_type_{ns}",
            help="只有两个版本都是固定机位且机位标识一致时，系统才比较归一化画面位置；"
            "自由视角版本之间的位置判断会标记为不确定。",
        )
        view_id = st.text_input(
            "固定机位标识",
            value="desk-front",
            max_chars=80,
            key=f"capture_view_id_{ns}",
            disabled=(view_type_value == ViewType.FREE.value),
            help="同一机位请始终使用相同标识（例如 desk-front）。不同机位标识之间不做位置变化判断。",
        )
        st.caption(f"拍摄时间将按 {settings.display_timezone} 时区解释，并统一以 UTC 保存。")

    # ------------------------------------------------------------------ 02 物体观测
    ui.section_header(
        "02 · 物体观测",
        "当前版本不运行自动识别模型：请手动录入，或导入由外部工具/人工整理的观测 JSON。"
        "系统会严格校验并运行可解释的基线身份匹配。",
    )
    input_mode = st.radio(
        "录入方式",
        options=["manual", "json"],
        format_func=lambda value: "手动录入物体" if value == "manual" else "导入物体识别 JSON",
        horizontal=True,
        key=f"capture_input_mode_{ns}",
        label_visibility="collapsed",
    )

    objects: list[DetectedObject] = []
    objects_error: str | None = None
    payload_is_demo = False
    source = ObservationSource.MANUAL

    if input_mode == "manual":
        st.caption(
            "在表格中逐行填写物体：名称、类别、x_min、y_min、x_max、y_max 与置信度（0~1）为必填，颜色可选。"
            "可直接在第一行输入，也可在表格底部添加更多行；坐标使用归一化值 0~1。"
        )
        default_rows = [
            {
                "名称": "",
                "类别": "",
                "颜色": "",
                "x_min": None,
                "y_min": None,
                "x_max": None,
                "y_max": None,
                "置信度": None,
            }
        ]
        edited = st.data_editor(
            pd.DataFrame(default_rows, columns=_MANUAL_COLUMNS),
            key=f"capture_manual_{ns}",
            num_rows="dynamic",
            hide_index=True,
            width="stretch",
            column_config={
                "名称": st.column_config.TextColumn("名称", help="物体名称，例如 白色水杯", max_chars=120),
                "类别": st.column_config.TextColumn("类别", help="物体类别，例如 cup / mouse", max_chars=80),
                "颜色": st.column_config.TextColumn("颜色（可选）", help="将写入 attributes.color", max_chars=40),
                "x_min": st.column_config.NumberColumn("x_min", min_value=0.0, max_value=1.0, step=0.01, format="%.3f"),
                "y_min": st.column_config.NumberColumn("y_min", min_value=0.0, max_value=1.0, step=0.01, format="%.3f"),
                "x_max": st.column_config.NumberColumn("x_max", min_value=0.0, max_value=1.0, step=0.01, format="%.3f"),
                "y_max": st.column_config.NumberColumn("y_max", min_value=0.0, max_value=1.0, step=0.01, format="%.3f"),
                "置信度": st.column_config.NumberColumn("置信度", min_value=0.0, max_value=1.0, step=0.01, format="%.2f"),
            },
        )
        objects, objects_error = _manual_objects(edited)
        if objects_error:
            st.error(objects_error)
        source = ObservationSource.MANUAL
    else:
        upload_col, samples_col = st.columns([1.15, 1.0], gap="large")
        with upload_col:
            uploaded_json = st.file_uploader(
                "上传观测结果 JSON",
                type=["json"],
                key=f"capture_json_{ns}",
                help="顶层必须包含 objects 数组；支持 schema_version=1.0、is_demo、notice。格式错误会给出中文校验提示。",
            )
            payload = None
            if uploaded_json is not None:
                try:
                    payload = parse_observations_json(uploaded_json.getvalue())
                    objects = list(payload.objects)
                    payload_is_demo = payload.is_demo
                    source = ObservationSource.DEMO if payload.is_demo else ObservationSource.JSON_IMPORT
                except ObservationImportError as exc:
                    objects_error = str(exc)
                    st.error(objects_error)
            else:
                st.markdown(
                    '<div class="cs-card cs-card--soft"><div class="cs-card-sub">请上传一个 UTF-8 编码的 JSON 文件。'
                    '不确定格式时，可下载右侧的演示 JSON 参考（演示 JSON 只能保存到演示数据域）。</div></div>',
                    unsafe_allow_html=True,
                )
            if payload is not None and payload_is_demo and not space.is_demo:
                st.error(
                    "该 JSON 明确标记为演示数据（is_demo=true），当前是真实数据空间，不能保存。"
                    "请切换到演示数据域后使用，或改用你自己的真实观测 JSON。"
                )
        with samples_col:
            st.markdown('<div class="cs-card cs-card--soft"><div class="cs-card-title">格式参考</div>'
                        '<div class="cs-card-sub">每个物体必须包含 label、category、bounding_box（4 个 0~1 数值）与 confidence；'
                        'attributes 可选。示例文件均为合成演示数据。</div></div>', unsafe_allow_html=True)
            sample_dir = settings.samples_dir
            sample_buttons = []
            for scenario in DEMO_SCENARIOS:
                sample_path = sample_dir / scenario.json_file
                if sample_path.is_file():
                    sample_buttons.append((scenario.json_file, sample_path.read_bytes()))
            if sample_buttons:
                for index in range(0, len(sample_buttons), 2):
                    cols = st.columns(2)
                    for col, (name, raw) in zip(cols, sample_buttons[index : index + 2]):
                        with col:
                            st.download_button(
                                f"下载 {name}",
                                data=raw,
                                file_name=name,
                                mime="application/json",
                                key=f"capture_dl_{ns}_{name}",
                                width="stretch",
                            )
            else:
                st.caption("未在 data/samples 中找到示例 JSON；可参考 README 中的格式说明。")

    # ------------------------------------------------------------------ 03 预览与保存
    ui.section_header("03 · 保存前预览", "核对照片上的检测框与下方观测表；确认无误后保存为新的场景版本。")
    if objects:
        try:
            with Image.open(io.BytesIO(image_bytes)) as opened:  # type: ignore[arg-type]
                opened.load()
                preview_base = opened.convert("RGB")
            annotated = render_annotations(preview_base, ui.observation_annotations(objects))
            st.image(
                annotated,
                caption=f"标注预览：{len(objects)} 条观测（蓝色为本次录入的检测框）",
                width="stretch",
            )
        except Exception:
            st.info("已解析物体观测；上传有效的场景照片后将在此显示带检测框的标注预览。")
        table_rows = [
            {
                "名称": item.label,
                "类别": item.category,
                "检测框 [x_min, y_min, x_max, y_max]": "[" + ", ".join(f"{value:.3f}" for value in item.bounding_box) + "]",
                "中心点 (x, y)": f"({(item.bounding_box[0] + item.bounding_box[2]) / 2:.3f}, {(item.bounding_box[1] + item.bounding_box[3]) / 2:.3f})",
                "置信度": f"{item.confidence:.2f}",
                "属性": json.dumps(item.attributes, ensure_ascii=False),
            }
            for item in objects
        ]
        st.dataframe(table_rows, hide_index=True, width="stretch")
    else:
        st.caption("尚未得到可预览的物体观测。完成上方录入或导入后，这里会显示检测框预览与观测表。")

    demo_blocked = payload_is_demo and not space.is_demo
    can_save = bool(image_bytes is not None and objects and not objects_error and not demo_blocked)
    action_col, hint_col = st.columns([0.36, 1.0], gap="large")
    with action_col:
        save_clicked = st.button(
            "保存场景版本",
            type="primary",
            key=f"capture_save_{ns}",
            disabled=not can_save,
            width="stretch",
        )
    with hint_col:
        if can_save:
            st.caption(
                f"将保存到空间“{space.name}”。重复点击或页面意外重放由幂等令牌与照片哈希保护；"
                "同一照片不会在同一空间生成两个版本。"
            )
        else:
            st.caption("保存按钮暂不可用：请先上传有效照片并完成至少一条合法的物体观测。")

    if not save_clicked:
        return

    try:
        captured_local = datetime.combine(date_value, time_value.replace(tzinfo=None))
        captured_at = attach_timezone(captured_local, settings.display_timezone)
        result = container.observation_service.save_snapshot(
            space_id=space.id,
            image_bytes=image_bytes or b"",
            filename=image_name,
            captured_at=captured_at,
            description=description,
            objects=objects,
            source=source,
            view_type=ViewType(view_type_value),
            view_id=view_id,
            submission_token=st.session_state[token_key],
            is_demo_payload=payload_is_demo,
        )
    except ChronoSpaceError as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        _logger.exception("保存场景版本时发生未预期错误：%s", type(exc).__name__)
        st.error("保存场景版本失败，未创建不完整版本。请查看本地日志后重试。")
        return

    if result.created:
        message = (
            f"已保存场景版本 v{result.snapshot.version_number}："
            f"{len(result.observations)} 条观测，{len(result.events)} 条变化事件。"
        )
        if result.unresolved_count:
            message += (
                f" 其中 {result.unresolved_count} 条观测存在身份歧义，未自动绑定；"
                "请前往“历史时间线”人工确认或暂缓关联。"
            )
            ui.push_flash("warning", message)
        else:
            ui.push_flash("success", message)
    else:
        ui.push_flash(
            "info",
            f"检测到重复提交，未重复创建：该表单对应已保存的版本 v{result.snapshot.version_number}，历史记录保持不变。",
        )
    st.session_state[nonce_key] = nonce + 1
    st.rerun()


def _is_blank(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and not value.strip():
        return True
    try:
        result = pd.isna(value)
        return bool(result)
    except (TypeError, ValueError):
        return False


def _plain(value: object) -> object:
    """把 numpy/pandas 标量转换为可 JSON 序列化的 Python 值。"""

    if _is_blank(value):
        return None
    if hasattr(value, "item"):
        try:
            return value.item()  # type: ignore[union-attr]
        except (ValueError, AttributeError):
            pass
    return value


def _manual_objects(frame: pd.DataFrame) -> tuple[list[DetectedObject], str | None]:
    """把手动表格转换为严格校验后的检测对象；返回 (对象列表, 中文错误消息)。"""

    if not isinstance(frame, pd.DataFrame) or frame.empty:
        return [], None
    raw_objects: list[dict[str, object]] = []
    for row in frame.to_dict("records"):
        if all(_is_blank(row.get(column)) for column in _MANUAL_COLUMNS):
            continue
        attributes: dict[str, object] = {}
        color = _plain(row.get("颜色"))
        if isinstance(color, str) and color.strip():
            attributes["color"] = color.strip()
        raw_objects.append(
            {
                "label": _plain(row.get("名称")),
                "category": _plain(row.get("类别")),
                "attributes": attributes,
                "bounding_box": [_plain(row.get(column)) for column in ("x_min", "y_min", "x_max", "y_max")],
                "confidence": _plain(row.get("置信度")),
            }
        )
    if not raw_objects:
        # 初始空表不当作错误，只是还没有可保存的观测；保存按钮保持禁用。
        return [], None
    try:
        payload = parse_observations_json(json.dumps({"objects": raw_objects}, ensure_ascii=False))
    except ObservationImportError as exc:
        return [], "手动录入校验失败：" + "；".join(_manual_error(item) for item in exc.errors)
    return list(payload.objects), None


def _manual_error(message: str) -> str:
    """把 objects[0].label 形式转换成“第 1 行 · label”。"""

    match = re.match(r"^objects\[(\d+)\](?:\.(.+))?$", message)
    if not match:
        return message
    row = int(match.group(1)) + 1
    field = match.group(2) or "字段"
    return f"第 {row} 行 · {field}"
