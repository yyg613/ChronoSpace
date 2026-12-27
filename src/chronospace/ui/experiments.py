"""实验中心页面：V0.1 仅建立展示框架，不生成任何实验数据或指标。"""

from __future__ import annotations

import streamlit as st

from chronospace.ui import components as ui


def render(container, space) -> None:  # noqa: ARG001 - 统一页面签名
    del container
    ui.page_header(
        "实验中心",
        "未来用于展示不同算法在身份匹配、变化检测与证据验证任务上的真实实验对比结果。",
        eyebrow="研究 · EXPERIMENTS",
    )
    ui.empty_state(
        "暂无实验数据",
        "ChronoSpace V0.1.0 只实现了可解释的规则基线，尚未运行任何对比实验、消融实验或性能评测，"
        "因此这里不展示任何准确率、错误关联率、拒绝匹配率或推理时间数值。",
    )
    ui.callout(
        "为什么是空的",
        "实验指标必须来自真实可复现的运行结果。当前版本没有标注数据集、没有模型训练，"
        "也没有伪造或预填实验结果。在产生经过审核的真实实验记录之前，本页面会一直显示“暂无实验数据”。",
        tone="info",
    )
    ui.section_header("后续计划展示的维度", "以下只是研发规划，不代表当前已有结果。")
    planned = [
        ("身份匹配准确率", "跨时间、跨视角的实体身份判断是否正确；只在有可靠标注的评测集上报告。"),
        ("错误关联率", "把不同现实实体错误绑定为同一身份的比例；与准确率分开统计，避免掩盖误绑风险。"),
        ("拒绝匹配率", "在证据不足或存在歧义时，算法选择不绑定的比例；用于研究不确定性与人工确认成本。"),
        ("推理时间", "各算法模块在固定硬件与输入规模下的可复现耗时，记录预热、重复次数与测量误差。"),
        ("消融实验结果", "逐项移除视觉特征、空间约束或时序信息后的真实对照结果，用于分析各组成部分的作用。"),
    ]
    for title, description in planned:
        st.markdown(
            f'<div class="cs-event"><div class="cs-event-head">'
            f'<span class="cs-tag">规划</span><span class="cs-event-name">{ui.esc(title)}</span></div>'
            f'<div class="cs-event-desc">{ui.esc(description)}</div></div>',
            unsafe_allow_html=True,
        )
    st.caption(
        "实验数据目录：experiments/datasets、experiments/baselines、experiments/results。"
        "V0.1.0 未写入任何虚构实验记录。"
    )
