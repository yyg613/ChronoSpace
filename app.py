"""溯界 ChronoSpace · Streamlit 应用入口。

入口只负责配置 Streamlit、装配应用容器与路由到页面；业务逻辑位于
``src/chronospace`` 各层，界面页面只调用业务服务。
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import streamlit as st  # noqa: E402

from chronospace.config.settings import get_settings  # noqa: E402
from chronospace.container import ApplicationContainer, build_container  # noqa: E402
from chronospace.ui import comparison, dashboard, experiments, search, timeline  # noqa: E402
from chronospace.ui import capture
from chronospace.ui import components as ui  # noqa: E402
from chronospace.utils.logger import configure_logging, get_logger  # noqa: E402

_logger = get_logger("app")


@st.cache_resource(show_spinner=False)
def get_container() -> ApplicationContainer:
    """进程级缓存应用容器；数据库会话仍按每次操作独立创建，不跨请求复用。"""

    settings = get_settings()
    settings.ensure_directories()
    configure_logging(settings)
    return build_container(settings)


def main() -> None:
    st.set_page_config(
        page_title="溯界 ChronoSpace",
        page_icon="◈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    try:
        container = get_container()
    except Exception as exc:  # pragma: no cover - 启动依赖配置错误时给出可理解提示
        _logger.exception("应用启动失败：%s", type(exc).__name__)
        st.error(
            "溯界 ChronoSpace 启动失败：无法初始化本地配置或数据库。"
            "请检查 .env、数据目录读写权限与 Python 依赖，然后重新启动。"
        )
        st.stop()

    ui.inject_global_css()
    page, space = ui.render_sidebar(container)
    ui.scroll_to_top_if_context_changed(str(page), space.id if space is not None else None)
    renderers = {
        "工作台": dashboard.render,
        "场景采集": capture.render,
        "历史时间线": timeline.render,
        "版本对比": comparison.render,
        "物体检索": search.render,
        "实验中心": experiments.render,
    }
    renderer = renderers.get(str(page), dashboard.render)
    try:
        renderer(container, space)
    except Exception as exc:  # pragma: no cover - 兜底，不伪造成功提示
        _logger.exception("页面渲染出现未预期错误：%s", type(exc).__name__)
        st.error(
            "页面加载时出现未预期错误。已保存的历史数据不会被静默修改。"
            "请刷新页面重试；如问题持续，请查看本地日志 data/logs/chronospace.log。"
        )


if __name__ == "__main__":
    main()
