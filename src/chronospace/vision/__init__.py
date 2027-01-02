"""ChronoSpace 本地视觉实验模块（Grounding DINO Tiny 零样本检测）。

本包与主应用业务逻辑、数据库和 Streamlit 界面解耦：

- ``taxonomy`` 是纯 Python 的类别映射与 ``DetectedObject`` 转换，不依赖 PyTorch；
- ``detector`` 依赖独立视觉环境中的 PyTorch / Transformers，并强制只从本地模型目录加载；
- 根目录 ``setup_vision.ps1``、``check_environment.py``、``test_inference.py`` 提供部署、体检与推理入口。
"""

from chronospace.vision.taxonomy import (
    DEFAULT_TEXT_PROMPT,
    EXTENDED_TARGET_CLASSES,
    EXTENDED_TEXT_PROMPT,
    EXTRA_TARGET_CLASSES,
    TARGET_CLASSES,
    TargetClass,
    build_text_prompt,
    convert_predictions,
    match_target,
)

__all__ = [
    "DEFAULT_TEXT_PROMPT",
    "EXTENDED_TARGET_CLASSES",
    "EXTENDED_TEXT_PROMPT",
    "EXTRA_TARGET_CLASSES",
    "TARGET_CLASSES",
    "TargetClass",
    "build_text_prompt",
    "convert_predictions",
    "match_target",
]
