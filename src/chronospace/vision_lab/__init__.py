"""ChronoSpace Task 003：独立视觉识别实验、人工标注与评测平台。

本包与主应用数据库、业务服务和主 Streamlit 界面隔离：
- 纯逻辑模块（vocabulary / evaluation / reporting）不依赖 torch；
- storage 使用独立 SQLite 实验库；
- service 复用 ``chronospace.vision`` 的 Grounding DINO Tiny；
- ``vision_lab.py`` 为独立 Streamlit 页面入口。
"""

