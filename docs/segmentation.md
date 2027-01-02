# 实例分割、智能抠图与物体裁剪（Task 004）

> 日期：2027-01-02。本文记录 ChronoSpace 视觉识别实验台 Task 004 的模型部署、代码改动、真实四图验收、浏览器交互测试、失败案例与运行命令。所有推理都在本机离线执行；未上传照片，未训练或微调模型，未接入 Qwen 等多模态大模型，未开发物体身份关联算法，未自动提交 Git。

## 1. 交付概览

在 Task 003 独立视觉识别实验台（[vision_lab.py](../vision_lab.py)、[start_vision_lab.ps1](../start_vision_lab.ps1)、`src/chronospace/vision_lab/`、`experiments/vision_lab/lab.sqlite`）基础上新增**实例分割与智能裁剪工作模式**：

- 本地部署 **SAM 2.1 Tiny**（`facebook/sam2.1-hiera-tiny`，固定提交 `de431c4043854a71d8101e17995dfe596bf101a5`，Apache-2.0），复用 `.venv-vision`（PyTorch 2.7.1+cu128 / Transformers 4.57.6），GPU 优先、CPU 备用、强制离线。
- **自动分割**：使用 Grounding DINO 最终检测框引导 SAM，支持单个 DINO 检测框分割、当前图片全部框、全部图片批量分割；批量时每张图只编码一次图像特征，同一进程模型只加载一次。
- **交互式智能分割**：画布内自定义交互组件，左键正向提示点、右键排除提示点、连续多次点击、鼠标拖拽矩形框提示，撤销（含 Ctrl+Z）、重置、重新分割；对 DINO 漏检/误标物体可新建独立掩码。
- **图像特征缓存**：同图再次点击提示或重新分割命中缓存（`cached_embedding=true`, `encode_ms=0`），不再重复编码；保留最近 4 张图嵌入。
- **三类原分辨率裁剪**：原始矩形框裁剪、扩展 12% 环境裁剪、按当前掩码生成的透明背景 RGBA PNG；保持像素宽高比，不缩放原图裁剪；单独下载与批量 ZIP 导出；ZIP 含 `manifest.json`。
- **画布优化**：滚轮缩放、平移工具/空格+拖拽/中键拖拽平移、遮罩/轮廓/矩形框显示切换、仅显示选中物体、选中轮廓高亮与提示点显示；工具模式显式隔离点击/绘框/平移；类别使用中文下拉自动匹配标准英文代码。
- **独立追加式数据**：原始 DINO 预测、SAM 模型预测掩码、人工版本/确认掩码、正负提示点、裁剪文件、模型版本与参数、确认状态、修改历史分别保存；新增 SQLite 触发器禁止更新/删除。
- **兼容升级**：Task 004 首次打开旧实验库前自动 SQLite 在线备份到 `experiments/vision_lab/backups/lab_before_task004_<UTC时间>.sqlite`，已有检测运行、人工标注和历史保持不变。
- **预留接口**：`SegmentationService.list_recognition_objects()` 返回规范化物体记录（原图 SHA-256、类别代码、掩码/抠图/裁剪相对路径、检测分数、质量预测、人工确认/修正状态等），供后续特征提取和多模态二次识别使用；本阶段不调用任何多模态模型或身份关联算法。

**未修改**主应用业务逻辑、主数据库（`data/database/*.db`）、主 Streamlit 页面；实验数据仍全部写入已忽略的 `experiments/vision_lab/`。**未生成任何伪造的分割精度指标**：真实实验库 34 个自动掩码均为草稿、人工确认掩码为 0，因此不能计算真实掩码 IoU/精确率/召回率，本报告只报告真实推理结果、耗时与显存。

## 2. 模型部署

### 2.1 来源、版本、许可证与校验

| 项目 | 值 |
| --- | --- |
| 模型 | SAM 2.1 Tiny 图像分割 |
| Hugging Face 仓库 | `facebook/sam2.1-hiera-tiny` |
| 固定提交 | `de431c4043854a71d8101e17995dfe596bf101a5` |
| 许可证 | Apache-2.0（仓库卡片 license 与 tags 确认；模型清单同时记录） |
| 本地目录 | `models/sam2.1-hiera-tiny/`（模型目录已忽略） |
| 权重文件 | `model.safetensors`，155,908,064 字节（148.7 MiB），SHA-256 `48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7` |
| 其他文件 | `README.md`、`config.json`、`preprocessor_config.json`、`processor_config.json` |
| 清单文件 | `chronospace_manifest_sam2.json`（仓库、提交、许可证、文件大小/SHA-256、下载时间） |
| 推理运行时 | `.venv-vision`：Python 3.11.15、torch 2.7.1+cu128、transformers 4.57.6（`Sam2Model` + `Sam2Processor`）、CUDA 12.8 |
| 加载方式 | `Sam2Model.from_pretrained(本地目录, local_files_only=True)` / `Sam2Processor.from_pretrained(...)`；设置 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`；真实推理前检查本地必需文件，不联网下载 |
| 图像预处理 | 原图先做 EXIF 方向校正，再由 Transformers Sam2Processor 缩放/归一化到 1024×1024；掩码后处理还原到方向校正后的**原始分辨率** |
| 输出选择 | 每个提示返回 3 个掩码候选与 `predicted_iou` 质量预测；系统自动选择预测分数最高候选；3 个分数全部写入实验库；该分数是模型估计，不是概率校准值，也不是人工确认 |

说明：仓库 `config.json` 的 `architectures` 标记为 `Sam2VideoModel`，本阶段只做单图像分割，代码显式使用 `Sam2Model` 加载同一权重；Transformers 可能打印 `sam2_video → sam2` 提示，但实测可正常加载并分割。如后续升级 Transformers 或更换权重，需重新验证。

### 2.2 下载与复现

- 新增 [scripts/download_sam_model.py](../scripts/download_sam_model.py)：`huggingface_hub.snapshot_download` 固定仓库和 commit，只下载上述 5 个模型文件，不上传照片；本地已完整时跳过联网；生成 SHA-256 清单；支持 `--check-only`（纯离线检查）。
- 更新 [setup_vision.ps1](../setup_vision.ps1)：在原有隔离 `.venv-vision`、GPU/CPU PyTorch、依赖安装、DINO 下载流程后自动下载 SAM 并检查两个模型；新增 `-SkipSamModel`、`-SamModelDir` 参数。已有 Task 002/003 环境可直接重跑脚本复用。
- 更新 [check_environment.py](../check_environment.py)：新增 `[本地分割模型 SAM 2.1 Tiny]` 检查与 `--sam-model-dir`；DINO 或 SAM 任一不完整返回 3；`--strict-gpu` 仍要求 CUDA 实际计算通过。
- 更新 [start_vision_lab.ps1](../start_vision_lab.ps1)：启动标题标明 Task 003/004；DINO 权重缺失报错，SAM 权重缺失仅警告（仍可用检测/标注模式，分割需先下载）。
- [requirements-vision.txt](../requirements-vision.txt) 未新增第三方包：Transformers 4.57.6 已内置 SAM 2 支持；`.venv-vision` 无需另建环境。

```powershell
cd E:\Peojects-E\ChronoSpace

# 一键复现（已有环境复用；自动下载/校验 DINO + SAM）
powershell -ExecutionPolicy Bypass -File .\setup_vision.ps1

# 只下载/检查 SAM（不联网检查用 --check-only）
.\.venv-vision\Scripts\python.exe scripts\download_sam_model.py
.\.venv-vision\Scripts\python.exe scripts\download_sam_model.py --check-only

# 环境体检（含 SAM）
.\.venv-vision\Scripts\python.exe check_environment.py --strict-gpu
```

若 Hugging Face 不可达，可手动将同提交模型文件放入 `models/sam2.1-hiera-tiny/`，或通过 `CHRONOSPACE_SAM_MODEL_DIR` 指定本地目录；推理阶段不会尝试联网。

### 2.3 设备、耗时与显存

真实四图验收在同一进程同时保留 Grounding DINO Tiny 与 SAM 2.1 Tiny，扩展词表 14 类、`box=0.30 / text=0.25 / NMS IoU=0.45`，RTX 5060 Laptop GPU（8151 MiB）。运行命令：

```powershell
$env:PYTHONPATH = "src"
.\.venv-vision\Scripts\python.exe scripts\run_task004_acceptance.py
```

实际结果（[验收摘要](../experiments/vision_lab/exports/task004_acceptance/acceptance_summary.json)，已忽略；数字来自真实测量）：

| 图片 | DINO 最终框 | SAM 掩码 | DINO 推理 ms | SAM 首框图像编码 ms | SAM 单框解码 ms（最小–最大） | SAM 整图自动分割墙钟 ms | 单次 SAM 调用组合峰值 allocated MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `MVIMG_20270101_172038.jpg` | 7 | 7 | 657.6 | 236.788 | 21.844–27.482 | 1407.0 | 1156.662 |
| `MVIMG_20270101_172055.jpg` | 8 | 8 | 582.5 | 207.421 | 19.635–31.515 | 1417.1 | 1172.662 |
| `MVIMG_20270101_172108.jpg` | 7 | 7 | 605.6 | 286.669 | 31.442–47.637 | 1414.9 | 1188.662 |
| `MVIMG_20270101_172114.jpg` | 12 | 12 | 567.1 | 195.261 | 19.429–25.831 | 1453.3 | 1205.662 |

- 合计 34 个最终 DINO 框 → 34 个 SAM 掩码；平均 DINO 推理 **603.188 ms**；平均 SAM 单掩码解码 **24.951 ms**；平均整图 SAM 墙钟 **1423.09 ms**（含首次图像编码，模型权重已加载）。
- **同一进程 DINO 与 SAM 均只加载 1 次**；DINO 加载累计约 734 ms；SAM 权重加载累计约 115 ms；SAM 预热约 287 ms（此时 CUDA 已被 DINO 预热）。
- **DINO + SAM 同时驻留时组合峰值 allocated = 2022.524 MiB，reserved = 2334.0 MiB**（PyTorch CUDA 分配器；包含两模型权重、SAM 缓存嵌入与激活；覆盖四图 DINO 推理与 SAM 编码/解码）。8 GB 显存余量充足。
- 单看 SAM（不驻留 DINO 的独立探测）：图像编码首次 CUDA 冷启动约 15.5 s（一次性初始化，正式服务通过预热避开）；预热后实际 4096×3072 原图首框编码约 0.20–0.29 s、单框解码约 20–48 ms，单次调用峰值 allocated 约 494–540 MiB（抽样因保留张量而异）。
- **CPU 备用模式实测通过**：`.tmp/t4_cpu_probe`（已忽略）中 `SegmentationService(device="cpu")` 对 `172038` 的键盘提示框完成真实分割：`actual_device=cpu`，`predicted_iou=0.955`，掩码面积 4,625,544 px，首次编码 662.5 ms、解码 40.5 ms，无 CUDA 分配；未写真实实验库。

> 显存/耗时随 GPU 温度、驱动、PyTorch 分配器和后台进程波动；上述为本次本机真实记录，不是固定性能承诺。

## 3. 代码结构

| 文件 | 作用 |
| --- | --- |
| `src/chronospace/vision/sam_runtime.py` | SAM 本地目录、固定仓库/提交/许可证、必需文件、清单读取（纯 stdlib） |
| `scripts/download_sam_model.py` | 固定提交下载公开 SAM 权重到本地并生成 SHA-256 清单 |
| `src/chronospace/vision_lab/masks.py` | 纯图像/掩码工具：EXIF 方向校正读取、掩码 PNG/边界框、原分辨率裁剪、扩展框、透明 RGBA 抠图、画布 RGBA 遮罩/轮廓叠加、归一化校验 |
| `src/chronospace/vision_lab/segmentation_service.py` | `SegmentationService`：惰性加载/预热 SAM、图像嵌入缓存、自动/交互提示推理、强制离线、原分辨率掩码落盘、工作区保存/重载、人工版本、裁剪、ZIP 导出、识别接口 |
| `src/chronospace/vision_lab/storage.py` | 实验库 schema v2，新增 `segmentations`、`mask_revisions`、`mask_history` 表及不可变触发器、启动时备份旧库 |
| `src/chronospace/vision_lab/frontend_segmenter/index.html` | 独立自包含分割画布组件（无 CDN）：缩放/平移、工具模式、遮罩填充/轮廓/框显示、提示点、草稿框、Ctrl+Z、localStorage 保存工具/显隐/视图偏好 |
| `vision_lab.py` | 新增工作模式切换「实例分割与裁剪」、自动分割控制、画布事件处理、右侧实时裁剪预览/下载、中文类别下拉、分版本保存/重载/导出、分割历史 |
| `scripts/run_task004_acceptance.py` | 四张真实照片实际验收：DINO→SAM、内存/耗时、草稿保存、三类裁剪与对比图、验收报告 |
| `tests/test_task004_core.py` | 掩码/裁剪/EXIF 坐标、迁移备份、不可变触发器、保存/重载/裁剪/导出/识别接口纯逻辑测试（不加载 SAM） |
| `tests/test_task004_integration.py` | 视觉环境真实 DINO→SAM 集成测试（缓存、保存、交互修正、导出、重启后读回接口） |
| `.tmp/e2e_task004.py`（本次验证脚本，已忽略） | 真实 Streamlit + Chrome Playwright 端到端交互测试 |

未修改 Task 002 推理检测器核心行为；未改变 Task 003 检测标注/评测逻辑与主应用文件。

## 4. 页面使用指南

启动：

```powershell
powershell -ExecutionPolicy Bypass -File .\start_vision_lab.ps1
# 默认 http://127.0.0.1:8503 ；可 -Port 8503 -Device auto|cpu|cuda -NoBrowser
```

### 4.1 工作模式与布局

顶部仍为「标注工作台 / 实验对比与分析 / 标注历史」三个页签。「标注工作台」最上方新增模式切换：

- **检测标注**：保留 Task 003 全部原功能（DINO 词表/阈值/NMS、框标注与 P/R/F1 评测）。
- **实例分割与裁剪**：左栏仍为 DINO 模型参数、词表、运行与图片列表；中栏为分割画布；右栏为 SAM 自动分割、当前物体三类裁剪预览、掩码列表/交互编辑/保存/导出。

分割画布工具栏：

| 工具/按钮 | 操作含义 |
| --- | --- |
| 选择 | 点击物体（掩码边界框内最小面积者优先）选中；点击空白取消选择；不会平移或绘框 |
| 点提示 | 左键点击物体添加**正向提示点**；右键点击无关区域添加**排除提示点**；可连续多次点击，每次 SAM 重新推理并立即更新掩码；未选中物体时左键点击会创建新独立掩码 |
| 画框 | 左键拖拽矩形提示；选中物体时更新其提示框，未选中时创建新独立物体；框提示与已有提示点一起送入 SAM |
| 平移 | 拖拽平移画面；滚轮在任意模式下缩放；空格+左键拖拽或中键拖拽也可临时平移，避免与点击/绘框冲突 |
| 遮罩 / 轮廓 / 矩形框 | 切换半透明区域、轮廓、矩形框显示 |
| 仅选中 | 隐藏其他物体遮罩与框，仅显示当前选中物体（未选中时显示全部） |
| − / 百分比 / ＋ / 适应 | 缩小、缩放比例、放大、重置适应窗口 |

其他交互：

- 选中物体轮廓高亮、选中提示点以绿色 `+` / 红色 `−` 显示；若提示框与显示框不同则以橙色虚线显示提示框。
- 滚轮缩放围绕鼠标位置，缩放范围 35%–1000%；平移与缩放、工具/显隐偏好通过浏览器 localStorage 记忆，Python 重跑或页面刷新后仍保持（首次打开新图默认适应窗口）。
- `Ctrl+Z`（或右侧「撤销」）撤销工作区上一步（新提示、新框、自动分割、类别修改、确认/删除等）；工作区撤销不会删除已保存的原始 SAM 推理记录。最多保留 25 步。
- `Esc` 回到选择工具。

### 4.2 自动分割

右上方「SAM 2.1 Tiny · 自动分割」卡片显示模型仓库/提交/许可证/设备/缓存/加载次数：

1. 先在检测模式或分割模式左栏运行 DINO（原始/扩展/自定义词表均可），生成当前图片的最终检测框。
2. **单个物体分割**：在「单个物体分割：选择 DINO 检测框」下拉选择某个检测框，点击「仅分割所选检测框」，只为该框生成一个模型掩码。
3. **当前图片全部**：点击「自动分割当前图」，为最新 DINO 运行的全部最终检测框逐框生成掩码；已存在同一 `run_id + prediction_ordinal` 掩码的检测框会跳过，不重复创建。
4. **全部图片批量**：点击「自动分割全部图片」，对每张图的最新 DINO 运行自动分割；无 DINO 运行的图片会跳过并在结果提示中说明；模型只加载一次，各图图像特征各编码一次并按最近 4 张缓存。

自动分割仅生成**草稿工作掩码**，不自动确认；新结果进入各图工作区后需要检查/修改并保存。每次推理的原始记录与模型掩码 PNG 已立即写入实验库，即使未保存人工版本也不会丢失。

### 4.3 交互式修正、独立提取与确认

- **修正已有掩码**：选中物体后切换「点提示」/「画框」；每个新提示都会生成新的 SAM 模型掩码（`segmentations` 追加一条），工作区使用最新结果并显示「未保存」。点击「重新分割」用当前全部提示重新推理；「重置」恢复该物体的初始自动掩码（若为独立新建则移除该工作掩码）；「删除」从工作区移除，保存时追加停用版本，不删除历史或原始掩码。
- **独立分割 DINO 漏检/误标物体**：右侧「新建独立物体 / 漏检分割」先用中文下拉选择新物体类别，再点「新建独立物体（清除当前选择）」，在画布切到「点提示」（左键点击/后续右键排除）或「画框」（拖拽矩形），即可不依赖 DINO 框生成新掩码。也可直接点击选中列表里的其他物体继续优化。
- **类别/名称**：选中掩码后右侧类别下拉列出标准 14 类 + 词表/已有掩码类别（中文（英文代码）格式）；选择新类别并应用时，若中文名称未手动改动会自动匹配该类别标准中文名。也可单独修改中文名称。
- **人工确认**：每个掩码有独立确认按钮，点击后变为「取消人工确认（恢复为草稿）」。确认状态独立于 DINO 检测置信度与 SAM 质量预测分数；任何后续类别/提示/框修改都会将确认状态重置为未确认，需重新确认。

### 4.4 右侧实时裁剪预览与下载

选中物体后右侧立即显示三类裁剪（预览为缩放展示，下载与落盘均原分辨率）：

1. **原始检测矩形裁剪**：按掩码关联的 DINO 原始检测框裁剪；独立交互掩码没有 DINO 框，则使用掩码紧致框或当前框提示；不缩放、不拉伸，保持原像素比例。
2. **扩展环境裁剪（+12%）**：以基准框中心向四周各扩宽/高 12%，边界截断到原图；保持原像素比例。
3. **透明背景抠图（PNG RGBA）**：按当前掩码 alpha 抠图，裁剪到掩码紧致边界框，掩码为 0 的区域 alpha=0（眼镜镜片/中空物体孔洞保持透明），保存原像素 RGB。

每个物体三个单独下载按钮（原分辨率 PNG）。右下「导出范围：当前图片 / 全部图片」+「生成批量导出包」+「下载裁剪与掩码 ZIP」按需生成：

- ZIP 每个对象包含：`raw_model_mask.png`（原始 SAM 掩码）、`human_mask.png`（当前人工版本/确认掩码副本）、`tight.png`、`context.png`、`cutout.png`；根目录 `manifest.json` 记录原图 SHA-256、掩码 ID/版本、类别/名称、检测分数、质量预测、正负提示点/提示框、确认/修正状态、文件哈希与裁剪尺寸。
- ZIP **不包含原始整张照片**；解压后请妥善保管裁剪图（含私人画面片段）。
- 同一数据版本重复生成 ZIP 字节完全一致（manifest 使用最新版本时间而非当前时刻），避免 Streamlit 重跑时下载媒体失效；大图/多对象 ZIP 可能较大（实测 7 个对象约 60.8 MiB），按需生成。

### 4.5 保存、重新加载与页面状态

- 工作区修改不会直接覆盖旧版本；点击「保存分割结果（按各掩码确认状态）」：
  - 每个新增或已变化的掩码追加一条 `mask_revisions`（版本号 +1）与 `mask_history`；未变化掩码跳过；
  - 确认状态为 confirmed 的保存为「已确认」，其余为「草稿」；
  - 原模型掩码文件在 `masks/model/` 只增不改；本次保存将当前生效掩码复制到 `masks/human/` 作为独立人工版本文件，并生成三类原分辨率裁剪到 `crops/`；
  - 工作区中已移除的旧掩码追加一条 `active=0` 的 tombstone 版本，不删除原始掩码、历史版本或已生成文件。
- 保存后可点击「重新加载已保存分割（丢弃未保存修改）」；整页刷新或重新打开浏览器会自动读取该图片最新且 active 的掩码版本、确认状态、正负提示点与裁剪预览。
- 「标注历史」页新增「实例分割掩码版本与修改历史」与「分割操作级历史」表格，列出草稿/已确认/已移除、来源、是否人工修改、质量预测、版本、说明等。

## 5. 数据模型、文件布局与升级备份

### 5.1 数据库表（`experiments/vision_lab/lab.sqlite`，`PRAGMA user_version=2`）

Task 003 原表（`images`、`vocabularies`、`runs`、`raw_predictions`、`annotation_revisions`、`annotation_history`）保持不变；新增：

| 表 | 粒度与关键字段 | 不可变保护 |
| --- | --- | --- |
| `segmentations` | 每次 SAM 推理一条（自动或交互）：`segmentation_id`、`image_key`/原图 SHA-256/`is_demo`、`source`（`auto_box` / `interactive_points` / `interactive_box` / `interactive_points_box`）、`run_id`/`prediction_ordinal`/`prediction_id`（关联 DINO 框，可空）、`category`/`label`、`detection_confidence`（DINO 检测分数，独立字段）、`detection_box`、`box_prompt`、`positive_points`、`negative_points`、`mask_bbox`、原始掩码相对路径/SHA-256、`width`/`height`/`mask_area_px`、`predicted_iou`（SAM 质量预测分数）、`quality_scores`（3 个候选分数）、`selected_mask_index`、模型来源/版本/许可证/权重哈希、推理参数、耗时（encode/decode/total/cached_embedding）、显存、创建时间 | `segmentations_no_update` / `segmentations_no_delete` 触发器禁止 UPDATE/DELETE |
| `mask_revisions` | 每次保存工作区变化：`revision_id`、`mask_id`、`image_key`、`revision_number`、`created_at`、`status`（draft/confirmed）、`confirmed_at`、`active`、`segmentation_id`、`auto_segmentation_id`（初始自动掩码基线，供重置）、`category`/`label`、`box`、`human_edited`、`human_mask_path`/SHA-256（人工版本独立文件）、`crops`（三类文件路径、像素框、尺寸、分辨率说明）、`note` | `mask_revisions_no_update` / `mask_revisions_no_delete` |
| `mask_history` | 每次追加版本对应的操作级历史：`mask_id`、`revision_id`/`revision_number`、`action`（`create_mask_revision`/`save_mask_revision`/`confirm_mask`/`unconfirm_mask`/`refine_mask`/`update_mask_class`/`update_mask_revision`/`deactivate_mask`）、`before`/`after` JSON、`note` | `mask_history_no_update` / `mask_history_no_delete` |

分离记录：

- **原始检测框**仍在 `runs` / `raw_predictions`，只追加；分割记录仅通过 `run_id + prediction_ordinal` 关联并在 `segmentations.detection_box` 留存所用提示框。
- **模型预测掩码**：`segmentations.raw_mask_path`（`masks/model/<原图sha12>/<segmentation_id>.png`），每个提示结果都保留，包括交互式点/框引导的 SAM 输出。
- **人工修正掩码/人工版本**：`mask_revisions.human_mask_path`（`masks/human/<原图sha12>/<mask_id>/<revision_id>.png`）。本版本的“人工修正”通过正向/排除提示点、矩形框提示引导 SAM 重新生成，再经类别/名称编辑与人工确认后保存；`human_edited=true` 表示当前版本使用了交互提示或修改过类别/名称，`false` 表示直接确认/保存自动掩码副本。**当前版本不提供自由手绘像素笔刷**，人工版本是所采用/确认的模型结果副本；原始模型掩码与人工版本文件完全分开，便于审计。
- **检测分数 vs 分割质量预测 vs 人工确认**：`detection_confidence` 来自 DINO；`predicted_iou` 来自 SAM 候选预测；`mask_revisions.status` 才表示人工是否确认，三者不互相替代。自定义类别/名称修改不改写原 `segmentations` 记录。
- **裁剪**：`crops/<原图sha12>/<mask_id>/<revision_id>_tight.png` / `_context.png` / `_transparent.png`；只随版本追加，旧版本文件保留。未保存的工作掩码的实时预览由当前模型掩码在内存/缓存中即时生成，不写历史裁剪文件。
- **原图关联**：所有表与 manifest 均保存 `image_key` 与原图 SHA-256，文件路径相对实验数据目录；原图只读，从不覆盖或复制到 Git。

### 5.2 升级前备份（真实已执行）

首次打开 Task 003 旧库时在 `ExperimentStore._init_schema` 中检查 `user_version < 2` 且存在 `runs` 行，先用 SQLite 在线 `backup` 完整复制到 `experiments/vision_lab/backups/lab_before_task004_<UTC>.sqlite` 并通过 `PRAGMA integrity_check`，然后才执行新增表 DDL 并设置 `user_version=2`；再次打开不会重复备份。新库不需要备份。 

本次真实升级前实验库实际内容（2027-01-02 任务开始检查）并非只有 Task 003 最终自动运行：已有人工在实验台追加保存了 14 条 DINO 运行、6 条已确认人工标注版本（`172055`/`172108`/`172114` 各 2 版）与 11 条标注历史。升级备份与验收后核对：

| 数据 | 升级前备份中 | Task 004 验收后真实库 |
| --- | ---: | ---: |
| DINO 运行 | 14 | 18（验收新增 4 条扩展词表运行，原 14 条保留） |
| 人工标注版本 / 历史 | 6 / 11 | 6 / 11（未改动） |
| SAM 原始分割记录 `segmentations` | 表不存在 | 34 |
| 掩码版本 `mask_revisions` | 表不存在 | 34（全部草稿，0 已确认） |
| 分割历史 `mask_history` | 表不存在 | 34 |

实际保留的升级前备份：`experiments/vision_lab/backups/lab_before_task004_20270102T035832431349Z.sqlite`（176,128 字节，完整性 ok，含 14 条运行、6 条标注，不含 Task 004 表）；另有一份首次尝试备份 `lab_before_task004_20270102T033017061492Z.sqlite` 内容相同。实验库与备份均已忽略，不提交。 

### 5.3 后续识别接口

`SegmentationService.list_recognition_objects(image_key=None, only_confirmed=True)`（以及批量 ZIP `manifest.json`）返回：

`object_id`(mask_id)、`revision_id`/`revision_number`、`image_key`/`image_sha256`/`is_demo`、`category`/`label`、`human_confirmed`/`human_edited`、`detection_confidence`、`predicted_iou`、`segmentation_id`/`auto_segmentation_id`、`source`/`run_id`/`prediction_ordinal`、`mask_bbox`、`raw_model_mask_path`、`human_mask_path`、`tight_crop_path`/`context_crop_path`/`cutout_rgba_path`、`prompt`（正/负点、框）、`model`、`note`。默认只暴露已人工确认且 active 的版本；不会调用多模态模型或进行身份关联。真实库当前 0 个已确认掩码，因此默认接口返回空；`only_confirmed=False` 可查看 34 个草稿。

## 6. 真实四图验收结果

### 6.1 产物与流程

验收脚本对 `172038`、`172055`、`172108`、`172114` 四张真实照片复制/引用原图（只读），执行：加载并预热 DINO+SAM → 每图新建扩展词表运行 → 自动分割全部最终框 → 保存 34 个草稿版本（不确认）→ 生成原始检测框叠加图、逐物体分割轮廓图、模型掩码 PNG、三类原分辨率裁剪 PNG、每图透明抠图总览、清单/CSV/摘要。产物在已忽略的：

- `experiments/vision_lab/exports/task004_acceptance/`：`acceptance_summary.json`、`acceptance_manifest.json`、`objects.csv`，四张图片各自目录（每图约 37–62 个文件，合计约 272 MB，含满分辨率对比图；含私人画面片段，禁止提交/上传）。
- `experiments/vision_lab/masks/model/`：34 个原始 SAM 掩码（满分辨率灰度 PNG）。
- `experiments/vision_lab/masks/human/`：34 个草稿人工版本掩码副本。
- `experiments/vision_lab/crops/`：34×3 个原分辨率裁剪（tight/context/cutout）。

每张图片目录中按对象编号保存：`NN_<类别>_分割轮廓.jpg`、`NN_<类别>_模型掩码.png`、`NN_<类别>_原始矩形裁剪.png`、`NN_<类别>_扩展12%裁剪.png`、`NN_<类别>_透明背景抠图.png`，以及 `<图片名>_原始检测框.jpg`、`<图片名>_透明抠图总览.jpg`。所有对象均为真实模型输出，无人为描边或修改掩码。

### 6.2 逐项重点验证结论（人工目视真实产物）

| 验收重点 | 实际情况 |
| --- | --- |
| 1. 倾斜机械键盘沿实际轮廓分割 | **总体良好**。`172108` 斜放键盘轮廓完整；`172114` 左下机械键盘及笔记本自带键盘分别成掩码，轮廓贴合键帽/外框；`172038` 横向机械键盘、`172055` 竖向键盘也沿机身外轮廓分割。局部限制：`172114` 键盘左缘包含少量彩色反光/线材边缘，`172108` 键盘底缘带少量灯带阴影；不是像素级完美但明显优于矩形框。 |
| 2. 键盘裁剪排除旁边眼镜和桌面 | **透明抠图与轮廓良好**。`172038` 键盘抠图只保留键盘机身（3696×1338），眼镜、耳机盒与紫色桌面透明；`172055` 键盘抠图（1230×3532）排除相邻眼镜与桌面；`172108`/`172114` 同样基本只留键盘。**原始矩形裁剪**（如 172038 为 3707×1315）仍含框内少量桌面/相邻物边缘，这是矩形框固有属性；要无背景请使用透明抠图或轮廓。 |
| 3. 白色耳机盒能否独立提取 | **掩码/抠图能力强，但自动类别仍错误**。DINO 仍把白盒称为“鼠标”；SAM 凭框在该位置生成非常干净的白盒 RGBA 抠图：`172038` 525×616、`172055` 585×495、`172108` 462×337、`172114` 279×298，无桌面。浏览器 E2E 中在 `172114` 手动框选白盒、类别选耳机盒，独立得到 281×303 RGBA（质量预测 0.98）并人工确认保存；证明可独立提取并纠正类别。自动流程尚未自动纠正该误分类。 |
| 4. 眼镜等细长、中空物体分割 | **总体可用，但最依赖成像条件**。`172038` 眼镜 1500×440 质量预测 0.835，镜框/镜片轮廓与镜片内桌面透明保留较好；`172055` 745×1308（0.916）与 `172114` 801×523（0.799）斜放眼镜也较完整；`172108` 554×1118（0.906）只较好取出下半/一侧镜片与镜框，上半镜片/镜桥明显缺失。镜片反光、与桌面颜色接近及细金属框会造成断裂；质量预测高不等于轮廓完整。 |
| 5. 笔记本和显示器分别提取 | **部分成功，类别标签不可靠**。`172114` 笔记本一体掩码（1663×2508，0.983）非常干净（屏幕+键盘+触控板），笔记本键盘另被单独识为 `keyboard`；同图外部显示器掩码（3841×739，0.978）只包含屏幕亮部/条带，轮廓不完整。`172108` 两张屏幕被分离成两个不同掩码，但 DINO 把左侧外接屏标为“笔记本电脑”、把另一屏幕标为“显示器”，类别互换/错误；掩码形状各自贴合可见屏幕。`172038`、`172055` 的“笔记本电脑”是 DINO 低分误检（0.330/0.443），SAM 只能把误检框内桌面/桌面上的键盘眼镜一起分割（172038 近整图背景 4096×3062，质量预测仍 0.928），属无效对象。 |
| 6. 点击修正错误分割 | **真实模型上通过**。浏览器 E2E 真实点击 `172038` 白盒掩码（初始被标鼠标）添加正向点 `(0.23, 0.35)`、右键桌面添加排除点 `(0.52, 0.20)`，质量预测 0.987→0.988→0.988，掩码面积随之变化，保存为人工修正版本（`human_edited=true`）；`172114` 用矩形框独立提取白盒并确认保存。对极低分误检（如 172055 的“笔记本电脑”）仅靠点提示难以凭空生成真实物体，应删除误检或重画正确框。 |
| 7. 保存并重新加载恢复 | **通过**。浏览器 E2E 保存 `172038` 7 个对象、`172114` 13 个对象并整页刷新后，恢复各图掩码数量、人工确认状态、已移除/新增状态、正负提示点、质量与类别、三类裁剪预览与下载；原始 DINO 4 条运行与 34 个自动工作掩码不受影响。未保存工作区在整页刷新后会回到最近保存版本（原始 SAM 推理仍在库中）。 |
| 8. DINO 与 SAM 配合运行显存 | 实测 **combined peak allocated 2022.524 MiB / reserved 2334.0 MiB**（RTX 5060 Laptop 8 GB，两模型同进程同时加载，四图全流程）；详见 2.3。 |

### 6.3 其余失败/误报案例（真实六类扩展输出的低分噪声）

自动分割共 34 个掩码全部是草稿；其中并非 34 个都是真实物体。除了上面已列的误检，还包括：

- `172055`：DINO 的“耳机盒 0.321”落在眼镜上，SAM 把同一副眼镜又分割一次（745×1339，0.919）；“手机 0.370”其实是显示器/支架边缘条带（394×2078）；“线缆 0.334”一个掩码同时包含黑/白两根交叉线，轮廓混杂。 
- `172114`：低分“音箱 0.677”抠图混入紫光键帽与线缆；“音箱 0.319”为边缘小区域；低分“手机 0.316”把发光键盘/圆形设备一同框入；而 `172114` 的“线缆 0.308”和“耳机盒 0.302”两个高度重叠的误检框产生几乎相同的碎裂深色线材掩码（0.577/0.576），既不是耳机盒也不是完整线缆，必须删除/重做。
- `172108`：低分“音箱 0.339”实际是白色椭圆盒/其他物体，类别错误；“线缆 0.306”在深色桌面/阴影中掩码碎裂（质量预测 0.630 为四图最低），抠图仅零散线片段。 
- `172038`：低分“显示器 0.342”只取到右上支架/边框一小块（1885×372）；“线缆”掩码基本合理但可能只覆盖线缆局部，具体以轮廓为准。 
- **根因**：SAM 只负责在给定提示下分割“框/点所在区域”，不会修正 DINO 的类别错误或低分框语义；因此“分割质量预测分数高”可与“类别/检测框错误”同时出现。低阈值 0.30 的召回型检测产生的新类别低分噪声会原样传递到分割结果。人工确认前必须逐图检查；后续可通过更高检测阈值、词表提示优化或人工框选纠正。

### 6.4 最终真实实验库状态（未伪造任何指标）

- Task 004 验收产物已写入独立真实实验库 `experiments/vision_lab/lab.sqlite`：DINO 运行 18 条（原有 14 + 4 条验收扩展）；原有 6 条已确认人工框标注与 11 条历史未修改；`segmentations` 34 条；`mask_revisions` 34 条（**全部 draft，confirmed=0**）；`mask_history` 34 条；模型掩码/人工副本/裁剪文件各 34 份已落盘。 
- 因真实库没有**人工确认的掩码**或像素级真值，**没有计算也没有声称任何真实分割 IoU、精确率、召回率或 F1**。`objects.csv` 中的 `predicted_iou_quality` 仅为 SAM 模型质量预测，`human_confirmed` 全为 False；`acceptance_summary.json.totals.evaluation_note` 明确说明。`list_recognition_objects(only_confirmed=True)` 真实库返回 0 条；`only_confirmed=False` 返回 34 条草稿。
- 真实库已有 Task 003 人工框标注是检测框真值，不是本任务的掩码真值，故不混用于分割精度计算。

## 7. 自动化测试与浏览器交互测试

### 7.1 自动化测试

主环境（无 torch，真实 SAM 集成测试跳过）：

```powershell
cd E:\Peojects-E\ChronoSpace
.\.venv\Scripts\python.exe -m pytest -q
```

视觉环境（真实模型集成必须用 `--noconftest`，因主 `conftest.py` 依赖主应用 python-dotenv）：

```powershell
$env:PYTHONPATH = "src"
.\.venv-vision\Scripts\python.exe -m pytest -q --noconftest `
    tests\test_vision_lab_integration.py tests\test_vision_lab_core.py `
    tests\test_vision_optimization.py tests\test_vision_taxonomy.py `
    tests\test_task004_integration.py tests\test_task004_core.py
```

Task 004 测试覆盖：

- `tests/test_task004_core.py`（4 项，主/视觉环境均可跑）：原分辨率三类裁剪/保持宽高比/透明孔洞 alpha、RGBA 遮罩轮廓叠加、EXIF 方向 6 坐标映射、归一化校验、Task 003 旧库升级备份只发生一次且旧表行完整、追加式 `segmentations`/`mask_revisions`/`mask_history` 与触发器拦截、草稿→确认→移除 tombstone、人工版本/原始模型掩码互不覆盖、实时裁剪、ZIP manifest 与确定性、识别接口、裁剪文件保留。
- `tests/test_task004_integration.py`（1 项，仅视觉环境真实模型）：真实 DINO 扩展词表检测 → 真实 SAM 自动分割全部框；SAM 惰性加载/只加载一次、每图只编码一次且后续框 `cached_embedding=true`/`encode_ms=0`、原分辨率掩码尺寸、重复自动分割跳过；真实正点+负点交互修正命中嵌入缓存；保存/重载后版本、确认状态、提示点一致；人工版本/裁剪文件、确定性 ZIP、识别接口仅返回确认对象；检测/标注数据未被改动。视觉环境实测约 40 秒。

本次最终结果见第 8 节；测试只用临时数据库/临时图片，不写真实库或主库。

### 7.2 浏览器 E2E（Chrome + Playwright，实际交互）

脚本 `.tmp/e2e_task004.py`（已忽略）在隔离临时实验库 `.tmp/t4_e2e_final_data/`、隔离端口 `8504` 上运行真实 Streamlit 页面与真实模型，全部通过、无页面异常/console error。实际步骤与结果：

1. 选扩展 14 类词表 → 运行全部 4 图 DINO（模型加载 1 次）。
2. 切换「实例分割与裁剪」→ 单框自动分割（首个眼镜框）得到 1 个掩码（SAM 加载 1 次）。
3. 自动分割全部图片：新增 33、跳过已有 1，共 34；切换图片确认 `172055` 工作区有 8 个掩码，再切回。
4. 画布「仅选中」只显示 1/7 个遮罩；遮罩/轮廓/矩形框显隐切换生效；滚轮放大（约 128%）、平移工具拖动；触发 Python 重跑（切换选择）后缩放比例/平移变换/工具偏好保持不变；「适应」恢复 100%。
5. 画布点选白盒（DINO 仍标鼠标）→「重新分割」来源 `interactive_box` →「重置」来源恢复 `auto_box` → 中文类别下拉选择「耳机盒（earbuds_case）」、应用后列表与预览自动变为 `耳机盒 · earbuds_case`、中文名称自动匹配。
6. 「点提示」左键点白盒得到正向点 1（来源 `interactive_points_box`）；右键桌面得到排除点 1；质量预测 0.987→0.988→0.988，掩码面积随之变化；工具在多轮点击后保持选中；`Ctrl+Z` 撤销最后一次右键点（回到正向 1/排除 0），再右键恢复；标记人工确认。
7. 切到 `172114`：选新类别「耳机盒（earbuds_case）」→「新建独立物体（清除当前选择）」→画框工具拖框白盒 → 新掩码 13，来源 `interactive_box`，检测置信度显示“无（交互式独立分割）”，质量预测 **0.98**；单独下载三类裁剪：tight **283×304**、context **349×377**、cutout **281×303 RGBA**（alpha 范围 0–255）；确认并保存 172114（13 个对象，1 个手工确认 + 12 草稿）。
8. 切回 `172038` 保存 7 个对象（1 个已确认修正白盒 + 6 草稿）；生成并下载当前图片批量 ZIP：**60.8 MiB、36 个文件**（7×5 + manifest）、7 个对象；manifest 含确认状态、正负提示点 `[[0.23,0.35]]` / `[[0.52,0.20]]`。
9. 整页刷新后重进分割模式：`172038` 恢复 7 个掩码、已确认 1、与已保存一致；选中耳机盒后正向点 1/排除点 1、人工确认“是”、裁剪预览三类与画布提示点恢复。切到 `172114` 恢复 13 个掩码、已确认 1；选中第 13 个手工耳机盒，检测置信度“无（交互式独立分割）”、人工确认“是”、裁剪预览恢复。
10. 「标注历史」页显示「实例分割掩码版本与修改历史」「分割操作级历史」两个实际数据表；无页面/控制台错误。

临时库 E2E 结果（非真实人工评测）：4 条 DINO 运行；39 条原始 SAM 记录（含点/框尝试）；20 个已保存版本（172038 7 个 + 172114 13 个，其中 2 个已人工确认，其余草稿）；20 条掩码历史。截图 `.tmp/t4_e2e_history.png`、`.tmp/t4_e2e_image1_refined.png`、`.tmp/t4_e2e_image4_manual_earbuds.png` 等（均忽略，不上传）。

## 8. 运行命令与测试结果

```powershell
cd E:\Peojects-E\ChronoSpace

# 一键部署/补齐视觉环境与两个本地模型
powershell -ExecutionPolicy Bypass -File .\setup_vision.ps1
.\.venv-vision\Scripts\python.exe check_environment.py --strict-gpu

# 启动实验台（独立 .venv-vision + 独立实验库；默认 http://127.0.0.1:8503）
powershell -ExecutionPolicy Bypass -File .\start_vision_lab.ps1
# 可选：-Port 8503 -Device auto|cpu|cuda -DatasetDir <dir> -LabDataDir <dir> -NoBrowser

# 四张真实照片分割/裁剪验收（使用真实实验库；首次升级自动备份；会追加验收 DINO 运行与 34 个草稿）
$env:PYTHONPATH = "src"
$env:HF_HUB_OFFLINE = "1"; $env:TRANSFORMERS_OFFLINE = "1"
.\.venv-vision\Scripts\python.exe scripts\run_task004_acceptance.py

# 自动化测试
.\.venv\Scripts\python.exe -m pytest -q
$env:PYTHONPATH = "src"
.\.venv-vision\Scripts\python.exe -m pytest -q --noconftest `
    tests\test_vision_lab_integration.py tests\test_vision_lab_core.py `
    tests\test_vision_optimization.py tests\test_vision_taxonomy.py `
    tests\test_task004_integration.py tests\test_task004_core.py
```

测试最终结果（定稿前最后一次实际运行；日志 `.tmp/pytest_task004_main.log` / `.tmp/pytest_task004_vision.log`，均已忽略）：

- 主环境 `.venv`：**187 passed, 2 skipped**（2 个 skip 为主环境无 torch 的 Task 003 / Task 004 真实视觉集成模块；187 = Task 003 时点 183 + Task 004 核心纯逻辑 4）。
- 视觉环境 `.venv-vision`：Task 003 测试 78 项 + Task 004 核心 4 项 + Task 004 真实集成 1 项 = **83 passed**（含真实模型约 44 秒）。
- 真实 `scripts/run_task004_acceptance.py` 退出码 0；四图 34 框/34 掩码；验收摘要与产物完整。
- 浏览器 E2E `.tmp/e2e_task004.py` 全部步骤通过，无 page errors / console errors。
- CPU 备用模式真实探测通过。

> 注：若复跑环境不同（缺模型文件、无 GPU、缺少真实照片），skip/fail 情况以对应日志为准。

## 9. 已知限制、失败案例与后续建议

1. **自动类别错误未修复**：四个白盒仍被 DINO 称为 `mouse`（SAM 分割正确）；`172108` 屏幕类别互换；`172114` 外部显示器掩码不完整；`172055` 眼镜被同时误检为 `earbuds_case`；`172114` 多条低分误检产生重复/碎裂掩码。已通过人工点选/框选/改类解决的操作流程存在并被 E2E 验证，但自动结果在人工确认前不能当作真实物体清单。
2. **SAM 质量预测不是人工准确率**：`172038` 的“笔记本电脑”错误背景掩码仍给出 0.928；`172114` 不完整显示器 0.978；碎裂线缆有 0.630。不要把 `predicted_iou` 当作正确率或用于自动确认。
3. **细框/中空物体仍受反光与细线影响**：`172108` 眼镜上半部分缺失，`172114` 低分线缆断裂；如要更好结果需人工多点、重新画框或后续研究更强模型/后处理；本阶段未训练/微调。
4. **无自由手绘像素笔刷**：人工修正掩码通过提示点、排除点、框提示引导 SAM 重新生成，再保存为独立人工版本；不支持直接手绘涂改像素级掩码。如验收必须像素级手工涂画，需下一阶段在画布组件增加笔刷与掩码增量传输。
5. **极低分误检的框引导极限**：SAM 不能修复 DINO 语义错误；`172038`/`172055` 的“笔记本电脑”框指向整片桌面/其他物体，点提示无法变出真实笔记本。建议提高检测阈值/调整自定义提示词，或在实验台删除误检掩码并新建正确框。
6. **性能/存储**：原分辨率 PNG 裁剪较大（34 个对象 `crops` 约百 MB 级，7 对象 ZIP 60.8 MiB）；批量 ZIP 按需生成，全部 34 个对象可能较大、生成需数秒到更久。Worker 缓存最多 4 张图的嵌入（每图约 17 MB GPU）；超出后淘汰最早图像。当前服务为单进程本地实验用途，未做并发点击排队/多用户锁，Streamlit 单次 rerun 串行执行。 
7. **无真实分割精度指标**：真实库 34 个掩码全为草稿（无人工确认），不得计算/宣称真实 IoU/P/R/F1；`predicted_iou` 只是模型质量估计。需要团队在实验台逐对象确认/修正后，未来可基于 `mask_revisions` 扩展真实分割评测，但目前未实现该指标。
8. **范围约束**：未接入主应用业务/数据库/主界面；未训练/微调；未接 Qwen 等多模态模型；未做特征提取/身份关联算法（仅预留 `list_recognition_objects` 与 ZIP manifest）；未上传照片；未自动提交 Git。主应用 `identifier.sqlite` 等原有用户文件未触碰。

## 10. 故障排查

| 现象 | 处理 |
| --- | --- |
| 启动提示 SAM 权重缺失 / 分割报 `本地 SAM 模型不完整` | 运行 `setup_vision.ps1` 或 `scripts/download_sam_model.py`；检查 `models/sam2.1-hiera-tiny/` 下 4 个必需文件；或设置 `CHRONOSPACE_SAM_MODEL_DIR` |
| 分割按钮无反应/无掩码结果 | 先检查是否已选中图片并运行 DINO；自动分割需要该图有 DINO 运行；查看页面顶部 Flash 错误 |
| 首次点击很久才返回 | 首次会加载 SAM 并预热 CUDA（冷启动可能数秒）；之后图像特征缓存启用，每图仅第一框编码一次。若使用 `cuda` 强要求但不可用会报错；`auto`/`cpu` 可回退 CPU |
| 想撤销但没反应 | 右侧「撤销」/组件内 `Ctrl+Z` 仅撤销工作区上一步；保存后的版本不会被删除，可在「标注历史」查看；如果焦点不在画布 iframe，先点一下画布工具栏再按 Ctrl+Z |
| 下载 ZIP 按钮报错或取消 | 先确认已保存 active 掩码且页面出现「下载裁剪与掩码 ZIP」；本版本按需生成 ZIP，同一版本字节稳定；若生成期间保存版本变化，token 使旧缓存失效，请重新点「生成批量导出包」 |
| 保存失败/数据库 locked | 实验台同一时间只应由一个本地浏览器会话操作；关闭重复打开的旧实验台会话/进程后重试；不要手动修改实验库触发器表 |
| 想恢复升级前状态 | 停止实验台服务，备份当前 `experiments/vision_lab/lab.sqlite` 后，用 `backups/lab_before_task004_*.sqlite` 覆盖实验库并删除 `-wal/-shm`（仅实验库，绝不动主库）；本任务未执行过回滚真实库 |

## 11. 相关文档

- Task 003 实验台操作、词表/检测评测：[vision_lab.md](vision_lab.md)
- Task 002 Grounding DINO 部署与输出：[vision.md](vision.md)
- 项目总体架构与边界：[architecture.md](architecture.md)
- 路线图与后续规划：[roadmap.md](roadmap.md)
- 开发记录与 AI 使用记录：[development_log.md](development_log.md)、[ai_usage_log.md](ai_usage_log.md)
- 实验数据说明：[experiments/README.md](../experiments/README.md)
