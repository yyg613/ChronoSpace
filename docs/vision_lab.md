# 视觉识别实验台：识别优化、人工标注与可信评测（Task 003）

> **Task 004 更新（2027-01-02）**：本页描述的独立实验台新增「**实例分割与裁剪**」工作模式：本地 SAM 2.1 Tiny、DINO 框自动/单框/批量分割、交互式正/负提示点与矩形框、缩放平移画布、三类原分辨率裁剪（原始框/扩展 12%/透明 RGBA）、追加式掩码版本/人工版本与导出、数据库升级前备份。完整部署、数据表、真实四图验收结果、耗时显存、E2E 与失败案例见 [segmentation.md](segmentation.md)。Task 004 启动验收时实际实验库已包含 Task 003 之后人工新增保存的 14 条检测运行、6 条已确认框标注与 11 条历史（本页第 8 节“8 条运行、无人工确认标注”是 Task 003 验收时点的记录）；Task 004 已先完整备份再用新表兼容升级，原标注未改动；分割掩码仍全部为草稿，真实库不生成任何分割精度或新的检测指标宣称。
>
> 页面「标注工作台」顶部现在可切换「检测标注 / 实例分割与裁剪」；下方第 3–8 节为 Task 003 检测标注/评测模式说明，分割模式说明见 [segmentation.md](segmentation.md)。「标注历史」页已同时显示检测人工版本历史与分割掩码版本/操作历史。

## 1. 交付概览

Task 003 在 Task 002 已有本地 Grounding DINO Tiny 模型与独立 `.venv-vision` 环境之上，新增**完全独立于主应用界面、业务数据库和 Streamlit 主页面**的视觉识别实验台，入口为 [vision_lab.py](../vision_lab.py)，一键启动脚本为 [start_vision_lab.ps1](../start_vision_lab.ps1)。

本阶段实际完成：

- 可编辑识别词表：内置**原始词表（8 类）**、**扩展词表（14 类）**，并可在界面增删改类别代码、中文名称、英文提示词，保存为自定义词表；
- 动态检测框阈值、文本阈值、同类别 NMS 开关与 IoU 阈值；配置随每次运行快照保存；
- 批量推理：同一进程内模型权重只加载一次；
- 独立交互式标注画布（Streamlit 自定义双向组件）：显示检测框、中文类别、置信度；鼠标拖拽绘制新框、拖动框体移动、拖动四角/边调整大小、点选、Delete 删除；
- 右侧人工纠错：修改中文名称与类别、精确修改 `x1/y1/x2/y2`、删除错误/重复框、新增人工框、上一张/下一张、载入某次原始预测、重新加载已保存标注；
- 模型原始预测、人工标注版本、人工修改历史、模型/词表/参数快照分别保存；**原始预测和标注历史只追加，数据库触发器禁止修改/删除**；
- 仅基于人工确认的真实标注计算 Precision、Recall、F1、各类别误检/漏检，同类别 IoU ≥ 0.5 一对一贪心匹配；未确认、演示图片、与当前图片哈希不一致的数据不计入；没有确认真实标注时绝不生成任何准确率指标；
- 不同词表/阈值/NMS 配置的对比、逐图耗时/峰值显存、各类别明细与 CSV 导出；
- 修复合成演示图片在推理输出中被标成真实数据的问题：`test_inference.py` 与实验台均按路径/内容 SHA-256 判定 `is_demo`，实验台更将演示图片排除在真实指标之外；
- 自动化测试与浏览器端到端实测（详见第 9–10 节）。

**明确未做**：未修改主应用核心业务、主数据库或主页面；未训练、未微调、未替换 Grounding DINO Tiny；未上传任何照片；未自动提交或推送 Git；未引入任何付费 API。

## 2. 新增文件与独立边界

| 文件 | 作用 |
| --- | --- |
| `vision_lab.py` | 独立 Streamlit 实验台入口（三栏标注工作台 + 实验分析 + 标注历史） |
| `start_vision_lab.ps1` | 一键启动实验台（只使用 `.venv-vision`，默认 `http://127.0.0.1:8503`） |
| `src/chronospace/vision_lab/frontend/index.html` | 自包含交互式画布组件（HTML/CSS/JS，无外部 CDN，离线可用） |
| `src/chronospace/vision_lab/vocabulary.py` | 内置/自定义词表、校验、别名与颜色 |
| `src/chronospace/vision_lab/storage.py` | 独立实验 SQLite 库、只追加表与不可变触发器 |
| `src/chronospace/vision_lab/evaluation.py` | 同类别 IoU ≥ 0.5 一对一匹配、P/R/F1、逐类误检漏检 |
| `src/chronospace/vision_lab/reporting.py` | 配置对比、逐类指标、原始运行记录的 CSV 导出 |
| `src/chronospace/vision_lab/service.py` | 图片扫描、模型单次加载与动态参数推理、标注版本、评测编排 |
| `scripts/run_vision_lab_experiments.py` | 命令行批量运行指定配置并导出真实记录（用于本次原始/扩展词表验收） |
| `tests/test_vision_optimization.py` | 扩展词表、NMS、演示来源判定测试 |
| `tests/test_vision_lab_core.py` | 词表、不可变存储、评价指标、CSV、假检测器服务编排测试 |
| `tests/test_vision_lab_integration.py` | 真实模型集成测试（仅在视觉环境运行） |
| `src/chronospace/vision/postprocess.py` | 同类别 NMS、被抑制框审计元数据（纯 Python） |
| `src/chronospace/vision/provenance.py` | 演示/真实图片来源判定（路径 + 内容 SHA-256） |

对 Task 002 的增量修改：

- `vision/taxonomy.py`：保持原 `TARGET_CLASSES`（8 类）与 `DEFAULT_TEXT_PROMPT` 语义，新增 `EXTRA_TARGET_CLASSES`、`EXTENDED_TARGET_CLASSES`、`EXTENDED_TEXT_PROMPT`、`build_text_prompt`；
- `vision/detector.py`：支持运行时 `box_threshold` / `text_threshold` / `nms_iou_threshold`、`set_vocabulary()` 无需重载模型切换词表；`DetectionOutcome` 增加 NMS 前候选及 kept/included/suppressed 元数据；
- `vision/taxonomy.convert_predictions` 支持 `max_detections=None`；`test_inference.py` 增加 `--nms-iou`、`--no-nms`，并按来源写 `is_demo`；
- `requirements-vision.txt` 新增 `streamlit==1.69.0`、`pandas==3.1.2`、`pytest>=8,<10`；`check_environment.py` 增加 streamlit / pandas 检查；
- `.gitignore` 新增 `experiments/vision_lab/`（实验库、原始预测、标注、历史与导出均不提交）。

**与主应用隔离的证据**：实验台不导入主应用的 `ApplicationContainer`、`Settings`、SQLAlchemy 模型或主库路径；数据只写入 `experiments/vision_lab/lab.sqlite`（或 `CHRONOSPACE_LAB_DATA_DIR` 指定目录），图片只从数据集目录读取。`experiments/vision_lab/`、`experiments/datasets/`、`experiments/results/`、`.venv-vision/`、`models/` 均在 `.gitignore` 中。

## 3. 启动与部署

### 3.1 环境准备

Task 002 已经创建 `.venv-vision` 并下载模型；Task 003 需要在视觉环境安装 Streamlit、pandas、pytest。可在项目根目录重新运行一键脚本（会复用已安装的 PyTorch 与本地模型）：

```powershell
cd E:\Peojects-E\ChronoSpace
powershell -ExecutionPolicy Bypass -File .\setup_vision.ps1
```

新机器首次部署同样只需先完成 Task 002 的 [setup_vision.ps1](vision.md) 流程；当前环境实测依赖见 [requirements-vision.lock.txt](../requirements-vision.lock.txt)，包括：

```text
torch==2.7.1+cu128    torchvision==0.22.1+cu128    transformers==4.57.6
tokenizers==0.22.2    safetensors==0.8.0          huggingface-hub==0.36.2
streamlit==1.69.0     pandas==3.1.2               Pillow==12.3.0
pytest==9.2.0
```

### 3.2 一键启动实验台

```powershell
cd E:\Peojects-E\ChronoSpace
powershell -ExecutionPolicy Bypass -File .\start_vision_lab.ps1
```

启动后打开 `http://127.0.0.1:8503`。可选参数：

```powershell
# 不自动打开浏览器（服务器/自动化验收）
powershell -ExecutionPolicy Bypass -File .\start_vision_lab.ps1 -NoBrowser -Port 8503

# 强制 CPU 备用模式
powershell -ExecutionPolicy Bypass -File .\start_vision_lab.ps1 -Device cpu

# 使用其他数据集或实验数据目录（绝不触碰主库）
powershell -ExecutionPolicy Bypass -File .\start_vision_lab.ps1 `
    -DatasetDir "D:\Photos\desk_test" -LabDataDir "E:\ChronoSpaceLabData"
```

等价的直接命令（必须用 `.venv-vision`，不是主应用 `.venv`）：

```powershell
.\.venv-vision\Scripts\python.exe -m streamlit run vision_lab.py --server.address 127.0.0.1 --server.port 8503
```

常用环境变量：`CHRONOSPACE_LAB_DATASET_DIR`（图片目录，默认 `experiments/datasets/desktop`）、`CHRONOSPACE_LAB_DATA_DIR`（实验库目录，默认 `experiments/vision_lab`）、`CHRONOSPACE_LAB_DEVICE`（`auto`/`cpu`/`cuda`）。启动脚本会设置离线环境变量并保持模型只从本地加载。

## 4. 页面操作指南

页面顶部为品牌标题与三个标签页：**标注工作台 / 实验对比与分析 / 标注历史**。「标注工作台」最上方可切换模式：**检测标注**（本节以下为 Task 003 检测标注说明）或 **实例分割与裁剪**（Task 004，见 [segmentation.md](segmentation.md)）。

### 4.1 左栏：模型、阈值、词表和图片列表

1. **检测框置信度阈值**：默认 0.30（0.05–0.95，步长 0.01）；**文本匹配阈值**：默认 0.25。
2. **同类别 NMS**：默认启用，IoU 阈值默认 0.45（0.10–0.95，步长 0.05）；取消勾选即关闭 NMS。仅当两个框类别相同且 IoU **大于**阈值时抑制较低置信度框，不同类别不互相抑制。
3. **识别词表**：下拉选择“原始词表（8类）”“扩展词表（14类）”或已保存自定义词表。下方 `data_editor` 可直接改单元格、点 `＋` 加行、勾选行删除。改动即时在界面生效，但只有点击“更新当前词表/另存为自定义词表”才持久化；校验失败会显示中文原因并禁用推理。
4. **运行当前图片**：对当前选中图片生成一个新的只读模型运行记录（`run_id`），加载模型一次并预热后计时推理；右侧“模型原始检测”切换显示该运行。
5. **运行全部图片**：对数据集内全部图片批量推理；同一配置共享 `config_id`，整个过程模型权重只加载一次。
6. **图片列表**：点击切换；标记 `✓` 已确认、`◐` 草稿、`○` 未标注、`*` 当前会话有未保存修改；演示图片带 `DEMO`。未保存的会话修改在切换图片时保留（仅当前浏览器会话）；要跨页面刷新保留必须保存。

### 4.2 中栏：交互式大图画布

- 画布显示当前工作标注（**不是**原始预测的副本地图）：每个框带类别颜色、中文标签，模型来源框带置信度分数；人工新画框无分数。
- **鼠标拖拽空白处**：绘制新框；松开时若宽高不足 0.012（归一化）则视为误触不创建。新框默认采用当前选中框的类别，否则采用词表第一类；创建后自动选中，可在右侧改类别/名称。
- **拖动框内**：移动整框（保持大小并限制在图像内）。
- **拖动选中框的 8 个控制点**：调整大小/位置，最小边 0.004；保证不越界、不反转。
- **点击框体/右侧列表**：选中该框，显示拖拽手柄。
- **Delete/Backspace**：删除选中框（焦点不在输入框时）。
- 画布下方：**上一张 / 下一张** 循环切换（显示“第 x / 4 张”）。
- 画布交互在浏览器本地完成拖拽预览，仅在松开鼠标产生有效变化时与 Python 同步；画布只发送当前工作标注清单，不修改原图、不覆盖原始预测。

### 4.3 右栏：原始检测、人工纠错与保存

1. **模型原始检测**（只读）：
   - “查看模型运行”下拉可按时间/配置查看该图片历次运行；
   - 显示原始候选数、NMS 抑制数、最终数、推理耗时、峰值显存、运行 ID、配置；
   - 列出最终保留框的中文标签、类别代码、置信度、归一化坐标、模型原始短语；
   - “NMS 抑制的候选”折叠区展示被抑制框及抑制它的候选序号和 IoU；
   - **载入该运行预测为标注起点**：把该运行的最终预测复制到当前工作标注（记为一次未保存修改，原始记录不变）。
2. **人工标注结果**：
   - 列表显示每个工作框，点击选中；
   - 选中后编辑表单可修改**类别**、**中文名称**和 `x1/y1/x2/y2`（归一化 0–1），点击“应用修改”。若只改类别而未改名称，会自动采用新类别的词表中文名；同时改名称则保留自定义名称；
   - “删除选中框”：从工作标注移除并记录待保存修改；原始预测不受影响；
   - “新增空白框”：在中心创建一个默认大小人工框，再用画布/表单调整；
   - “重新加载已保存标注”：放弃当前未保存修改，重新读取该图片最新已保存版本；若从未保存则清空工作区。
3. **保存**：
   - “保存为草稿”：追加新版本，状态 `draft`；**不计入指标**；
   - “保存并确认为人工标注”：追加新版本，状态 `confirmed`；之后才可作为真实标注参与评测；
   - 两者都只向 `annotation_revisions` 与 `annotation_history` 追加，不修改旧版本、不删除历史、不写模型原始预测表。保存说明可选，写入版本与历史。
   - 重要规则：一旦在已确认版本上再次保存草稿（或保存修改后选择草稿），**最新版本变为 draft**，指标会暂时排除该图片，直到重新“保存并确认为人工标注”。`r1/r2/...` 所有旧版本永久保留。
4. 表单下方显示“最近人工修改历史”。

### 4.4 实验对比与分析

- 顶部统计真实照片数、已确认人工标注照片数、已运行配置数、原始运行数、可计算指标配置数。
- **配置对比表**：每个配置一行：配置名、词表、类别数、阈值、NMS、运行图片数、参与评测图片数、Precision/Recall/F1、TP/FP/FN、平均推理耗时、最大峰值显存、状态。没有任何确认标注时，P/R/F1/TP/FP/FN 显示“—”，状态“待人工确认真值”。
- 三个下载按钮：
  - `vision_lab_config_comparison.csv`：全部配置；未确认配置的指标单元格为空；
  - `vision_lab_per_class_metrics.csv`：仅已评测配置的各类别 TP/FP/FN/P/R/F1；无评测时按钮禁用（空表头导出文件不包含任何指标行）；
  - `vision_lab_raw_runs.csv`：只读原始运行记录与耗时/显存（不是准确率）。
- 选择配置查看：各类别误检/漏检表、原始检出计数（明确标注不是 TP/FP 或准确率）、逐图评测与推理耗时/峰值显存、排除统计（未确认、演示、缺少运行、过期运行）。
- “全部原始运行记录”折叠区显示每次运行的时间、图片、真实/演示、配置、候选数、NMS 抑制数、最终数、耗时、显存、run_id。

### 4.5 标注历史

- 版本表：图片、版本号、确认状态、保存时间、框数、修改记录数、来源运行、保存说明；
- 操作级历史：新增框、删除框、调整位置/大小、修改类别/名称、更新框、状态变更、保存记录。修改历史只追加。

## 5. 识别词表与优化机制

### 5.1 内置词表

**原始词表（8 类）**，与 Task 002 一致：

```text
cup. keyboard. mouse. cell phone. book. bottle. wallet. keys.
```

**扩展词表（14 类）**，在原有顺序后追加 6 类：

```text
cup. keyboard. mouse. cell phone. book. bottle. wallet. keys.
glasses. earbuds case. laptop. monitor. cable. speaker.
```

| 中文名称 | category | 英文提示词 | 后处理常用别名示例 |
| --- | --- | --- | --- |
| 水杯 | `cup` | `cup` | mug、coffee cup、teacup |
| 键盘 | `keyboard` | `keyboard` | computer keyboard |
| 鼠标 | `mouse` | `mouse` | computer mouse、wireless mouse |
| 手机 | `phone` | `cell phone` | phone、smartphone、mobile phone |
| 书本 | `book` | `book` | notebook、textbook |
| 瓶子 | `bottle` | `bottle` | water bottle、plastic bottle |
| 钱包 | `wallet` | `wallet` | purse、billfold |
| 钥匙串 | `keys` | `keys` | keychain、key ring、set of keys |
| **眼镜** | `glasses` | `glasses` | eyeglasses、spectacles、eyewear |
| **耳机盒** | `earbuds_case` | `earbuds case` | earbud case、earphone case、charging case、airpods case 等 |
| **笔记本电脑** | `laptop` | `laptop` | laptop computer、notebook computer、portable computer |
| **显示器** | `monitor` | `monitor` | computer monitor、display、desktop monitor |
| **线缆** | `cable` | `cable` | wire、cord、power cord、usb cable、charging cable |
| **音箱** | `speaker` | `speaker` | bluetooth speaker、loudspeaker、soundbar |

### 5.2 自定义词表规则

- 类别代码（category）：小写字母开头，仅 `a-z0-9_`，长度 ≤ 40，不可重复；
- 中文名称：1–60 字符，不可为空/换行；
- 英文提示词：1–80 字符，仅英文/数字/空格/连字符/撇号，送入模型前统一小写并合并空白；不可重复；
- 词表至少 1 行，最多建议不超过 20 行（受输入长度与显存影响；UI 未强制上限，极端长度可能被模型截断/变慢，需人工控制）；
- 保存时校验名称 1–80 字符且不与已有自定义词表重名；可更新/删除自定义词表，内置词表不可修改/删除（可编辑工作副本后另存为自定义）。
- 自定义词表存于实验库 `vocabularies` 表；每次运行都会把当时实际使用的全部词表行快照写入 `runs.vocabulary_json` 与 `config_json`，因此之后修改/删除自定义词表不会改变历史运行配置。
- 新增内建类别的别名仅在后处理回退（token 概率无法对齐时）使用；正常情况下仍以每个提示词 token 概率最大者选类。自定义类别的别名集合为空，仅使用其提示词。

### 5.3 动态阈值与同类别 NMS

- 每次 `run_inference` 接受独立 `box_threshold`、`text_threshold`、`nms_enabled`、`nms_iou_threshold`、`max_detections`，不改变模型权重，不需要重载模型；
- 先取模型输出所有通过框阈值的候选，按 token 概率映射类别（保留原始短语 `raw_label` 供审计），得到 NMS 前候选；
- 再按类别分组、置信度降序贪心 NMS：同类且 IoU **严格大于**阈值时抑制低置信度框；记录每个被抑制框的 `suppressed_by_ordinal` 与 `nms_iou`；
- `max_detections`（默认 50）在 NMS 后截断；NMS 前候选、NMS 保留/抑制/最终标记均存储，不删除被抑制候选；
- `config_id`（16 位 SHA-256 前缀）由模型版本/权重哈希、词表行顺序与内容、阈值、NMS 开关及阈值、最大检测数等决定；同一配置重复运行共享 ID，不同阈值或 NMS 会生成新配置行；对比表对每个配置的每张图片使用时间上最新一次运行。

### 5.4 演示数据来源修复

- `chronospace.vision.provenance.is_demo_image_path` 同时判断：路径位于 `data/samples/` 或 `data/images/demo/`，或文件 SHA-256 与合成演示图相同（复制/重命名后仍能识别）；
- `test_inference.py` 现在写出正确的 `detections.json.is_demo`（演示图为 `true`，真实照片为 `false`），并在终端显示数据性质；演示结果 notice 明确“演示数据，不是真实数据”；实测 `demo_desk_v2.png` 生成 `is_demo=True`；
- 实验台每张图片扫描时记录 `is_demo`；运行记录同样带 `is_demo`；指标计算**只取非演示真实图片**，并报告排除的演示图片数。演示图片仍可加载/标注用于演示，但不会被当作真实准确率数据。

## 6. 数据模型与不可变保证

独立实验库默认 `experiments/vision_lab/lab.sqlite`（SQLite WAL），表：

| 表 | 内容 | 可变性 |
| --- | --- | --- |
| `images` | 数据集图片 key/name/SHA-256/宽高/is_demo | 扫描元数据可更新 |
| `vocabularies` | 自定义词表 id/name/rows_json | 自定义词表可增改删 |
| `runs` | run_id、batch_id、image_key、图片哈希、is_demo、config_id、配置名、完整 config/vocabulary/model JSON、诊断、耗时、显存、软件版本、时间 | **只插入；触发器禁止 UPDATE/DELETE** |
| `raw_predictions` | run_id、ordinal、category、label、raw_label、bbox_json、confidence、nms_kept、included_in_final、suppressed_by_ordinal、nms_iou、attributes_json | **只插入；触发器禁止 UPDATE/DELETE** |
| `annotation_revisions` | revision_id、image_key、image_key 哈希、版本号（每图递增）、时间、status(draft/confirmed)、confirmed_at、source_run_id、note、snapshot_json、change_count | **只插入；触发器禁止 UPDATE/DELETE** |
| `annotation_history` | revision_id/版本、时间、action、box_id、before_json、after_json、note | **只插入；触发器禁止 UPDATE/DELETE** |

要点：

- **模型原始检测结果** = `runs` + `raw_predictions`，不可被标注操作修改。保存标注只追加 `annotation_revisions` 和 `annotation_history`；
- **人工修正后的标注结果** = 最新 `annotation_revisions.snapshot_json`（历史版本全部保留）；
- **人工修改历史** = `annotation_history`（逐项 before/after）与版本表；
- **模型版本/词表/参数** = `runs.config_json`、`runs.vocabulary_json`、`runs.model_json`、`runs.timing_json`、`runs.memory_json`、`runs.software_json`（完整快照）；
- 图片与主业务表无任何外键或写入；实验库路径位于独立目录，已忽略不提交；
- 实测用 HTTP 验证 SQLite 触发器阻止对 `runs`、`raw_predictions`、`annotation_revisions`、`annotation_history` 的 UPDATE/DELETE（见 `tests/test_vision_lab_core.py`）。

## 7. 评价口径与防伪造规则

### 7.1 匹配算法

对每张参与评测的图片：

1. 真值 = 该图片**最新标注版本**，且状态必须为 `confirmed`、图片哈希与当前数据集文件一致、`is_demo=False`；
2. 预测 = 所选配置在该图片上最新运行中 `included_in_final=1` 的模型检测（NMS 后、最大数截断后）；
3. 仅同类别、`IoU ≥ 0.5` 的预测-真值对形成候选匹配；所有候选对按 IoU 降序（再按预测/真值下标稳定排序）贪心选取一对一匹配；每个预测、每个真值最多匹配一次；
4. 匹配数 = TP；未匹配预测 = FP（误检）；未匹配真值 = FN（漏检）；不同类别即使框重合也分别为 FP 与 FN；
5. 不读取预测置信度进行第二次排序；置信度仅由模型阈值决定是否进入预测集合。

聚合指标：

- `Precision = TP / (TP + FP)`，分母为 0 时为空/“—”；
- `Recall = TP / (TP + FN)`，分母为 0 时为空/“—”；
- `F1 = 2PR / (P + R)`，P/R 任一为空时为空；P=R=0 时 F1=0；
- 逐类别给出 TP、FP（该类误检数量）、FN（该类漏检数量）及该类 P/R/F1（每类独立累计）。

### 7.2 何时不生成指标

- 真实数据集没有 `confirmed` 最新版本（0 张）→ `status=no_confirmed_annotations`，`evaluated_images=0`，`precision/recall/f1/tp/fp/fn` 全部为 `None`，`per_class=[]`，`per_image=[]`；UI 显示“—/暂无”，CSV 对应单元格为空，绝不填 0、估算值或模拟值；
- 只有 `draft` 草稿 → 排除；
- 某图片最新版本是确认版，但之后又保存了草稿 → 以最新版本状态为准，排除；
- `is_demo=True` 演示图片 → 排除，`excluded_demo_images` 计数；
- 图片内容 SHA-256 已变化导致标注或运行过期 → 排除，`stale_*` 计数；
- 图片已确认，但所选配置没有该图片运行 → 不计入 `evaluated_images`，`missing_runs_for_confirmed` 计数；
- 其余未确认真实图片 → `excluded_unconfirmed_images` 计数。

### 7.3 推理耗时与显存

- 推理前模型已加载并完成一次 256×256 空图预热（不计入单张耗时）；首次创建服务时加载权重耗时累计在 `timing.model_load_ms_cumulative` 与 `model_load_count`，不混入单图推理时间；
- 每张图的 `timing.inference_ms`：从预处理（EXIF 方向/RGB）、前向、阈值映射到 NMS 的端到端时间；GPU 推理前后 `torch.cuda.synchronize()`；
- `memory.peak_allocated_mib` / `peak_reserved_mib`：每次推理前 `torch.cuda.reset_peak_memory_stats()`，读取 PyTorch CUDA 分配器峰值，含模型权重与本次推理激活；不是整卡占用；CPU 运行峰值字段为空；
- 对比表“平均推理 ms”= 参与当前图片集合的最新运行单图耗时平均值；“最大峰值显存 MiB”= 这些运行中的最大值。

## 8. 四张真实照片的实际对比（最终验收记录）

运行命令：

```powershell
cd E:\Peojects-E\ChronoSpace
.\.venv-vision\Scripts\python.exe scripts\run_vision_lab_experiments.py --configs original extended
```

实际环境：RTX 5060 Laptop GPU（计算能力 12.0 / `sm_120`）、`torch 2.7.1+cu128`、`transformers 4.57.6`、模型固定提交 `a2bb814dd30d776dcf7e30523b00659f4f141c71`；数据集 4 张真实照片（均 `is_demo=False`）；阈值 box=0.30、text=0.25、NMS 开启 IoU=0.45；**模型在整个进程只加载 1 次**，8 条运行记录全部写入独立实验库。

最终实验库：`experiments/vision_lab/lab.sqlite`（已忽略）。导出记录（本机，已忽略）：`experiments/vision_lab/exports/config_comparison.csv`、`per_class_metrics.csv`、`raw_runs.csv`、`raw_predictions.json`。

### 8.1 配置级真实记录

| 配置 | 运行图片 | 最终检出总数 | 被 NMS 抑制候选数 | 单图推理 ms（按图） | 平均 ms | 峰值 allocated 最大值 |
| --- | --- | --- | --- | --- | --- | --- |
| 原始词表（8类）· box 0.30 / text 0.25 · NMS 0.45 | 4 | 13 | 1（172055：mouse 同类别重复框） | 595.19 / 622.45 / 575.17 / 577.08 | **592.47** | **1767.96 MiB** |
| 扩展词表（14类）· box 0.30 / text 0.25 · NMS 0.45 | 4 | 34 | 1（172055：mouse 同类别重复框） | 595.71 / 590.64 / 581.66 / 587.28 | **588.82** | **1784.40 MiB** |

GPU 实测峰值显存与 Task 002 同量级；reserved 峰值高于 allocated（见 `raw_predictions.json` 每条运行完整 `memory`）。耗时与显存来自真实 GPU，不是估算。

### 8.2 逐图真实输出（格式：中文标签(置信度)）

| 图片 | 原始词表（8类）最终输出 | 扩展词表（14类）最终输出 |
| --- | --- | --- |
| `MVIMG_20270101_172038.jpg` | 鼠标(0.805)、键盘(0.719) | 眼镜(**0.898**)、鼠标(0.824)、键盘(0.752)、线缆(0.451)、线缆(0.369)、显示器(0.342)、笔记本电脑(0.330) |
| `MVIMG_20270101_172055.jpg` | 键盘(0.691)、鼠标(0.436)、手机(0.376)；原始候选 4→最终 3（NMS 抑制 1） | 键盘(0.752)、眼镜(**0.692**)、鼠标(0.449)、笔记本电脑(0.443)、手机(0.370)、线缆(0.334)、耳机盒(0.321)、线缆(0.308)；候选 9→最终 8（NMS 抑制 1） |
| `MVIMG_20270101_172108.jpg` | 鼠标(0.864)、键盘(0.683) | 鼠标(0.869)、键盘(0.724)、眼镜(**0.697**)、笔记本电脑(**0.629**)、显示器(**0.596**)、音箱(0.339)、线缆(0.306) |
| `MVIMG_20270101_172114.jpg` | 鼠标(0.826)、键盘(0.723)、手机(0.407)、水杯(0.321)、书本(0.307)、钥匙串(0.304) | 鼠标(0.887)、笔记本电脑(**0.784**)、眼镜(**0.707**)、键盘(0.684)、音箱(**0.677**)、显示器(**0.569**)、键盘(0.353)、线缆(0.347)、音箱(0.319)、手机(0.316)、线缆(0.308)、耳机盒(0.302) |

### 8.3 真实效果分析（必须与局限一起看）

**扩展词表带来的可见改善**

- **眼镜**：原始 8 类词表在四张照片上均未检出；扩展词表四张全部检出，置信度 0.69–0.90，位置与预览中的眼镜相符。
- **笔记本电脑不再被当作手机**：172108 上原始词表只检出鼠标/键盘；扩展词表以 0.629 检出笔记本电脑（对应画面中的笔记本屏幕/机身），并检出显示器 0.596；172114 上原始词表的 0.407“手机”大框覆盖笔记本区域，扩展词表改为“笔记本电脑 0.784”，原先的手机大框消失（仍有 0.316 的小框残留在笔记本触控板/键盘附近，需人工核对）。
- **显示器、音箱、线缆、笔记本电脑**分别出现在对应画面区域；例如 172114 的显示器 0.569、音箱 0.677、笔记本 0.784 与预览位置相符，172108 的音箱 0.339 位于显示器下方音箱条附近（低置信度仍可能误检）。
- **同类别重复框**：172055 原始与扩展配置都出现两个 mouse 候选，NMS(IoU>0.45) 各抑制 1 个；没有发现不同类别互相抑制（例如重叠的眼镜/耳机盒框同时保留，见下方问题）。
- **动态阈值/词表/NMS 已实际驱动不同结果**：原始与扩展两次运行在同一模型、同一会话中完成，配置 ID 不同，模型仅加载一次。

**尚未解决 / 仍然误检的问题（真实结果，不粉饰）**

1. **耳机盒仍被误识别为鼠标（核心遗留问题）**：目视四张照片中白色椭圆物是耳机充电盒，没有典型桌面鼠标；原始词表把该白盒标为“鼠标”（0.805/0.436/0.864/0.826），扩展词表仍标为“鼠标”（0.824/0.449/0.869/0.887），高置信度误检没有因加入 `earbuds case` 而修复。额外用 `earbuds`、`earphones`、`airpods case`、`wireless earbuds`、`true wireless earbuds`、`earbuds charging case`、`white earbuds case` 等 11+ 种英文提示词做过本地对照探测，耳机盒位置的“鼠标”分数仍高于“耳机盒”；这是预训练模型对该外形的固有能力限制，不能通过本任务不改模型/不训练的方式可靠解决，必须由人工标注纠错，或后续通过更多数据和人工确认标注后研究模型微调/后处理。**（任何后续算法改进都应基于人工确认标注做真实评测，不要把本页的草稿/测试夹具当作真值。）**
2. **扩展词表的“耳机盒”新类有误报**：172055 把眼镜区域同时标成“耳机盒 0.321”，172114 也在键盘/眼镜附近出现“耳机盒 0.302”；这是低置信度误检，需要人工删除或改类。
3. **整图级别的“笔记本电脑”低置信度框**：172038、172055（实际只有键盘/局部桌面，不是完整笔记本）扩展词表把几乎整张图框成“笔记本电脑”（0.330/0.443），明显是低置信度误检；172108/172114 的笔记本电脑高置信度框才与实物对应。
4. **其他低置信度误检**：172055 的手机框落在显示器边缘/线缆区域（原始 0.376、扩展 0.370），“耳机盒”/手机与显示器/线缆相互混淆；172114 扩展仍有多余键盘 0.353、小手机 0.316、两个音箱框（0.677 与 0.319），其中 0.319 的小框是误检；172108 的线缆 0.306 和音箱 0.339 当前只能算低置信度候选，需人工确认。
5. **默认阈值 0.30 偏向召回**：以上输出按原定默认阈值如实呈现，没有为了好看而挑图/调阈值/删除误检。可通过左侧提高 `box_threshold` 降低低置信度误检，但也会漏掉低分真实目标；当前没有人工确认真值，**不能声称任何 P/R/F1 提升或准确率数字**。

### 8.4 真实实验库没有生成指标

> Task 004 更新提示：下列 0 标注/8 运行状态为 Task 003 验收时点；Task 004 开始时实际实验库已有人工保存的 14 条运行与 6 条已确认框标注，升级前已完整备份并保留，详见 [segmentation.md](segmentation.md) 第 5.2 节。Tensor/分割掩码仍无人工确认，任务没有伪造指标。

最终真实实验库中 4 张图片均为“未标注/未确认”状态，`annotation_revisions` 为空；`config_comparisons.csv` 中 Precision / Recall / F1 / TP / FP / FN 单元格为空，`per_class_metrics.csv` 仅有表头，界面显示“暂无人工确认真值”。这符合“没有人工确认的真实标注时，禁止生成准确率等实验指标”的要求。团队应按第 4 节在标注工作台人工修正，尤其修正耳机盒被标成鼠标、删除重复/误检框、补漏检，再保存并确认为人工标注，之后分析页才会生成真实指标。

## 9. 自动化与端到端验证

### 9.1 自动化测试

```powershell
# 主应用环境：183 passed, 1 skipped（skip 为视觉集成模块，主 venv 无 torch）
.\.venv\Scripts\python.exe -m pytest -q

# 视觉环境：真实模型集成 + 核心逻辑（--noconftest 避免加载主应用 conftest 的额外依赖）
$env:PYTHONPATH = "src"
.\.venv-vision\Scripts\python.exe -m pytest -q --noconftest `
    tests\test_vision_lab_integration.py tests\test_vision_lab_core.py `
    tests\test_vision_optimization.py tests\test_vision_taxonomy.py
# 结果：78 passed
```

新增自动化覆盖：扩展词表 6 类与别名、原词表不退化、IoU 计算、同类 NMS/异类不抑制/阈值可配/关闭/截断元数据；演示来源路径+哈希（含复制到临时目录）；词表校验；SQLite 原始预测与标注版本/历史 UPDATE/DELETE 触发器拦截；同类别 IoU=0.5 边界、低于阈值、类别不一致、重复预测一对一、缺检；无确认项时不产生指标；CSV 空单元格；假检测器服务批量推理只加载模型一次、词表/阈值切换、保存草稿不评测、确认后评测、再次草稿排除、演示排除、原始预测保存前后逐字节等价；真实 Grounding DINO 上运行期切换词表/阈值/NMS 与真实四图批量。

### 9.2 真实浏览器端到端验证（隔离临时实验库）

使用真实 Vision Lab 页面（临时实验库 `.tmp/lab_e2e_data`，与最终真实实验库隔离）在 Chrome 实际执行并断言通过：

1. 点击运行原始词表，右侧出现“原始候选 2 · NMS 抑制 0 · 最终 2”，画布出现 2 个框（鼠标、键盘）。
2. 在画布空白处用鼠标拖拽绘制新框 → 工作标注变为 3 个，自动选中新框；
2b. 鼠标拖动新框内部平移 → 框位置明显改变；再拖动选中框右下角 `se` 控制点 → 框宽高明显增大（验证已有框位置/大小鼠标调整）；
3. 右侧把该框中文名改为“眼镜”、类别下拉改为 `眼镜（glasses）`、修改 x2 坐标 → 应用修改，画布与右侧列表同步更新；
4. 选中“键盘”框并点击删除 → 人工工作区剩 2 框，右侧原始检测仍然是 2 框（原始预测未被修改）；
5. 保存为草稿 r1，提示成功；再选中眼镜框改名为“眼镜（人工确认）”并点击“保存并确认为人工标注” → r2；
6. 切到“实验对比与分析”：出现真实评测表与统计；点击“导出配置对比 CSV”并读取下载文件，原始词表临时测试配置的 `evaluated_images=1` 且 P/R/F1 列有数值（0.5/0.5/0.5，来自上述临时功能测试标注，**不是人工真实评测结论**）；
7. 返回并整页刷新浏览器 → 画布自动从实验库恢复已保存 r2 的 2 个框（鼠标 0.81、眼镜（人工确认）），状态“已确认 r2”；
8. 点击“下一张 →”到第 2/4 张，点击“← 上一张”回到第 1/4 张；
9. 切换“扩展词表（14类）”并运行当前图片 → 原始检测中出现真实 `眼镜 · glasses`，配置列表新增 14 类配置。

以上步骤无页面异常、无浏览器 console error；核心操作截图保存在本机 `.tmp/`（已忽略，未提交）。同一次 E2E 后检查临时实验库：版本 r1（draft）/r2（confirmed）均保留；历史动作包含 `add_box`、`update_box`、`delete_box`、`reclassify`、`status_change`；原始运行记录与候选数未因标注改变。

说明：Chrome/Playwright 仅作为本机验证工具，不是实验台运行依赖；实验台界面本身只需要 `.venv-vision` 内的 Streamlit。自动测试中的 `FakeDetector` 和 E2E 临时标注用于验证软件链路，**不代表真实人工确认标注或模型精度**。

## 10. 运行命令速查

```powershell
cd E:\Peojects-E\ChronoSpace

# 一次性环境（Task 002 已建环境可重跑以安装 Task 003 新增依赖）
powershell -ExecutionPolicy Bypass -File .\setup_vision.ps1

# 环境体检（含 streamlit / pandas）
.\.venv-vision\Scripts\python.exe check_environment.py --strict-gpu

# 一键启动实验台（默认 http://127.0.0.1:8503）
powershell -ExecutionPolicy Bypass -File .\start_vision_lab.ps1

# 无浏览器模式启动（自动化/后台）
powershell -ExecutionPolicy Bypass -File .\start_vision_lab.ps1 -NoBrowser -Port 8503

# 命令行批量运行原始/扩展词表并导出记录（不生成任何人工确认标注）
.\.venv-vision\Scripts\python.exe scripts\run_vision_lab_experiments.py --configs original extended

# 只运行某个阈值配置示例
.\.venv-vision\Scripts\python.exe scripts\run_vision_lab_experiments.py `
    --configs extended --box-threshold 0.40 --text-threshold 0.30 --nms-iou 0.50

# 测试
.\.venv\Scripts\python.exe -m pytest -q
$env:PYTHONPATH = "src"
.\.venv-vision\Scripts\python.exe -m pytest -q --noconftest `
    tests\test_vision_lab_integration.py tests\test_vision_lab_core.py `
    tests\test_vision_optimization.py tests\test_vision_taxonomy.py
```

## 11. 故障排查与已知限制

| 现象 | 处理 |
| --- | --- |
| 启动脚本提示找不到 `.venv-vision` 或模型权重 | 先在项目根目录运行 `setup_vision.ps1` |
| 页面报缺 streamlit/pandas/pytest | 用 `.venv-vision` 重跑 `setup_vision.ps1`，或 `uv pip install --python .\.venv-vision\Scripts\python.exe -r requirements-vision.txt` |
| 端口 8503 被占用 | `start_vision_lab.ps1 -Port 8504`；不要同时运行多个写同一实验库的进程 |
| 模型推理慢/显存不足 | 左侧 `auto` 优先 CUDA；可加 `-Device cpu` 启动；显存约 1.8 GiB PyTorch allocated 峰值；关闭占显存程序 |
| 页面初次打开较慢 | 首次生成 1800 px JPEG 预览、首次访问磁盘与加载 data_editor 需要数秒；之后有会话缓存 |
| 画布拖拽没反应 | 确认在中间图像区域（不是右侧列表）拖拽；极短空白点击不创建框（<0.012 归一化）；可改用“新增空白框”再调坐标 |
| 保存后没有指标 | 必须点击“保存并确认为人工标注”，且该图片不是演示图片、配置对应运行存在、图片 SHA-256 未变化；草稿/未确认不计入 |
| 上次已确认，改完保存草稿后指标消失 | 有意设计：最新版本变为 draft，须再点击“保存并确认为人工标注”；旧确认版本仍保留 |
| 重新加载后修改丢失 | 未保存的会话修改在切换图片时会保留，但刷新页面/关闭浏览器丢失；需点击保存草稿或确认保存 |
| 自定义词表无法保存 | 检查类别代码（小写字母开头/下划线）、中文名、英文提示词（不可含句点）、重复行与词表重名；界面会给出具体原因 |
| 耳机盒仍被标鼠标 | 已知模型遗留限制，扩展词表未解决；请人工在右侧改类别为 `耳机盒` 并保存确认；不要伪造指标，后续再研究模型优化 |
| 实验数据会进 Git 吗 | `experiments/vision_lab/`、`experiments/datasets/*`、`models/`、`.venv-vision/` 均已忽略；本项目不自动提交 |

**已知限制（当前版本）**

- 零样本 Grounding DINO Tiny 的能力边界：耳机盒被误判为鼠标、低置信度整图误检/目标间混淆（见 8.3）；扩展词表提升覆盖率但不保证准确率提升；任何指标必须由人工确认标注后得出；
- 单类别内 NMS 只减少同类别重复框，不解决跨类别重叠/混淆；
- 当前自定义词表上限/提示词长度对显存和速度的影响未做系统性基准；建议每套词表 ≤20 类；
- 标注界面无撤销/重做栈、无多边形/关键点/分割、无多人协同或权限；删除/拖拽的粗粒度修改通过版本历史保留，未保存的中间操作不回滚；
- 无自动保存草稿、无撤销单步；刷新会丢失未保存编辑（已保存版本不受影响）；
- 评测只取每配置每图最新运行与最新标注版本，旧版本对比需后续扩展；
- 本任务未做真实人工确认的准确率评测，也没有训练/微调；后续应由团队按规范人工标注、确认后再使用指标指导优化；
- 模型/依赖/数据版权：沿用 Task 002 的 Apache-2.0 模型元数据与既有依赖许可；未新增外部数据集或 API。

## 12. 后续建议

1. 团队在真实实验库中逐张完成人工核对，优先修正：耳机盒→`earbuds_case`、删除扩展词表在整图上误报的 `laptop`、核对音箱/显示器/线缆低置信度框、补画原始词表漏检的眼镜/耳机盒；
2. 用确认标注对原始/扩展/其他阈值配置计算真实 P/R/F1，保留错误案例；不要用 E2E 临时标注或草稿当作实验结论；
3. 如后续允许训练/微调，以人工确认版本为标注数据基础；当前严禁伪造/自动生成“人工确认”；
4. 可研究更有针对性的后处理/提示词/模型（但本任务明确不更换模型、不训练）；
5. 当前所有实验数据仍留在本机被忽略目录；如需共享对比结果，只导出不含原图与敏感信息的 CSV/指标并在团队评审后再决定，不提交照片、实验库或模型权重。
