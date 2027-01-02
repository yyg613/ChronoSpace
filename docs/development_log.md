# 开发日志

## 基本信息

- 项目：溯界 ChronoSpace
- 版本：V0.1.0
- 开发日期：2026-12-27
- 开发方式：AI 编程代理在本地工作区直接创建、修改、运行与验证；人工审核尚未进行（见 [ai_usage_log.md](ai_usage_log.md)）
- 工作目录：`E:\Peojects-E\ChronoSpace`（开始时为空目录，未初始化 Git；没有覆盖或删除任何已有源码）

## 实际环境

| 项目 | 实际观察值 |
| --- | --- |
| 操作系统/终端 | Windows，PowerShell 7 (`pwsh -Command`) |
| 系统默认 `python` | Python 3.13.5（Hermes 环境，带有系统级工具包）；**不是**项目运行环境 |
| 项目解释器 | 由 uv 管理的 CPython 3.11.15：`C:\Users\28729\AppData\Roaming\uv\python\cpython-3.11.15-windows-x86_64-none\python.exe` |
| 虚拟环境 | `.venv/`（uv 0.11.28 创建；未安装 pip，改用 `uv pip` 安装依赖） |
| 主要依赖 | streamlit 1.69.0、SQLAlchemy 2.1.10、pydantic 2.14.4、numpy 2.4.6、opencv-python 5.1.0.95、Pillow 12.3.0、pandas 3.1.2、pytest 9.2.0、python-dotenv 1.2.5、tzdata 2026.6 |
| 浏览器验收 | 系统 Python 3.13 环境中的 Playwright 1.63.0，使用本机 Chrome（`channel="chrome"`，headless）；Chrome 精确版本未记录，待确认 |
| 在线模型/GPU | 未使用、未配置 API Key、未下载模型权重、未训练模型 |

说明：用户给定的目标机器为 Windows 11、i7-14650HX、RTX 5060 8GB、32GB RAM。本次未对硬件型号做额外探测，也未使用 GPU；以上实际观察值仅反映本次执行环境。

## 本次实际完成的工作

### 1. 工程与配置

- 创建根目录工程文件：`app.py`、`README.md`、`requirements.txt`、`requirements.lock.txt`、`pyproject.toml`、`.env.example`、`.gitignore`、`.streamlit/config.toml`。
- 创建 Python 包与分层目录：`config`、`domain`、`perception`、`matching`、`memory`、`storage`、`services`、`ui`、`utils`、`tests`、`scripts`、`docs`、`data/samples`、`experiments/*`。
- 配置集中到 `config/settings.py`（Pydantic `Settings` + python-dotenv）：数据目录、数据域、数据库 URL、图片根目录、移动阈值、基线分数、上传上限、日志级别、展示时区。
- 环境准备：用 uv 创建 Python 3.11.15 的 `.venv`；因 uv 默认 venv 不含 pip，使用 `uv pip install --python .\.venv\Scripts\python.exe ...` 安装依赖。所有依赖已安装并可通过 `.venv\Scripts\python.exe` 直接运行。

### 2. 领域模型（不可变 Pydantic 2）

- `Space`、`Entity`、`Observation`、`Snapshot`、`ChangeEvent`、`Evidence`，以及扩展的 `ObservationAssociationHistory`。
- 严格枚举：观测来源、关联状态/方法、六类事件、事件来源、视角类型。
- 归一化检测框校验（恰好 4 个数、数值类型、0~1、有限数、最大值大于最小值、宽高 ≥ 0.001）；置信度 0~1 与有限性；无时区时间拒绝；安全相对路径；固定机位必填机位标识；关联状态与 `entity_id` 一致性。
- 领域层不导入数据库、Streamlit 或具体算法实现。

### 3. 持久化与历史保护

- SQLAlchemy 2.x 声明式模型 8 张表：`spaces`、`entities`、`snapshots`、`observations`、`change_events`、`evidence`、`observation_association_history`、`diff_runs`。
- SQLite 连接启用外键；自定义 `UTCDateTime`；`Database.session_scope` 管理提交/回滚。
- 唯一约束：空间名；同空间版本号；同空间照片 SHA-256；提交令牌；`diff_runs.pair_key`。
- ORM `before_flush` 守卫：禁止覆盖/删除快照、证据、关联历史；观测只允许修改身份关联字段；事件只允许 `is_active`/`superseded_at`；禁止删除空间/观测/事件等历史载体。
- 仓储层封装按空间过滤查询；无快照/事件/证据的更新与删除接口。
- `diff_runs` 记录已经计算过的版本对，支持“零事件版本对”在人工确认身份后被找到并重算。

### 4. 算法接口、Schema 与基线

- `perception/schema.py`：`DetectedObject`、`ObservationImportPayload`、`parse_observations_json`；严格类型与额外字段禁止；中文逐项错误格式化。
- `perception/base.py`：`ObjectDetector`、`FeatureExtractor`、`SceneImage`、`ImageRegion`；未实现接口有明确“待开发/待接入”文档。
- `ManualDetector`、`MockDetector`（`is_mock=True`，固定输出且不读取图片）。
- `matching/base.py`：`EntityMatcher`、`CandidateEntity`、`ObservationMatch`、`MatchResult`、`SimilarityCalculator`。
- `BaselineEntityMatcher`：同名同类别唯一规则；多候选、当前多条同名观测、无历史且当前多条均返回 `AMBIGUOUS` 且不绑定；无候选唯一返回 `UNMATCHED`，由编排层登记新实体；不伪造候选排序分数。
- `CosineSimilarityCalculator`：正确处理零向量、维度不一致、空向量、非一维、NaN/Inf、非数值；抛出 `InvalidFeatureVectorError(ValueError)`。
- `memory/base.py`：`ChangeDetector`、`DiffContext`。
- `BaselineChangeDetector`：六类事件与证据引用；固定视角/相同机位标识/单实体单观测才做位置比较；不确定不硬判；未观测不等于移除；连续未观测仍保留记录；更早历史支持 `REAPPEARED`。

### 5. 业务服务与版本管理

- `VersionManager`：单事务保存；图片校验、规范化、原子写入；幂等令牌与请求指纹；同空间照片去重；规则匹配、新建实体、观测/关联历史写入；分阶段 flush；重算实体首次/最后观测时间；调用 `DiffEngine` 写入连续版本事件与证据；异常回滚并清理本次图片。
- `DiffEngine`：空间/版本校验；活动事件复用；上下文加载；调用可替换检测器；按 `details` 观测 ID 建立角色化证据；持久化事件/证据/版本对登记。
- `HistoryService`：实体首次/最后观测时间、历史观测记录、归一化中心点、未观测记录（首次观测之后的后续版本中未关联该实体的版本）、同名独立实体摘要；`current_position` 独立属性固定为 None，`current_position_known=False`。
- `ObservationService`：保存/JSON 导入、人工 `bind_existing` / `create_new` / `defer`、追加关联历史、实体时间重算、保留旧事件并重算包含被修改快照的版本对。
- `SpaceService`、`QueryService`：空间管理；工作台、时间线、版本对比、检索、证据查询；时间线与仪表盘只展示连续上一版本的活动事件，非相邻版本对不混入。
- `container.build_container`：组合根，可注入自定义 `EntityMatcher` / `ChangeDetector`。

### 6. 界面与演示数据

- 六个页面：工作台、场景采集、历史时间线、版本对比、物体检索、实验中心；公共样式与展示组件在 `ui/components.py`。
- 统一品牌“溯界 ChronoSpace / 让现实世界拥有记忆”；浅灰背景、白色卡片、深蓝强调、中文界面；无渐变背景、无大量 Emoji。
- 上传照片原始预览 + 保存前检测框标注预览；图片检测框在内存副本上绘制。
- 数据编辑器手动录入；JSON 上传与样例下载；严格中文错误提示。
- 历史时间线按拍摄时间排版本卡片；观测详情、关联历史、人工关联控件、事件与证据展开。
- 版本对比并排图、变化列表、逐事件原始照片/检测框证据、未关联观测提示；只允许历史版本号小于当前版本，支持一键交换方向。
- 检索页显著提示“最后观测位置 ≠ 当前位置”，每条结果突出实体短编号与完整 UUID，历史中逐条展示原图/检测框与未观测记录。
- 实验中心仅显示“暂无实验数据”与未来计划维度，不生成任何指标。
- 四份演示 JSON：`data/samples/demo_desk_v1.json`、`demo_desk_v2.json`、`demo_desk_v3.json`、`demo_desk_v4_free.json`；四张合成演示 PNG 由 `demo.ensure_demo_images` 确定性生成并带 DEMO 水印。
- `scripts/seed_demo.py --reset`：强制并只重置演示域；生成“演示数据 · 宿舍桌面”，4 个版本、5 个实体、15 条观测、19 条活动事件（`FIRST_OBSERVED` 5、`MOVED` 2、`UNCHANGED` 3、`NOT_OBSERVED` 4、`REAPPEARED` 1、`UNCERTAIN` 4），覆盖全部六类事件。
- `scripts/init_db.py`：已运行，初始化空的真实数据库 `data/database/chronospace.db`，未写入用户/演示数据；当前真实图片目录除 `.gitkeep` 外为空。

### 7. 测试与文档

- 9 个 `test_*.py` 测试文件（schema、matching、version、diff、history、demo、settings、perception_interfaces、ui_helpers），另有 `conftest.py`、`support.py`、`__init__.py` 辅助；共 **107 个测试用例**；全部通过。
- 测试使用 `tmp_path` 独立临时数据库、图片与样本副本，不读写项目真实数据库。
- 文档：`README.md`、`docs/architecture.md`、`docs/database.md`、`docs/roadmap.md`、`docs/development_log.md`、`docs/ai_usage_log.md`、`data/samples/README.md`、`experiments/README.md`、`README` 引用的 `docs/screenshots/` 五张演示截图。

## 实际遇到的问题与处理

1. **默认 Python 与目标版本不一致**：系统默认 `python` 是 3.13.5，而项目要求 Python 3.11。通过 `py -0p` 发现 uv 管理的 CPython 3.11.15，使用 `uv venv .venv --python ...` 创建项目环境。
2. **uv 创建的 venv 没有 pip**：首次运行 `.venv\Scripts\python.exe -m pip` 返回 `No module named pip`。改用 `uv pip install --python .venv\Scripts\python.exe ...` 安装依赖；README 中说明当前 `.venv` 无 pip，避免用户误操作。
3. **保存时 SQLite 外键失败**：首次保存 v1 时 `observation_association_history.observation_id` 外键失败，原因是同一 flush 中父子写入顺序不可靠。将版本保存改为分阶段显式 `flush()`（实体/快照 → 观测 → 关联历史 → 事件/证据），修复后通过测试。
4. **证据顺序不稳定**：同一毫秒写入的证据按随机 UUID 排序导致重新读取时 previous/current 顺序颠倒。`EvidenceRepository` 按角色稳定排序（previous → last_observed → current），并在测试中校验。
5. **零事件版本对无法重算**：如果首个版本全部观测歧义，事件数为 0，只靠事件表找不到该版本对；人工确认身份后不会自动重算。新增 `diff_runs` 表登记每次计算（包括零事件结果），并测试“歧义 → 暂缓 → 新建实体 → 事件出现”。
6. **演示种子失败时误清已有数据**：`seed_demo` 最初在重复种子触发 `ConflictError` 时也会执行失败清理，从而删除已有演示数据。加入 `mutated` 标记，仅对本次确实创建过演示空间的失败调用清理；重复种子不再破坏已有数据，并添加测试。
7. **默认空手动表格被误报为校验错误**：Streamlit `data_editor` 重跑后空单元格可能变为空字符串或保留空行，初版 `_is_blank` 只识别 None/NaN，导致上传照片后出现“手动录入校验失败”。扩展 `_is_blank` 识别空字符串；保留一行可编辑的空白行以保证可直接输入（曾尝试空 DataFrame/NaN，但空表的“添加行”入口在界面中不够明显、NaN 仍显示为 `None`，故回退到一行空白行）。新增手动转换辅助函数单元测试。
8. **界面图标字体被全局字体覆盖**：初版 CSS 对 `[class*="st-"]` 设置字体，导致 Streamlit Material 图标显示为 `keyboard_double_...`/`upload` 等文本。改为只对正文/表单文字设置字体，图标恢复正常；同时隐藏 Deploy 按钮并汉化上传控件提示。
9. **切换页面时滚动位置残留**：Streamlit 主滚动区 `main[data-testid="stMain"]` 在导航后保留旧滚动位置，导致新页面顶部被截去。通过一次性 `components.html` 脚本在页面/空间上下文变化时延时复位滚动到顶部；同一页面内编辑不触发复位。已用浏览器验证 `scrollTop` 从 252 复位为 0。
10. **非相邻版本对污染默认时间线/仪表盘**：初版时间线/仪表盘按“当前版本 ID”取全部活动事件，用户额外比较 v1 与 v3 后会出现两套事件。改为只取紧邻上一版本 → 本版本的活动事件，并新增回归测试。
11. **测试期望修正**：初版个别测试把“人工改绑已由服务立即重算”误期望为 `reused_existing=False`，以及把 v1→v3 的水杯（回到原位）误期望为 `MOVED`；按实际语义修正测试断言，不改变业务规则。
12. **运行环境与默认数据文件**：运行真实域应用/初始化脚本前无 `chronospace.db`，`scripts/init_db.py` 已成功创建空库；演示数据通过独立演示库提供，二者互不污染。

## 实际验证记录

### 自动化测试

- 首次完整运行：`89 passed, 7 failed`（96 个用例），失败原因为证据顺序、测试期望、历史理由字段、`EntityHistory` 属性使用；按上文修复后再次运行 `96 passed`。
- 增加感知接口与界面辅助函数测试后：`106 passed`。
- 修复非相邻版本对污染问题并添加回归测试后：**107 passed**（2026-12-27，命令 `.\.venv\Scripts\python.exe -m pytest -q`；最终复跑耗时 5.16 秒）。
- 测试文件：`tests/test_schema.py`、`test_matching.py`、`test_version.py`、`test_diff.py`、`test_history.py`、`test_demo.py`、`test_settings.py`、`test_perception_interfaces.py`、`test_ui_helpers.py`（9 个 `test_*.py`）。

### Streamlit 实际启动

- 演示域服务：`CHRONOSPACE_DATA_MODE=demo`，`streamlit run app.py --server.port 8501 --server.address 127.0.0.1 --server.headless true`，Uvicorn 报告启动成功，`http://127.0.0.1:8501` 可访问；使用 Playwright + Chrome 逐页导航六个页面，均无 `stException`，无错误 Alert。
- 真实域端到端验收服务：使用独立临时数据目录 `.tmp/e2e-data`（`CHRONOSPACE_DATA_MODE=real`、`CHRONOSPACE_DATA_DIR=...`，端口 8502），未触碰真实 `data/database/chronospace.db` 或演示库；验收结束后服务已停止。
- 真实域端到端验收实际完成的浏览器操作：
  1. 在空应用中创建空间“我的桌面”，界面进入工作台统计（初始 0 版本、0 实体）。
  2. 通过“场景采集 → 导入物体识别 JSON”上传合成测试照片与测试 JSON，保存 v1（4 条观测、4 条变化事件）与 v2（3 条观测、5 条变化事件），保存前标注预览与观测表均正常显示；界面提示来自实际保存结果。
  3. 在“历史时间线”看到按时间排列的 v1/v2/v3、观测表、关联历史、事件卡片与可展开证据图片；在“版本对比”看到 v1/v2 并排图、5 条事件（首次观测、位置变化、未见明显变化、两条未观测），展开证据后实际显示原始照片与检测框。
  4. “物体检索”按“水杯”过滤，显示实体短编号、完整 UUID、首次/最后观测、最后观测位置、当前位置未知与展开的两次历史证据图片。
  5. 再次上传相同照片（新表单）触发“该照片已保存为该空间的版本 v1…”中文提示，工作台仍为 3 个版本、未新增；随后保存含两条同名水杯的 v3，界面警告“2 条观测存在身份歧义，未自动绑定”。
  6. 在时间线分别展开两条歧义观测，选择“创建新实体并关联”并点击“应用关联决策”；第二次后未关联提示消失，界面提示旧事件已保留并完成重算。最终 v3 活动事件 7 条，检索“水杯”显示 3 个同名但编号不同的实体（旧实体 + 两个新实体）。
  7. “实验中心”实际显示“暂无实验数据”，未出现任何伪造指标。
  8. 停止并重新启动 Streamlit 服务后重新打开页面，工作台仍显示 3 个版本、7 个实体，检索仍返回 3 个不同实体编号；临时数据域中只有真实数据库文件（`database/chronospace.db`）、3 张真实图片，未生成演示数据库。
- 实际观察到的限制：浏览器自动化已验证 JSON 导入路径、手工关联路径与重复提交保护；**手动录入表格的完整浏览器编辑/保存流程未做自动化**，已由 `tests/test_ui_helpers.py` 对手动行转换/校验做单元测试，并在界面截图中确认表格渲染；建议团队成员在目标机器上人工走一遍手动录入作为最终人工审核项。

### 演示域验证

- 最终重新运行 `scripts/seed_demo.py --reset`：演示库 4 版本、5 实体、15 条观测、19 条活动事件；事件类型计数如上。演示服务最终逐页检查无异常。
- 真实数据库当前为空表结构（`scripts/init_db.py` 后未写入任何用户/演示数据）；真实图片目录无用户图片。

## 待解决事项与后续建议

- **人工审核尚未进行**：团队成员需人工审阅全部代码、业务语义、中文界面文案、README/文档与 AI 使用记录，并在目标机器上手工验证手动录入表格、照片选择与真实照片流程。
- **真实照片/格式边界**：当前用合成图片和临时测试 JSON 做自动化验收；真实手机照片的 EXIF 方向、透明 PNG、超大图、损坏文件等已做代码校验，但仍应在目标机器人工抽查。
- **手动录入表格的浏览器自动化**：见上；现有单元测试保证行转换、严格校验与中文错误，界面使用 Streamlit 原生 `data_editor`，人工走查后可在开发日志补记。
- **真实算法与实验**：V0.1 按要求未接入检测/特征模型；V0.2 起的计划见 [roadmap.md](roadmap.md)，不得把规划当作已完成。
- **数据库迁移**：`create_all` 无法迁移既有表结构；引入新字段/表前应添加 Alembic 或兼容迁移与备份方案。
- **依赖版本**：本次安装了 2026 年当前环境可得的版本（如 Streamlit 1.69.0、SQLAlchemy 2.1.10）；`requirements.txt` 使用兼容范围，`requirements.lock.txt` 记录已验证精确版本。正式发布前应由团队重新评估锁定策略与安全更新。
- **OpenCV**：已列入依赖但 V0.1 未使用；后续接入视觉预处理时应明确版本与权重/许可策略，不要无说明地保留未用依赖。
- **非相邻版本对的事件数量**：每个被用户比较过的版本对都会独立保存活动事件与证据；长期使用后数据会增长，V0.2 可考虑归档/查询优化，但必须保持历史不可静默删除的原则。
- **Git**：工作目录未初始化 Git，未执行任何提交或推送；交付前由团队自行初始化并检查 `.gitignore` 排除个人照片/数据库/密钥。

## 相关文档

- [README](../README.md)
- [系统架构](architecture.md)
- [数据库设计](database.md)
- [路线图](roadmap.md)
- [AI 使用记录](ai_usage_log.md)

---

## Task 002 追加记录：Grounding DINO Tiny 本地视觉实验（2027-01-01）

### 范围与约束

- 新增独立视觉环境 `.venv-vision`（Python 3.11.15），未改动主应用 `.venv`、现有业务逻辑、数据库、Streamlit 界面；未训练模型、未接入付费 API、未自动提交 Git。
- 新增文件：`setup_vision.ps1`、`check_environment.py`、`test_inference.py`、`requirements-vision.txt`、`requirements-vision.lock.txt`、`scripts/download_vision_model.py`、`src/chronospace/vision/{__init__,runtime,taxonomy,detector}.py`、`tests/test_vision_taxonomy.py`、`docs/vision.md`；更新 `.gitignore`、`README.md` 及相关文档口径。
- `.gitignore` 新增忽略 `.venv-vision/`、`models/`、`*.safetensors`、`*.ckpt`、`*.pth`、`*.pt`；已通过 `git check-ignore` 确认视觉环境、模型权重、真实照片与推理结果均被忽略。

### 实际完成

- 在独立 `.venv-vision` 中安装 `torch==2.7.1+cu128`、`torchvision==0.22.1+cu128`、`transformers==4.57.6`、`tokenizers==0.22.2`、`safetensors==0.8.0`、`huggingface-hub==0.36.2`、`numpy==2.4.6`、`Pillow==12.3.0`、`pydantic==2.14.4` 等依赖；因 PyTorch 轮子约 3 GiB，首次安装下载/解压耗时约 12 分钟以上，属正常网络/磁盘开销。
- 实际验证 GPU：RTX 5060 Laptop GPU（计算能力 12.0 / `sm_120`，驱动 621.14，CUDA UMD 13.5）上 `torch.cuda.is_available()` 为真，CUDA 张量矩阵乘法通过，PyTorch 2.7.1+cu128 架构列表包含 `sm_120`。
- 下载固定模型 `IDEA-Research/grounding-dino-tiny` @ `a2bb814dd30d776dcf7e30523b00659f4f141c71` 到 `models/grounding-dino-tiny/`；9 个文件共 690,308,125 字节（658.3 MiB），权重 `model.safetensors` SHA-256 为 `1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3`，许可 Apache-2.0；生成 `chronospace_manifest.json`。
- `setup_vision.ps1` 已在本机实际运行通过：复用独立环境、检查依赖、跳过已完整模型下载、运行环境体检；脚本支持 `-CpuOnly`、`-ForceGpu`、`-Recreate`、`-SkipModel`、`-ModelDir`、`-Python`，无 `uv` 时回退 pip。CPU 安装分支与 `-Recreate` 重建分支未在本机 GPU 机器上实装验证，CPU 轮子地址存在性已核对。
- 实现 `GroundingDinoDetector`（继承现有 `ObjectDetector`，另提供带诊断的 `detect_image`）与八类中文映射：水杯 `cup`、键盘 `keyboard`、鼠标 `mouse`、手机 `phone`、书本 `book`、瓶子 `bottle`、钱包 `wallet`、钥匙串 `keys`。
- 实现并实际输出：检测框绘制预览 `annotated.png`、与 `DetectedObject` 兼容的 `detections.json`（经现有 `parse_observations_json` 实测可解析）、独立 `metrics.json`（加载/首次/预热/稳态耗时、峰值显存、设备、版本、阈值、诊断）。
- 实际运行记录（详见 [vision.md](vision.md)）：
  - 合成 `demo_desk_v2.png` GPU（最终代码复测）：加载 717.55 ms，首次 2803.03 ms，稳态 3 次平均 557.08 ms（中位数 557.30 ms）；峰值 PyTorch allocated 1984.21 MiB / reserved 2106.00 MiB；检出 水杯 0.5293、钱包 0.3941、鼠标 0.3560。
  - 真实私人桌面照片（本地推理，未上传）GPU（最终代码复测）：加载 725.35 ms，首次 2315.76 ms，稳态 3 次平均 569.75 ms；峰值 allocated 1769.91 MiB / reserved 1926.00 MiB；默认阈值 8 个检测，鼠标/键盘高置信度正确，其余多个低置信度框存在明显误检（眼镜→钥匙串、鼠标垫→书本、插线板区域→水杯等），无手机检出；已如实记录为模型局限，不当作准确率。
  - CPU 显式备用：`demo_desk_v1.png` 加载 323.75 ms，首次 3716.71 ms，稳态 3507.65 ms，无显存统计；自动回退（`CUDA_VISIBLE_DEVICES=-1` + `--device auto`）验证成功，单次稳态 7830.35 ms。
  - 离线验证：将 HTTP/HTTPS/ALL 代理指向不可达 `127.0.0.1:9` 后仍成功本地 GPU 推理（`demo_desk_v3.png` 单次稳态 552.04 ms），证明推理不依赖网络；所有推理脚本强制 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、`local_files_only=True`。
- 自动化测试：主环境运行 `.\.venv\Scripts\python.exe -m pytest -q` → **145 passed**（包含新增纯逻辑测试）。真实加载模型/推理在 `.venv-vision` 中实际执行。

### Task 002 遇到的问题与处理

1. **RTX 5060 需新架构内核**：选用 cu128 PyTorch 2.7.1；环境体检以真实 GPU 矩阵乘法而非仅版本号确认可用。
2. **模型仓库包含两份权重**：`model.safetensors` 与 `pytorch_model.bin`；下载脚本按 `allow_patterns` 只保留 safetensors 及配置/分词文件，减少约 690 MB 重复下载。
3. **原始短语跨类别导致误映射**：首次合成测试 `cell phone wallet` 被最长别名误判为“手机”。改为依据每个目标提示词的 token 概率选类别，同时保留原始短语到 `attributes.raw_label`；复测同一钱包框正确归为 `wallet/钱包`。未映射项不猜测。
4. **下载/运行脚本的 PowerShell 输出**：uv/huggingface 进度写 stderr，PowerShell 可能包装成 NativeCommandError 显示，但退出码为 0；以 `$LASTEXITCODE` 和实际文件校验为准。
5. **CPU 首次耗时波动**：显式 CPU 单次约 3.5 s，隐藏 GPU 的 auto 回退单次约 7.8 s；均为真实测量，受系统负载影响，已在文档中如实区分，不承诺固定耗时。
6. **真实私人照片结果不如合成图**：真实照片存在明显误检/漏检；这是零样本预训练模型的真实表现，未挑选或修改结果，未训练调优，仅记录并在界面使用建议中强调人工核对。

### Task 002 待办/待确认

- 团队人工审阅新增代码、依赖许可、提示词和真实照片推理结果；确认默认阈值策略及是否后续接入场景采集（当前未接入）。
- 是否将推理结果自动导入应用仍未实施；任务限制未修改现有业务/数据库/UI。
- 本次未执行 Git 提交或推送；新增文件需团队审核后自行提交，并与队友同步拉取后方可使用部署脚本。
- CPU-only 安装分支与 `-Recreate` 分支的完整从零实装、以及离线从零部署到另一台机器，待团队在目标环境复核；本机 GPU 实装与运行已验证。
- `docs/ai_usage_log.md` 已追加 Task 002 记录；人工审核状态仍为未进行。

---

## Task 003 追加记录：视觉识别优化与人工标注实验平台（2027-01-01）

### 范围与约束

- 在 Task 002 的模型与 `.venv-vision` 上新增独立实验台，不修改主应用业务逻辑、原有数据库、主 Streamlit 页面；不训练、不更换 Grounding DINO Tiny，不接付费 API，不上传照片，不自动提交 Git。
- 新增 `vision_lab.py`、`start_vision_lab.ps1`、`src/chronospace/vision_lab/`（`vocabulary.py`、`storage.py`、`evaluation.py`、`reporting.py`、`service.py`、`frontend/index.html`）、`vision/postprocess.py`、`vision/provenance.py`、`scripts/run_vision_lab_experiments.py`、`docs/vision_lab.md` 与三份新测试文件；扩展 `vision/taxonomy.py`（14 类）、`vision/detector.py`（动态参数/词表/NMS）、`test_inference.py`（演示标记、`--nms-iou/--no-nms`）、`check_environment.py`、`requirements-vision.txt/lock.txt`、`.gitignore` 与相关文档。
- 独立实验库默认 `experiments/vision_lab/lab.sqlite`，已在 `.gitignore` 中新增 `experiments/vision_lab/`；模型原始预测/标注版本/历史由 SQLite 触发器禁止 UPDATE/DELETE。

### 实际完成

- 词表：原 8 类 + 6 个新类别（眼镜 `glasses`、耳机盒 `earbuds_case`、笔记本电脑 `laptop`、显示器 `monitor`、线缆 `cable`、音箱 `speaker`）共 14 类；UI 可增删改类别/中文名/英文提示词并保存/更新/删除自定义词表，校验错误用中文提示；运行配置保存完整词表快照。
- 识别：动态阈值、文本阈值、同类别 NMS（IoU>阈值抑制；开关与阈值可配）、批量推理只加载一次模型并预热；扩展 `GroundingDinoDetector` 支持不重载模型切换词表/阈值/NMS；`DetectionOutcome` 保留 NMS 前候选与 kept/included/suppressed 元数据。
- 演示标记修复：`is_demo_image_path` 按路径或内容 SHA-256 判定；`test_inference.py` 对合成演示图实际输出 `is_demo=true`（实测 `demo_desk_v2.png`），真实桌面照片 `false`；实验台将演示图片排除在真实指标之外。
- 标注：自包含双向 Streamlit 组件实现拖拽画框、移动、8 点缩放、选中、Delete 删除；右侧实现名称/类别/坐标修改、删除、新增、运行下拉与原始预测载入、重载已保存标注、上一张/下一张；保存为草稿或确认人工标注均追加版本并记录历史；浏览器刷新后可恢复最新保存标注。
- 分析：只在最新版本为 `confirmed` 的非演示真实标注上计算 Precision/Recall/F1、逐类 TP/FP/FN；同类别 IoU≥0.5 一对一贪心匹配；无确认时 P/R/F1 全部为空、`per_class=[]`、CSV 指标单元格空白；支持配置对比、逐图耗时/最大峰值显存、原始候选/抑制/最终计数、三类 CSV 下载。
- 真实四图对比（独立实验库保留 8 条运行记录）：原始词表 4 图共 13 个最终检出、NMS 抑制 1 个候选，平均推理 592.47 ms，最大 allocated 1767.96 MiB；扩展词表 4 图共 34 个最终检出、NMS 抑制 1 个候选，平均推理 588.82 ms，最大 allocated 1784.40 MiB；8 次推理模型只加载 1 次、GPU 实际执行。导出位于 `experiments/vision_lab/exports/`（已忽略）。
- 自动化：主环境 `pytest -q` → 183 passed, 1 skipped（视觉集成模块需 torch）；视觉环境 `pytest -q --noconftest ...` → 78 passed（含真实模型集成）。
- 浏览器 E2E（Chrome，隔离临时库 `.tmp/lab_e2e_data`）：实际通过运行原始词表→拖拽画框→鼠标拖动已有框平移与拖动 `se` 控制点放大→修改名称/类别/坐标→删除键盘框→保存草稿 r1→改名并确认 r2→分析页真实计算并下载 CSV→刷新恢复 r2→上一张/下一张→切扩展词表运行并真实检出眼镜；无页面错误。临时库检查 r1/r2、历史动作和原始预测均正确保留。

### Task 003 真实结果与遗留问题

- 改善：扩展词表在四张真实照片上均检出眼镜（0.69–0.90）；172108 检出笔记本（0.629）/显示器（0.596），172114 原“手机”大框改为笔记本（0.784），并检出音箱/显示器；172055 同类 mouse 重复框被 NMS 抑制。
- 遗留：四张照片里白色耳机盒仍被原始与扩展词表标成鼠标（高/中置信度 0.44–0.89）；针对 `earbuds`/`earphones`/`airpods case`/`wireless earbuds`/`true wireless earbuds`/`earbuds charging case`/`white earbuds case` 等 11+ 英文提示词的本地探测中，“鼠标”分数仍高于“耳机盒”，未解决。扩展词表还在眼镜区域误报“耳机盒”，在 172038/172055 整图误报低分“笔记本电脑”，172114 有额外键盘/手机/音箱/耳机盒低分误检。真实实验库无人工确认标注，因此没有生成任何真实 P/R/F1；E2E 临时指标仅用于验证软件链路，不是人工真实评测。

### Task 003 待办/待确认

- 团队在实验台逐张人工核对四张真实照片（优先将耳机盒改类为 `earbuds_case`、删除重复/误检框、补漏绘眼镜等），保存并确认为人工标注后，再在分析页生成真实 P/R/F1 并调参；
- 真实耳机盒混淆是本任务明确未解决的能力限制，后续可基于人工确认标注研究模型/后处理优化（本任务禁止训练/换模型）；
- 人工审核新增代码、测试、依赖版本、UI 交互与文档；任务期间未执行 Git 提交/推送；
- 浏览器 E2E 使用系统 Playwright/Chrome 仅作验证，不作为实验台运行依赖；临时实验数据在 `.tmp/lab_e2e_data`（已忽略），真实实验库 `experiments/vision_lab/` 保持仅有 8 条原始运行记录、0 条标注。

---

## Task 004 追加记录：SAM 2.1 Tiny 实例分割、智能抠图与物体裁剪（2027-01-02）

### 范围与约束

- 在 Task 003 独立实验台内新增「实例分割与裁剪」工作模式；不修改主应用业务/主数据库/主界面，不训练或微调模型，不接入 Qwen 等多模态模型，不开发身份关联算法，不上传照片，不自动提交 Git。
- 复用 `.venv-vision`（Python 3.11.15、torch 2.7.1+cu128、transformers 4.57.6），未新增 pip 依赖；新增本地公开模型 `facebook/sam2.1-hiera-tiny`（固定提交 `de431c4043854a71d8101e17995dfe596bf101a5`，Apache-2.0）。
- 任务开始时检查真实实验库发现：除 Task 003 时点记录外，库中已有人工在实验台追加保存的 **14 条 DINO 运行、6 条已确认人工框标注（3 张图各 2 版）、11 条标注历史**。Task 004 升级前先做 SQLite 在线完整性备份，保留原表/原数据，只新增表；诊断/验收期间未破坏或覆盖这些记录。

### 实际完成

- **模型部署**：新增 `src/chronospace/vision/sam_runtime.py`、`scripts/download_sam_model.py`；模型下载到 `models/sam2.1-hiera-tiny/`（5 个文件共 148.7 MiB；权重 155,908,064 字节，SHA-256 `48c14467e5cf9e51870511feb72c89688e82dd74523142c0538b663e193ac2a7`）；清单记录仓库/提交/许可证/哈希；推理只读本地、`local_files_only=True`。更新 `setup_vision.ps1`（下载/检查 DINO+SAM，新增 `-SkipSamModel`/`-SamModelDir`）、`check_environment.py`（SAM 检查/`--sam-model-dir`）、`start_vision_lab.ps1`（Task 003/004 提示与 SAM 权重警告）。
- **分割核心**：新增 `vision_lab/masks.py`（EXIF 方向校正、归一化校验、掩码 PNG/bbox、原始矩形/扩展 12%/透明 RGBA 三类原分辨率裁剪、掩码遮罩/轮廓 RGBA 可视化）与 `vision_lab/segmentation_service.py`（`SegmentationService`：SAM 惰性加载、CUDA 优先/CPU 备用、预热、按原图 SHA+尺寸缓存最近 4 图嵌入、自动框/点/框+点提示推理、最高 `predicted_iou` 候选、原分辨率掩码落盘、追加式保存/重载/裁剪/ZIP/识别接口）。
- **存储升级**：`ExperimentStore` schema v2，新增 `segmentations`、`mask_revisions`、`mask_history` 及禁止 UPDATE/DELETE 的触发器；旧库 `user_version<2` 且有运行记录时先 `sqlite3.backup` 到 `backups/lab_before_task004_<UTC>.sqlite` 并校验完整性，再建新表；新库不备份，重复打开不重复备份。
- **前端与工作模式**：新增独立组件目录 `frontend_segmenter/index.html`（Streamlit 同一 `frontend` 目录不会按组件名自动分流，因此单独建目录；自包含、无 CDN）。工具：选择/点提示（左键正向、右键排除）/画框/平移；滚轮围绕鼠标缩放 35%–1000%；空格、中键或平移工具拖拽；遮罩/轮廓/矩形框显隐、仅选中、选中高亮、提示点/提示框；`Ctrl+Z` 工作区撤销；localStorage 记忆工具/显隐/每图缩放平移，Python 重跑后保持。`vision_lab.py` 标注工作台顶部新增模式单选，保留检测标注全部旧逻辑；分割模式三栏为 DINO/SAM 控制 + 分割画布 + 右侧自动分割/实时裁剪/掩码列表/类别编辑/确认/保存/重载/单独与批量下载；类别中文下拉自动匹配英文代码；保存按各掩码确认状态追加版本，移除写 tombstone。
- **裁剪与导出**：每对象生成原始矩形框（优先 DINO 原始检测框，无 DINO 的独立掩码用掩码紧致/提示框）、扩展 12% 环境框、透明 RGBA 抠图（原分辨率、保持比例、alpha 孔洞）；右侧实时预览（展示缩放、下载原分辨率）；单独下载 3 类 PNG；ZIP 按需生成，含 5 个文件/对象（模型掩码、人工版本掩码、三类裁剪）与 `manifest.json`，同版本字节确定（避免 Streamlit 重跑取消下载），不含原始整图。
- **识别接口**：`SegmentationService.list_recognition_objects(image_key=None, only_confirmed=True)` 返回带原图哈希、类别、提示、检测分数、质量预测、人工确认/修正状态及掩码/裁剪相对路径的规范记录；真实库默认已确认对象 0 条。未实现或调用任何多模态模型/身份关联。
- **文档**：新增 [segmentation.md](segmentation.md)；更新 `README.md`、`docs/vision_lab.md`、`docs/vision.md`、`docs/architecture.md`、`docs/roadmap.md`、`experiments/README.md`、本文件与 AI 记录；`start_vision_lab.ps1` 同步更新。

### 真实四图验收（实际测量与目视产物）

- 实际运行 `scripts/run_task004_acceptance.py`（真实照片 4 张、扩展词表 14 类、box 0.30/text 0.25/NMS 0.45、RTX 5060 Laptop 8GB），同进程同时加载 DINO+SAM：每图新增 DINO 运行，DINO 7/8/7/12 个最终框，SAM 生成同数掩码，共 **34 个模型掩码全部保存为草稿（confirmed=0）**；DINO 平均推理 603.188 ms（各图 657.6/582.5/605.6/567.1 ms）；SAM 首框图像编码 236.788/207.421/286.669/195.261 ms，单框解码均值 24.951 ms（范围 19.4–47.6 ms），整图自动分割墙钟 1407.0/1417.1/1414.9/1453.3 ms；DINO、SAM 各只加载 1 次。
- **组合显存**：同进程两模型驻留，四图全流程 `torch.cuda.max_memory_allocated` 峰值 **2022.524 MiB**，reserved 峰值 **2334.0 MiB**；单次 SAM 调用组合峰值 allocated 约 1156.7–1205.7 MiB（已含 DINO 权重基线）。
- **CPU 备用**：独立临时库 `device="cpu"` 实测键盘提示框成功，`actual_device=cpu`、`predicted_iou=0.955`、面积 4,625,544 px、编码 662.5 ms/解码 40.5 ms；无 GPU 分配数据。
- **产物**（均在已忽略 `experiments/vision_lab/`）：原始输出库 `lab.sqlite`；模型掩码 34 个 `masks/model/`，草稿人工版本 34 个 `masks/human/`，裁剪 `crops/` 各 34 个 tight/context/透明抠图；`exports/task004_acceptance/` 含每图原始检测框叠加 JPG、每对象轮廓叠加 JPG、模型掩码 PNG、三类裁剪 PNG、透明抠图总览、`objects.csv`、`acceptance_summary.json`、`acceptance_manifest.json`。
- **目视结论**：
  - 键盘（倾斜/横向/竖向/两把键盘）轮廓总体贴合机身，透明抠图排除眼镜/桌面效果良好；`172114` 键盘左缘少量彩色反光/线材边缘，`172108` 底缘少量灯带。原始矩形框裁剪仍包含框内背景（矩形固有）。
  - 白色耳机盒：SAM 自动掩码/抠图很干净（172038 525×616、172055 585×495、172108 462×337、172114 279×298），但 DINO 自动类别仍为“鼠标”；浏览器中人工框选 172114 白盒并选 `earbuds_case` 得到 281×303 RGBA（质量预测 0.98）并确认保存，证明可独立正确提取。
  - 眼镜：172038/172055/172114 斜放/横放轮廓与镜片孔洞透明总体可用；172108 斜放眼镜只取到部分镜片/镜框，细金属框、反光与低对比处会缺失/断裂。
  - 笔记本/显示器：172114 笔记本整体掩码干净，但外部显示器只取到宽条带/亮部；172108 两张屏幕被分为两个掩码但 DINO 类别互换（左外接屏标笔记本、另一屏标显示器）；172038/172055 “笔记本电脑”是 DINO 低分误检，SAM 只能分割整片桌面/混合区域，属无效对象。
  - 其他低分误检：172055 眼镜被重复误检为 `earbuds_case`、手机框在显示器支架边缘、线缆混合两根线；172114 低分音箱/手机混杂，线缆与“耳机盒”两个重叠框产生几乎相同的碎裂线缆掩码；172108 音箱为白盒误标、线缆掩码碎裂（质量预测 0.630）。`predicted_iou` 高不代表对象/类别正确（无效“笔记本”背景掩码仍可 0.928）。
- **真实库最终计数与备份**：验收后 `runs` 18（原 14 + 新 4）、`annotation_revisions` 6、`annotation_history` 11（原有标注未改）、`segmentations` 34、`mask_revisions` 34（全 draft，0 confirmed）、`mask_history` 34。升级前备份 `backups/lab_before_task004_20270102T035832431349Z.sqlite`（176,128 字节，14 运行/6 标注/无 Task004 表，integrity ok；另有一份首次尝试时的同内容备份 `...033017061492Z.sqlite`）。真实库无人工确认掩码/真值，**不计算真实分割 IoU/P/R/F1**，输出的 `predicted_iou` 仅为模型质量预测。Task 003 时点声称“0 标注”已被实际库中 Task 004 开始前已存在的人工保存记录取代，相关文档已加更新注记。

### 实际验证记录

- **自动化**：主环境 `.venv` `pytest -q` → **187 passed, 2 skipped**（两个 skip 为需 torch 的 Task003/004 集成模块）；视觉环境 `.venv-vision`（`PYTHONPATH=src`、`--noconftest`）Task003 78 + Task004 核心 4 + Task004 真实集成 1 → **83 passed**（约 44 s）。Task004 核心测试覆盖掩码/裁剪/EXIF/迁移备份/追加式与触发器/ZIP 确定性/识别接口；真实集成覆盖真实 DINO→SAM、缓存、保存重载、真实点+框修正、导出。
- **浏览器 E2E**（`.tmp/e2e_task004.py`，临时库 `.tmp/t4_e2e_final_data/`，隔离 8504 端口，真实页面+真实模型）：扩展 14 类 DINO 批量 → 分割模式单框分割 1 个 → 全部图片自动分割（新增 33、跳过已有 1，总 34）→ 仅选中/遮罩/轮廓/框显隐、滚轮缩放、平移与重跑后状态保持、适应 → 画布点选白盒、重新分割、重置、中文类别下拉自动匹配 `earbuds_case` → 连续左键正向/右键排除点、工具保持、Ctrl+Z 撤销并重加、标记人工确认 → 切 172114 独立框选白盒（新掩码 13，来源 `interactive_box`，检测置信度“无”，质量预测 0.98），单独下载 tight 283×304、context 349×377、cutout 281×303 RGBA（alpha 0–255），确认并保存 13 对象 → 172038 保存 7 对象（1 确认 + 6 草稿），生成下载 ZIP 60.8 MiB/36 文件/7 对象（manifest 含确认、正负提示点）→ 整页刷新后两图掩码数、确认状态、提示点、裁剪预览全部恢复 → 历史页显示掩码版本表+操作历史表。**全部步骤通过，无 page error / console error。** 临时库 39 条 SAM 原始记录（含点/框尝试）、20 个保存版本（2 个已人工确认，仅用于软件验证，非真实库评测）。

### Task 004 待办/待确认

- 团队在实验台打开真实库逐图检查 34 个草稿掩码：将白盒改类为 `earbuds_case`（必要时用框/点再修），删除无效“笔记本/线缆/耳机盒/手机”等低分误检，补/重做不完整外部显示器与 172108 眼镜，保存并按需人工确认；
- 真实库目前没有人工确认掩码/像素真值，分割精度评测口径与指标尚未实现；若需像素级手工涂改，应另增掩码笔刷；身份关联/Qwen 多模态仍为后续事项，仅预留接口；
- 代码/模型许可/真实结果/测试/文档等待团队人工审核；未提交 Git；真实库、模型权重、私人照片与验收产物均被忽略，不得推送。
