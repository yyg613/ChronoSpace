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
