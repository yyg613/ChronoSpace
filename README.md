# 溯界 ChronoSpace

> 让现实世界拥有记忆

**ChronoSpace V0.1.0** 是一个面向科研实验的本地人工智能应用基础框架：用户拍摄现实空间照片，导入或手动录入物体观测，保存不可覆盖的场景版本，比较版本之间的变化，并按实体查询历史观测、位置记录与原始视觉证据。

当前版本聚焦 **V0.1 场景观测与版本管理**。它使用二维照片、归一化检测框和可解释的规则基线，**不是三维重建系统，也不是完整的四维场景图**。当前阶段不接入任何在线大模型 API，不上传用户照片，不需要 API Key，也不需要 GPU 或深度学习运行环境。

![工作台（演示数据域）](docs/screenshots/dashboard.png)

> 截图来自合成演示数据域（`CHRONOSPACE_DATA_MODE=demo`）；演示图片均带 DEMO 水印，不代表真实用户照片或真实算法识别结果。

## 当前实现功能

- **现实空间管理**：创建、列出、切换空间；真实数据域与演示数据域使用不同数据库和图片目录。
- **场景采集**：上传 JPG/JPEG/PNG，预览原图；设置实际拍摄时间、版本描述、拍摄视角与机位标识；手动表格录入或导入观测 JSON；严格校验并预览检测框；保存不可变版本。
- **基线身份关联**：只对“同名同类别且历史、当前两侧都唯一”的物体建立规则匹配；多个历史候选或当前存在多条同名同类别观测时返回歧义，不随意绑定。
- **可解释变化检测**：`FIRST_OBSERVED`、`MOVED`、`UNCHANGED`、`NOT_OBSERVED`、`REAPPEARED`、`UNCERTAIN` 六类事件；位置变化仅在同一固定机位、相同机位标识下，用归一化检测框中心点的二维欧氏距离判断，阈值可配置。
- **证据追溯**：每条变化事件关联一张或多张原始照片证据（保留原始检测框）；实体历史记录、检索结果均可查看证据图片。
- **人工身份关联**：对歧义观测可人工确认已有实体、创建新实体、改绑或暂缓关联；每次变化追加关联历史，不修改原始观测内容。
- **历史推断修正**：身份关联变化后，系统保留旧事件（标记为非活动并记录 `superseded_at`）与旧证据，按新证据重算受影响的已登记版本对。
- **历史查询**：按名称检索实体；同名实体保留不同稳定 UUID 与短编号；展示首次/最后观测时间、最后观测位置、历史观测、未观测记录与证据；明确区分“最后观测位置”与“当前位置（未知）”。
- **持久化与防重复**：SQLite 本地持久化；图片保存在本地文件系统，数据库只存相对路径；幂等提交令牌 + 照片哈希防重复；失败时数据库回滚并清理本次写入的图片；历史表有 ORM 级不可变保护。
- **实验中心框架**：没有真实实验数据时只显示“暂无实验数据”，不生成或伪造任何准确率、耗时或消融指标。

## 尚未实现的功能

- 真实目标检测、开放词汇检测或多模态视觉模型接入；
- 真实物体特征提取、跨时间/跨视角特征匹配、候选排序或学习型身份关联；
- 相机标定、透视变换、三维空间重建、真实世界坐标或跨视角位置比较；
- 完整四维场景图、三维/四维可视化；
- 多用户、权限、云端同步、在线 API、模型训练与推理服务；
- 实验对比、准确率/错误关联率/拒绝匹配率/推理时间/消融实验的真实统计（实验中心仅为框架）；
- 数据库迁移框架（当前使用 SQLAlchemy `create_all`）、历史版本删除/归档/导出界面。

## 技术栈

| 类别 | 选型 | 实际使用说明 |
| --- | --- | --- |
| 语言 | Python 3.11（本次验证 3.11.15） | `pyproject.toml` 要求 `>=3.11,<3.14` |
| 界面 | Streamlit 1.69.0 | 六个中文页面；页面只调用业务服务 |
| 数据库 | SQLite + SQLAlchemy 2.x（本次 2.1.10） | ORM 模型、事务、唯一约束、历史不可变保护 |
| 数据校验 | Pydantic 2.x（本次 2.14.4） | 领域模型与观测 JSON 严格校验 |
| 图像/数值 | Pillow、NumPy、OpenCV | Pillow 负责读写/标注渲染；NumPy 用于特征向量与余弦相似度；OpenCV 已列入依赖，为后续感知模块预留，V0.1 基线未运行视觉模型 |
| 配置/环境 | python-dotenv、集中式 `Settings` | `.env` 可选；不需要 API Key |
| 测试 | Pytest（本次 9.2.0） | 独立临时数据库，不接触真实数据 |

完整直接依赖见 [requirements.txt](requirements.txt)，本次验证通过的精确版本记录在 [requirements.lock.txt](requirements.lock.txt)。

## 环境要求

- Windows 11（本次在 Windows PowerShell 7 环境实际验证）；也兼容 Linux/macOS 的 Python 3.11 环境（界面截图与命令示例针对 Windows）。
- Python 3.11.x；不需要 GPU、CUDA 或 PyTorch。
- 可写的项目 `data/` 目录（或通过 `CHRONOSPACE_DATA_DIR` 指定其他可写数据目录）。
- 不需要任何在线模型 API Key。

## 安装步骤（Windows PowerShell）

在项目根目录（本工作区为 `E:\Peojects-E\ChronoSpace`）执行：

```powershell
# 1. 使用 Python 3.11 创建独立虚拟环境
py -3.11 -m venv .venv

# 2. 激活虚拟环境（若 PowerShell 执行策略阻止激活，可跳过此句，直接使用 .venv\Scripts\python.exe）
.\.venv\Scripts\Activate.ps1

# 3. 安装依赖
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 4.（可选）以可编辑方式安装本项目
python -m pip install -e .

# 5.（可选）复制本地配置示例
Copy-Item .env.example .env
```

> 当前交付目录内的 `.venv` 是由 `uv` 创建的 Python 3.11.15 环境，依赖已经安装好，但**没有安装 pip**。你可以直接使用 `.\.venv\Scripts\python.exe ...` 运行，无需激活或重装。若要重装依赖，可使用已安装的 `uv`：`uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt`；或者按上面步骤重建一个带 pip 的虚拟环境。`requirements.lock.txt` 可通过 `uv pip install --python .\.venv\Scripts\python.exe -r requirements.lock.txt` 精确复现本次验证版本。

## 启动命令

### 1. 启动真实数据域（默认）

```powershell
cd E:\Peojects-E\ChronoSpace
.\.venv\Scripts\python.exe -m streamlit run app.py
```

默认地址为 `http://localhost:8501`。真实数据保存在：

- `data/database/chronospace.db`
- `data/images/real/`

首次使用真实数据域时数据库为空（可先运行 `.\.venv\Scripts\python.exe scripts\init_db.py` 仅初始化空表）。在“工作台”创建“我的桌面”即可开始验收流程。

### 2. 启动演示数据域（查看合成样例）

演示数据始终写入独立的 `data/database/demo.db` 与 `data/images/demo/`，不会与真实数据库混用。

```powershell
cd E:\Peojects-E\ChronoSpace

# 生成或重建演示空间与四个合成版本；--reset 只影响演示数据库与演示图片目录
.\.venv\Scripts\python.exe scripts\seed_demo.py --reset

# 在 PowerShell 当前会话中切换到演示数据域并启动
$env:CHRONOSPACE_DATA_MODE = "demo"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

打开 `http://localhost:8501`，侧边栏底部会显示“演示数据域”。演示空间名为“演示数据 · 宿舍桌面”，四个版本覆盖六种变化事件。查看完演示后，关闭该终端或执行 `Remove-Item Env:CHRONOSPACE_DATA_MODE` 即可回到真实数据域（重新启动应用后生效）。

如果端口被占用，可追加 `--server.port 8502`。不要同时启动两个使用同一数据目录和端口的服务。

## 首次验收流程（真实数据域）

1. 打开应用，在“工作台”输入空间名称“我的桌面”，点击“创建空间”。侧边栏“当前空间”会显示该空间。
2. 进入“场景采集”，上传第一张真实桌面照片（JPG/JPEG/PNG，单张不超过配置上限，默认 15 MB）。
3. 校正“拍摄日期/拍摄时间”；填写版本描述；确认“拍摄视角”为固定机位并填写机位标识（例如 `desk-front`）。
4. 选择“手动录入物体”或“导入物体识别 JSON”，至少录入/导入一条合法观测。
5. 在“保存前预览”中检查原始照片上的检测框与观测表，点击“保存场景版本”，看到“已保存场景版本 v1”。
6. 回到“场景采集”，换一张照片并更新观测，保存 v2。
7. 进入“版本对比”，选择 v1 与 v2，查看并排图片、变化列表与可展开的原始证据。
8. 进入“物体检索”，输入物体名称（如“水杯”），查看实体编号、首次/最后观测时间、最后观测位置与“当前位置：未知”，展开“历史记录与证据图片”。
9. 刷新浏览器或重新启动 Streamlit，确认空间、版本、实体与证据仍可查询。
10. 不配置任何在线 API Key，以上流程应全部可用。

若保存时提示“照片已保存为该空间的版本 vX”，说明同一张照片已经在该空间保存过；这是防止页面刷新重复保存的保护，不会覆盖任何历史记录。

## 观测 JSON 导入说明

完整格式示例见 `data/samples/demo_desk_v1.json`。基本结构：

```json
{
  "schema_version": "1.0",
  "is_demo": false,
  "objects": [
    {
      "label": "白色水杯",
      "category": "cup",
      "attributes": {"color": "white", "material": "ceramic"},
      "bounding_box": [0.12, 0.25, 0.30, 0.65],
      "confidence": 0.95
    }
  ]
}
```

规则与边界：

- 顶层必须是 JSON 对象，`objects` 为必填数组，至少 1 条、最多 500 条；禁止未知顶层字段（严格校验拼写）。
- 每条观测必填 `label`（非空字符串，≤120 字符）、`category`（非空字符串，≤80 字符）、`bounding_box`、`confidence`；`attributes` 可选，默认为 `{}`，必须为 JSON 对象。
- `bounding_box` 必须是恰好 4 个数值 `[x_min, y_min, x_max, y_max]`，每个值在 `[0, 1]`，`x_max > x_min`、`y_max > y_min`，宽和高均不得小于 `0.001`。它是**归一化二维画面坐标**，不是三维坐标。
- `confidence` 必须是 0 到 1 的有限数值；字符串数字、布尔值、NaN/Infinity 均不接受。
- `schema_version` 可省略，默认 `"1.0"`；当前只支持 `"1.0"`。
- `is_demo` 可省略，默认 `false`，必须为布尔值；`notice` 可选，最长 500 字符。显式带 `"is_demo": true` 的演示 JSON **只能保存到演示数据域**；在真实空间保存会被拒绝且不产生任何半成品数据。
- 错误消息为中文并带有路径，例如 `objects[0].bounding_box（检测框）：检测框坐标必须在 0 到 1 之间`。格式有误时直接拒绝，不会“尽量导入”。

`data/samples/` 下的四份 JSON 全部为合成演示数据，顶层带 `"is_demo": true`、`"notice"` 演示声明，图片带 DEMO 水印；它们之间的场景脚本见 [data/samples/README.md](data/samples/README.md)。要用于真实/自定义测试，请复制后改为自己的真实观测并设置 `"is_demo": false`。

## 测试命令

```powershell
cd E:\Peojects-E\ChronoSpace
.\.venv\Scripts\python.exe -m pytest -q
```

本次实际运行结果：**107 passed**（测试只使用 `tmp_path` 独立临时数据库、临时图片目录；不会写入项目真实数据库或演示数据库）。

测试覆盖包括：创建空间、创建场景版本、历史观测读取、唯一规则匹配、同名歧义、移动/未移动、未观测、再次观测、首次观测语义、非法 JSON、非法检测框、余弦相似度、零向量异常、跨空间隔离、历史证据查询、重复提交保护、不可变历史版本、失败回滚、人工关联与历史保留、非相邻版本对不污染默认时间线、演示数据隔离等。测试文件位于 [tests/](tests/)。

可选的浏览器端到端验收记录见 [docs/development_log.md](docs/development_log.md)；本次交付未把 Playwright 作为运行依赖，浏览器验收使用独立的临时数据目录，不污染真实数据。

## 项目目录结构

实际目录在题目建议结构上做了少量合理补充（均说明原因）：

```text
ChronoSpace/
├── app.py                          # 薄入口：页面配置、容器装配、路由
├── README.md
├── requirements.txt
├── requirements.lock.txt           # 本次验证的精确依赖版本（补充）
├── pyproject.toml
├── .gitignore / .env.example
├── .streamlit/config.toml          # 主题与本地使用统计关闭、上传上限（补充）
├── src/chronospace/
│   ├── container.py                # 组合根/依赖注入（补充，避免 app.py 堆业务）
│   ├── errors.py                   # 统一业务异常（补充）
│   ├── demo.py                     # 合成演示图生成与演示域种子逻辑（补充）
│   ├── config/settings.py
│   ├── domain/                     # space/entity/observation/snapshot/event/evidence/enums
│   │   ├── base.py                 # 公共校验（补充）
│   │   └── ...
│   ├── perception/                 # base、schema、manual_detector、mock_detector
│   ├── matching/                   # base、similarity、baseline_matcher
│   ├── memory/                     # base、version_manager、diff_engine、history_service
│   ├── storage/                    # database、models、repositories
│   ├── services/                   # space_service、observation_service、query_service
│   ├── ui/                         # dashboard、capture、timeline、comparison、search、experiments
│   │   └── components.py           # 公共样式与展示组件（补充）
│   └── utils/                      # image_utils、logger、time.py（补充）
├── data/
│   ├── images/real/                # 真实照片（运行时生成，已忽略）
│   ├── images/demo/                # 演示照片（运行时生成，已忽略）
│   ├── database/                   # chronospace.db / demo.db（已忽略）
│   └── samples/                    # 四份演示 JSON、合成图片与说明
├── experiments/                    # datasets、baselines、results（仅占位，无实验指标）
├── tests/                          # 107 个自动化测试 + 辅助文件
├── scripts/                        # init_db.py、seed_demo.py
└── docs/                           # architecture、database、roadmap、development_log、ai_usage_log、screenshots
```

与原建议结构的差异及原因：

- 增加 `container.py`：集中组装数据库、算法模块与三个服务，界面不依赖具体实现，便于替换匹配/变化算法。
- 增加 `errors.py`、`domain/base.py`、`utils/time.py`：统一业务异常、UTC 时间与不可变领域校验，减少重复代码和循环依赖。
- 增加 `perception/schema.py`：把严格 JSON Schema 与中文错误格式化从检测接口中分离。
- 增加 `memory/base.py`：放置 `ChangeDetector` / `DiffContext` 抽象，与感知、匹配接口保持同样风格。
- 增加 `ui/experiments.py` 与 `ui/components.py`：六个页面中的“实验中心”需要独立模块；公共样式/组件避免重复。
- 增加 `demo.py`、`scripts/seed_demo.py`、`tests/` 的辅助文件与更多测试：支持可重复的合成演示数据、独立演示域和更完整的验收。
- `requirements.lock.txt`、`.streamlit/`、`docs/screenshots/`、各包 `__init__.py` 为工程可复现性与易用性补充。

## 数据、安全与隐私

- 真实用户照片只保存在本机 `data/images/real/`（或 `CHRONOSPACE_IMAGE_ROOT` 指定目录）；数据库只保存相对 POSIX 路径，绝不保存绝对路径或用户原始文件名。
- 上传图片会被重新编码为 JPG/PNG，自动纠正 EXIF 方向并移除 EXIF/GPS 元数据；不保留原始文件名作为存储名。
- `.gitignore` 排除 `.venv/`、`.env`、真实/演示数据库、真实/演示图片目录、日志与临时文件；**不要把个人照片、数据库、密钥提交到 Git**。
- 项目不会自动执行 Git 提交或推送。
- 本应用不接入在线大模型、不上传照片；日志只记录 ID、数量、状态与异常类型，不记录原始观测属性或密钥。
- 演示 JSON 与真实 JSON 通过 `is_demo` 标记及独立数据库/图片目录双重隔离。
- 真实数据备份：关闭应用后，同时复制 `data/database/chronospace.db` 与 `data/images/real/`；恢复时成对放回。

## 常见问题

**Q1：为什么导入 `data/samples/demo_*.json` 时提示是演示数据、不能保存到真实空间？**  
这是有意的隔离规则。演示 JSON 的 `is_demo` 为 `true`，只能保存到演示数据域：先运行 `scripts/seed_demo.py --reset`，再以 `CHRONOSPACE_DATA_MODE=demo` 启动。若要录入你自己的真实观测，请复制样例并修改内容，同时把 `is_demo` 设为 `false`。

**Q2：为什么我录入第二个“白色水杯”后系统没有自动建立/合并身份？**  
基线规则只在“同名同类别且历史、当前两侧都唯一”时自动匹配。历史或当前出现多条同名同类别物体时，系统返回“身份歧义（未绑定）”，保留原始观测和候选列表。请前往“历史时间线”展开观测，人工选择“创建新实体并关联”“关联 / 改绑到已有实体”或“暂缓关联”。同名不同实体在“物体检索”中会显示不同的实体编号。

**Q3：为什么两个版本中的物体位置变化显示“状态不确定”？**  
只有两个版本都设置为“固定机位”且机位标识一致，才比较归一化检测框中心点；自由视角、机位标识不同，或同一实体在版本中存在多条已关联观测时，系统返回 `UNCERTAIN`，不会把不可比条件硬判为移动或未移动。

**Q4：为什么“本次未观测”不是“物体已被移除”？**  
系统没有连续感知或完整覆盖证明，只能如实记录“本次版本没有记录到该实体的观测”。它不会生成 `REMOVED` 结论，也不会据此判定物体不存在。一个物体可能被遮挡、未被导入观测，或者确实不在画面中；V0.1 无能力区分。请查看原图证据并人工判断。

**Q5：为什么搜索页显示“当前位置：未知”？**  
系统只记录照片拍摄时的观测。“最后观测位置”是最后一次被确认记录的位置，已过去的时间中物体可能被移动；V0.1 没有持续跟踪能力，因此当前位置始终未知。两者在数据结构与界面中都明确区分。

**Q6：重复上传同一张照片会多出版本吗？**  
不会。同一空间内同一照片原始字节（SHA-256）只允许保存一次；同一提交令牌重放会返回已保存的版本，不产生重复。若修改表单后仍用同一令牌重试，会被拒绝以避免混淆。该保护不会修改历史版本。

**Q7：保存失败时会不会留下半个版本？**  
数据库写入使用单事务；保存过程涉及版本、实体、观测、关联历史、事件、证据与登记表，任何一步异常都会回滚事务，并清理本次已写入的图片文件。失败时不会给“保存成功”的提示。

**Q8：如何更换匹配或变化检测算法？**  
实现 `src/chronospace/matching/base.py` 中的 `EntityMatcher` 和/或 `src/chronospace/memory/base.py` 中的 `ChangeDetector`，在 `build_container(settings, matcher=..., change_detector=...)` 注入即可。算法需满足接口类型与证据约束；详见 [docs/architecture.md](docs/architecture.md)。

**Q9：如何清空或重置数据？**  
当前界面不提供删除历史的功能。演示域可运行 `scripts/seed_demo.py --reset` 重建。真实域请先备份，再关闭应用后手动删除 `data/database/chronospace.db` 与 `data/images/real/` 下图片；不要删除单个数据库文件而保留部分不匹配的图片。此操作不可通过界面撤销，请谨慎。

**Q10：PowerShell 说无法加载 Activate.ps1 或找不到 pip 怎么办？**  
可以不激活虚拟环境，直接使用 `.\.venv\Scripts\python.exe -m streamlit run app.py`。当前 `.venv` 由 uv 创建，pip 未安装但依赖完整；要安装新依赖，使用 `uv pip install --python .\.venv\Scripts\python.exe ...` 或重建带 pip 的虚拟环境。确认使用的是 3.11：`.\.venv\Scripts\python.exe --version`。

**Q11：为什么没有真实的识别/实验指标？**  
V0.1.0 的目标是搭建框架与可运行的基线业务流程，禁止下载大模型、训练模型、伪造算法结果或实验指标。实验中心只展示“暂无实验数据”；见 [docs/roadmap.md](docs/roadmap.md)。

**Q12：数据在哪里，会不会上传到外部？**  
全部保存在本机 `data/`（或 `CHRONOSPACE_DATA_DIR`）。应用不调用外部 API，也不自动上传照片；Streamlit 使用统计已在 `.streamlit/config.toml` 中关闭。

## 文档

- [系统架构与算法扩展](docs/architecture.md)
- [数据库设计与约束](docs/database.md)
- [研发路线图](docs/roadmap.md)
- [开发日志与验收记录](docs/development_log.md)
- [AI 使用记录](docs/ai_usage_log.md)
- [演示数据说明](data/samples/README.md)

## 当前状态

- 版本：V0.1.0
- 已实际运行：Pytest（107 passed）、Streamlit 真实数据域与演示数据域、浏览器端到端验收（Chrome，临时隔离数据）。
- 人工审核状态：**待团队成员人工审核**；AI 使用与未确认事项见 [docs/ai_usage_log.md](docs/ai_usage_log.md)。
- 本项目为 2027 年中国大学生计算机设计大赛（4C）人工智能应用自主选题方向的研发框架；当前实现边界以本文档和路线图为准。
