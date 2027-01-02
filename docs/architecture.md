# 系统架构

## 1. 定位与边界

ChronoSpace V0.1.0 是**模块化单体**的本地研发框架，目标是把“场景观测、不可变版本、身份关联、变化推断、证据追溯”这条最小业务闭环跑通，并把未来算法模块的替换点固定下来。

当前实现的关键边界：

- 场景是现实空间的二维照片观测历史，不是三维重建；
- 位置是检测框的归一化二维画面坐标，不是现实世界坐标；
- 变化事件是可解释的基线规则推断，不是物理世界事实或生成式模型输出；
- 身份关联基线只做“同名同类别且两侧都唯一”的简单规则，不是原创算法；
- 主应用业务/数据库/Streamlit 未接入真实检测或特征模型、不调用在线 API、不训练模型；**Task 002** 另提供独立的本地视觉实验模块 `vision/`（Grounding DINO Tiny，预训练权重从公开仓库下载到本地，仅独立脚本推理，未接入主业务流程），详见 [vision.md](vision.md)；
- **Task 003** 在 `vision_lab.py`、`start_vision_lab.ps1` 与 `src/chronospace/vision_lab/` 中新增独立视觉识别实验台：拥有独立 SQLite 实验库（`experiments/vision_lab/lab.sqlite`，已忽略）、独立 Streamlit 页面、交互式标注画布、原始预测/标注版本/历史只追加保护、同类别 NMS、扩展词表与人工确认标注上的 P/R/F1 评测；不导入主应用容器/主数据库模型，不修改主业务或主界面，详见 [vision_lab.md](vision_lab.md)；
- **Task 004** 在实验台内新增「实例分割与裁剪」模式：本地 SAM 2.1 Tiny（`models/sam2.1-hiera-tiny/`，Apache-2.0，离线、GPU 优先/CPU 备用）以 Grounding DINO 检测框或人工点/框提示生成原分辨率掩码；独立追加保存 SAM 模型掩码（`segmentations`）、人工版本/确认掩码（`mask_revisions`）与操作历史（`mask_history`），原始框仍在 `raw_predictions`；原分辨率三类裁剪与透明 RGBA 抠图落盘在已忽略 `experiments/vision_lab/{masks,crops}/`；实验库首次升级前自动 SQLite 备份，未改主业务/主库/主界面、未训练、未接入多模态识别或身份关联（仅预留 `list_recognition_objects` 接口），详见 [segmentation.md](segmentation.md)；
- “实验中心”只有框架，没有真实实验指标。

系统的核心数据原则直接体现在架构中：

1. 观测（Observation）与实体（Entity）分离，观测可暂时没有 `entity_id`；
2. 只有已关联身份的观测才参与实体级变化事件，未关联观测单独向用户提示；
3. 未观测不生成“已移除”结论；不可比条件返回 `UNCERTAIN`；
4. 版本、证据、关联历史是不可变记录；旧变化事件只标记为非活动并保留；
5. 任何变化判断都带证据引用；任何人工修正都追加审计记录。

## 2. 整体架构

```mermaid
flowchart TB
    subgraph UI["界面层 · src/chronospace/ui + app.py"]
        DASH["工作台"]
        CAP["场景采集"]
        TL["历史时间线"]
        CMP["版本对比"]
        SRCH["物体检索"]
        EXP["实验中心（占位）"]
    end

    subgraph SERVICES["业务服务层 · services/"]
        SS["SpaceService\n空间管理"]
        OS["ObservationService\n保存、导入、人工关联"]
        QS["QueryService\n工作台/时间线/对比/检索"]
    end

    subgraph MEMORY["记忆层 · memory/"]
        VM["VersionManager\n版本保存编排"]
        DE["DiffEngine\n上下文加载 + 证据落库"]
        CD["ChangeDetector 接口\nBaselineChangeDetector"]
        HS["HistoryService\n实体历史"]
    end

    subgraph ALGO["可替换算法接口"]
        OD["ObjectDetector\nManual/Mock 适配器；真实模型待接入"]
        FE["FeatureExtractor\n待开发"]
        EM["EntityMatcher 接口\nBaselineEntityMatcher"]
        SC["SimilarityCalculator 接口\nCosineSimilarityCalculator"]
        SCH["perception.schema\n观测 JSON 严格校验"]
    end

    subgraph STORAGE["持久化层 · storage/ + 本地文件系统"]
        REPO["Repositories\n事务内仓储"]
        DB[("SQLite\nchronospace.db / demo.db")]
        FS["本地图片\nimages/real / images/demo"]
    end

    UI --> SERVICES
    SERVICES --> VM
    SERVICES --> DE
    SERVICES --> HS
    QS --> DE
    QS --> HS
    VM --> EM
    VM --> SCH
    VM --> DE
    VM --> REPO
    DE --> CD
    HS --> REPO
    REPO --> DB
    VM --> FS
    UI -. "只读加载本地图片" .-> FS
    CD -. "可选注入" .-> EM
    EM -. "未来使用" .-> FE
    FE -. "未来使用" .-> SC
    OD -. "未来接入服务前" .-> SCH
```

### 各层职责

| 层 | 目录 | 职责 |
| --- | --- | --- |
| 入口/装配 | `app.py`、`container.py` | Streamlit 配置、缓存容器、路由；组合根根据配置装配数据库、算法模块与三个服务 |
| 界面层 | `ui/` | 中文界面、表单校验展示、图片/检测框渲染、调用服务；不直接操作 SQLAlchemy 或算法实例 |
| 业务服务层 | `services/` | 空间用例、观测保存/导入/人工身份关联用例、只读查询用例；管理事务边界 |
| 记忆层 | `memory/` | 版本保存编排、基线变化检测、差异结果与证据落库、实体历史查询；算法与编排分离 |
| 感知层 | `perception/` | 场景/区域/检测对象类型；人工与模拟检测适配器；严格 JSON Schema 与中文错误提示；未来真实检测/特征模型接口 |
| 匹配层 | `matching/` | 实体匹配抽象、基线唯一规则、相似度抽象与余弦相似度实现 |
| 领域层 | `domain/` | 不可变 Pydantic 领域模型、枚举、归一化检测框/时区/关联一致性校验；不依赖数据库/界面/具体算法 |
| 存储层 | `storage/` | SQLAlchemy ORM 模型、SQLite 引擎/事务、历史不可变守卫、仓储与空间范围查询 |
| 通用工具 | `utils/` | UTC/展示时区、脱敏日志、图片校验/规范化/标注渲染 |
| 演示数据 | `demo.py`、`scripts/seed_demo.py` | 合成演示图生成、演示域种子；强制演示数据域，失败回滚 |

## 3. 目录调整说明

在建议结构基础上增加了以下文件/模块，原因如下：

- `container.py`：集中依赖注入。未来用 PyTorch 实现新的 `EntityMatcher`/`ChangeDetector` 时只需在组合根替换实现。
- `errors.py`：统一业务异常与中文错误语义，界面层可以可靠区分校验、冲突、未找到、演示隔离等错误。
- `domain/base.py`、`utils/time.py`：统一不可变模型配置、UTC 时间校验和相对路径校验；避免各模块重复实现。
- `perception/schema.py`：观测输入 Schema 与检测接口解耦；Pydantic 严格校验与中文错误格式化集中实现。
- `memory/base.py`：定义 `ChangeDetector` 与 `DiffContext`，与 `ObjectDetector`、`EntityMatcher`、`SimilarityCalculator` 保持一致的抽象风格。
- `ui/components.py`、`ui/experiments.py`：公共样式/展示组件与第六个页面（实验中心）独立成文件。
- `demo.py`、`data/samples/images/`：让演示场景的合成图片可由确定性脚本生成，并与真实数据物理隔离。
- `requirements.lock.txt`、`.streamlit/config.toml`、`docs/screenshots/`：记录验证环境、固定界面主题与关闭使用统计、保存演示截图。
- `tests/` 辅助文件与更多测试：`tests` 作为包，`support.py` 提供临时库上的图像与调用封装，`conftest.py` 统一独立临时环境。

## 4. 核心业务流程

### 4.1 保存场景版本

入口：`ObservationService.save_snapshot(...)` / `save_from_json(...)` → `VersionManager.save(...)`。

```mermaid
sequenceDiagram
    actor User as 用户
    participant UI as 场景采集页面
    participant OS as ObservationService
    participant VM as VersionManager
    participant M as EntityMatcher
    participant DB as SQLite（单事务）
    participant FS as 本地图片目录
    participant DE as DiffEngine

    User->>UI: 上传照片、填写时间/视角、录入或导入观测
    UI->>OS: 点击“保存场景版本”并带幂等令牌
    OS->>VM: save(...)
    VM->>VM: 严格校验图片与观测输入
    VM->>DB: 查询提交令牌、照片哈希、下个版本号
    alt 令牌与请求指纹相同
        VM-->>UI: 返回既有版本（created=False），不新增记录
    else 同一空间已有同照片
        VM-->>UI: DuplicateSnapshotError（中文提示，不覆盖）
    else 新版本
        VM->>M: match(同空间已有实体, 新观测)
        M-->>VM: matched / unmatched / ambiguous（含候选与分数）
        VM->>DB: 写入实体（新身份）、快照、观测、初始关联历史
        VM->>FS: 原子写入规范化图片
        VM->>DB: flush，校验外键与唯一约束
        VM->>VM: 依据已关联观测重算实体首次/最后观测时间
        VM->>DE: compare(上一版本 → 新版本, persist=True)
        DE->>DB: 写入活动事件、证据、版本对登记
        alt 任一步失败
            DB-->>VM: 回滚事务
            VM->>FS: 删除本次新写入的图片
            VM-->>UI: 抛出中文业务异常，不提示成功
        else 提交成功
            VM-->>UI: SaveSnapshotResult（版本、观测、事件、未关联数）
        end
    end
```

关键点：

- **版本号**由同空间当前最大版本号 + 1 生成，数据库唯一约束 `(space_id, version_number)` 兜底。
- **幂等**：同一个提交令牌 + 同一个请求指纹（空间、图片哈希、拍摄时间、描述、视角、机位、来源、有序观测列表）返回既有版本；同令牌不同请求指纹被拒绝。
- **重复照片保护**：同一空间同一原始上传字节的 SHA-256 只能出现一次；不同空间可保存相同照片。
- **失败原子性**：图片先写临时文件再原子替换到最终文件；若事务提交失败，本次文件被删除，数据库不留下版本/实体/观测/证据。
- **歧义不猜测**：匹配器返回 `AMBIGUOUS` 时观测不绑定任何实体；系统为每条观测保存初始关联历史。无同名同类别历史实体且当前组唯一的 `UNMATCHED` 观测会登记为**新实体**（`NEW_ENTITY`），不推断为任何旧实体。

### 4.2 变化检测

`DiffEngine.compare(space_id, previous_snapshot_id, current_snapshot_id, repos, persist=True)`：

1. 校验空间与两个版本；要求版本号 `previous < current` 且不能比较自身。
2. 若该版本对已有活动事件且 `persist=True`，直接复用既有活动事件与证据（重复查看不重复写）。
3. 读取两版本全部观测、同空间实体和更早的已关联观测，构造 `DiffContext`。
4. 调用注入的 `ChangeDetector.detect(context)`；基线实现为 `BaselineChangeDetector`。
5. 根据事件 `details` 中的原始观测 ID 建立 `Evidence`（previous / last_observed / current 角色）、写入事件与证据，并登记版本对 `diff_runs`；即使事件数为 0 也登记版本对。
6. 返回 `DiffResult`，其中未关联身份的观测单独放在 `unresolved_*_observations`，不混入实体级事件。

基线检测规则：

| 条件 | 事件类型 | 说明 |
| --- | --- | --- |
| 当前版本记录到某实体，且截至当前版本没有任何更早的已关联观测 | `FIRST_OBSERVED` | 只说明首次进入记录，不代表物体刚刚出现；首版保存时 `previous_snapshot_id` 为 `None` |
| 历史、当前都记录到；两版本均为固定机位且机位标识一致；同一实体在两版本各只有一条已关联观测；中心点距离 > 阈值 | `MOVED` | 仅归一化二维画面位置变化；置信度取两次观测置信度较小值 |
| 同上，但距离 ≤ 阈值 | `UNCHANGED` | 仅表示未检测到明显画面位置变化 |
| 历史、当前都记录到，但视角不可比（任一为自由视角，或固定机位标识不同） | `UNCERTAIN` | 原因记录在 `details.reason_code` / `reason`；仍附两版本证据 |
| 历史、当前都记录到，但某版本同一实体有多条已关联观测 | `UNCERTAIN` | 不任意选择“唯一位置” |
| 上一对比版本记录到、当前未记录到 | `NOT_OBSERVED` | 不代表不存在或已移除；只附历史证据 |
| 上一对比版本未记录到、当前记录到，且更早版本曾记录到 | `REAPPEARED` | 附更早最近一次观测与当前观测证据 |
| 上一对比版本与当前都未记录到，但更早版本曾记录到 | `NOT_OBSERVED` | 持续保留“本次未观测”的记录；证据指向更早最近一次观测 |

同一版本中同一实体有多条观测时，证据展示选置信度最高（ID 排序稳定）的一条；位置判定仍为 `UNCERTAIN`。

**事件 `confidence` 的语义**（不是统一概率）：

- `FIRST_OBSERVED` / `REAPPEARED`：代表观测的置信度；
- `MOVED` / `UNCHANGED` / `UNCERTAIN`：参与比较的两条代表观测置信度的较小值；
- `NOT_OBSERVED`：固定 1.0，表示“该版本记录中确实没有该实体的已关联观测”这一记录事实的规则确定性，**不是**“物体不存在”的概率，也不是检测覆盖率。
- 候选匹配分数是固定规则分（默认 0.6）；人工确认写入 1.0 仅表示人工判断，算法置信度缺失时保持 `None`，不伪造分数。

### 4.3 人工身份关联与旧推断保留

入口：`ObservationService.resolve_observation(space_id, observation_id, action=..., entity_id=..., reason=...)`。

- `action="defer"`：仅未关联观测可用；设置 `DEFERRED`，保留候选列表，不改实体归属。
- `action="create_new"`：创建新的稳定 UUID 实体并关联；新实体属性取该观测的原始属性副本。
- `action="bind_existing"`：人工确认/改绑到同空间已有实体；更新观测关联状态为 `MANUAL_CONFIRMED`、方法为 `MANUAL`。

所有动作都：

1. 只更新观测的关联字段，原始标签、类别、属性、检测框、置信度、观测时间、来源不变；
2. 追加 `observation_association_history` 记录（前后实体/状态/方法/分数、原因、操作者、UTC 时间）；
3. 按该观测重新计算新旧实体的首次/最后观测时间；
4. 若实体归属改变，从 `diff_runs` 找出所有包含该观测所属快照的已登记版本对，先将活动事件标记为非活动（保留正文与证据），再按新关联重算并写入新的活动事件与证据。

这保证“新证据可以修正历史推断，但保留修正记录”。系统不提供删除原始观测、删除版本或删除事件的接口。

### 4.4 查询与界面展示

- `QueryService.dashboard`：最新版本号的照片/观测 + **最新版本与紧邻上一版本**的活动事件；最近观测时间取空间全部观测的最大 `observed_at`。
- `QueryService.timeline`：按版本号找到紧邻上一版本，只展示该连续版本对的活动事件；非相邻版本对（用户在“版本对比”里额外比较产生的）不会混入默认时间线。
- `QueryService.compare_versions`：按用户选择的历史/当前版本对调用 `DiffEngine`，首次比较时持久化，重复查看复用；校验历史版本号小于当前版本号。
- `QueryService.search`：名称包含检索；每个实体 UUID 独立返回；用 `EntityHistory` 提供首次/最后观测、历史位置、未观测记录与证据定位信息。
- 界面所有图片均由 `utils.image_utils` 从本地路径读取并在**内存副本**上绘制检测框；原始证据文件不被修改。

### 4.5 时间与数据域

- 拍摄时间（`captured_at`）与录入时间（`created_at`）分开存储；领域模型拒绝无时区时间；存储层统一 UTC，界面按配置时区（默认 `Asia/Shanghai`）展示。
- “历史时间线”按 `captured_at` 排序展示版本；版本号、连续差异计算和 `diff_runs` 按保存顺序（版本号）工作。这样可以支持补录旧照片，同时不破坏版本不可变性和差异重算的一致性。
- `real` 数据域：`data/database/chronospace.db` + `data/images/real/`；`demo` 数据域：`data/database/demo.db` + `data/images/demo/`。数据库只保存相对当前图片根目录的 POSIX 路径。
- 演示 JSON 的 `is_demo=true` 在真实空间保存时被 `VersionManager` 拒绝（`DemoIsolationError`）；演示域内所有观测来源统一记录为 `demo`。

## 5. 算法接口与扩展方式

| 接口 | 文件 | 输入 | 输出 | V0.1 实现 | 状态 |
| --- | --- | --- | --- | --- | --- |
| `ObjectDetector` | `perception/base.py` | `SceneImage`（RGB `uint8` 数组 + 可选路径） | `list[DetectedObject]` | 主流程：`ManualDetector`、`MockDetector`；Task 002 独立视觉模块：`chronospace.vision.detector.GroundingDinoDetector`（本地零样本检测，尚未接入主流程） | 实验实现已验证；主流程集成待办 |
| `FeatureExtractor` | `perception/base.py` | `ImageRegion`（RGB 数组 + 可选归一化框） | 一维 `np.ndarray` 特征向量 | 无 | **待开发**；已明确标记，不伪造 |
| `EntityMatcher` | `matching/base.py` | 同空间 `Sequence[Entity]`、当前 `Sequence[Observation]` | `MatchResult`（逐观测的 matched/unmatched/ambiguous、候选、分数、原因） | `BaselineEntityMatcher`（唯一同名同类别规则） | 可替换，已验证独立测试 |
| `SimilarityCalculator` | `matching/base.py` | 两个一维特征向量 | `float` 相似度 | `CosineSimilarityCalculator` | 已实现；零向量/维度/非有限值/空向量明确抛 `InvalidFeatureVectorError`（`ValueError` 子类） |
| `ChangeDetector` | `memory/base.py` | `DiffContext`（空间、前后版本、实体、前后观测、更早历史观测） | `list[ChangeEvent]` | `BaselineChangeDetector`（固定视角归一化中心点规则） | 可替换，已验证独立测试 |

### 替换示例

```python
# 伪代码：未来在组合根注入自己的实现，无需改界面或服务
from chronospace.container import build_container
from chronospace.config.settings import Settings

settings = Settings.from_env()
app = build_container(
    settings,
    matcher=MyFeatureEntityMatcher(feature_extractor=MyFeatureExtractor(), threshold=0.82),
    change_detector=MyChangeDetector(),
)
```

要求与注意事项：

- 新实现应符合接口文档中的输入/输出类型；`EntityMatcher` 对歧义观测必须返回 `AMBIGUOUS` 且不绑定实体；无法确定时应降低置信度或返回不确定状态，不得为了“有结果”而猜测。
- 新实现不得跨空间绑定；`VersionManager` 会把同空间实体传入，并校验 `MATCHED` 返回的实体是否属于当前空间。
- `ChangeDetector` 返回的事件必须在 `details` 中提供原始观测 ID（`previous_observation_id`、`current_observation_id`、`prior_observation_id` 等）以便 `DiffEngine` 自动建立证据；如增加新的证据引用键，需要同步扩展 `DiffEngine._build_evidence` 的角色映射。
- 算法版本通过 `algorithm_version` 记录在 `change_events` 和 `diff_runs`；`source` 区分规则来源，后续可扩展枚举。
- 特征提取、匹配、变化检测的模型/权重/API 不得硬编码在界面或领域层；当前阶段不引入任何模型权重或在线调用。

## 6. 事务、并发与异常处理

- 每个业务用例通过 `Database.session_scope()` 获取独立 `Session`；正常退出提交，任何异常回滚后重新抛出。
- SQLite 开启 `PRAGMA foreign_keys=ON`；`check_same_thread=False` 以支持 Streamlit 的线程执行；未引入 Redis/Kafka/消息队列。
- Streamlit 资源缓存仅缓存应用容器（引擎/服务），不跨请求复用数据库 Session。页面刷新/重复提交依赖幂等令牌、唯一约束与照片哈希，不依赖前端状态。
- 保存失败回滚时，`VersionManager` 清理尚未提交的图片文件；日志只记录空间 ID、异常类型等非敏感信息。
- 事务内的父子写入采用分阶段 `flush()`（实体/快照 → 观测 → 关联历史 → 差异事件/证据），保证 SQLite 外键检查通过。

## 7. 演示数据域

- `src/chronospace/demo.py` 定义四个合成场景和确定性绘制逻辑；生成 `data/samples/images/demo_desk_*.png`（DEMO 水印、合成示意物体）。
- `scripts/seed_demo.py --reset` 强制 `data_mode="demo"` 且忽略 `CHRONOSPACE_DATABASE_URL` / `CHRONOSPACE_IMAGE_ROOT` 覆盖；`--reset` 只删除默认演示库与演示图片目录。
- 种子使用正常的 `ObservationService.save_from_json` 业务流程，因此事件、证据、日期和观测都来自真实基线计算，非预填状态；四个版本覆盖六类事件：`FIRST_OBSERVED` 5、`MOVED` 2、`UNCHANGED` 3、`NOT_OBSERVED` 4、`REAPPEARED` 1、`UNCERTAIN` 4（共 19 条活动事件、5 个实体、15 条观测）。
- 测试验证演示种子后真实库里原有数据字节不变，演示库内没有非 `demo` 来源观测。

## 8. 已知设计限制

- SQLite 是单机文件数据库；不适合多实例、多写者或远程部署。
- 基线匹配只能处理最简单的名称+类别唯一情形；对“同一实体的类别名称在两个版本不一致”“同名不同物体”等情形不具备视觉辨别能力，需要人工确认。
- 基线位置判断仅对固定机位、相同机位标识、同实体单条观测的归一化中心点位移有效；未做透视、分辨率或相机姿态校正。
- `create_all` 不是迁移工具；未来数据库结构变化需要引入 Alembic 或兼容迁移方案。
- ORM 不可变守卫防止正常应用路径和普通 ORM 误改；能直接写 SQLite 文件或执行原生 SQL 的用户不在应用层保护范围内。
- OpenCV 已在主应用依赖中，但 V0.1 基线没有使用视觉模型或复杂图像算法。Task 002 的 Grounding DINO Tiny 检测、Task 003 的实验台标注/评测与 Task 004 的 SAM 2.1 Tiny 分割/裁剪均在独立 `.venv-vision` 与独立实验目录中运行，尚未接入主流程；不要把依赖存在误解为已完成真实分割精度评测、特征提取、实体匹配或生产化目标检测。
