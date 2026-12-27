# 数据库设计

## 1. 总体约定

- 数据库：SQLite 单机文件；真实域默认 `data/database/chronospace.db`，演示域默认 `data/database/demo.db`，由 `Settings` 集中决定。
- ORM：SQLAlchemy 2.x 声明式模型；V0.1 通过 `Base.metadata.create_all(engine)` 创建缺失表，不包含 Alembic 迁移。未来变更结构时应先引入迁移方案。
- 主键：应用生成的 UUID v4，数据库中以 36 字符字符串保存。物体名称、标签、提交令牌都不是实体的业务主键。
- 时间：ORM 使用自定义 `UTCDateTime` 类型；写入前统一换算 UTC 并以无时区 UTC 存入 SQLite，读取时附加 `timezone.utc`。领域模型拒绝无时区时间。
- JSON：`attributes`、`bounding_box`、`matching_candidates`、`details` 使用 SQLAlchemy `JSON`；检测框在领域对象中是 4 元浮点元组，在数据库中是 4 元数组。
- 图片：数据库只保存**相对于当前数据域图片根目录**的 POSIX 路径（如 `2026/12/<uuid>.png`）。绝对路径、反斜杠、盘符和 `..` 在领域校验与读取解析中被拒绝；证据图片文件缺失时界面提示，不会伪造图片。
- 数据域物理隔离：`spaces.is_demo` 与当前配置匹配；演示域与真实域使用不同的数据库文件和不同的图片根目录。演示 JSON 的 `is_demo=true` 在所有真实空间保存路径中被拒绝。
- 业务上不提供删除空间、快照、观测、事件、证据或关联历史的 API；应用层历史守卫在 flush 前拦截覆盖/删除。

## 2. 实体关系图

```mermaid
erDiagram
    SPACES ||--o{ ENTITIES : "拥有"
    SPACES ||--o{ SNAPSHOTS : "拥有"
    SPACES ||--o{ CHANGE_EVENTS : "拥有"
    SPACES ||--o{ DIFF_RUNS : "登记"
    SNAPSHOTS ||--o{ OBSERVATIONS : "包含原始观测"
    ENTITIES |o--o{ OBSERVATIONS : "可关联（可为空，可改绑）"
    ENTITIES ||--o{ CHANGE_EVENTS : "被判断"
    SNAPSHOTS |o--o{ CHANGE_EVENTS : "当前版本"
    SNAPSHOTS |o--o{ CHANGE_EVENTS : "历史版本（首版可为空）"
    CHANGE_EVENTS ||--o{ EVIDENCE : "关联证据"
    SNAPSHOTS ||--o{ EVIDENCE : "证据原图所属版本"
    OBSERVATIONS |o--o{ EVIDENCE : "证据指向原始观测"
    OBSERVATIONS ||--o{ ASSOCIATION_HISTORY : "追加关联历史"
    SNAPSHOTS |o--o{ DIFF_RUNS : "当前版本"
    SNAPSHOTS |o--o{ DIFF_RUNS : "历史版本（首版可为空）"
```

关系说明：

- 一个 Entity 可对应多个 Observation；一条 Observation 的 `entity_id` 允许为空（身份歧义/暂缓/未匹配）。
- 一个 Snapshot 包含多条 Observation；每条 Observation 固定属于一个 Snapshot。
- ChangeEvent 关联一个 Entity 与前后两个 Snapshot；对首个版本自动生成的首次事件，`previous_snapshot_id` 为 `NULL`。
- Evidence 同时关联 ChangeEvent、原图所属 Snapshot 与原始 Observation；`role` 说明它是历史版本、当前版本还是更早最近一次观测。
- `observation_association_history` 与 `diff_runs` 是支持审计与重算的扩展表，不改变原始观测和版本的内容。

## 3. 数据表结构

### 3.1 `spaces` — 现实空间

| 字段 | 类型 | 约束/默认 | 说明 |
| --- | --- | --- | --- |
| `id` | String(36) | PK | UUID |
| `name` | String(80) | NOT NULL，唯一约束 `uq_spaces_name` | 当前数据域内空间名唯一；名称不是实体 ID |
| `description` | String(500) | NOT NULL，默认 `""` | 可选说明 |
| `is_demo` | Boolean | NOT NULL，默认 false | 创建时取当前数据域配置；演示域为 true |
| `created_at` | UTCDateTime | NOT NULL | 创建时间（UTC） |
| `updated_at` | UTCDateTime | NOT NULL | 元数据更新时间（UTC）；不修改历史 |

### 3.2 `entities` — 现实实体

| 字段 | 类型 | 约束/默认 | 说明 |
| --- | --- | --- | --- |
| `id` | String(36) | PK | 稳定独立 UUID；禁止用名称作为唯一标识 |
| `space_id` | String(36) | FK → `spaces.id` ON DELETE CASCADE，NOT NULL，索引 | 所属空间 |
| `name` | String(120) | NOT NULL | 实体规范名称（初始来自观测 label，可人工新建） |
| `category` | String(80) | NOT NULL | 类别 |
| `attributes` | JSON | NOT NULL，默认 `{}` | 创建实体时的属性快照；已有实体不因后续观测自动改写 |
| `first_seen_at` | UTCDateTime | NULL | 由当前已关联观测重算的最小 `observed_at`；无观测时为 NULL |
| `last_seen_at` | UTCDateTime | NULL | 由当前已关联观测重算的最大 `observed_at` |
| `created_at` | UTCDateTime | NOT NULL | 实体创建时间（UTC） |

索引：`ix_entities_space_name_category(space_id, name, category)`。**没有** `(space_id, name)` 唯一约束，因此同一空间允许同名同类别多个实体。

### 3.3 `snapshots` — 场景版本

| 字段 | 类型 | 约束/默认 | 说明 |
| --- | --- | --- | --- |
| `id` | String(36) | PK | 版本稳定 UUID |
| `space_id` | String(36) | FK → `spaces.id` ON DELETE CASCADE，NOT NULL，索引 | 所属空间 |
| `version_number` | Integer | NOT NULL；唯一 `(space_id, version_number)` | 同空间内版本号唯一，按保存顺序递增；创建后不可修改 |
| `image_path` | String(500) | NOT NULL，领域安全相对路径校验 | 相对当前图片根目录的 POSIX 路径 |
| `image_sha256` | String(64) | NOT NULL；唯一 `(space_id, image_sha256)` | 原始上传字节的 SHA-256；同空间照片去重 |
| `captured_at` | UTCDateTime | NOT NULL | 实际拍摄时间（UTC），由界面输入本地时间+时区转换 |
| `created_at` | UTCDateTime | NOT NULL | 系统录入时间（UTC），与拍摄时间严格区分 |
| `description` | String(500) | NOT NULL，默认 `""` | 版本描述 |
| `view_type` | String(16) | NOT NULL，默认 `fixed` | 枚举 `fixed` / `free`；存枚举值 |
| `view_id` | String(80) | NOT NULL，默认 `desk-front` | 机位标识；固定视角必须非空，自由视角可为空 |
| `submission_token` | String(128) | NOT NULL，唯一约束 | 幂等提交令牌 |
| `submission_fingerprint` | String(64) | NOT NULL | 请求内容规范化后的 SHA-256 指纹；同令牌比对 |

索引：`ix_snapshots_space_captured(space_id, captured_at)`。

唯一约束：

- `uq_snapshots_space_version(space_id, version_number)`：防止同空间版本号覆盖/并发重号；
- `uq_snapshots_space_image(space_id, image_sha256)`：防止同空间重复保存同一照片；
- `submission_token` 唯一：防止同一表单提交重复创建版本。

没有更新/删除快照的仓储方法；ORM 守卫拦截任何 dirty/deleted 的 `SnapshotRow`。

### 3.4 `observations` — 物体观测

| 字段 | 类型 | 约束/默认 | 说明 |
| --- | --- | --- | --- |
| `id` | String(36) | PK | 观测 UUID |
| `snapshot_id` | String(36) | FK → `snapshots.id` ON DELETE RESTRICT，NOT NULL，索引 | 所属版本 |
| `entity_id` | String(36) | FK → `entities.id` ON DELETE RESTRICT，NULL，索引组合 | 当前关联实体；允许为空；可人工改绑并留历史 |
| `label` | String(120) | NOT NULL | 原始物体名称/标签（不随实体名称修改） |
| `category` | String(80) | NOT NULL | 原始类别 |
| `attributes` | JSON | NOT NULL，默认 `{}` | 原始属性 |
| `bounding_box` | JSON | NOT NULL | 4 个 0~1 数值的 `[x_min, y_min, x_max, y_max]`；宽高 ≥ 0.001 |
| `confidence` | Float | NOT NULL | 观测置信度，0~1 |
| `observed_at` | UTCDateTime | NOT NULL | 观测时间；保存时等于快照 `captured_at` |
| `source` | String(32) | NOT NULL | `manual` / `json_import` / `demo` / `detector` |
| `matching_status` | String(32) | NOT NULL | 见下方状态表 |
| `matching_confidence` | Float | NULL | 关联数值分数；缺失为 NULL，不伪造 |
| `matching_method` | String(40) | NOT NULL，默认 `none` | `none` / `baseline_rule` / `baseline_new_entity` / `manual` |
| `matching_candidates` | JSON | NOT NULL，默认 `[]` | 歧义候选实体 UUID 数组（算法输出留痕） |
| `created_at` | UTCDateTime | NOT NULL | 观测记录创建时间（UTC） |

索引：`ix_observations_snapshot(snapshot_id)`、`ix_observations_entity_observed(entity_id, observed_at)`。

领域校验：`entity_id` 与 `matching_status` 必须一致——已关联状态（`matched` / `new_entity` / `manual_confirmed`）必须有实体；未建立身份的其余状态必须 `entity_id=NULL`。

`matching_status` 取值：

| 值 | 中文界面 | 含义 |
| --- | --- | --- |
| `pending` | 待匹配 | 保存过程中的瞬态领域状态；不会作为已落库的最终自动状态 |
| `matched` | 基线规则匹配 | 唯一同名同类别规则绑定到已有实体 |
| `new_entity` | 规则新建身份 | 无同名同类别历史候选且当前唯一，登记为新实体；无关联置信度 |
| `ambiguous` | 身份歧义（未绑定） | 多个历史候选、当前多条同名同类别、或无历史但当前多条；不绑定 |
| `unmatched` | 未匹配 | 匹配器接口的“无候选”输出；编排层将唯一无候选观测转为 `new_entity` |
| `deferred` | 暂缓关联 | 人工选择暂不判断；保留未关联与候选 |
| `manual_confirmed` | 人工确认关联 | 人工确认/改绑/新建；`matching_confidence=1.0` 仅表示人工判断，不是算法概率 |

### 3.5 `change_events` — 变化事件

| 字段 | 类型 | 约束/默认 | 说明 |
| --- | --- | --- | --- |
| `id` | String(36) | PK | 事件 UUID；每次重算生成新事件 ID |
| `space_id` | String(36) | FK → `spaces.id` ON DELETE CASCADE，NOT NULL | 所属空间 |
| `entity_id` | String(36) | FK → `entities.id` ON DELETE RESTRICT，NOT NULL，索引 | 被判断的实体 |
| `previous_snapshot_id` | String(36) | FK → `snapshots.id` ON DELETE RESTRICT，NULL | 历史版本；首版首次登记事件为 NULL |
| `current_snapshot_id` | String(36) | FK → `snapshots.id` ON DELETE RESTRICT，NOT NULL，索引 | 当前版本 |
| `event_type` | String(32) | NOT NULL | `first_observed` / `moved` / `unchanged` / `not_observed` / `reappeared` / `uncertain` |
| `confidence` | Float | NOT NULL | 0~1；语义随事件类型变化，见 3.8 |
| `description` | Text | NOT NULL | 中文规则说明，包含解释边界 |
| `created_at` | UTCDateTime | NOT NULL | 该推断写入/重算时间（UTC） |
| `source` | String(32) | NOT NULL | 当前为 `rule_baseline`；未来可扩展人工/其他算法来源 |
| `algorithm_version` | String(80) | NOT NULL | 产生该事件的算法版本，如 `baseline-fixed-view-center-v0.1` |
| `details` | JSON | NOT NULL，默认 `{}` | 规则参数、前后中心点、距离、证据观测 ID、原因码等 |
| `is_active` | Boolean | NOT NULL，默认 true | 当前活动推断；重算后旧事件改为 false |
| `superseded_at` | UTCDateTime | NULL | 被新推断取代的时间（UTC）；非活动事件必填 |

索引：`ix_events_space_pair_active(space_id, previous_snapshot_id, current_snapshot_id, is_active)`、`ix_events_entity(entity_id)`、`ix_events_current(current_snapshot_id)`。

**活动与非活动**：

- 同一版本对 `(previous_snapshot_id, current_snapshot_id)` 可同时有活动与非活动事件，但只会有一组活动事件；
- 身份关联修正后，包含被修改观测所属快照的所有已登记版本对，其旧活动事件被设置为 `is_active=false`、`superseded_at=now`；旧事件正文与旧证据保留；
- 新事件重新生成并成为活动事件；旧事件仍可按 ID 直接查询/追溯；
- 时间线与仪表盘只展示“紧邻上一版本 → 当前/最新版本”的活动事件；版本对比按所选版本对查询活动事件。

没有更新事件正文的入口；ORM 允许更新的字段只有 `is_active` 与 `superseded_at`。

### 3.6 `evidence` — 视觉证据

| 字段 | 类型 | 约束/默认 | 说明 |
| --- | --- | --- | --- |
| `id` | String(36) | PK | 证据 UUID |
| `change_event_id` | String(36) | FK → `change_events.id` ON DELETE RESTRICT，NOT NULL，索引 | 所属变化事件 |
| `snapshot_id` | String(36) | FK → `snapshots.id` ON DELETE RESTRICT，NOT NULL | 证据原图所属版本 |
| `observation_id` | String(36) | NULL | 对应原始观测 UUID（V0.1 中每条证据均由观测生成） |
| `image_path` | String(500) | NOT NULL | 原图相对路径，复制自快照，保证可追溯 |
| `bounding_box` | JSON | NULL | 原始检测框；与 Observation 保存时一致 |
| `role` | String(40) | NOT NULL，默认 `current` | `previous`（历史版本）/ `current`（本次版本）/ `last_observed`（更早的最近一次观测） |
| `created_at` | UTCDateTime | NOT NULL | 证据建立时间 |

证据表只追加；没有更新/删除入口；ORM 守卫拦截 dirty/deleted 的 `EvidenceRow`。证据展示顺序固定为 previous → last_observed → current。读取图片时界面在内存副本上绘制检测框，不修改磁盘原图。

### 3.7 `observation_association_history` — 关联变更历史

| 字段 | 类型 | 约束/默认 | 说明 |
| --- | --- | --- | --- |
| `id` | String(36) | PK | 历史记录 UUID |
| `observation_id` | String(36) | FK → `observations.id` ON DELETE RESTRICT，NOT NULL，索引 | 被调整的观测 |
| `previous_entity_id` | String(36) | NULL | 变更前关联实体 |
| `new_entity_id` | String(36) | NULL | 变更后关联实体 |
| `previous_status` / `new_status` | String(32) | NOT NULL | 关联状态前后值 |
| `previous_method` / `new_method` | String(40) | NOT NULL | 关联方法前后值 |
| `previous_confidence` / `new_confidence` | Float | NULL | 关联分数前后值 |
| `reason` | String(300) | NOT NULL，默认 `""` | 系统或人工理由 |
| `actor` | String(40) | NOT NULL，默认 `user` | 初始自动记录为 `system:baseline-v0.1`；人工操作为 `user` |
| `created_at` | UTCDateTime | NOT NULL | 追加时间（UTC） |

索引：`ix_association_history_observation(observation_id, created_at)`。只追加，无更新/删除入口；ORM 守卫拦截 dirty/deleted。

### 3.8 `diff_runs` — 已计算版本对登记

| 字段 | 类型 | 约束/默认 | 说明 |
| --- | --- | --- | --- |
| `id` | String(36) | PK | 登记 UUID |
| `pair_key` | String(100) | NOT NULL，唯一 | `"{previous_uuid 或 none}:{current_uuid}"`，避免 `NULL` 在唯一约束中的重复问题 |
| `space_id` | String(36) | FK → `spaces.id` ON DELETE CASCADE，NOT NULL | 所属空间 |
| `previous_snapshot_id` | String(36) | FK → `snapshots.id` ON DELETE RESTRICT，NULL | 历史版本（首版登记为 NULL） |
| `current_snapshot_id` | String(36) | FK → `snapshots.id` ON DELETE RESTRICT，NOT NULL | 当前版本 |
| `computed_at` | UTCDateTime | NOT NULL | 最近一次计算/重算时间 |
| `algorithm_version` | String(80) | NOT NULL | 最近一次使用的算法版本 |

索引：`ix_diff_runs_space_current(space_id, current_snapshot_id)`。它的作用不是保存指标，而是保证“即使某版本对暂时没有任何事件（例如全部观测未关联），未来人工确认身份后仍能找到并重算它”。它不是用户可见的历史事实，重算时更新 `computed_at`/`algorithm_version`。

## 4. 约束、事务与不可变保护

### 4.1 数据库约束

- 外键开启（每个 SQLite 连接 `PRAGMA foreign_keys=ON`）；历史表对被引用记录使用 `ON DELETE RESTRICT`。
- 唯一约束：空间名称；版本号（按空间）；照片哈希（按空间）；提交令牌；`diff_runs.pair_key`。
- 版本号/照片哈希/令牌的唯一性在并发或页面重提时提供数据库层兜底；`VersionManager` 捕获 `IntegrityError` 后回滚并向界面给出中文冲突提示。
- `spaces.name` 的唯一性仅用于空间管理；实体没有名称唯一约束。

### 4.2 事务边界

- 保存一个版本是一个事务：快照、观测、新实体、关联历史、图片写入清理、事件/证据、版本对登记全部在同一会话事务内。
- 若任一步失败，数据库回滚，`VersionManager` 清理本次写入的图片；不会留下“有版本无观测”“有事件无证据”等半成品。
- `Database.session_scope` 正常退出提交，任何异常在回滚后原样重抛；业务异常由界面转为中文提示。
- 查询、版本对比首次落库、人工关联及其重算也各自在事务中完成；不会出现只改一半关联或只标记一半事件的活动状态。

### 4.3 ORM 历史不可变守卫

`storage/database.py` 通过 SQLAlchemy `Session.before_flush` 监听器在写入数据库前检查：

- `snapshots`、`evidence`、`observation_association_history`：任何字段的修改（dirty）都抛出 `ImmutableRecordError`；
- `observations`：只有 `entity_id`、`matching_status`、`matching_confidence`、`matching_method`、`matching_candidates` 五个身份关联字段允许更新；标签、类别、属性、检测框、置信度、观测时间、来源等原始内容的修改被拒绝；
- `change_events`：只允许修改 `is_active` 与 `superseded_at`，正文、算法版本、details 等不可改写；
- 删除 `spaces`、`snapshots`、`observations`、`change_events`、`evidence`、`observation_association_history` 的对象会被拒绝。

该守卫保护正常的 ORM 应用路径；直接使用外部 SQLite 工具改写数据库文件不在应用可防护范围内。仓储层本身也不提供快照/观测/事件/证据的更新或删除方法（关联更新走专用 `update_association`）。

## 5. 变化事件 `confidence` 与 `details` 语义

| 事件 | `confidence` | 说明 |
| --- | --- | --- |
| `FIRST_OBSERVED` / `REAPPEARED` | 代表当前观测的置信度 | 不代表“首次/再次出现”这个物理事件的概率 |
| `MOVED` / `UNCHANGED` | `min(历史代表观测置信度, 当前代表观测置信度)` | 仅衡量所用两次观测的下限；不是移动/未移动的分类准确率 |
| `UNCERTAIN` | 同上（两代表观测较小值） | 置信度只反映观测质量，不改变“不确定”的结论 |
| `NOT_OBSERVED` | 固定 `1.0` | 表示“当前版本记录中确实没有该实体的已关联观测”这一记录事实；不表示物体不存在，也不代表检测器覆盖充分 |

`details` 中常见字段：

- `rule`：规则名称；
- `previous_observation_id` / `prior_observation_id` / `current_observation_id`：建立证据关联的原始观测 ID；
- `previous_center` / `current_center`：归一化画面中心点 `[x, y]`；
- `distance`、`threshold`：归一化中心点欧氏距离与配置阈值；
- `coordinate_space: "normalized_image_2d"`、`is_3d_displacement: false`；
- `reason_code` / `reason`：`UNCERTAIN` 的原因（例如 `VIEW_NOT_COMPARABLE`、`MULTIPLE_OBSERVATIONS_PER_ENTITY`）；
- `not_just_appeared: true`、`absence_is_not_removal: true` 等解释性标志。

这些字段只用于解释与证据关联，不把二维坐标提升为三维或四维结论。

## 6. 数据访问与空间隔离

- 所有业务查询都显式接收 `space_id`；版本、观测、事件、证据、实体均通过所属空间进行过滤；跨空间读取、比较、改绑和证据查询会抛出 `NotFoundError` 或 `InvalidAssociationError`。
- 实体匹配调用方只传入同空间实体，`VersionManager` 再次校验 `MATCHED` 的实体 ID 属于当前空间；人工改绑的目标实体必须属于当前空间。
- `QueryService.get_event_evidence(event_id, space_id)` 先确认事件属于该空间，再返回证据；不会仅凭证据 ID 跨空间读取。
- 同一空间允许同名实体；测试验证同名实体得到不同 UUID 与不同实体编号，并分别拥有各自历史。

## 7. 数据域与文件布局

| 数据域 | 数据库 | 图片根目录 | 种子/用途 |
| --- | --- | --- | --- |
| `real` | `data/database/chronospace.db` | `data/images/real/` | 用户真实数据；默认空库 |
| `demo` | `data/database/demo.db` | `data/images/demo/` | `scripts/seed_demo.py` 生成的合成演示空间 |

可选覆盖：`CHRONOSPACE_DATA_DIR`、`CHRONOSPACE_DATABASE_URL`、`CHRONOSPACE_IMAGE_ROOT`；`seed_demo.py --reset` 明确拒绝带数据库/图片根目录覆盖的运行，防止误删非演示存储。演示种子的样本 JSON 与合成源图位于 `data/samples/`，不写入真实图片目录。

## 8. 备份、迁移与后续扩展

- **备份**：关闭应用后成对复制当前数据域数据库文件与图片根目录（真实域为 `chronospace.db` + `images/real/`）。
- **迁移**：V0.1 没有迁移框架。升级时若表结构变化，应先备份数据并引入 Alembic 或编写经过测试的迁移脚本，不要直接删除旧数据库。
- **后续扩展点**：`change_events.algorithm_version`、`diff_runs.algorithm_version`、`observations.source`、`matching_method` 已为算法版本与实验来源留出字段；实验数据目录另行规划，不与业务表混淆。
- **尚未建立**：独立实验记录表、模型版本表、多用户表、三维坐标/相机参数表、软删除/归档表。这些属于路线图后续版本，当前不伪装存在。
