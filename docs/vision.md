# 视觉实验模块：Grounding DINO Tiny 本地部署（Task 002）

## 1. 范围与状态

本模块在**不修改现有业务逻辑、数据库、Streamlit 主界面**的前提下，提供独立的本地 AI 自动识别第一阶段能力：

- 在独立的 `.venv-vision` 环境中部署 GPU 版 PyTorch、torchvision、Transformers；
- 把公开预训练模型 `IDEA-Research/grounding-dino-tiny` 下载到项目本地，固定提交版本；
- 本机照片输入 → 本地零样本检测 → 中文标签映射 → 绘制检测框 → 输出与现有 `DetectedObject` 完全兼容的 JSON；
- 记录真实推理耗时与 PyTorch 峰值显存；
- 下载完成后强制离线加载模型，推理阶段不上传任何照片。

**边界**：这是独立视觉实验，不是已接入应用的自动录入功能；主界面仍需手动导入生成的 JSON 并人工核对。没有训练模型、没有接入付费 API、没有伪造识别结果或测试数据，也没有进行 Git 提交/推送。

> **Task 003 更新（2027-01-01）**：在本文的独立模块之上新增了 [视觉识别实验台](vision_lab.md)（`vision_lab.py`、`start_vision_lab.ps1`）。`taxonomy.py` 现另提供 `EXTENDED_TARGET_CLASSES`（14 类：增加眼镜、耳机盒、笔记本电脑、显示器、线缆、音箱），原 `TARGET_CLASSES` 8 类仍保留；`GroundingDinoDetector` 支持运行期动态阈值、同类别 NMS（`nms_iou_threshold` 默认 0.45，传 `None` 关闭）与 `set_vocabulary()` 不重载模型切换词表；`test_inference.py` 新增 `--nms-iou/--no-nms`，并修复演示图片的 `is_demo` 标记。`requirements-vision.txt` 新增 Streamlit、pandas、pytest 供实验台使用；`check_environment.py` 同时检查它们。Task 003 的完整使用、真实四图对比与遗留问题见 [vision_lab.md](vision_lab.md)。
>
> **Task 004 更新（2027-01-02）**：在视觉实验台新增 SAM 2.1 Tiny 实例分割、交互式点/框提示与三类原分辨率物体裁剪（`vision_lab.py` 模式切换、`segmentation_service.py`、`masks.py`、`sam_runtime.py`、`frontend_segmenter/index.html`）。`setup_vision.ps1` 与 `scripts/download_sam_model.py` 现在同时下载/校验 SAM（`facebook/sam2.1-hiera-tiny`，固定提交 `de431c4043854a71d8101e17995dfe596bf101a5`，Apache-2.0，本地 `models/sam2.1-hiera-tiny/`）；`check_environment.py` 同时检查 DINO 与 SAM 两个本地模型。Task 002 的 DINO 检测核心行为与原有命令保持兼容。SAM 真实耗时、DINO+SAM 组合显存、四图真实验收与失败案例见 [segmentation.md](segmentation.md)。

## 2. 新增文件一览

| 文件 | 作用 |
| --- | --- |
| `setup_vision.ps1` | 一键创建独立视觉虚拟环境、安装 GPU/CPU 版 PyTorch 与依赖、下载模型、运行环境体检 |
| `check_environment.py` | 检查 Python、依赖、NVIDIA 驱动、CUDA 版 PyTorch、真实 GPU 矩阵乘法与本地模型完整性 |
| `test_inference.py` | 单张图片本地推理，输出检测 JSON、标注预览图和耗时/显存指标 |
| `requirements-vision.txt` | 视觉环境除 PyTorch 外的直接依赖（Task 003 增加 Streamlit、pandas、pytest） |
| `requirements-vision.lock.txt` | 本次实际验证的 GPU 视觉环境完整冻结版本（参考） |
| `scripts/download_vision_model.py` | 仅下载模型文件到本地，不下载重复的 `pytorch_model.bin`，生成带 SHA-256 的本地清单 |
| `src/chronospace/vision/runtime.py` | 模型路径、固定版本、清单与包版本读取 |
| `src/chronospace/vision/taxonomy.py` | 原八类 + 扩展六类（眼镜、耳机盒、笔记本电脑、显示器、线缆、音箱）的中文标签、提示词、别名映射与 `DetectedObject` 转换（纯逻辑，不依赖 torch） |
| `src/chronospace/vision/detector.py` | `GroundingDinoDetector`：本地加载、设备选择、推理、按 token 概率归类、动态阈值/词表、同类别 NMS（默认 0.45）与诊断信息 |
| `src/chronospace/vision/postprocess.py`、`provenance.py`（Task 003 新增） | 纯逻辑同类别 NMS 审计；演示图片路径 + 内容哈希判定 |
| `scripts/download_sam_model.py`、`src/chronospace/vision/sam_runtime.py`（Task 004 新增） | 固定提交下载/校验 SAM 2.1 Tiny 到本地并生成 SHA-256 清单；推理强制离线 |
| `src/chronospace/vision_lab/segmentation_service.py`、`masks.py`、`frontend_segmenter/index.html`（Task 004 新增） | SAM 自动/交互分割与嵌入缓存、原分辨率透明抠图/裁剪、追加式掩码版本、ZIP/识别接口、缩放平移分割画布 |
| `tests/test_vision_taxonomy.py` | 类别映射、转换、截断、无效框、JSON 兼容性等纯逻辑测试（主环境即可运行） |

`.gitignore` 已增加忽略项：`.venv-vision/`、`models/`、`*.safetensors`、`*.ckpt`、`*.pth`、`*.pt`；原有规则已忽略真实照片 `data/images/real/*`、真实/演示数据库、`experiments/results/*` 与日志。**模型权重、虚拟环境、个人照片均不会被本项目自动纳入 Git；本项目本次也未执行任何 Git 提交或推送。**

## 3. 已验证环境

本机实际环境（2027-01-01 验证）：

| 项目 | 实际值 |
| --- | --- |
| 操作系统 / 解释器 | Windows，Python 3.11.15（独立 `.venv-vision`，未使用主应用 `.venv`） |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU，计算能力 12.0（`sm_120`），约 8151 MiB 显存 |
| NVIDIA 驱动 | 621.14，CUDA UMD 13.5 |
| PyTorch | `torch 2.7.1+cu128`，CUDA 构建 12.8，cuDNN 90701；wheel 架构列表包含 `sm_120` |
| torchvision | `0.22.1+cu128` |
| Transformers | `4.57.6`（tokenizers 0.22.2、safetensors 0.8.0、huggingface-hub 0.36.2） |
| 其他依赖 | numpy 2.4.6、Pillow 12.3.0、pydantic 2.14.4 |
| 主应用环境 | 原 `.venv` 与原有业务代码/数据库未被修改；视觉测试新增在主项目测试中运行 |

为什么选择 `torch 2.7.1+cu128`：RTX 5060 属于 Blackwell（计算能力 12.0 / `sm_120`），需要带 `sm_120` 内核的 PyTorch 构建；本次 `check_environment.py` 实际执行 CUDA 张量矩阵乘法成功，证明不是仅有 CUDA 版本号而是 GPU 真正可计算。

## 4. 模型位置与版本

| 项目 | 值 |
| --- | --- |
| 模型 | `IDEA-Research/grounding-dino-tiny` |
| 上游固定提交（revision） | `a2bb814dd30d776dcf7e30523b00659f4f141c71`（2024-05-12） |
| 本地目录（默认） | `models/grounding-dino-tiny/`（相对项目根目录，已被忽略） |
| 权重文件 | `model.safetensors`，689,359,096 字节（约 657.4 MiB），SHA-256 `1a2412ef99bd74bcd3c2a246fa1e48581f8889a1300c9051974741314fc042f3` |
| 本地文件总数 / 总大小 | 9 个仓库文件，合计 690,308,125 字节（658.3 MiB，不含 `.cache` 下载元数据与本项目清单） |
| 许可（模型卡元数据） | Apache-2.0 |
| 清单 | `models/grounding-dino-tiny/chronospace_manifest.json`：记录仓库、固定提交、下载时间、每个文件的字节数/SHA-256 |

说明：上游仓库同时提供 `pytorch_model.bin`；本项目只下载 Transformers 离线加载所需的 safetensors 权重与配置/分词文件，避免双份权重。模型下载完成后，加载与推理均只从该本地目录读取。

下载与固定版本逻辑在 `scripts/download_vision_model.py` 与 `src/chronospace/vision/runtime.py` 中；本地清单记录的仓库和提交与脚本固定值一致时，重复运行会跳过下载。

## 5. 队友一键部署

### 前提

- Windows PowerShell 5.1 或 PowerShell 7；
- Python 3.11 x64（可被 `py -3.11`、`uv python find 3.11` 或 `python` 找到）；
- 首次安装需访问 PyTorch 下载站、PyPI 与 Hugging Face（公开模型，无需 API Key）；
- 默认 GPU 部署需要 NVIDIA 显卡驱动；仅 CPU 机器加 `-CpuOnly`。

工作区约需 6 GB 以上可用空间（本次 `.venv-vision` 约 5.64 GiB，模型 658.3 MiB，另加临时下载缓存）。

### 在项目根目录执行

```powershell
cd E:\Peojects-E\ChronoSpace

# 推荐方式（绕过当前 PowerShell 进程的 ExecutionPolicy 限制）
powershell -ExecutionPolicy Bypass -File .\setup_vision.ps1

# 已有 PowerShell 7 时可使用
pwsh -File .\setup_vision.ps1
```

脚本依次执行：

1. 创建独立 `.venv-vision`（不会触碰或升级 `.venv`）；
2. 默认检测到 `nvidia-smi` 时安装 `torch==2.7.1+cu128`、`torchvision==0.22.1+cu128`；没有 NVIDIA 环境则自动改用 CPU 轮子；`-CpuOnly` 强制 CPU；`-ForceGpu` 可在 `nvidia-smi` 不在 PATH 时仍安装 CUDA 轮子；
3. 安装 `requirements-vision.txt`；
4. 调用 `scripts/download_vision_model.py` 下载固定提交到 `models/grounding-dino-tiny/` 并生成校验清单；
5. 调用 `check_environment.py` 检查依赖、GPU 与模型。

如果系统安装了 `uv`，脚本使用 `uv pip install --python .venv-vision\Scripts\python.exe` 加速；没有 `uv` 时使用该独立环境的 `python -m pip`，无需额外安装 uv。

常用选项：

| 选项 | 用途 |
| --- | --- |
| `-CpuOnly` | 安装 CPU 版 PyTorch，不走 GPU |
| `-ForceGpu` | 即使 `nvidia-smi` 不在 PATH 也安装 CUDA 12.8 轮子（确认机器有受支持 NVIDIA GPU） |
| `-Recreate` | 仅删除并重建 `.venv-vision`（脚本校验目录名；不会删除 `.venv`、模型或照片） |
| `-SkipModel` | 跳过模型下载（用于先搭环境或模型另放他处） |
| `-ModelDir <路径>` | 指定本地模型目录（默认 `models/grounding-dino-tiny`） |
| `-Python <可执行文件>` | 指定用于创建视觉环境的 Python 3.11 解释器 |

需要 Python 3.11 不在常见位置时：

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_vision.ps1 -Python "C:\Path\To\Python311\python.exe"
```

### 部署后检查与测试

```powershell
.\.venv-vision\Scripts\python.exe check_environment.py
# 严格要求 GPU 可用且实际矩阵乘法成功（否则非零退出）
.\.venv-vision\Scripts\python.exe check_environment.py --strict-gpu

# 用合成演示图先跑通（不是你的个人照片）
.\.venv-vision\Scripts\python.exe test_inference.py data\samples\images\demo_desk_v2.png --device auto
```

说明：`setup_vision.ps1` 的完整通过流程已在本机实际运行验证（复用已安装环境；依赖、模型、环境体检均通过）。`-CpuOnly` 安装分支与 `-Recreate` 重建分支未在本机 GPU 环境上实际重装验证，其使用的 CPU 轮子地址与版本已确认存在；GPU 推理与 CPU 推理路径均实际运行。

## 6. 如何用自己的照片测试

把照片放在本机任意路径（建议放在仓库外，或放在已被忽略的 `data\images\real\` 下，例如 `C:\Users\<你>\Pictures\desk.jpg`）：

```powershell
cd E:\Peojects-E\ChronoSpace

# 默认自动：有可用 CUDA 用 GPU，否则 CPU 备用
.\.venv-vision\Scripts\python.exe test_inference.py "C:\Users\<你>\Pictures\desk.jpg" --device auto

# 强制 GPU
.\.venv-vision\Scripts\python.exe test_inference.py "C:\Users\<你>\Pictures\desk.jpg" --device cuda

# 强制 CPU 备用模式
.\.venv-vision\Scripts\python.exe test_inference.py "C:\Users\<你>\Pictures\desk.jpg" --device cpu

# 输出目录、阈值与重复计时可按需调整
.\.venv-vision\Scripts\python.exe test_inference.py "C:\Users\<你>\Pictures\desk.jpg" `
    --device auto --box-threshold 0.35 --text-threshold 0.25 --warmup 1 --repeat 3
```

脚本接受 Pillow 可读取的常见本地图片，自动应用 EXIF 方向并转 RGB，**只在本机读取、推理、保存带框预览**；不会上传图片。

每次运行在 `experiments/results/vision/<时间戳>_<图片名>/`（已忽略）写出：

| 输出 | 内容 |
| --- | --- |
| `detections.json` | 与现有 `DetectedObject` 兼容的检测结果，可直接作为现有“场景采集 → 导入物体识别 JSON”的输入（需人工核对；空结果时 `objects` 为空数组，现有导入器要求至少一条，需要人工补充或降低阈值重试） |
| `annotated.png` | 本地预览图：原始照片副本上叠加检测框、中文标签与置信度；含个人照片内容，已被忽略，不要提交 |
| `metrics.json` | 模型版本/哈希、设备、阈值、耗时、峰值显存、检测明细与诊断计数 |

阈值与计时默认：`--box-threshold 0.30`、`--text-threshold 0.25`、`--max-detections 50`、`--warmup 1`、`--repeat 3`。阈值较低时召回更高但误检也更多，**结果必须人工核对**；不是准确率指标。

## 7. 类别映射与输出格式

默认文本提示词（按任务优先顺序）：

```text
cup. keyboard. mouse. cell phone. book. bottle. wallet. keys.
```

| 中文 `label` | 稳定 `category` | 主提示短语 | 常见别名（仅后处理映射） |
| --- | --- | --- | --- |
| 水杯 | `cup` | `cup` | mug、coffee cup、teacup |
| 键盘 | `keyboard` | `keyboard` | computer keyboard |
| 鼠标 | `mouse` | `mouse` | computer mouse、wireless mouse |
| 手机 | `phone` | `cell phone` | phone、smartphone、mobile phone |
| 书本 | `book` | `book` | notebook、textbook |
| 瓶子 | `bottle` | `bottle` | water bottle、plastic/glass bottle |
| 钱包 | `wallet` | `wallet` | purse、billfold |
| 钥匙串 | `keys` | `keys` | keychain、key ring、set of keys |

### 多类别原始短语的处理

Grounding DINO 一次输入多个类别时，原始 `text_labels` 可能把相邻提示词合并（实测出现过 `"cell phone wallet"`、`"cup bottle"` 等）。直接按最长子串会把钱包误归为手机，因此 `GroundingDinoDetector` 在 token 概率层面处理：

1. 将每个目标提示词对应到提示词序列的 token 位置；
2. 对每个保留的候选框，取该类别提示词 token 上的最大 sigmoid 概率作为类别分数；
3. 选类别分数最高且超过 `text_threshold` 的目标；否则记为未映射（不猜测）；
4. 原始模型短语保留在 `attributes.raw_label` 中供审计，例如 `"cell phone wallet"` 可能归类为 `钱包`，同时 raw_label 仍保留原文。

`taxonomy.convert_predictions` 仍支持直接按别名映射原始短语；检测器传入 `target_hints` 时以 token 概率结论为准。超过 `max_detections` 的候选按置信度降序截断并计入诊断；退化框（宽或高小于 `0.001`）、非有限数值或非法置信度被丢弃并计数，不会伪造结果。

### 检测结果示例（`detections.json`）

```json
{
  "schema_version": "1.0",
  "is_demo": false,
  "notice": "由 Grounding DINO Tiny 本地零样本推理生成，尚未经人工核验；请核对检测框与中文标签后再录入 ChronoSpace，不作为物理事实结论。",
  "objects": [
    {
      "label": "水杯",
      "category": "cup",
      "attributes": {"raw_label": "cup"},
      "bounding_box": [0.685373, 0.210965, 0.775306, 0.602012],
      "confidence": 0.529324
    }
  ]
}
```

- `objects` 的每项直接通过现有 `chronospace.perception.schema.parse_observations_json` 严格校验；实际测试已验证生成文件可被现有 `ObservationImportPayload` 解析。
- 检测框是归一化二维坐标 `[x_min, y_min, x_max, y_max]`（0~1），来自像素框除以原图像宽高，不是三维坐标。
- `attributes.raw_label` 保留模型原始短语；不会再猜测颜色、材质等其他属性。
- 顶层不塞入耗时字段，以保持可以直接导入现有观测 JSON；耗时/显存在独立的 `metrics.json` 中。
- 当前没有将检测结果自动写入任何 SQLite 表或主界面；后续接入需另行评审和实现。

## 8. 离线、隐私与设备行为

- `test_inference.py` 在导入 `transformers`/检测器前设置 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、`HF_DATASETS_OFFLINE=1`、`HF_HUB_DISABLE_TELEMETRY=1`；
- `GroundingDinoDetector` 导入时设置默认离线环境变量，加载处理器和模型均传 `local_files_only=True`；
- 只有 `scripts/download_vision_model.py` / `setup_vision.ps1` 在部署阶段联网下载公开模型文件；
- 推理脚本不发起任何上传，不调用外部 API，不需要 API Key；
- 已实际在把 `HTTP_PROXY`/`HTTPS_PROXY`/`ALL_PROXY` 指向不可达 `http://127.0.0.1:9` 的进程环境里完成模型加载与 GPU 推理（输出在 `.tmp/vision-offline-test`，该次合成演示图检测到 3 个目标，稳态单次 552.04 ms）；
- `auto` 模式优先 CUDA；`--device cpu` 强制 CPU；当 `torch.cuda.is_available()` 为假时 `auto` 自动使用 CPU 并打印说明。已实际用 `CUDA_VISIBLE_DEVICES=-1` 运行 `--device auto`，输出“CPU（备用模式）… CUDA 不可用，已自动使用 CPU 备用模式”，并成功完成识别；
- 个人照片只存在本机；`annotated.png` 与 `metrics.json` 写入已忽略的实验结果目录，不要把输出目录、真实照片或权重提交 Git。

## 9. 实际运行结果（真实测量，不是估计）

测试日期：2027-01-01。除特别说明外均为默认阈值（box 0.30 / text 0.25），图片在开始时完整解码；耗时包含图像预处理、模型前向与阈值后处理，GPU 计时前后调用 `torch.cuda.synchronize()`。

### 9.1 合成演示图（`data/samples/images/demo_desk_v2.png`，1280×800，GPU）

模型加载耗时 **717.55 ms**；首次推理 **2803.03 ms**（包含首次 CUDA 算子初始化开销）；预热 1 次后连续计时 3 次：**559.28 / 557.30 / 554.64 ms**，平均 **557.08 ms**，中位数 557.30 ms（范围 554.64–559.28 ms）。

峰值显存（PyTorch CUDA 分配器，含权重与推理激活）：**allocated 1984.21 MiB，reserved 2106.00 MiB**。

实际检测结果（3 个）：

| 中文标签 | category | 置信度 | 归一化检测框 | 模型原始短语 |
| --- | --- | --- | --- | --- |
| 水杯 | cup | 0.5293 | [0.6854, 0.2110, 0.7753, 0.6020] | cup |
| 钱包 | wallet | 0.3941 | [0.1815, 0.6047, 0.3781, 0.7983] | cell phone wallet → 按提示词 token 概率归为钱包 |
| 鼠标 | mouse | 0.3560 | [0.6230, 0.4845, 0.7583, 0.6965] | mouse |

该图是合成示意场景，用作可复现冒烟测试，不代表真实照片精度。

### 9.2 真实桌面照片（本地已有私人照片，4096×3072，GPU）

输入为之前真实数据域中已上传的桌面照片，仅在本机推理，未上传任何外部服务、未纳入 Git。模型加载 **725.35 ms**；首次推理 **2315.76 ms**；预热 1 次后连续 3 次计时：**571.76 / 567.88 / 569.61 ms**，平均 **569.75 ms**，中位数 569.61 ms（范围 567.88–571.76 ms）。

峰值显存：**allocated 1769.91 MiB，reserved 1926.00 MiB**（含模型权重与激活；不含其他桌面进程占用）。

默认阈值实际输出 **8 个检测**：

| 中文标签 | category | 置信度 | 归一化检测框 | 模型原始短语 |
| --- | --- | --- | --- | --- |
| 鼠标 | mouse | 0.8962 | [0.8240, 0.9239, 0.9086, 0.9992] | mouse |
| 键盘 | keyboard | 0.8377 | [0.1560, 0.8734, 0.5659, 0.9994] | keyboard |
| 钥匙串 | keys | 0.4927 | [0.4614, 0.7754, 0.6207, 0.8314] | keys |
| 瓶子 | bottle | 0.4573 | [0.6548, 0.7069, 0.6840, 0.7817] | bottle |
| 钱包 | wallet | 0.3866 | [0.5132, 0.6762, 0.6201, 0.7384] | book wallet |
| 书本 | book | 0.3270 | [0.0134, 0.5193, 0.3969, 0.7556] | book |
| 书本 | book | 0.3085 | [0.6244, 0.7883, 0.9994, 0.9994] | book |
| 水杯 | cup | 0.3063 | [0.8583, 0.6896, 0.9751, 0.8560] | cup |

**人工查看预览后的诚实评估**：键盘和鼠标两项高置信度结果与画面中的键盘、鼠标对应；其余较低置信度结果存在明显误检/不确定项——例如眼镜被识别为“钥匙串”，红色鼠标垫被识别为“书本”，插线板/充电器区域被识别为“水杯”，钱包与小瓶项也需要人工核对，纸张/本册项置信度较低。该照片上没有检测到“手机”。这说明零样本模型没有经过本任务训练，**不能把输出当作已确认物体，更不能把未检测到当作物体不存在**。本次结果只是实际运行记录，不构成准确率评测；阈值可调，如提高 `--box-threshold` 可减少低置信度误检，但也会漏掉弱目标。

### 9.3 CPU 备用模式（合成演示图 `demo_desk_v1.png`，1280×800）

- 显式 `--device cpu --warmup 0 --repeat 1`：模型加载 323.75 ms，首次推理 3716.71 ms，稳态单次 3507.65 ms，峰值显存不适用（CPU 模式）。实际输出 5 个检测（手机 0.5137、水杯 0.5094、钥匙串 0.3139、钥匙串 0.3129、鼠标 0.3089），其中合成图中的蓝色笔记本被识别为手机，可见在合成图上同样存在误判，这些是未修改的模型原始输出。
- `CUDA_VISIBLE_DEVICES=-1` + `--device auto`：确认自动切换至 CPU 并输出回退说明；该次稳态单次 7830.35 ms，模型加载 584.09 ms，首次推理 7883.11 ms。CPU 耗时会随 CPU 负载变化，明显慢于 GPU。

### 9.4 现有测试

在项目主虚拟环境 `.venv` 执行 `.\.venv\Scripts\python.exe -m pytest -q`：**145 passed**（含新增视觉纯逻辑测试，不在主环境安装 torch）。GPU/CPU 推理测试使用 `.venv-vision` 实际执行；输出 JSON 已验证能被主环境现有观测 Schema 解析。

> Task 003/004 更新：上条 145 为 Task 002 时点记录。当前测试数量、视觉环境真实模型测试命令与结果统一见 [segmentation.md](segmentation.md) 第 7–8 节与仓库 README 的最终测试说明（视觉环境因主 `conftest.py` 依赖主应用 python-dotenv，需 `--noconftest` 并设置 `PYTHONPATH=src`）。

### 9.5 结果文件位置

本次真实结果目录（仅本机、已被 Git 忽略）：

- 合成 v2 GPU：`experiments/results/vision/20270101_170211_960_demo_desk_v2/`
- 真实照片 GPU：`experiments/results/vision/20270101_170159_385_b4998d97116a406280c4c27b8087f0b4/`
- CPU 显式：`experiments/results/vision/20270101_165206_878_demo_desk_v1/`
- 离线代理阻断：`.tmp/vision-offline-test/20270101_165535_171_demo_desk_v3/`
- 自动 CPU 回退：`.tmp/vision-cpu-auto/20270101_165652_384_demo_desk_v1/`

## 10. 程序接口（后续接入用）

```python
from chronospace.vision.detector import GroundingDinoDetector
from chronospace.perception.base import SceneImage

detector = GroundingDinoDetector(
    "models/grounding-dino-tiny",   # 默认即可
    device="auto",                  # auto / cuda / cuda:0 / cpu
    box_threshold=0.30,
    text_threshold=0.25,
    max_detections=50,
)

# 富信息接口：含原始预测数、未映射/无效框诊断
outcome = detector.detect_image(pil_rgb_image)
objects = outcome.detections         # tuple[DetectedObject, ...]

# 兼容现有 ObjectDetector 抽象接口
scene = SceneImage(rgb=numpy_rgb_uint8_hwc)
objects = detector.detect(scene)     # list[DetectedObject]
```

`GroundingDinoDetector` 继承现有 `chronospace.perception.base.ObjectDetector`，因此未来可在应用装配层按接口注入；本任务按要求**没有**把它接入 `ObservationService`、数据库或 Streamlit。它不会自动写入观测记录。

## 11. 指标口径

- `metrics.json → timing.model_load_ms`：从创建检测器到处理器与模型本地加载并移动到设备完成的时间。
- `timing.first_inference_ms`：加载后的第一次端到端推理，可能包含 CUDA 内核/内存规划初始化，单独报告，不与稳态混在一起。
- `timing.warmup_ms`：正式计时前预热各次耗时；默认 1 次，可用 `--warmup 0` 关闭。
- `timing.steady_state.{runs_ms, mean_ms, median_ms, min_ms, max_ms, stdev_ms}`：预热后重复 `--repeat` 次的实测值；单次运行 `stdev_ms` 为 `null`。
- `memory.peak_allocated_mib`：自加载模型前 `torch.cuda.reset_peak_memory_stats()` 起，PyTorch 进程内张量分配峰值（含权重和激活）；以 MiB 计。
- `memory.peak_reserved_mib`：PyTorch CUDA 缓存分配器保留峰值，通常高于 allocated；**不等同于 nvidia-smi 的整卡占用**（整卡还包含桌面与其他进程）。
- CPU 模式：`memory.*` 显存字段为 `null`；不报告伪造的显存值。
- 这些是实际测量记录，不是基准准确率或模型训练指标；同一输入多次运行的小时延差异属正常波动。

Task 003 补充：`test_inference.py` 的检测默认应用同类别 NMS（IoU > 0.45 抑制），可用 `--nms-iou` 调整或 `--no-nms` 关闭；`detections.json.is_demo` 现在按本地来源判定（合成演示图为 `true`），`metrics.json.image.is_demo` 同步记录，终端显示数据性质。实验台的标注、人工确认与 P/R/F1 评测口径（同类别 IoU≥0.5 一对一）见 [vision_lab.md](vision_lab.md)，不要在未人工确认时生成指标。

## 12. 故障排查

| 现象 | 处理 |
| --- | --- |
| `check_environment.py` 显示缺少 torch/transformers | 必须用 `.venv-vision\Scripts\python.exe` 运行，不是主 `.venv`；先运行 `setup_vision.ps1` |
| CUDA 不可用但需要 GPU | 确认 NVIDIA 驱动与显卡，运行 `.\.venv-vision\Scripts\python.exe -m pip list` 检查是否为 `+cu128`；可执行 `setup_vision.ps1 -Recreate` |
| GPU 计算测试失败/显存不足 | 示例任务约需 2 GB PyTorch 分配显存；关闭占用显存的程序，或改用 `--device cpu` |
| 模型下载慢/被拦截 | 确保能访问 Hugging Face；可先设置可用的 `HF_ENDPOINT` 镜像后重跑下载脚本；下载完成后推理不需要网络 |
| 首次推理很慢 | 首次包含 CUDA 初始化；请参考 `steady_state` 预热后的计时；不要用首次耗时代表稳态 |
| 无检测/误检多 | 调整 `--box-threshold`、`--text-threshold`；使用更清晰、主体完整、光照更好的照片；零样本模型有局限，需要人工核对 |
| 预览图中文显示 | 预览使用系统可用中文字体回退（Windows 微软雅黑/黑体）；找不到中文字体时 Pillow 默认字体可能显示占位，可安装系统字体后重试 |
| 模型目录重复下载 | 若使用 `-ModelDir` 或 `CHRONOSPACE_VISION_MODEL_DIR`，确保下载与推理用同一目录；清单匹配且文件完整时脚本会跳过下载 |
| 需要彻底重建 | `setup_vision.ps1 -Recreate` 只重建 `.venv-vision`；模型文件和照片不受影响 |

## 13. 后续建议

1. 团队人工审核本模块代码与真实照片结果，先人工修订阈值/失败案例，再考虑把检测结果接入场景采集；接入前保持“模型输出 ≠ 已确认观测”的边界。
2. 评估目标类别提示词与阈值（建议在有标注的小型真实评测集上统计，而不是凭单张照片调参）。
3. 后续如需把权重纳入 Git LFS 或单独发布包，需另行决定；当前仓库不提交权重。
4. 本任务明确未训练模型、未接入付费 API、未修改主业务/数据库/界面，也**未自动提交 Git**；由团队自行审核后提交与推送。

Task 003 的进一步建议：先通过 [视觉识别实验台](vision_lab.md) 对真实照片做人工修正并确认真实标注，再在确认标注上比较词表/阈值/NMS 配置；实验台不改主业务与主库，原始预测只追加不可覆盖。
