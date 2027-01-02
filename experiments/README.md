# 实验目录说明

- `datasets/`：本地实验数据集（`desktop/` 下为不提交的真实桌面照片，整个目录已忽略）；
- `baselines/`：基线算法版本与可复现实验配置；
- `results/`：真实运行产生的实验结果。
- `vision_lab/`：Task 003/004 独立视觉实验台的 SQLite 实验库（`lab.sqlite`，schema v2）、只追加 DINO 原始预测/人工标注版本/修改历史、SAM 原始掩码（`masks/model/`）、人工版本/确认掩码副本（`masks/human/`）、三类原分辨率裁剪（`crops/`）、升级前备份（`backups/`）和 CSV/JSON/验收产物导出（`exports/`）。整个目录已忽略，不提交；其中可能包含私人画面片段，禁止上传。

主应用“实验中心”页面仍只显示“暂无实验数据”，不读取 `vision_lab/`。Task 002–004
的真实推理、原始/扩展词表对比记录、人工标注与分割裁剪文件保存在本机已忽略目录；
检测评测指标**只在人工确认的真实框标注上计算**。Task 004 开始时实际库已有人工保存的
14 条检测运行、6 条已确认框标注与 11 条历史，升级前已完整备份并保留；Task 004 验收
追加 4 条扩展检测运行与 34 个 SAM 掩码草稿（全部未人工确认）。分割任务没有人工确认
掩码或像素真值，因此**没有生成任何真实分割 IoU/精确率/召回率指标**；SAM
`predicted_iou` 只是质量预测，不是准确率。详见 [docs/segmentation.md](../docs/segmentation.md)
与 [docs/vision_lab.md](../docs/vision_lab.md)。
