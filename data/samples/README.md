# 演示观测数据

本目录下的四份 JSON 与 `images/` 中的四张图片均为 **合成演示数据**，用于验证
ChronoSpace V0.1.0 的导入、版本保存、变化检测与证据展示流程：

- 文件名以 `demo_desk_` 开头；
- 每份 JSON 顶层明确写入 `"is_demo": true` 与 `"notice"` 演示声明；
- 图片为脚本绘制的示意场景（标有 DEMO 水印），不是真实拍摄的照片，也不是真实
  的算法检测结果；
- 演示数据在使用 `CHRONOSPACE_DATA_MODE=demo` 启动时写入独立的
  `data/database/demo.db` 与 `data/images/demo/`，不会与真实数据库混用。

## 场景脚本

| 文件 | 版本 | 视角 | 合成观测设置 |
| --- | --- | --- | --- |
| `demo_desk_v1.json` | v1 | 固定机位 `desk-front` | 白色水杯、黑色鼠标、蓝色笔记本、银色钥匙 |
| `demo_desk_v2.json` | v2 | 固定机位 `desk-front` | 水杯右移、鼠标位置不变、钱包首次出现；笔记本与钥匙本次未观测 |
| `demo_desk_v3.json` | v3 | 固定机位 `desk-front` | 水杯位置不变、鼠标移动、钥匙再次被观测、钱包位置不变；笔记本仍未观测 |
| `demo_desk_v4_free.json` | v4 | 自由视角 `side-handheld` | 四个已存在物体被观测，笔记本未观测；因不是固定机位，位置相关判断均为不确定 |

## 如何载入

```powershell
.\.venv\Scripts\python.exe scripts\seed_demo.py --reset
$env:CHRONOSPACE_DATA_MODE = "demo"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

`--reset` 只会重建演示数据库 `data/database/demo.db` 与 `data/images/demo/`。
真实数据域 `data/database/chronospace.db` 与 `data/images/real/` 不会受到影响。

在真实数据域（默认）中把带有 `"is_demo": true` 的 JSON 保存到真实空间会被拒绝；
这是有意设计的数据域隔离。
