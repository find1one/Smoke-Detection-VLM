# YOLOv8n 烟火目标检测基线

## 权重来源

| 项目 | 内容 |
| --- | --- |
| 作者 / 仓库 | Rabah Messai (`rabahdev`) / `fire-smoke-yolov8n` |
| 模型 | Ultralytics YOLOv8n，双类别目标检测 |
| 训练数据 | D-Fire，作者记录的训练集 / 验证集 / 测试集分别为 14,122 / 3,099 / 4,306 张 |
| 训练配置 | 以 COCO 预训练的 `yolov8n.pt` 初始化，在 D-Fire 上微调 50 轮，输入尺寸 640，批大小 16 |
| 保存权重时的框架版本 | Ultralytics `8.4.51`，来自权重文件元数据 |
| 模型仓库标注许可 | AGPL-3.0 |
| 仓库修订 | `13017fe8af477c25f5298d168e2dfede4b000753` |
| 本地文件 | weights/best.pt（外部文件） |
| 文件大小 | 6,229,802 字节（约 6.23 MB） |
| SHA-256 | `b91633799ceb052c814b4f8b77a37efc9a40f002d528df97d74463585fa4f28f`，本地与发布方记录一致 |
| 获取日期 | 2026-12-03 |

- 模型发布页及训练说明 [固定修订的 Hugging Face 模型卡](https://huggingface.co/rabahdev/fire-smoke-yolov8n/blob/13017fe8af477c25f5298d168e2dfede4b000753/README.md)
- 下载地址 [固定修订的 best.pt](https://huggingface.co/rabahdev/fire-smoke-yolov8n/resolve/13017fe8af477c25f5298d168e2dfede4b000753/best.pt)
- 数据集出处 [D-Fire 官方仓库](https://github.com/gaia-solutions-on-demand/DFireDataset)

## 类别映射

| 类别 ID | `model.names` | 中文 |
| --- | --- | --- |
| 0 | `smoke` | 烟 |
| 1 | `fire` | 火焰 |

## 本地可用性校验

系统 Python 3.11.0 原先没有安装 Ultralytics 和 PyTorch。校验使用 `yolo_baseline/.venv`，其中安装了 Ultralytics `8.4.51`、PyTorch `2.15.0+cpu` 和 TorchVision `0.29.2+cpu`。

在 `yolo_baseline` 目录下运行以下 PowerShell 命令。脚本支持本地图片或视频，视频仅读取首帧。

```powershell
$env:YOLO_CONFIG_DIR = (Resolve-Path -LiteralPath '.\.venv').Path
& .\.venv\Scripts\python.exe .\verify_model.py '<DATA_ROOT>\FirstSelectedvideos.2\FirstSelectedvideos\Fire5.mp4'
```

实测 `Fire5.mp4` 首帧在 CPU 上完成推理，输入尺寸参数为 `640`，置信度阈值为 `0.25`。`model.names` 返回 `{0: 'smoke', 1: 'fire'}`，输出 10 个检测框，其中 1 个 `smoke`、9 个 `fire`。下表列出每类置信度最高的检测框，坐标为原始画面的像素坐标。

| 类别 | 置信度 | 左上角 `(x1, y1)` | 右下角 `(x2, y2)` |
| --- | --- | --- | --- |
| `smoke` | 0.4944 | (33.4, 16.1) | (1920.0, 967.2) |
| `fire` | 0.7927 | (1225.8, 350.3) | (1432.4, 526.0) |

这次单帧推理用于验证模型加载和输出格式。输出的检测框是模型预测，未参与正式指标计算。

## 论文引用

- 权重来源可引用 Rabah Messai (`rabahdev`) 的 *Fire & Smoke Detector (D-Fire fine-tune)*，Hugging Face，2026，并注明上表仓库修订。 [发布页面](https://huggingface.co/rabahdev/fire-smoke-yolov8n)
- 数据集引用 Venâncio, P. V. A. B. de, Lisboa, A. C., & Barbosa, A. V. (2022). An automatic fire detection system based on deep convolutional neural networks for low-power, resource-constrained devices. *Neural Computing and Applications*, 34, 15349–15368. [DOI](https://doi.org/10.1007/s00521-022-07467-z)
