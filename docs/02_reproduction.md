# 复现指南

以下命令在仓库根目录的 PowerShell 中执行。Python 3.11。只核对全帧模型指标时只需第一条命令。

```powershell
python 04_evaluation/compare.py
python -m pip install -r requirements.txt
python common/prepare.py
python work/experiment/motion_dense/evaluate.py
python work/experiment/motion_dense/check_run.py
python work/experiment/motion_hybrid11/evaluate.py
```

prepare.py 将分组文件复制到 work/experiment，恢复历史脚本依赖的同级路径。已有目录会拒绝覆盖。再次实验可用 `python common/prepare.py trial2` 并将命令中的 experiment 换为 trial2。历史程序会重写结果，只在 work 下运行。最后三条分别重算初筛、核对逐帧记录和重算 D/R 回放。

## 单独运行 MOG2

将 videos 替换为视频所在文件夹。第一次核对 fire23 前 150 帧，预期 changed decisions 为 0。移除 --video 和 --limit 可跑全部视频，每次使用新输出名。

```powershell
python 03_motion_filter/04_mog/src/replay.py videos --video fire23 --limit 150 --output work/fire23.csv
```

## 重新计算运动特征

```powershell
$env:SMOKE_VIDEOS = (Resolve-Path videos).Path
python work/experiment/motion_dense/run_dense.py --cpu-flow --out work/fresh
python work/experiment/motion_dense/evaluate.py --out work/fresh
python work/experiment/motion_dense/check_run.py --out work/fresh
python work/experiment/motion_hybrid11/run.py
python work/experiment/motion_hybrid11/evaluate.py
```

CPU 光流与原硬件可能有数值差异。D/R 依赖已有 motion_threshold20、motion_yolo20 和 YOLO 逐帧表，prepare 已复制。基线 timing.json 中的代码校验值对应原始脚本，交接版改用环境变量定位视频。

## 重新运行模型

权重、视频、虚拟环境均由本地提供。根目录依赖覆盖核心评测和运动实验。YOLO 另需 ultralytics 及[对应权重](../02_model_comparison/yolo_baseline/model_info.md)，放入运行副本 yolo_baseline/weights/best.pt，使用 run_dense_eval.py --video-dir 指定视频目录。

Qwen 原程序使用 Windows、CUDA、[独立依赖](../02_model_comparison/qwen_support/requirements.txt)和本地模型。SMOKE_DATA_ROOT 指向含 FirstSelectedvideos.2/FirstSelectedvideos 的父目录。在其下按 Qwen3-VL_fire_baseline_all14.2/Qwen3-VL_fire_baseline_all14/qwen_fire_baseline 层级放置 qwen_support 内的文件。模型目录位于 Python 环境根目录下，以 run_config.json 中的 model_commit 命名。确认路径后运行 work/experiment/qwen_dense/run.py。旧提示词实验还依赖原外部工程。本次未重新推理。
