# 固定机位山火烟雾检测

## Abstract · 摘要

中期答辩前要完成三个阶段：数据集的确定、VLM 和 YOLO 的对比、四种初筛方法的对比。

### 1. 数据集的确定

目前数据集已冻结。凡当时标注问题挺大的。我建议后期再标注数据集，直接先让 Codex 跑第一轮标注，然后再把 Codex 不确定的自己再打个标签就行了。

中期答辩之后肯定要扩充数据集。几个问题和后面补充数据集的要求放在一起说：

- 当前数据集有烟帧比无烟帧多。
- 画面质量差，因为不少视频感觉都是零几年的。
- 当前数据集很多视频都加速了，后面要找没有缩时的数据集。
- 当前的运动初筛方法很大一部分错误是发生在视频第一帧就有烟，导致后面即使有烟雾变化，也不明显，从而漏检。不过这种情况在现实中应该不会发生，所以之后尽量多补充一些初始无烟的数据集。

### 2. VLM 和 YOLO 的对比

VLM 和 YOLO 的全帧对比也跑完了。

### 3. 四种初筛方法的对比

**四种初筛方法分别是：相邻帧差、间隔帧差、光流、高斯混合背景消除（MoG）。这部分是中期答辩工作的重点。** 我先把四种都跑了 naive 方法。

**相邻帧差**的结论是它本身就不适合这种任务，主要因为如果是远景摄像头，烟雾变化极其微小，根本不足以触发送检阈值。而且当前数据集很多视频都加速了，也就是如果加速都无法触发，那正常摄像头肯定更无法触发。

**间隔帧差**的 naive 效果最好，我基于它做了两组配置上的优化，优化后的结果也是目前最好的。把它们确立为两组备选方向，具体实验配置和结果等会整理完发出来。

**Naive 光流送检示例**

| 视频 | 无烟送检 | 有烟送检 |
|---|---|---|
| [Fire20](03_motion_filter/comparison/motion_dense/results/fire20_audit.jpg) | ![Fire20 无烟送检第 118 帧](03_motion_filter/03_optical_flow/motion_flow_variance/maps/fire20_118/naive_overlay.png) 第 118 帧 | ![Fire20 有烟送检第 838 帧](03_motion_filter/03_optical_flow/motion_flow_variance/maps/fire20_838/naive_overlay.png) 第 838 帧 |
| [Fire23](03_motion_filter/comparison/motion_dense/results/fire23_audit.jpg) | ![Fire23 无烟送检第 1597 帧](03_motion_filter/03_optical_flow/motion_flow_variance/maps/fire23_1597/naive_overlay.png) 第 1597 帧 | ![Fire23 有烟送检第 1072 帧](03_motion_filter/03_optical_flow/motion_flow_variance/maps/fire23_1072/naive_overlay.png) 第 1072 帧 |
| [Fire28](03_motion_filter/comparison/motion_dense/results/fire28_audit.jpg) | ![Fire28 无烟送检第 526 帧](03_motion_filter/03_optical_flow/motion_flow_variance/maps/fire28_526/naive_overlay.png) 第 526 帧 | ![Fire28 有烟送检第 4101 帧](03_motion_filter/03_optical_flow/motion_flow_variance/maps/fire28_4101/naive_overlay.png) 第 4101 帧 |

青框标出最大的运动区域。点击视频名可查看该段视频的更多无烟送检样例。

**光流**初始效果就一般，如上图所示：

- Fire20 的 naive 光流的无烟送检是运动的汽车或者树枝晃动触发阈值，即使有烟送检，也并不全是被烟雾触发，反而更可能被其他东西触发（画面离得远加干扰项多）。
- Fire23 的 naive 光流的无烟送检往往是画面噪点，有烟送检也更可能是被烟雾触发。
- Fire28 的问题和 Fire23 差不多。

我从多帧光流累加，加上光流时空方差过滤噪音的角度去进行优化，效果还是很差。如果老师后期不要求再去优化光流，那光流这条路就不走了。

**MoG** 的 naive 也很差，和相邻帧差一个级别的差。这个我还没有进行优化，这也是麻烦你后面要去解决的地方。

### 工作交接

剩下的麻烦你和张桥凡。

## 中期进度

```mermaid
flowchart TD
 A[中期答辩] --> B[数据集已冻结]
 A --> C[全帧模型对比已完成]
 A --> D[四种运动初筛]
 B -.-> B1[中期后补充常速视频]
 D --> E[相邻帧差 · 暂停]
 D --> F[间隔帧差 · D 首选 / R 备选]
 D --> G[光流 · 暂缓]
 D --> H[MOG2 · 待优化]
 E --> I[统一比较与答辩图表]
 F --> I
 G --> I
 H --> I
 style B fill:#dcfce7,color:#14532d
 style C fill:#dcfce7,color:#14532d
 style F fill:#dbeafe,color:#1e3a8a
 style H fill:#ffedd5,color:#7c2d12
```

## 仓库导航

|目录|从这里开始|
|---|---|
|[01_dataset](01_dataset/README.md)|11 个视频文件名与修正标注|
|[02_model_comparison](02_model_comparison/README.md)|全帧结果、模型设置与历史抽样实验|
|[03_motion_filter](03_motion_filter/README.md)|四种基线、D/R、光流案例与 MOG2|
|[04_evaluation](04_evaluation/README.md)|指标定义与逐帧核算|
|[common](common/prepare.py)|恢复原脚本需要的同级目录，生成独立运行副本|
|[docs](docs/04_handover.md)|交接任务与交付要求|

## 快速开始

在仓库根目录用 Python 3.11 执行 `python 04_evaluation/compare.py`，无需视频或模型即可核对全帧结果。复现实验请先阅读[运行指南](docs/02_reproduction.md)，避免覆盖已归档的结果。

[工作流程](docs/01_workflow.md) · [实验局限](docs/03_limitations.md) · [中期之后](docs/05_future_work.md)
