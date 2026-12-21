# MOG2 接手入口

[基线配置](configs/naive.json) · [单独复现](src/replay.py) · [共享实现](../comparison/motion_dense/run_dense.py) · [分视频结果](../comparison/motion_dense/results/metrics.csv)

历史长度 60 帧，方差阈值 16，关闭阴影检测。每段重建背景模型，首帧参与学习并强制送检。原始基线送检 3,835 帧，仅保留 3,213/28,580 个有烟帧。首轮先检查前景区域在背景更新、去噪和面积筛选各步的变化。

按[复现指南](../../docs/02_reproduction.md)核对基线。复制 JSON 为新的配置文件再调整参数。输出中的 pixels 为最大连通块像素数，keep 为新决策，baseline_keep 为原始决策。尚无优化结果。
