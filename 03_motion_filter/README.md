# 运动初筛

[基线原始报告](comparison/motion_dense/README.md) · [逐帧判断](comparison/motion_dense/results/scores.csv) · [配置与计时](comparison/motion_dense/results/timing.json) · [同帧图例](comparison/motion_dense/results/inspect.html)

11 段原分辨率视频逐帧处理。每段首帧必送，后续对运动区域做 3×3 开运算去除小块噪声，最大连通块达到画面 0.05% 即送检。

|方法|总送检率|有烟保留率|无烟送检率|当前安排|
|---|---:|---:|---:|---|
|[相邻帧差](01_adjacent_diff/README.md)|5.27%|6.25%|1.24%|暂停|
|[跨 3 秒帧差](02_interval_diff/README.md)|54.57%|62.32%|22.03%|延长间隔，保留 D/R|
|[Farnebäck 光流](03_optical_flow/README.md)|73.98%|69.45%|92.63%|暂缓|
|[MOG2](04_mog/README.md)|10.78%|11.24%|9.10%|待优化|

固定参数下光流保留的有烟帧最多，同时送检了绝大多数无烟画面。[统一送检量](comparison/motion_dense/results/matched.csv)后，在 20%、30%、40% 三档预算下，跨 3 秒帧差均领先。预算比较按得分排序，实际运行还需固定阈值。

[基线汇总](comparison/naive_comparison.csv) · [D/R 分组结果](comparison/optimized_comparison.csv) · [交接清单](../docs/04_handover.md)

四种基线共用 comparison/motion_dense，原实验各自保留脚本、参数和结果。additional 保存暗通道等旁支试验，motion_pilot 为早期试跑。
