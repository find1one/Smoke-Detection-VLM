# 光流

[同帧对照](motion_flow_variance/maps/index.html) · [多帧累加](motion_flow_sum_grid/README.md) · [方差过滤](motion_flow_variance/README.md) · [11 段抽样评估](motion_flow11/README.md)

fire20 需区分车辆、树枝和烟雾，fire23、fire28 需核查噪点。标签只表明画面有无烟，触发来源需结合图例判断。

在 2,547 个整秒样本中，多帧累加保留了 25/25 个早期点，但总送检率达 97.06%。方差门槛 8.8 保留 21/25，丢失的 4 个早期点均来自 Fire8。此处采用整秒抽样，不能直接与全帧结果排序。除非导师另有要求，暂缓继续调参。
