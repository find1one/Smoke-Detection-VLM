# 20 秒间隔帧差

[固定参数报告](motion_hybrid11/README.md) · [运行脚本](motion_hybrid11/run.py) · [事件延迟](motion_hybrid11/events.csv) · [按视频汇总](motion_hybrid11/per_video.csv)

原分辨率灰度图，不平滑。回看 20 个播放秒，历史不足时对比首帧。首帧必送。两方案独立运行，均做 5×5 开运算并统计总面积。

|方案|灰度差|变化过滤|面积门槛|7 段有烟保留|7 段无烟送检|7 段总送检|
|---|---:|---|---:|---:|---:|---:|
|D|>10|无|≥0.019%|98.00%|19.52%|79.51%|
|R|>12|最近 5 秒每秒采样，首尾净变化与累计变化之比 ≥0.8，剔除零变化|≥0.004%|95.28%|7.17%|74.47%|

R 在 7 段内少送 800 个无烟帧，也少送 571 个有烟帧。fire23 上 D/R 首送延迟为 66/107 帧，YOLO 首次正确判烟为 77/190 帧。优先保留 D，R 用于检查降低送检量的代价。

## 实验顺序

[间隔](motion_intervals/README.md) → [长间隔](motion_intervals_long/README.md) → [颜色与平滑](motion_color20/README.md) → [去噪与面积](motion_morph20/README.md) → [阈值](motion_threshold20/README.md) → [A–D 回放](motion_yolo20/README.md) → [变化比值窗口](motion_ratio_windows/README.md) → [D/R 对照](motion_hybrid11/README.md)。早期 D/C 选择保留在历史记录中。
