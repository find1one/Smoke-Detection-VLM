# Qwen3-VL 与 YOLOv8n 全帧判烟

[全帧核算表](full_frame_smoke.csv) · [Qwen 预测](qwen_dense/predictions.csv) · [YOLO 预测](yolo_baseline/results/yolo_dense_predictions.csv)

|模型|检出有烟帧|无烟误报帧|精确率|召回率|F1|无烟误报率|
|---|---:|---:|---:|---:|---:|---:|
|Qwen3-VL-2B-Instruct v2-A|27,695|1,624|94.46%|96.90%|95.67%|23.88%|
|YOLOv8n，阈值 0.25|20,176|258|98.74%|70.59%|82.33%|3.79%|

Qwen 每次输入含目标帧在内的四帧，只判最后一帧。YOLO 每次检测单帧。表中按同一帧号对齐，比较是否存在烟雾，不评价定位。两者分别在漏检和误报方面占优。

- [Qwen 配置与提示词](qwen_support/visible_v1_qwen/prompt_ablation/v2-A/run_config.json) · [全帧推理](qwen_dense/run.py) · [依赖](qwen_support/requirements.txt)
- [YOLO 权重说明](yolo_baseline/model_info.md) · [推理与评分](yolo_baseline/run_dense_eval.py)
- prompt_v4、prompt_rescore_v5、historical、rtdetr_baseline 供追溯。旧的 2,547 帧抽样对比与 2,632 行原始预测均不作本表输入。全帧表由[核算脚本](../04_evaluation/compare.py)从归档预测生成。
