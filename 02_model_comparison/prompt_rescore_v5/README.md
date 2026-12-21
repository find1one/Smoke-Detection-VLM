# 历史 Prompt 的统一重算

评分使用 历史 v5 标注（已停用） 和其中既定的 `U` 规则。原始预测保留在 `0sp` 的历史实验目录。`original` 取最初完整归档 `union14_full`，同文复跑 `fresh` 和短跑 `pilot` 不当成新的 Prompt。烟火独立判定版、V2-A、V2-B、V2-C 和 V3 各为单独的 Prompt。

## 对齐和评分

```powershell
python evaluate.py --data-root '<DATA_ROOT>'
```

也可以用 `--prompt NAME=PATH` 指定 CSV 或 JSON，重复同一个名称可合并多个来源。对齐后的列为 `video_id,frame_id,pred_smoke,pred_flame`，其中两个预测字段为 `0` 或 `1`。使用 `--audit-only` 可先导出对齐数据和缺帧清单。任何一个 Prompt 缺少冻结帧时，脚本会报告缺帧并要求补齐后再生成总表。

`results/alignment.json` 记录来源、额外帧和缺帧。`results/comparison.csv` 每个 Prompt 一行，列出 Smoke、Flame 和 Union 的 Precision、Recall、F1、FPR、N。FPR 的分母为该任务的实际阴性帧数，计算为 `FP / (FP + TN)`。`results/comparison.json` 同时记录混淆矩阵计数、各任务的计分帧指纹，以及所有 Prompt 的帧号和 N 核验结果。

## 缺帧补跑

`backfill.py` 从 `0sp` 目录运行，参数 `--data-root` 指向该目录，`--model` 指向与历史运行相同的本地模型修订。脚本复用旧存档中的四帧窗口、各自的 Prompt 和推理配置，只提交冻结表中没有有效历史预测的帧。新结果写到 `backfill/`，并保留生成时的原始输出，支持按已保存帧继续。
