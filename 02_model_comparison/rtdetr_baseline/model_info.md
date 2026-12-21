# FireViewer RT-DETRv2-R50 转换版试跑

本次使用发布方的 LiteRT 转换模型。2026-12-04，原始 `model.safetensors` 的匿名下载请求返回 HTTP 401。归档提供了烟雾、可见火焰双类权重，本实验只调用 `infer`，没有进行训练。

| 项目 | 实际使用的版本或设置 |
| --- | --- |
| 转换仓库 | `fireviewer/litert-models@de16c329e7e587633350bae44f33d229316d9e42` |
| 归档路径 | `models/fireviewer_rtdetr_v2_r50_learning/model.tflite` |
| 文件大小与本地 SHA-256 | 177,870,964 字节，`cd2c38cf21c139cf1f9fac45b4ccd6570b8cc3d8d4e5af21561e81c4e13ca565`，与发布方清单一致 |
| 转换来源 | `fireviewer/rtdetr-v2-r50-fire-smoke@b16bc79df05a69bfd90a7130d77fdbbd0d556465` |
| 类别顺序 | 0 为可见烟雾，1 为可见火焰 |
| 软件与设备 | Windows，Python 3.11，ai-edge-litert 2.4.1，OpenCV 4.10.0.84，NumPy 2.1.2。CPU 八线程，关闭默认加速代理 |
| 输入 | 按转换版配置，原图双线性缩放至 768×768，转换为 RGB，像素除以 255，按通道在前的顺序传入。宽屏图像会拉伸。原始模型卡另有等比补边流程 |
| 输出 | 每帧 300 个候选框。烟和火焰分别取各自最高分。逐帧验证这两列分数与原始分类输出经过 sigmoid 转换后的值一致 |

模型使用 FireViewer 历史语料。发布方记载训练划分有 114,859 张图像。该记录不足以排除与评测视频同源的画面，本次尚未完成按视频来源或近重复帧核查。[发布方的训练来源说明](https://huggingface.co/fireviewer/litert-models/blob/de16c329e7e587633350bae44f33d229316d9e42/models/fireviewer_rtdetr_v2_r50_learning/CHECKPOINT_RIGHTS.md)

[固定版本模型文件及配套说明](https://huggingface.co/fireviewer/litert-models/tree/de16c329e7e587633350bae44f33d229316d9e42/models/fireviewer_rtdetr_v2_r50_learning) · [转换版输入输出配置](https://huggingface.co/fireviewer/litert-models/blob/de16c329e7e587633350bae44f33d229316d9e42/models/fireviewer_rtdetr_v2_r50_learning/android_model_config.json)

## 试跑与复现

从 `eval_from_dense_v6/gt_v6_from_dense.csv` 的每段视频中按帧号排序，在该段冻结抽样点的首尾之间等间距选最多 12 个位置，四舍六入五成双取整。共 130 帧。选帧只用帧号和各视频的抽样点数。逐段顺序解码，以从 1 开始的帧号匹配。每个视频在试评中的占比与完整 2,547 点评测不同。

复用项目评分函数，为每个目标独立跳过 `U`。YOLOv8n 与 Qwen v2-A、v3 使用同帧的已有预测，Qwen 每个判定点使用含历史画面的四帧输入。两个检测器以 0.25、0.50 评分。RT-DETR 转换版同时保存未截断最高分和以 0.05 为下限的最高分。

在本目录可用以下命令复跑。使用其他视频目录时，传入相应路径。

```powershell
& .\.venv\Scripts\python.exe .\run_pilot.py '<DATA_ROOT>\FirstSelectedvideos.2\FirstSelectedvideos'
```

[逐帧真值与得分](pilot_results/predictions.csv) · [同帧比较](pilot_results/metrics.csv) · [运行记录](pilot_results/run_info.json)

## 2026-12-04 试评结果

CPU 加载模型、顺序解码和推理合计 1,350.81 秒。烟雾和火焰各有 129 个有效标签，Union 有 130 个。每类的最高原始分数分别为 0.06559 和 0.04298。项目统一阈值 0.25、0.50 和转换版配置阈值 0.10 均未触发一次检测。

另外使用原模型发布方在独立基准上标定的 0.02 作诊断。以截断前的原始分数离线计算，烟雾检出 44/112，误报 2/17。火焰检出 10/12，误报 0/117。10 个火焰检出全部来自 Fire5，Fire7 和 Fire8 的各 1 个火焰正例均漏检。独立基准的阈值能说明本次结果对分数门槛的敏感程度，其在当前视频上的适用性仍需独立验证。[发布方阈值出处](https://huggingface.co/fireviewer/litert-models/blob/de16c329e7e587633350bae44f33d229316d9e42/models/fireviewer_rtdetr_v2_r50_learning/UPSTREAM_README.md) · [离线阈值诊断](pilot_results/threshold_diagnostics.csv)

| 模型与阈值 | 烟雾 F1 | 火焰 F1 | Union F1 |
| --- | ---: | ---: | ---: |
| RT-DETRv2-R50 LiteRT，0.25 | 0.00% | 0.00% | 0.00% |
| RT-DETRv2-R50 LiteRT，0.02，外部阈值诊断 | 55.70% | 90.91% | 63.91% |
| YOLOv8n，0.25 | 80.63% | 95.65% | 82.65% |
| Qwen3-VL-2B，v2-A | 96.04% | 90.91% | 96.07% |
