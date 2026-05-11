# Transfer-MMD

这个目录包含原始 `SharedNet + MMDNet + PredictNet` 迁移模型。它使用 NYCTaxi 作为 source domain，CitiBike 作为 target domain，并通过 MMD/DAN 损失做域适配。

## 文件

- `networks.py`：`SharedNet`、`MMDNet`、`PredictNet`
- `data_loaders.py`：NYCTaxi/CitiBike 数据集构造
- `losses.py`：MMD/DAN 损失
- `train.py`：Transfer-MMD 训练脚本
- `predictor.py`：Gradio/脚本推理接口
- `checkpoints/`：模型权重
- `logs/`：训练 loss 记录

## 训练

在 `BookCode` 目录下运行：

```bash
python models/transfer_mmd/train.py --epochs 200 --batch-size 32
```
