# ST-ResNet

这个目录实现直接基于 CitiBike 数据训练的 ST-ResNet，不再使用 NYCTaxi 源域数据，也不需要 MMD 迁移损失。

## 文件

- `networks.py`：ST-ResNet 网络结构，输入过去若干小时的 `32x32x2` 网格，输出下一小时 `32x32x2`
- `dataset.py`：CitiBike-only 训练、验证、测试数据集
- `train.py`：训练脚本，保存 best checkpoint
- `predictor.py`：Gradio/脚本推理接口
- `checkpoints/`：训练后保存 `best_st_resnet.pt`

## 训练

在 `BookCode` 目录下运行：

```bash
python models/st_resnet/train.py --epochs 100 --batch-size 32 --positive-weight 8
```

常用参数：

```bash
python models/st_resnet/train.py --epochs 150 --history-hours 3 --hidden-channels 64 --residual-units 8 --lr 0.001 --positive-weight 8 --selection-metric nonzero_rmse
```

多年数据训练示例：

```bash
python CitiBike_data_preprocessing.py --years 2013-2017
python models/st_resnet/train.py --years 2013-2017 --train-hours 30000 --validate-hours 4000 --test-hours 4000 --epochs 100 --batch-size 32 --positive-weight 8
```

如果看到验证集 `val_rmse` 接近 `validate zero baseline`，同时 `val_pred_sum` 远小于 `val_target_sum`，说明模型接近零预测。此时可尝试：

- 增大 `--positive-weight`，例如 `12` 或 `20`
- 使用更长历史窗口，例如 `--history-hours 6`
- 观察 `val_nonzero_rmse` 和 `val_pred_sum`，不要只看全局 `val_rmse`

训练完成后会生成：

```text
models/st_resnet/checkpoints/best_st_resnet.pt
models/st_resnet/checkpoints/training_history.json
```

训练脚本会在保存 best checkpoint 后，使用验证集估计起点/终点两个通道的总量校准系数，并写入 checkpoint 的 `output_calibration`。Gradio 推理时会自动应用这个校准，用来缓解 `positive-weight` 带来的总量偏高。

如果已经训练过，只想给现有 checkpoint 补写校准：

```bash
python models/st_resnet/train.py --calibrate-only
```

## 接入 Gradio

`gradio_app.py` 已经注册 ST-ResNet。训练出 checkpoint 后，模型下拉框会自动出现 `ST-ResNet`。
