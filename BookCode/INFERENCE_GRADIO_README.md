# CitiBike 多模型推理与 Gradio 可视化系统

现在项目按“公共数据层 + 不同模型目录 + 统一可视化入口”整理。

## 目录结构

```text
BookCode/
  common/
    data.py              # 32x32 网格数据读取、经纬度边界、PredictionResult
    predictor.py         # BaseGridPredictor：统一预测、反归一化、Top 网格、回测接口
  models/
    transfer_mmd/
      networks.py        # 当前 train.py 使用的 SharedNet + MMDNet + PredictNet
      data_loaders.py    # NYCTaxi/CitiBike 迁移训练数据集
      losses.py          # MMD/DAN 损失
      train.py           # Transfer-MMD 训练脚本
      predictor.py       # TransferMMDPredictor
      checkpoints/       # Transfer-MMD 权重
      logs/              # Transfer-MMD 训练曲线
    st_resnet/
      networks.py        # ST-ResNet 网络结构
      dataset.py         # CitiBike-only 数据集
      train.py           # ST-ResNet 训练脚本
      predictor.py       # STResNetPredictor
  gradio_app.py          # 多模型 Gradio 展示入口
```

原始数据仍然共用：

```text
BookCode/Data/CitiBike/bike_2015??
```

新增多年原始 CSV 后，可先生成多年网格：

```bash
cd BookCode
python CitiBike_data_preprocessing.py --years 2013-2017
```

脚本会递归扫描 `Dataset/NYC_Citybike` 下的 `YYYYMM-citibike-tripdata*.csv`，跳过 `__MACOSX` 等元数据文件，并输出：

```text
BookCode/Data/CitiBike/bike_YYYYMM
```

当前迁移模型权重放在：

```text
BookCode/models/transfer_mmd/checkpoints/
```

原根目录下的 `Shared_net.py`、`model.py`、`SrcDataLoader.py`、`TgtDataLoader.py`、`loss.py`、`train.py` 已经归入 `models/transfer_mmd/`。

## 模型推理示例

```python
from models.st_resnet.predictor import STResNetPredictor

predictor = STResNetPredictor()
result = predictor.predict_at("2015-03-01 08:00")

print(result.model_name)
print(result.prediction.shape)  # (2, 32, 32)
print(result.rmse, result.mae)
print(predictor.top_cells(result, channel="start", top_n=10))
```

输出张量含义：

- `result.prediction[0]`：预测起点流量，形状 `32x32`
- `result.prediction[1]`：预测终点流量，形状 `32x32`
- `result.actual`：同一小时真实值，用于对比和回测

如果要单独调用 Transfer-MMD：

```python
from models.transfer_mmd import TransferMMDPredictor

predictor = TransferMMDPredictor()
```

## 启动 Gradio

```bash
cd BookCode
pip install -r requirements_app.txt
python gradio_app.py
```

浏览器打开：

```text
http://127.0.0.1:7860
```

Gradio 有模型下拉框，可在已加载的 `Transfer-MMD` 和 `ST-ResNet` 之间切换。

## 接入 ST-ResNet 的约定

`models/st_resnet/` 已经实现直接训练 CitiBike 的 ST-ResNet：

```text
networks.py      # ST-ResNet 网络结构
dataset.py       # CitiBike-only 数据集
train.py         # ST-ResNet 训练脚本
predictor.py     # STResNetPredictor
checkpoints/     # 训练后保存 ST-ResNet 权重
```

训练命令：

```bash
cd BookCode
python models/st_resnet/train.py --epochs 100 --batch-size 32
```

训练完成后生成：

```text
models/st_resnet/checkpoints/best_st_resnet.pt
models/st_resnet/checkpoints/training_history.json
```

`gradio_app.py` 已经注册 ST-ResNet。如果 checkpoint 尚不存在，界面会提示该模型未加载；训练完成后重新启动 Gradio，模型下拉框里会出现 `ST-ResNet`。
