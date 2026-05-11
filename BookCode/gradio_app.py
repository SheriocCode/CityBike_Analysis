from __future__ import annotations

import os
from pathlib import Path

import gradio as gr
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.data import GRID_SIZE, LAT_START, LAT_STOP, LNG_START, LNG_STOP, PredictionResult, grid_cell_bounds
from models.st_resnet.predictor import STResNetPredictor
from models.transfer_mmd import TransferMMDPredictor

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"

LOCAL_NO_PROXY = "127.0.0.1,localhost,::1,0.0.0.0"
os.environ["NO_PROXY"] = ",".join(filter(None, [os.environ.get("NO_PROXY"), LOCAL_NO_PROXY]))
os.environ["no_proxy"] = ",".join(filter(None, [os.environ.get("no_proxy"), LOCAL_NO_PROXY]))

MODEL_FACTORIES = {
    "Transfer-MMD": TransferMMDPredictor,
    "ST-ResNet": STResNetPredictor,
}
PREDICTORS = {}
MODEL_LOAD_ERRORS = {}
for name, factory in MODEL_FACTORIES.items():
    try:
        PREDICTORS[name] = factory(BASE_DIR)
    except FileNotFoundError as exc:
        MODEL_LOAD_ERRORS[name] = str(exc)
DEFAULT_MODEL = next(iter(PREDICTORS))
TIMESTAMP_CHOICES = [ts.strftime("%Y-%m-%d %H:%M") for ts in PREDICTORS[DEFAULT_MODEL].valid_timestamps]

LAYER_OPTIONS = ["预测起点", "预测终点", "净流向", "实际起点", "实际终点", "误差热区"]


def _color(value: float, vmax: float, mode: str) -> tuple[str, float]:
    if vmax <= 0:
        return "#999999", 0.25
    ratio = min(abs(value) / vmax, 1.0)
    if mode == "end":
        return "#2563eb", 0.15 + 0.70 * ratio
    if mode == "net":
        if value >= 0:
            return "#dc2626", 0.15 + 0.70 * ratio
        return "#2563eb", 0.15 + 0.70 * ratio
    return "#dc2626", 0.15 + 0.70 * ratio


def make_map(result: PredictionResult, layer: str, top_n: int, show_actual: bool) -> str:
    import folium

    data = result.prediction
    actual = result.actual
    if layer == "预测起点":
        values = data[0]
        mode = "start"
        legend = "Predicted starts"
    elif layer == "预测终点":
        values = data[1]
        mode = "end"
        legend = "Predicted ends"
    elif layer == "净流向":
        values = data[0] - data[1]
        mode = "net"
        legend = "Predicted net starts minus ends"
    elif layer == "实际起点":
        values = actual[0]
        mode = "start"
        legend = "Actual starts"
    elif layer == "实际终点":
        values = actual[1]
        mode = "end"
        legend = "Actual ends"
    else:
        values = np.abs(data[0] - actual[0]) + np.abs(data[1] - actual[1])
        mode = "net"
        legend = "Absolute error"

    fmap = folium.Map(
        location=[(LAT_START + LAT_STOP) / 2, (LNG_START + LNG_STOP) / 2],
        zoom_start=13,
        tiles="CartoDB positron",
        control_scale=True,
    )
    folium.Rectangle(
        bounds=[[LAT_START, LNG_START], [LAT_STOP, LNG_STOP]],
        color="#111827",
        weight=2,
        fill=False,
        tooltip="Model coverage",
    ).add_to(fmap)

    ranked = np.argsort(np.abs(values.ravel()))[::-1][: int(top_n)]
    vmax = float(np.max(np.abs(values.ravel()[ranked]))) if len(ranked) else 0
    for flat_idx in ranked:
        x, y = np.unravel_index(flat_idx, values.shape)
        lon0, lat0, lon1, lat1 = grid_cell_bounds(int(x), int(y))
        tooltip = (
            f"model={result.model_name}<br>grid=({x}, {y})<br>"
            f"pred_start={float(data[0, x, y]):.2f}<br>pred_end={float(data[1, x, y]):.2f}"
        )
        if show_actual and actual is not None:
            tooltip += f"<br>actual_start={float(actual[0, x, y]):.2f}<br>actual_end={float(actual[1, x, y]):.2f}"
        fill_color, fill_opacity = _color(float(values[x, y]), vmax, mode)
        folium.Rectangle(
            bounds=[[lat0, lon0], [lat1, lon1]],
            color="#111827",
            weight=0.3,
            fill=True,
            fill_color=fill_color,
            fill_opacity=fill_opacity,
            tooltip=tooltip,
        ).add_to(fmap)

    title = (
        f"<div style='position: fixed; top: 12px; left: 50px; z-index: 9999; "
        f"background: white; padding: 8px 10px; border: 1px solid #d1d5db; "
        f"font: 13px sans-serif;'><b>{result.model_name}: {legend}</b><br>"
        f"{result.timestamp:%Y-%m-%d %H:%M}</div>"
    )
    fmap.get_root().html.add_child(folium.Element(title))
    return fmap._repr_html_()


def make_heatmap(result: PredictionResult):
    fig, axes = plt.subplots(2, 2, figsize=(9, 7), constrained_layout=True)
    panels = [
        (result.prediction[0], "Predicted starts", "Reds"),
        (result.prediction[1], "Predicted ends", "Blues"),
        (result.actual[0], "Actual starts", "Reds"),
        (result.actual[1], "Actual ends", "Blues"),
    ]
    for ax, (arr, title, cmap) in zip(axes.ravel(), panels):
        im = ax.imshow(arr.T, origin="lower", cmap=cmap)
        ax.set_title(title)
        ax.set_xlabel("grid_x")
        ax.set_ylabel("grid_y")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return fig


def run_single(model_name: str, timestamp: str, layer: str, top_n: int, show_actual: bool):
    predictor = PREDICTORS[model_name]
    result = predictor.predict_at(timestamp)
    table_channel = "start"
    if "终点" in layer:
        table_channel = "end"
    elif "净" in layer:
        table_channel = "net"

    metrics = {
        "模型": result.model_name,
        "预测时间": result.timestamp.strftime("%Y-%m-%d %H:%M"),
        "输入窗口": " / ".join(ts.strftime("%H:%M") for ts in result.input_timestamps),
        "RMSE": round(result.rmse, 4) if result.rmse is not None else None,
        "MAE": round(result.mae, 4) if result.mae is not None else None,
        "预测起点总量": round(float(result.prediction[0].sum()), 2),
        "预测终点总量": round(float(result.prediction[1].sum()), 2),
        "实际起点总量": round(float(result.actual[0].sum()), 2),
        "实际终点总量": round(float(result.actual[1].sum()), 2),
        "起点总量比": round(float(result.prediction[0].sum() / max(result.actual[0].sum(), 1e-8)), 3),
        "终点总量比": round(float(result.prediction[1].sum() / max(result.actual[1].sum(), 1e-8)), 3),
    }
    return (
        make_map(result, layer, top_n, show_actual),
        make_heatmap(result),
        predictor.top_cells(result, table_channel, top_n),
        pd.DataFrame([metrics]).T.reset_index().rename(columns={"index": "metric", 0: "value"}),
    )


def run_backtest(model_name: str, start_time: str, end_time: str):
    df = PREDICTORS[model_name].backtest(start_time, end_time)
    if df.empty:
        return df, None
    fig, ax = plt.subplots(figsize=(10, 4), constrained_layout=True)
    ax.plot(df["timestamp"], df["rmse"], label="RMSE", color="#dc2626")
    ax.plot(df["timestamp"], df["mae"], label="MAE", color="#2563eb")
    ax.set_xlabel("timestamp")
    ax.set_ylabel("error")
    ax.legend()
    ax.grid(alpha=0.25)
    return df, fig


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="CitiBike Flow Forecast") as demo:
        gr.Markdown("# CitiBike 网格流量预测系统")
        gr.Markdown("公共数据与可视化层已独立；不同模型只需要实现统一 Predictor 接口即可接入。")
        if MODEL_LOAD_ERRORS:
            gr.Markdown(
                "未加载的模型："
                + "；".join(f"`{name}` 需要先训练或补齐权重" for name in MODEL_LOAD_ERRORS)
            )
        with gr.Tab("单时刻预测"):
            with gr.Row():
                model_name = gr.Dropdown(list(PREDICTORS), value=DEFAULT_MODEL, label="模型")
                timestamp = gr.Dropdown(TIMESTAMP_CHOICES, value=TIMESTAMP_CHOICES[0], label="预测时间")
                layer = gr.Radio(LAYER_OPTIONS, value="预测起点", label="地图图层")
                top_n = gr.Slider(10, GRID_SIZE * GRID_SIZE, value=80, step=10, label="地图展示 Top N 网格")
                show_actual = gr.Checkbox(value=True, label="悬浮提示显示真实值")
            run_btn = gr.Button("预测并更新", variant="primary")
            with gr.Row():
                map_html = gr.HTML(label="地图")
                metrics = gr.Dataframe(label="指标", interactive=False)
            heatmap = gr.Plot(label="网格热力图")
            top_table = gr.Dataframe(label="热点网格排行", interactive=False)
            run_btn.click(
                run_single,
                inputs=[model_name, timestamp, layer, top_n, show_actual],
                outputs=[map_html, heatmap, top_table, metrics],
            )
        with gr.Tab("区间回测"):
            with gr.Row():
                backtest_model = gr.Dropdown(list(PREDICTORS), value=DEFAULT_MODEL, label="模型")
                start_time = gr.Dropdown(TIMESTAMP_CHOICES, value=TIMESTAMP_CHOICES[0], label="开始时间")
                end_time = gr.Dropdown(TIMESTAMP_CHOICES, value=TIMESTAMP_CHOICES[min(23, len(TIMESTAMP_CHOICES) - 1)], label="结束时间")
            backtest_btn = gr.Button("运行回测", variant="primary")
            backtest_table = gr.Dataframe(label="逐小时指标", interactive=False)
            backtest_plot = gr.Plot(label="误差趋势")
            backtest_btn.click(run_backtest, inputs=[backtest_model, start_time, end_time], outputs=[backtest_table, backtest_plot])
        with gr.Tab("已有年度可视化"):
            gr.Markdown("训练数据的站点级年度热点图，来自 `BookCode/output`。")
            for image in [
                "2015_start_hotspots.png",
                "2015_end_hotspots.png",
                "2015_start_end_compare.png",
                "2015_net_start_minus_end.png",
                "2015_monthly_start_hotspots.png",
            ]:
                path = OUTPUT_DIR / image
                if path.exists():
                    gr.Image(str(path), label=image)
    return demo


if __name__ == "__main__":
    server_name = os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1")
    server_port = int(os.environ.get("GRADIO_SERVER_PORT", "7860"))
    build_demo().launch(server_name=server_name, server_port=server_port)
