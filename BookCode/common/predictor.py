from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import torch

from .data import HISTORY_HOURS, PredictionResult, grid_cell_center, load_citibike_raw


class BaseGridPredictor(ABC):
    """Shared predictor interface for all grid-flow models."""

    model_name = "base"
    history_hours = HISTORY_HOURS

    years = "2015"

    def __init__(
        self,
        base_dir: Path,
        device: str | None = None,
        years: str | list[int] | tuple[int, ...] | None = None,
    ) -> None:
        self.base_dir = Path(base_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.years = years if years is not None else self.years
        self.raw, self.timestamps = load_citibike_raw(self.base_dir / "Data" / "CitiBike", years=self.years)
        self.raw_min = float(self.raw.min())
        self.raw_max = float(self.raw.max())
        self.raw_range = self.raw_max - self.raw_min
        if self.raw_range <= 0:
            raise ValueError("CitiBike data has zero range and cannot be normalized.")

    @property
    def valid_timestamps(self) -> pd.DatetimeIndex:
        return self.timestamps[self.history_hours:]

    def normalize(self, arr: np.ndarray) -> np.ndarray:
        return (arr - self.raw_min) / self.raw_range

    def denormalize(self, arr: np.ndarray) -> np.ndarray:
        return np.maximum(arr * self.raw_range + self.raw_min, 0)

    def timestamp_to_index(self, timestamp: str | pd.Timestamp) -> int:
        ts = pd.Timestamp(timestamp)
        matches = np.where(self.timestamps == ts)[0]
        if len(matches) == 0:
            raise ValueError(f"Timestamp {ts} is outside the loaded 2015 hourly data.")
        index = int(matches[0])
        if index < self.history_hours:
            raise ValueError(f"{ts} cannot be predicted because at least {self.history_hours} previous hours are required.")
        return index

    def predict_at(self, timestamp: str | pd.Timestamp) -> PredictionResult:
        index = self.timestamp_to_index(timestamp)
        history = self.normalize(self.raw[index - self.history_hours:index])
        pred_norm = self._predict_normalized(history)
        prediction = self.denormalize(pred_norm)
        actual = self.raw[index].transpose(2, 0, 1).copy()
        error = prediction - actual
        return PredictionResult(
            model_name=self.model_name,
            timestamp=self.timestamps[index],
            input_timestamps=list(self.timestamps[index - self.history_hours:index]),
            prediction=prediction,
            actual=actual,
            rmse=float(np.sqrt(np.mean(error**2))),
            mae=float(np.mean(np.abs(error))),
        )

    @abstractmethod
    def _predict_normalized(self, history: np.ndarray) -> np.ndarray:
        """Return normalized prediction with shape [2, 32, 32]."""

    def top_cells(
        self,
        result: PredictionResult,
        channel: Literal["start", "end", "net"] = "start",
        top_n: int = 30,
    ) -> pd.DataFrame:
        pred = result.prediction
        actual = result.actual
        if channel == "start":
            values = pred[0]
            actual_values = actual[0] if actual is not None else None
            label = "pred_start"
        elif channel == "end":
            values = pred[1]
            actual_values = actual[1] if actual is not None else None
            label = "pred_end"
        else:
            values = pred[0] - pred[1]
            actual_values = actual[0] - actual[1] if actual is not None else None
            label = "pred_net_start_minus_end"

        ranked = np.argsort(np.abs(values.ravel()))[::-1][:top_n]
        rows = []
        for rank, flat_idx in enumerate(ranked, start=1):
            x, y = np.unravel_index(flat_idx, values.shape)
            lon, lat = grid_cell_center(int(x), int(y))
            row = {
                "rank": rank,
                "grid_x": int(x),
                "grid_y": int(y),
                "lon": round(lon, 6),
                "lat": round(lat, 6),
                label: round(float(values[x, y]), 3),
                "pred_start": round(float(pred[0, x, y]), 3),
                "pred_end": round(float(pred[1, x, y]), 3),
            }
            if actual_values is not None:
                row["actual"] = round(float(actual_values[x, y]), 3)
                row["abs_error"] = round(float(abs(values[x, y] - actual_values[x, y])), 3)
            rows.append(row)
        return pd.DataFrame(rows)

    def backtest(self, start: str, end: str) -> pd.DataFrame:
        start_ts = pd.Timestamp(start)
        end_ts = pd.Timestamp(end)
        selected = [ts for ts in self.valid_timestamps if start_ts <= ts <= end_ts]
        rows = []
        for ts in selected:
            result = self.predict_at(ts)
            rows.append(
                {
                    "model": result.model_name,
                    "timestamp": result.timestamp,
                    "rmse": result.rmse,
                    "mae": result.mae,
                    "pred_start_total": float(result.prediction[0].sum()),
                    "pred_end_total": float(result.prediction[1].sum()),
                    "actual_start_total": float(result.actual[0].sum()) if result.actual is not None else None,
                    "actual_end_total": float(result.actual[1].sum()) if result.actual is not None else None,
                }
            )
        return pd.DataFrame(rows)
