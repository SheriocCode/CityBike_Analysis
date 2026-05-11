from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "Data" / "CitiBike"

GRID_SIZE = 32
CHANNELS = 2
HISTORY_HOURS = 3

LNG_START = -74.02
LNG_STOP = -73.95
LAT_START = 40.67
LAT_STOP = 40.77
LNG_INTERVAL = abs(LNG_STOP - LNG_START) / GRID_SIZE
LAT_INTERVAL = abs(LAT_STOP - LAT_START) / GRID_SIZE


@dataclass(frozen=True)
class PredictionResult:
    model_name: str
    timestamp: pd.Timestamp
    input_timestamps: list[pd.Timestamp]
    prediction: np.ndarray
    actual: np.ndarray | None
    rmse: float | None
    mae: float | None


def load_citibike_raw(data_dir: Path = DATA_DIR) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Load the concatenated 2015 hourly CitiBike grid tensor.

    Shape is [time, lng_grid, lat_grid, channel]. Channel 0 is start flow and
    channel 1 is end flow.
    """
    parts: list[np.ndarray] = []
    timestamps: list[pd.DatetimeIndex] = []
    for month in range(1, 13):
        file_path = data_dir / f"bike_2015{month:02d}"
        if not file_path.exists():
            raise FileNotFoundError(f"Missing CitiBike grid file: {file_path}")

        flat = np.fromfile(file_path)
        hours = flat.size // (GRID_SIZE * GRID_SIZE * CHANNELS)
        if hours * GRID_SIZE * GRID_SIZE * CHANNELS != flat.size:
            raise ValueError(f"Unexpected file size for {file_path}")

        parts.append(flat.reshape(hours, GRID_SIZE, GRID_SIZE, CHANNELS))
        timestamps.append(pd.date_range(f"2015-{month:02d}-01", periods=hours, freq="h"))

    return np.concatenate(parts, axis=0), timestamps[0].append(timestamps[1:])


def grid_cell_bounds(x: int, y: int) -> tuple[float, float, float, float]:
    lon0 = LNG_START + x * LNG_INTERVAL
    lon1 = lon0 + LNG_INTERVAL
    lat0 = LAT_START + y * LAT_INTERVAL
    lat1 = lat0 + LAT_INTERVAL
    return lon0, lat0, lon1, lat1


def grid_cell_center(x: int, y: int) -> tuple[float, float]:
    lon0, lat0, lon1, lat1 = grid_cell_bounds(x, y)
    return (lon0 + lon1) / 2, (lat0 + lat1) / 2
