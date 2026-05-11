from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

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
BIKE_FILE_RE = re.compile(r"bike_(20\d{2})(\d{2})$")


@dataclass(frozen=True)
class PredictionResult:
    model_name: str
    timestamp: pd.Timestamp
    input_timestamps: list[pd.Timestamp]
    prediction: np.ndarray
    actual: np.ndarray | None
    rmse: float | None
    mae: float | None


def parse_years(years: str | list[int] | tuple[int, ...] | None) -> list[int] | None:
    if years is None:
        return None
    if isinstance(years, str):
        parsed: set[int] = set()
        for part in years.split(","):
            part = part.strip()
            if not part:
                continue
            if "-" in part:
                start, end = part.split("-", 1)
                parsed.update(range(int(start), int(end) + 1))
            else:
                parsed.add(int(part))
        return sorted(parsed)
    return sorted(int(year) for year in years)


def discover_citibike_grid_files(
    data_dir: Path = DATA_DIR,
    years: str | list[int] | tuple[int, ...] | None = "2015",
) -> list[tuple[int, int, Path]]:
    allowed_years = parse_years(years)
    files = []
    for path in Path(data_dir).glob("bike_*"):
        match = BIKE_FILE_RE.fullmatch(path.name)
        if not match:
            continue
        year = int(match.group(1))
        month = int(match.group(2))
        if allowed_years is not None and year not in allowed_years:
            continue
        files.append((year, month, path))
    return sorted(files)


def load_citibike_raw(
    data_dir: Path = DATA_DIR,
    years: str | list[int] | tuple[int, ...] | None = "2015",
) -> tuple[np.ndarray, pd.DatetimeIndex]:
    """Load concatenated hourly CitiBike grid tensors.

    Shape is [time, lng_grid, lat_grid, channel]. Channel 0 is start flow and
    channel 1 is end flow.
    """
    parts: list[np.ndarray] = []
    timestamps: list[pd.DatetimeIndex] = []
    grid_files = discover_citibike_grid_files(data_dir, years)
    if not grid_files:
        raise FileNotFoundError(f"No CitiBike grid files found under {data_dir} for years={years}")

    for year, month, file_path in grid_files:
        flat = np.fromfile(file_path)
        hours = flat.size // (GRID_SIZE * GRID_SIZE * CHANNELS)
        if hours * GRID_SIZE * GRID_SIZE * CHANNELS != flat.size:
            raise ValueError(f"Unexpected file size for {file_path}")

        parts.append(flat.reshape(hours, GRID_SIZE, GRID_SIZE, CHANNELS))
        timestamps.append(pd.date_range(f"{year}-{month:02d}-01", periods=hours, freq="h"))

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
