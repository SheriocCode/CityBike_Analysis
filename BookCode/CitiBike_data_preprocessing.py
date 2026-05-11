from __future__ import annotations

import argparse
import calendar
import re
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
RAW_ROOT = BASE_DIR / "Dataset" / "NYC_Citybike"
OUTPUT_DIR = BASE_DIR / "Data" / "CitiBike"

INTERVAL_NUM = 32
LNG_START = -74.02
LNG_STOP = -73.95
LAT_START = 40.67
LAT_STOP = 40.77
LNG_INTERVAL = abs(LNG_STOP - LNG_START) / INTERVAL_NUM
LAT_INTERVAL = abs(LAT_STOP - LAT_START) / INTERVAL_NUM

DATE_RE = re.compile(r"(20\d{2})(\d{2})")
USE_COLUMNS = [
    "starttime",
    "stoptime",
    "start station longitude",
    "start station latitude",
    "end station longitude",
    "end station latitude",
]
CANONICAL_COLUMNS = {
    "starttime": "starttime",
    "start time": "starttime",
    "started at": "starttime",
    "stoptime": "stoptime",
    "stop time": "stoptime",
    "ended at": "stoptime",
    "start station longitude": "start station longitude",
    "start station lon": "start station longitude",
    "start lng": "start station longitude",
    "start station latitude": "start station latitude",
    "start station lat": "start station latitude",
    "start lat": "start station latitude",
    "end station longitude": "end station longitude",
    "end station lon": "end station longitude",
    "end lng": "end station longitude",
    "end station latitude": "end station latitude",
    "end station lat": "end station latitude",
    "end lat": "end station latitude",
}


def parse_years(value: str) -> list[int]:
    years: set[int] = set()
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            start, end = part.split("-", 1)
            years.update(range(int(start), int(end) + 1))
        else:
            years.add(int(part))
    return sorted(years)


def month_key_from_path(path: Path) -> str | None:
    match = DATE_RE.search(path.name)
    if not match:
        return None
    year, month = int(match.group(1)), int(match.group(2))
    if not 1 <= month <= 12:
        return None
    return f"{year}{month:02d}"


def is_metadata_file(path: Path) -> bool:
    return "__MACOSX" in path.parts or path.name.startswith("._") or path.name == ".DS_Store"


def normalize_column_name(name: str) -> str:
    return re.sub(r"\s+", " ", str(name).strip().strip('"').lower().replace("_", " "))


def standardize_columns(columns: list[str]) -> dict[str, str]:
    rename_map = {}
    seen: set[str] = set()
    for column in columns:
        normalized = normalize_column_name(column)
        canonical = CANONICAL_COLUMNS.get(normalized)
        if canonical and canonical not in seen:
            rename_map[column] = canonical
            seen.add(canonical)
    return rename_map


def read_month_chunks(csv_file: Path, chunksize: int):
    header = pd.read_csv(csv_file, nrows=0)
    rename_map = standardize_columns(list(header.columns))
    missing = [column for column in USE_COLUMNS if column not in rename_map.values()]
    if missing:
        raise ValueError(
            f"{csv_file} is missing required columns after normalization: {missing}. "
            f"Available columns: {list(header.columns)}"
        )

    source_columns = list(rename_map.keys())
    for chunk in pd.read_csv(csv_file, usecols=source_columns, chunksize=chunksize):
        yield chunk.rename(columns=rename_map)[USE_COLUMNS]


def discover_monthly_csvs(raw_root: Path, years: list[int]) -> dict[str, list[Path]]:
    groups: dict[str, list[Path]] = defaultdict(list)
    allowed_years = set(years)
    for path in raw_root.rglob("*.csv"):
        if is_metadata_file(path):
            continue
        key = month_key_from_path(path)
        if key is None or int(key[:4]) not in allowed_years:
            continue
        groups[key].append(path)

    # If the same full monthly file exists both in the old plain year folder and
    # in the newer archive folder, keep one copy. Split files with _1/_2 remain.
    deduped: dict[str, list[Path]] = {}
    for key, paths in groups.items():
        unique: dict[str, Path] = {}
        for path in sorted(paths):
            suffix_match = re.search(r"(_\d+)\.csv$", path.name)
            part = suffix_match.group(1) if suffix_match else "full"
            unique.setdefault(part, path)
        deduped[key] = sorted(unique.values())
    return dict(sorted(deduped.items()))


def grid_indices(lon: pd.Series, lat: pd.Series) -> tuple[pd.Series, pd.Series]:
    x = np.floor((lon - LNG_START) / LNG_INTERVAL).astype(int)
    y = np.floor((lat - LAT_START) / LAT_INTERVAL).astype(int)
    return x, y


def add_counts(
    flow: np.ndarray,
    frame: pd.DataFrame,
    time_col: str,
    lon_col: str,
    lat_col: str,
    channel: int,
    year: int,
    month: int,
) -> None:
    times = pd.to_datetime(frame[time_col], errors="coerce")
    valid = times.notna() & (times.dt.year == year) & (times.dt.month == month)
    if not valid.any():
        return

    subset = frame.loc[valid, [lon_col, lat_col]].copy()
    times = times.loc[valid]
    x, y = grid_indices(subset[lon_col], subset[lat_col])
    valid_geo = (
        (subset[lon_col] > LNG_START)
        & (subset[lon_col] < LNG_STOP)
        & (subset[lat_col] > LAT_START)
        & (subset[lat_col] < LAT_STOP)
        & (x >= 0)
        & (x < INTERVAL_NUM)
        & (y >= 0)
        & (y < INTERVAL_NUM)
    )
    if not valid_geo.any():
        return

    grouped = (
        pd.DataFrame(
            {
                "day": times.loc[valid_geo].dt.day.to_numpy() - 1,
                "hour": times.loc[valid_geo].dt.hour.to_numpy(),
                "x": x.loc[valid_geo].to_numpy(),
                "y": y.loc[valid_geo].to_numpy(),
            }
        )
        .groupby(["day", "hour", "x", "y"], sort=False)
        .size()
        .reset_index(name="count")
    )
    flow[
        grouped["day"].to_numpy(),
        grouped["hour"].to_numpy(),
        grouped["x"].to_numpy(),
        grouped["y"].to_numpy(),
        channel,
    ] += grouped["count"].to_numpy()


def process_month(month_key: str, csv_files: list[Path], output_dir: Path, chunksize: int, overwrite: bool) -> None:
    output_path = output_dir / f"bike_{month_key}"
    if output_path.exists() and not overwrite:
        print(f"bike_{month_key} exists, skip.")
        return

    year = int(month_key[:4])
    month = int(month_key[4:6])
    days = calendar.monthrange(year, month)[1]
    flow = np.zeros((days, 24, INTERVAL_NUM, INTERVAL_NUM, 2), dtype=np.float64)

    t0 = time.time()
    total_rows = 0
    for csv_file in csv_files:
        print(f"Reading {csv_file}")
        for chunk in read_month_chunks(csv_file, chunksize):
            chunk = chunk.dropna(subset=USE_COLUMNS)
            total_rows += len(chunk)
            add_counts(
                flow,
                chunk,
                time_col="starttime",
                lon_col="start station longitude",
                lat_col="start station latitude",
                channel=0,
                year=year,
                month=month,
            )
            add_counts(
                flow,
                chunk,
                time_col="stoptime",
                lon_col="end station longitude",
                lat_col="end station latitude",
                channel=1,
                year=year,
                month=month,
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    flow.reshape(-1, INTERVAL_NUM, INTERVAL_NUM, 2).tofile(output_path)
    print(
        f"Saved {output_path.name}: rows={total_rows}, "
        f"start_sum={flow[..., 0].sum():.0f}, end_sum={flow[..., 1].sum():.0f}, "
        f"cost={(time.time() - t0) / 60:.2f}min"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert CitiBike CSV files into hourly 32x32 flow grids.")
    parser.add_argument("--raw-root", type=Path, default=RAW_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--years", type=parse_years, default=parse_years("2013-2017"))
    parser.add_argument("--chunksize", type=int, default=200_000)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    groups = discover_monthly_csvs(args.raw_root, args.years)
    if not groups:
        raise FileNotFoundError(f"No CitiBike CSV files found under {args.raw_root} for years {args.years}")

    print(f"Found {len(groups)} monthly groups: {', '.join(groups)}")
    for month_key, files in groups.items():
        process_month(month_key, files, args.output_dir, args.chunksize, args.overwrite)


if __name__ == "__main__":
    main()
