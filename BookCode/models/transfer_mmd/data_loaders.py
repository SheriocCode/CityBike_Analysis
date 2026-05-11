from __future__ import annotations

from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from common.data import BASE_DIR


def _normalize(raw: np.ndarray) -> np.ndarray:
    raw_min = raw.min()
    raw_range = raw.max() - raw_min
    if raw_range <= 0:
        raise ValueError("Flow data has zero range and cannot be normalized.")
    return (raw - raw_min) / raw_range


def _make_windows(raw: np.ndarray, data_duration: int, label_duration: int) -> tuple[np.ndarray, np.ndarray]:
    x_data_list = []
    y_data_list = []
    for index in range(data_duration, len(raw)):
        x_data = raw[index - data_duration:index]
        x_data_list.append(x_data.reshape(1, -1, raw.shape[1], raw.shape[2], 2))
        y_data = raw[index:index + label_duration]
        y_data_list.append(y_data.reshape(1, -1, raw.shape[1], raw.shape[2], 2))
    return np.concatenate(x_data_list, axis=0), np.concatenate(y_data_list, axis=0)


def make_taxi_dataset(
    base_dir: Path = BASE_DIR,
    data_duration: int = 3,
    label_duration: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    flow_data_list = []
    for month in range(1, 13):
        date_str = f"2015-{month:02d}"
        file_path = Path(base_dir) / "Data" / "NYCTaxi" / f"taxi_{date_str}_32times32"
        flow_data_list.append(np.fromfile(file_path))
    raw_flow_data = np.concatenate(flow_data_list, axis=0).reshape((-1, 32, 32, 2))
    return _make_windows(_normalize(raw_flow_data), data_duration, label_duration)


def make_bike_dataset(
    base_dir: Path = BASE_DIR,
    data_duration: int = 3,
    label_duration: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    flow_data_list = []
    for month in range(1, 13):
        date_str = f"2015{month:02d}"
        file_path = Path(base_dir) / "Data" / "CitiBike" / f"bike_{date_str}"
        flow_data_list.append(np.fromfile(file_path))
    raw_flow_data = np.concatenate(flow_data_list, axis=0).reshape((-1, 32, 32, 2))
    return _make_windows(_normalize(raw_flow_data), data_duration, label_duration)


class NYCTaxiDataset(Dataset):
    def __init__(
        self,
        mode: str,
        split: list[int] | tuple[int, int, int] | None = None,
        base_dir: Path = BASE_DIR,
    ) -> None:
        x_data, y_data = make_taxi_dataset(base_dir=base_dir)
        self.x_all = x_data.transpose(0, 4, 1, 2, 3)
        self.y_all = y_data.transpose(0, 4, 1, 2, 3)
        self.mode = mode
        self.split = split or [121 * 24, 31 * 24, 30 * 24]
        self.x_data, self.y_data = self._slice()

    def _slice(self) -> tuple[np.ndarray, np.ndarray]:
        train_end = self.split[0]
        validate_end = self.split[0] + self.split[1]
        if self.mode == "train":
            return self.x_all[:train_end], self.y_all[:train_end]
        if self.mode == "validate":
            return self.x_all[train_end:validate_end], self.y_all[train_end:validate_end]
        if self.mode == "test":
            return self.x_all[validate_end:], self.y_all[validate_end:]
        raise ValueError("mode must be one of: train, validate, test")

    def __len__(self) -> int:
        return len(self.x_data)

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        return self.x_data[index], self.y_data[index]


class CitiBikeDataset(Dataset):
    def __init__(
        self,
        mode: str,
        split: list[int] | tuple[int, int, int] | None = None,
        base_dir: Path = BASE_DIR,
        sampled_train_size: int = 64,
        seed: int = 0,
    ) -> None:
        x_data, y_data = make_bike_dataset(base_dir=base_dir)
        self.x_all = x_data.transpose(0, 4, 1, 2, 3)
        self.y_all = y_data.transpose(0, 4, 1, 2, 3)
        self.mode = mode
        self.split = split or [121 * 24, 31 * 24, 30 * 24]
        self.sampled_train_size = sampled_train_size
        self.seed = seed
        self.x_data, self.y_data = self._slice()

    def _slice(self) -> tuple[np.ndarray, np.ndarray]:
        train_end = self.split[0]
        validate_end = self.split[0] + self.split[1]
        if self.mode == "train":
            rng = np.random.default_rng(self.seed)
            train_count = min(train_end, len(self.x_all))
            sample_count = min(self.sampled_train_size, train_count)
            indices = np.sort(rng.choice(train_count, size=sample_count, replace=False))
            return self.x_all[indices], self.y_all[indices]
        if self.mode == "validate":
            return self.x_all[train_end:validate_end], self.y_all[train_end:validate_end]
        if self.mode == "test":
            return self.x_all[validate_end:], self.y_all[validate_end:]
        raise ValueError("mode must be one of: train, validate, test")

    def __len__(self) -> int:
        return len(self.x_data)

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        return self.x_data[index], self.y_data[index]
