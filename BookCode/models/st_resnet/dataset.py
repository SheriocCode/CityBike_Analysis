from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from common.data import HISTORY_HOURS, load_citibike_raw


class CitiBikeSTResNetDataset(Dataset):
    """CitiBike-only dataset for direct ST-ResNet training."""

    def __init__(
        self,
        base_dir: Path,
        mode: str,
        split: tuple[int, int, int] = (72 * 24, 20 * 24, 20 * 24),
        history_hours: int = HISTORY_HOURS,
        years: str | list[int] | tuple[int, ...] | None = "2015",
    ) -> None:
        if mode not in {"train", "validate", "test"}:
            raise ValueError("mode must be one of: train, validate, test")

        self.history_hours = history_hours
        self.years = years
        raw, _ = load_citibike_raw(Path(base_dir) / "Data" / "CitiBike", years=years)
        raw_min = float(raw.min())
        raw_range = float(raw.max() - raw_min)
        if raw_range <= 0:
            raise ValueError("CitiBike data has zero range and cannot be normalized.")

        normalized = (raw - raw_min) / raw_range
        x_all, y_all = self._make_windows(normalized)

        train_end = split[0]
        validate_end = split[0] + split[1]
        if mode == "train":
            self.x_data = x_all[:train_end]
            self.y_data = y_all[:train_end]
        elif mode == "validate":
            self.x_data = x_all[train_end:validate_end]
            self.y_data = y_all[train_end:validate_end]
        else:
            self.x_data = x_all[validate_end:]
            self.y_data = y_all[validate_end:]

    def _make_windows(self, raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x_list = []
        y_list = []
        for index in range(self.history_hours, len(raw)):
            history = raw[index - self.history_hours:index]
            target = raw[index]
            x_list.append(history.transpose(0, 3, 1, 2).reshape(-1, raw.shape[1], raw.shape[2]))
            y_list.append(target.transpose(2, 0, 1))
        return np.stack(x_list).astype(np.float32), np.stack(y_list).astype(np.float32)

    def __len__(self) -> int:
        return len(self.x_data)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(self.x_data[index]), torch.from_numpy(self.y_data[index])
