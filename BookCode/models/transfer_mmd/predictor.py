from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from common.data import BASE_DIR
from common.predictor import BaseGridPredictor
from .networks import MMDNet, PredictNet, SharedNet


def torch_load_weights(path: Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


class TransferMMDPredictor(BaseGridPredictor):
    model_name = "Transfer-MMD"
    history_hours = 3

    def __init__(self, base_dir: Path = BASE_DIR, device: str | None = None) -> None:
        super().__init__(base_dir=base_dir, device=device)
        self.base_net = SharedNet().to(self.device)
        self.transfer_net = MMDNet().to(self.device)
        self.task_net = PredictNet().to(self.device)
        self._load_weights()
        self.base_net.eval()
        self.transfer_net.eval()
        self.task_net.eval()

    def _load_weights(self) -> None:
        weight_files = {
            self.base_net: "best_BaseNet.pkl",
            self.transfer_net: "best_TransferNet.pkl",
            self.task_net: "best_TaskNet.pkl",
        }
        for module, filename in weight_files.items():
            path = self.base_dir / "models" / "transfer_mmd" / "checkpoints" / filename
            if not path.exists():
                path = self.base_dir / filename
            if not path.exists():
                raise FileNotFoundError(f"Missing trained weight file: {path}")
            module.load_state_dict(torch_load_weights(path, self.device))

    def _predict_normalized(self, history: np.ndarray) -> np.ndarray:
        input_tensor = history.transpose(3, 0, 1, 2)[None, ...]
        input_tensor = torch.from_numpy(input_tensor).float().to(self.device)
        with torch.no_grad():
            features = self.transfer_net(self.base_net(input_tensor))
            output = self.task_net(features)
        return output.detach().cpu().numpy()[0, :, 0]
