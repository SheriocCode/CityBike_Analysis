from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from common.data import BASE_DIR, HISTORY_HOURS
from common.predictor import BaseGridPredictor
from .networks import STResNet


class STResNetPredictor(BaseGridPredictor):
    model_name = "ST-ResNet"
    history_hours = HISTORY_HOURS

    def __init__(
        self,
        base_dir: Path = BASE_DIR,
        checkpoint_path: Path | None = None,
        device: str | None = None,
    ) -> None:
        super().__init__(base_dir=base_dir, device=device)
        self.checkpoint_path = checkpoint_path or (
            self.base_dir / "models" / "st_resnet" / "checkpoints" / "best_st_resnet.pt"
        )
        self.checkpoint = self._load_checkpoint()
        self.history_hours = int(self.checkpoint.get("history_hours", self.history_hours))
        self.model = STResNet(
            in_channels=self.history_hours * 2,
            hidden_channels=int(self.checkpoint.get("hidden_channels", 64)),
            num_residual_units=int(self.checkpoint.get("residual_units", 8)),
            output_activation=str(self.checkpoint.get("output_activation", "none")),
        ).to(self.device)
        state_dict = (
            self.checkpoint["model_state_dict"]
            if "model_state_dict" in self.checkpoint
            else self.checkpoint
        )
        self.model.load_state_dict(state_dict)
        calibration = self.checkpoint.get("output_calibration", {})
        scale = calibration.get("scale", [1.0, 1.0]) if isinstance(calibration, dict) else [1.0, 1.0]
        self.output_scale = np.array(scale, dtype=np.float32).reshape(2, 1, 1)
        self.model.eval()

    def _load_checkpoint(self) -> dict:
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(
                f"Missing ST-ResNet checkpoint: {self.checkpoint_path}. "
                "Run `python models/st_resnet/train.py` first."
            )
        return torch.load(self.checkpoint_path, map_location=self.device)

    def _predict_normalized(self, history: np.ndarray) -> np.ndarray:
        input_array = history.transpose(0, 3, 1, 2).reshape(1, -1, history.shape[1], history.shape[2])
        input_tensor = torch.from_numpy(input_array).float().to(self.device)
        with torch.no_grad():
            output = self.model(input_tensor)
        prediction = np.maximum(output.detach().cpu().numpy()[0], 0)
        return prediction * self.output_scale
