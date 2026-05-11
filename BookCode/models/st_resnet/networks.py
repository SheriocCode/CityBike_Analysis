from __future__ import annotations

import torch
import torch.nn as nn


class ResidualUnit(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class STResNet(nn.Module):
    """Compact ST-ResNet for 32x32 CitiBike flow prediction."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 2,
        hidden_channels: int = 64,
        num_residual_units: int = 8,
        output_activation: str = "none",
    ) -> None:
        super().__init__()
        if output_activation not in {"none", "sigmoid", "softplus"}:
            raise ValueError("output_activation must be one of: none, sigmoid, softplus")

        self.output_activation = output_activation
        self.entry = nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=False)
        self.residual_units = nn.Sequential(*[ResidualUnit(hidden_channels) for _ in range(num_residual_units)])
        self.exit = nn.Sequential(
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, out_channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.entry(x)
        x = self.residual_units(x)
        x = self.exit(x)
        if self.output_activation == "sigmoid":
            return torch.sigmoid(x)
        if self.output_activation == "softplus":
            return torch.nn.functional.softplus(x)
        return x
