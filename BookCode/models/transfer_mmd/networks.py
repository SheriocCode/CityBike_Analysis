from __future__ import annotations

import torch
import torch.nn as nn


class SharedNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv3d_1 = nn.Conv3d(in_channels=2, out_channels=16, kernel_size=3, stride=1, padding=1)
        self.relu_1 = nn.ReLU()
        self.conv3d_2 = nn.Conv3d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.relu_2 = nn.ReLU()
        self.conv3d_3 = nn.Conv3d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=(0, 1, 1))
        self.relu_3 = nn.ReLU()
        self.conv3d_4 = nn.Conv3d(in_channels=64, out_channels=32, kernel_size=3, stride=1, padding=1)
        self.relu_4 = nn.ReLU()
        self.conv3d_5 = nn.Conv3d(in_channels=32, out_channels=2, kernel_size=(1, 3, 3), stride=1, padding=(0, 1, 1))
        self.relu_5 = nn.ReLU()

    def forward(self, x):
        x = self.relu_1(self.conv3d_1(x))
        x = self.relu_2(self.conv3d_2(x))
        x = self.relu_3(self.conv3d_3(x))
        x = self.relu_4(self.conv3d_4(x))
        return self.relu_5(self.conv3d_5(x))


class MMDNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(in_features=32 * 32 * 2, out_features=128)
        self.relu1 = nn.ReLU()

    def forward(self, x):
        x = x.view(x.shape[0], -1)
        return self.relu1(self.fc1(x))


class PredictNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(in_features=128, out_features=32 * 32 * 2)
        self.relu1 = nn.ReLU()

    def forward(self, x):
        x = self.relu1(self.fc1(x))
        return x.view(x.shape[0], 2, 1, 32, 32)
