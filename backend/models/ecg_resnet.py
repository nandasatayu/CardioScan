"""
backend/models/ecg_resnet.py

ECGResNet architecture — mirrors the training notebook exactly so that
torch.load(state_dict) works without any architecture mismatch.

Architecture recap (from notebook):
  Input  : (batch, timesteps, 12)  → permuted to (batch, 12, timesteps)
  Conv1d : 12 → 64, kernel 7
  ResBlock x2: Conv1d(64,64,k=3) + Dropout(0.3) + skip
  AdaptiveAvgPool1d(1)
  Dropout(0.5)
  Linear(64 → num_classes)
  Sigmoid  (multi-label)
"""

import torch
import torch.nn as nn


class ResBlock(nn.Module):
    """Residual block with two Conv1d layers and dropout."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.conv1(x))
        out = self.dropout(out)
        out = self.conv2(out)
        return self.relu(out + identity)


class ECGResNet(nn.Module):
    """
    1-D ResNet for multi-label 12-lead ECG classification.

    Parameters
    ----------
    num_classes : int
        Number of diagnostic superclasses (default 5 from PTB-XL).
    """

    CLASS_LABELS = ["CD", "HYP", "MI", "NORM", "STTC"]
    # PTB-XL diagnostic superclasses:
    #   CD   = Conduction Disturbance
    #   HYP  = Hypertrophy
    #   MI   = Myocardial Infarction
    #   NORM = Normal ECG
    #   STTC = ST/T-Change (includes AF, ischaemia, etc.)

    def __init__(self, num_classes: int = 5) -> None:
        super().__init__()
        self.conv = nn.Conv1d(12, 64, kernel_size=7, padding=3)
        self.res1 = ResBlock(64)
        self.res2 = ResBlock(64)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, timesteps, 12)
        x = x.permute(0, 2, 1)          # → (batch, 12, timesteps)
        x = self.conv(x)
        x = self.res1(x)
        x = self.res2(x)
        x = self.pool(x).squeeze(-1)    # → (batch, 64)
        x = self.dropout(x)
        return torch.sigmoid(self.fc(x))  # → (batch, num_classes)