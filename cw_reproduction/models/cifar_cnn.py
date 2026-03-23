"""CIFAR-10 CNN from Carlini & Wagner (2017) Table I; forward returns logits."""

from __future__ import annotations

import torch
import torch.nn as nn


class CifarCNN(nn.Module):
    """
    Table I: Conv 3x3x64, Conv 3x3x64, MaxPool 2x2,
    Conv 3x3x128, Conv 3x3x128, MaxPool 2x2,
    FC 256, FC 256, 10-way logits.
    Dropout 0.5 on FC inputs (training only).
    Input: Nx3x32x32 in [0, 1] (ToTensor).
    """

    def __init__(self, num_classes: int = 10, dropout: float = 0.5) -> None:
        super().__init__()
        self.dropout_p = dropout
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(128 * 8 * 8, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.conv1(x))
        x = torch.relu(self.conv2(x))
        x = self.pool(x)
        x = torch.relu(self.conv3(x))
        x = torch.relu(self.conv4(x))
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = torch.relu(self.fc1(x))
        x = nn.functional.dropout(x, p=self.dropout_p, training=self.training)
        x = torch.relu(self.fc2(x))
        x = nn.functional.dropout(x, p=self.dropout_p, training=self.training)
        return self.fc3(x)
