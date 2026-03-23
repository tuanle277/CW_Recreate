"""MNIST CNN from Carlini & Wagner (2017) Table I; forward returns logits."""

from __future__ import annotations

import torch
import torch.nn as nn


class MnistCNN(nn.Module):
    """
    Table I: Conv 3x3x32, Conv 3x3x32, MaxPool 2x2,
    Conv 3x3x64, Conv 3x3x64, MaxPool 2x2,
    FC 200, FC 200, 10-way logits.
    Dropout 0.5 on FC inputs (training only), per paper Table II.
    """

    def __init__(self, num_classes: int = 10, dropout: float = 0.5) -> None:
        super().__init__()
        self.dropout_p = dropout
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(64, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(64 * 7 * 7, 200)
        self.fc2 = nn.Linear(200, 200)
        self.fc3 = nn.Linear(200, num_classes)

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
