"""MLP totalmente conectado (única arquitectura permitida)."""
import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, in_dim=5600, hidden=(512, 256), n_classes=40, dropout=0.0, batchnorm=False, act="relu"):
        super().__init__()
        acts = {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid}
        layers, d = [], in_dim
        for h in hidden:
            layers.append(nn.Linear(d, h))
            if batchnorm:
                layers.append(nn.BatchNorm1d(h))
            layers.append(acts[act]())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            d = h
        layers.append(nn.Linear(d, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)  # logits
