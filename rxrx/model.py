"""6-channel backbone + cell-type conditioning + softmax or ArcFace head."""
from __future__ import annotations

import math

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import CELL_TYPES


class ArcMarginHead(nn.Module):
    """Additive angular margin (ArcFace). logits = s * cos(theta + m) for the true class, s * cos(theta) otherwise."""

    def __init__(self, in_features, n_classes, s=30.0, m=0.3):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_classes, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.s = s
        self.set_margin(m)

    def set_margin(self, m):
        self.m = m
        self.cos_m, self.sin_m = math.cos(m), math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, emb, labels=None):
        cos = F.linear(F.normalize(emb.float()), F.normalize(self.weight.float())).clamp(-1 + 1e-7, 1 - 1e-7)
        if labels is None or self.m == 0:
            return cos * self.s
        sin = torch.sqrt(1.0 - cos**2)
        phi = cos * self.cos_m - sin * self.sin_m
        phi = torch.where(cos > self.th, phi, cos - self.mm)  # keep monotonic when theta + m > pi
        onehot = F.one_hot(labels, cos.size(1)).bool()
        return torch.where(onehot, phi, cos) * self.s


class SoftmaxHead(nn.Module):
    def __init__(self, in_features, n_classes):
        super().__init__()
        self.fc = nn.Linear(in_features, n_classes)

    def forward(self, emb, labels=None):
        return self.fc(emb).float()


class RxNet(nn.Module):
    def __init__(
        self,
        backbone="efficientnet_b2",
        n_classes=1139,
        head="arcface",
        emb_dim=512,
        pretrained=True,
        cell_film=True,
        arc_s=30.0,
        arc_m=0.3,
        dropout=0.2,
    ):
        super().__init__()
        # timm adapts the pretrained RGB stem to 6 channels by repeating and rescaling the filters
        self.backbone = timm.create_model(backbone, pretrained=pretrained, in_chans=6, num_classes=0)
        nf = self.backbone.num_features
        self.cell_film = cell_film
        if cell_film:
            # FiLM: per-cell-type scale/shift of the pooled features, initialised to identity
            self.gamma = nn.Embedding(len(CELL_TYPES), nf)
            self.beta = nn.Embedding(len(CELL_TYPES), nf)
            nn.init.zeros_(self.gamma.weight)
            nn.init.zeros_(self.beta.weight)
        self.neck = nn.Sequential(nn.Dropout(dropout), nn.Linear(nf, emb_dim), nn.BatchNorm1d(emb_dim))
        self.head = ArcMarginHead(emb_dim, n_classes, arc_s, arc_m) if head == "arcface" else SoftmaxHead(emb_dim, n_classes)

    def embed(self, x, cell):
        f = self.backbone(x)
        if self.cell_film:
            f = f * (1 + self.gamma(cell)) + self.beta(cell)
        return self.neck(f)

    def forward(self, x, cell, labels=None):
        return self.head(self.embed(x, cell), labels)


def build_model(cfg: dict, pretrained=True) -> RxNet:
    return RxNet(
        backbone=cfg["backbone"],
        n_classes=cfg["n_classes"],
        head=cfg["head"],
        emb_dim=cfg["emb_dim"],
        pretrained=pretrained,
        cell_film=cfg["cell_film"],
        arc_s=cfg["arc_s"],
        arc_m=cfg["arc_m"],
        dropout=cfg["dropout"],
    )
