#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn

from configs.config import PATCH_SIZE, FT_HIDDEN_DIM, FT_NUM_LAYERS, FT_NUM_HEADS, FT_DROPOUT


class GridGraphConv(nn.Module):
    """
    GNN trên lưới = Conv2D 3x3.

    Mỗi pixel nhận thông tin từ 8 hàng xóm + chính nó (kernel 3x3).
    """

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout2d(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        x = self.dropout(x)
        return x


class PatchTransformer(nn.Module):
    """
    Ft-Transformer patch-level.

    Pipeline:
        1) Local encoder: GridGraphConv
        2) Flatten -> chuỗi (N, L, D)
        3) Positional embedding + TransformerEncoder
        4) Global pooling -> MLP -> logit (1 scalar / patch)
    """

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = FT_HIDDEN_DIM,
        n_heads: int = FT_NUM_HEADS,
        n_layers: int = FT_NUM_LAYERS,
        patch_size: int = PATCH_SIZE,
        dropout: float = FT_DROPOUT,
    ) -> None:
        super().__init__()

        self.patch_size = patch_size
        self.local_encoder = GridGraphConv(in_channels, hidden_dim, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.pos_emb = nn.Parameter(torch.randn(1, patch_size * patch_size, hidden_dim))

        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, K, K)
        -> logit: (B, 1) (cho tâm patch)
        """
        b, c, h, w = x.shape
        assert h == self.patch_size and w == self.patch_size, "Sai PATCH_SIZE"

        h_local = self.local_encoder(x)  # (B, D, K, K)
        h_local = h_local.flatten(2).transpose(1, 2)  # (B, L, D), L=K*K

        h_seq = h_local + self.pos_emb  # broadcast (1, L, D)
        h_seq = self.transformer(h_seq)  # (B, L, D)

        # Global average pooling
        h_pool = h_seq.mean(dim=1)  # (B, D)
        logit = self.head(h_pool)   # (B, 1)
        return logit.squeeze(-1)


@dataclass
class FtModelConfig:
    in_channels: int
    hidden_dim: int = FT_HIDDEN_DIM
    n_heads: int = FT_NUM_HEADS
    n_layers: int = FT_NUM_LAYERS
    patch_size: int = PATCH_SIZE
    dropout: float = FT_DROPOUT


def build_ft_model(cfg: FtModelConfig) -> PatchTransformer:
    return PatchTransformer(
        in_channels=cfg.in_channels,
        hidden_dim=cfg.hidden_dim,
        n_heads=cfg.n_heads,
        n_layers=cfg.n_layers,
        patch_size=cfg.patch_size,
        dropout=cfg.dropout,
    )
