#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from configs.config import CA_PARAM_RANGES


class CAParamNet(nn.Module):
    """
    MLP dự đoán tham số CA từ feature-level fire (metadata).

    Input:  (B, in_dim)
    Output: (B, 3) trong [0,1] -> (theta, alpha_ra, n_steps) sau decode.
    """

    def __init__(self, in_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.mlp(x))


def decode_params(
    raw_out: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """
    Ánh xạ output [0,1] của mạng sang tham số thực tế:

        theta    in [min_theta, max_theta]
        alpha_ra in [min_alpha, max_alpha]
        n_steps  in [min_steps, max_steps] (làm tròn)
    """
    assert raw_out.shape[-1] == 3
    theta_raw = raw_out[..., 0]
    alpha_raw = raw_out[..., 1]
    steps_raw = raw_out[..., 2]

    t_min, t_max = CA_PARAM_RANGES["theta"]
    a_min, a_max = CA_PARAM_RANGES["alpha_ra"]
    s_min, s_max = CA_PARAM_RANGES["n_steps"]

    theta = t_min + theta_raw * (t_max - t_min)
    alpha_ra = a_min + alpha_raw * (a_max - a_min)

    n_steps = s_min + steps_raw * (s_max - s_min)
    n_steps = torch.round(n_steps).clamp(min=s_min, max=s_max)

    return {
        "theta": theta,
        "alpha_ra": alpha_ra,
        "n_steps": n_steps,
    }
