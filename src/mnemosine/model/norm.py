"""RMSNorm em PyTorch (mesma matemática validada na mão na Fase 0.5)."""

from __future__ import annotations

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization: y = (x / rms(x)) * weight."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Calcula a variância em float32 para estabilidade numérica em fp16/bf16
        x_float = x.float()
        inv_rms = torch.rsqrt(x_float.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        x_norm = (x_float * inv_rms).to(dtype=x.dtype)
        return x_norm * self.weight
