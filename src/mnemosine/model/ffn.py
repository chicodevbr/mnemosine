"""Feed-Forward Network com ativação SwiGLU (Shazeer, 2020 / LLaMA / Mistral)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from mnemosine.model.config import ModelConfig


class SwiGLUFFN(nn.Module):
    """MLP com porta multiplicativa: W_down(SiLU(W_gate(x)) * W_up(x)).

    Diferente do MLP tradicional de 2 matrizes (ReLU/GELU), o SwiGLU usa 3
    projeções sem bias, melhorando consistentemente a perplexidade de LLMs
    pelo mesmo orçamento de parâmetros.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.w_up = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.w_down = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gated = F.silu(self.w_gate(x)) * self.w_up(x)
        return self.dropout(self.w_down(gated))
