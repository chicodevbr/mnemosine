"""Otimizador AdamW com weight decay seletivo e Cosine LR Schedule com warmup."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def configure_optimizer(
    model: nn.Module,
    learning_rate: float,
    weight_decay: float,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
) -> torch.optim.AdamW:
    """Configura AdamW aplicando weight decay apenas a pesos 2D+ (matrizes/embeddings).

    Parâmetros 1D (pesos de RMSNorm e eventuais biases) recebem weight_decay=0.0,
    seguindo a prática padrão de pré-treinamento de GPT/LLaMA.
    """
    decay_params: list[nn.Parameter] = []
    no_decay_params: list[nn.Parameter] = []

    for param in model.parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=learning_rate, betas=betas, eps=eps)


def get_cosine_lr(
    step: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
    max_steps: int,
) -> float:
    """Calcula a taxa de aprendizado no passo `step` (warmup linear + decaimento cosseno)."""
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps

    if step >= max_steps:
        return min_lr

    decay_steps = max(1, max_steps - warmup_steps)
    progress = (step - warmup_steps) / decay_steps
    cosine_coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + cosine_coeff * (max_lr - min_lr)
