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


def wsd_decay_start(warmup_steps: int, max_steps: int, decay_fraction: float) -> int:
    """Passo em que a fase estável do WSD termina e o decaimento começa."""
    if not (0.0 < decay_fraction <= 1.0):
        raise ValueError(f"decay_fraction ({decay_fraction}) deve estar em (0, 1].")
    decay_steps = max(1, round(max_steps * decay_fraction))
    return max(warmup_steps, max_steps - decay_steps)


def get_wsd_lr(
    step: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
    max_steps: int,
    decay_fraction: float = 0.2,
) -> float:
    """Warmup-Stable-Decay (MiniCPM / DeepSeek / "Scaling Laws and Compute-Optimal
    Training Beyond Fixed Training Durations", Hägele et al. 2024).

    - warmup linear até `max_lr`;
    - LR constante (`max_lr`) na fase estável;
    - nos últimos `decay_fraction` dos passos, cai até `min_lr` com forma `1 - sqrt`,
      que nos experimentos de Hägele et al. iguala ou supera o cosseno.

    A vantagem prática: o checkpoint do fim da fase estável pode ser **estendido**
    com mais tokens (pré-treino continuado) sem refazer o schedule desde o início,
    coisa que o cosseno não permite porque depende de `max_steps` desde o passo 0.
    """
    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr

    decay_start = wsd_decay_start(warmup_steps, max_steps, decay_fraction)
    if step < decay_start:
        return max_lr

    progress = (step - decay_start) / max(1, max_steps - decay_start)
    coeff = 1.0 - math.sqrt(progress)
    return min_lr + coeff * (max_lr - min_lr)


def get_lr(
    schedule: str,
    step: int,
    max_lr: float,
    min_lr: float,
    warmup_steps: int,
    max_steps: int,
    decay_fraction: float = 0.2,
) -> float:
    """Despacha para o schedule escolhido (`cosine` ou `wsd`)."""
    if schedule == "cosine":
        return get_cosine_lr(step, max_lr, min_lr, warmup_steps, max_steps)
    if schedule == "wsd":
        return get_wsd_lr(step, max_lr, min_lr, warmup_steps, max_steps, decay_fraction)
    raise ValueError(f"lr_schedule desconhecido: {schedule!r} (use 'cosine' ou 'wsd').")
