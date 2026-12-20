"""RoPE (Rotary Positional Embeddings) — Su et al., 2021 (RoFormer / LLaMA).

Em vez de somar um vetor de posição aos embeddings, o RoPE rotaciona pares de
dimensões dos vetores Q e K por ângulos proporcionais à posição do token.
Resultado: o produto escalar <RoPE(q, m), RoPE(k, n)> depende apenas da
distância relativa (m - n) entre os tokens.
"""

from __future__ import annotations

import torch


def precompute_rope_cache(
    seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pré-calcula tabelas (cos, sin) de shape (seq_len, head_dim // 2) em float32."""
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim ({head_dim}) precisa ser par para RoPE.")

    # Frequências inversas: theta^(-2i / head_dim) para i = 0 .. head_dim/2 - 1
    half_dim = head_dim // 2
    idx = torch.arange(0, half_dim, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (theta ** (idx / half_dim))
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)

    # angles: (seq_len, head_dim // 2)
    angles = torch.outer(positions, inv_freq)
    return torch.cos(angles), torch.sin(angles)


def apply_rope(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_offset: int = 0,
) -> torch.Tensor:
    """Aplica rotação RoPE em `x` com shape (B, H, T, head_dim).

    `position_offset` permite continuar a numeração de posições corretamente
    durante a geração incremental com KV-Cache.
    """
    seq_len = x.shape[2]
    end_pos = position_offset + seq_len
    if end_pos > cos.shape[0]:
        raise ValueError(
            f"Posição final ({end_pos}) excede o tamanho da tabela RoPE ({cos.shape[0]})."
        )

    # Seleciona as posições atuais e ajusta shape para broadcast: (1, 1, T, head_dim // 2)
    cos_slice = cos[position_offset:end_pos].unsqueeze(0).unsqueeze(0).to(dtype=x.dtype)
    sin_slice = sin[position_offset:end_pos].unsqueeze(0).unsqueeze(0).to(dtype=x.dtype)

    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]

    # Rotação 2D em cada par (x1, x2)
    rot_x1 = x1 * cos_slice - x2 * sin_slice
    rot_x2 = x1 * sin_slice + x2 * cos_slice
    return torch.cat((rot_x1, rot_x2), dim=-1)
