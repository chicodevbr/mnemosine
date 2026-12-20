"""Atenção Causal com Grouped-Query Attention (GQA), RoPE e KV-Cache."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from mnemosine.model.config import ModelConfig
from mnemosine.model.rope import apply_rope

KVCache = tuple[torch.Tensor, torch.Tensor]


class CausalSelfAttention(nn.Module):
    """Multi-Head / Grouped-Query Causal Self-Attention com suporte a KV-Cache.

    - Quando `n_kv_heads == n_heads`: Multi-Head Attention (MHA) clássico.
    - Quando `1 < n_kv_heads < n_heads`: Grouped-Query Attention (GQA) — reduz o
      tamanho do KV-Cache proporcionalmente a `n_heads / n_kv_heads`.
    - Quando `n_kv_heads == 1`: Multi-Query Attention (MQA).
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        self.dropout = config.dropout

        self.q_proj = nn.Linear(config.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, config.d_model, bias=False)
        self.resid_dropout = nn.Dropout(config.dropout)

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        """Expande K/V de (B, n_kv_heads, T, head_dim) para (B, n_heads, T, head_dim)."""
        if self.n_rep == 1:
            return x
        return x.repeat_interleave(self.n_rep, dim=1)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: KVCache | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, KVCache | None]:
        bsz, seq_len, _ = x.shape

        # 1. Projeções lineares e rearranjo para (B, H, T, head_dim)
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        # 2. Aplica RoPE usando o deslocamento de posição do cache anterior
        past_len = kv_cache[0].shape[2] if kv_cache is not None else 0
        q = apply_rope(q, cos, sin, position_offset=past_len)
        k = apply_rope(k, cos, sin, position_offset=past_len)

        # 3. Concatena com K e V já calculados em passos anteriores (KV-Cache)
        if kv_cache is not None:
            k_past, v_past = kv_cache
            k = torch.cat((k_past, k), dim=2)
            v = torch.cat((v_past, v), dim=2)

        new_cache: KVCache | None = (k, v) if use_cache else None

        # 4. Expande cabeças K/V para o número de cabeças Q (GQA)
        k_exp = self._repeat_kv(k)
        v_exp = self._repeat_kv(v)

        # 5. Atenção escalada (usa FlashAttention automaticamente quando em GPU)
        attn_dropout = self.dropout if self.training else 0.0
        total_len = k.shape[2]

        if past_len == 0 and seq_len > 1:
            attn_out = F.scaled_dot_product_attention(
                q, k_exp, v_exp, dropout_p=attn_dropout, is_causal=True
            )
        elif seq_len == 1:
            # 1 novo token enxerga todos os tokens passados + ele mesmo -> sem máscara
            attn_out = F.scaled_dot_product_attention(
                q, k_exp, v_exp, dropout_p=attn_dropout, is_causal=False
            )
        else:
            # Prefill em blocos (past_len > 0 e seq_len > 1):
            # query na posição absoluta (past_len + i) enxerga chave j <= past_len + i
            q_pos = torch.arange(past_len, past_len + seq_len, device=x.device).unsqueeze(1)
            k_pos = torch.arange(total_len, device=x.device).unsqueeze(0)
            causal_mask = k_pos <= q_pos  # bool: True = permitido
            attn_out = F.scaled_dot_product_attention(
                q, k_exp, v_exp, attn_mask=causal_mask, dropout_p=attn_dropout, is_causal=False
            )

        # 6. Recombina as cabeças: (B, T, d_model) e aplica projeção de saída
        out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        out = self.resid_dropout(self.o_proj(out))
        return out, new_cache
