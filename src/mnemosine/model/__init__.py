"""Fase 2: Arquitetura Transformer Decoder-Only (RoPE, RMSNorm, GQA, SwiGLU, KV-Cache)."""

from mnemosine.model.attention import CausalSelfAttention, KVCache
from mnemosine.model.config import ModelConfig
from mnemosine.model.ffn import SwiGLUFFN
from mnemosine.model.norm import RMSNorm
from mnemosine.model.rope import apply_rope, precompute_rope_cache
from mnemosine.model.transformer import MnemosineLM, ModelOutput, TransformerBlock

__all__ = [
    "ModelConfig",
    "RMSNorm",
    "precompute_rope_cache",
    "apply_rope",
    "CausalSelfAttention",
    "KVCache",
    "SwiGLUFFN",
    "TransformerBlock",
    "ModelOutput",
    "MnemosineLM",
]
