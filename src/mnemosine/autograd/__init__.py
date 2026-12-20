"""Fase 0.5: Motor de backpropagation na mão (escalar e blocos de LLM em NumPy)."""

from mnemosine.autograd.layers import (
    CrossEntropyWithLogits,
    Linear,
    RMSNorm,
    ScaledDotProductAttention,
    softmax,
)
from mnemosine.autograd.scalar import Value

__all__ = [
    "Value",
    "Linear",
    "CrossEntropyWithLogits",
    "RMSNorm",
    "ScaledDotProductAttention",
    "softmax",
]
