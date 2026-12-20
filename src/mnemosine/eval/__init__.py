"""Fase 5: Avaliação (Perplexity, Bits-per-Byte, FLOPs e estratégias de decodificação)."""

from mnemosine.eval.metrics import (
    EvalReport,
    compute_bits_per_byte,
    estimate_train_flops_per_token,
    evaluate_memmap_perplexity,
    evaluate_text,
)
from mnemosine.eval.sampling import DEFAULT_STRATEGIES, compare_decoding_strategies

__all__ = [
    "EvalReport",
    "compute_bits_per_byte",
    "estimate_train_flops_per_token",
    "evaluate_memmap_perplexity",
    "evaluate_text",
    "DEFAULT_STRATEGIES",
    "compare_decoding_strategies",
]
