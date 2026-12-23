"""Fase 5: Avaliação (Perplexity, Bits-per-Byte, FLOPs e estratégias de decodificação)."""

from mnemosine.eval.metrics import (
    EvalReport,
    compute_bits_per_byte,
    estimate_train_flops_per_token,
    evaluate_memmap_perplexity,
    evaluate_text,
)
from mnemosine.eval.sampling import DEFAULT_STRATEGIES, compare_decoding_strategies
from mnemosine.eval.suite import (
    EvalPrompt,
    filter_prompts,
    load_eval_prompts,
    render_markdown_report,
    summarize_results,
    text_metrics,
)

__all__ = [
    "EvalReport",
    "compute_bits_per_byte",
    "estimate_train_flops_per_token",
    "evaluate_memmap_perplexity",
    "evaluate_text",
    "DEFAULT_STRATEGIES",
    "compare_decoding_strategies",
    "EvalPrompt",
    "filter_prompts",
    "load_eval_prompts",
    "render_markdown_report",
    "summarize_results",
    "text_metrics",
]
