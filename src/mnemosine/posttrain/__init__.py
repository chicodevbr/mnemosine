"""Fase 4: Pós-treinamento (LoRA do zero, SFT com loss masking e alinhamento DPO)."""

from mnemosine.posttrain.dpo import (
    DPOConfig,
    DPOPreference,
    dpo_loss,
    run_dpo,
    sequence_logprobs,
)
from mnemosine.posttrain.lora import (
    LoRALinear,
    apply_lora,
    lora_parameter_summary,
    merge_lora,
)
from mnemosine.posttrain.sft import (
    IGNORE_INDEX,
    SFTConfig,
    SFTExample,
    collate_sft_batch,
    encode_sft_example,
    format_chat_prompt,
    run_sft,
)

__all__ = [
    "LoRALinear",
    "apply_lora",
    "merge_lora",
    "lora_parameter_summary",
    "IGNORE_INDEX",
    "SFTExample",
    "SFTConfig",
    "format_chat_prompt",
    "encode_sft_example",
    "collate_sft_batch",
    "run_sft",
    "DPOPreference",
    "DPOConfig",
    "sequence_logprobs",
    "dpo_loss",
    "run_dpo",
]
