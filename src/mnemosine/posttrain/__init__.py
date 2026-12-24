"""Fase 4+: Pós-treinamento (LoRA, SFT com loss masking, DPO e GRPO/RLVR estilo DeepSeek-R1)."""

from mnemosine.posttrain.dpo import (
    DPOConfig,
    DPOPreference,
    dpo_loss,
    run_dpo,
    sequence_logprobs,
)
from mnemosine.posttrain.feedback import (
    build_flywheel_dataset,
    load_feedback_examples,
    parse_feedback_record,
    write_sft_jsonl,
)
from mnemosine.posttrain.grpo import (
    GRPOConfig,
    compute_group_advantages,
    grpo_loss,
    run_grpo,
    schulman_kl_approx,
    token_logprobs,
)
from mnemosine.posttrain.lora import (
    LoRALinear,
    apply_lora,
    disable_lora,
    lora_parameter_summary,
    merge_lora,
)
from mnemosine.posttrain.mixture import (
    abstention_pool,
    dedupe_examples,
    make_abstention_examples,
    normalize_for_dedup,
    quality_filter,
)
from mnemosine.posttrain.rl_tasks import (
    COT_SYSTEM_INSTRUCTION,
    VerifiableTask,
    compute_verifiable_reward,
    extract_xml_answer,
    generate_pt_math_tasks,
    has_valid_cot_format,
    make_cold_start_sft_examples,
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
    "disable_lora",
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
    "COT_SYSTEM_INSTRUCTION",
    "VerifiableTask",
    "extract_xml_answer",
    "has_valid_cot_format",
    "compute_verifiable_reward",
    "generate_pt_math_tasks",
    "make_cold_start_sft_examples",
    "GRPOConfig",
    "compute_group_advantages",
    "schulman_kl_approx",
    "token_logprobs",
    "grpo_loss",
    "run_grpo",
    "dedupe_examples",
    "abstention_pool",
    "make_abstention_examples",
    "normalize_for_dedup",
    "quality_filter",
    "build_flywheel_dataset",
    "load_feedback_examples",
    "parse_feedback_record",
    "write_sft_jsonl",
]
