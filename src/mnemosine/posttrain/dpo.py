"""DPO (Direct Preference Optimization, Rafailov et al. 2023) implementado do zero.

Em vez de treinar um Reward Model separado e rodar PPO (RLHF clássico), o DPO
reparametriza a recompensa implícita diretamente na razão de probabilidades entre
a política treinável `pi_theta` e o modelo de referência congelado `pi_ref`:

    r(x, y) = beta * (log pi_theta(y | x) - log pi_ref(y | x))
    L_DPO   = -E[ log sigmoid( r(x, y_chosen) - r(x, y_rejected) ) ]

Observação diagnóstica:
    No passo 0 (quando pi_theta == pi_ref), r_chosen = r_rejected = 0, logo
    L_DPO = -log(sigmoid(0)) = ln(2) ~= 0.6931.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from mnemosine.model import MnemosineLM
from mnemosine.posttrain.sft import (
    IGNORE_INDEX,
    SFTExample,
    collate_sft_batch,
    encode_sft_example,
)
from mnemosine.tokenizer.base import Tokenizer
from mnemosine.train.optim import configure_optimizer


@dataclass
class DPOPreference:
    """Tripla de preferência (prompt, resposta preferida, resposta rejeitada)."""

    prompt: str
    chosen: str
    rejected: str


@dataclass
class DPOConfig:
    """Hiperparâmetros do alinhamento via DPO."""

    epochs: int = 5
    batch_size: int = 4
    beta: float = 0.1
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    device: str = "cpu"


def sequence_logprobs(
    model: MnemosineLM,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    """Calcula a soma de log-probabilidades apenas sobre os tokens válidos (resposta).

    Retorna tensor de shape (B,).
    """
    logits = model(input_ids).logits  # (B, T, V)
    log_probs = F.log_softmax(logits, dim=-1)

    valid_mask = targets != ignore_index
    safe_targets = torch.where(valid_mask, targets, torch.zeros_like(targets))

    token_logps = torch.gather(log_probs, dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
    return (token_logps * valid_mask.to(token_logps.dtype)).sum(dim=-1)


def dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.1,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Calcula a loss DPO e métricas de recompensa implícita."""
    chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps)
    rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps)
    margin = chosen_rewards - rejected_rewards

    loss = -F.logsigmoid(margin).mean()
    metrics = {
        "loss": float(loss.item()),
        "chosen_reward": float(chosen_rewards.mean().item()),
        "rejected_reward": float(rejected_rewards.mean().item()),
        "reward_margin": float(margin.mean().item()),
        "reward_accuracy": float((margin > 0).float().mean().item()),
    }
    return loss, metrics


def run_dpo(
    policy_model: MnemosineLM,
    ref_model: MnemosineLM,
    preferences: list[DPOPreference],
    tokenizer: Tokenizer,
    config: DPOConfig,
    verbose: bool = False,
) -> list[dict[str, float]]:
    """Executa alinhamento DPO mantendo `ref_model` congelado em modo `eval()`."""
    device = torch.device(config.device)
    policy_model = policy_model.to(device)
    ref_model = ref_model.to(device)
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad = False

    pad_id = tokenizer.special_tokens.get("<|pad|>", 0)
    max_len = policy_model.config.context_length

    encoded_chosen = [
        encode_sft_example(SFTExample(p.prompt, p.chosen), tokenizer=tokenizer, max_length=max_len)
        for p in preferences
    ]
    encoded_rejected = [
        encode_sft_example(
            SFTExample(p.prompt, p.rejected), tokenizer=tokenizer, max_length=max_len
        )
        for p in preferences
    ]

    optimizer = configure_optimizer(
        policy_model,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    history: list[dict[str, float]] = []
    policy_model.train()

    for epoch in range(1, config.epochs + 1):
        perm = torch.randperm(len(preferences)).tolist()
        agg = {"loss": 0.0, "reward_margin": 0.0, "reward_accuracy": 0.0}
        num_batches = 0

        for start in range(0, len(preferences), config.batch_size):
            idxs = perm[start : start + config.batch_size]
            cx, cy = collate_sft_batch(
                [encoded_chosen[i] for i in idxs], pad_token_id=pad_id, device=device
            )
            rx, ry = collate_sft_batch(
                [encoded_rejected[i] for i in idxs], pad_token_id=pad_id, device=device
            )

            with torch.no_grad():
                ref_chosen_lp = sequence_logprobs(ref_model, cx, cy)
                ref_rejected_lp = sequence_logprobs(ref_model, rx, ry)

            optimizer.zero_grad(set_to_none=True)
            pol_chosen_lp = sequence_logprobs(policy_model, cx, cy)
            pol_rejected_lp = sequence_logprobs(policy_model, rx, ry)

            loss, metrics = dpo_loss(
                policy_chosen_logps=pol_chosen_lp,
                policy_rejected_logps=pol_rejected_lp,
                ref_chosen_logps=ref_chosen_lp,
                ref_rejected_logps=ref_rejected_lp,
                beta=config.beta,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in policy_model.parameters() if p.requires_grad],
                config.grad_clip,
            )
            optimizer.step()

            for key in agg:
                agg[key] += metrics[key]
            num_batches += 1

        epoch_metrics = {k: v / max(1, num_batches) for k, v in agg.items()}
        history.append(epoch_metrics)
        if verbose:
            print(
                f"[DPO epoch {epoch:2d}/{config.epochs}] "
                f"loss={epoch_metrics['loss']:.4f} | "
                f"margin={epoch_metrics['reward_margin']:+.4f} | "
                f"acc={epoch_metrics['reward_accuracy'] * 100:5.1f}%"
            )

    return history
