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

import copy
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from mnemosine.model import MnemosineLM
from mnemosine.posttrain.lora import merge_lora
from mnemosine.posttrain.sft import (
    IGNORE_INDEX,
    SFTExample,
    collate_sft_batch,
    encode_sft_example,
)
from mnemosine.tokenizer.base import Tokenizer
from mnemosine.train.checkpoint import save_checkpoint
from mnemosine.train.optim import configure_optimizer, get_cosine_lr
from mnemosine.train.trainer import _resolve_autocast
from mnemosine.utils import ExperimentLogger, get_device


@dataclass
class DPOPreference:
    """Tripla de preferência (prompt, resposta preferida, resposta rejeitada)."""

    prompt: str
    chosen: str
    rejected: str


@dataclass
class DPOConfig:
    """Hiperparâmetros do alinhamento via DPO."""

    epochs: int = 2
    batch_size: int = 4
    grad_accum_steps: int = 4
    beta: float = 0.1
    learning_rate: float = 2e-5
    min_lr: float = 2e-6
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    device: str = "auto"
    dtype: str = "float32"
    checkpoint_dir: str | None = None
    log_interval: int = 50


def sequence_logprobs(
    model: MnemosineLM,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    """Calcula a soma de log-probabilidades em float32 apenas sobre os tokens válidos (resposta).

    Usa `F.cross_entropy(..., reduction="none")` (kernel fundido em CUDA) para evitar
    materializar o tensor gigante `(B, T, vocab_size)` de `log_softmax` na VRAM.
    Retorna tensor de shape (B,).
    """
    logits = model(input_ids).logits  # (B, T, V)
    bsz, seq_len, vocab = logits.shape
    neg_token_logps = F.cross_entropy(
        logits.reshape(-1, vocab).float(),
        targets.reshape(-1),
        ignore_index=ignore_index,
        reduction="none",
    )
    return -neg_token_logps.view(bsz, seq_len).sum(dim=-1)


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


@torch.no_grad()
def evaluate_dpo(
    policy_model: MnemosineLM,
    ref_model: MnemosineLM,
    encoded_chosen: list[tuple[list[int], list[int]]],
    encoded_rejected: list[tuple[list[int], list[int]]],
    pad_token_id: int,
    batch_size: int,
    beta: float,
    device: torch.device,
    autocast_ctx: object,
) -> dict[str, float]:
    """Avalia loss, reward_margin e reward_accuracy no conjunto de validação DPO."""
    was_training = policy_model.training
    policy_model.eval()
    agg = {"val_loss": 0.0, "val_margin": 0.0, "val_accuracy": 0.0}
    num_batches = 0

    try:
        for start in range(0, len(encoded_chosen), batch_size):
            end = start + batch_size
            cx, cy = collate_sft_batch(
                encoded_chosen[start:end], pad_token_id=pad_token_id, device=device
            )
            rx, ry = collate_sft_batch(
                encoded_rejected[start:end], pad_token_id=pad_token_id, device=device
            )
            with autocast_ctx:  # type: ignore[attr-defined]
                ref_c = sequence_logprobs(ref_model, cx, cy)
                ref_r = sequence_logprobs(ref_model, rx, ry)
                pol_c = sequence_logprobs(policy_model, cx, cy)
                pol_r = sequence_logprobs(policy_model, rx, ry)
            _, m = dpo_loss(pol_c, pol_r, ref_c, ref_r, beta=beta)
            agg["val_loss"] += m["loss"]
            agg["val_margin"] += m["reward_margin"]
            agg["val_accuracy"] += m["reward_accuracy"]
            num_batches += 1
    finally:
        if was_training:
            policy_model.train()

    return {k: v / max(1, num_batches) for k, v in agg.items()}


def _save_dpo_checkpoint(
    path: Path,
    model: MnemosineLM,
    optimizer: torch.optim.Optimizer,
    step: int,
    best_val_loss: float | None,
) -> None:
    model_copy = copy.deepcopy(model)
    merge_lora(model_copy)
    save_checkpoint(
        path=path,
        model=model_copy,
        optimizer=optimizer,
        step=step,
        best_val_loss=best_val_loss,
    )


def _encode_preference_pairs(
    preferences: list[DPOPreference],
    tokenizer: Tokenizer,
    max_len: int,
) -> tuple[list[tuple[list[int], list[int]]], list[tuple[list[int], list[int]]]]:
    chosen_list: list[tuple[list[int], list[int]]] = []
    rejected_list: list[tuple[list[int], list[int]]] = []
    for p in preferences:
        c = encode_sft_example(
            SFTExample(p.prompt, p.chosen), tokenizer=tokenizer, max_length=max_len
        )
        r = encode_sft_example(
            SFTExample(p.prompt, p.rejected), tokenizer=tokenizer, max_length=max_len
        )
        if any(t != IGNORE_INDEX for t in c[1]) and any(t != IGNORE_INDEX for t in r[1]):
            chosen_list.append(c)
            rejected_list.append(r)
    return chosen_list, rejected_list


def run_dpo(
    policy_model: MnemosineLM,
    ref_model: MnemosineLM,
    preferences: list[DPOPreference],
    tokenizer: Tokenizer,
    config: DPOConfig,
    val_preferences: list[DPOPreference] | None = None,
    verbose: bool = False,
) -> list[dict[str, float]]:
    """Executa alinhamento DPO mantendo `ref_model` congelado em modo `eval()`."""
    device = get_device(config.device)
    policy_model = policy_model.to(device)
    ref_model = ref_model.to(device)
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad = False

    pad_id = tokenizer.special_tokens.get("<|pad|>", 0)
    max_len = policy_model.config.context_length

    encoded_chosen, encoded_rejected = _encode_preference_pairs(preferences, tokenizer, max_len)
    if not encoded_chosen:
        raise ValueError("Nenhum par DPO válido restou após tokenização.")

    val_chosen: list[tuple[list[int], list[int]]] = []
    val_rejected: list[tuple[list[int], list[int]]] = []
    if val_preferences:
        val_chosen, val_rejected = _encode_preference_pairs(val_preferences, tokenizer, max_len)

    optimizer = configure_optimizer(
        policy_model,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    autocast_ctx, use_scaler, _ = _resolve_autocast(device, config.dtype)
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)

    n_pairs = len(encoded_chosen)
    batches_per_epoch = math.ceil(n_pairs / config.batch_size)
    steps_per_epoch = math.ceil(batches_per_epoch / config.grad_accum_steps)
    total_opt_steps = max(1, steps_per_epoch * config.epochs)
    warmup_steps = int(total_opt_steps * config.warmup_ratio)

    logger: ExperimentLogger | None = None
    ckpt_dir: Path | None = None
    if config.checkpoint_dir is not None:
        ckpt_dir = Path(config.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        logger = ExperimentLogger(ckpt_dir / "dpo_metrics.jsonl")

    trainable_params = [p for p in policy_model.parameters() if p.requires_grad]
    history: list[dict[str, float]] = []
    best_val_loss = float("inf")
    global_step = 0
    policy_model.train()

    for epoch in range(1, config.epochs + 1):
        perm = torch.randperm(n_pairs).tolist()
        agg = {"loss": 0.0, "reward_margin": 0.0, "reward_accuracy": 0.0}
        num_batches = 0

        optimizer.zero_grad(set_to_none=True)
        accum_counter = 0

        for batch_idx, start in enumerate(range(0, n_pairs, config.batch_size), start=1):
            idxs = perm[start : start + config.batch_size]
            cx, cy = collate_sft_batch(
                [encoded_chosen[i] for i in idxs], pad_token_id=pad_id, device=device
            )
            rx, ry = collate_sft_batch(
                [encoded_rejected[i] for i in idxs], pad_token_id=pad_id, device=device
            )

            with torch.no_grad(), autocast_ctx:
                ref_chosen_lp = sequence_logprobs(ref_model, cx, cy)
                ref_rejected_lp = sequence_logprobs(ref_model, rx, ry)

            with autocast_ctx:
                pol_chosen_lp = sequence_logprobs(policy_model, cx, cy)
                pol_rejected_lp = sequence_logprobs(policy_model, rx, ry)
                loss, metrics = dpo_loss(
                    policy_chosen_logps=pol_chosen_lp,
                    policy_rejected_logps=pol_rejected_lp,
                    ref_chosen_logps=ref_chosen_lp,
                    ref_rejected_logps=ref_rejected_lp,
                    beta=config.beta,
                )
                scaled_loss = loss / config.grad_accum_steps

            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            for key in agg:
                agg[key] += metrics[key]
            num_batches += 1
            accum_counter += 1

            is_last_batch = batch_idx == batches_per_epoch
            if accum_counter == config.grad_accum_steps or is_last_batch:
                lr = get_cosine_lr(
                    step=global_step,
                    max_lr=config.learning_rate,
                    min_lr=config.min_lr,
                    warmup_steps=warmup_steps,
                    max_steps=total_opt_steps,
                )
                for group in optimizer.param_groups:
                    group["lr"] = lr

                if use_scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(trainable_params, config.grad_clip)

                if use_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                optimizer.zero_grad(set_to_none=True)
                accum_counter = 0
                global_step += 1

                if verbose and config.log_interval > 0 and global_step % config.log_interval == 0:
                    print(
                        f"  [DPO ep {epoch}/{config.epochs} | "
                        f"step {global_step}/{total_opt_steps}] "
                        f"loss={metrics['loss']:.4f} | margin={metrics['reward_margin']:+.3f} | "
                        f"acc={metrics['reward_accuracy'] * 100:5.1f}% | lr={lr:.2e}",
                        flush=True,
                    )

        epoch_metrics = {k: v / max(1, num_batches) for k, v in agg.items()}

        if val_chosen:
            val_metrics = evaluate_dpo(
                policy_model=policy_model,
                ref_model=ref_model,
                encoded_chosen=val_chosen,
                encoded_rejected=val_rejected,
                pad_token_id=pad_id,
                batch_size=config.batch_size,
                beta=config.beta,
                device=device,
                autocast_ctx=autocast_ctx,
            )
            epoch_metrics.update(val_metrics)

        history.append(epoch_metrics)

        if logger is not None:
            logger.log(
                step=global_step,
                metrics={"epoch": epoch, **{k: round(v, 5) for k, v in epoch_metrics.items()}},
            )

        if verbose:
            val_str = ""
            if "val_loss" in epoch_metrics:
                val_str = (
                    f" | val_loss={epoch_metrics['val_loss']:.4f} "
                    f"| val_acc={epoch_metrics['val_accuracy'] * 100:5.1f}%"
                )
            print(
                f"[DPO epoch {epoch:2d}/{config.epochs}] "
                f"loss={epoch_metrics['loss']:.4f} | "
                f"margin={epoch_metrics['reward_margin']:+.4f} | "
                f"acc={epoch_metrics['reward_accuracy'] * 100:5.1f}%{val_str}",
                flush=True,
            )

        if ckpt_dir is not None:
            score = epoch_metrics.get("val_loss", epoch_metrics["loss"])
            if score < best_val_loss:
                best_val_loss = score
                _save_dpo_checkpoint(
                    ckpt_dir / "dpo_best.pt",
                    model=policy_model,
                    optimizer=optimizer,
                    step=global_step,
                    best_val_loss=best_val_loss,
                )

    if ckpt_dir is not None:
        _save_dpo_checkpoint(
            ckpt_dir / "dpo_latest.pt",
            model=policy_model,
            optimizer=optimizer,
            step=global_step,
            best_val_loss=best_val_loss,
        )

    return history
