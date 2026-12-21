"""GRPO (Group Relative Policy Optimization — Shao et al., 2024 / DeepSeek-R1) do zero.

Diferente do PPO clássico (que exige treinar uma rede Critic/Value separada do
tamanho do LLM), o GRPO amostra um grupo de `G` respostas para o mesmo prompt,
pontua cada resposta com uma recompensa verificável (RLVR) e normaliza as
recompensas dentro do próprio grupo:

    A_i = (r_i - mean(r)) / (std(r) + eps)

Cada passo otimiza o objetivo clipped estilo PPO regularizado pela divergência KL
para o modelo de referência usando o estimador não-enviesado de Schulman (k3):

    KL_k3(pi || ref) = exp(log ref - log pi) - (log ref - log pi) - 1 >= 0
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from mnemosine.model import MnemosineLM
from mnemosine.posttrain.lora import merge_lora
from mnemosine.posttrain.rl_tasks import VerifiableTask, compute_verifiable_reward
from mnemosine.posttrain.sft import IGNORE_INDEX, collate_sft_batch, format_chat_prompt
from mnemosine.tokenizer.base import Tokenizer
from mnemosine.train.checkpoint import save_checkpoint
from mnemosine.train.optim import configure_optimizer
from mnemosine.train.trainer import _resolve_autocast
from mnemosine.utils import ExperimentLogger, get_device


@dataclass
class GRPOConfig:
    """Hiperparâmetros do treinamento por reforço com GRPO."""

    num_steps: int = 100
    group_size: int = 4
    grpo_epochs: int = 2
    clip_eps: float = 0.2
    kl_beta: float = 0.04
    max_new_tokens: int = 96
    temperature: float = 0.8
    top_k: int | None = 40
    top_p: float | None = 0.95
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    device: str = "auto"
    dtype: str = "float32"
    checkpoint_dir: str | None = None
    log_interval: int = 10


def compute_group_advantages(rewards: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Normaliza recompensas dentro de cada grupo `G`: média 0, desvio 1.

    Se todas as respostas do grupo tiverem a mesma recompensa (std <= eps),
    retorna vantagens zero para evitar atualizações ruidosas.
    """
    rewards_f = rewards.float()
    mean = rewards_f.mean(dim=-1, keepdim=True)
    std = rewards_f.std(dim=-1, unbiased=False, keepdim=True)
    return torch.where(std > eps, (rewards_f - mean) / (std + eps), torch.zeros_like(rewards_f))


def schulman_kl_approx(policy_logps: torch.Tensor, ref_logps: torch.Tensor) -> torch.Tensor:
    """Estimador não-enviesado de KL (Schulman k3): exp(delta) - delta - 1 >= 0."""
    delta = torch.clamp(ref_logps - policy_logps, min=-20.0, max=20.0)
    return torch.exp(delta) - delta - 1.0


def token_logprobs(
    model: nn.Module,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    """Calcula log-probabilidades por token `(B, T)` em float32 com kernel fundido.

    Compatível tanto com `MnemosineLM` quanto com modelos `AutoModelForCausalLM`
    do Hugging Face (ambos retornam objeto com atributo `.logits`).
    """
    logits = model(input_ids).logits
    bsz, seq_len, vocab = logits.shape
    neg_lp = F.cross_entropy(
        logits.reshape(-1, vocab).float(),
        targets.reshape(-1),
        ignore_index=ignore_index,
        reduction="none",
    )
    return -neg_lp.view(bsz, seq_len)


def grpo_loss(
    policy_logps: torch.Tensor,
    old_logps: torch.Tensor,
    ref_logps: torch.Tensor,
    response_mask: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Calcula a loss GRPO (PPO clipped surrogate + penalidade KL Schulman k3).

    - `policy_logps`, `old_logps`, `ref_logps`, `response_mask`: shape `(G, T)`
    - `advantages`: shape `(G,)`
    """
    adv = advantages.float().unsqueeze(-1)  # (G, 1)
    mask = response_mask.float()
    denom = mask.sum().clamp_min(1.0)

    log_ratio = torch.clamp(policy_logps - old_logps, min=-20.0, max=20.0)
    ratio = torch.exp(log_ratio)
    clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)

    surr1 = ratio * adv
    surr2 = clipped_ratio * adv
    pg_obj = torch.minimum(surr1, surr2)

    kl = schulman_kl_approx(policy_logps, ref_logps)
    per_token_loss = -(pg_obj - kl_beta * kl)
    loss = (per_token_loss * mask).sum() / denom

    with torch.no_grad():
        mean_kl = float(((kl * mask).sum() / denom).item())
        clipped = ((ratio - clipped_ratio).abs() > 1e-6).float()
        clip_frac = float(((clipped * mask).sum() / denom).item())

    return loss, {"loss": float(loss.item()), "mean_kl": mean_kl, "clip_frac": clip_frac}


def _build_rollout_pairs(
    prompt_ids: list[int],
    completion_ids_list: list[list[int]],
    max_length: int,
) -> list[tuple[list[int], list[int]]]:
    """Constrói `(input_ids, targets)` mascarando o prompt com `IGNORE_INDEX`."""
    pairs: list[tuple[list[int], list[int]]] = []
    prompt_len = len(prompt_ids)
    mask_len = max(0, prompt_len - 1)

    for comp_ids in completion_ids_list:
        if not comp_ids:
            continue
        full = (prompt_ids + comp_ids)[: max_length + 1]
        if len(full) <= prompt_len:
            continue
        x = full[:-1]
        y = full[1:]
        for i in range(min(mask_len, len(y))):
            y[i] = IGNORE_INDEX
        pairs.append((x, y))
    return pairs


def _save_grpo_checkpoint(
    path: Path,
    model: MnemosineLM,
    optimizer: torch.optim.Optimizer,
    step: int,
    best_reward: float,
) -> None:
    model_copy = copy.deepcopy(model)
    merge_lora(model_copy)
    save_checkpoint(
        path=path,
        model=model_copy,
        optimizer=optimizer,
        step=step,
        best_val_loss=best_reward,
    )


def run_grpo(
    policy_model: MnemosineLM,
    ref_model: MnemosineLM,
    tasks: list[VerifiableTask],
    tokenizer: Tokenizer,
    config: GRPOConfig,
    verbose: bool = False,
) -> list[dict[str, float]]:
    """Executa o loop online de GRPO sobre `MnemosineLM` com recompensas verificáveis."""
    if not tasks:
        raise ValueError("Lista de tarefas GRPO não pode estar vazia.")

    device = get_device(config.device)
    policy_model = policy_model.to(device)
    ref_model = ref_model.to(device)
    ref_model.eval()
    for param in ref_model.parameters():
        param.requires_grad = False

    pad_id = tokenizer.special_tokens.get("<|pad|>", 0)
    eos_id = tokenizer.special_tokens.get("<|eos|>")
    max_ctx = policy_model.config.context_length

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

    logger: ExperimentLogger | None = None
    ckpt_dir: Path | None = None
    if config.checkpoint_dir is not None:
        ckpt_dir = Path(config.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        logger = ExperimentLogger(ckpt_dir / "grpo_metrics.jsonl")

    trainable_params = [p for p in policy_model.parameters() if p.requires_grad]
    history: list[dict[str, float]] = []
    best_avg_reward = -float("inf")
    recent_rewards: list[float] = []

    for step in range(1, config.num_steps + 1):
        task = tasks[(step - 1) % len(tasks)]
        prompt_text = format_chat_prompt(task.prompt)
        prompt_ids = tokenizer.encode(prompt_text)

        max_prompt = max(16, max_ctx - config.max_new_tokens)
        if len(prompt_ids) > max_prompt:
            prompt_ids = prompt_ids[-max_prompt:]

        # 1. Rollout em grupo: amostra `group_size` respostas em paralelo
        prompt_batch = torch.tensor([prompt_ids], dtype=torch.long, device=device).repeat(
            config.group_size, 1
        )
        policy_model.eval()
        with torch.no_grad(), autocast_ctx:
            gen_ids = policy_model.generate(
                input_ids=prompt_batch,
                max_new_tokens=config.max_new_tokens,
                temperature=config.temperature,
                top_k=config.top_k,
                top_p=config.top_p,
                eos_token_id=eos_id,
                use_cache=True,
            )

        completion_ids_list: list[list[int]] = []
        rewards_list: list[float] = []
        correct_list: list[float] = []
        format_list: list[float] = []

        for row in range(config.group_size):
            comp_ids = gen_ids[row].tolist()[len(prompt_ids) :]
            # Corta logo após o primeiro <|eos|> para não treinar padding pós-EOS
            if eos_id is not None and eos_id in comp_ids:
                comp_ids = comp_ids[: comp_ids.index(eos_id) + 1]
            comp_text = tokenizer.decode(comp_ids, skip_special_tokens=True)
            rew, info = compute_verifiable_reward(comp_text, expected_answer=task.answer)

            completion_ids_list.append(comp_ids)
            rewards_list.append(rew)
            correct_list.append(info["correct"])
            format_list.append(info["format_ok"])

        rewards_t = torch.tensor(rewards_list, dtype=torch.float32, device=device)
        advantages = compute_group_advantages(rewards_t)

        mean_reward = float(rewards_t.mean().item())
        accuracy = float(sum(correct_list) / len(correct_list))
        format_rate = float(sum(format_list) / len(format_list))
        recent_rewards.append(mean_reward)
        avg_recent = sum(recent_rewards[-20:]) / len(recent_rewards[-20:])

        loss_info = {"loss": 0.0, "mean_kl": 0.0, "clip_frac": 0.0}

        # 2. Atualiza a política se houver variância de recompensa dentro do grupo
        if float(advantages.abs().max().item()) > 0.0:
            pairs = _build_rollout_pairs(prompt_ids, completion_ids_list, max_length=max_ctx)
            if len(pairs) == config.group_size:
                x_batch, y_batch = collate_sft_batch(pairs, pad_token_id=pad_id, device=device)
                resp_mask = (y_batch != IGNORE_INDEX).float()

                with torch.no_grad(), autocast_ctx:
                    old_logps = token_logprobs(policy_model, x_batch, y_batch)
                    ref_logps = token_logprobs(ref_model, x_batch, y_batch)

                policy_model.train()
                for _ in range(config.grpo_epochs):
                    optimizer.zero_grad(set_to_none=True)
                    with autocast_ctx:
                        pol_logps = token_logprobs(policy_model, x_batch, y_batch)
                        loss, loss_info = grpo_loss(
                            policy_logps=pol_logps,
                            old_logps=old_logps,
                            ref_logps=ref_logps,
                            response_mask=resp_mask,
                            advantages=advantages,
                            clip_eps=config.clip_eps,
                            kl_beta=config.kl_beta,
                        )
                    if use_scaler:
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(trainable_params, config.grad_clip)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(trainable_params, config.grad_clip)
                        optimizer.step()

        step_metrics = {
            "reward": round(mean_reward, 4),
            "avg_reward_20": round(avg_recent, 4),
            "accuracy": round(accuracy, 4),
            "format_rate": round(format_rate, 4),
            "loss": round(loss_info["loss"], 5),
            "mean_kl": round(loss_info["mean_kl"], 5),
            "clip_frac": round(loss_info["clip_frac"], 4),
        }
        history.append(step_metrics)

        if logger is not None:
            logger.log(step=step, metrics=step_metrics)

        if verbose and (step == 1 or step % config.log_interval == 0 or step == config.num_steps):
            print(
                f"[GRPO step {step:4d}/{config.num_steps}] "
                f"reward={mean_reward:.3f} (ma20={avg_recent:.3f}) | "
                f"acc={accuracy * 100:5.1f}% | fmt={format_rate * 100:5.1f}% | "
                f"kl={loss_info['mean_kl']:.4f}",
                flush=True,
            )

        if ckpt_dir is not None and step >= 5 and avg_recent > best_avg_reward:
            best_avg_reward = avg_recent
            _save_grpo_checkpoint(
                ckpt_dir / "grpo_best.pt",
                model=policy_model,
                optimizer=optimizer,
                step=step,
                best_reward=best_avg_reward,
            )

    if ckpt_dir is not None:
        _save_grpo_checkpoint(
            ckpt_dir / "grpo_latest.pt",
            model=policy_model,
            optimizer=optimizer,
            step=config.num_steps,
            best_reward=best_avg_reward,
        )

    return history
