"""SFT (Supervised Fine-Tuning) com template de chat em PT-BR e loss masking.

No pré-treinamento calculamos cross-entropy em todos os tokens.
No SFT, mascaramos (`ignore_index = -100`) os tokens do prompt do usuário e
de padding para que o modelo aprenda a gerar *respostas* sem desperdiçar
capacidade tentando prever as perguntas do usuário.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path

import torch

from mnemosine.model import MnemosineLM
from mnemosine.posttrain.lora import merge_lora
from mnemosine.tokenizer.base import Tokenizer
from mnemosine.train.checkpoint import save_checkpoint
from mnemosine.train.optim import configure_optimizer, get_cosine_lr
from mnemosine.train.trainer import _resolve_autocast
from mnemosine.utils import ExperimentLogger, get_device

IGNORE_INDEX = -100


@dataclass
class SFTExample:
    """Par instrução -> resposta em português."""

    prompt: str
    response: str


@dataclass
class SFTConfig:
    """Hiperparâmetros do ajuste fino supervisionado (SFT)."""

    epochs: int = 3
    batch_size: int = 8
    grad_accum_steps: int = 1
    learning_rate: float = 1e-4
    min_lr: float = 1e-5
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    device: str = "auto"
    dtype: str = "float32"
    checkpoint_dir: str | None = None
    log_interval: int = 50
    # Avaliações de validação por época (1 = só no fim, comportamento antigo).
    # Com 2, o melhor checkpoint pode ser o de meia época — útil quando a
    # segunda época já começa a overfitar o formato dos datasets.
    evals_per_epoch: int = 1


def format_chat_prompt(prompt: str) -> str:
    """Formata a entrada no padrão de diálogo em português."""
    return f"Usuário: {prompt.strip()}\nAssistente: "


def encode_sft_example(
    example: SFTExample,
    tokenizer: Tokenizer,
    max_length: int,
) -> tuple[list[int], list[int]]:
    """Codifica um par (prompt, response) em `(input_ids, targets)` com loss masking.

    - Tokens cuja previsão pertence ao prompt recebem `IGNORE_INDEX` (-100).
    - A previsão do 1º token da resposta até `<|eos|>` é mantida na loss.
    """
    prompt_ids = tokenizer.encode(format_chat_prompt(example.prompt))
    response_ids = tokenizer.encode(example.response.strip())

    eos_id = tokenizer.special_tokens.get("<|eos|>")
    if eos_id is not None:
        response_ids = [*response_ids, eos_id]

    full_ids = (prompt_ids + response_ids)[: max_length + 1]
    if len(full_ids) < 2:
        raise ValueError("Exemplo SFT produziu menos de 2 tokens.")

    input_ids = full_ids[:-1]
    targets = full_ids[1:]

    # Posição i prevê full_ids[i + 1]: se i + 1 < len(prompt_ids), ainda é token do prompt
    mask_len = min(max(0, len(prompt_ids) - 1), len(targets))
    for i in range(mask_len):
        targets[i] = IGNORE_INDEX

    return input_ids, targets


def collate_sft_batch(
    encoded_pairs: list[tuple[list[int], list[int]]],
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Alinha sequências de comprimentos diferentes com padding (mascarado com -100 em targets)."""
    max_len = max(len(x) for x, _ in encoded_pairs)
    batch_size = len(encoded_pairs)

    x_batch = torch.full((batch_size, max_len), pad_token_id, dtype=torch.long)
    y_batch = torch.full((batch_size, max_len), IGNORE_INDEX, dtype=torch.long)

    for row, (x, y) in enumerate(encoded_pairs):
        seq_len = len(x)
        x_batch[row, :seq_len] = torch.tensor(x, dtype=torch.long)
        y_batch[row, :seq_len] = torch.tensor(y, dtype=torch.long)

    return x_batch.to(device), y_batch.to(device)


@torch.no_grad()
def evaluate_sft(
    model: MnemosineLM,
    encoded_val: list[tuple[list[int], list[int]]],
    pad_token_id: int,
    batch_size: int,
    device: torch.device,
    autocast_ctx: object,
) -> float:
    """Calcula a loss média de SFT (apenas nos tokens da resposta) no conjunto de validação."""
    was_training = model.training
    model.eval()
    total_loss = 0.0
    num_batches = 0
    try:
        for start in range(0, len(encoded_val), batch_size):
            batch_pairs = encoded_val[start : start + batch_size]
            x, y = collate_sft_batch(batch_pairs, pad_token_id=pad_token_id, device=device)
            with autocast_ctx:  # type: ignore[attr-defined]
                out = model(x, targets=y, ignore_index=IGNORE_INDEX)
            assert out.loss is not None
            total_loss += float(out.loss.item())
            num_batches += 1
    finally:
        if was_training:
            model.train()
    return total_loss / max(1, num_batches)


def _save_sft_checkpoint(
    path: Path,
    model: MnemosineLM,
    optimizer: torch.optim.Optimizer,
    step: int,
    best_val_loss: float | None,
) -> None:
    """Salva checkpoint SFT fundindo eventuais camadas LoRA em uma cópia limpa."""
    model_copy = copy.deepcopy(model)
    merge_lora(model_copy)
    save_checkpoint(
        path=path,
        model=model_copy,
        optimizer=optimizer,
        step=step,
        best_val_loss=best_val_loss,
    )


def run_sft(
    model: MnemosineLM,
    examples: list[SFTExample],
    tokenizer: Tokenizer,
    config: SFTConfig,
    val_examples: list[SFTExample] | None = None,
    verbose: bool = False,
) -> list[float]:
    """Executa SFT (compatível com treino completo e LoRA, CPU e GPU bf16/fp16).

    Retorna a loss média de treino de cada época.
    """
    device = get_device(config.device)
    model = model.to(device)
    pad_id = tokenizer.special_tokens.get("<|pad|>", 0)
    max_len = model.config.context_length

    encoded = [encode_sft_example(ex, tokenizer=tokenizer, max_length=max_len) for ex in examples]
    # Filtra exemplos que porventura ficaram sem nenhum token de resposta após truncamento
    encoded = [(x, y) for x, y in encoded if any(t != IGNORE_INDEX for t in y)]
    if not encoded:
        raise ValueError("Nenhum exemplo SFT válido restou após tokenização.")

    encoded_val: list[tuple[list[int], list[int]]] = []
    if val_examples:
        raw_val = [
            encode_sft_example(ex, tokenizer=tokenizer, max_length=max_len) for ex in val_examples
        ]
        encoded_val = [(x, y) for x, y in raw_val if any(t != IGNORE_INDEX for t in y)]

    optimizer = configure_optimizer(
        model,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    autocast_ctx, use_scaler, _ = _resolve_autocast(device, config.dtype)
    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)

    batches_per_epoch = math.ceil(len(encoded) / config.batch_size)
    steps_per_epoch = math.ceil(batches_per_epoch / config.grad_accum_steps)
    total_opt_steps = max(1, steps_per_epoch * config.epochs)
    warmup_steps = int(total_opt_steps * config.warmup_ratio)

    logger: ExperimentLogger | None = None
    ckpt_dir: Path | None = None
    if config.checkpoint_dir is not None:
        ckpt_dir = Path(config.checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        logger = ExperimentLogger(ckpt_dir / "sft_metrics.jsonl")

    if config.evals_per_epoch < 1:
        raise ValueError("evals_per_epoch deve ser >= 1")

    epoch_losses: list[float] = []
    best_val_loss = float("inf")
    global_step = 0
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    def evaluate_and_maybe_save(epoch_fraction: float, train_loss: float) -> float | None:
        """Avalia no val e salva sft_best.pt se for o melhor score até aqui."""
        nonlocal best_val_loss
        val_loss: float | None = None
        if encoded_val:
            val_loss = evaluate_sft(
                model=model,
                encoded_val=encoded_val,
                pad_token_id=pad_id,
                batch_size=config.batch_size,
                device=device,
                autocast_ctx=autocast_ctx,
            )
        if logger is not None:
            metrics: dict[str, float | int | str] = {
                "epoch": round(epoch_fraction, 3),
                "train_loss": round(train_loss, 5),
            }
            if val_loss is not None:
                metrics["val_loss"] = round(val_loss, 5)
            logger.log(step=global_step, metrics=metrics)
        # Sem val, só o fim de época compete pelo "best" (loss parcial de
        # meia época não é comparável com a média da época inteira).
        is_epoch_end = abs(epoch_fraction - round(epoch_fraction)) < 1e-9
        if ckpt_dir is not None and (val_loss is not None or is_epoch_end):
            score = val_loss if val_loss is not None else train_loss
            if score < best_val_loss:
                best_val_loss = score
                _save_sft_checkpoint(
                    ckpt_dir / "sft_best.pt",
                    model=model,
                    optimizer=optimizer,
                    step=global_step,
                    best_val_loss=best_val_loss,
                )
        return val_loss

    model.train()

    for epoch in range(1, config.epochs + 1):
        perm = torch.randperm(len(encoded)).tolist()
        running_loss = 0.0
        num_batches = 0

        optimizer.zero_grad(set_to_none=True)
        accum_counter = 0
        epoch_step = 0
        mid_eval_steps = {
            round(steps_per_epoch * i / config.evals_per_epoch)
            for i in range(1, config.evals_per_epoch)
        }
        mid_eval_steps = {s for s in mid_eval_steps if 0 < s < steps_per_epoch}

        for batch_idx, start in enumerate(range(0, len(encoded), config.batch_size), start=1):
            batch_pairs = [encoded[i] for i in perm[start : start + config.batch_size]]
            x, y = collate_sft_batch(batch_pairs, pad_token_id=pad_id, device=device)

            with autocast_ctx:
                out = model(x, targets=y, ignore_index=IGNORE_INDEX)
                assert out.loss is not None
                loss_val = float(out.loss.item())
                scaled_loss = out.loss / config.grad_accum_steps

            if use_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            running_loss += loss_val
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
                epoch_step += 1

                if epoch_step in mid_eval_steps:
                    mid_val = evaluate_and_maybe_save(
                        epoch - 1 + epoch_step / steps_per_epoch,
                        running_loss / max(1, num_batches),
                    )
                    if verbose and mid_val is not None:
                        print(
                            f"  [SFT ep {epoch}/{config.epochs} meio | "
                            f"step {global_step}/{total_opt_steps}] "
                            f"val_loss={mid_val:.4f}",
                            flush=True,
                        )

                if verbose and config.log_interval > 0 and global_step % config.log_interval == 0:
                    print(
                        f"  [SFT ep {epoch}/{config.epochs} | "
                        f"step {global_step}/{total_opt_steps}] "
                        f"loss={loss_val:.4f} | lr={lr:.2e}",
                        flush=True,
                    )

        mean_loss = running_loss / max(1, num_batches)
        epoch_losses.append(mean_loss)

        val_loss = evaluate_and_maybe_save(float(epoch), mean_loss)

        if verbose:
            val_str = f" | val_loss={val_loss:.4f}" if val_loss is not None else ""
            print(
                f"[SFT epoch {epoch:2d}/{config.epochs}] train_loss={mean_loss:.4f}{val_str}",
                flush=True,
            )

    if ckpt_dir is not None:
        _save_sft_checkpoint(
            ckpt_dir / "sft_latest.pt",
            model=model,
            optimizer=optimizer,
            step=global_step,
            best_val_loss=best_val_loss,
        )

    return epoch_losses
