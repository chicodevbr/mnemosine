"""Loop de pré-treinamento autoregressivo para o MnemosineLM."""

from __future__ import annotations

import contextlib
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mnemosine.data import EpochBlockSampler, TokenMemmapDataset
from mnemosine.model import MnemosineLM
from mnemosine.train.checkpoint import load_checkpoint, save_checkpoint
from mnemosine.train.optim import configure_optimizer, get_lr, wsd_decay_start
from mnemosine.utils import ExperimentLogger, get_device


@dataclass
class TrainConfig:
    """Hiperparâmetros do loop de pré-treinamento."""

    output_dir: str = "runs/tiny-pt-cpu"
    device: str = "auto"
    dtype: str = "float32"
    batch_size: int = 16
    grad_accum_steps: int = 2
    max_steps: int = 1000
    eval_interval: int = 100
    eval_batches: int = 16
    log_interval: int = 10
    learning_rate: float = 6e-4
    min_lr: float = 6e-5
    warmup_steps: int = 100
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    seed: int = 42
    compile_model: bool = False
    # "cosine" (padrão histórico) ou "wsd" (Warmup-Stable-Decay, permite estender o treino)
    lr_schedule: str = "cosine"
    # Fração final dos passos usada no decaimento do WSD (ignorada no cosseno)
    decay_fraction: float = 0.2
    # "random" (janelas com reposição, padrão histórico) ou "epoch" (sem reposição)
    sampling: str = "random"

    def __post_init__(self) -> None:
        if self.lr_schedule not in {"cosine", "wsd"}:
            raise ValueError(f"lr_schedule inválido: {self.lr_schedule!r}")
        if self.sampling not in {"random", "epoch"}:
            raise ValueError(f"sampling inválido: {self.sampling!r}")

    @classmethod
    def from_experiment_config(cls, cfg: dict[str, Any]) -> TrainConfig:
        train_cfg = cfg["train"]
        exp_cfg = cfg["experiment"]
        return cls(
            output_dir=str(exp_cfg.get("output_dir", "runs/experiment")),
            seed=int(exp_cfg.get("seed", 42)),
            device=str(train_cfg.get("device", "auto")),
            dtype=str(train_cfg.get("dtype", "float32")),
            batch_size=int(train_cfg.get("batch_size", 16)),
            grad_accum_steps=int(train_cfg.get("grad_accum_steps", 1)),
            max_steps=int(train_cfg.get("max_steps", 1000)),
            eval_interval=int(train_cfg.get("eval_interval", 100)),
            eval_batches=int(train_cfg.get("eval_batches", 16)),
            log_interval=int(train_cfg.get("log_interval", 10)),
            learning_rate=float(train_cfg.get("learning_rate", 6e-4)),
            min_lr=float(train_cfg.get("min_lr", 6e-5)),
            warmup_steps=int(train_cfg.get("warmup_steps", 100)),
            weight_decay=float(train_cfg.get("weight_decay", 0.1)),
            grad_clip=float(train_cfg.get("grad_clip", 1.0)),
            compile_model=bool(train_cfg.get("compile_model", False)),
            lr_schedule=str(train_cfg.get("lr_schedule", "cosine")),
            decay_fraction=float(train_cfg.get("decay_fraction", 0.2)),
            sampling=str(train_cfg.get("sampling", "random")),
        )


def _resolve_autocast(
    device: torch.device,
    dtype_name: str,
) -> tuple[contextlib.AbstractContextManager[Any], bool, str]:
    """Retorna (contexto autocast, usar GradScaler, dtype efetivo).

    Em GPUs CUDA sem suporte nativo a bfloat16 (ex.: T4 do Google Colab gratuito),
    faz fallback automático para float16 + GradScaler.
    """
    if device.type == "cuda" and dtype_name in {"bfloat16", "float16"}:
        effective = dtype_name
        if effective == "bfloat16" and not torch.cuda.is_bf16_supported():
            effective = "float16"
        pt_dtype = torch.bfloat16 if effective == "bfloat16" else torch.float16
        return (
            torch.amp.autocast(device_type="cuda", dtype=pt_dtype),
            effective == "float16",
            effective,
        )
    return contextlib.nullcontext(), False, "float32"


@torch.no_grad()
def evaluate_model(
    model: MnemosineLM,
    val_dataset: TokenMemmapDataset,
    batch_size: int,
    eval_batches: int,
    device: torch.device,
    autocast_ctx: contextlib.AbstractContextManager[Any] | None = None,
    seed: int = 0,
) -> dict[str, float]:
    """Avalia loss média e perplexidade sobre `eval_batches` lotes da validação."""
    was_training = model.training
    model.eval()
    rng = np.random.default_rng(seed)
    ctx = autocast_ctx if autocast_ctx is not None else contextlib.nullcontext()

    losses: list[float] = []
    try:
        for _ in range(eval_batches):
            x, y = val_dataset.sample_batch(batch_size=batch_size, device=device, rng=rng)
            with ctx:
                out = model(x, targets=y)
            assert out.loss is not None
            losses.append(float(out.loss.item()))
    finally:
        if was_training:
            model.train()

    mean_loss = float(np.mean(losses))
    ppl = math.exp(min(mean_loss, 20.0))
    return {"val_loss": mean_loss, "val_ppl": ppl}


class Pretrainer:
    """Orquestra pré-treinamento autoregressivo com logging, avaliação e checkpointing."""

    def __init__(
        self,
        model: MnemosineLM,
        train_dataset: TokenMemmapDataset,
        val_dataset: TokenMemmapDataset,
        config: TrainConfig,
    ) -> None:
        self.config = config
        self.device = get_device(config.device)
        self.model = model.to(self.device)
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset

        self.optimizer = configure_optimizer(
            self.model,
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.logger = ExperimentLogger(self.output_dir / "metrics.jsonl")

        self.start_step = 0
        self.best_val_loss = float("inf")

        if config.compile_model and hasattr(torch, "compile"):
            self.model = torch.compile(self.model)  # type: ignore[assignment]

    def resume(self, checkpoint_path: str | Path) -> None:
        """Retoma pesos, otimizador e contador de passos a partir de um checkpoint."""
        loaded_model, payload = load_checkpoint(checkpoint_path, device=self.device)
        raw_model: MnemosineLM = getattr(self.model, "_orig_mod", self.model)
        raw_model.load_state_dict(loaded_model.state_dict())
        self.optimizer.load_state_dict(payload["optimizer_state_dict"])
        self.start_step = int(payload["step"])
        if payload.get("best_val_loss") is not None:
            self.best_val_loss = float(payload["best_val_loss"])

    def train(self, verbose: bool = True) -> dict[str, float]:
        """Executa o loop principal de pré-treinamento até `config.max_steps`."""
        cfg = self.config
        rng = np.random.default_rng(cfg.seed + self.start_step)
        autocast_ctx, use_scaler, effective_dtype = _resolve_autocast(self.device, cfg.dtype)
        if hasattr(torch.amp, "GradScaler"):
            scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        else:
            scaler = torch.cuda.amp.GradScaler(enabled=use_scaler)

        if verbose and effective_dtype != cfg.dtype and self.device.type == "cuda":
            print(
                f"[info] GPU sem suporte nativo a {cfg.dtype}; usando {effective_dtype} "
                f"(GradScaler={'on' if use_scaler else 'off'})."
            )

        raw_model: MnemosineLM = getattr(self.model, "_orig_mod", self.model)
        tokens_per_step = cfg.batch_size * cfg.grad_accum_steps * raw_model.config.context_length
        self.model.train()

        sampler = (
            EpochBlockSampler(self.train_dataset, seed=cfg.seed)
            if cfg.sampling == "epoch"
            else None
        )
        decay_start = (
            wsd_decay_start(cfg.warmup_steps, cfg.max_steps, cfg.decay_fraction)
            if cfg.lr_schedule == "wsd"
            else None
        )

        last_train_loss = float("nan")
        last_val_metrics = {"val_loss": float("nan"), "val_ppl": float("nan")}
        t_window = time.perf_counter()
        steps_in_window = 0

        for step in range(self.start_step, cfg.max_steps):
            # Fim da fase estável do WSD: guarda o checkpoint "estendível" antes do
            # decaimento. Para treinar mais tokens depois, retome deste arquivo com
            # um max_steps maior (o LR continua no platô até o novo decaimento).
            if decay_start is not None and step == decay_start and step > 0:
                save_checkpoint(
                    path=self.output_dir / "stable.pt",
                    model=self.model,
                    optimizer=self.optimizer,
                    step=step,
                    best_val_loss=self.best_val_loss,
                )

            lr = get_lr(
                cfg.lr_schedule,
                step=step,
                max_lr=cfg.learning_rate,
                min_lr=cfg.min_lr,
                warmup_steps=cfg.warmup_steps,
                max_steps=cfg.max_steps,
                decay_fraction=cfg.decay_fraction,
            )
            for group in self.optimizer.param_groups:
                group["lr"] = lr

            self.optimizer.zero_grad(set_to_none=True)
            # Acumula no device: um único .item() por passo (não um por micro-lote),
            # evitando sincronizar a GPU grad_accum_steps vezes a cada passo.
            accum_loss = torch.zeros((), device=self.device)

            for micro in range(cfg.grad_accum_steps):
                if sampler is not None:
                    first = (step * cfg.grad_accum_steps + micro) * cfg.batch_size
                    x, y = sampler.batch(first, cfg.batch_size, self.device)
                else:
                    x, y = self.train_dataset.sample_batch(
                        batch_size=cfg.batch_size,
                        device=self.device,
                        rng=rng,
                    )
                with autocast_ctx:
                    out = self.model(x, targets=y)
                    assert out.loss is not None
                    scaled_loss = out.loss / cfg.grad_accum_steps

                accum_loss += out.loss.detach().float() / cfg.grad_accum_steps
                if use_scaler:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

            if use_scaler:
                scaler.unscale_(self.optimizer)

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip).item()
            )

            if use_scaler:
                scaler.step(self.optimizer)
                scaler.update()
            else:
                self.optimizer.step()

            last_train_loss = float(accum_loss.item())
            steps_in_window += 1
            completed_step = step + 1

            is_log_step = (
                completed_step == 1
                or completed_step % cfg.log_interval == 0
                or completed_step == cfg.max_steps
            )
            is_eval_step = (
                completed_step == 1
                or completed_step % cfg.eval_interval == 0
                or completed_step == cfg.max_steps
            )

            if is_log_step:
                elapsed = max(1e-6, time.perf_counter() - t_window)
                tok_per_sec = (steps_in_window * tokens_per_step) / elapsed
                log_metrics: dict[str, float] = {
                    "train_loss": round(last_train_loss, 5),
                    "lr": lr,
                    "grad_norm": round(grad_norm, 4),
                    "tok_per_sec": round(tok_per_sec, 1),
                }
                if sampler is not None:
                    samples_done = completed_step * cfg.grad_accum_steps * cfg.batch_size
                    log_metrics["epoch"] = round(sampler.epoch_of(samples_done), 4)
                self.logger.log(step=completed_step, metrics=log_metrics)
                if verbose:
                    print(
                        f"step {completed_step:5d}/{cfg.max_steps} | "
                        f"train_loss={last_train_loss:.4f} | lr={lr:.2e} | "
                        f"grad_norm={grad_norm:.2f} | {tok_per_sec:6.0f} tok/s",
                        flush=True,
                    )
                t_window = time.perf_counter()
                steps_in_window = 0

            if is_eval_step:
                last_val_metrics = evaluate_model(
                    model=self.model,
                    val_dataset=self.val_dataset,
                    batch_size=cfg.batch_size,
                    eval_batches=cfg.eval_batches,
                    device=self.device,
                    autocast_ctx=autocast_ctx,
                    seed=cfg.seed,
                )
                self.logger.log(step=completed_step, metrics=last_val_metrics)
                if verbose:
                    print(
                        f"  [eval step {completed_step:5d}] "
                        f"val_loss={last_val_metrics['val_loss']:.4f} | "
                        f"val_ppl={last_val_metrics['val_ppl']:.2f}",
                        flush=True,
                    )

                if last_val_metrics["val_loss"] < self.best_val_loss:
                    self.best_val_loss = last_val_metrics["val_loss"]
                    save_checkpoint(
                        path=self.output_dir / "best.pt",
                        model=self.model,
                        optimizer=self.optimizer,
                        step=completed_step,
                        best_val_loss=self.best_val_loss,
                    )

                # Ponto de retomada: grava `latest.pt` a cada avaliação (não só no fim),
                # para que `--resume latest.pt` funcione se a sessão cair no meio do treino.
                save_checkpoint(
                    path=self.output_dir / "latest.pt",
                    model=self.model,
                    optimizer=self.optimizer,
                    step=completed_step,
                    best_val_loss=self.best_val_loss,
                )

        save_checkpoint(
            path=self.output_dir / "latest.pt",
            model=self.model,
            optimizer=self.optimizer,
            step=cfg.max_steps,
            best_val_loss=self.best_val_loss,
        )

        return {
            "train_loss": last_train_loss,
            "val_loss": last_val_metrics["val_loss"],
            "val_ppl": last_val_metrics["val_ppl"],
            "best_val_loss": self.best_val_loss,
        }
