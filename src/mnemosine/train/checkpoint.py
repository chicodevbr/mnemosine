"""Salvamento e carregamento autocontido de checkpoints de treinamento."""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from mnemosine.model import MnemosineLM, ModelConfig


def save_checkpoint(
    path: str | Path,
    model: MnemosineLM,
    optimizer: torch.optim.Optimizer | None,
    step: int,
    best_val_loss: float | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    """Salva pesos do modelo, estado opcional do otimizador e configuração arquitetural."""
    # Desembrulha caso o modelo tenha passado por torch.compile()
    raw_model: MnemosineLM = getattr(model, "_orig_mod", model)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "step": step,
        "best_val_loss": best_val_loss,
        "model_config": asdict(raw_model.config),
        "model_state_dict": raw_model.state_dict(),
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if extra:
        payload["extra"] = extra

    # Grava em arquivo temporário e troca no fim: se a sessão (ex.: Colab) cair no meio
    # da escrita, o checkpoint anterior continua íntegro em vez de ficar corrompido.
    tmp_path = out_path.with_name(out_path.name + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, out_path)


def load_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[MnemosineLM, dict[str, Any]]:
    """Reconstrói `MnemosineLM` com pesos carregados e retorna `(model, payload)`.

    Usa `weights_only=True`: o checkpoint só contém tensores e tipos simples, e assim
    um arquivo `.pt` de origem desconhecida não consegue executar código via pickle.
    """
    payload: dict[str, Any] = torch.load(Path(path), map_location=device, weights_only=True)
    model_cfg = ModelConfig(**payload["model_config"])
    model = MnemosineLM(model_cfg).to(device)
    model.load_state_dict(payload["model_state_dict"])
    return model, payload
