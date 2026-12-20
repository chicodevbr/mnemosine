"""Configuração da arquitetura Transformer Decoder-Only (MnemosineLM)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class ModelConfig:
    """Hiperparâmetros arquiteturais do modelo Mnemosine."""

    vocab_size: int = 2048
    context_length: int = 128
    n_layers: int = 4
    n_heads: int = 4
    n_kv_heads: int = 2
    d_model: int = 128
    d_ff: int = 384
    dropout: float = 0.0
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    tie_weights: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) deve ser divisível por n_heads ({self.n_heads})."
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) deve ser múltiplo de n_kv_heads ({self.n_kv_heads})."
            )
        if self.head_dim % 2 != 0:
            raise ValueError(
                f"head_dim ({self.head_dim}) deve ser par para aplicar RoPE."
            )

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @classmethod
    def from_experiment_config(cls, cfg: dict[str, Any]) -> ModelConfig:
        """Constrói `ModelConfig` a partir do dicionário YAML de `configs/*.yaml`."""
        model_cfg = cfg["model"]
        return cls(
            vocab_size=int(cfg["tokenizer"]["vocab_size"]),
            context_length=int(cfg["data"]["context_length"]),
            n_layers=int(model_cfg["n_layers"]),
            n_heads=int(model_cfg["n_heads"]),
            n_kv_heads=int(model_cfg.get("n_kv_heads", model_cfg["n_heads"])),
            d_model=int(model_cfg["d_model"]),
            d_ff=int(model_cfg["d_ff"]),
            dropout=float(model_cfg.get("dropout", 0.0)),
            norm_eps=float(model_cfg.get("norm_eps", 1e-5)),
            rope_theta=float(model_cfg.get("rope_theta", 10000.0)),
            tie_weights=bool(model_cfg.get("tie_weights", True)),
        )
