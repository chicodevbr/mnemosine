"""LoRA (Low-Rank Adaptation, Hu et al. 2021) implementado do zero em PyTorch.

Ideia central:
    Em vez de atualizar toda a matriz W (d_out x d_in), congelamos W e aprendemos
    uma atualização de posto baixo:
        W' = W + (alpha / r) * (B @ A)
    onde A tem shape (r, d_in) e B tem shape (d_out, r), com r << min(d_in, d_out).
    Inicializamos B = 0 para que, no passo 0, delta_W = 0 e o modelo comece
    exatamente idêntico ao checkpoint pré-treinado.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Iterator

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Substitui um `nn.Linear` congelado somando um ramo treinável de posto baixo."""

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"rank ({rank}) deve ser > 0.")

        self.base = base_layer
        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False

        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        device = base_layer.weight.device
        # Mantém adaptadores LoRA em float32 mesmo se o modelo base estiver em fp16/bf16
        # (evita underflow de gradientes no AdamW em T4 fp16 sem precisar de GradScaler!)
        lora_dtype = (
            torch.float32
            if base_layer.weight.dtype in {torch.float16, torch.bfloat16}
            else base_layer.weight.dtype
        )

        self.lora_a = nn.Parameter(
            torch.empty((rank, base_layer.in_features), device=device, dtype=lora_dtype)
        )
        self.lora_b = nn.Parameter(
            torch.zeros((base_layer.out_features, rank), device=device, dtype=lora_dtype)
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        if self.scaling == 0.0:
            return base_out
        lora_in = self.dropout(x).to(dtype=self.lora_a.dtype)
        lora_hidden = F.linear(lora_in, self.lora_a)
        lora_out = F.linear(lora_hidden, self.lora_b) * self.scaling
        return base_out + lora_out.to(dtype=base_out.dtype)

    @torch.no_grad()
    def to_merged_linear(self) -> nn.Linear:
        """Funde W + scaling * (B @ A) em um `nn.Linear` comum (custo zero na inferência)."""
        merged = nn.Linear(
            self.base.in_features,
            self.base.out_features,
            bias=self.base.bias is not None,
            device=self.base.weight.device,
            dtype=self.base.weight.dtype,
        )
        delta_w = ((self.lora_b @ self.lora_a) * self.scaling).to(dtype=self.base.weight.dtype)
        merged.weight.copy_(self.base.weight + delta_w)
        if self.base.bias is not None and merged.bias is not None:
            merged.bias.copy_(self.base.bias)
        return merged


def apply_lora(
    model: nn.Module,
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.0,
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj"),
) -> int:
    """Congela o modelo base e injeta `LoRALinear` nos submódulos cujo nome está em target_modules.

    Retorna o número de camadas adaptadas.
    """
    for param in model.parameters():
        param.requires_grad = False

    replaced = 0
    for module in model.modules():
        for child_name, child in list(module.named_children()):
            if child_name in target_modules and isinstance(child, nn.Linear):
                setattr(
                    module,
                    child_name,
                    LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout),
                )
                replaced += 1
    return replaced


def merge_lora(model: nn.Module) -> int:
    """Substitui todas as camadas `LoRALinear` de volta por `nn.Linear` fundidos."""
    merged_count = 0
    for module in model.modules():
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                setattr(module, child_name, child.to_merged_linear())
                merged_count += 1
    return merged_count


def lora_parameter_summary(model: nn.Module) -> dict[str, int | float]:
    """Calcula quantos parâmetros do modelo estão treináveis vs congelados."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    pct = (100.0 * trainable / total) if total > 0 else 0.0
    return {
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": pct,
    }


@contextlib.contextmanager
def disable_lora(model: nn.Module) -> Iterator[None]:
    """Desativa temporariamente os ramos LoRA para obter logits exatos do modelo de referência.

    Permite rodar GRPO / DPO com LoRA mantendo apenas UMA cópia do modelo na VRAM!
    """
    saved: list[tuple[LoRALinear, float]] = []
    for module in model.modules():
        if isinstance(module, LoRALinear):
            saved.append((module, module.scaling))
            module.scaling = 0.0
    try:
        yield
    finally:
        for module, orig_scaling in saved:
            module.scaling = orig_scaling
