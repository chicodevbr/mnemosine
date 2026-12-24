"""Quantização simétrica INT8 por canal (weight-only) implementada do zero em PyTorch.

Reduz o consumo de memória e o tamanho em disco em ~3,8x–4,0x (ex.: Mnemosine 332M cai
de ~1,33 GB em fp32 para ~335 MB em INT8) sem dependências externas (`bitsandbytes`/`GGUF`),
funcionando tanto em CPU (Mac Intel/ARM) quanto em GPU CUDA.

Esquema por canal de saída (per-output-channel symmetric quantization):
    scale_i = max(|W_i|) / 127.0          (armazenado em float16)
    W_int8  = clamp(round(W / scale), -127, 127).to(int8)
    W_hat   = W_int8.to(dtype) * scale.to(dtype)
"""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from mnemosine.model import MnemosineLM, ModelConfig

INT8_QUANT_FORMAT = "int8_per_channel"


def quantize_tensor_int8(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantiza matriz 2D `(out_features, in_features)` para `(int8, float16 scale)`."""
    if weight.ndim != 2:
        raise ValueError(f"Esperada matriz 2D, recebi shape={tuple(weight.shape)}")
    w_fp32 = weight.detach().to(torch.float32)
    max_abs = w_fp32.abs().amax(dim=1, keepdim=True)
    # Evita divisão por zero em linhas totalmente nulas
    scale = torch.clamp(max_abs / 127.0, min=1e-8)
    q = torch.clamp(torch.round(w_fp32 / scale), -127.0, 127.0).to(torch.int8)
    return q, scale.to(torch.float16)


def dequantize_tensor_int8(
    weight_int8: torch.Tensor,
    scale: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Reconstrói matriz aproximada `W_hat = weight_int8 * scale` no `dtype` desejado."""
    return weight_int8.to(dtype) * scale.to(dtype)


class Int8Linear(nn.Module):
    """Camada linear com pesos armazenados em INT8 por canal + escala `float16`."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer(
            "weight_int8",
            torch.empty((out_features, in_features), dtype=torch.int8),
        )
        self.register_buffer("scale", torch.ones((out_features, 1), dtype=torch.float16))
        if bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=torch.float32))
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> Int8Linear:
        layer = cls(linear.in_features, linear.out_features, bias=linear.bias is not None)
        q, scale = quantize_tensor_int8(linear.weight)
        layer.weight_int8.copy_(q)
        layer.scale.copy_(scale)
        if linear.bias is not None and layer.bias is not None:
            layer.bias.copy_(linear.bias.detach().to(torch.float32))
        return layer.to(linear.weight.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = dequantize_tensor_int8(self.weight_int8, self.scale, dtype=x.dtype)
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, weight, bias)


class Int8Embedding(nn.Module):
    """Camada de embedding com linhas quantizadas em INT8 + escala `float16` por token."""

    def __init__(self, num_embeddings: int, embedding_dim: int) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.register_buffer(
            "weight_int8",
            torch.empty((num_embeddings, embedding_dim), dtype=torch.int8),
        )
        self.register_buffer("scale", torch.ones((num_embeddings, 1), dtype=torch.float16))

    @classmethod
    def from_embedding(cls, emb: nn.Embedding) -> Int8Embedding:
        layer = cls(emb.num_embeddings, emb.embedding_dim)
        q, scale = quantize_tensor_int8(emb.weight)
        layer.weight_int8.copy_(q)
        layer.scale.copy_(scale)
        return layer.to(emb.weight.device)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # Reconstrói apenas as linhas consultadas (zero materialização da tabela inteira)
        q_rows = F.embedding(input_ids, self.weight_int8)
        scales = F.embedding(input_ids, self.scale)
        return q_rows.to(torch.float32) * scales.to(torch.float32)


def _replace_linear_modules_with_int8(module: nn.Module) -> int:
    """Substitui recursivamente todo `nn.Linear` filho por `Int8Linear`."""
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            setattr(module, name, Int8Linear.from_linear(child))
            replaced += 1
        else:
            replaced += _replace_linear_modules_with_int8(child)
    return replaced


def prepare_int8_skeleton(model: MnemosineLM, quantize_embeddings: bool = True) -> MnemosineLM:
    """Converte a arquitetura de `MnemosineLM` para camadas `Int8Linear` / `Int8Embedding`."""
    for block in model.blocks:
        _replace_linear_modules_with_int8(block)

    if quantize_embeddings:
        if isinstance(model.tok_emb, nn.Embedding):
            model.tok_emb = Int8Embedding.from_embedding(model.tok_emb)
        if isinstance(model.lm_head, nn.Linear):
            if model.config.tie_weights and isinstance(model.tok_emb, Int8Embedding):
                tied_head = Int8Linear(
                    model.config.d_model, model.config.vocab_size, bias=False
                ).to(model.tok_emb.weight_int8.device)
                tied_head.weight_int8 = model.tok_emb.weight_int8
                tied_head.scale = model.tok_emb.scale
                model.lm_head = tied_head
            else:
                model.lm_head = Int8Linear.from_linear(model.lm_head)
    else:
        if isinstance(model.lm_head, nn.Linear) and not model.config.tie_weights:
            model.lm_head = Int8Linear.from_linear(model.lm_head)

    return model


def quantize_model_int8(
    model: MnemosineLM,
    quantize_embeddings: bool = True,
) -> MnemosineLM:
    """Quantiza um `MnemosineLM` in-place para inferência em INT8 por canal."""
    model.eval()
    return prepare_int8_skeleton(model, quantize_embeddings=quantize_embeddings)


def model_memory_bytes(model: nn.Module) -> int:
    """Calcula a memória real ocupada por parâmetros e buffers únicos (respeita weight tying)."""
    seen: set[int] = set()
    total = 0
    for tensor in list(model.parameters()) + list(model.buffers()):
        ptr = tensor.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        total += tensor.numel() * tensor.element_size()
    return total


def save_int8_checkpoint(
    path: str | Path,
    model: MnemosineLM,
    step: int = 0,
    best_val_loss: float | None = None,
    quantize_embeddings: bool = True,
    extra: dict[str, Any] | None = None,
) -> None:
    """Salva um `MnemosineLM` já quantizado em INT8 de forma atômica (`weights_only=True`)."""
    raw_model: MnemosineLM = getattr(model, "_orig_mod", model)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "step": step,
        "best_val_loss": best_val_loss,
        "quantization": INT8_QUANT_FORMAT,
        "quantize_embeddings": quantize_embeddings,
        "model_config": asdict(raw_model.config),
        "model_state_dict": raw_model.state_dict(),
    }
    if extra:
        payload["extra"] = extra

    tmp_path = out_path.with_name(out_path.name + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, out_path)


def load_int8_checkpoint(
    path: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[MnemosineLM, dict[str, Any]]:
    """Carrega um checkpoint INT8 reconstruindo `Int8Linear`/`Int8Embedding` e weight tying."""
    payload: dict[str, Any] = torch.load(Path(path), map_location=device, weights_only=True)
    if payload.get("quantization") != INT8_QUANT_FORMAT:
        raise ValueError(
            f"Checkpoint {path} não está no formato {INT8_QUANT_FORMAT!r} "
            f"(encontrado: {payload.get('quantization')!r})."
        )
    model_cfg = ModelConfig(**payload["model_config"])
    quantize_embeddings = bool(payload.get("quantize_embeddings", True))
    model = MnemosineLM(model_cfg).to(device)
    prepare_int8_skeleton(model, quantize_embeddings=quantize_embeddings)
    model.load_state_dict(payload["model_state_dict"])
    if model.config.tie_weights and quantize_embeddings:
        if isinstance(model.tok_emb, Int8Embedding) and isinstance(model.lm_head, Int8Linear):
            model.lm_head.weight_int8 = model.tok_emb.weight_int8
            model.lm_head.scale = model.tok_emb.scale
    model.eval()
    return model, payload
