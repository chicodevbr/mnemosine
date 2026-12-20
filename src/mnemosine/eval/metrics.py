"""Métricas sistemáticas de avaliação para LLMs: Perplexity, Bits-per-Byte e FLOPs."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from mnemosine.data import TokenMemmapDataset
from mnemosine.model import MnemosineLM, ModelConfig
from mnemosine.tokenizer.base import Tokenizer


@dataclass
class EvalReport:
    """Resultado consolidado da avaliação de um modelo sobre um texto/dataset."""

    mean_loss: float
    perplexity: float
    bits_per_byte: float | None
    num_tokens: int
    num_bytes: int | None = None


def compute_bits_per_byte(mean_loss_nats: float, num_tokens: int, num_bytes: int) -> float:
    """Converte cross-entropy média (em nats/token) para bits por byte UTF-8 (BPB).

    Diferente da perplexidade (que depende do tamanho do vocabulário), o BPB
    permite comparar de forma justa modelos com tokenizadores diferentes
    (por exemplo, CharTokenizer vs BPETokenizer 2k vs BPETokenizer 16k).
    """
    if num_bytes <= 0:
        raise ValueError("num_bytes deve ser > 0.")
    if num_tokens <= 0:
        raise ValueError("num_tokens deve ser > 0.")
    total_bits = (mean_loss_nats * num_tokens) / math.log(2.0)
    return total_bits / num_bytes


def estimate_train_flops_per_token(cfg: ModelConfig) -> int:
    """Estimativa padrão (estilo Chinchilla/Kaplan) de FLOPs de treino por token.

    Inclui 6*N para multiplicações de matrizes (forward=2N, backward=4N) dos
    parâmetros não-embedding + termo quadrático de atenção (12 * L * T * D).
    """
    attn_params_per_layer = cfg.d_model * (
        cfg.n_heads * cfg.head_dim
        + 2 * cfg.n_kv_heads * cfg.head_dim
        + cfg.d_model
    )
    ffn_params_per_layer = 3 * cfg.d_model * cfg.d_ff  # SwiGLU: gate, up, down
    non_emb_params = cfg.n_layers * (attn_params_per_layer + ffn_params_per_layer)
    attn_seq_flops = 12 * cfg.n_layers * cfg.context_length * cfg.d_model
    return 6 * non_emb_params + attn_seq_flops


@torch.no_grad()
def evaluate_memmap_perplexity(
    model: MnemosineLM,
    dataset: TokenMemmapDataset,
    batch_size: int = 16,
    max_blocks: int | None = None,
    device: str | torch.device = "cpu",
) -> EvalReport:
    """Avalia loss e perplexity determinísticas percorrendo blocos sequenciais do memmap."""
    dev = torch.device(device)
    was_training = model.training
    model = model.to(dev)
    model.eval()

    total_blocks = len(dataset) if max_blocks is None else min(len(dataset), max_blocks)
    if total_blocks == 0:
        raise ValueError("Dataset não possui blocos suficientes para avaliação.")

    total_nll = 0.0
    total_tokens = 0

    try:
        for start in range(0, total_blocks, batch_size):
            end = min(start + batch_size, total_blocks)
            pairs = [dataset[i] for i in range(start, end)]
            x = torch.stack([p[0] for p in pairs]).to(dev)
            y = torch.stack([p[1] for p in pairs]).to(dev)

            logits = model(x).logits
            nll = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                y.reshape(-1),
                reduction="sum",
            )
            total_nll += float(nll.item())
            total_tokens += int(y.numel())
    finally:
        if was_training:
            model.train()

    mean_loss = total_nll / total_tokens
    return EvalReport(
        mean_loss=mean_loss,
        perplexity=math.exp(min(mean_loss, 20.0)),
        bits_per_byte=None,
        num_tokens=total_tokens,
    )


@torch.no_grad()
def evaluate_text(
    model: MnemosineLM,
    tokenizer: Tokenizer,
    text: str,
    batch_size: int = 8,
    device: str | torch.device = "cpu",
) -> EvalReport:
    """Avalia loss, perplexidade e bits-per-byte (BPB) sobre uma string UTF-8."""
    dev = torch.device(device)
    was_training = model.training
    model = model.to(dev)
    model.eval()

    token_ids = tokenizer.encode(text)
    if len(token_ids) < 2:
        raise ValueError("Texto produziu menos de 2 tokens para avaliação.")

    ctx = model.config.context_length
    # Divide em janelas sequenciais (incluindo o último bloco parcial, se houver)
    windows_x: list[torch.Tensor] = []
    windows_y: list[torch.Tensor] = []
    pos = 0
    while pos < len(token_ids) - 1:
        end = min(pos + ctx, len(token_ids) - 1)
        windows_x.append(torch.tensor(token_ids[pos:end], dtype=torch.long))
        windows_y.append(torch.tensor(token_ids[pos + 1 : end + 1], dtype=torch.long))
        pos = end

    total_nll = 0.0
    total_tokens = 0

    try:
        # Avalia blocos completos em batch para velocidade
        full_count = sum(1 for w in windows_x if len(w) == ctx)
        for start in range(0, full_count, batch_size):
            end = min(start + batch_size, full_count)
            x = torch.stack(windows_x[start:end]).to(dev)
            y = torch.stack(windows_y[start:end]).to(dev)
            logits = model(x).logits
            nll = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                y.reshape(-1),
                reduction="sum",
            )
            total_nll += float(nll.item())
            total_tokens += int(y.numel())

        # Último bloco parcial (se existir)
        for idx in range(full_count, len(windows_x)):
            x = windows_x[idx].unsqueeze(0).to(dev)
            y = windows_y[idx].unsqueeze(0).to(dev)
            logits = model(x).logits
            nll = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                y.reshape(-1),
                reduction="sum",
            )
            total_nll += float(nll.item())
            total_tokens += int(y.numel())
    finally:
        if was_training:
            model.train()

    mean_loss = total_nll / total_tokens
    num_bytes = len(text.encode("utf-8"))
    bpb = compute_bits_per_byte(mean_loss, num_tokens=total_tokens, num_bytes=num_bytes)

    return EvalReport(
        mean_loss=mean_loss,
        perplexity=math.exp(min(mean_loss, 20.0)),
        bits_per_byte=bpb,
        num_tokens=total_tokens,
        num_bytes=num_bytes,
    )
