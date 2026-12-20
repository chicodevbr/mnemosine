"""Preparação de dados pré-tokenizados e leitura eficiente com numpy.memmap."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from mnemosine.tokenizer.base import Tokenizer


def choose_token_dtype(vocab_size: int) -> np.dtype[np.unsignedinteger]:
    """Usa uint16 até 65.535 tokens (metade do espaço em disco/RAM) ou uint32 acima disso."""
    return np.dtype(np.uint16 if vocab_size <= np.iinfo(np.uint16).max else np.uint32)


def prepare_binary_dataset(
    text_path: str | Path,
    tokenizer: Tokenizer,
    train_out: str | Path,
    val_out: str | Path,
    val_fraction: float = 0.1,
) -> dict[str, int | str]:
    """Tokeniza um arquivo UTF-8 e grava `train.bin` e `val.bin` em formato binário compacto."""
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction ({val_fraction}) deve estar entre 0 e 1.")

    text = Path(text_path).read_text(encoding="utf-8")
    split_idx = int(len(text) * (1.0 - val_fraction))
    train_text = text[:split_idx]
    val_text = text[split_idx:]

    dtype = choose_token_dtype(tokenizer.vocab_size)
    train_ids = np.asarray(tokenizer.encode(train_text), dtype=dtype)
    val_ids = np.asarray(tokenizer.encode(val_text), dtype=dtype)

    train_path = Path(train_out)
    val_path = Path(val_out)
    train_path.parent.mkdir(parents=True, exist_ok=True)
    val_path.parent.mkdir(parents=True, exist_ok=True)

    train_ids.tofile(train_path)
    val_ids.tofile(val_path)

    return {
        "train_tokens": int(train_ids.size),
        "val_tokens": int(val_ids.size),
        "dtype": str(dtype),
    }


class TokenMemmapDataset:
    """Dataset de tokens mapeado em memória (memmap) para pré-treinamento autoregressivo.

    Cada janela produz:
        x = tokens[i : i + context_length]
        y = tokens[i + 1 : i + 1 + context_length]
    """

    def __init__(
        self,
        bin_path: str | Path,
        context_length: int,
        dtype: np.dtype[np.unsignedinteger] | type[np.unsignedinteger] = np.uint16,
    ) -> None:
        self.bin_path = Path(bin_path)
        if not self.bin_path.exists():
            raise FileNotFoundError(f"Arquivo binário não encontrado: {self.bin_path}")
        self.context_length = context_length
        self.dtype = np.dtype(dtype)
        self.data = np.memmap(self.bin_path, dtype=self.dtype, mode="r")

        if len(self.data) <= context_length:
            raise ValueError(
                f"Arquivo {self.bin_path} tem apenas {len(self.data)} tokens, "
                f"insuficiente para context_length={context_length}."
            )

    @property
    def num_tokens(self) -> int:
        return int(len(self.data))

    def __len__(self) -> int:
        """Número de blocos contíguos não sobrepostos (útil para avaliação determinística)."""
        return (len(self.data) - 1) // self.context_length

    def __getitem__(self, block_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = block_idx * self.context_length
        end = start + self.context_length
        x = torch.from_numpy(np.asarray(self.data[start:end], dtype=np.int64))
        y = torch.from_numpy(np.asarray(self.data[start + 1 : end + 1], dtype=np.int64))
        return x, y

    def sample_batch(
        self,
        batch_size: int,
        device: torch.device,
        rng: np.random.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Amostra `batch_size` janelas aleatórias contíguas do arquivo memmap."""
        max_start = len(self.data) - self.context_length
        if rng is not None:
            starts = rng.integers(0, max_start, size=batch_size)
        else:
            starts = np.random.randint(0, max_start, size=batch_size)

        x_np = np.stack([self.data[i : i + self.context_length] for i in starts]).astype(np.int64)
        y_np = np.stack([self.data[i + 1 : i + 1 + self.context_length] for i in starts]).astype(
            np.int64
        )

        x = torch.from_numpy(x_np)
        y = torch.from_numpy(y_np)
        if device.type == "cuda":
            return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(
                device, non_blocking=True
            )
        return x.to(device), y.to(device)
