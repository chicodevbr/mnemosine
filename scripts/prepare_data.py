"""Pré-tokeniza um corpus UTF-8 em português para arquivos binários (train.bin / val.bin).

Processa o arquivo em blocos (streaming) com barra de progresso para lidar com
corpora de dezenas ou centenas de megabytes sem estourar a RAM.

Uso:
    uv run python scripts/prepare_data.py \
        --input data/raw/machado_pt.txt \
        --tokenizer runs/tokenizers/bpe_pt_2048.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from tqdm import tqdm

from mnemosine.data import choose_token_dtype
from mnemosine.tokenizer import BPETokenizer, CharTokenizer, Tokenizer


def load_any_tokenizer(path: Path) -> Tokenizer:
    meta = json.loads(path.read_text(encoding="utf-8"))
    tok_type = meta.get("type")
    if tok_type == "bpe":
        return BPETokenizer.load(path)
    if tok_type == "char":
        return CharTokenizer.load(path)
    raise ValueError(f"Tipo de tokenizador desconhecido em {path}: {tok_type!r}")


def encode_file_streaming(
    input_path: Path,
    tokenizer: Tokenizer,
    train_out: Path,
    val_out: Path,
    val_fraction: float = 0.05,
    chunk_bytes: int = 2 * 1024 * 1024,
) -> dict[str, int | str]:
    """Tokeniza um arquivo texto grande por blocos gravando direto em train.bin / val.bin."""
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction ({val_fraction}) deve estar entre 0 e 1.")

    total_bytes = input_path.stat().st_size
    split_byte = int(total_bytes * (1.0 - val_fraction))
    dtype = choose_token_dtype(tokenizer.vocab_size)

    train_out.parent.mkdir(parents=True, exist_ok=True)
    val_out.parent.mkdir(parents=True, exist_ok=True)

    train_tokens = 0
    val_tokens = 0
    bytes_read = 0

    with (
        input_path.open("r", encoding="utf-8") as fin,
        train_out.open("wb") as f_train,
        val_out.open("wb") as f_val,
        tqdm(total=total_bytes, unit="B", unit_scale=True, desc="Tokenizando") as pbar,
    ):
        while True:
            lines = fin.readlines(chunk_bytes)
            if not lines:
                break
            chunk_text = "".join(lines)
            chunk_len_bytes = len(chunk_text.encode("utf-8"))
            ids = np.asarray(tokenizer.encode(chunk_text), dtype=dtype)

            if bytes_read + chunk_len_bytes <= split_byte:
                ids.tofile(f_train)
                train_tokens += int(ids.size)
            elif bytes_read >= split_byte:
                ids.tofile(f_val)
                val_tokens += int(ids.size)
            else:
                # Bloco na fronteira train/val: divide por proporção de caracteres
                ratio = (split_byte - bytes_read) / max(1, chunk_len_bytes)
                cut = int(len(chunk_text) * ratio)
                ids_tr = np.asarray(tokenizer.encode(chunk_text[:cut]), dtype=dtype)
                ids_va = np.asarray(tokenizer.encode(chunk_text[cut:]), dtype=dtype)
                ids_tr.tofile(f_train)
                ids_va.tofile(f_val)
                train_tokens += int(ids_tr.size)
                val_tokens += int(ids_va.size)

            bytes_read += chunk_len_bytes
            pbar.update(chunk_len_bytes)

    return {
        "train_tokens": train_tokens,
        "val_tokens": val_tokens,
        "dtype": str(dtype),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Pré-tokeniza corpus PT-BR para memmap (.bin).")
    parser.add_argument("--input", type=Path, default=Path("data/raw/machado_pt.txt"))
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("runs/tokenizers/bpe_pt_2048.json"),
    )
    parser.add_argument("--train-out", type=Path, default=Path("data/processed/train.bin"))
    parser.add_argument("--val-out", type=Path, default=Path("data/processed/val.bin"))
    parser.add_argument("--val-fraction", type=float, default=0.05)
    args = parser.parse_args()

    tokenizer = load_any_tokenizer(args.tokenizer)
    print(f"Tokenizador carregado: {args.tokenizer} (vocab_size={tokenizer.vocab_size})")
    print(f"Tokenizando {args.input}...")

    t0 = time.perf_counter()
    stats = encode_file_streaming(
        input_path=args.input,
        tokenizer=tokenizer,
        train_out=args.train_out,
        val_out=args.val_out,
        val_fraction=args.val_fraction,
    )
    elapsed = time.perf_counter() - t0

    print(
        f"Concluído em {elapsed:.2f}s | dtype={stats['dtype']} | "
        f"train={stats['train_tokens']:,} tokens ({args.train_out}) | "
        f"val={stats['val_tokens']:,} tokens ({args.val_out})"
    )


if __name__ == "__main__":
    main()
