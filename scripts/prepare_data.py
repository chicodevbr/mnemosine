"""Pré-tokeniza um corpus UTF-8 em português para arquivos binários (train.bin / val.bin).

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

from mnemosine.data import prepare_binary_dataset
from mnemosine.tokenizer import BPETokenizer, CharTokenizer, Tokenizer


def load_any_tokenizer(path: Path) -> Tokenizer:
    meta = json.loads(path.read_text(encoding="utf-8"))
    tok_type = meta.get("type")
    if tok_type == "bpe":
        return BPETokenizer.load(path)
    if tok_type == "char":
        return CharTokenizer.load(path)
    raise ValueError(f"Tipo de tokenizador desconhecido em {path}: {tok_type!r}")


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
    parser.add_argument("--val-fraction", type=float, default=0.1)
    args = parser.parse_args()

    tokenizer = load_any_tokenizer(args.tokenizer)
    print(f"Tokenizador carregado: {args.tokenizer} (vocab_size={tokenizer.vocab_size})")
    print(f"Tokenizando {args.input}...")

    t0 = time.perf_counter()
    stats = prepare_binary_dataset(
        text_path=args.input,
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
