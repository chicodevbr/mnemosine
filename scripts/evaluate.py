"""Avalia um checkpoint do MnemosineLM (Perplexity, Bits-per-Byte e estratégias de decodificação).

Uso:
    uv run python scripts/evaluate.py \
        --checkpoint runs/tiny-pt-cpu/best.pt \
        --tokenizer runs/tokenizers/bpe_pt_2048.json \
        --text data/raw/machado_pt.txt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mnemosine.data import TokenMemmapDataset, choose_token_dtype
from mnemosine.eval import (
    compare_decoding_strategies,
    estimate_train_flops_per_token,
    evaluate_memmap_perplexity,
    evaluate_text,
)
from mnemosine.tokenizer import BPETokenizer, CharTokenizer, Tokenizer
from mnemosine.train import load_checkpoint
from mnemosine.utils import get_device


def load_any_tokenizer(path: Path) -> Tokenizer:
    meta = json.loads(path.read_text(encoding="utf-8"))
    tok_type = meta.get("type")
    if tok_type == "bpe":
        return BPETokenizer.load(path)
    if tok_type == "char":
        return CharTokenizer.load(path)
    raise ValueError(f"Tipo de tokenizador desconhecido em {path}: {tok_type!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Avalia checkpoint do MnemosineLM.")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/tiny-pt-cpu/best.pt"))
    parser.add_argument("--tokenizer", type=Path, default=Path("runs/tokenizers/bpe_pt_2048.json"))
    parser.add_argument("--text", type=Path, default=Path("data/raw/machado_pt.txt"))
    parser.add_argument(
        "--val-bin",
        type=Path,
        default=None,
        help="Avalia no val.bin do pipeline (documentos fora do treino); ignora --text.",
    )
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.1,
        help="Avalia apenas os últimos X%% do arquivo (mesma fatia de validação do treino).",
    )
    parser.add_argument(
        "--max-chars", type=int, default=40000, help="Limite de chars p/ avaliação."
    )
    parser.add_argument("--prompt", type=str, default="Uma noite destas,")
    parser.add_argument("--max-new-tokens", type=int, default=40)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    device = get_device(args.device)
    tokenizer = load_any_tokenizer(args.tokenizer)
    model, payload = load_checkpoint(args.checkpoint, device=device)

    if args.val_bin is not None:
        dataset = TokenMemmapDataset(
            bin_path=args.val_bin,
            context_length=model.config.context_length,
            dtype=choose_token_dtype(model.config.vocab_size),
        )
        report = evaluate_memmap_perplexity(model, dataset, max_blocks=200, device=device)
    else:
        full_text = args.text.read_text(encoding="utf-8")
        split_idx = int(len(full_text) * (1.0 - args.val_fraction))
        eval_slice = full_text[split_idx : split_idx + args.max_chars]
        report = evaluate_text(model, tokenizer, eval_slice, device=device)
    flops_tok = estimate_train_flops_per_token(model.config)

    print(f"=== Avaliação ({args.checkpoint} | step={payload['step']}) ===")
    print(f"Parâmetros        : {model.count_parameters():,}")
    print(f"FLOPs/token treino: {flops_tok / 1e6:.2f} MFLOPs")
    bytes_info = f" ({report.num_bytes:,} bytes)" if report.num_bytes else ""
    print(f"Tokens avaliados  : {report.num_tokens:,}{bytes_info}")
    print(f"Mean Loss (nats)  : {report.mean_loss:.4f}")
    print(f"Perplexity (PPL)  : {report.perplexity:.2f}")
    if report.bits_per_byte is not None:
        print(f"Bits-per-Byte     : {report.bits_per_byte:.4f} bits/byte")

    print(f"\n=== Comparação de decodificação (prompt={args.prompt!r}) ===")
    samples = compare_decoding_strategies(
        model=model,
        tokenizer=tokenizer,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        device=device,
    )
    for strategy, text in samples.items():
        preview = text.replace("\n", "\\n")
        print(f"\n[{strategy}]\n{preview}")


if __name__ == "__main__":
    main()
