"""Treina e compara CharTokenizer vs BPETokenizer em um corpus em português.

Uso:
    uv run python scripts/train_tokenizer.py --input data/raw/machado_pt.txt --vocab-size 2048
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from mnemosine.tokenizer import BPETokenizer, CharTokenizer


def load_train_val_slices(
    path: Path,
    max_train_chars: int,
    max_val_chars: int,
    stream_threshold_bytes: int = 20_000_000,
) -> tuple[str, str]:
    """Carrega fatias de treino e validação sem ler arquivos multi-GB inteiros na RAM."""
    file_size = path.stat().st_size
    if file_size > stream_threshold_bytes and file_size > (max_train_chars + max_val_chars) * 4:
        with path.open("r", encoding="utf-8") as fh:
            train_text = fh.read(max_train_chars)
        tail_bytes = max_val_chars * 4
        with path.open("rb") as fh:
            fh.seek(max(0, file_size - tail_bytes))
            raw_tail = fh.read()
        # Ignora eventual byte quebrado de caractere UTF-8 no início do seek
        val_text = raw_tail.decode("utf-8", errors="ignore")[-max_val_chars:]
        return train_text, val_text

    full_text = path.read_text(encoding="utf-8")
    split_idx = int(len(full_text) * 0.9)
    train_text = full_text[:split_idx][:max_train_chars]
    val_text = full_text[split_idx:][:max_val_chars]
    return train_text, val_text


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina e avalia tokenizadores em PT-BR.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/machado_pt.txt"),
        help="Arquivo de texto UTF-8 para treino.",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=2048,
        help="Tamanho alvo do vocabulário para o BPETokenizer.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/tokenizers"),
        help="Diretório onde os tokenizadores JSON serão salvos.",
    )
    parser.add_argument(
        "--max-train-chars",
        type=int,
        default=5_000_000,
        help="Limite de caracteres usados para aprender merges BPE (acelera corpora grandes).",
    )
    parser.add_argument(
        "--max-val-chars",
        type=int,
        default=500_000,
        help="Limite de caracteres de validação usados no benchmark.",
    )
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(
            f"Arquivo {args.input} não encontrado. Rode primeiro: "
            "uv run python scripts/download_pt_corpus.py"
        )

    train_text, val_text = load_train_val_slices(
        args.input,
        max_train_chars=args.max_train_chars,
        max_val_chars=args.max_val_chars,
    )
    val_bytes = len(val_text.encode("utf-8"))

    print(
        f"Corpus: {args.input} | treino={len(train_text):,} chars | "
        f"validação={len(val_text):,} chars ({val_bytes:,} bytes)\n"
    )

    # 1. CharTokenizer
    t0 = time.perf_counter()
    char_tok = CharTokenizer.train(train_text)
    t_char = time.perf_counter() - t0
    char_val_ids = char_tok.encode(val_text)
    char_tok.save(args.output_dir / "char_pt.json")

    # 2. BPETokenizer
    t0 = time.perf_counter()
    bpe_tok = BPETokenizer.train(train_text, vocab_size=args.vocab_size, show_progress=True)
    t_bpe = time.perf_counter() - t0
    bpe_val_ids = bpe_tok.encode(val_text)
    bpe_tok.save(args.output_dir / f"bpe_pt_{args.vocab_size}.json")

    # Verificação de reconstrução exata no BPE
    assert bpe_tok.decode(bpe_val_ids) == val_text, "Falha na reconstrução sem perda do BPE!"

    print("=== Comparação na Validação (10% held-out) ===")
    print(
        f"CharTokenizer | vocab={char_tok.vocab_size:5d} | tokens={len(char_val_ids):7,d} | "
        f"bytes/token={val_bytes / len(char_val_ids):.2f} | tempo treino={t_char:.2f}s"
    )
    print(
        f"BPETokenizer  | vocab={bpe_tok.vocab_size:5d} | tokens={len(bpe_val_ids):7,d} | "
        f"bytes/token={val_bytes / len(bpe_val_ids):.2f} | tempo treino={t_bpe:.2f}s"
    )
    reduction = (1.0 - len(bpe_val_ids) / len(char_val_ids)) * 100.0
    print(f"Redução de sequência (BPE vs Char): {reduction:.1f}%\n")

    print("=== Exemplos de segmentação em português (BPE) ===")
    samples = [
        "Uma noite destas, vindo da cidade para o Engenho Novo, encontrei um amigo.",
        "A inteligência artificial aprende representações extraordinariamente ricas em português!",
        "Coração, compreensão, ação e pão: acentuação preservada sem perda (2026).",
    ]
    for sample in samples:
        pieces = bpe_tok.tokenize(sample)
        print(f"Texto  ({len(sample):2d} chars): {sample}")
        print(f"Tokens ({len(pieces):2d} toks ): {pieces}\n")

    print("=== Primeiros 25 tokens aprendidos pelo BPE (IDs 256..280) ===")
    upper = min(281, bpe_tok.vocab_size)
    first_learned = [f"{i}:{bpe_tok.token_str(i)!r}" for i in range(256, upper)]
    print(", ".join(first_learned))


if __name__ == "__main__":
    main()
