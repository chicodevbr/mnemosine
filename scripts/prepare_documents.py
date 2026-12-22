"""Prepara train.bin/val.bin a partir de documentos (JSONL), com dedup e packing EOS.

Cada linha do JSONL é um documento: {"text": "..."} (campo configurável).
Várias fontes podem ser misturadas repetindo --input nome=caminho.jsonl;
as estatísticas da receita (documentos/tokens por fonte, duplicados e
filtrados) são gravadas em JSON ao lado dos .bin.

Uso:
    uv run python scripts/prepare_documents.py \
        --input fineweb2=data/raw/fineweb2_pt.jsonl \
        --input wikipedia=data/raw/wikipedia_pt.jsonl \
        --tokenizer runs/tokenizers/bpe_pt_16384.json \
        --val-fraction 0.005
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Iterator
from pathlib import Path

from tqdm import tqdm

from mnemosine.data import PipelineStats, prepare_document_dataset
from mnemosine.tokenizer import BPETokenizer, CharTokenizer, Tokenizer


def load_any_tokenizer(path: Path) -> Tokenizer:
    meta = json.loads(path.read_text(encoding="utf-8"))
    tok_type = meta.get("type")
    if tok_type == "bpe":
        return BPETokenizer.load(path)
    if tok_type == "char":
        return CharTokenizer.load(path)
    raise ValueError(f"Tipo de tokenizador desconhecido em {path}: {tok_type!r}")


def iter_jsonl_documents(path: Path, text_field: str) -> Iterator[str]:
    with path.open(encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            text = row.get(text_field)
            if isinstance(text, str) and text.strip():
                yield text


def iter_text_documents(path: Path) -> Iterator[str]:
    """Lê .txt no formato do download_large_pt_corpus.py (docs separados por <|eos|>)."""
    buffer = ""
    sep = "\n\n<|eos|>\n\n"
    with path.open(encoding="utf-8") as fin:
        while chunk := fin.read(1024 * 1024):
            buffer += chunk
            while sep in buffer:
                doc, buffer = buffer.split(sep, 1)
                if doc.strip():
                    yield doc
    if buffer.strip():
        yield buffer


def iter_documents(path: Path, text_field: str) -> Iterator[str]:
    if path.suffix == ".jsonl":
        yield from iter_jsonl_documents(path, text_field)
    else:
        yield from iter_text_documents(path)


def parse_source(spec: str) -> tuple[str, Path]:
    name, sep, raw_path = spec.partition("=")
    if not sep:
        path = Path(spec)
        return path.stem, path
    return name, Path(raw_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Tokeniza documentos JSONL com dedup, filtro e packing EOS."
    )
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        help="Fonte nome=caminho (.jsonl ou .txt com <|eos|> entre docs); repetível.",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=Path("runs/tokenizers/bpe_pt_16384.json"),
    )
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--train-out", type=Path, default=Path("data/processed/train.bin"))
    parser.add_argument("--val-out", type=Path, default=Path("data/processed/val.bin"))
    parser.add_argument("--val-fraction", type=float, default=0.005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-chars", type=int, default=200)
    parser.add_argument("--min-alpha-ratio", type=float, default=0.6)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1,
                        help="Processos para codificação BPE em paralelo.")
    args = parser.parse_args()

    tokenizer = load_any_tokenizer(args.tokenizer)
    print(f"Tokenizador carregado: {args.tokenizer} (vocab_size={tokenizer.vocab_size})")

    stats: PipelineStats | None = None
    seen_hashes: set[str] = set()
    t0 = time.perf_counter()
    for spec in args.input:
        name, path = parse_source(spec)
        print(f"Processando fonte {name!r}: {path}", flush=True)
        docs_iter = tqdm(
            iter_documents(path, args.text_field),
            desc=f"Prep {name}",
            unit="doc",
            mininterval=1.0,
        )
        stats = prepare_document_dataset(
            docs_iter,
            tokenizer,
            args.train_out,
            args.val_out,
            val_fraction=args.val_fraction,
            seed=args.seed,
            min_chars=args.min_chars,
            min_alpha_ratio=args.min_alpha_ratio,
            source_name=name,
            stats=stats,
            seen_hashes=seen_hashes,
            n_workers=args.workers,
        )

    assert stats is not None
    elapsed = time.perf_counter() - t0
    stats_path = args.train_out.parent / "data_recipe.json"
    stats_path.write_text(
        json.dumps(stats.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"Concluído em {elapsed:.2f}s | documentos mantidos={stats.documents_kept:,} "
        f"(duplicados={stats.duplicates_dropped:,}, filtrados={stats.filtered_dropped:,}) | "
        f"train={stats.train_tokens:,} tokens | val={stats.val_tokens:,} tokens"
    )
    if stats.val_tokens == 0:
        print(
            "[aviso] Nenhum documento caiu na validação (val_tokens=0). "
            "Para corpora pequenos, aumente --val-fraction (ex.: 0.05)."
        )
    print(f"Receita de dados gravada em {stats_path}")


if __name__ == "__main__":
    main()
