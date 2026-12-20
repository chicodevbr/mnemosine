"""Baixa por streaming um corpus grande em português via Hugging Face `datasets`.

Ideal para pré-treinar o modelo de 33,5M parâmetros (`configs/small_pt_gpu.yaml`)
em GPU (ex.: Google Colab A100 / L4 / T4) sem precisar baixar dumps inteiros de
dezenas de gigabytes.

Fontes abertas suportadas (`--source`):
- `wikipedia`  : wikimedia/wikipedia (20231101.pt) — português enciclopédico limpo
- `fineweb2`   : HuggingFaceFW/fineweb-2 (por_Latn) — web filtrada em português
- `tinystories`: DominuZ/TinyStories-pt-BR — histórias curtas em PT-BR (gera texto
                 muito fluente rapidamente mesmo em modelos pequenos!)

Requisito extra:
    pip install datasets

Uso:
    python scripts/download_large_pt_corpus.py --source wikipedia --target-mb 150
    python scripts/download_large_pt_corpus.py --source tinystories --target-mb 100
    python scripts/download_large_pt_corpus.py --source fineweb2 --target-mb 200
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Any

from tqdm import tqdm

SOURCES: dict[str, dict[str, str | None]] = {
    "wikipedia": {
        "repo": "wikimedia/wikipedia",
        "config": "20231101.pt",
        "split": "train",
        "text_field": "text",
    },
    "fineweb2": {
        "repo": "HuggingFaceFW/fineweb-2",
        "config": "por_Latn",
        "split": "train",
        "text_field": "text",
    },
    "tinystories": {
        "repo": "DominuZ/TinyStories-pt-BR",
        "config": None,
        "split": "train",
        "text_field": None,  # detectado automaticamente
    },
}


def extract_text(row: dict[str, Any], preferred_field: str | None) -> str:
    """Extrai o campo textual de um registro do dataset."""
    if preferred_field and isinstance(row.get(preferred_field), str):
        return row[preferred_field]
    for candidate in ("text", "story", "content", "texto", "historia"):
        val = row.get(candidate)
        if isinstance(val, str) and val.strip():
            return val
    for val in row.values():
        if isinstance(val, str) and len(val.strip()) > 20:
            return val
    return ""


def clean_document(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Baixa corpus grande em português por streaming (Hugging Face)."
    )
    parser.add_argument(
        "--source",
        choices=sorted(SOURCES.keys()),
        default="wikipedia",
        help="Fonte de dados em português.",
    )
    parser.add_argument(
        "--target-mb",
        type=float,
        default=120.0,
        help="Tamanho alvo aproximado do arquivo de texto em MB (padrão: 120 MB).",
    )
    parser.add_argument(
        "--min-chars",
        type=int,
        default=120,
        help="Ignora documentos muito curtos abaixo deste limite.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Arquivo de saída (padrão: data/raw/<source>_pt.txt).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Baixa novamente mesmo que o arquivo de saída já exista.",
    )
    args = parser.parse_args()

    spec = SOURCES[args.source]
    output_path = args.output or Path(f"data/raw/{args.source}_pt.txt")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    target_bytes = int(args.target_mb * 1024 * 1024)

    if not args.force and output_path.exists() and output_path.stat().st_size >= target_bytes:
        existing_mb = output_path.stat().st_size / (1024 * 1024)
        print(
            f"Arquivo já existe em {output_path} ({existing_mb:.1f} MB). "
            "Pulando download (use --force para baixar de novo)."
        )
        return

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "Biblioteca `datasets` não instalada. Instale com: pip install datasets"
        ) from exc

    print(
        f"Iniciando streaming de '{args.source}' ({spec['repo']}, config={spec['config']}) "
        f"-> alvo {args.target_mb:.1f} MB em {output_path}"
    )

    ds_kwargs: dict[str, Any] = {"split": spec["split"], "streaming": True}
    if spec["config"] is not None:
        stream = load_dataset(str(spec["repo"]), str(spec["config"]), **ds_kwargs)
    else:
        stream = load_dataset(str(spec["repo"]), **ds_kwargs)

    written_bytes = 0
    num_docs = 0
    sep = "\n\n<|eos|>\n\n"
    sep_bytes = len(sep.encode("utf-8"))

    with (
        output_path.open("w", encoding="utf-8") as fout,
        tqdm(total=target_bytes, unit="B", unit_scale=True, desc=args.source) as pbar,
    ):
        for row in stream:
            doc = clean_document(extract_text(row, spec["text_field"]))
            if len(doc) < args.min_chars:
                continue

            if num_docs > 0:
                fout.write(sep)
                written_bytes += sep_bytes
                pbar.update(sep_bytes)

            fout.write(doc)
            doc_bytes = len(doc.encode("utf-8"))
            written_bytes += doc_bytes
            num_docs += 1
            pbar.update(doc_bytes)

            if written_bytes >= target_bytes:
                break

        fout.write("\n")

    final_mb = output_path.stat().st_size / (1024 * 1024)
    print(
        f"\nConcluído! {num_docs:,} documentos salvos em {output_path} ({final_mb:.1f} MB).",
        flush=True,
    )
    sys.stdout.flush()
    sys.stderr.flush()
    # Evita deadlock no encerramento do Python com threads de prefetch do streaming HF/fsspec
    os._exit(0)


if __name__ == "__main__":
    main()
