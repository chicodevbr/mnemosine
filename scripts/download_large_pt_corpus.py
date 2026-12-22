"""Baixa por streaming um corpus grande (ou mistura de fontes) em português via Hugging Face.

Ideal para pré-treinar modelos de 33,5M (`configs/small_pt_gpu.yaml`) ou 123M
(`configs/medium_pt_a100.yaml`) em GPU sem precisar baixar dumps inteiros.

Fontes abertas suportadas:
- `wikipedia`  : wikimedia/wikipedia (20231101.pt) — português enciclopédico limpo
- `fineweb2`   : HuggingFaceFW/fineweb-2 (por_Latn) — web filtrada moderna em PT-BR
- `tinystories`: DominuZ/TinyStories-pt-BR — histórias curtas em PT-BR

Exemplos de uso:
    # Fonte única
    python scripts/download_large_pt_corpus.py --source wikipedia --target-mb 150

    # Mistura intercalada (1 GB: 700 MB FineWeb-2 PT + 300 MB Wikipedia PT)
    python scripts/download_large_pt_corpus.py \
        --mix fineweb2:700 wikipedia:300 \
        --output data/raw/mix_pt.txt
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from collections.abc import Iterator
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


def parse_mix_specs(mix_args: list[str]) -> list[tuple[str, float]]:
    """Converte argumentos 'fonte:MB' (ex.: 'fineweb2:700') em lista validada."""
    parsed: list[tuple[str, float]] = []
    for item in mix_args:
        if ":" not in item:
            raise ValueError(f"Formato inválido em --mix: {item!r}. Use 'fonte:MB'.")
        name, mb_str = item.split(":", 1)
        if name not in SOURCES:
            raise ValueError(f"Fonte desconhecida {name!r}. Opções: {sorted(SOURCES.keys())}")
        mb = float(mb_str)
        if mb <= 0:
            raise ValueError(f"MB deve ser > 0 em {item!r}.")
        parsed.append((name, mb))
    return parsed


def _open_stream(source_name: str, load_dataset_fn: Any) -> Iterator[dict[str, Any]]:
    spec = SOURCES[source_name]
    ds_kwargs: dict[str, Any] = {"split": spec["split"], "streaming": True}
    if spec["config"] is not None:
        ds = load_dataset_fn(str(spec["repo"]), str(spec["config"]), **ds_kwargs)
    else:
        ds = load_dataset_fn(str(spec["repo"]), **ds_kwargs)
    return iter(ds)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Baixa corpus grande (ou mistura de fontes) em português por streaming."
    )
    parser.add_argument(
        "--source",
        choices=sorted(SOURCES.keys()),
        default="wikipedia",
        help="Fonte única (ignorada se --mix for usado).",
    )
    parser.add_argument(
        "--target-mb",
        type=float,
        default=120.0,
        help="Tamanho alvo em MB quando usado com --source (padrão: 120 MB).",
    )
    parser.add_argument(
        "--mix",
        nargs="+",
        default=None,
        help="Mistura intercalada 'fonte:MB' (ex.: --mix fineweb2:700 wikipedia:300).",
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
        help="Arquivo de saída (padrão: data/raw/<source>_pt.txt ou data/raw/mix_pt.txt).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Baixa novamente mesmo que o arquivo de saída já exista.",
    )
    args = parser.parse_args()

    if args.mix:
        plan = parse_mix_specs(args.mix)
        default_out = Path("data/raw/mix_pt.txt")
    else:
        plan = [(args.source, args.target_mb)]
        default_out = Path(f"data/raw/{args.source}_pt.txt")

    output_path = args.output or default_out
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total_target_bytes = int(sum(mb for _, mb in plan) * 1024 * 1024)

    if (
        not args.force
        and output_path.exists()
        and output_path.stat().st_size >= int(total_target_bytes * 0.98)
    ):
        existing_mb = output_path.stat().st_size / (1024 * 1024)
        print(
            f"Arquivo já existe em {output_path} ({existing_mb:.1f} MB). "
            "Pulando download (use --force para baixar de novo).",
            flush=True,
        )
        return

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "Biblioteca `datasets` não instalada. Instale com: "
            "uv sync --extra hf (ou pip install -e \".[hf]\")"
        ) from exc

    plan_desc = ", ".join(f"{name}={mb:.0f}MB" for name, mb in plan)
    print(f"Iniciando streaming ({plan_desc}) -> {output_path}", flush=True)

    # Estado por fonte para intercalar proporcionalmente ao alvo de cada uma
    streams: dict[str, Iterator[dict[str, Any]]] = {
        name: _open_stream(name, load_dataset) for name, _ in plan
    }
    targets: dict[str, int] = {name: int(mb * 1024 * 1024) for name, mb in plan}
    written: dict[str, int] = {name: 0 for name, _ in plan}
    docs_by_source: dict[str, int] = {name: 0 for name, _ in plan}
    active = [name for name, _ in plan]

    total_written = 0
    total_docs = 0
    sep = "\n\n<|eos|>\n\n"
    sep_bytes = len(sep.encode("utf-8"))

    with (
        output_path.open("w", encoding="utf-8") as fout,
        tqdm(total=total_target_bytes, unit="B", unit_scale=True, desc="corpus-pt") as pbar,
    ):
        while active:
            # Escolhe sempre a fonte ativa com menor fração concluída (intercalação balanceada!)
            src = min(active, key=lambda s: written[s] / targets[s])
            spec = SOURCES[src]
            try:
                row = next(streams[src])
            except StopIteration:
                active.remove(src)
                continue

            doc = clean_document(extract_text(row, spec["text_field"]))
            if len(doc) < args.min_chars:
                continue

            if total_docs > 0:
                fout.write(sep)
                total_written += sep_bytes
                pbar.update(sep_bytes)

            fout.write(doc)
            doc_bytes = len(doc.encode("utf-8"))
            written[src] += doc_bytes
            docs_by_source[src] += 1
            total_written += doc_bytes
            total_docs += 1
            pbar.update(doc_bytes)

            if written[src] >= targets[src]:
                active.remove(src)

        fout.write("\n")

    final_mb = output_path.stat().st_size / (1024 * 1024)
    breakdown = " | ".join(
        f"{name}: {docs_by_source[name]:,} docs ({written[name] / (1024**2):.1f} MB)"
        for name, _ in plan
    )
    print(
        f"\nConcluído! {total_docs:,} documentos salvos em {output_path} ({final_mb:.1f} MB).\n"
        f"Composição: {breakdown}",
        flush=True,
    )
    sys.stdout.flush()
    sys.stderr.flush()
    # Evita deadlock no encerramento do Python com threads de prefetch do streaming HF/fsspec
    os._exit(0)


if __name__ == "__main__":
    main()
