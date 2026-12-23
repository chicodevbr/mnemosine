"""Monta o dataset do flywheel: feedback aprovado + replay -> JSONL de SFT.

Uso:
    python scripts/curate_feedback.py \
        --feedback runs/feedback/feedback.jsonl \
        --replay runs/feedback/replay_sft.jsonl \
        --replay-ratio 1.0 \
        --output runs/feedback/flywheel_sft.jsonl

Depois treine um LoRA candidato (minutos de GPU) e compare na suíte fixa
antes de promover qualquer coisa:

    python -u scripts/sft_pt.py \
        --checkpoint <sft_best.pt atual> --tokenizer <tokenizer.json> \
        --jsonl runs/feedback/flywheel_sft.jsonl \
        --output-dir runs/feedback/candidato \
        --epochs 2 --learning-rate 5e-5 --use-lora --lora-rank 16 \
        --evals-per-epoch 2 --dtype bfloat16
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mnemosine.posttrain.feedback import (
    build_flywheel_dataset,
    load_feedback_examples,
    write_sft_jsonl,
)
from mnemosine.posttrain.sft import SFTExample


def load_replay(path: Path | None) -> list[SFTExample]:
    if path is None:
        return []
    examples: list[SFTExample] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        prompt = str(row.get("prompt") or "").strip()
        response = str(row.get("response") or "").strip()
        if prompt and response:
            examples.append(SFTExample(prompt=prompt, response=response))
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description="Curadoria do flywheel de feedback.")
    parser.add_argument("--feedback", type=Path, required=True, help="JSONL de feedback.")
    parser.add_argument(
        "--replay",
        type=Path,
        default=None,
        help="JSONL de exemplos antigos do SFT (anti-esquecimento).",
    )
    parser.add_argument("--replay-ratio", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("runs/feedback/flywheel_sft.jsonl"))
    args = parser.parse_args()

    feedback, load_stats = load_feedback_examples(args.feedback)
    replay = load_replay(args.replay)
    dataset, stats = build_flywheel_dataset(
        feedback, replay, replay_ratio=args.replay_ratio, seed=args.seed
    )
    if not dataset:
        raise SystemExit(
            "Nenhum exemplo aprovado no feedback. Registros precisam de "
            "rating>0 ou verified=true, source conhecida e private!=true."
        )
    write_sft_jsonl(dataset, args.output)
    print(f"Feedback: {load_stats} | mistura: {stats}")
    print(f"Dataset do flywheel salvo em: {args.output} ({len(dataset):,} exemplos)")
    if not replay:
        print(
            "AVISO: sem replay. Um LoRA só com feedback novo tende a degradar "
            "o resto; guarde uma amostra do SFT original para replay."
        )


if __name__ == "__main__":
    main()
