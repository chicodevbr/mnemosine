"""Gera texto em português a partir de um checkpoint treinado do MnemosineLM.

Uso:
    uv run python scripts/generate.py \
        --checkpoint runs/tiny-pt-cpu/best.pt \
        --tokenizer runs/tokenizers/bpe_pt_2048.json \
        --prompt "Uma noite destas,"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from mnemosine.tokenizer import BPETokenizer, CharTokenizer, Tokenizer
from mnemosine.train import load_checkpoint
from mnemosine.utils import get_device, seed_everything


def load_any_tokenizer(path: Path) -> Tokenizer:
    meta = json.loads(path.read_text(encoding="utf-8"))
    tok_type = meta.get("type")
    if tok_type == "bpe":
        return BPETokenizer.load(path)
    if tok_type == "char":
        return CharTokenizer.load(path)
    raise ValueError(f"Tipo de tokenizador desconhecido em {path}: {tok_type!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera texto com um checkpoint do MnemosineLM.")
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/tiny-pt-cpu/best.pt"))
    parser.add_argument("--tokenizer", type=Path, default=Path("runs/tokenizers/bpe_pt_2048.json"))
    parser.add_argument("--prompt", type=str, default="Uma noite destas,")
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    seed_everything(args.seed)
    device = get_device(args.device)
    tokenizer = load_any_tokenizer(args.tokenizer)
    model, payload = load_checkpoint(args.checkpoint, device=device)

    prompt_ids = tokenizer.encode(args.prompt)
    if not prompt_ids:
        raise ValueError("Prompt produziu sequência vazia de tokens.")

    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    eos_id = tokenizer.special_tokens.get("<|eos|>")

    output_ids = model.generate(
        input_ids=input_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        eos_token_id=eos_id,
        use_cache=True,
    )

    generated_text = tokenizer.decode(output_ids[0].tolist())
    print(f"[checkpoint step={payload['step']} | best_val_loss={payload.get('best_val_loss')}]")
    print("-" * 60)
    print(generated_text)
    print("-" * 60)


if __name__ == "__main__":
    main()
