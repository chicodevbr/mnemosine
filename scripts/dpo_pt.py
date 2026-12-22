"""Executa alinhamento DPO real em português sobre um checkpoint SFT (`sft_best.pt`).

Usa pares de preferência `(instruction, chosen_response, rejected_response)` do
dataset aberto `nicholasKluge/reward-aira-dataset` (split `portuguese`) ou um JSONL local.

Uso:
    python -u scripts/dpo_pt.py \
        --checkpoint /content/drive/MyDrive/mnemosine_runs/medium-pt-125m/sft_best.pt \
        --tokenizer /content/drive/MyDrive/mnemosine_runs/medium-pt-125m/tokenizer.json \
        --output-dir /content/drive/MyDrive/mnemosine_runs/medium-pt-125m \
        --max-examples 6000 \
        --epochs 2 \
        --use-lora \
        --dtype bfloat16
"""

from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path
from typing import Any

import torch

from mnemosine.posttrain import (
    DPOConfig,
    DPOPreference,
    apply_lora,
    format_chat_prompt,
    lora_parameter_summary,
    run_dpo,
)
from mnemosine.tokenizer import BPETokenizer, CharTokenizer, Tokenizer
from mnemosine.train import load_checkpoint
from mnemosine.utils import get_device, seed_everything

DEFAULT_COMPARE_PROMPTS = [
    "O que é inteligência artificial?",
    "Qual a diferença entre hardware e software?",
    "Explique em poucas linhas o que é uma rede neural.",
    "Dê três dicas para estudar melhor.",
]


def load_any_tokenizer(path: Path) -> Tokenizer:
    meta = json.loads(path.read_text(encoding="utf-8"))
    tok_type = meta.get("type")
    if tok_type == "bpe":
        return BPETokenizer.load(path)
    if tok_type == "char":
        return CharTokenizer.load(path)
    raise ValueError(f"Tipo de tokenizador desconhecido em {path}: {tok_type!r}")


def parse_preference_row(row: dict[str, Any]) -> DPOPreference | None:
    """Normaliza colunas de datasets de preferência em português para `DPOPreference`."""
    for p_key, c_key, r_key in (
        ("instruction", "chosen_response", "rejected_response"),
        ("prompt", "chosen", "rejected"),
        ("question", "chosen", "rejected"),
    ):
        p, c, r = row.get(p_key), row.get(c_key), row.get(r_key)
        if isinstance(p, str) and isinstance(c, str) and isinstance(r, str):
            p_s, c_s, r_s = p.strip(), c.strip(), r.strip()
            if p_s and c_s and r_s and c_s != r_s:
                return DPOPreference(prompt=p_s, chosen=c_s, rejected=r_s)
    return None


def load_dpo_preferences(
    jsonl_path: Path | None,
    tokenizer: Tokenizer,
    max_tokens: int,
    max_examples: int,
    seed: int,
) -> list[DPOPreference]:
    raw_prefs: list[DPOPreference] = []

    if jsonl_path is not None:
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            pref = parse_preference_row(json.loads(line))
            if pref is not None:
                raw_prefs.append(pref)
    else:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise SystemExit(
                "Biblioteca `datasets` não instalada. Instale com: "
                "uv sync --extra hf (ou pip install -e \".[hf]\")"
            ) from exc

        print(
            "Baixando dataset de preferências PT-BR (nicholasKluge/reward-aira-dataset)...",
            flush=True,
        )
        ds = load_dataset("nicholasKluge/reward-aira-dataset", split="portuguese")
        for row in ds:
            pref = parse_preference_row(dict(row))
            if pref is not None:
                raw_prefs.append(pref)

    rng = random.Random(seed)
    rng.shuffle(raw_prefs)

    filtered: list[DPOPreference] = []
    for pref in raw_prefs:
        p_len = len(tokenizer.encode(format_chat_prompt(pref.prompt)))
        c_len = len(tokenizer.encode(pref.chosen))
        r_len = len(tokenizer.encode(pref.rejected))
        if c_len >= 4 and r_len >= 4 and (p_len + max(c_len, r_len) + 1) <= max_tokens:
            filtered.append(pref)
            if len(filtered) >= max_examples:
                break

    print(
        f"Pares DPO válidos (<= {max_tokens} tokens): {len(filtered):,} "
        f"(de {len(raw_prefs):,} lidos).",
        flush=True,
    )
    return filtered


def _reply(model: torch.nn.Module, tokenizer: Tokenizer, prompt: str, device: torch.device) -> str:
    formatted = format_chat_prompt(prompt)
    ids = tokenizer.encode(formatted)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    eos_id = tokenizer.special_tokens.get("<|eos|>")
    out = model.generate(  # type: ignore[operator]
        input_ids=x,
        max_new_tokens=120,
        temperature=0.7,
        top_k=40,
        top_p=0.9,
        repetition_penalty=1.15,
        eos_token_id=eos_id,
        use_cache=True,
    )
    return tokenizer.decode(out[0].tolist()[len(ids) :], skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Executa alinhamento DPO em PT-BR no MnemosineLM.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint SFT (sft_best).")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Tokenizador JSON.")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/dpo-pt"))
    parser.add_argument("--jsonl", type=Path, default=None, help="Dataset JSONL local opcional.")
    parser.add_argument("--max-examples", type=int, default=6000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum-steps", type=int, default=8)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--use-lora", action="store_true", help="Aplica LoRA na política DPO.")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument(
        "--dtype", type=str, default="bfloat16", choices=["float32", "float16", "bfloat16"]
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = get_device(args.device)
    tokenizer = load_any_tokenizer(args.tokenizer)
    policy_model, payload = load_checkpoint(args.checkpoint, device=device)
    ref_model = copy.deepcopy(policy_model)

    print(
        f"Checkpoint SFT carregado: {args.checkpoint} (step={payload['step']} | "
        f"params={policy_model.count_parameters():,})",
        flush=True,
    )

    if args.use_lora:
        targets = ("q_proj", "k_proj", "v_proj", "o_proj", "w_gate", "w_up", "w_down")
        n_lora = apply_lora(
            policy_model, rank=args.lora_rank, alpha=args.lora_alpha, target_modules=targets
        )
        stats = lora_parameter_summary(policy_model)
        print(
            f"LoRA DPO ativo ({n_lora} camadas) | treináveis={stats['trainable_params']:,} "
            f"({stats['trainable_pct']:.2f}%)",
            flush=True,
        )

    prefs = load_dpo_preferences(
        jsonl_path=args.jsonl,
        tokenizer=tokenizer,
        max_tokens=policy_model.config.context_length,
        max_examples=args.max_examples,
        seed=args.seed,
    )
    if len(prefs) < 20:
        raise RuntimeError(f"Poucos pares DPO válidos encontrados ({len(prefs)}).")

    val_size = max(10, int(len(prefs) * 0.05))
    val_prefs = prefs[:val_size]
    train_prefs = prefs[val_size:]
    print(f"Split DPO: treino={len(train_prefs):,} | validação={len(val_prefs):,}", flush=True)

    dpo_cfg = DPOConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        beta=args.beta,
        learning_rate=args.learning_rate,
        min_lr=args.learning_rate * 0.1,
        device=str(device),
        dtype=args.dtype,
        checkpoint_dir=str(args.output_dir),
        log_interval=25,
    )

    run_dpo(
        policy_model=policy_model,
        ref_model=ref_model,
        preferences=train_prefs,
        val_preferences=val_prefs,
        tokenizer=tokenizer,
        config=dpo_cfg,
        verbose=True,
    )

    best_path = args.output_dir / "dpo_best.pt"
    print(f"\nDPO finalizado! Melhor checkpoint salvo em: {best_path}", flush=True)

    best_model, _ = load_checkpoint(best_path, device=device)
    print("\n=== Comparação SFT (ref) vs DPO ===", flush=True)
    for prompt in DEFAULT_COMPARE_PROMPTS:
        seed_everything(args.seed)
        r_sft = _reply(ref_model, tokenizer, prompt, device)
        seed_everything(args.seed)
        r_dpo = _reply(best_model, tokenizer, prompt, device)
        print(f"\nUsuário: {prompt}\n[SFT]: {r_sft}\n[DPO]: {r_dpo}", flush=True)


if __name__ == "__main__":
    main()
