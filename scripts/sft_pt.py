"""Executa SFT (Supervised Fine-Tuning) real em português sobre um checkpoint pré-treinado.

Transforma um modelo base (`best.pt`) em um assistente de perguntas e respostas
usando datasets abertos de instrução em PT-BR do Hugging Face (ou um arquivo JSONL local).

Uso (no Google Colab ou local):
    python -u scripts/sft_pt.py \
        --checkpoint /content/drive/MyDrive/mnemosine_runs/small-pt-wikipedia/best.pt \
        --tokenizer runs/tokenizers/bpe_pt_16384.json \
        --output-dir /content/drive/MyDrive/mnemosine_runs/small-pt-wikipedia \
        --source alpaca \
        --max-examples 15000 \
        --epochs 3 \
        --dtype bfloat16
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import torch

from mnemosine.posttrain import (
    SFTConfig,
    SFTExample,
    apply_lora,
    format_chat_prompt,
    lora_parameter_summary,
    run_sft,
)
from mnemosine.rag import build_rag_prompt
from mnemosine.tokenizer import BPETokenizer, CharTokenizer, Tokenizer
from mnemosine.train import load_checkpoint
from mnemosine.utils import get_device, seed_everything

SFT_SOURCES: dict[str, dict[str, str | None]] = {
    "alpaca": {"repo": "dominguesm/alpaca-data-pt-br", "config": None, "split": "train"},
    "canarim": {
        "repo": "dominguesm/Canarim-Instruct-PTBR-Dataset",
        "config": None,
        "split": "train",
    },
    "aira": {
        "repo": "nicholasKluge/instruct-aira-dataset-v3",
        "config": None,
        "split": "portuguese",
    },
    "squad_pt": {
        "repo": "nunorc/squad_v1_pt",
        "config": None,
        "split": "train",
    },
    "faquad": {
        "repo": "eraldoluis/faquad",
        "config": None,
        "split": "train",
    },
}

DEFAULT_TEST_PROMPTS = [
    "O que é inteligência artificial?",
    "Explique de forma simples o que é o Brasil.",
    "Cite três benefícios da leitura diária.",
    "Qual a diferença entre hardware e software?",
]


def load_any_tokenizer(path: Path) -> Tokenizer:
    meta = json.loads(path.read_text(encoding="utf-8"))
    tok_type = meta.get("type")
    if tok_type == "bpe":
        return BPETokenizer.load(path)
    if tok_type == "char":
        return CharTokenizer.load(path)
    raise ValueError(f"Tipo de tokenizador desconhecido em {path}: {tok_type!r}")


def parse_instruction_row(row: dict[str, Any]) -> SFTExample | None:
    """Normaliza diferentes esquemas de datasets de instrução / RAG QA em PT-BR."""
    # Esquema SQuAD / FaQuAD (context + question + answers) -> Context-Grounded SFT!
    if isinstance(row.get("context"), str) and isinstance(row.get("question"), str):
        answers = row.get("answers")
        ans_text = ""
        if isinstance(answers, dict):
            texts = answers.get("text")
            if isinstance(texts, list) and texts:
                ans_text = str(texts[0]).strip()
        elif isinstance(answers, str):
            ans_text = answers.strip()
        ctx = row["context"].strip()
        q = row["question"].strip()
        if ctx and q and ans_text:
            return SFTExample(
                prompt=build_rag_prompt(question=q, contexts=[ctx]),
                response=ans_text,
            )

    # Esquema Alpaca: instruction + input (opcional) + output
    if isinstance(row.get("instruction"), str) and isinstance(row.get("output"), str):
        instr = row["instruction"].strip()
        extra_in = str(row.get("input") or "").strip()
        prompt = f"{instr}\n{extra_in}" if extra_in else instr
        response = row["output"].strip()
        if prompt and response:
            return SFTExample(prompt=prompt, response=response)

    # Esquema prompt / completion (ou response / answer / user-assistant)
    for p_key, r_key in (
        ("prompt", "completion"),
        ("prompt", "response"),
        ("user", "assistant"),
        ("user", "model"),
        ("question", "answer"),
        ("pergunta", "resposta"),
    ):
        if isinstance(row.get(p_key), str) and isinstance(row.get(r_key), str):
            p, r = row[p_key].strip(), row[r_key].strip()
            if p and r:
                return SFTExample(prompt=p, response=r)

    # Esquema chat em lista de mensagens [{"role": "user", "content": ...}, ...]
    for list_key in ("messages", "conversations"):
        turns = row.get(list_key)
        if isinstance(turns, list) and len(turns) >= 2:
            first, second = turns[0], turns[1]
            if isinstance(first, dict) and isinstance(second, dict):
                p = str(first.get("content") or first.get("value") or "").strip()
                r = str(second.get("content") or second.get("value") or "").strip()
                if p and r:
                    return SFTExample(prompt=p, response=r)

    return None


def load_sft_examples(
    sources: list[str],
    jsonl_path: Path | None,
    tokenizer: Tokenizer,
    max_tokens: int,
    max_examples: int,
    seed: int,
) -> list[SFTExample]:
    """Carrega e filtra exemplos que cabem integralmente em `max_tokens` (incluindo <|eos|>)."""
    raw_examples: list[SFTExample] = []

    if jsonl_path is not None:
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ex = parse_instruction_row(json.loads(line))
            if ex is not None:
                raw_examples.append(ex)
    else:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise SystemExit(
                "Biblioteca `datasets` não instalada. Instale com: pip install datasets"
            ) from exc

        for source in sources:
            spec = SFT_SOURCES[source]
            print(
                f"Baixando dataset SFT '{source}' ({spec['repo']}, config={spec['config']})...",
                flush=True,
            )
            if spec["config"] is not None:
                ds = load_dataset(str(spec["repo"]), str(spec["config"]), split=str(spec["split"]))
            else:
                ds = load_dataset(str(spec["repo"]), split=str(spec["split"]))

            count_src = 0
            for row in ds:
                ex = parse_instruction_row(dict(row))
                if ex is not None:
                    raw_examples.append(ex)
                    count_src += 1
            print(f"  -> {count_src:,} pares carregados de '{source}'.", flush=True)

    rng = random.Random(seed)
    rng.shuffle(raw_examples)

    # Filtra exemplos que cabem inteiros em context_length para o modelo sempre ver <|eos|>
    filtered: list[SFTExample] = []
    for ex in raw_examples:
        prompt_ids = tokenizer.encode(format_chat_prompt(ex.prompt))
        resp_ids = tokenizer.encode(ex.response)
        total_len = len(prompt_ids) + len(resp_ids) + 1
        if 1 <= len(resp_ids) and total_len <= max_tokens:
            filtered.append(ex)
            if len(filtered) >= max_examples:
                break

    print(
        f"Exemplos SFT válidos (<= {max_tokens} tokens): {len(filtered):,} "
        f"(de {len(raw_examples):,} lidos).",
        flush=True,
    )
    return filtered


def main() -> None:
    parser = argparse.ArgumentParser(description="Executa SFT em português no MnemosineLM.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Checkpoint base (best.pt).")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Tokenizador JSON.")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/sft-pt"))
    parser.add_argument(
        "--source",
        nargs="+",
        choices=sorted(SFT_SOURCES.keys()),
        default=["alpaca"],
        help="Uma ou mais fontes SFT PT-BR (ex.: --source alpaca aira).",
    )
    parser.add_argument("--jsonl", type=Path, default=None, help="Dataset JSONL local opcional.")
    parser.add_argument("--max-examples", type=int, default=15000)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--use-lora", action="store_true", help="Treina apenas adaptadores LoRA.")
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
    model, payload = load_checkpoint(args.checkpoint, device=device)

    print(
        f"Checkpoint base carregado: {args.checkpoint} (step={payload['step']} | "
        f"params={model.count_parameters():,} | ctx={model.config.context_length})",
        flush=True,
    )

    if args.use_lora:
        targets = ("q_proj", "k_proj", "v_proj", "o_proj", "w_gate", "w_up", "w_down")
        n_lora = apply_lora(
            model, rank=args.lora_rank, alpha=args.lora_alpha, target_modules=targets
        )
        stats = lora_parameter_summary(model)
        print(
            f"LoRA ativo ({n_lora} camadas) | treináveis={stats['trainable_params']:,} "
            f"({stats['trainable_pct']:.2f}%)",
            flush=True,
        )

    examples = load_sft_examples(
        sources=args.source,
        jsonl_path=args.jsonl,
        tokenizer=tokenizer,
        max_tokens=model.config.context_length,
        max_examples=args.max_examples,
        seed=args.seed,
    )
    if len(examples) < 20:
        raise RuntimeError(f"Poucos exemplos SFT válidos encontrados ({len(examples)}).")

    val_size = max(10, int(len(examples) * 0.05))
    val_examples = examples[:val_size]
    train_examples = examples[val_size:]
    print(
        f"Split SFT: treino={len(train_examples):,} | validação={len(val_examples):,}",
        flush=True,
    )

    sft_cfg = SFTConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        learning_rate=args.learning_rate,
        min_lr=args.learning_rate * 0.1,
        device=str(device),
        dtype=args.dtype,
        checkpoint_dir=str(args.output_dir),
        log_interval=50,
    )

    run_sft(
        model=model,
        examples=train_examples,
        val_examples=val_examples,
        tokenizer=tokenizer,
        config=sft_cfg,
        verbose=True,
    )

    best_path = args.output_dir / "sft_best.pt"
    print(f"\nSFT finalizado! Melhor checkpoint salvo em: {best_path}", flush=True)

    # Carrega o melhor checkpoint salvo e testa respostas em português
    best_model, _ = load_checkpoint(best_path, device=device)
    eos_id = tokenizer.special_tokens.get("<|eos|>")
    print("\n=== Amostras de respostas pós-SFT ===", flush=True)
    for prompt in DEFAULT_TEST_PROMPTS:
        formatted = format_chat_prompt(prompt)
        input_ids = torch.tensor([tokenizer.encode(formatted)], dtype=torch.long, device=device)
        out_ids = best_model.generate(
            input_ids=input_ids,
            max_new_tokens=120,
            temperature=0.7,
            top_k=40,
            top_p=0.9,
            repetition_penalty=1.15,
            eos_token_id=eos_id,
            use_cache=True,
        )
        reply_ids = out_ids[0].tolist()[input_ids.shape[1] :]
        reply = tokenizer.decode(reply_ids, skip_special_tokens=True).strip()
        print(f"\nUsuário: {prompt}\nAssistente: {reply}", flush=True)


if __name__ == "__main__":
    main()
