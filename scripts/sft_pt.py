"""Executa SFT (Supervised Fine-Tuning) real em português sobre um checkpoint pré-treinado.

Transforma um modelo base (`best.pt`) em um assistente de perguntas e respostas
usando datasets abertos de instrução em PT-BR do Hugging Face (ou um arquivo JSONL local).

Uso (receita do 332M; ver configs/sft_350m.yaml e docs/posttrain-350m.md):
    python -u scripts/sft_pt.py \
        --checkpoint /content/drive/MyDrive/mnemosine_runs/large-pt-350m-6.65b/best.pt \
        --tokenizer /content/drive/MyDrive/mnemosine_runs/large-pt-350m-6.65b/tokenizer.json \
        --output-dir /content/drive/MyDrive/mnemosine_runs/large-pt-350m-6.65b/sft-v1 \
        --source canarim aira alpaca \
        --source-cap canarim=12000 --source-cap aira=10000 --source-cap alpaca=8000 \
        --max-examples 30000 \
        --epochs 2 --evals-per-epoch 2 \
        --abstention-examples 400 \
        --batch-size 8 --grad-accum-steps 4 \
        --learning-rate 5e-5 \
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
    make_abstention_examples,
    normalize_for_dedup,
    quality_filter,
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


def parse_source_caps(raw_caps: list[str] | None) -> dict[str, int]:
    """'canarim=12000' -> {'canarim': 12000}. Controla a mistura entre fontes."""
    caps: dict[str, int] = {}
    for item in raw_caps or []:
        if "=" not in item:
            raise SystemExit(f"--source-cap espera fonte=quantidade, recebi: {item!r}")
        source, _, value = item.partition("=")
        source = source.strip()
        if source not in SFT_SOURCES:
            raise SystemExit(
                f"Fonte desconhecida em --source-cap: {source!r} "
                f"(use {sorted(SFT_SOURCES)})"
            )
        caps[source] = int(value)
    return caps


def load_sft_examples(
    sources: list[str],
    jsonl_path: Path | None,
    tokenizer: Tokenizer,
    max_tokens: int,
    max_examples: int,
    seed: int,
    source_caps: dict[str, int] | None = None,
) -> list[SFTExample]:
    """Carrega a mistura SFT com dedup entre fontes, filtro e teto por fonte.

    A ordem de ``sources`` é a prioridade no dedup: se o mesmo prompt aparece
    em duas fontes, fica a versão da primeira. Sem teto por fonte, a maior
    fonte domina a mistura proporcionalmente ao tamanho dela.
    """
    groups: list[tuple[str, list[SFTExample]]] = []

    if jsonl_path is not None:
        jsonl_examples: list[SFTExample] = []
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ex = parse_instruction_row(json.loads(line))
            if ex is not None:
                jsonl_examples.append(ex)
        groups.append(("jsonl", jsonl_examples))
    else:
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise SystemExit(
                "Biblioteca `datasets` não instalada. Instale com: "
                "uv sync --extra hf (ou pip install -e \".[hf]\")"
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

            source_examples: list[SFTExample] = []
            for row in ds:
                ex = parse_instruction_row(dict(row))
                if ex is not None:
                    source_examples.append(ex)
            print(f"  -> {len(source_examples):,} pares carregados de '{source}'.", flush=True)
            groups.append((source, source_examples))

    caps = source_caps or {}
    rng = random.Random(seed)
    seen_prompts: set[str] = set()
    selected: list[SFTExample] = []
    total_read = 0

    for source, examples in groups:
        total_read += len(examples)
        rng.shuffle(examples)
        examples, quality_stats = quality_filter(examples)
        cap = caps.get(source, max_examples)
        kept_source = 0
        dropped_dup = 0
        for ex in examples:
            if kept_source >= cap or len(selected) >= max_examples:
                break
            key = normalize_for_dedup(ex.prompt)
            if not key or key in seen_prompts:
                dropped_dup += 1
                continue
            seen_prompts.add(key)
            # Só exemplos que cabem inteiros em context_length: o modelo
            # sempre vê a resposta completa terminando em <|eos|>.
            prompt_ids = tokenizer.encode(format_chat_prompt(ex.prompt))
            resp_ids = tokenizer.encode(ex.response)
            if 1 <= len(resp_ids) and len(prompt_ids) + len(resp_ids) + 1 <= max_tokens:
                selected.append(ex)
                kept_source += 1
        print(
            f"  [{source}] mantidos={kept_source:,} | duplicados={dropped_dup:,} | "
            f"qualidade={quality_stats}",
            flush=True,
        )

    rng.shuffle(selected)
    print(
        f"Exemplos SFT válidos (<= {max_tokens} tokens): {len(selected):,} "
        f"(de {total_read:,} lidos).",
        flush=True,
    )
    return selected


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
    parser.add_argument(
        "--source-cap",
        action="append",
        default=None,
        help="Teto por fonte, ex.: --source-cap canarim=12000 (repita por fonte).",
    )
    parser.add_argument("--max-examples", type=int, default=15000)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument(
        "--evals-per-epoch",
        type=int,
        default=1,
        help="Avaliações de validação por época (2 = também no meio da época).",
    )
    parser.add_argument(
        "--abstention-examples",
        type=int,
        default=0,
        help="Exemplos sintéticos de 'não sei' adicionados só ao treino.",
    )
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
        source_caps=parse_source_caps(args.source_cap),
    )
    if len(examples) < 20:
        raise RuntimeError(f"Poucos exemplos SFT válidos encontrados ({len(examples)}).")

    val_size = max(10, int(len(examples) * 0.05))
    val_examples = examples[:val_size]
    train_examples = examples[val_size:]
    if args.abstention_examples > 0:
        # Abstenção só no treino: a validação continua medindo a mistura real,
        # e o comportamento é conferido na suíte fixa (categoria abstencao).
        train_examples = train_examples + make_abstention_examples(
            args.abstention_examples, seed=args.seed
        )
        random.Random(args.seed).shuffle(train_examples)
    print(
        f"Split SFT: treino={len(train_examples):,} "
        f"(incl. {args.abstention_examples} de abstenção) | "
        f"validação={len(val_examples):,}",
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
        evals_per_epoch=args.evals_per_epoch,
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
