"""Destilação de Conhecimento (Professor Open-Weight -> Aluno Mnemosine) via Dados Sintéticos.

Usa um modelo professor aberto e permissivo (ex.: `Qwen/Qwen2.5-3B-Instruct`, Apache 2.0)
para gerar pares sintéticos de altíssima qualidade em português (respostas completas,
explicativas e ancoradas em contexto RAG) a partir de:
1. Passagens reais da Wikipedia PT (`wikimedia/wikipedia`, streaming) -> cria pares
   `(Contexto + Pergunta) -> Resposta completa e fiel ao contexto` (muito superior às
   respostas de 1-2 palavras do SQuAD extrativo!).
2. Perguntas educacionais/técnicas abertas (`dominguesm/alpaca-data-pt-br`) -> gera
   respostas limpas, didáticas e sem repetições circulares.

O arquivo JSONL gerado (`{"prompt": ..., "response": ...}`) alimenta diretamente
`scripts/sft_pt.py --jsonl ...` para melhorar os pesos do seu `MnemosineLM` (123M)!

Uso:
    python -u scripts/distill_from_teacher.py \
        --teacher Qwen/Qwen2.5-3B-Instruct \
        --output /content/drive/MyDrive/mnemosine_runs/medium-pt-125m/qwen_distill_pt.jsonl \
        --num-rag-examples 400 \
        --num-chat-examples 400 \
        --batch-size 8
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

import torch
from tqdm import tqdm

from mnemosine.rag import build_rag_prompt
from mnemosine.utils import seed_everything

_QA_PAIR_RE = re.compile(
    r"Pergunta\s*:\s*(.+?)\s*Resposta\s*:\s*(.+)",
    flags=re.IGNORECASE | re.DOTALL,
)


def parse_teacher_qa(text: str) -> tuple[str, str] | None:
    """Extrai `(pergunta, resposta)` de uma saída estruturada do modelo professor."""
    match = _QA_PAIR_RE.search(text.strip())
    if not match:
        return None
    question = match.group(1).strip().splitlines()[0].strip()
    answer = match.group(2).strip()
    if len(question) < 8 or len(answer) < 12:
        return None
    return question, answer


@torch.no_grad()
def generate_batch(
    model: torch.nn.Module,
    tokenizer: object,
    user_prompts: list[str],
    system_prompt: str,
    max_new_tokens: int = 160,
    temperature: float = 0.4,
) -> list[str]:
    """Executa inferência em lote com left-padding para acelerar geração na GPU."""
    formatted = [
        tokenizer.apply_chat_template(  # type: ignore[attr-defined]
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": up},
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        for up in user_prompts
    ]
    inputs = tokenizer(  # type: ignore[operator]
        formatted,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=768,
    ).to(model.device)  # type: ignore[attr-defined]

    input_len = inputs["input_ids"].shape[1]
    out_ids = model.generate(  # type: ignore[operator]
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=temperature > 0.0,
        temperature=temperature,
        top_p=0.9,
        pad_token_id=tokenizer.eos_token_id,  # type: ignore[attr-defined]
    )
    replies: list[str] = []
    for row in range(out_ids.shape[0]):
        gen_tokens = out_ids[row][input_len:]
        replies.append(str(tokenizer.decode(gen_tokens, skip_special_tokens=True)).strip())  # type: ignore[attr-defined]
    return replies


def sample_wikipedia_passages(num_passages: int, seed: int) -> list[str]:
    from datasets import load_dataset

    stream = load_dataset("wikimedia/wikipedia", "20231101.pt", split="train", streaming=True)
    passages: list[str] = []
    for row in stream:
        raw = str(row.get("text", "")).strip()
        # Pega o primeiro parágrafo informativo (entre 180 e 550 caracteres)
        for para in raw.split("\n\n"):
            p = " ".join(para.split())
            if 180 <= len(p) <= 550:
                passages.append(p)
                break
        if len(passages) >= num_passages * 2:
            break

    rng = random.Random(seed)
    rng.shuffle(passages)
    return passages[:num_passages]


def sample_chat_questions(num_questions: int, seed: int) -> list[str]:
    from datasets import load_dataset

    ds = load_dataset("dominguesm/alpaca-data-pt-br", split="train")
    questions: list[str] = []
    for row in ds:
        instr = str(row.get("instruction") or "").strip()
        extra = str(row.get("input") or "").strip()
        if not instr or extra:
            continue
        if 15 <= len(instr) <= 180:
            questions.append(instr)

    rng = random.Random(seed)
    rng.shuffle(questions)
    return questions[:num_questions]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Destila conhecimento de um modelo professor open-weight para o Mnemosine."
    )
    parser.add_argument("--teacher", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--output", type=Path, required=True, help="Arquivo JSONL de saída.")
    parser.add_argument("--num-rag-examples", type=int, default=400)
    parser.add_argument("--num-chat-examples", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "Instale `transformers`, `accelerate` e `datasets`: "
            "pip install transformers accelerate datasets"
        ) from exc

    seed_everything(args.seed)
    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else (torch.float16 if torch.cuda.is_available() else torch.float32)
    )
    print(f"Carregando professor: {args.teacher} (dtype={dtype})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.teacher)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.teacher,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.eval()

    records: list[dict[str, str]] = []

    # 1. Exemplos RAG ancorados em contexto (ensina cópia fiel + frase completa!)
    if args.num_rag_examples > 0:
        print(f"Coletando {args.num_rag_examples} parágrafos da Wikipedia PT...", flush=True)
        passages = sample_wikipedia_passages(args.num_rag_examples, seed=args.seed)
        rag_sys = (
            "Você cria dados didáticos em português do Brasil para treinar um modelo de RAG. "
            "Dado um texto, formule UMA pergunta factual respondível apenas pelo texto e "
            "escreva uma resposta completa, direta e fiel em 1 ou 2 frases.\n"
            "Use exatamente o formato:\nPergunta: <pergunta>\nResposta: <resposta>"
        )

        for start in tqdm(
            range(0, len(passages), args.batch_size), desc="Destilando RAG", unit="batch"
        ):
            batch_ctx = passages[start : start + args.batch_size]
            prompts = [f"Texto:\n{ctx}" for ctx in batch_ctx]
            outputs = generate_batch(
                model,
                tokenizer,
                prompts,
                system_prompt=rag_sys,
                max_new_tokens=150,
                temperature=0.3,
            )
            for ctx, raw_out in zip(batch_ctx, outputs, strict=True):
                parsed = parse_teacher_qa(raw_out)
                if parsed is None:
                    continue
                q, a = parsed
                records.append(
                    {
                        "prompt": build_rag_prompt(question=q, contexts=[ctx]),
                        "response": a,
                        "kind": "rag",
                    }
                )

    # 2. Exemplos de chat/explicação limpa em PT-BR (preserva fluência geral!)
    if args.num_chat_examples > 0:
        print(f"Coletando {args.num_chat_examples} perguntas PT-BR...", flush=True)
        questions = sample_chat_questions(args.num_chat_examples, seed=args.seed)
        chat_sys = (
            "Você é um professor didático em português do Brasil. Responda à pergunta do "
            "usuário de forma clara, correta, sem repetições e em no máximo 3 frases curtas."
        )

        for start in tqdm(
            range(0, len(questions), args.batch_size), desc="Destilando Chat", unit="batch"
        ):
            batch_q = questions[start : start + args.batch_size]
            outputs = generate_batch(
                model,
                tokenizer,
                batch_q,
                system_prompt=chat_sys,
                max_new_tokens=150,
                temperature=0.4,
            )
            for q, ans in zip(batch_q, outputs, strict=True):
                if len(ans) >= 20:
                    records.append({"prompt": q, "response": ans, "kind": "chat"})

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fout:
        for rec in records:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    n_rag = sum(1 for r in records if r["kind"] == "rag")
    n_chat = sum(1 for r in records if r["kind"] == "chat")
    print(
        f"\nDestilação concluída! {len(records):,} exemplos salvos em {args.output} "
        f"(rag={n_rag:,} | chat={n_chat:,}).",
        flush=True,
    )
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
