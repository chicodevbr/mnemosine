"""RAG em português conectando um modelo open-weight forte (ex.: Qwen2.5-3B-Instruct) ao nosso BM25.

Reaproveita integralmente `BM25Retriever` e `build_rag_prompt` construídos do zero
em `src/mnemosine/rag/`, trocando apenas o motor de geração por um modelo aberto
pré-treinado em trilhões de tokens (Apache 2.0, sem necessidade de HF_TOKEN).

Requisito extra:
    uv sync --extra hf   (ou pip install -e ".[hf]")

Uso:
    python scripts/openweight_rag.py \
        --model Qwen/Qwen2.5-3B-Instruct \
        --compare-no-rag \
        --prompts \
            "Qual é a capital do Brasil e em que região ela fica?" \
            "Qual a diferença entre hardware e software?" \
            "O que é o projeto Mnemosine e qual arquitetura ele usa?" \
            "Quantos habitantes tem o Brasil segundo o texto?"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from mnemosine.rag import BM25Retriever, build_rag_prompt
from mnemosine.utils import seed_everything

BUILTIN_PT_DOCS: list[tuple[str, str]] = [
    (
        "brasil_geografia.txt",
        "O Brasil é o maior país da América do Sul e o quinto maior do mundo em área territorial. "
        "Sua capital federal é Brasília, localizada no Distrito Federal, na região Centro-Oeste "
        "do país. A população brasileira ultrapassa 203 milhões de habitantes, e o idioma oficial "
        "é o português. O país é banhado pelo Oceano Atlântico a leste e abriga a maior parte da "
        "Floresta Amazônica e da bacia do rio Amazonas.",
    ),
    (
        "computacao_basica.txt",
        "Na computação, hardware corresponde à parte física do computador — os componentes "
        "eletrônicos e mecânicos que você pode tocar, como processador (CPU), memória RAM, placa "
        "de vídeo (GPU), disco SSD e teclado. Já software é a parte lógica: o conjunto de "
        "programas, sistemas operacionais e instruções de código que dizem ao hardware o que "
        "fazer.",
    ),
    (
        "inteligencia_artificial.txt",
        "Inteligência Artificial (IA) é o campo da ciência da computação dedicado a criar sistemas "
        "capazes de executar tarefas associadas à inteligência humana, como compreender linguagem, "
        "reconhecer padrões e tomar decisões. Redes neurais artificiais são modelos compostos por "
        "camadas de pesos ajustados via backpropagation e descida de gradiente para aprender "
        "representações diretamente a partir de dados.",
    ),
    (
        "projeto_mnemosine.txt",
        "Mnemosine é um projeto didático de criação e treinamento de Large Language Models (LLMs) "
        "do zero em português. Sua arquitetura Transformer Decoder-Only usa tokenização Byte-Level "
        "BPE, RMSNorm, RoPE, Grouped-Query Attention (GQA), SwiGLU e KV-Cache, além de pipelines "
        "de pré-treinamento, LoRA, SFT, DPO e RAG com Okapi BM25.",
    ),
]


def load_documents(docs_dir: Path | None) -> list[tuple[str, str]]:
    if docs_dir is None:
        return list(BUILTIN_PT_DOCS)

    docs: list[tuple[str, str]] = []
    if docs_dir.is_file():
        docs.append((docs_dir.name, docs_dir.read_text(encoding="utf-8")))
    else:
        for file_path in sorted(docs_dir.rglob("*")):
            if file_path.is_file() and file_path.suffix.lower() in {".txt", ".md"}:
                docs.append((file_path.name, file_path.read_text(encoding="utf-8")))
    if not docs:
        raise FileNotFoundError(f"Nenhum arquivo .txt/.md encontrado em {docs_dir}.")
    return docs


@torch.no_grad()
def generate_chat_reply(
    model: torch.nn.Module,
    tokenizer: object,
    user_content: str,
    max_new_tokens: int = 160,
    temperature: float = 0.2,
) -> str:
    messages = [
        {
            "role": "system",
            "content": (
                "Você é um assistente técnico objetivo em português do Brasil. "
                "Quando receber um bloco 'Contexto:', responda usando apenas os fatos nele."
            ),
        },
        {"role": "user", "content": user_content},
    ]
    prompt_text = tokenizer.apply_chat_template(  # type: ignore[attr-defined]
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)  # type: ignore[operator,attr-defined]
    prompt_len = inputs["input_ids"].shape[1]

    gen_kwargs: dict[str, object] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0.0,
        "pad_token_id": tokenizer.eos_token_id,  # type: ignore[attr-defined]
    }
    if temperature > 0.0:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = 0.9

    out_ids = model.generate(**inputs, **gen_kwargs)  # type: ignore[operator]
    reply_ids = out_ids[0][prompt_len:]
    return str(tokenizer.decode(reply_ids, skip_special_tokens=True)).strip()  # type: ignore[attr-defined]


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG em PT-BR com modelo open-weight + BM25.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--docs", type=Path, default=None)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--compare-no-rag", action="store_true")
    parser.add_argument("--prompts", nargs="*", default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "Instale `transformers` e `accelerate`: "
            "uv sync --extra hf (ou pip install -e \".[hf]\")"
        ) from exc

    seed_everything(args.seed)
    dtype = (
        torch.bfloat16
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else (torch.float16 if torch.cuda.is_available() else torch.float32)
    )
    print(f"Carregando modelo open-weight: {args.model} (dtype={dtype})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"Modelo pronto: {args.model} | params={n_params / 1e9:.2f}B | "
        f"arquitetura={model.config.model_type} "
        f"(layers={model.config.num_hidden_layers}, "
        f"q_heads={model.config.num_attention_heads}, "
        f"kv_heads={model.config.num_key_value_heads})",
        flush=True,
    )

    docs = load_documents(args.docs)
    retriever = BM25Retriever.from_texts(docs, max_chars=500, overlap=60)
    print(f"Índice BM25 pronto: {retriever.num_docs} chunks indexados.\n", flush=True)

    def handle_question(q: str) -> None:
        print(f"\nPergunta   : {q}", flush=True)
        if args.compare_no_rag:
            plain = generate_chat_reply(
                model,
                tokenizer,
                q,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
            )
            print(f"[SEM RAG]  : {plain}", flush=True)

        retrieved = retriever.search(q, top_k=args.top_k)
        contexts = [chunk.text for chunk, _ in retrieved]
        rag_prompt = build_rag_prompt(question=q, contexts=contexts) if contexts else q
        grounded = generate_chat_reply(
            model,
            tokenizer,
            rag_prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
        print(f"[COM RAG]  : {grounded}", flush=True)
        sources = ", ".join(f"{c.source} (score={s:.2f})" for c, s in retrieved)
        print(f"[Fontes]   : {sources}", flush=True)

    if args.prompts:
        for q in args.prompts:
            handle_question(q)
        return

    print("Digite sua pergunta em português (ou 'sair' para encerrar).")
    while True:
        try:
            q = input("\nPergunta: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"sair", "exit", "quit"}:
            break
        handle_question(q)


if __name__ == "__main__":
    main()
