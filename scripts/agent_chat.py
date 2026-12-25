"""Chat interativo local (ou em lote) com o Agente Mnemosine (calc + busca BM25).

Carrega automaticamente tanto checkpoints fp32 (`.pt`) quanto quantizados em INT8
(`*_int8.pt`), rodando 100% offline no terminal (CPU/Mac ou GPU).

Uso interativo:
    uv run python scripts/agent_chat.py \
        --checkpoint runs/332m/tool_agent_int8.pt \
        --tokenizer runs/332m/tokenizer.json \
        --docs caminho/para/seus_txts
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from mnemosine.agents import (
    ToolAgent,
    ToolRegistry,
    make_bm25_search_tool,
    make_calc_tool,
)
from mnemosine.quant import model_memory_bytes, optimize_for_cpu_inference
from mnemosine.rag import BM25Retriever
from mnemosine.tokenizer import BPETokenizer, CharTokenizer, Tokenizer
from mnemosine.train import load_checkpoint
from mnemosine.utils import get_device, seed_everything

DEFAULT_KB_DOCS: list[tuple[str, str]] = [
    (
        "brasil_geografia.txt",
        "A capital do Brasil é Brasília, localizada no Distrito Federal, na região Centro-Oeste. "
        "A população brasileira ultrapassa 203 milhões de habitantes e o idioma oficial é o "
        "português.",
    ),
    (
        "computacao_basica.txt",
        "Hardware é a parte física do computador (CPU, memória RAM, GPU, SSD e teclado). "
        "Software é a parte lógica: os programas, sistemas operacionais e instruções de código.",
    ),
    (
        "projeto_mnemosine.txt",
        "Mnemosine é um projeto didático de criação de LLMs do zero em português usando "
        "Transformer Decoder-Only com Byte-Level BPE, RMSNorm, RoPE, GQA, SwiGLU, KV-Cache, "
        "LoRA, SFT, DPO, GRPO, RAG BM25, Tool Calling e Quantização INT8.",
    ),
    (
        "astronomia.txt",
        "O Sistema Solar possui oito planetas: Mercúrio, Vênus, Terra, Marte, Júpiter, Saturno, "
        "Urano e Netuno. Júpiter é o maior planeta do Sistema Solar e Mercúrio é o mais próximo "
        "do Sol.",
    ),
    (
        "literatura_brasil.txt",
        "Dom Casmurro é um romance escrito por Machado de Assis e publicado em 1899, no final "
        "do século XIX. A obra narra a história de Bentinho e Capitu.",
    ),
    (
        "quimica_basica.txt",
        "A fórmula química da água é H2O, composta por dois átomos de hidrogênio (H) ligados a "
        "um átomo de oxigênio (O).",
    ),
    (
        "constituicao_brasil.txt",
        "A atual Constituição da República Federativa do Brasil foi promulgada em 5 de outubro "
        "de 1988, ficando conhecida como Constituição Cidadã.",
    ),
]


def load_any_tokenizer(path: Path) -> Tokenizer:
    meta = json.loads(path.read_text(encoding="utf-8"))
    tok_type = meta.get("type")
    if tok_type == "bpe":
        return BPETokenizer.load(path)
    if tok_type == "char":
        return CharTokenizer.load(path)
    raise ValueError(f"Tipo de tokenizador desconhecido em {path}: {tok_type!r}")


def load_kb_documents(docs_path: Path | None) -> list[tuple[str, str]]:
    if docs_path is None:
        return list(DEFAULT_KB_DOCS)
    docs: list[tuple[str, str]] = []
    if docs_path.is_file():
        docs.append((docs_path.name, docs_path.read_text(encoding="utf-8")))
    else:
        for file_path in sorted(docs_path.rglob("*")):
            if file_path.is_file() and file_path.suffix.lower() in {".txt", ".md"}:
                docs.append((file_path.name, file_path.read_text(encoding="utf-8")))
    if not docs:
        raise FileNotFoundError(f"Nenhum arquivo .txt/.md encontrado em {docs_path}.")
    return docs


def main() -> None:
    parser = argparse.ArgumentParser(description="Agente Mnemosine offline (calc + busca BM25).")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument(
        "--docs",
        type=Path,
        default=None,
        help="Arquivo ou pasta com .txt/.md para indexar no BM25 (padrão: base embutida).",
    )
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--min-score", type=float, default=0.5)
    parser.add_argument("--max-steps", type=int, default=3)
    parser.add_argument("--max-tokens-per-step", type=int, default=90)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--prompts", nargs="*", default=None)
    parser.add_argument("--show-trace", action="store_true", help="Exibe traços <tool>/<obs>.")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--cpu-backend",
        type=str,
        default="auto",
        choices=("auto", "int8-native", "x86", "fbgemm", "qnnpack", "fp32", "none"),
        help=(
            "Aceleração em CPU: 'auto' usa kernel C++ INT8 do PyTorch (x86/fbgemm ou qnnpack) "
            "para ~10-20x mais velocidade; 'fp32' desempacota na RAM; 'none' mantém original."
        ),
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = get_device(args.device)
    tokenizer = load_any_tokenizer(args.tokenizer)
    model, payload = load_checkpoint(args.checkpoint, device=device)
    model, cpu_backend = optimize_for_cpu_inference(model, backend=args.cpu_backend)

    docs = load_kb_documents(args.docs)
    retriever = BM25Retriever.from_texts(docs, max_chars=400, overlap=50)
    registry = ToolRegistry(
        [
            make_calc_tool(),
            make_bm25_search_tool(retriever, top_k=args.top_k, min_score=args.min_score),
        ]
    )
    agent = ToolAgent(model=model, tokenizer=tokenizer, registry=registry, device=device)

    quant_tag = payload.get("quantization") or "fp32"
    ram_mb = model_memory_bytes(model) / (1024**2)
    print(
        f"Agente Mnemosine pronto ({args.checkpoint.name} | {quant_tag} -> {cpu_backend} | "
        f"{ram_mb:.1f} MB | docs={len(docs)} | device={device})",
        flush=True,
    )

    def handle_question(question: str) -> None:
        t0 = time.perf_counter()
        res = agent.run(
            question,
            max_steps=args.max_steps,
            max_tokens_per_step=args.max_tokens_per_step,
            temperature=args.temperature,
        )
        elapsed = time.perf_counter() - t0
        if args.show_trace:
            print(f"\n[Traço ({elapsed:.2f}s)]\n{res.full_trace}")
        print(f"Assistente: {res.final_answer}  ({elapsed:.2f}s | tools={len(res.steps)})")

    if args.prompts:
        for p in args.prompts:
            print(f"\nUsuário: {p}")
            handle_question(p)
        return

    print("Digite sua pergunta (ou 'sair' para encerrar).\n")
    while True:
        try:
            q = input("Você: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nEncerrando.")
            sys.exit(0)
        if not q:
            continue
        if q.lower() in {"sair", "exit", "quit"}:
            break
        handle_question(q)


if __name__ == "__main__":
    main()
