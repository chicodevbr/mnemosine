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
import os
import sys
from pathlib import Path

from mnemosine.agents import (
    VALID_MODES,
    FlywheelLogger,
    GeminiAPIProvider,
    HybridRouter,
    MnemosineLocalProvider,
    QwenLocalProvider,
    ToolAgent,
    ToolRegistry,
    agent_protocol_from_payload,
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
    parser.add_argument(
        "--mode",
        type=str,
        default="mnemosine",
        choices=VALID_MODES,
        help=(
            "Motor de resposta: 'mnemosine' (332M local), 'auto' (Mnemosine -> Gemini), "
            "'qwen' (Qwen local sob demanda) ou 'gemini' (API Google)."
        ),
    )
    parser.add_argument("--qwen-model", type=str, default=None)
    parser.add_argument("--gemini-model", type=str, default=None)
    parser.add_argument(
        "--flywheel-log",
        type=Path,
        default=None,
        help="JSONL onde gravar escaladas Gemini/Qwen (padrão: env MNEMOSINE_FLYWHEEL_LOG).",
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
    agent = ToolAgent(
        model=model,
        tokenizer=tokenizer,
        registry=registry,
        device=device,
        # Mesmo protocolo do treino, lido do checkpoint (checkpoints antigos: resposta-v0)
        protocol=agent_protocol_from_payload(payload),
    )

    def _retrieve_snippets(question: str) -> list[tuple[str, str]]:
        hits = retriever.search(question, top_k=max(args.top_k, 2))
        return [(chunk.source, chunk.text) for chunk, score in hits if score >= args.min_score]

    flywheel_path = args.flywheel_log
    if flywheel_path is None:
        env_fw = os.environ.get("MNEMOSINE_FLYWHEEL_LOG", "").strip()
        if env_fw:
            flywheel_path = Path(env_fw)
    flywheel_logger = FlywheelLogger(flywheel_path) if flywheel_path is not None else None

    router = HybridRouter(
        mnemosine=MnemosineLocalProvider(
            agent=agent,
            max_steps=args.max_steps,
            max_tokens_per_step=args.max_tokens_per_step,
            temperature=args.temperature,
        ),
        qwen=QwenLocalProvider(model_id=args.qwen_model),
        gemini=GeminiAPIProvider(model_name=args.gemini_model),
        retriever_fn=_retrieve_snippets,
        flywheel_logger=flywheel_logger,
        qwen_fallback=os.environ.get("MNEMOSINE_QWEN_FALLBACK", "0").strip() == "1",
    )

    quant_tag = payload.get("quantization") or "fp32"
    ram_mb = model_memory_bytes(model) / (1024**2)
    active_mode = args.mode
    print(
        f"Agente Mnemosine pronto ({args.checkpoint.name} | {quant_tag} -> {cpu_backend} | "
        f"{ram_mb:.1f} MB | docs={len(docs)} | device={device} | mode={active_mode})",
        flush=True,
    )
    print(f"Motores: {' · '.join(router.status_badges())}", flush=True)
    if flywheel_logger is not None:
        total, approved = flywheel_logger.count_records()
        print(
            f"Flywheel ativo: {flywheel_logger.path} ({approved} aprovados / {total} registros)",
            flush=True,
        )

    def handle_question(question: str, mode: str) -> None:
        try:
            res = router.route(question, mode=mode)
        except Exception as exc:
            print(f"[erro ({mode})] {exc}")
            return
        if args.show_trace and res.full_trace:
            print(f"\n[Traço ({res.elapsed_sec:.2f}s)]\n{res.full_trace}")
        extra = f" | escalado: {res.escalation_reason}" if res.escalated else ""
        print(
            f"Assistente [{res.provider_label}]: {res.answer}  "
            f"({res.elapsed_sec:.2f}s | tools={len(res.steps)}{extra})"
        )

    if args.prompts:
        for p in args.prompts:
            print(f"\nUsuário: {p}")
            handle_question(p, active_mode)
        return

    print("Digite sua pergunta, troque o modo com /auto /mnemosine /qwen /gemini, ou 'sair'.\n")
    while True:
        try:
            q = input(f"Você [{active_mode}]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nEncerrando.")
            sys.exit(0)
        if not q:
            continue
        if q.lower() in {"sair", "exit", "quit"}:
            break
        if q.lower().lstrip("/") in VALID_MODES and q.startswith("/"):
            active_mode = q.lower().lstrip("/")
            print(f"Modo alterado para: {active_mode}")
            continue
        handle_question(q, active_mode)


if __name__ == "__main__":
    main()
