"""Mnemosine CLI híbrido (estilo mini agy / Claude Code no terminal).

Combina:
- Mnemosine 332M local (lazy-load: abre instantâneo, ~9,8s em `fp32` para contas e notas)
- Qwen local sob demanda (offline)
- Google Gemini (Function Calling nativo com ferramentas de arquivo, grep, diff e terminal)
- Flywheel automático (`MNEMOSINE_FLYWHEEL_LOG`) + proteção `[s/N]` antes de editar/executar.

Uso:
    uv run python scripts/mnemosine_cli.py
    uv run python scripts/mnemosine_cli.py --workspace /caminho/do/projeto
    uv run python scripts/mnemosine_cli.py -p "Explique a estrutura do projeto"
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from mnemosine.agents import (
    VALID_MODES,
    CodingToolEvent,
    FlywheelLogger,
    GeminiAPIProvider,
    HybridCodingCLI,
    MnemosineLocalProvider,
    QwenLocalProvider,
    ToolActionPreview,
    ToolAgent,
    ToolRegistry,
    WorkspaceToolbox,
    agent_protocol_from_payload,
    make_bm25_search_tool,
    make_calc_tool,
)
from mnemosine.quant import optimize_for_cpu_inference
from mnemosine.rag import BM25Retriever
from mnemosine.tokenizer import BPETokenizer
from mnemosine.train import load_checkpoint
from mnemosine.utils import get_device

REPO_ROOT = Path(__file__).resolve().parents[1]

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

_USE_COLOR = sys.stdout.isatty()


def _c(text: str, code: str) -> str:
    return f"\033[{code}m{text}\033[0m" if _USE_COLOR else text


def load_env_file(env_path: Path) -> None:
    """Carrega `mnemosine.env` como o shell (última linha vence; não sobrescreve o shell)."""
    if not env_path.is_file():
        return
    preexisting = set(os.environ)
    for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in preexisting:
            os.environ[key] = val


def load_notes_dir(notes_dir: Path | None) -> list[tuple[str, str]]:
    if notes_dir is None or not notes_dir.is_dir():
        return []
    docs: list[tuple[str, str]] = []
    for path in sorted(notes_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in {".txt", ".md"}:
            text = path.read_text(encoding="utf-8", errors="ignore").strip()
            if text:
                docs.append((path.name, text))
    return docs


def print_colored_diff(diff_text: str) -> None:
    for line in diff_text.splitlines():
        if line.startswith("+++") or line.startswith("---"):
            print(_c(line, "1;36"))
        elif line.startswith("@@"):
            print(_c(line, "36"))
        elif line.startswith("+"):
            print(_c(line, "32"))
        elif line.startswith("-"):
            print(_c(line, "31"))
        else:
            print(line)


def make_confirm_prompt(auto_approve_ref: list[bool]):
    def _confirm(preview: ToolActionPreview) -> bool:
        print()
        header_color = "1;31" if preview.dangerous else "1;33"
        print(_c(f"▸ {preview.summary}", header_color))
        if preview.detail:
            print_colored_diff(preview.detail)
        if auto_approve_ref[0] and not preview.dangerous:
            print(_c("  [auto-aprovado via --yes]", "2"))
            return True
        try:
            ans = input(_c("  Aprovar esta ação? [s/N]: ", "1")).strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return False
        return ans in {"s", "sim", "y", "yes"}

    return _confirm


def print_tool_event(event: CodingToolEvent) -> None:
    status = _c("ok", "32") if event.approved else _c("cancelado", "33")
    short_args = ", ".join(f"{k}={str(v)[:45]!r}" for k, v in event.args.items())
    first_line = (event.output.splitlines()[0] if event.output else "")[:90]
    print(_c(f"  🛠️  {event.tool_name}({short_args}) [{status}] -> {first_line}", "2"))


def main() -> None:
    # Carrega automaticamente `deploy/macmini/mnemosine.env` para facilitar no Mac mini
    load_env_file(REPO_ROOT / "deploy" / "macmini" / "mnemosine.env")

    parser = argparse.ArgumentParser(
        description="Mnemosine CLI híbrido (Mnemosine 332M + Qwen + Gemini com ferramentas)."
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path.cwd(),
        help="Diretório do projeto onde o agente pode ler/editar/executar (padrão: pasta atual).",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help=(
            "Checkpoint do Mnemosine 332M "
            "(padrão: MNEMOSINE_CKPT ou runs/332m/tool_agent_int8.pt)."
        ),
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=None,
        help="Tokenizador BPE (padrão: MNEMOSINE_TOKENIZER ou runs/332m/tokenizer.json).",
    )
    parser.add_argument(
        "--cpu-backend",
        type=str,
        default=os.environ.get("MNEMOSINE_CPU_BACKEND", "auto"),
        choices=("auto", "int8-native", "x86", "fbgemm", "qnnpack", "fp32", "none"),
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="auto",
        choices=VALID_MODES,
        help="Motor inicial: auto (padrão), mnemosine, qwen ou gemini.",
    )
    parser.add_argument(
        "--gemini-model",
        type=str,
        default=None,
        help="Modelo Gemini (padrão: GEMINI_MODEL ou gemini-3.5-flash-lite).",
    )
    parser.add_argument(
        "--qwen-model",
        type=str,
        default=None,
        help="Modelo Qwen local (padrão: MNEMOSINE_QWEN_MODEL).",
    )
    parser.add_argument(
        "--notes-dir",
        type=Path,
        default=None,
        help="Pasta de notas BM25 (padrão: MNEMOSINE_NOTES_DIR ou runs/332m/notas).",
    )
    parser.add_argument(
        "--flywheel-log",
        type=Path,
        default=None,
        help="JSONL do Flywheel (padrão: MNEMOSINE_FLYWHEEL_LOG).",
    )
    parser.add_argument(
        "-p",
        "--prompt",
        type=str,
        default=None,
        help="Executa uma única tarefa e encerra (modo não-interativo).",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Auto-aprova edições e comandos não-destrutivos (comandos perigosos ainda perguntam).",
    )
    parser.add_argument(
        "--no-local-model",
        action="store_true",
        help="Não carrega o Mnemosine 332M local (usa apenas Gemini/Qwen).",
    )
    args = parser.parse_args()

    # Resolve caminhos padrão de checkpoint, notas e flywheel
    ckpt_path = args.checkpoint or Path(
        os.environ.get("MNEMOSINE_CKPT", str(REPO_ROOT / "runs" / "332m" / "tool_agent_int8.pt"))
    )
    tok_path = args.tokenizer or Path(
        os.environ.get("MNEMOSINE_TOKENIZER", str(REPO_ROOT / "runs" / "332m" / "tokenizer.json"))
    )
    notes_dir = args.notes_dir
    if notes_dir is None:
        env_notes = os.environ.get("MNEMOSINE_NOTES_DIR", "").strip()
        candidate_notes = Path(env_notes) if env_notes else (REPO_ROOT / "runs" / "332m" / "notas")
        if candidate_notes.is_dir():
            notes_dir = candidate_notes

    user_notes = load_notes_dir(notes_dir)
    private_names = {name for name, _ in user_notes}
    all_docs = list(DEFAULT_KB_DOCS) + user_notes
    retriever = BM25Retriever.from_texts(all_docs, max_chars=400, overlap=50)

    def retrieve_snippets(query: str) -> list[tuple[str, str]]:
        hits = retriever.search(query, top_k=2)
        return [(chunk.source, chunk.text) for chunk, score in hits if score >= 0.5]

    flywheel_path = args.flywheel_log
    if flywheel_path is None:
        env_fw = os.environ.get("MNEMOSINE_FLYWHEEL_LOG", "").strip()
        if env_fw:
            flywheel_path = Path(env_fw)
    flywheel_logger = FlywheelLogger(flywheel_path) if flywheel_path is not None else None

    def load_local_mnemosine() -> MnemosineLocalProvider | None:
        if args.no_local_model or not ckpt_path.is_file() or not tok_path.is_file():
            return None
        print(_c("  ⏳ Carregando Mnemosine 332M local (1ª consulta)...", "2"), flush=True)
        device = get_device("auto")
        tokenizer = BPETokenizer.load(tok_path)
        model, payload = load_checkpoint(ckpt_path, device=device)
        model, backend_tag = optimize_for_cpu_inference(model, backend=args.cpu_backend)
        registry = ToolRegistry(
            [make_calc_tool(), make_bm25_search_tool(retriever, top_k=1, min_score=0.5)]
        )
        protocol = agent_protocol_from_payload(payload)
        agent = ToolAgent(
            model=model,
            tokenizer=tokenizer,
            registry=registry,
            device=device,
            protocol=protocol,
        )
        print(_c(f"  ✓ Mnemosine 332M pronto ({backend_tag} | {protocol})", "2"), flush=True)
        return MnemosineLocalProvider(agent=agent, max_steps=3, max_tokens_per_step=90)

    loader = (
        load_local_mnemosine
        if (not args.no_local_model and ckpt_path.is_file() and tok_path.is_file())
        else None
    )

    toolbox = WorkspaceToolbox(root=args.workspace, bm25_search_fn=retrieve_snippets)
    cli = HybridCodingCLI(
        toolbox=toolbox,
        gemini_provider=GeminiAPIProvider(model_name=args.gemini_model),
        qwen_provider=QwenLocalProvider(model_id=args.qwen_model),
        mnemosine_loader=loader,
        retriever_fn=retrieve_snippets,
        flywheel_logger=flywheel_logger,
    )

    auto_approve = [bool(args.yes)]
    confirm_fn = make_confirm_prompt(auto_approve)
    active_mode = args.mode

    def run_once(question: str) -> None:
        try:
            res = cli.ask(
                question,
                mode=active_mode,
                confirm_fn=confirm_fn,
                on_tool_event=print_tool_event,
                private_docs=private_names,
            )
        except Exception as exc:
            print(_c(f"\n⚠️ Erro ({active_mode}): {exc}\n", "1;31"))
            return

        print()
        print(res.answer)
        meta = [res.provider_label, f"{res.elapsed_sec:.1f}s"]
        if res.escalated and res.escalation_reason:
            meta.append(f"escalado: {res.escalation_reason}")
        if res.tool_events:
            meta.append(f"{len(res.tool_events)} ferramenta(s)")
        print(_c("─ " + " · ".join(meta), "2"))
        print()

    if args.prompt:
        run_once(args.prompt)
        return

    print(_c("🧠 Mnemosine CLI Híbrido", "1;36"))
    for line in cli.status_lines():
        print(_c(f"   {line}", "2"))
    print(
        _c(
            "   Comandos: /auto /mnemosine /qwen /gemini /status /clear /yes /ask /help | sair\n",
            "2",
        )
    )

    while True:
        try:
            prompt_tag = _c(f"mnemosine [{active_mode}]> ", "1;35")
            user_input = input(prompt_tag).strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAté mais!")
            break

        if not user_input:
            continue
        low = user_input.lower()
        if low in {"sair", "exit", "quit", "/quit", "/exit"}:
            print("Até mais!")
            break
        if low.startswith("/"):
            cmd = low.lstrip("/")
            if cmd in VALID_MODES:
                active_mode = cmd
                print(_c(f"✓ Modo alterado para: {active_mode}", "32"))
            elif cmd == "status":
                for line in cli.status_lines():
                    print(f"  {line}")
                print(f"  Confirmação: {'auto (--yes)' if auto_approve[0] else 'perguntar [s/N]'}")
            elif cmd == "clear":
                cli.reset_session()
                print(_c("✓ Histórico limpo.", "32"))
            elif cmd == "yes":
                auto_approve[0] = True
                print(
                    _c(
                        "✓ Auto-aprovação ligada (comandos perigosos ainda pedem confirmação).",
                        "33",
                    )
                )
            elif cmd == "ask":
                auto_approve[0] = False
                print(_c("✓ Confirmação manual [s/N] ligada.", "32"))
            elif cmd == "help":
                print(
                    "  /auto       Mnemosine local para contas/notas; Gemini p/ código/workspace\n"
                    "  /mnemosine  Força Mnemosine 332M local\n"
                    "  /qwen       Força Qwen local offline\n"
                    "  /gemini     Força Gemini Coding Agent (arquivos, diff, terminal)\n"
                    "  /status     Mostra motores, workspace e contador do flywheel\n"
                    "  /clear      Limpa memória da sessão de código\n"
                    "  /yes | /ask Liga/desliga confirmação automática de edições\n"
                    "  sair        Encerra o CLI"
                )
            else:
                print(_c(f"Comando desconhecido: {user_input} (use /help)", "33"))
            continue

        run_once(user_input)


if __name__ == "__main__":
    main()
