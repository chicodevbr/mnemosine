"""Mnemosine CLI híbrido (estilo mini agy / Claude Code no terminal).

Combina:
- Mnemosine 332M local (lazy-load: abre instantâneo, ~9,8s em `fp32` para contas e notas)
- Qwen local sob demanda (offline)
- Google Gemini (Function Calling nativo com ferramentas de arquivo, grep, diff e terminal)
- Flywheel automático (`MNEMOSINE_FLYWHEEL_LOG`) + proteção `[s/N]` antes de editar/executar.

Uso (depois de `uv tool install --editable ~/repos/mnemosine`, de qualquer pasta):
    mnemosine                                   # trabalha na pasta atual
    mnemosine --workspace /caminho/do/projeto
    mnemosine -p "Explique a estrutura do projeto"
    mnemosine --mostrar-config                  # de onde vieram configuração e modelo

Dentro do repositório também funciona `uv run mnemosine` (ou o antigo
`uv run python scripts/mnemosine_cli.py`).

Configuração (a primeira que definir uma variável vence; o shell vence todas):
1. `--config ARQUIVO` ou `MNEMOSINE_ENV_FILE`;
2. `~/.config/mnemosine/mnemosine.env` (ou `$XDG_CONFIG_HOME/mnemosine/mnemosine.env`);
3. `deploy/macmini/mnemosine.env` do repositório, quando instalado em modo editável.

Modelo, tokenizador e notas: `MNEMOSINE_CKPT`, `MNEMOSINE_TOKENIZER` e
`MNEMOSINE_NOTES_DIR`; sem elas, a pasta de dados (`MNEMOSINE_HOME`, ou `runs/332m` do
repositório em modo editável, ou `~/.local/share/mnemosine`).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from mnemosine.agents import (
    EXTERNAL_PROVIDER_NAMES,
    VALID_MODES,
    CodingToolEvent,
    CodingTurnResult,
    FlywheelLogger,
    GeminiAPIProvider,
    HTTPMCPClient,
    HybridCodingCLI,
    MCPServerConfig,
    MnemosineLocalProvider,
    QwenLocalProvider,
    ToolActionPreview,
    ToolAgent,
    ToolRegistry,
    WorkspaceToolbox,
    agent_protocol_from_payload,
    drop_private_snippets,
    make_bm25_search_tool,
    make_calc_tool,
    parse_mcp_servers_spec,
    parse_provider_chain,
    private_notes_to_apis_allowed,
    redact_secrets,
)
from mnemosine.quant import optimize_for_cpu_inference
from mnemosine.rag import BM25Retriever
from mnemosine.tokenizer import BPETokenizer
from mnemosine.train import load_checkpoint
from mnemosine.utils import get_device


def find_repo_root() -> Path | None:
    """Raiz do repositório quando o pacote roda do código-fonte (instalação editável).

    Instalado como pacote comum (wheel), não há repositório: aí a configuração vem de
    `~/.config/mnemosine` e os dados de `MNEMOSINE_HOME`.
    """
    candidate = Path(__file__).resolve().parents[2]
    pyproject = candidate / "pyproject.toml"
    try:
        if pyproject.is_file() and 'name = "mnemosine"' in pyproject.read_text("utf-8"):
            return candidate
    except OSError:
        return None
    return None


REPO_ROOT = find_repo_root()


def user_config_dir() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME", "").strip()
    return (Path(base).expanduser() if base else Path.home() / ".config") / "mnemosine"


def config_candidates(explicit: Path | None = None) -> list[Path]:
    """Arquivos de configuração em ordem de prioridade (o primeiro vence)."""
    candidates: list[Path] = []
    env_file = os.environ.get("MNEMOSINE_ENV_FILE", "").strip()
    if explicit is not None:
        candidates.append(explicit.expanduser())
    elif env_file:
        candidates.append(Path(env_file).expanduser())
    candidates.append(user_config_dir() / "mnemosine.env")
    if REPO_ROOT is not None:
        candidates.append(REPO_ROOT / "deploy" / "macmini" / "mnemosine.env")
    return candidates


def load_config_files(explicit: Path | None = None) -> list[Path]:
    """Carrega os arquivos existentes; devolve os que foram lidos (para `--mostrar-config`).

    `load_env_file` não sobrescreve variável já definida, então carregar na ordem de
    prioridade faz o primeiro arquivo vencer, e o shell vencer todos.
    """
    if explicit is not None and not explicit.expanduser().is_file():
        raise SystemExit(f"Arquivo de configuração não encontrado: {explicit}")
    loaded: list[Path] = []
    for path in config_candidates(explicit):
        if path.is_file():
            load_env_file(path)
            loaded.append(path)
    return loaded


def default_data_dir() -> Path:
    """Pasta com modelo, tokenizador e notas quando as variáveis específicas não existem."""
    home = os.environ.get("MNEMOSINE_HOME", "").strip()
    if home:
        return Path(home).expanduser()
    if REPO_ROOT is not None:
        return REPO_ROOT / "runs" / "332m"
    return Path.home() / ".local" / "share" / "mnemosine"


def resolve_paths(
    checkpoint: Path | None,
    tokenizer: Path | None,
    notes_dir: Path | None,
) -> tuple[Path, Path, Path]:
    """Argumento > variável de ambiente > pasta de dados padrão."""
    data = default_data_dir()

    def _pick(arg: Path | None, env: str, default: Path) -> Path:
        if arg is not None:
            return arg.expanduser()
        value = os.environ.get(env, "").strip()
        return Path(value).expanduser() if value else default

    return (
        _pick(checkpoint, "MNEMOSINE_CKPT", data / "tool_agent_int8.pt"),
        _pick(tokenizer, "MNEMOSINE_TOKENIZER", data / "tokenizer.json"),
        _pick(notes_dir, "MNEMOSINE_NOTES_DIR", data / "notas"),
    )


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


def make_confirm_prompt(
    auto_approve_ref: list[bool], commands_ok_ref: list[bool] | None = None
):
    """Pergunta antes de cada ação que muda o workspace.

    `auto_approve_ref[0]`: edições de arquivo passam direto (o diff aparece na tela).
    `commands_ok_ref[0]`: comandos de terminal passam direto pelo resto da sessão; liga
    quando a resposta é `t`. Comandos marcados como perigosos sempre perguntam.
    """
    commands_ok = commands_ok_ref if commands_ok_ref is not None else [False]

    def _confirm(preview: ToolActionPreview) -> bool:
        print()
        header_color = "1;31" if preview.dangerous else "1;33"
        print(_c(f"▸ {preview.summary}", header_color))
        if preview.detail:
            print_colored_diff(preview.detail)
        # Comandos rodam fora do workspace e o filtro de "perigoso" é uma lista de padrões
        # que não pega tudo: só passam direto depois de um `t` explícito nesta sessão.
        is_command = preview.tool_name == "run_command"
        if not preview.dangerous:
            if not is_command and auto_approve_ref[0]:
                print(_c("  [edição aprovada automaticamente]", "2"))
                return True
            if is_command and commands_ok[0]:
                print(_c("  [comando aprovado: `t` nesta sessão]", "2"))
                return True
        options = "[s/N]" if preview.dangerous else "[s/N/t=todos nesta sessão]"
        try:
            ans = input(_c(f"  Aprovar esta ação? {options}: ", "1")).strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            return False
        if ans in {"t", "todos", "todas", "a", "all"} and not preview.dangerous:
            if is_command:
                commands_ok[0] = True
            else:
                auto_approve_ref[0] = True
            return True
        return ans in {"s", "sim", "y", "yes"}

    return _confirm


def print_tool_event(event: CodingToolEvent) -> None:
    status = _c("ok", "32") if event.approved else _c("cancelado", "33")
    masked_pairs: list[str] = []
    for k, v in event.args.items():
        if k.lower() in {"chave", "token", "secret", "password", "senha"}:
            s = str(v)
            shown = f"***{s[-4:]}" if len(s) > 4 else "***"
            masked_pairs.append(f"{k}={shown!r}")
        else:
            masked_pairs.append(f"{k}={redact_secrets(str(v))[:45]!r}")
    short_args = ", ".join(masked_pairs)
    first_line = redact_secrets(event.output.splitlines()[0] if event.output else "")[:90]
    print(_c(f"  🛠️  {event.tool_name}({short_args}) [{status}] -> {first_line}", "2"))


def resolve_flywheel_path(flywheel_arg: Path | None) -> Path | None:
    """Resolve JSONL do Flywheel: argumento > env MNEMOSINE_FLYWHEEL_LOG > pasta de dados."""
    if flywheel_arg is not None:
        return flywheel_arg.expanduser()
    env_fw = os.environ.get("MNEMOSINE_FLYWHEEL_LOG")
    if env_fw is not None:
        cleaned = env_fw.strip()
        if not cleaned or cleaned.lower() in {"0", "off", "false", "none"}:
            return None
        return Path(cleaned).expanduser()
    return default_data_dir() / "flywheel" / "escalations.jsonl"


def print_config_report(
    loaded_configs: list[Path],
    workspace: Path,
    ckpt_path: Path,
    tok_path: Path,
    notes_dir: Path,
    flywheel_path: Path | None = None,
    mcp_configs: list[MCPServerConfig] | None = None,
) -> None:
    """Diagnóstico para quando o CLI roda fora do repositório e algo não é encontrado."""

    def _estado(path: Path) -> str:
        return _c("ok", "32") if path.exists() else _c("não encontrado", "31")

    print(_c("Mnemosine: configuração", "1;36"))
    print(f"  repositório     : {REPO_ROOT or 'não (instalado como pacote)'}")
    lidos = {p.resolve() for p in loaded_configs}
    for path in config_candidates():
        marca = _c("lido", "32") if path.resolve() in lidos else "ausente"
        print(f"  config          : {path} [{marca}]")
    print(f"  pasta de dados  : {default_data_dir()}")
    print(f"  workspace       : {workspace}")
    print(f"  checkpoint      : {ckpt_path} [{_estado(ckpt_path)}]")
    print(f"  tokenizador     : {tok_path} [{_estado(tok_path)}]")
    print(f"  notas           : {notes_dir} [{_estado(notes_dir)}]")
    print(f"  flywheel        : {flywheel_path or 'desativado'}")
    print(f"  GEMINI_API_KEY  : {'definida' if os.environ.get('GEMINI_API_KEY') else 'ausente'}")
    print(f"  GROQ_API_KEY    : {'definida' if os.environ.get('GROQ_API_KEY') else 'ausente'}")
    print(f"  DEEPSEEK_API_KEY: {'definida' if os.environ.get('DEEPSEEK_API_KEY') else 'ausente'}")
    grok_set = bool(os.environ.get("XAI_API_KEY") or os.environ.get("GROK_API_KEY"))
    print(f"  XAI/GROK_API_KEY: {'definida' if grok_set else 'ausente'}")
    print(f"  cadeia failover : {' -> '.join(parse_provider_chain())}")
    if mcp_configs:
        for cfg in mcp_configs:
            tok_tag = "com token" if cfg.bearer_token else "sem token"
            print(f"  MCP ({cfg.name:<10}): {cfg.url} [{tok_tag}]")
    else:
        print("  MCP             : nenhum configurado (use MNEMOSINE_MCP_SERVERS ou --mcp)")


def main(argv: list[str] | None = None) -> None:
    # A configuração precisa ser lida antes do parser (alguns padrões vêm do ambiente)
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", type=Path, default=None)
    pre_args, _ = pre.parse_known_args(argv)
    loaded_configs = load_config_files(pre_args.config)

    parser = argparse.ArgumentParser(
        prog="mnemosine",
        description="Mnemosine CLI híbrido (Mnemosine 332M + Qwen + Gemini com ferramentas).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Arquivo .env de configuração (padrão: MNEMOSINE_ENV_FILE, "
        "~/.config/mnemosine/mnemosine.env ou o do repositório).",
    )
    parser.add_argument(
        "--mostrar-config",
        action="store_true",
        help="Mostra de onde vieram configuração, modelo e notas, e sai.",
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
            "(padrão: MNEMOSINE_CKPT ou <pasta de dados>/tool_agent_int8.pt)."
        ),
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=None,
        help="Tokenizador BPE (padrão: MNEMOSINE_TOKENIZER ou <pasta de dados>/tokenizer.json).",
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
        help="Pasta de notas BM25 (padrão: MNEMOSINE_NOTES_DIR ou <pasta de dados>/notas).",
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
        help="Aprova também os comandos de terminal sem perguntar (os perigosos sempre "
        "perguntam). Edições de arquivo já passam direto, mostrando o diff.",
    )
    parser.add_argument(
        "--ask",
        action="store_true",
        help="Pergunta [s/N] antes de cada edição de arquivo também.",
    )
    parser.add_argument(
        "--no-local-model",
        action="store_true",
        help="Não carrega o Mnemosine 332M local (usa apenas Gemini/Qwen).",
    )
    parser.add_argument(
        "--mcp",
        action="append",
        default=[],
        help="Servidor MCP HTTP remoto (ex.: cassandra=https://.../mcp). "
        "Também lido de MNEMOSINE_MCP_SERVERS.",
    )
    args = parser.parse_args(argv)
    args.workspace = args.workspace.expanduser().resolve()

    try:
        mcp_configs = parse_mcp_servers_spec(cli_specs=args.mcp)
    except ValueError as exc:
        raise SystemExit(f"Erro na configuração MCP: {exc}") from exc

    # Resolve caminhos padrão de checkpoint, notas e flywheel
    ckpt_path, tok_path, candidate_notes = resolve_paths(
        args.checkpoint, args.tokenizer, args.notes_dir
    )
    notes_dir: Path | None = candidate_notes if candidate_notes.is_dir() else None
    flywheel_path = resolve_flywheel_path(args.flywheel_log)

    if args.mostrar_config:
        print_config_report(
            loaded_configs,
            args.workspace,
            ckpt_path,
            tok_path,
            candidate_notes,
            flywheel_path=flywheel_path,
            mcp_configs=mcp_configs,
        )
        return

    user_notes = load_notes_dir(notes_dir)
    private_names = {name for name, _ in user_notes}
    all_docs = list(DEFAULT_KB_DOCS) + user_notes
    retriever = BM25Retriever.from_texts(all_docs, max_chars=400, overlap=50)

    def retrieve_snippets(query: str) -> list[tuple[str, str]]:
        hits = retriever.search(query, top_k=2)
        return [(chunk.source, chunk.text) for chunk, score in hits if score >= 0.5]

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

    def retrieve_for_apis(query: str) -> list[tuple[str, str]]:
        """Busca de notas que as APIs externas usam: sem as notas pessoais, salvo opt-in."""
        hits = retrieve_snippets(query)
        if private_notes_to_apis_allowed():
            return hits
        return drop_private_snippets(hits, private_names)

    mcp_clients: list[HTTPMCPClient] = []
    for cfg in mcp_configs:
        client = HTTPMCPClient(cfg)
        try:
            tools = client.discover_tools()
            mcp_clients.append(client)
            print(
                _c(f"  ✓ MCP '{cfg.name}' conectado ({len(tools)} ferramenta(s))", "2"),
                flush=True,
            )
        except Exception as exc:
            print(_c(f"  ⚠ MCP '{cfg.name}' indisponível: {exc}", "33"), flush=True)

    toolbox = WorkspaceToolbox(
        root=args.workspace,
        bm25_search_fn=retrieve_for_apis,
        mcp_clients=mcp_clients,
        enable_fetch_url=True,
    )
    cli = HybridCodingCLI(
        toolbox=toolbox,
        gemini_provider=GeminiAPIProvider(model_name=args.gemini_model),
        qwen_provider=QwenLocalProvider(model_id=args.qwen_model),
        mnemosine_loader=loader,
        retriever_fn=retrieve_snippets,
        flywheel_logger=flywheel_logger,
    )

    auto_approve = [not args.ask]
    commands_ok = [bool(args.yes)]
    confirm_fn = make_confirm_prompt(auto_approve, commands_ok)
    active_mode = args.mode
    last_turn: list[CodingTurnResult | None] = [None]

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

        last_turn[0] = res
        print()
        print(res.answer)
        meta = [res.provider_label, f"{res.elapsed_sec:.1f}s"]
        if res.escalated and res.display_reason:
            meta.append(f"escalado: {res.display_reason}")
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
            "   Modos: /auto /mnemosine /qwen /gemini /groq /deepseek /grok /openai\n"
            "   Ações: /mcp /aprovar /status /clear /yes /ask /help | sair\n",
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
            elif cmd in {"aprovar", "like"}:
                if flywheel_logger is None:
                    print(_c("⚠ Flywheel desativado.", "33"))
                elif last_turn[0] is None:
                    print(_c("⚠ Nenhuma resposta ainda para aprovar.", "33"))
                else:
                    turn = last_turn[0]
                    uses_priv = any(
                        ev.tool_name == "search_notes"
                        and any(f"[{doc}]" in ev.output for doc in private_names)
                        for ev in turn.tool_events
                    )
                    flywheel_logger.log_record(
                        prompt=turn.question,
                        response=turn.answer[:400] if turn.tool_events else turn.answer,
                        source=(
                            "teacher"
                            if turn.provider in (*EXTERNAL_PROVIDER_NAMES, "qwen")
                            else "user"
                        ),
                        rating=1,
                        verified=True,
                        private=uses_priv,
                        provider=turn.provider,
                        provider_label=turn.provider_label,
                        escalated=turn.escalated,
                        escalation_reason=turn.escalation_reason,
                        failover=turn.failover,
                    )
                    tag = " (privado)" if uses_priv else ""
                    print(_c(f"✓ Última resposta confirmada no flywheel{tag}!", "32"))
            elif cmd == "mcp":
                if not toolbox.mcp_clients:
                    print(
                        "  Nenhum servidor MCP conectado. Use `--mcp nome=https://.../mcp` "
                        "ou `MNEMOSINE_MCP_SERVERS` no mnemosine.env."
                    )
                else:
                    for client in toolbox.mcp_clients:
                        tok_tag = "com token" if client.config.bearer_token else "sem token"
                        print(f"  MCP {client.name} ({client.url} · {tok_tag}):")
                        for t in client.tools:
                            perm = "leitura" if t.read_only else "escrita [s/N]"
                            print(f"    - {t.local_name} [{perm}]")
            elif cmd == "status":
                for line in cli.status_lines():
                    print(f"  {line}")
                edits = "automáticas" if auto_approve[0] else "perguntar"
                cmds = "automáticos" if commands_ok[0] else "perguntar"
                print(f"  Confirmação: edições {edits}; comandos {cmds} (perigosos perguntam)")
            elif cmd == "clear":
                cli.reset_session()
                print(_c("✓ Histórico limpo.", "32"))
            elif cmd == "yes":
                auto_approve[0] = True
                commands_ok[0] = True
                print(
                    _c(
                        "✓ Edições e comandos aprovados direto (perigosos ainda perguntam).",
                        "33",
                    )
                )
            elif cmd == "ask":
                auto_approve[0] = False
                commands_ok[0] = False
                print(_c("✓ Confirmação manual [s/N] ligada para edições e comandos.", "32"))
            elif cmd == "help":
                print(
                    "  /auto       Mnemosine local (contas/notas) + failover de APIs p/ código\n"
                    "  /mnemosine  Força Mnemosine 332M local\n"
                    "  /qwen       Força Qwen local offline\n"
                    "  /gemini     Força Google Gemini (arquivos, diff, terminal)\n"
                    "  /groq       Força Groq (openai/gpt-oss-120b, tier grátis rápido)\n"
                    "  /deepseek   Força DeepSeek (deepseek-chat)\n"
                    "  /grok       Força xAI Grok (grok-3-mini)\n"
                    "  /openai     Força endpoint OpenAI-compatible (OpenAI/OpenRouter/Ollama)\n"
                    "  /mcp        Lista servidores e ferramentas MCP conectados\n"
                    "  /aprovar    Confirma a última resposta (verified=true) no flywheel\n"
                    "  /status     Mostra motores, cadeia de failover e contador do flywheel\n"
                    "  /clear      Limpa memória da sessão de código\n"
                    "  /yes        Aprova edições e comandos direto (perigosos perguntam)\n"
                    "  /ask        Volta a perguntar [s/N] antes de cada ação\n"
                    "  sair        Encerra o CLI"
                )
            else:
                print(_c(f"Comando desconhecido: {user_input} (use /help)", "33"))
            continue

        run_once(user_input)


if __name__ == "__main__":
    main()
