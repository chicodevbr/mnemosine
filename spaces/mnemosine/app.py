"""Interface web mobile-first (Gradio) do Agente Mnemosine 332M INT8 para Hugging Face Spaces.

Visual editorial escuro (inspirado em apps modernos de IA) com cartões expansíveis de
ferramentas (`<tool>` / `<obs>`), chips de prompts rápidos e memória BM25 ao vivo.

Roda 24/7 em CPU gratuita no Hugging Face Spaces (~335 MB em INT8) ou localmente:
    gradio spaces/mnemosine/app.py
"""

from __future__ import annotations

import html
import os
import re
from pathlib import Path
from typing import Any

from mnemosine.agents import (
    AgentStep,
    FlywheelLogger,
    GeminiAPIProvider,
    HybridRouter,
    MnemosineLocalProvider,
    QwenLocalProvider,
    RouteResult,
    ToolAgent,
    ToolRegistry,
    agent_protocol_from_payload,
    build_openai_compat_providers,
    make_bm25_search_tool,
    make_calc_tool,
    uses_private_docs,
)
from mnemosine.quant import model_memory_bytes, optimize_for_cpu_inference
from mnemosine.rag import BM25Retriever
from mnemosine.tokenizer import BPETokenizer
from mnemosine.train import load_checkpoint
from mnemosine.utils import get_device

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("MNEMOSINE_CKPT", str(APP_DIR / "tool_agent_int8.pt")))
TOKENIZER_PATH = Path(os.environ.get("MNEMOSINE_TOKENIZER", str(APP_DIR / "tokenizer.json")))
# Pasta onde as notas indexadas pela interface são gravadas (sobrevivem a reinícios).
# Sem a variável, as notas ficam só na memória (comportamento do Hugging Face Spaces).
_NOTES_ENV = os.environ.get("MNEMOSINE_NOTES_DIR", "").strip()
NOTES_DIR = Path(_NOTES_ENV) if _NOTES_ENV else None

# Arquivo JSONL do Data Flywheel (escaladas Gemini/Qwen gravadas para futuro retreino).
_FLYWHEEL_ENV = os.environ.get("MNEMOSINE_FLYWHEEL_LOG", "").strip()
FLYWHEEL_LOG_PATH = Path(_FLYWHEEL_ENV) if _FLYWHEEL_ENV else None

_UNSAFE_FILENAME_RE = re.compile(r"[^\w.\-]+", flags=re.UNICODE)


def paid_apis_allowed(
    auth_value: str | None,
    override: str | None,
    host: str | None = None,
) -> bool:
    """APIs externas (Gemini, Groq, DeepSeek, Grok, OpenAI) só em loopback ou com senha.

    Sem `MNEMOSINE_AUTH` em `0.0.0.0` (ex.: Hugging Face Space público), qualquer pessoa
    com o link gastaria a sua cota. Em `127.0.0.1`/`localhost` (ex.: Mac mini local via
    `iniciar.sh`), a interface só aceita conexões da própria máquina.
    """
    if (override or "").strip() == "1":
        return True
    if (host or "").strip().lower() in {"127.0.0.1", "localhost", "::1"}:
        return True
    return parse_auth(auth_value) is not None


def parse_auth(value: str | None) -> tuple[str, str] | None:
    """Lê `MNEMOSINE_AUTH="usuario:senha"`; vazio ou malformado = sem senha."""
    if not value or ":" not in value:
        return None
    user, password = value.split(":", 1)
    if not user or not password:
        return None
    return user, password


def safe_note_filename(title: str) -> str:
    """Nome de arquivo seguro para a nota: sem barras, sem `..`, terminando em .txt/.md."""
    name = Path((title or "").strip()).name
    name = _UNSAFE_FILENAME_RE.sub("_", name).strip("._") or "nota_usuario"
    if not name.endswith((".txt", ".md")):
        name += ".txt"
    return name[:120]


def load_saved_notes(notes_dir: Path | None) -> list[tuple[str, str]]:
    """Carrega as notas gravadas em disco (ordem alfabética, para ser determinístico)."""
    if notes_dir is None or not notes_dir.is_dir():
        return []
    notes: list[tuple[str, str]] = []
    for path in sorted(notes_dir.iterdir()):
        if path.suffix in {".txt", ".md"} and path.is_file():
            text = path.read_text(encoding="utf-8", errors="ignore").strip()
            if text:
                notes.append((path.name, text))
    return notes


def save_note(notes_dir: Path | None, title: str, content: str) -> str:
    """Grava a nota em `notes_dir` (se configurada) e devolve o nome final do arquivo."""
    name = safe_note_filename(title)
    if notes_dir is not None:
        notes_dir.mkdir(parents=True, exist_ok=True)
        (notes_dir / name).write_text(content + "\n", encoding="utf-8")
    return name


INITIAL_KB_DOCS: list[tuple[str, str]] = [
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
        "historia_brasil.txt",
        "A independência do Brasil foi proclamada em 7 de setembro de 1822 por Dom Pedro I, às "
        "margens do rio Ipiranga, em São Paulo.",
    ),
    (
        "chinchilla_scaling.txt",
        "A regra de Chinchilla (DeepMind, 2022) indica que o equilíbrio ótimo entre tamanho do "
        "modelo e dados de pré-treinamento é de aproximadamente 20 tokens por parâmetro.",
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

QUICK_PROMPTS: list[tuple[str, str]] = [
    ("💸 Desconto 25%", "Um livro custa 48 reais e está com 25% de desconto. Quanto pago?"),
    ("🇧🇷 Capital", "Qual é a capital do Brasil e em que região ela fica?"),
    ("📖 Dom Casmurro", "Quem escreveu Dom Casmurro e em que ano foi publicado?"),
    ("📦 2 passos", "Uma caixa tem 7 pacotes com 6 canetas cada. Tiro 9 canetas. Quantos restam?"),
    ("⚽ Copa 2034", "Que seleção vai ganhar a Copa do Mundo de 2034?"),
]

CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --mn-bg: #0b0f19;
  --mn-surface: #111827;
  --mn-surface-2: #1a2234;
  --mn-border: rgba(148, 163, 184, 0.16);
  --mn-accent: #818cf8;
  --mn-accent-2: #38bdf8;
  --mn-text: #f1f5f9;
  --mn-muted: #94a3b8;
}

body, .gradio-container {
  background: radial-gradient(circle at top left, #171f36 0%, #0b0f19 52%, #070a12 100%) !important;
  color: var(--mn-text) !important;
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}

.gradio-container {
  max-width: 820px !important;
  margin: 0 auto !important;
  padding: 14px 12px 28px !important;
}

.mn-hero {
  background: linear-gradient(135deg, rgba(99, 102, 241, 0.16), rgba(56, 189, 248, 0.08));
  border: 1px solid rgba(129, 140, 248, 0.28);
  border-radius: 18px;
  padding: 16px 18px;
  margin-bottom: 12px;
  backdrop-filter: blur(12px);
}

.mn-hero-top {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  flex-wrap: wrap;
}

.mn-title {
  font-size: 1.25rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: #f8fafc;
  display: flex;
  align-items: center;
  gap: 8px;
}

.mn-status {
  font-size: 0.75rem;
  font-weight: 600;
  color: #34d399;
  background: rgba(16, 185, 129, 0.14);
  border: 1px solid rgba(52, 211, 153, 0.3);
  padding: 3px 10px;
  border-radius: 999px;
}

.mn-sub {
  margin-top: 6px;
  font-size: 0.86rem;
  color: #cbd5e1;
  line-height: 1.45;
}

.mn-pills {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 10px;
}

.mn-pill {
  font-size: 0.72rem;
  font-family: 'JetBrains Mono', monospace;
  color: #c7d2fe;
  background: rgba(15, 23, 42, 0.75);
  border: 1px solid var(--mn-border);
  padding: 3px 9px;
  border-radius: 999px;
}

#mn-chatbot {
  background: rgba(17, 24, 39, 0.82) !important;
  border: 1px solid var(--mn-border) !important;
  border-radius: 18px !important;
  box-shadow: 0 14px 36px rgba(0, 0, 0, 0.35) !important;
}

#mn-chatbot .message.user {
  background: linear-gradient(135deg, #4f46e5, #6366f1) !important;
  color: #ffffff !important;
  border: none !important;
  border-radius: 16px 16px 4px 16px !important;
  padding: 10px 14px !important;
}

#mn-chatbot .message.bot {
  background: #172033 !important;
  color: #f1f5f9 !important;
  border: 1px solid var(--mn-border) !important;
  border-radius: 16px 16px 16px 4px !important;
  padding: 12px 15px !important;
}

.mn-answer {
  font-size: 0.96rem;
  line-height: 1.55;
  color: #f8fafc;
}

.mn-trace-box {
  margin-top: 10px;
  background: rgba(11, 15, 25, 0.75);
  border: 1px solid rgba(129, 140, 248, 0.22);
  border-radius: 12px;
  padding: 8px 11px;
  font-size: 0.8rem;
}

.mn-trace-box summary {
  cursor: pointer;
  color: #a5b4fc;
  font-weight: 500;
  user-select: none;
}

.mn-step {
  margin-top: 8px;
  padding-top: 8px;
  border-top: 1px dashed rgba(148, 163, 184, 0.18);
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.75rem;
  line-height: 1.45;
}

.mn-tool-call { color: #38bdf8; }
.mn-tool-obs { color: #cbd5e1; margin-top: 3px; opacity: 0.92; }

.mn-meta {
  margin-top: 8px;
  font-size: 0.72rem;
  color: var(--mn-muted);
}

.mn-chip-row {
  gap: 6px !important;
  margin: 8px 0 !important;
  flex-wrap: wrap !important;
}

.mn-chip-btn {
  min-width: auto !important;
  flex: 0 1 auto !important;
  background: rgba(30, 41, 59, 0.85) !important;
  border: 1px solid var(--mn-border) !important;
  color: #e2e8f0 !important;
  border-radius: 999px !important;
  font-size: 0.78rem !important;
  padding: 6px 12px !important;
}

.mn-chip-btn:hover {
  border-color: var(--mn-accent) !important;
  background: rgba(99, 102, 241, 0.2) !important;
}

.mn-input-row {
  background: rgba(17, 24, 39, 0.92);
  border: 1px solid rgba(129, 140, 248, 0.3);
  border-radius: 16px;
  padding: 6px;
  align-items: center !important;
  gap: 6px !important;
}

#mn-textbox textarea {
  background: transparent !important;
  border: none !important;
  color: #f8fafc !important;
  font-size: 0.95rem !important;
  box-shadow: none !important;
}

#mn-send-btn {
  background: linear-gradient(135deg, #4f46e5, #0ea5e9) !important;
  color: #ffffff !important;
  border: none !important;
  border-radius: 12px !important;
  font-weight: 600 !important;
  min-width: 82px !important;
}

#mn-clear-btn {
  background: rgba(30, 41, 59, 0.85) !important;
  color: #cbd5e1 !important;
  border: 1px solid var(--mn-border) !important;
  border-radius: 12px !important;
  min-width: 46px !important;
}

#mn-mode-bar {
  background: rgba(17, 24, 39, 0.72) !important;
  border: 1px solid var(--mn-border) !important;
  border-radius: 14px !important;
  padding: 6px 10px !important;
  margin-bottom: 6px !important;
}

#mn-mode-bar .wrap {
  gap: 6px !important;
}

.mn-badge {
  display: inline-block;
  font-family: 'JetBrains Mono', monospace;
  font-size: 0.72rem;
  color: #c7d2fe;
  background: rgba(99, 102, 241, 0.16);
  border: 1px solid rgba(129, 140, 248, 0.3);
  border-radius: 999px;
  padding: 2px 8px;
  margin-right: 6px;
}

.mn-badge-escalated {
  color: #7dd3fc;
  background: rgba(14, 165, 233, 0.16);
  border-color: rgba(56, 189, 248, 0.35);
}

footer { display: none !important; }
"""


def build_agent_runtime(
    ckpt_path: Path,
    tok_path: Path,
    extra_docs: list[tuple[str, str]] | None = None,
    cpu_backend: str | None = None,
) -> tuple[ToolAgent, str]:
    """Carrega modelo + tokenizador e cria `ToolAgent` pronto para inferência."""
    device = get_device("auto")
    tokenizer = BPETokenizer.load(tok_path)
    model, payload = load_checkpoint(ckpt_path, device=device)
    chosen_backend = cpu_backend or os.environ.get("MNEMOSINE_CPU_BACKEND", "auto")
    model, active_backend = optimize_for_cpu_inference(model, backend=chosen_backend)
    docs = list(INITIAL_KB_DOCS) + list(extra_docs or [])
    retriever = BM25Retriever.from_texts(docs, max_chars=400, overlap=50)
    registry = ToolRegistry(
        [make_calc_tool(), make_bm25_search_tool(retriever, top_k=1, min_score=0.5)]
    )
    agent = ToolAgent(
        model=model,
        tokenizer=tokenizer,
        registry=registry,
        device=device,
        # Mesmo protocolo do treino, lido do checkpoint (checkpoints antigos: resposta-v0)
        protocol=agent_protocol_from_payload(payload),
    )
    quant = payload.get("quantization") or "fp32"
    ram_mb = model_memory_bytes(model) / (1024**2)
    info = f"{ckpt_path.name} · {quant} ({active_backend}) · {ram_mb:.0f} MB · {device}"
    return agent, info


def format_agent_reply(
    answer: str,
    full_trace: str,
    num_steps: int,
    elapsed_sec: float,
    show_trace: bool,
    steps: list[AgentStep] | None = None,
    provider_label: str | None = None,
    escalated: bool = False,
    escalation_reason: str | None = None,
    context_docs: list[str] | None = None,
) -> str:
    """Formata resposta com cartão expansível moderno para mobile e desktop."""
    safe_answer = html.escape(answer.strip() or "(sem resposta)").replace("\n", "<br>")
    blocks = [f'<div class="mn-answer">{safe_answer}</div>']

    if show_trace and (steps or full_trace):
        label = (
            f"🛠️ {num_steps} ferramenta(s) usada(s) · ver raciocínio"
            if num_steps > 0
            else "🧠 Ver traço interno"
        )
        inner_parts: list[str] = []
        if steps:
            for idx, st in enumerate(steps, start=1):
                icon = "🧮" if st.tool_name == "calc" else "🔎"
                call_txt = html.escape(f"{st.tool_name}({st.tool_arg})")
                obs_txt = html.escape(st.observation)
                inner_parts.append(
                    f'<div class="mn-step">'
                    f'<div class="mn-tool-call">{idx}. {icon} <b>{call_txt}</b></div>'
                    f'<div class="mn-tool-obs">↳ {obs_txt}</div>'
                    f"</div>"
                )
        else:
            inner_parts.append(
                f'<div class="mn-step"><pre>{html.escape(full_trace)}</pre></div>'
            )
        blocks.append(
            f'<details class="mn-trace-box"><summary>{label}</summary>'
            f"{''.join(inner_parts)}</details>"
        )

    meta_parts: list[str] = []
    if provider_label:
        badge_cls = "mn-badge mn-badge-escalated" if escalated else "mn-badge"
        meta_parts.append(f'<span class="{badge_cls}">{html.escape(provider_label)}</span>')
    if escalated and escalation_reason:
        meta_parts.append(f"⚡ escalado: {html.escape(escalation_reason)}")
    elif escalation_reason:
        meta_parts.append(f"💡 {html.escape(escalation_reason)}")
    if context_docs:
        unique_docs = ", ".join(dict.fromkeys(context_docs))
        meta_parts.append(f"📎 notas: {html.escape(unique_docs)}")
    meta_parts.append(f"⏱️ {elapsed_sec:.1f}s")
    if num_steps > 0:
        meta_parts.append(f"🛠️ {num_steps} chamada(s)")

    blocks.append(f'<div class="mn-meta">{" · ".join(meta_parts)}</div>')
    return "\n".join(blocks)


def create_demo() -> Any:
    import gradio as gr

    agent, model_info = build_agent_runtime(MODEL_PATH, TOKENIZER_PATH)
    custom_docs: list[tuple[str, str]] = load_saved_notes(NOTES_DIR)
    active_retriever: list[BM25Retriever] = [
        BM25Retriever.from_texts(list(INITIAL_KB_DOCS) + custom_docs, max_chars=400, overlap=50)
    ]

    def _retrieve_snippets(question: str) -> list[tuple[str, str]]:
        hits = active_retriever[0].search(question, top_k=2)
        return [(chunk.source, chunk.text) for chunk, score in hits if score >= 0.5]

    flywheel_logger = FlywheelLogger(FLYWHEEL_LOG_PATH) if FLYWHEEL_LOG_PATH is not None else None
    if paid_apis_allowed(
        os.environ.get("MNEMOSINE_AUTH"),
        os.environ.get("MNEMOSINE_ALLOW_PUBLIC_APIS"),
        os.environ.get("MNEMOSINE_HOST"),
    ):
        gemini_provider = GeminiAPIProvider()
        extra_providers = build_openai_compat_providers()
    else:
        # Sem senha: chave vazia desliga o Gemini mesmo com GEMINI_API_KEY nos secrets.
        print(
            "[aviso] MNEMOSINE_AUTH não definido: APIs externas desligadas para não "
            "expor a cota das chaves. Defina a senha ou MNEMOSINE_ALLOW_PUBLIC_APIS=1.",
            flush=True,
        )
        gemini_provider = GeminiAPIProvider(api_key="")
        extra_providers = {}
    router = HybridRouter(
        mnemosine=MnemosineLocalProvider(
            agent=agent, max_steps=3, max_tokens_per_step=90, temperature=0.0
        ),
        qwen=QwenLocalProvider(),
        gemini=gemini_provider,
        extra_providers=extra_providers,
        retriever_fn=_retrieve_snippets,
        flywheel_logger=flywheel_logger,
        # MNEMOSINE_QWEN_FALLBACK=1: no modo auto, usa o Qwen local se todas as APIs falharem
        qwen_fallback=os.environ.get("MNEMOSINE_QWEN_FALLBACK", "0").strip() == "1",
    )
    last_result: list[RouteResult | None] = [None]

    def _flywheel_markdown() -> str:
        if flywheel_logger is None:
            return "**Flywheel:** desativado (defina `MNEMOSINE_FLYWHEEL_LOG` para coletar)."
        total, approved = flywheel_logger.count_records()
        return (
            f"**Flywheel ativo:** `{approved}` exemplo(s) aprovado(s) "
            f"(`{total}` registro(s) em `{flywheel_logger.path.name}`)"
        )

    def _rebuild_registry() -> None:
        docs = list(INITIAL_KB_DOCS) + custom_docs
        retriever = BM25Retriever.from_texts(docs, max_chars=400, overlap=50)
        active_retriever[0] = retriever
        agent.registry = ToolRegistry(
            [make_calc_tool(), make_bm25_search_tool(retriever, top_k=1, min_score=0.5)]
        )

    def _docs_markdown() -> str:
        names = [name for name, _ in INITIAL_KB_DOCS] + [f"✨ {n}" for n, _ in custom_docs]
        return "**Documentos ativos no BM25:** " + " · ".join(f"`{n}`" for n in names)

    if custom_docs:
        _rebuild_registry()  # notas gravadas em reinícios anteriores entram no índice

    def send_message(
        user_text: str,
        history: list[dict[str, str]],
        show_trace: bool,
        mode: str = "auto",
        record_flywheel: bool = True,
    ) -> tuple[str, list[dict[str, str]], str]:
        question = (user_text or "").strip()
        if not question:
            return "", history, _flywheel_markdown()
        updated = list(history) + [{"role": "user", "content": question}]
        try:
            private_names = {n for n, _ in custom_docs}
            res = router.route(
                question,
                mode=mode,
                log_flywheel=record_flywheel,
                private_docs=private_names,
            )
            last_result[0] = res
            reply_html = format_agent_reply(
                answer=res.answer,
                full_trace=res.full_trace,
                num_steps=len(res.steps),
                elapsed_sec=res.elapsed_sec,
                show_trace=show_trace,
                steps=res.steps,
                provider_label=res.provider_label,
                escalated=res.escalated,
                escalation_reason=res.display_reason,
                context_docs=res.context_docs,
            )
        except Exception as exc:
            safe_mode = html.escape(mode)
            reply_html = (
                f'<div class="mn-answer">⚠️ <b>Não foi possível usar o motor `{safe_mode}`</b>'
                f":<br>{html.escape(str(exc))}</div>"
            )
        updated.append({"role": "assistant", "content": reply_html})
        return "", updated, _flywheel_markdown()

    def approve_last_reply() -> tuple[str, str]:
        if flywheel_logger is None:
            return "⚠️ Flywheel desativado nesta instância.", _flywheel_markdown()
        res = last_result[0]
        if res is None:
            return "⚠️ Nenhuma resposta ainda para salvar.", _flywheel_markdown()
        # Nota pessoal nunca vira treino: antes ia sempre com private=False
        private = uses_private_docs(res, {n for n, _ in custom_docs})
        flywheel_logger.log_route(res, rating=1, verified=True, private=private)
        return (
            f"✅ Última resposta ({res.provider_label}) marcada como verificada no flywheel!",
            _flywheel_markdown(),
        )

    def add_memory_note(title: str, content: str) -> tuple[str, str, str, str]:
        clean_content = (content or "").strip()
        if len(clean_content) < 10:
            return title, content, "⚠️ Escreva pelo menos 10 caracteres.", _docs_markdown()
        clean_title = save_note(NOTES_DIR, title or "nota_usuario.txt", clean_content)
        # Mesmo nome substitui a nota anterior em vez de duplicar no índice
        custom_docs[:] = [(n, c) for n, c in custom_docs if n != clean_title]
        custom_docs.append((clean_title, clean_content))
        _rebuild_registry()
        msg = f"✅ Nota `{clean_title}` indexada no BM25! Já pode perguntar sobre ela."
        return "", "", msg, _docs_markdown()

    theme = gr.themes.Base(
        primary_hue="indigo",
        secondary_hue="sky",
        neutral_hue="slate",
    )
    status_pills = "".join(
        f'<span class="mn-pill">{html.escape(badge)}</span>' for badge in router.status_badges()
    )

    with gr.Blocks(title="Mnemosine 332M", theme=theme, css=CUSTOM_CSS) as demo:
        gr.HTML(
            f"""
            <div class="mn-hero">
              <div class="mn-hero-top">
                <div class="mn-title">🧠 Mnemosine Híbrido</div>
                <div class="mn-status">● Online · 24/7</div>
              </div>
              <div class="mn-sub">
                <b>Mnemosine 332M</b> treinado do zero em português (calc + BM25 + abstenção)
                com escalada automática para <b>Google Gemini</b> e <b>Qwen local</b> sob demanda.
              </div>
              <div class="mn-pills">
                {status_pills}
                <span class="mn-pill">{html.escape(model_info)}</span>
              </div>
            </div>
            """
        )

        welcome = [
            {
                "role": "assistant",
                "content": (
                    '<div class="mn-answer">Olá! Sou o <b>Mnemosine 332M</b> rodando local no seu '
                    "servidor.<br><br>"
                    "• No modo <b>⚡ Auto</b>, eu resolvo contas e consultas às suas notas "
                    "localmente e escalo para o <b>Google Gemini</b> quando a tarefa precisar de "
                    "um modelo maior.<br>"
                    "• Você também pode selecionar <b>🧠 Mnemosine</b>, <b>🦙 Qwen 1.5B local</b> "
                    "ou <b>✨ Gemini</b> diretamente abaixo!</div>"
                ),
            }
        ]

        chatbot = gr.Chatbot(
            value=welcome,
            type="messages",
            elem_id="mn-chatbot",
            show_label=False,
            height=460,
            render_markdown=True,
        )

        with gr.Row(elem_classes=["mn-chip-row"]):
            chip_buttons = [
                (gr.Button(label, size="sm", elem_classes=["mn-chip-btn"]), prompt)
                for label, prompt in QUICK_PROMPTS
            ]

        mode_choices = [
            ("⚡ Auto (Mnemosine → APIs)", "auto"),
            ("🧠 Mnemosine 332M", "mnemosine"),
            ("🦙 Qwen (local)", "qwen"),
            ("✨ Gemini", "gemini"),
        ]
        extra_labels = {
            "groq": "⚡ Groq",
            "deepseek": "🐋 DeepSeek",
            "grok": "𝕏 Grok",
            "openai": "🔌 OpenAI",
        }
        for pname, plabel in extra_labels.items():
            prov = extra_providers.get(pname)
            if prov is not None and prov.is_configured:
                mode_choices.append((plabel, pname))

        mode_selector = gr.Radio(
            choices=mode_choices,
            value="auto",
            show_label=False,
            elem_id="mn-mode-bar",
        )

        with gr.Row(elem_classes=["mn-input-row"]):
            msg_box = gr.Textbox(
                placeholder="Pergunte algo ao Mnemosine...",
                show_label=False,
                lines=1,
                max_lines=4,
                scale=8,
                container=False,
                elem_id="mn-textbox",
            )
            send_btn = gr.Button("Enviar ➤", elem_id="mn-send-btn", scale=2)
            clear_btn = gr.Button("🗑️", elem_id="mn-clear-btn", scale=0)

        with gr.Accordion("⚙️ Opções, Flywheel & Memória BM25 (0 GPU)", open=False):
            show_trace = gr.Checkbox(
                value=True,
                label="Mostrar cartão expansível de ferramentas (<tool> / <obs>)",
            )
            record_flywheel = gr.Checkbox(
                value=flywheel_logger is not None,
                interactive=flywheel_logger is not None,
                label=(
                    "Coletar escaladas Gemini/Qwen no flywheel (notas pessoais ficam marcadas "
                    "como privadas e não entram no treino)"
                ),
            )
            flywheel_status = gr.Markdown(_flywheel_markdown())
            with gr.Row():
                approve_btn = gr.Button(
                    "👍 Salvar última resposta como verificada no flywheel",
                    variant="secondary",
                    size="sm",
                )
            approve_status = gr.Markdown("")
            docs_list = gr.Markdown(_docs_markdown())
            with gr.Row():
                note_title = gr.Textbox(
                    label="Nome da nota", placeholder="ex.: reuniao.txt", scale=1
                )
                note_body = gr.Textbox(
                    label="Conteúdo para memorizar",
                    placeholder="ex.: A reunião será quinta-feira às 14h na sala 3.",
                    lines=2,
                    scale=3,
                )
            add_btn = gr.Button("📚 Indexar nota no BM25", variant="secondary")
            add_status = gr.Markdown("")

        send_btn.click(
            send_message,
            inputs=[msg_box, chatbot, show_trace, mode_selector, record_flywheel],
            outputs=[msg_box, chatbot, flywheel_status],
        )
        msg_box.submit(
            send_message,
            inputs=[msg_box, chatbot, show_trace, mode_selector, record_flywheel],
            outputs=[msg_box, chatbot, flywheel_status],
        )
        clear_btn.click(lambda: welcome, outputs=[chatbot])

        for btn, prompt_text in chip_buttons:
            btn.click(
                lambda hist, st, md, rf, q=prompt_text: send_message(q, hist, st, md, rf),
                inputs=[chatbot, show_trace, mode_selector, record_flywheel],
                outputs=[msg_box, chatbot, flywheel_status],
            )

        approve_btn.click(
            approve_last_reply,
            inputs=[],
            outputs=[approve_status, flywheel_status],
        )

        add_btn.click(
            add_memory_note,
            inputs=[note_title, note_body],
            outputs=[note_title, note_body, add_status, docs_list],
        )

    return demo


if __name__ == "__main__":
    app = create_demo()
    # 0.0.0.0 é o que o Hugging Face Spaces exige. Em casa, prefira MNEMOSINE_HOST=127.0.0.1
    # com `tailscale serve`, ou defina MNEMOSINE_AUTH="usuario:senha" (veja docs/rodar-mac-mini.md).
    app.launch(
        server_name=os.environ.get("MNEMOSINE_HOST", "0.0.0.0"),
        server_port=int(os.environ.get("PORT", "7860")),
        auth=parse_auth(os.environ.get("MNEMOSINE_AUTH")),
    )
