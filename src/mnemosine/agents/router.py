"""Roteador híbrido de 3 camadas: Mnemosine 332M (local) -> Qwen (local) / Google Gemini (API).

Projetado para ser compartilhado entre a interface web (Gradio) e o futuro CLI híbrido:
- Camada 1 (`mnemosine`): Mnemosine 332M local com `calc` e `busca` BM25 (rápido, offline, R$ 0).
- Camada 2 (`qwen`): Qwen2.5 local sob demanda via `transformers` (lazy-load, offline, opcional).
- Camada 3 (`gemini`): Google Gemini REST API via `urllib` da biblioteca padrão (zero SDK extra).

No modo `"auto"`:
1. Tarefas claramente fora do escopo de 332M (ex.: programação/refatoração longa) escalam
   direto para o Gemini (quando `GEMINI_API_KEY` está configurada).
2. Demais perguntas rodam primeiro no Mnemosine 332M local; se ele resolver com `calc` ou
   `busca`, responde na hora. Se se abstiver, escala automaticamente para o Gemini.
3. O Qwen local fica disponível sob demanda no modo `"qwen"` (sem ocupar RAM até o primeiro uso).
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import unicodedata
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from mnemosine.agents.loop import AgentResult, AgentStep, ToolAgent
from mnemosine.rag.bm25 import normalize_pt_tokens

DEFAULT_QWEN_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
_GEMINI_ENDPOINT = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
)

_SYSTEM_PROMPT_PT = (
    "Você é o assistente híbrido do projeto Mnemosine. Responda em português do Brasil de "
    "forma clara, direta e honesta. Se vierem notas locais do usuário junto da pergunta, use "
    "uma nota só quando ela responder à pergunta, e diga de qual arquivo veio; se as notas "
    "não tiverem relação com a pergunta, ignore-as. Se não souber, diga que não sabe."
)

# Sinais objetivos de que o pedido foge do escopo de um modelo de 332M (código / texto longo)
_PRE_ESCALATE_PATTERNS = (
    re.compile(r"```"),
    re.compile(
        r"\b(refatore|refatorar|implemente|implementar|debug|debugar|traceback|stack\s*trace|"
        r"dockerfile|kubernetes|terraform|pull\s*request|regex|expressão\s+regular|sql|"
        r"escreva\s+um\s+(código|script|programa)|escreva\s+uma\s+função|"
        r"crie\s+um\s+(script|app|site|servidor|endpoint|teste)|"
        r"corrija\s+o\s+(bug|erro|código)|otimize\s+o\s+código)\b",
        flags=re.IGNORECASE,
    ),
)

# Pedidos de tradução que fichas factuais locais não respondem
# (citações/trechos são decididos em `is_kb_grounded` para respeitar notas locais com o trecho).
_PRE_ESCALATE_TEXT_PATTERNS = (
    re.compile(r"\b(traduza|traduzir)\s+(para|pro|para\s+o|para\s+a)\b"),
)

# Padrões de abstenção do Mnemosine 332M. São aplicados sobre o texto sem acentos e em
# minúsculas, para pegar também "nao encontrei". Inclui todas as frases de abstenção usadas
# no treino (`scripts/train_tool_agent.py`), como "Não encontrei essa informação...".
_ABSTENTION_PATTERNS = (
    re.compile(r"\bnao\s+tenho\s+(acesso|como|informac(ao|oes)|dados)\b"),
    re.compile(r"\bnao\s+(consigo|posso)\s+(prever|acessar|responder|informar|saber)\b"),
    re.compile(r"\bnao\s+(encontrei|achei|localizei)\b"),
    re.compile(r"\bnao\s+sei\b"),
    re.compile(r"\bnao\s+(informam|informa|mencionam|menciona)\b"),
    re.compile(r"\bnao\s+(ha|existe|existem|consta|constam)\s+(informac|dados|registro)"),
    re.compile(r"\bnenhum\s+documento\s+relevante\b"),
    re.compile(r"\bfora\s+d[ao]\s+(base|escopo)\b"),
)

# Palavras interrogativas/genéricas ignoradas ao medir se a pergunta está ancorada na base local
_QUERY_FILLER_TERMS: frozenset[str] = frozenset(
    {
        "quem", "quando", "onde", "porque", "quanto", "quantos", "quantas",
        "qual", "quais", "como", "explique", "explica", "diga", "fale", "conte",
        "escreveu", "fica", "ficam", "esta", "estao", "lugar", "coisa", "pode",
        "me", "meu", "minha", "meus", "minhas", "sobre", "significa", "serve",
        # Verbos genéricos: sozinhos não indicam assunto ("Quantos anos tem a Terra?" não
        # deve casar com a nota "o gato ... tem três anos" só por causa de "tem").
        "tem", "ter", "tinha", "teve", "sao", "ser", "foi", "era", "faz", "fazer",
        "existe", "existem", "ha", "vai", "vou", "dizer",
    }
)

# Detecção de conta (sobre texto sem acentos e minúsculo):
# - expressão explícita ("12 + 30", "3x4") ou porcentagem ("25%", "15 por cento");
# - palavra que sempre indica conta + pelo menos 1 número ("o dobro de 15");
# - palavra ambígua ("mais", "total", "reais") só conta com pelo menos 2 números, para que
#   "Em 2022, qual foi o total de votos?" não vá para a calculadora.
# Só entra o que a `calc` do Mnemosine resolve: raiz, potência com "^" e "3x4" ela não
# aceita, então essas perguntas seguem o caminho normal (e podem escalar).
_MATH_EXPR_RE = re.compile(r"\d\s*[\+\-\*\/×÷]\s*\d|\d\s*%|\bpor\s*cento\b|\bporcento\b")
_MATH_STRONG_RE = re.compile(
    r"\b(vezes|dividido|dividida|multiplicado|dobro|triplo|metade|desconto|calcule|calcular|"
    r"some|soma|subtraia|quanto\s+(e|da|fica))\b"
)
_MATH_WEAK_RE = re.compile(
    r"\b(mais|menos|total|reais|real|restam|ficam|sobram|sobra|pacotes?|cada|pago|custa|"
    r"quantos?|quantas?)\b"
)
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")

EXTERNAL_PROVIDER_NAMES = ("gemini", "groq", "deepseek", "grok", "openai")
VALID_MODES = ("auto", "mnemosine", "qwen", *EXTERNAL_PROVIDER_NAMES)

# Presets OpenAI-compatible: todos falam `/chat/completions` com Function Calling via urllib puro
OPENAI_COMPAT_PRESETS: dict[str, dict[str, Any]] = {
    "groq": {
        "display": "Groq",
        "key_envs": ("GROQ_API_KEY",),
        "model_env": "GROQ_MODEL",
        "url_env": "GROQ_BASE_URL",
        "default_model": "openai/gpt-oss-120b",
        "default_url": "https://api.groq.com/openai/v1",
        # Tier grátis: 8000 tokens por minuto, e o Groq conta entrada + `max_tokens` do
        # pedido. Com 4096 de saída reservados, metade do limite some em cada chamada.
        "coding_max_output_tokens": 1536,
        "max_input_tokens": 5000,
    },
    "grok": {
        "display": "xAI Grok",
        "key_envs": ("XAI_API_KEY", "GROK_API_KEY"),
        "model_env": "GROK_MODEL",
        "url_env": "GROK_BASE_URL",
        "default_model": "grok-3-mini",
        "default_url": "https://api.x.ai/v1",
    },
    "deepseek": {
        "display": "DeepSeek",
        "key_envs": ("DEEPSEEK_API_KEY",),
        "model_env": "DEEPSEEK_MODEL",
        "url_env": "DEEPSEEK_BASE_URL",
        "default_model": "deepseek-chat",
        "default_url": "https://api.deepseek.com/v1",
    },
    "openai": {
        "display": "OpenAI-Compat",
        "key_envs": ("OPENAI_API_KEY", "OPENROUTER_API_KEY"),
        "model_env": "OPENAI_MODEL",
        "url_env": "OPENAI_BASE_URL",
        "default_model": "gpt-4o-mini",
        "default_url": "https://api.openai.com/v1",
        # Chave da OpenRouter só vai para a OpenRouter (nunca para api.openai.com)
        "key_default_urls": {"OPENROUTER_API_KEY": "https://openrouter.ai/api/v1"},
    },
}


def preset_limit(name: str, key: str, default: int | None) -> int | None:
    """Limite de tokens de um provedor: `<NOME>_<CHAVE>` no ambiente vence o preset.

    Ex.: `GROQ_MAX_INPUT_TOKENS=6000` ou `GROQ_CODING_MAX_OUTPUT_TOKENS=2048`. `0` desliga.
    """
    raw = os.environ.get(f"{name.upper()}_{key.upper()}", "").strip()
    if raw:
        try:
            value = int(raw)
        except ValueError:
            value = None
        else:
            return value if value > 0 else None
    preset = OPENAI_COMPAT_PRESETS.get(name, {})
    value = preset.get(key)
    return int(value) if value else default


def parse_provider_chain(value: str | None = None) -> tuple[str, ...]:
    """Lê a ordem de failover de provedores externos (`MNEMOSINE_PROVIDER_CHAIN`)."""
    raw = value if value is not None else os.environ.get("MNEMOSINE_PROVIDER_CHAIN", "")
    items = [part.strip().lower() for part in raw.split(",") if part.strip()]
    ordered: list[str] = []
    for item in items:
        if item in EXTERNAL_PROVIDER_NAMES and item not in ordered:
            ordered.append(item)
    for fallback in EXTERNAL_PROVIDER_NAMES:
        if fallback not in ordered:
            ordered.append(fallback)
    return tuple(ordered)


@dataclass(frozen=True)
class RouteResult:
    """Resposta unificada do roteador híbrido (para UI web, terminal e futuro CLI)."""

    question: str
    answer: str
    provider: str
    provider_label: str
    escalated: bool = False
    escalation_reason: str | None = None
    steps: list[AgentStep] = field(default_factory=list)
    full_trace: str = ""
    elapsed_sec: float = 0.0
    context_docs: list[str] = field(default_factory=list)
    local_answer: str | None = None
    # APIs que falharam antes da que respondeu (ex.: cota 429). Fica fora de
    # `escalation_reason`, que diz só por que escalou (é ele que o flywheel usa).
    failover: str | None = None

    @property
    def display_reason(self) -> str | None:
        """Motivo para mostrar na tela: escalada e, se houve, as APIs que falharam."""
        return " · ".join(p for p in (self.escalation_reason, self.failover) if p) or None


def auto_rating_for(provider: str) -> int:
    """Aprovação automática no flywheel: só o Gemini entra aprovado sozinho.

    As outras APIs (Groq, DeepSeek, Grok, OpenAI) e o Qwen local ficam pendentes
    (`rating=0`) até você aprovar (botão 👍 ou `/aprovar`). Os termos de uso dessas
    empresas sobre treinar modelos com as respostas são diferentes entre si.
    """
    return 1 if provider == "gemini" else 0


# Chaves de API e tokens que alguém pode colar num prompt. O flywheel grava por padrão
# (desde o CLI com log automático), então nada disso pode ir parar no JSONL.
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AIza[0-9A-Za-z_\-]{30,}"),  # Google / Gemini
    re.compile(r"gsk_[0-9A-Za-z]{20,}"),  # Groq
    re.compile(r"xai-[0-9A-Za-z]{20,}"),  # xAI
    re.compile(r"sk-(?:or-v1-|or-|proj-|ant-)?[0-9A-Za-z_\-]{20,}"),  # OpenAI, OpenRouter, ...
    re.compile(r"gh[pousr]_[0-9A-Za-z]{30,}|github_pat_[0-9A-Za-z_]{30,}"),  # GitHub
    re.compile(r"hf_[0-9A-Za-z]{30,}"),  # Hugging Face
    re.compile(r"\b\d{8,10}:[0-9A-Za-z_\-]{30,}"),  # bot do Telegram
    re.compile(r"(?i)\bBearer\s+[0-9A-Za-z._\-]{12,}"),  # Authorization Bearer
)
_SECRET_ASSIGN_RE = re.compile(
    r"(?i)(?:[\"']?)([A-Z0-9_]*(?:API_KEY|TOKEN|SECRET|PASSWORD|SENHA|CHAVE)[A-Z0-9_]*)"
    r"(?:[\"']?)(\s*[=:]\s*)([\"']?)([^\s\"',}]{6,})\3"
)
REDACTED = "[segredo removido]"


# Quanto vale esperar por uma cota por minuto antes de passar para a próxima API
MAX_RATE_LIMIT_WAIT_SEC = 30.0

# Groq: "Please try again in 1m2.5s" ou "in 450ms"; Gemini: "retry in 12.3s" e "retryDelay": "12s"
_WAIT_HINT_RE = re.compile(
    r"(?:(?:try again|retry) in |\"retryDelay\":\s*\")"
    r"(?:(?P<h>\d+)h)?(?:(?P<m>\d+)m(?!s))?(?:(?P<s>\d+(?:\.\d+)?)(?P<ms>m?)s)?",
    flags=re.IGNORECASE,
)


def requested_wait_sec(headers: Any, body: str) -> float | None:
    """A espera que a API pediu num 429, com uma folga pequena, ou None se não pediu."""
    waits: list[float] = []
    for hint in _WAIT_HINT_RE.finditer(body or ""):
        if hint["h"] or hint["m"] or hint["s"]:
            seconds = float(hint["s"] or 0) / (1000 if hint["ms"] else 1)
            waits.append(int(hint["h"] or 0) * 3600 + int(hint["m"] or 0) * 60 + seconds)
    try:
        waits.append(float((headers or {}).get("Retry-After") or ""))
    except ValueError:
        pass  # sem o cabeçalho, ou com uma data no lugar dos segundos
    return max(waits) + 0.5 if waits else None


_ENV_LINE_SECRET_RE = re.compile(
    r"(?m)^(\s*(?:export\s+)?[A-Z][A-Z0-9_]*(?:API_KEY|TOKEN|SECRET|PASSWORD|SENHA)[A-Z0-9_]*=)"
    r"([\"']?)[^\s\"']{6,}\2[ \t]*$"
)


def redact_tool_output(text: str) -> str:
    """Versão estreita de `redact_secrets` para saídas de ferramenta (arquivos, comandos).

    Só troca chaves com prefixo conhecido e linhas no formato `.env` (`NOME_TOKEN=valor`).
    Não mexe em código (`self.api_key = api_key`): o modelo edita a partir do que leu, e um
    marcador no lugar do código voltaria gravado no arquivo.
    """
    if not text:
        return text
    out = _ENV_LINE_SECRET_RE.sub(lambda m: f"{m.group(1)}{REDACTED}", text)
    for pattern in _SECRET_PATTERNS:
        out = pattern.sub(REDACTED, out)
    return out


def redact_secrets(text: str) -> str:
    """Troca chaves e tokens por `[segredo removido]` antes de gravar no flywheel."""
    if not text:
        return text
    out = _SECRET_ASSIGN_RE.sub(lambda m: f"{m.group(1)}{m.group(2)}{REDACTED}", text)
    for pattern in _SECRET_PATTERNS:
        out = pattern.sub(REDACTED, out)
    return out


class FlywheelLogger:
    """Registra escaladas (Gemini/Qwen) em JSONL compatível com `scripts/curate_feedback.py`.

    Cada linha segue o schema de `mnemosine.posttrain.feedback`:
    `prompt`, `response` (`chosen`), `rejected` (se o Mnemosine tentou antes),
    `source="teacher"`, `rating`, `verified`, `private` e `ts`.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()

    def log_record(
        self,
        *,
        prompt: str,
        response: str,
        source: str = "teacher",
        rating: int = 1,
        verified: bool = False,
        private: bool = False,
        rejected: str | None = None,
        provider: str = "",
        provider_label: str = "",
        escalated: bool = False,
        escalation_reason: str | None = None,
        failover: str | None = None,
    ) -> dict[str, Any]:
        clean_prompt = redact_secrets((prompt or "").strip())
        clean_response = redact_secrets((response or "").strip())
        record: dict[str, Any] = {
            "prompt": clean_prompt,
            "response": clean_response,
            "chosen": clean_response,
            "source": source,
            "rating": rating,
            "verified": verified,
            "private": private,
            "provider": provider,
            "provider_label": provider_label,
            "escalated": escalated,
            "escalation_reason": escalation_reason,
            "ts": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        if rejected:
            record["rejected"] = redact_secrets(rejected.strip())
        if failover:
            record["failover"] = redact_secrets(failover)

        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def log_route(
        self,
        result: RouteResult,
        *,
        private: bool = False,
        rating: int = 1,
        verified: bool = False,
        source: str | None = None,
    ) -> dict[str, Any] | None:
        """Grava um `RouteResult` no JSONL (por padrão quando respondido por teacher)."""
        is_teacher = result.provider in (*EXTERNAL_PROVIDER_NAMES, "qwen")
        chosen_source = source or ("teacher" if is_teacher else "user")
        if not result.question.strip() or not result.answer.strip():
            return None
        return self.log_record(
            prompt=result.question,
            response=result.answer,
            source=chosen_source,
            rating=rating,
            verified=verified,
            private=private,
            rejected=result.local_answer,
            provider=result.provider,
            provider_label=result.provider_label,
            escalated=result.escalated,
            escalation_reason=result.escalation_reason,
            failover=result.failover,
        )

    def count_records(self) -> tuple[int, int]:
        """Retorna `(total_linhas, aprovados_para_sft)` no arquivo atual."""
        if not self.path.is_file():
            return 0, 0
        from mnemosine.posttrain.feedback import load_feedback_examples

        _, stats = load_feedback_examples(self.path)
        return int(stats["records"]), int(stats["approved"])


def _plain(text: str) -> str:
    """Minúsculas e sem acentos, para comparar padrões ("Não sei" == "nao sei")."""
    decomposed = unicodedata.normalize("NFKD", (text or "").lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def is_math_question(question: str) -> bool:
    """Detecta perguntas aritméticas/problemas de conta que o Mnemosine resolve via `calc`."""
    text = _plain(question).strip()
    n_numbers = len(_NUMBER_RE.findall(text))
    if n_numbers == 0:
        return False
    if _MATH_EXPR_RE.search(text):
        return True
    if _MATH_STRONG_RE.search(text):
        return True
    return n_numbers >= 2 and bool(_MATH_WEAK_RE.search(text))


# Pedidos de produzir ou reproduzir texto. A nota pode citar a obra ("Dom Casmurro ... Machado
# de Assis") sem conter o que foi pedido: casar só pelos nomes fazia o 332M responder o fato da
# nota no lugar do trecho. O que foi pedido (trecho, poema...) tem que estar na nota, e um verbo
# de produção sem esse objeto ("resuma Dom Casmurro") não casa com nota da base geral.
_REQUEST_NOUNS: frozenset[str] = frozenset(
    {
        "trecho", "trechos", "passagem", "paragrafo", "citacao", "citacoes", "frase", "frases",
        "verso", "versos", "poema", "poesia", "letra", "estrofe", "resumo",
    }
)
_REQUEST_VERBS: frozenset[str] = frozenset(
    {
        "cite", "citar", "resuma", "resumir", "escreva", "escrever", "redija", "redigir",
        "transcreva", "reproduza", "traduza", "traduzir", "continue",
    }
)
# "Cite a capital do Brasil" pede para *nomear*: sem objeto de citação, "cite" não bloqueia.
_NAMING_VERBS: frozenset[str] = frozenset({"cite", "citar"})
# Numa nota pessoal, resumir ou citar fala da própria nota ("resuma a reunião com a Ana"): o
# texto da nota é o resumo/trecho pedido. Poema, tradução etc. continuam escalando.
_NOTE_ITSELF_NOUNS: frozenset[str] = frozenset(
    {
        "trecho", "trechos", "passagem", "paragrafo", "citacao", "citacoes", "frase", "frases",
        "resumo",
    }
)
_NOTE_ITSELF_VERBS: frozenset[str] = frozenset(
    {"cite", "citar", "resuma", "resumir", "transcreva", "reproduza"}
)


def is_kb_grounded(
    question: str,
    context_snippets: list[tuple[str, str]],
    private_docs: set[str] | None = None,
) -> bool:
    """Verifica se os termos-chave da pergunta realmente estão cobertos pela base BM25 local.

    Evita falsos positivos como `"sao paulo é capital de qual lugar?"` batendo apenas na
    palavra `"capital"` do documento sobre Brasília.
    """
    if not context_snippets:
        return False
    raw_terms = normalize_pt_tokens(question, remove_stopwords=True)
    content_terms = [t for t in raw_terms if t not in _QUERY_FILLER_TERMS]
    if not content_terms:
        content_terms = raw_terms
    if not content_terms:
        return False

    q_all = set(content_terms)
    asked_for = q_all & _REQUEST_NOUNS
    production_verbs = (q_all & _REQUEST_VERBS) - _NAMING_VERBS
    for source, text in context_snippets:
        private = bool(private_docs and source in private_docs)
        q_set = q_all - _REQUEST_VERBS
        needed = asked_for
        if private:
            # A nota pessoal é o próprio texto a resumir ou citar
            needed = asked_for - _NOTE_ITSELF_NOUNS
            q_set = q_set - _NOTE_ITSELF_NOUNS
            if production_verbs - _NOTE_ITSELF_VERBS and not asked_for:
                continue
        elif production_verbs and not asked_for:
            continue  # "resuma X": a nota da base geral só cita X, não traz o texto
        if not q_set:
            continue
        doc_terms = set(normalize_pt_tokens(text, remove_stopwords=True))
        if needed - doc_terms:
            continue  # a nota fala do assunto, mas não traz o que foi pedido
        matched = len(q_set & doc_terms)
        coverage = matched / len(q_set)
        if len(q_set) == 1:
            if matched == 1:
                return True
        elif matched >= 2 and coverage >= 0.5:
            return True
        # Nota pessoal: basta cobrir mais da metade dos termos ("1 de 2" não basta, senão
        # "Quantos anos tem a Terra?" fica presa na nota do gato que "tem três anos").
        elif private and matched >= 1 and coverage > 0.5:
            return True
    return False


def filter_grounded_snippets(
    question: str,
    context_snippets: list[tuple[str, str]],
    private_docs: set[str] | None = None,
) -> list[tuple[str, str]]:
    """Mantém só as notas que cobrem a pergunta (mesmo critério de `is_kb_grounded`).

    Usado para o Qwen local: um modelo de 1,5B tende a responder com a nota anexada mesmo
    quando ela não tem relação ("capital da França" + nota sobre Brasília -> "Brasília").
    """
    return [
        snippet
        for snippet in context_snippets
        if is_kb_grounded(question, [snippet], private_docs=private_docs)
    ]


PRIVATE_NOTES_ENV = "MNEMOSINE_NOTAS_PESSOAIS_NAS_APIS"


def private_notes_to_apis_allowed(override: str | None = None) -> bool:
    """Notas pessoais só vão para APIs externas com `MNEMOSINE_NOTAS_PESSOAIS_NAS_APIS=1`."""
    value = os.environ.get(PRIVATE_NOTES_ENV, "") if override is None else override
    return value.strip() == "1"


def drop_private_snippets(
    context_snippets: list[tuple[str, str]],
    private_docs: set[str] | None,
) -> list[tuple[str, str]]:
    """Tira as notas pessoais do contexto que sai da máquina (Gemini, Groq, DeepSeek...)."""
    if not private_docs:
        return list(context_snippets)
    return [(src, txt) for src, txt in context_snippets if src not in private_docs]


def uses_private_docs(result: RouteResult, private_docs: set[str] | None) -> bool:
    """A resposta usou alguma nota pessoal? Olha as notas anexadas e as buscas do agente.

    Respostas locais do Mnemosine não preenchem `context_docs`: a nota aparece só na
    observação da `busca` (`[gato.txt] ...`). Sem olhar ali, aprovar uma resposta baseada
    em nota pessoal a mandaria para o treino.
    """
    if not private_docs:
        return False
    if any(doc in private_docs for doc in result.context_docs):
        return True
    for step in result.steps:
        if step.tool_name == "busca" and any(
            f"[{doc}]" in step.observation for doc in private_docs
        ):
            return True
    return False


def should_pre_escalate(question: str, max_local_chars: int = 500) -> str | None:
    """Retorna o motivo se o pedido deve ir direto ao modelo maior (ou `None` para local)."""
    text = (question or "").strip()
    if len(text) > max_local_chars:
        return "prompt longo (> 500 caracteres)"
    for pattern in _PRE_ESCALATE_PATTERNS:
        if pattern.search(text):
            return "tarefa de código ou engenharia complexa"
    plain_text = _plain(text)
    for pattern in _PRE_ESCALATE_TEXT_PATTERNS:
        if pattern.search(plain_text):
            return "pedido de tradução fora da base local"
    return None


_PT_NUMBER_RE = re.compile(
    r"(?P<num>\d{1,3}(?:\.\d{3})+(?!\d)(?:,\d+)?|\d+(?:[.,]\d+)?(?:e[+-]?\d+)?"
    r"|\b(?:meio|meia|um|uma|dois|duas|tres|quatro|cinco|seis|sete|oito|nove|dez|cem)\b)"
    r"(?:\s+(?P<mag>mil|milhao|milhoes|bilhao|bilhoes|trilhao|trilhoes)\b)?"
)
_PT_SMALL_WORDS = {
    "meio": 0.5, "meia": 0.5, "um": 1, "uma": 1, "dois": 2, "duas": 2, "tres": 3,
    "quatro": 4, "cinco": 5, "seis": 6, "sete": 7, "oito": 8, "nove": 9, "dez": 10,
    "cem": 100,
}
_PT_MAGNITUDES = {
    "mil": 1e3, "milhao": 1e6, "milhoes": 1e6, "bilhao": 1e9, "bilhoes": 1e9,
    "trilhao": 1e12, "trilhoes": 1e12,
}


def parse_pt_numbers(text: str) -> list[float]:
    """Números de um texto em português, com milhar ("1.000"), vírgula decimal e grandezas.

    "um bilhão e 200 milhões" vira 1.2e9 (grupos ligados por "e" com grandeza decrescente
    são somados). Palavras como "um" só contam quando vêm com grandeza ("um bilhão").
    """
    plain = _plain(text)
    values: list[tuple[float, float, int, int]] = []  # (valor, grandeza, início, fim)
    for m in _PT_NUMBER_RE.finditer(plain):
        raw, mag_word = m.group("num"), m.group("mag")
        if raw in _PT_SMALL_WORDS:
            if not mag_word:
                continue
            base = float(_PT_SMALL_WORDS[raw])
        elif re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?", raw):
            base = float(raw.replace(".", "").replace(",", "."))
        else:
            try:
                base = float(raw.replace(",", "."))
            except ValueError:
                continue
        mag = _PT_MAGNITUDES.get(mag_word or "", 1.0)
        values.append((base * mag, mag, m.start(), m.end()))
    merged: list[float] = []
    prev: tuple[float, float, int, int] | None = None
    for val in values:
        if (
            prev is not None
            and prev[1] > val[1]
            and re.fullmatch(r"\s+e\s+", plain[prev[3] : val[2]])
        ):
            prev = (prev[0] + val[0], val[1], prev[2], val[3])
            merged[-1] = prev[0]
            continue
        merged.append(val[0])
        prev = val
    return merged


def _same_number(a: float, b: float, rel: float = 1e-6) -> bool:
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


def local_calc_mismatch(result: AgentResult) -> str | None:
    """Confere a conta local contra a pergunta e contra a calculadora.

    O 332M já respondeu "400" para "um bilhão e 200 milhões a 115% por ano": a `calc` rodou
    sobre números que não estavam na pergunta. Duas checagens baratas:
    - o maior número da pergunta tem que aparecer em alguma expressão da `calc`;
    - a resposta final tem que trazer o resultado da última `calc` que deu certo.
    """
    calcs = [
        step
        for step in result.steps
        if step.tool_name == "calc" and not step.observation.strip().lower().startswith("erro")
    ]
    if not calcs:
        return None
    question_numbers = parse_pt_numbers(result.question)
    if question_numbers:
        biggest = max(question_numbers, key=abs)
        used = [n for step in calcs for n in parse_pt_numbers(step.tool_arg.replace("_", ""))]
        if not any(_same_number(biggest, n) for n in used):
            return "a conta local não usou os números da pergunta"
    expected = parse_pt_numbers(calcs[-1].observation)
    answer_numbers = parse_pt_numbers(result.final_answer or "")
    # Tolerância de arredondamento: "3,33" bate com 3.3333 da calculadora
    if expected and not any(_same_number(expected[-1], n, rel=0.01) for n in answer_numbers):
        return "a resposta local não bate com a calculadora"
    return None


def mnemosine_abstained(result: AgentResult) -> str | None:
    """Detecta se o Mnemosine 332M se absteve ou não encontrou evidência na base local."""
    # Protocolo escalar-v1: o próprio modelo pede ajuda; é o sinal mais confiável. As
    # heurísticas abaixo continuam valendo para checkpoints treinados sem o protocolo.
    escalation = getattr(result, "escalation", None)
    if escalation:
        return f"Mnemosine pediu ajuda ({escalation})"

    answer = (result.final_answer or "").strip()
    if not answer:
        return "resposta vazia do modelo local"

    # Se a `calc` devolveu um resultado, confiamos na resposta local (calculadora AST exata).
    # Uma `calc` que devolveu "Erro: ..." não conta: a resposta final seria chute.
    used_calc = any(
        step.tool_name == "calc" and not step.observation.strip().lower().startswith("erro")
        for step in result.steps
    )
    calc_failed = any(
        step.tool_name == "calc" and step.observation.strip().lower().startswith("erro")
        for step in result.steps
    )
    if calc_failed and not used_calc:
        return "a calculadora local não conseguiu resolver a expressão"
    if used_calc:
        mismatch = local_calc_mismatch(result)
        if mismatch:
            return mismatch
    if not used_calc and result.steps:
        all_empty_search = all(
            step.tool_name == "busca"
            and "nenhum documento relevante" in step.observation.lower()
            for step in result.steps
        )
        if all_empty_search:
            return "nenhum documento relevante na base local"

    plain_answer = _plain(answer)
    for pattern in _ABSTENTION_PATTERNS:
        if pattern.search(plain_answer):
            return "Mnemosine se absteve (fora da base local)"

    return None


def _build_grounded_user_prompt(
    question: str,
    context_snippets: list[tuple[str, str]] | None = None,
) -> str:
    """Monta a mensagem do usuário anexando notas locais relevantes do BM25, se houver."""
    if not context_snippets:
        return question
    blocks = [f"[{source}]\n{content}" for source, content in context_snippets]
    joined = "\n\n".join(blocks)
    return (
        "Notas locais relevantes do usuário:\n"
        f"{joined}\n\n"
        f"Pergunta do usuário:\n{question}"
    )


class MnemosineLocalProvider:
    """Camada 1: Mnemosine 332M local (ToolAgent com `calc` e `busca` BM25)."""

    name = "mnemosine"
    label = "Mnemosine 332M (local)"

    def __init__(
        self,
        agent: ToolAgent,
        max_steps: int = 3,
        max_tokens_per_step: int = 90,
        temperature: float = 0.0,
    ) -> None:
        self.agent = agent
        self.max_steps = max_steps
        self.max_tokens_per_step = max_tokens_per_step
        self.temperature = temperature

    def ask(self, question: str) -> AgentResult:
        return self.agent.run(
            question,
            max_steps=self.max_steps,
            max_tokens_per_step=self.max_tokens_per_step,
            temperature=self.temperature,
        )


class QwenLocalProvider:
    """Camada 2: Qwen2.5 local via `transformers` (carregado sob demanda para poupar RAM)."""

    name = "qwen"

    def __init__(
        self,
        model_id: str | None = None,
        max_new_tokens: int | None = None,
        device: str | None = None,
        repetition_penalty: float = 1.1,
    ) -> None:
        self.model_id = (
            model_id
            or os.environ.get("MNEMOSINE_QWEN_MODEL", "").strip()
            or DEFAULT_QWEN_MODEL
        )
        # 256 tokens: no i5 do Mac mini o 1,5B gera poucos tokens/s em CPU, e 384 passava de
        # dois minutos por resposta. Ajustável por MNEMOSINE_QWEN_MAX_TOKENS.
        env_max = os.environ.get("MNEMOSINE_QWEN_MAX_TOKENS", "").strip()
        self.max_new_tokens = max_new_tokens or (int(env_max) if env_max.isdigit() else 256)
        self.repetition_penalty = repetition_penalty
        self.device = device or os.environ.get("MNEMOSINE_QWEN_DEVICE", "cpu").strip() or "cpu"
        self._tokenizer: Any = None
        self._model: Any = None

    @property
    def label(self) -> str:
        short = self.model_id.split("/")[-1]
        return f"{short} (local)"

    @property
    def is_loaded(self) -> bool:
        return self._model is not None and self._tokenizer is not None

    def _ensure_loaded(self) -> None:
        if self.is_loaded:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Para usar o Qwen local, instale o extra Hugging Face: "
                "`uv sync --extra hf` (ou `uv run --with transformers ...`)."
            ) from exc

        dtype = torch.float32 if self.device == "cpu" else torch.float16
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
        )
        self._model.to(self.device)
        self._model.eval()

    def ask(
        self,
        question: str,
        context_snippets: list[tuple[str, str]] | None = None,
    ) -> str:
        import torch

        self._ensure_loaded()
        user_msg = _build_grounded_user_prompt(question, context_snippets)
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT_PT},
            {"role": "user", "content": user_msg},
        ]
        if hasattr(self._tokenizer, "apply_chat_template"):
            prompt_text = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            prompt_text = f"{_SYSTEM_PROMPT_PT}\n\nUsuário: {user_msg}\nAssistente: "

        inputs = self._tokenizer(prompt_text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            # Greedy explícito: zera temperature/top_p/top_k do generation_config do Qwen
            # (senão o transformers avisa que são ignorados) e penaliza repetição, que é o
            # defeito mais comum de modelos pequenos em greedy.
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                repetition_penalty=self.repetition_penalty,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        new_tokens = output_ids[0, inputs["input_ids"].shape[1] :]
        return str(self._tokenizer.decode(new_tokens, skip_special_tokens=True)).strip()


class GeminiAPIProvider:
    """Camada 3: Google Gemini REST API usando apenas `urllib` (sem dependências extras)."""

    name = "gemini"

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        timeout: float = 45.0,
        temperature: float = 0.2,
        max_output_tokens: int = 2048,
        thinking_level: str | None = None,
        max_retries: int = 1,
        retry_wait_sec: float = 2.0,
    ) -> None:
        env_key = (
            os.environ.get("GEMINI_API_KEY", "").strip()
            or os.environ.get("GOOGLE_API_KEY", "").strip()
        )
        self.api_key = (api_key if api_key is not None else env_key).strip()
        self.model_name = (
            model_name
            or os.environ.get("GEMINI_MODEL", "").strip()
            or DEFAULT_GEMINI_MODEL
        )
        self.timeout = timeout
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        # Os modelos Gemini 3.x "pensam" antes de responder e esses tokens contam no
        # maxOutputTokens. O 3.5 Flash-Lite já vem no nível mínimo; GEMINI_THINKING_LEVEL
        # (minimal/low/medium/high) permite fixar o nível. Vazio = padrão do modelo (os 2.x
        # não aceitam thinkingLevel).
        self.thinking_level = (
            thinking_level
            if thinking_level is not None
            else os.environ.get("GEMINI_THINKING_LEVEL", "").strip()
        ) or None
        self.max_retries = max_retries
        self.retry_wait_sec = retry_wait_sec

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    @property
    def label(self) -> str:
        return f"{self.model_name} (API Google)"

    def ask(
        self,
        question: str,
        context_snippets: list[tuple[str, str]] | None = None,
    ) -> str:
        if not self.is_configured:
            raise RuntimeError(
                "GEMINI_API_KEY não configurada. Defina `GEMINI_API_KEY=...` em "
                "`deploy/macmini/mnemosine.env` ou no ambiente."
            )

        user_msg = _build_grounded_user_prompt(question, context_snippets)
        payload = {
            "system_instruction": {"parts": [{"text": _SYSTEM_PROMPT_PT}]},
            "contents": [{"role": "user", "parts": [{"text": user_msg}]}],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_output_tokens,
            },
        }
        if self.thinking_level:
            payload["generationConfig"]["thinkingConfig"] = {"thinkingLevel": self.thinking_level}
        url = _GEMINI_ENDPOINT.format(model=self.model_name)
        data = json.dumps(payload).encode("utf-8")
        # Passa a chave via cabeçalho HTTP (nunca na URL) para evitar vazamento em logs
        req = urllib.request.Request(
            url,
            data=data,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.api_key,
            },
        )
        raw = self._post_with_retry(req)
        return self._parse_answer(json.loads(raw))

    def _post_with_retry(self, req: urllib.request.Request) -> str:
        """Faz o POST; repete `max_retries` vez(es) em 429/500/503 (limite ou instabilidade)."""
        attempt = 0
        while True:
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return str(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="ignore")
                detail = body[:300]
                if exc.code in {429, 500, 503} and attempt < self.max_retries:
                    attempt += 1
                    wait = requested_wait_sec(exc.headers, body) if exc.code == 429 else None
                    # Espera longa demais não vale: a próxima API da cadeia assume
                    if wait is None or wait <= MAX_RATE_LIMIT_WAIT_SEC:
                        time.sleep(self.retry_wait_sec * attempt if wait is None else wait)
                        continue
                raise RuntimeError(f"Erro HTTP {exc.code} na API Gemini: {detail}") from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                reason = getattr(exc, "reason", exc)
                raise RuntimeError(f"Falha de rede ao acessar a API Gemini: {reason}") from exc

    @staticmethod
    def _parse_answer(body: dict[str, Any]) -> str:
        """Extrai o texto final, ignorando partes de raciocínio e explicando respostas vazias."""
        candidates = body.get("candidates") or []
        if not candidates:
            block = body.get("promptFeedback", {}).get("blockReason")
            raise RuntimeError(f"API Gemini não retornou resposta (motivo={block!r}).")

        candidate = candidates[0]
        finish = str(candidate.get("finishReason") or "")
        parts = (candidate.get("content") or {}).get("parts") or []
        # Partes com `thought: true` são o raciocínio interno, não a resposta
        texts = [str(p.get("text", "")) for p in parts if "text" in p and not p.get("thought")]
        answer = "".join(texts).strip()

        if answer:
            if finish == "MAX_TOKENS":
                answer += "\n\n(resposta cortada pelo limite de tokens)"
            return answer
        if finish == "MAX_TOKENS":
            thoughts = (body.get("usageMetadata") or {}).get("thoughtsTokenCount")
            raise RuntimeError(
                "API Gemini gastou o limite de tokens antes de responder"
                + (f" ({thoughts} tokens de raciocínio)" if thoughts else "")
                + "; use GEMINI_THINKING_LEVEL=minimal ou um limite maior."
            )
        if finish in {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "RECITATION"}:
            raise RuntimeError(f"API Gemini bloqueou a resposta (motivo={finish}).")
        raise RuntimeError(f"API Gemini retornou texto vazio (finishReason={finish or '?'}).")


class OpenAICompatProvider:
    """Provedor REST OpenAI-compatible em `urllib` puro (Groq, xAI Grok, DeepSeek, OpenAI...)."""

    def __init__(
        self,
        name: str,
        *,
        display_name: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        model_name: str | None = None,
        timeout: float = 45.0,
        temperature: float = 0.2,
        max_output_tokens: int = 2048,
        max_retries: int = 1,
        retry_wait_sec: float = 2.0,
    ) -> None:
        preset = OPENAI_COMPAT_PRESETS.get(name, {})
        self.name = name
        self.display_name = display_name or str(preset.get("display") or name)
        key_env_used = ""
        if api_key is not None:
            self.api_key = api_key.strip()
        else:
            env_key = ""
            for env_name in preset.get("key_envs", ()):
                val = os.environ.get(env_name, "").strip()
                if val:
                    env_key = val
                    key_env_used = env_name
                    break
            self.api_key = env_key
        url_env = str(preset.get("url_env") or "")
        model_env = str(preset.get("model_env") or "")
        # O endereço padrão depende de qual chave foi achada (ex.: OPENROUTER_API_KEY)
        default_url = dict(preset.get("key_default_urls") or {}).get(
            key_env_used, str(preset.get("default_url") or "https://api.openai.com/v1")
        )
        self.base_url = (
            (base_url or (os.environ.get(url_env, "").strip() if url_env else ""))
            or default_url
        ).rstrip("/")
        self.model_name = (
            (model_name or (os.environ.get(model_env, "").strip() if model_env else ""))
            or str(preset.get("default_model") or "gpt-4o-mini")
        )
        self.timeout = timeout
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.max_retries = max_retries
        self.retry_wait_sec = retry_wait_sec

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    @property
    def label(self) -> str:
        return f"{self.model_name} ({self.display_name})"

    def post_chat_completions(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Envia POST para `/chat/completions` com retry em 429/500/503 e retorna JSON."""
        if not self.is_configured:
            preset = OPENAI_COMPAT_PRESETS.get(self.name, {})
            envs = "/".join(preset.get("key_envs", (f"{self.name.upper()}_API_KEY",)))
            raise RuntimeError(
                f"{envs} não configurada. Defina a chave em `deploy/macmini/mnemosine.env` "
                f"ou no ambiente para usar {self.display_name}."
            )
        url = f"{self.base_url}/chat/completions"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": "mnemosine-cli/0.1",
            },
        )
        attempt = 0
        while True:
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = str(resp.read().decode("utf-8"))
                    return dict(json.loads(raw))
            except urllib.error.HTTPError as exc:
                body = exc.read().decode("utf-8", errors="ignore")
                detail = body[:300]
                if exc.code in {429, 500, 503} and attempt < self.max_retries:
                    attempt += 1
                    wait = requested_wait_sec(exc.headers, body) if exc.code == 429 else None
                    # Espera longa demais não vale: a próxima API da cadeia assume
                    if wait is None or wait <= MAX_RATE_LIMIT_WAIT_SEC:
                        time.sleep(self.retry_wait_sec * attempt if wait is None else wait)
                        continue
                raise RuntimeError(
                    f"Erro HTTP {exc.code} na API {self.display_name}: {detail}"
                ) from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                reason = getattr(exc, "reason", exc)
                raise RuntimeError(
                    f"Falha de rede ao acessar a API {self.display_name}: {reason}"
                ) from exc

    def ask(
        self,
        question: str,
        context_snippets: list[tuple[str, str]] | None = None,
    ) -> str:
        user_msg = _build_grounded_user_prompt(question, context_snippets)
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": _SYSTEM_PROMPT_PT},
                {"role": "user", "content": user_msg},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_output_tokens,
        }
        body = self.post_chat_completions(payload)
        choices = body.get("choices") or []
        if not choices:
            raise RuntimeError(f"API {self.display_name} não retornou resposta.")
        msg = choices[0].get("message") or {}
        answer = str(msg.get("content") or "").strip()
        if not answer:
            finish = choices[0].get("finish_reason") or "?"
            raise RuntimeError(
                f"API {self.display_name} retornou texto vazio (finish_reason={finish})."
            )
        if choices[0].get("finish_reason") == "length":
            answer += "\n\n(resposta cortada pelo limite de tokens)"
        return answer


def build_openai_compat_providers() -> dict[str, OpenAICompatProvider]:
    """Cria os provedores OpenAI-compatible (Groq, xAI Grok, DeepSeek, OpenAI) do ambiente."""
    return {name: OpenAICompatProvider(name) for name in OPENAI_COMPAT_PRESETS}


class HybridRouter:
    """Orquestra Mnemosine 332M -> provedores externos (failover) e Qwen local sob demanda."""

    def __init__(
        self,
        mnemosine: MnemosineLocalProvider,
        qwen: QwenLocalProvider | None = None,
        gemini: GeminiAPIProvider | None = None,
        retriever_fn: Callable[[str], list[tuple[str, str]]] | None = None,
        flywheel_logger: FlywheelLogger | None = None,
        qwen_fallback: bool = False,
        extra_providers: dict[str, Any] | None = None,
        provider_chain: tuple[str, ...] | None = None,
        share_private_notes: bool | None = None,
    ) -> None:
        self.mnemosine = mnemosine
        self.qwen = qwen
        self.gemini = gemini
        self.extra_providers: dict[str, Any] = dict(extra_providers or {})
        self.provider_chain = (
            tuple(provider_chain) if provider_chain is not None else parse_provider_chain()
        )
        self.retriever_fn = retriever_fn
        self.flywheel_logger = flywheel_logger
        # No modo auto, tenta o Qwen local quando todos os externos falham ou não têm chave.
        # Desligado por padrão: carregar o Qwen custa RAM e dezenas de segundos na 1ª vez.
        self.qwen_fallback = qwen_fallback
        # Notas pessoais (`private_docs`) não saem para APIs externas, a não ser por escolha
        # explícita (MNEMOSINE_NOTAS_PESSOAIS_NAS_APIS=1). O Qwen local continua recebendo.
        self.share_private_notes = (
            private_notes_to_apis_allowed()
            if share_private_notes is None
            else share_private_notes
        )

    def _external_provider_map(self) -> dict[str, Any]:
        mapping: dict[str, Any] = {}
        if self.gemini is not None:
            mapping["gemini"] = self.gemini
        mapping.update(self.extra_providers)
        return mapping

    def _retrieve_context(
        self, question: str, include_local_notes: bool
    ) -> list[tuple[str, str]]:
        if not include_local_notes or self.retriever_fn is None:
            return []
        try:
            return list(self.retriever_fn(question))
        except Exception:
            return []

    def _context_for_api(
        self, context_snippets: list[tuple[str, str]], private_docs: set[str] | None
    ) -> list[tuple[str, str]]:
        if self.share_private_notes:
            return list(context_snippets)
        return drop_private_snippets(context_snippets, private_docs)

    def status_badges(self) -> list[str]:
        """Resumo curto dos motores configurados (para UI e terminal)."""
        badges = ["Mnemosine 332M ✓"]
        if self.qwen is not None:
            state = "carregado" if self.qwen.is_loaded else "sob demanda"
            badges.append(f"{self.qwen.model_id.split('/')[-1]} ({state})")
        ext_map = self._external_provider_map()
        any_ext = False
        for name in self.provider_chain:
            prov = ext_map.get(name)
            if prov is not None and prov.is_configured:
                badges.append(f"{prov.model_name} ✓")
                any_ext = True
        if not any_ext:
            badges.append("Gemini (sem chave)")
        return badges

    def _maybe_log_teacher(
        self,
        result: RouteResult,
        *,
        log_flywheel: bool,
        private_docs: set[str] | None = None,
    ) -> None:
        if not log_flywheel or self.flywheel_logger is None:
            return
        if result.provider not in (*EXTERNAL_PROVIDER_NAMES, "qwen"):
            return
        uses_private_note = uses_private_docs(result, private_docs)
        # Só o Gemini entra aprovado; os demais ficam pendentes até o botão 👍
        auto_rating = auto_rating_for(result.provider)
        self.flywheel_logger.log_route(result, private=uses_private_note, rating=auto_rating)

    def route(
        self,
        question: str,
        mode: str = "auto",
        include_local_notes: bool = True,
        log_flywheel: bool = True,
        private_docs: set[str] | None = None,
    ) -> RouteResult:
        """Processa `question` no modo escolhido (`auto`, `mnemosine`, `qwen` ou provedor API)."""
        if mode not in VALID_MODES:
            raise ValueError(f"Modo inválido: {mode!r}. Use um de {VALID_MODES}.")

        t0 = time.perf_counter()

        if mode == "mnemosine":
            res = self.mnemosine.ask(question)
            return RouteResult(
                question=question,
                answer=res.final_answer,
                provider=self.mnemosine.name,
                provider_label=self.mnemosine.label,
                steps=res.steps,
                full_trace=res.full_trace,
                elapsed_sec=time.perf_counter() - t0,
            )

        if mode == "qwen":
            if self.qwen is None:
                raise RuntimeError("Provedor Qwen local não está habilitado.")
            ctx = filter_grounded_snippets(
                question,
                self._retrieve_context(question, include_local_notes),
                private_docs=private_docs,
            )
            answer = self.qwen.ask(question, context_snippets=ctx)
            out = RouteResult(
                question=question,
                answer=answer,
                provider=self.qwen.name,
                provider_label=self.qwen.label,
                elapsed_sec=time.perf_counter() - t0,
                context_docs=[src for src, _ in ctx],
            )
            self._maybe_log_teacher(out, log_flywheel=log_flywheel, private_docs=private_docs)
            return out

        if mode in EXTERNAL_PROVIDER_NAMES:
            prov = self._external_provider_map().get(mode)
            if prov is None or not prov.is_configured:
                if mode == "gemini":
                    raise RuntimeError(
                        "GEMINI_API_KEY não configurada. Defina a chave em "
                        "`deploy/macmini/mnemosine.env` para usar o Gemini."
                    )
                preset = OPENAI_COMPAT_PRESETS.get(mode, {})
                envs = "/".join(preset.get("key_envs", (f"{mode.upper()}_API_KEY",)))
                raise RuntimeError(
                    f"{envs} não configurada. Defina a chave em `deploy/macmini/mnemosine.env` "
                    f"para usar {preset.get('display', mode)}."
                )
            ctx = self._context_for_api(
                self._retrieve_context(question, include_local_notes), private_docs
            )
            answer = prov.ask(question, context_snippets=ctx)
            out = RouteResult(
                question=question,
                answer=answer,
                provider=prov.name,
                provider_label=prov.label,
                elapsed_sec=time.perf_counter() - t0,
                context_docs=[src for src, _ in ctx],
            )
            self._maybe_log_teacher(out, log_flywheel=log_flywheel, private_docs=private_docs)
            return out

        # Modo "auto": Mnemosine 332M para contas e notas ancoradas -> Gemini para o resto
        pre_reason = should_pre_escalate(question)
        if pre_reason is not None and self._has_external():
            return self._escalate(
                question, pre_reason, t0,
                include_local_notes=include_local_notes,
                log_flywheel=log_flywheel,
                private_docs=private_docs,
            )

        # Não é conta e as notas locais não cobrem a pergunta: escala sem gastar o 332M
        # (evita resposta errada em falso positivo parcial do BM25).
        if (
            self._has_external()
            and self.retriever_fn is not None
            and not is_math_question(question)
        ):
            ctx = self._retrieve_context(question, include_local_notes)
            if not is_kb_grounded(question, ctx, private_docs=private_docs):
                return self._escalate(
                    question, "fora da base local (sem cobertura nas notas)", t0,
                    include_local_notes=include_local_notes,
                    log_flywheel=log_flywheel,
                    private_docs=private_docs,
                )

        local_res = self.mnemosine.ask(question)
        abstain_reason = mnemosine_abstained(local_res)
        if abstain_reason is not None:
            return self._escalate(
                question, abstain_reason, t0,
                include_local_notes=include_local_notes,
                log_flywheel=log_flywheel,
                private_docs=private_docs,
                local_res=local_res,
            )
        return self._local_result(question, local_res, t0)

    # ------------------------------------------------------------------ auxiliares do auto

    def _external_chain(self) -> list[Any]:
        """Provedores externos na ordem configurada (failover automático em 429/erro)."""
        ext_map = self._external_provider_map()
        chain: list[Any] = []
        for name in self.provider_chain:
            prov = ext_map.get(name)
            if prov is not None and prov.is_configured:
                chain.append(prov)
        if self.qwen_fallback and self.qwen is not None:
            chain.append(self.qwen)
        return chain

    def _has_external(self) -> bool:
        return bool(self._external_chain())

    def _local_result(
        self,
        question: str,
        local_res: AgentResult,
        t0: float,
        note: str | None = None,
    ) -> RouteResult:
        return RouteResult(
            question=question,
            answer=local_res.final_answer,
            provider=self.mnemosine.name,
            provider_label=self.mnemosine.label,
            escalated=False,
            escalation_reason=note,
            steps=local_res.steps,
            full_trace=local_res.full_trace,
            elapsed_sec=time.perf_counter() - t0,
        )

    def _escalate(
        self,
        question: str,
        reason: str,
        t0: float,
        *,
        include_local_notes: bool,
        log_flywheel: bool,
        private_docs: set[str] | None,
        local_res: AgentResult | None = None,
    ) -> RouteResult:
        """Tenta Gemini e depois Qwen; se todos falharem, fica com a resposta do Mnemosine.

        Uma fonte que quebra (sem rede, cota 429, Qwen sem `transformers`) não derruba a
        resposta: a falha vira aviso em `escalation_reason`.
        """
        raw_ctx = self._retrieve_context(question, include_local_notes)
        failures: list[str] = []
        for provider in self._external_chain():
            # Qwen 1,5B só recebe notas que cobrem a pergunta; o Gemini lida bem com ruído.
            # Nota pessoal não sai da máquina sem MNEMOSINE_NOTAS_PESSOAIS_NAS_APIS=1.
            ctx = (
                filter_grounded_snippets(question, raw_ctx, private_docs=private_docs)
                if provider.name == "qwen"
                else self._context_for_api(raw_ctx, private_docs)
            )
            try:
                answer = provider.ask(question, context_snippets=ctx)
            except Exception as exc:  # noqa: BLE001 - qualquer falha da fonte vira aviso
                failures.append(f"{provider.label} falhou: {exc}")
                continue
            if not (answer or "").strip():
                failures.append(f"{provider.label} devolveu resposta vazia")
                continue
            out = RouteResult(
                question=question,
                answer=answer,
                provider=provider.name,
                provider_label=provider.label,
                escalated=True,
                escalation_reason=reason,
                failover=" · ".join(failures) or None,
                steps=local_res.steps if local_res is not None else [],
                full_trace=local_res.full_trace if local_res is not None else "",
                elapsed_sec=time.perf_counter() - t0,
                context_docs=[src for src, _ in ctx],
                local_answer=local_res.final_answer if local_res is not None else None,
            )
            self._maybe_log_teacher(out, log_flywheel=log_flywheel, private_docs=private_docs)
            return out

        # Nenhum externo respondeu: devolve o Mnemosine com o motivo e as falhas
        if local_res is None:
            local_res = self.mnemosine.ask(question)
        if failures:
            note = f"{reason} · " + " · ".join(failures)
        else:
            note = f"{reason} · configure GEMINI_API_KEY ou troque para Qwen local"
        return self._local_result(question, local_res, t0, note=note)
