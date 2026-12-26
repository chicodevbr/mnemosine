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
    "forma clara, direta e honesta. Se houver trechos de notas locais do usuário fornecidos "
    "abaixo, priorize essas informações ao responder."
)

# Sinais objetivos de que o pedido foge do escopo de um modelo de 332M (código / texto longo)
_PRE_ESCALATE_PATTERNS = (
    re.compile(r"```"),
    re.compile(
        r"\b(refatore|refatorar|implemente|implementar|debug|debugar|traceback|stack\s*trace|"
        r"dockerfile|kubernetes|terraform|pull\s*request|regex|expressão\s+regular|"
        r"escreva\s+um\s+(código|script|programa)|escreva\s+uma\s+função|"
        r"crie\s+um\s+(script|app|site|servidor|endpoint|teste)|"
        r"corrija\s+o\s+(bug|erro|código)|otimize\s+o\s+código)\b",
        flags=re.IGNORECASE,
    ),
)

# Padrões de abstenção ancorada treinados no Mnemosine 332M
_ABSTENTION_PATTERNS = (
    re.compile(r"\bnão\s+tenho\s+(acesso|como|informações?|dados)\b", flags=re.IGNORECASE),
    re.compile(r"\bnão\s+(consigo|posso)\s+(prever|acessar|responder|informar)\b", re.IGNORECASE),
    re.compile(r"\bnão\s+informam\b", flags=re.IGNORECASE),
    re.compile(r"\bnenhum\s+documento\s+relevante\b", flags=re.IGNORECASE),
    re.compile(r"\bfora\s+d[ao]\s+(base|escopo)\b", flags=re.IGNORECASE),
)

# Palavras interrogativas/genéricas ignoradas ao medir se a pergunta está ancorada na base local
_QUERY_FILLER_TERMS: frozenset[str] = frozenset(
    {
        "quem", "quando", "onde", "porque", "quanto", "quantos", "quantas",
        "qual", "quais", "como", "explique", "explica", "diga", "fale", "conte",
        "escreveu", "fica", "ficam", "esta", "estao", "lugar", "coisa", "pode",
        "me", "meu", "minha", "meus", "minhas", "sobre", "significa", "serve",
    }
)

_MATH_QUESTION_RE = re.compile(
    r"(\d+\s*[\+\-\*\/×÷%]\s*\d+|"
    r"\d+.*\b(vezes|mais|menos|dividido|desconto|dobro|triplo|metade|quanto\s+pago|"
    r"quantos?\s+(restam|ficam|possui|tem|tera|terao|sao)|pacotes?|reais|total|soma|calcule)\b|"
    r"\b(calcule|quanto\s+e|quanto\s+da)\b.*\d+)",
    flags=re.IGNORECASE,
)

VALID_MODES = ("auto", "mnemosine", "qwen", "gemini")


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
    ) -> dict[str, Any]:
        clean_prompt = (prompt or "").strip()
        clean_response = (response or "").strip()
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
            record["rejected"] = rejected.strip()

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
        chosen_source = source or ("teacher" if result.provider in {"gemini", "qwen"} else "user")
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
        )

    def count_records(self) -> tuple[int, int]:
        """Retorna `(total_linhas, aprovados_para_sft)` no arquivo atual."""
        if not self.path.is_file():
            return 0, 0
        from mnemosine.posttrain.feedback import load_feedback_examples

        _, stats = load_feedback_examples(self.path)
        return int(stats["records"]), int(stats["approved"])


def is_math_question(question: str) -> bool:
    """Detecta perguntas aritméticas/problemas de conta que o Mnemosine resolve via `calc`."""
    return bool(_MATH_QUESTION_RE.search((question or "").strip()))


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

    q_set = set(content_terms)
    for source, text in context_snippets:
        doc_terms = set(normalize_pt_tokens(text, remove_stopwords=True))
        matched = len(q_set & doc_terms)
        coverage = matched / len(q_set)
        if len(q_set) == 1:
            if matched == 1:
                return True
        elif private_docs and source in private_docs and matched >= 1 and coverage >= 0.5:
            return True
        elif matched >= 2 and coverage >= 0.5:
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
    return None


def mnemosine_abstained(result: AgentResult) -> str | None:
    """Detecta se o Mnemosine 332M se absteve ou não encontrou evidência na base local."""
    answer = (result.final_answer or "").strip()
    if not answer:
        return "resposta vazia do modelo local"

    # Se usou `calc`, confiamos na resposta local (calculadora AST exata)
    used_calc = any(step.tool_name == "calc" for step in result.steps)
    if not used_calc and result.steps:
        all_empty_search = all(
            step.tool_name == "busca"
            and "nenhum documento relevante" in step.observation.lower()
            for step in result.steps
        )
        if all_empty_search:
            return "nenhum documento relevante na base local"

    for pattern in _ABSTENTION_PATTERNS:
        if pattern.search(answer):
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
        max_new_tokens: int = 384,
        device: str | None = None,
    ) -> None:
        self.model_id = (
            model_id
            or os.environ.get("MNEMOSINE_QWEN_MODEL", "").strip()
            or DEFAULT_QWEN_MODEL
        )
        self.max_new_tokens = max_new_tokens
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
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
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
        max_output_tokens: int = 1024,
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
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="ignore")[:300]
            raise RuntimeError(f"Erro HTTP {exc.code} na API Gemini: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Falha de rede ao acessar a API Gemini: {exc.reason}") from exc

        body = json.loads(raw)
        candidates = body.get("candidates") or []
        if not candidates:
            block = body.get("promptFeedback", {}).get("blockReason")
            raise RuntimeError(f"API Gemini não retornou resposta (motivo={block!r}).")

        parts = candidates[0].get("content", {}).get("parts") or []
        texts = [str(p.get("text", "")) for p in parts if "text" in p]
        answer = "".join(texts).strip()
        if not answer:
            raise RuntimeError("API Gemini retornou texto vazio.")
        return answer


class HybridRouter:
    """Orquestra Mnemosine 332M -> Google Gemini (auto) e Qwen local sob demanda."""

    def __init__(
        self,
        mnemosine: MnemosineLocalProvider,
        qwen: QwenLocalProvider | None = None,
        gemini: GeminiAPIProvider | None = None,
        retriever_fn: Callable[[str], list[tuple[str, str]]] | None = None,
        flywheel_logger: FlywheelLogger | None = None,
    ) -> None:
        self.mnemosine = mnemosine
        self.qwen = qwen
        self.gemini = gemini
        self.retriever_fn = retriever_fn
        self.flywheel_logger = flywheel_logger

    def _retrieve_context(
        self, question: str, include_local_notes: bool
    ) -> list[tuple[str, str]]:
        if not include_local_notes or self.retriever_fn is None:
            return []
        try:
            return list(self.retriever_fn(question))
        except Exception:
            return []

    def status_badges(self) -> list[str]:
        """Resumo curto dos motores configurados (para UI e terminal)."""
        badges = ["Mnemosine 332M ✓"]
        if self.qwen is not None:
            state = "carregado" if self.qwen.is_loaded else "sob demanda"
            badges.append(f"{self.qwen.model_id.split('/')[-1]} ({state})")
        if self.gemini is not None and self.gemini.is_configured:
            badges.append(f"{self.gemini.model_name} ✓")
        else:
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
        if result.provider not in {"gemini", "qwen"}:
            return
        uses_private_note = bool(
            private_docs and any(doc in private_docs for doc in result.context_docs)
        )
        self.flywheel_logger.log_route(result, private=uses_private_note)

    def route(
        self,
        question: str,
        mode: str = "auto",
        include_local_notes: bool = True,
        log_flywheel: bool = True,
        private_docs: set[str] | None = None,
    ) -> RouteResult:
        """Processa `question` no modo escolhido (`auto`, `mnemosine`, `qwen` ou `gemini`)."""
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
            ctx = self._retrieve_context(question, include_local_notes)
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

        if mode == "gemini":
            if self.gemini is None or not self.gemini.is_configured:
                raise RuntimeError(
                    "GEMINI_API_KEY não configurada. Defina a chave em "
                    "`deploy/macmini/mnemosine.env` para usar o Gemini."
                )
            ctx = self._retrieve_context(question, include_local_notes)
            answer = self.gemini.ask(question, context_snippets=ctx)
            out = RouteResult(
                question=question,
                answer=answer,
                provider=self.gemini.name,
                provider_label=self.gemini.label,
                elapsed_sec=time.perf_counter() - t0,
                context_docs=[src for src, _ in ctx],
            )
            self._maybe_log_teacher(out, log_flywheel=log_flywheel, private_docs=private_docs)
            return out

        # Modo "auto": Mnemosine 332M para contas e notas ancoradas -> Gemini para o resto
        gemini_ready = self.gemini is not None and self.gemini.is_configured
        pre_reason = should_pre_escalate(question)
        if pre_reason is not None and gemini_ready and self.gemini is not None:
            ctx = self._retrieve_context(question, include_local_notes)
            answer = self.gemini.ask(question, context_snippets=ctx)
            out = RouteResult(
                question=question,
                answer=answer,
                provider=self.gemini.name,
                provider_label=self.gemini.label,
                escalated=True,
                escalation_reason=pre_reason,
                elapsed_sec=time.perf_counter() - t0,
                context_docs=[src for src, _ in ctx],
            )
            self._maybe_log_teacher(out, log_flywheel=log_flywheel, private_docs=private_docs)
            return out

        # Se há buscador BM25 + Gemini ativo e não é conta nem está ancorado nas notas locais,
        # escala direto pro Gemini (evita resposta errada do 332M em falso positivo parcial do BM25)
        if (
            gemini_ready
            and self.gemini is not None
            and self.retriever_fn is not None
            and not is_math_question(question)
        ):
            ctx = self._retrieve_context(question, include_local_notes)
            if not is_kb_grounded(question, ctx, private_docs=private_docs):
                answer = self.gemini.ask(question, context_snippets=ctx)
                out = RouteResult(
                    question=question,
                    answer=answer,
                    provider=self.gemini.name,
                    provider_label=self.gemini.label,
                    escalated=True,
                    escalation_reason="fora da base local (sem cobertura nas notas)",
                    elapsed_sec=time.perf_counter() - t0,
                    context_docs=[src for src, _ in ctx],
                )
                self._maybe_log_teacher(out, log_flywheel=log_flywheel, private_docs=private_docs)
                return out

        local_res = self.mnemosine.ask(question)
        abstain_reason = mnemosine_abstained(local_res)
        if abstain_reason is not None and gemini_ready and self.gemini is not None:
            ctx = self._retrieve_context(question, include_local_notes)
            answer = self.gemini.ask(question, context_snippets=ctx)
            out = RouteResult(
                question=question,
                answer=answer,
                provider=self.gemini.name,
                provider_label=self.gemini.label,
                escalated=True,
                escalation_reason=abstain_reason,
                steps=local_res.steps,
                full_trace=local_res.full_trace,
                elapsed_sec=time.perf_counter() - t0,
                context_docs=[src for src, _ in ctx],
                local_answer=local_res.final_answer,
            )
            self._maybe_log_teacher(out, log_flywheel=log_flywheel, private_docs=private_docs)
            return out

        hint: str | None = None
        if abstain_reason is not None and not gemini_ready:
            hint = f"{abstain_reason} · configure GEMINI_API_KEY ou troque para Qwen local"
        return RouteResult(
            question=question,
            answer=local_res.final_answer,
            provider=self.mnemosine.name,
            provider_label=self.mnemosine.label,
            escalated=False,
            escalation_reason=hint,
            steps=local_res.steps,
            full_trace=local_res.full_trace,
            elapsed_sec=time.perf_counter() - t0,
        )
