"""Agente de código híbrido para o terminal (Mnemosine 332M + Qwen local + Gemini Function Calling).

Reaproveita o mesmo `GeminiAPIProvider`, `MnemosineLocalProvider`, `QwenLocalProvider` e
`FlywheelLogger` da interface web, adicionando:
- Loop multi-passo nativo via Function Calling da REST API do Gemini (zero SDK extra,
  preserva `thoughtSignature` dos modelos Gemini 3.x e ignora partes `thought: true`).
- Ferramentas seguras de workspace (`list_files`, `read_file`, `grep_text`, `edit_file`,
  `write_file`, `run_command`, `calc`, `search_notes`) com confirmação `[s/N]` + diff.
- Carregamento sob demanda (*lazy*) do Mnemosine 332M para o CLI abrir instantaneamente.
"""

from __future__ import annotations

import json
import re
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from mnemosine.agents.router import (
    _GEMINI_ENDPOINT,
    VALID_MODES,
    FlywheelLogger,
    GeminiAPIProvider,
    MnemosineLocalProvider,
    QwenLocalProvider,
    filter_grounded_snippets,
    is_kb_grounded,
    is_math_question,
    mnemosine_abstained,
)
from mnemosine.agents.workspace_tools import (
    MUTATING_TOOLS,
    ToolActionPreview,
    WorkspaceToolbox,
)

_CODING_SYSTEM_PROMPT = (
    "Você é o Mnemosine CLI, um assistente de engenharia de software rodando no terminal do "
    "usuário dentro do workspace '{workspace}'. Responda sempre em português do Brasil, de "
    "forma objetiva e prática.\n"
    "Regras:\n"
    "1. Use as ferramentas (`list_files`, `read_file`, `grep_text`) para inspecionar o código "
    "real antes de opinar ou editar.\n"
    "2. Para modificar código, leia o arquivo primeiro e prefira `edit_file` com contexto único; "
    "use `write_file` para criar arquivos novos.\n"
    "3. Depois de editar código, ofereça ou rode os testes/linter (`run_command`) para validar.\n"
    "4. Se o usuário recusar uma ação mutante, respeite imediatamente e siga sem insistir.\n"
    "5. Nunca invente conteúdo de arquivos que você não leu."
)

_WORKSPACE_TASK_RE = re.compile(
    r"(\b[\w\-/]+\.(py|md|txt|json|yaml|yml|toml|sh|js|ts|tsx|css|html|plist)\b|"
    r"\b(arquivo|arquivos|pasta|diretorio|diretório|repositorio|repositório|projeto|"
    r"codigo|código|script|funcao|função|classe|teste|testes|pytest|ruff|git|branch|"
    r"commit|diff|status|bug|erro|traceback|refatore|refatorar|implemente|implementar|"
    r"edite|editar|crie|criar|leia|ler|liste|listar|procure|buscar\s+no\s+código|"
    r"rode|rodar|execute|executar|terminal|comando)\b|```)",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class CodingToolEvent:
    """Registro de uma chamada de ferramenta feita pelo agente de código."""

    tool_name: str
    args: dict[str, Any]
    output: str
    approved: bool = True


@dataclass(frozen=True)
class CodingTurnResult:
    """Resultado de um turno do Mnemosine CLI híbrido."""

    question: str
    answer: str
    provider: str
    provider_label: str
    escalated: bool = False
    escalation_reason: str | None = None
    tool_events: list[CodingToolEvent] = field(default_factory=list)
    elapsed_sec: float = 0.0


def is_workspace_task(question: str) -> bool:
    """Identifica pedidos que envolvem arquivos, código, git ou comandos de terminal."""
    return bool(_WORKSPACE_TASK_RE.search((question or "").strip()))


class GeminiCodingAgent:
    """Loop agêntico multi-passo com Function Calling nativo na REST API do Google Gemini."""

    def __init__(
        self,
        provider: GeminiAPIProvider,
        toolbox: WorkspaceToolbox,
        *,
        max_tool_rounds: int = 12,
        max_output_tokens: int = 8192,
    ) -> None:
        self.provider = provider
        self.toolbox = toolbox
        self.max_tool_rounds = max_tool_rounds
        self.max_output_tokens = max_output_tokens
        self.history: list[dict[str, Any]] = []

    def reset(self) -> None:
        """Limpa o histórico multi-turn da sessão atual."""
        self.history.clear()

    def _call_gemini(self, contents: list[dict[str, Any]]) -> dict[str, Any]:
        if not self.provider.is_configured:
            raise RuntimeError(
                "GEMINI_API_KEY não configurada. Defina `GEMINI_API_KEY=...` em "
                "`~/.config/mnemosine/mnemosine.env`, em `deploy/macmini/mnemosine.env` "
                "ou no ambiente (`mnemosine --mostrar-config` mostra o que foi lido)."
            )
        gen_cfg: dict[str, Any] = {
            "temperature": self.provider.temperature,
            "maxOutputTokens": self.max_output_tokens,
        }
        if self.provider.thinking_level:
            gen_cfg["thinkingConfig"] = {"thinkingLevel": self.provider.thinking_level}

        payload = {
            "system_instruction": {
                "parts": [
                    {
                        "text": _CODING_SYSTEM_PROMPT.format(
                            workspace=self.toolbox.root.name or str(self.toolbox.root)
                        )
                    }
                ]
            },
            "contents": contents,
            "tools": [{"functionDeclarations": WorkspaceToolbox.gemini_function_declarations()}],
            "generationConfig": gen_cfg,
        }
        url = _GEMINI_ENDPOINT.format(model=self.provider.model_name)
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": self.provider.api_key,
            },
        )
        raw = self.provider._post_with_retry(req)
        return dict(json.loads(raw))

    def run_turn(
        self,
        question: str,
        *,
        confirm_fn: Callable[[ToolActionPreview], bool] | None = None,
        on_tool_event: Callable[[CodingToolEvent], None] | None = None,
    ) -> tuple[str, list[CodingToolEvent]]:
        """Executa um turno completo (pode fazer várias rodadas de ferramentas até concluir)."""
        self.history.append({"role": "user", "parts": [{"text": question}]})
        events: list[CodingToolEvent] = []

        for _ in range(self.max_tool_rounds):
            body = self._call_gemini(self.history)
            candidates = body.get("candidates") or []
            if not candidates:
                block = body.get("promptFeedback", {}).get("blockReason")
                raise RuntimeError(f"API Gemini não retornou resposta (motivo={block!r}).")

            candidate = candidates[0]
            finish = str(candidate.get("finishReason") or "")
            content = candidate.get("content") or {}
            parts = content.get("parts") or []

            # Mantém o turno original intacto no histórico (preserva `thoughtSignature` 3.x)
            if parts:
                self.history.append({"role": "model", "parts": parts})

            fn_calls = [p["functionCall"] for p in parts if "functionCall" in p]
            if not fn_calls:
                texts = [
                    str(p.get("text", ""))
                    for p in parts
                    if "text" in p and not p.get("thought")
                ]
                answer = "".join(texts).strip()
                if answer:
                    if finish == "MAX_TOKENS":
                        answer += "\n\n(resposta cortada pelo limite de tokens)"
                    return answer, events
                if finish == "MAX_TOKENS":
                    raise RuntimeError(
                        "API Gemini atingiu MAX_TOKENS antes de responder; "
                        "tente GEMINI_THINKING_LEVEL=minimal."
                    )
                raise RuntimeError(
                    f"API Gemini retornou texto vazio (finishReason={finish or '?'})."
                )

            response_parts: list[dict[str, Any]] = []
            for call in fn_calls:
                name = str(call.get("name") or "")
                raw_args = call.get("args")
                args: dict[str, Any] = dict(raw_args) if isinstance(raw_args, dict) else {}

                approved = True
                if name in MUTATING_TOOLS and confirm_fn is not None:
                    try:
                        preview = self.toolbox.preview_action(name, args)
                    except PermissionError as exc:
                        output = f"Erro: {exc}"
                        approved = False
                    else:
                        approved = bool(confirm_fn(preview))
                        output = (
                            self.toolbox.execute(name, args)
                            if approved
                            else "Ação cancelada pelo usuário."
                        )
                else:
                    output = self.toolbox.execute(name, args)

                event = CodingToolEvent(
                    tool_name=name, args=args, output=output, approved=approved
                )
                events.append(event)
                if on_tool_event is not None:
                    on_tool_event(event)

                response_parts.append(
                    {"functionResponse": {"name": name, "response": {"output": output}}}
                )

            self.history.append({"role": "user", "parts": response_parts})

        return (
            "Atingi o limite máximo de passos de ferramenta neste turno. "
            "Peça para continuar se quiser que eu prossiga."
        ), events


class HybridCodingCLI:
    """Orquestra Mnemosine 332M local (lazy), Qwen local e Gemini Coding Agent no terminal."""

    def __init__(
        self,
        toolbox: WorkspaceToolbox,
        *,
        gemini_provider: GeminiAPIProvider | None = None,
        qwen_provider: QwenLocalProvider | None = None,
        mnemosine_loader: Callable[[], MnemosineLocalProvider | None] | None = None,
        retriever_fn: Callable[[str], list[tuple[str, str]]] | None = None,
        flywheel_logger: FlywheelLogger | None = None,
        max_tool_rounds: int = 12,
    ) -> None:
        self.toolbox = toolbox
        self.gemini = gemini_provider or GeminiAPIProvider()
        self.qwen = qwen_provider or QwenLocalProvider()
        self._mnemosine_loader = mnemosine_loader
        self._mnemosine: MnemosineLocalProvider | None = None
        self._mnemosine_attempted = False
        self.retriever_fn = retriever_fn
        self.flywheel_logger = flywheel_logger
        self.coding_agent = GeminiCodingAgent(
            provider=self.gemini,
            toolbox=self.toolbox,
            max_tool_rounds=max_tool_rounds,
        )

    def _get_mnemosine(self) -> MnemosineLocalProvider | None:
        if not self._mnemosine_attempted:
            self._mnemosine_attempted = True
            if self._mnemosine_loader is not None:
                self._mnemosine = self._mnemosine_loader()
        return self._mnemosine

    @property
    def mnemosine_loaded(self) -> bool:
        return self._mnemosine is not None

    def reset_session(self) -> None:
        self.coding_agent.reset()

    def status_lines(self) -> list[str]:
        mn_state = (
            "carregado"
            if self._mnemosine is not None
            else ("sob demanda" if self._mnemosine_loader is not None else "desativado")
        )
        gem_state = f"{self.gemini.model_name} ✓" if self.gemini.is_configured else "sem chave"
        qwen_state = "carregado" if self.qwen.is_loaded else "sob demanda"
        lines = [
            f"Workspace : {self.toolbox.root}",
            f"Mnemosine : 332M local ({mn_state})",
            f"Gemini    : {gem_state}",
            f"Qwen      : {self.qwen.model_id.split('/')[-1]} ({qwen_state})",
        ]
        if self.flywheel_logger is not None:
            total, approved = self.flywheel_logger.count_records()
            lines.append(
                f"Flywheel  : {approved} aprovados / {total} registros "
                f"({self.flywheel_logger.path})"
            )
        return lines

    def _retrieve_notes(self, question: str) -> list[tuple[str, str]]:
        if self.retriever_fn is None:
            return []
        try:
            return list(self.retriever_fn(question))
        except Exception:
            return []

    def _log_gemini_turn(
        self,
        *,
        question: str,
        answer: str,
        events: list[CodingToolEvent],
        private_docs: set[str] | None = None,
        rejected: str | None = None,
        escalated: bool = False,
        escalation_reason: str | None = None,
    ) -> None:
        """Grava escaladas do CLI no Flywheel (sem vazar notas pessoais nem arquivos longos)."""
        if self.flywheel_logger is None:
            return
        uses_private = False
        if private_docs:
            for ev in events:
                if ev.tool_name == "search_notes" and any(
                    f"[{doc}]" in ev.output for doc in private_docs
                ):
                    uses_private = True
                    break
        # Quando houve ferramentas de workspace, guarda só o resumo curto (evita colar código
        # gigante no JSONL; para o escalar-v1 o que importa é o prompt -> <escalar>).
        stored_response = answer[:400] if events else answer
        self.flywheel_logger.log_record(
            prompt=question,
            response=stored_response,
            source="teacher",
            rating=1,
            private=uses_private,
            rejected=rejected,
            provider=self.gemini.name,
            provider_label=self.gemini.label,
            escalated=escalated,
            escalation_reason=escalation_reason,
        )

    def ask(
        self,
        question: str,
        *,
        mode: str = "auto",
        confirm_fn: Callable[[ToolActionPreview], bool] | None = None,
        on_tool_event: Callable[[CodingToolEvent], None] | None = None,
        private_docs: set[str] | None = None,
    ) -> CodingTurnResult:
        """Processa a pergunta no modo escolhido (`auto`, `mnemosine`, `qwen` ou `gemini`)."""
        if mode not in VALID_MODES:
            raise ValueError(f"Modo inválido: {mode!r}. Use um de {VALID_MODES}.")

        t0 = time.perf_counter()

        if mode == "mnemosine":
            mn = self._get_mnemosine()
            if mn is None:
                raise RuntimeError(
                    "Checkpoint local do Mnemosine não encontrado. Passe `--checkpoint` e "
                    "`--tokenizer` ou coloque-os em `runs/332m/`."
                )
            res = mn.ask(question)
            return CodingTurnResult(
                question=question,
                answer=res.final_answer,
                provider=mn.name,
                provider_label=mn.label,
                elapsed_sec=time.perf_counter() - t0,
            )

        if mode == "qwen":
            ctx = filter_grounded_snippets(
                question, self._retrieve_notes(question), private_docs=private_docs
            )
            answer = self.qwen.ask(question, context_snippets=ctx)
            if self.flywheel_logger is not None:
                uses_priv = bool(private_docs and any(s in private_docs for s, _ in ctx))
                self.flywheel_logger.log_record(
                    prompt=question,
                    response=answer,
                    source="teacher",
                    rating=0,
                    private=uses_priv,
                    provider=self.qwen.name,
                    provider_label=self.qwen.label,
                )
            return CodingTurnResult(
                question=question,
                answer=answer,
                provider=self.qwen.name,
                provider_label=self.qwen.label,
                elapsed_sec=time.perf_counter() - t0,
            )

        if mode == "gemini":
            answer, events = self.coding_agent.run_turn(
                question, confirm_fn=confirm_fn, on_tool_event=on_tool_event
            )
            reason = (
                "tarefa de código/workspace" if (events or is_workspace_task(question)) else None
            )
            self._log_gemini_turn(
                question=question,
                answer=answer,
                events=events,
                private_docs=private_docs,
                escalated=False,
                escalation_reason=reason,
            )
            return CodingTurnResult(
                question=question,
                answer=answer,
                provider=self.gemini.name,
                provider_label=self.gemini.label,
                tool_events=events,
                elapsed_sec=time.perf_counter() - t0,
            )

        # Modo "auto": tarefas de código/workspace -> Gemini Coding Agent;
        # contas rápidas e perguntas ancoradas nas notas locais -> Mnemosine 332M local.
        workspace_task = is_workspace_task(question)
        can_try_local = self._mnemosine_loader is not None and not workspace_task
        if can_try_local:
            local_eligible = is_math_question(question) or is_kb_grounded(
                question, self._retrieve_notes(question), private_docs=private_docs
            )
            if local_eligible or not self.gemini.is_configured:
                mn = self._get_mnemosine()
                if mn is not None:
                    local_res = mn.ask(question)
                    abstain_reason = mnemosine_abstained(local_res)
                    if abstain_reason is None or not self.gemini.is_configured:
                        return CodingTurnResult(
                            question=question,
                            answer=local_res.final_answer,
                            provider=mn.name,
                            provider_label=mn.label,
                            escalation_reason=abstain_reason,
                            elapsed_sec=time.perf_counter() - t0,
                        )
                    # Absteve com Gemini disponível -> escala
                    answer, events = self.coding_agent.run_turn(
                        question, confirm_fn=confirm_fn, on_tool_event=on_tool_event
                    )
                    self._log_gemini_turn(
                        question=question,
                        answer=answer,
                        events=events,
                        private_docs=private_docs,
                        rejected=local_res.final_answer,
                        escalated=True,
                        escalation_reason=abstain_reason,
                    )
                    return CodingTurnResult(
                        question=question,
                        answer=answer,
                        provider=self.gemini.name,
                        provider_label=self.gemini.label,
                        escalated=True,
                        escalation_reason=abstain_reason,
                        tool_events=events,
                        elapsed_sec=time.perf_counter() - t0,
                    )

        reason = (
            "tarefa de código/workspace"
            if (workspace_task)
            else "fora da base local (sem cobertura nas notas)"
        )
        answer, events = self.coding_agent.run_turn(
            question, confirm_fn=confirm_fn, on_tool_event=on_tool_event
        )
        effective_reason = "tarefa de código/workspace" if events else reason
        self._log_gemini_turn(
            question=question,
            answer=answer,
            events=events,
            private_docs=private_docs,
            escalated=True,
            escalation_reason=effective_reason,
        )
        return CodingTurnResult(
            question=question,
            answer=answer,
            provider=self.gemini.name,
            provider_label=self.gemini.label,
            escalated=True,
            escalation_reason=effective_reason,
            tool_events=events,
            elapsed_sec=time.perf_counter() - t0,
        )
