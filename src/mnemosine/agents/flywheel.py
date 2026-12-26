"""Ciclo do flywheel do agente: registros aprovados -> trajetórias de treino.

O 332M não deve aprender conhecimento geral (isso é papel do Gemini/Qwen no roteador).
Então o que vem do uso real vira treino só nos temas que ele deve dominar:

- **escalada certa** (resposta de professor aprovada para pergunta que não é conta):
  vira exemplo de `<escalar>`. Código e texto longo vão direto para
  `<escalar>tarefa complexa</escalar>`; o resto busca primeiro e escreve
  `<escalar>fora da base</escalar>` depois de ver que a base não responde;
- **resposta local aprovada ou corrigida** (provedor `mnemosine` ou `source=correction`)
  sobre a base local: vira exemplo de `busca -> <resposta>`, só se a busca de fato devolve
  um documento (senão o modelo aprenderia a responder sem evidência).

O que nunca entra: registro não aprovado, registro privado (nota pessoal), pergunta
repetida e pergunta que está numa suíte de avaliação (senão a porta de qualidade mediria
memorização). Contas são separadas para revisão: a `calc` resolve, mas o registro não
guarda a expressão.
"""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass, field
from typing import Any

from mnemosine.agents.dataset import (
    AGENT_PROTOCOL_ESCALAR,
    ToolTrajectory,
    generate_escalation_tool_trajectories,
    generate_search_tool_trajectories,
)
from mnemosine.agents.router import (
    _QUERY_FILLER_TERMS,
    is_math_question,
    should_pre_escalate,
)
from mnemosine.agents.tools import ToolRegistry
from mnemosine.rag.bm25 import normalize_pt_tokens

TEACHER_PROVIDERS = frozenset({"gemini", "qwen", "groq", "grok", "deepseek", "openai"})


def _chave(texto: str) -> str:
    decomposed = unicodedata.normalize("NFKD", (texto or "").lower())
    sem_acento = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(normalize_pt_tokens(sem_acento, remove_stopwords=False))


def search_query_from_question(question: str, max_terms: int = 6) -> str:
    """Consulta de busca a partir da pergunta: termos de conteúdo, sem acento nem filler."""
    termos = [
        t for t in normalize_pt_tokens(question, remove_stopwords=True)
        if t not in _QUERY_FILLER_TERMS
    ]
    return " ".join(termos[:max_terms]) or " ".join(normalize_pt_tokens(question)[:max_terms])


def is_approved(row: dict[str, Any], accept_rating: bool = False) -> bool:
    """Aprovado = você confirmou (`verified=true`, botão 👍 ou correção).

    Com `accept_rating=True`, também conta `rating > 0`, que é como o logger grava as
    respostas do Gemini automaticamente (sem você ter olhado).
    """
    if row.get("verified") is True:
        return True
    rating = row.get("rating")
    return accept_rating and isinstance(rating, (int, float)) and rating > 0


@dataclass
class CycleStats:
    lidos: int = 0
    nao_aprovados: int = 0
    privados: int = 0
    repetidos: int = 0
    em_suite: int = 0
    contas_para_revisar: int = 0
    sem_evidencia: int = 0
    escalada: int = 0
    resposta_local: int = 0
    contas: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, int]:
        return {k: v for k, v in self.__dict__.items() if isinstance(v, int)}


def records_to_trajectories(
    rows: list[dict[str, Any]],
    registry: ToolRegistry,
    exclude_questions: set[str] | None = None,
    accept_rating: bool = False,
    protocol: str = AGENT_PROTOCOL_ESCALAR,
) -> tuple[list[ToolTrajectory], CycleStats]:
    """Transforma registros do `escalations.jsonl` em trajetórias do protocolo escalar-v1."""
    if protocol != AGENT_PROTOCOL_ESCALAR:
        raise ValueError("O ciclo do flywheel gera trajetórias do protocolo escalar-v1.")
    stats = CycleStats()
    excluidas = {_chave(q) for q in (exclude_questions or set())}

    # Último registro aprovado de cada pergunta vence (ex.: 👍 depois do registro automático)
    escolhidos: dict[str, dict[str, Any]] = {}
    for row in rows:
        stats.lidos += 1
        pergunta = str(row.get("prompt") or "").strip()
        if not pergunta:
            continue
        if not is_approved(row, accept_rating):
            stats.nao_aprovados += 1
            continue
        if row.get("private") is True:
            stats.privados += 1
            continue
        chave = _chave(pergunta)
        if chave in excluidas:
            stats.em_suite += 1
            continue
        if chave in escolhidos:
            stats.repetidos += 1
        escolhidos[chave] = row

    busca_escalar: list[tuple[str, str]] = []
    direto_escalar: list[str] = []
    busca_responder: list[tuple[str, str, str]] = []
    for row in escolhidos.values():
        pergunta = str(row["prompt"]).strip()
        resposta = str(row.get("response") or "").strip()
        provider = str(row.get("provider") or "")
        if is_math_question(pergunta):
            stats.contas_para_revisar += 1
            stats.contas.append(pergunta)
            continue
        if provider in TEACHER_PROVIDERS and row.get("source") != "correction":
            reason_txt = str(row.get("escalation_reason") or "").lower()
            is_code_escalation = "código" in reason_txt or "workspace" in reason_txt
            if should_pre_escalate(pergunta) or is_code_escalation:
                direto_escalar.append(pergunta)
            else:
                busca_escalar.append((pergunta, search_query_from_question(pergunta)))
            stats.escalada += 1
            continue
        # Resposta local aprovada ou corrigida: só treina se a busca traz evidência
        consulta = search_query_from_question(pergunta)
        obs = registry.execute("busca", consulta)
        if not resposta or "nenhum documento" in obs.lower():
            stats.sem_evidencia += 1
            continue
        busca_responder.append((pergunta, consulta, resposta))
        stats.resposta_local += 1

    trajs: list[ToolTrajectory] = []
    if busca_escalar or direto_escalar:
        trajs += generate_escalation_tool_trajectories(
            busca_escalar, direto_escalar, registry=registry, protocol=protocol
        )
    if busca_responder:
        trajs += generate_search_tool_trajectories(
            busca_responder, registry=registry, protocol=protocol
        )
    return trajs, stats
