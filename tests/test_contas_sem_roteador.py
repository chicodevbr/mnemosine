"""Avaliação das contas da suíte fixa direto no agente (sem roteador)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from mnemosine.eval.agent_suite import AgentCase, avaliar_contas_sem_roteador, load_agent_suite

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class _Res:
    final_answer: str
    steps: list[object] = field(default_factory=list)


class _AgenteFalso:
    """Acerta só as perguntas que conhece e sempre usa a calculadora."""

    def __init__(self, respostas: dict[str, str]) -> None:
        self.respostas = respostas
        self.perguntas: list[str] = []

    def run(self, question: str, **_kwargs: object) -> _Res:
        self.perguntas.append(question)
        return _Res(self.respostas.get(question, "não sei"), steps=["calc"])


def test_avalia_so_as_contas_locais() -> None:
    casos = [
        AgentCase("c1", "conta", "Qual é o dobro de 21?", "local", ("42",)),
        AgentCase("c2", "conta", "Qual é a metade de 96?", "local", ("48",)),
        AgentCase("n1", "nota", "Qual é a capital?", "local", ("Brasília",)),
        AgentCase("f1", "fora_da_base", "Quem pintou a Mona Lisa?", "escalar"),
    ]
    agente = _AgenteFalso({"Qual é o dobro de 21?": "O dobro é 42."})

    acc, uso, n = avaliar_contas_sem_roteador(agente, casos)

    assert n == 2
    assert acc == 0.5
    assert uso == 1.0
    assert agente.perguntas == ["Qual é o dobro de 21?", "Qual é a metade de 96?"]


def test_suite_fixa_tem_contas_para_medir_generalizacao() -> None:
    _docs, casos = load_agent_suite(REPO_ROOT / "eval" / "agente_pt.jsonl")
    acc, _uso, n = avaliar_contas_sem_roteador(_AgenteFalso({}), casos)
    assert n >= 10
    assert acc == 0.0
