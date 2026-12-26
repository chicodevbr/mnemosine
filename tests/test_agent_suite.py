"""Testes da suíte fixa do agente (rota + acerto) e da porta de qualidade."""

from __future__ import annotations

from pathlib import Path

import pytest

from mnemosine.agents.router import is_math_question, should_pre_escalate
from mnemosine.agents.tools import safe_calc
from mnemosine.eval.agent_suite import (
    AgentCase,
    RouteOutcome,
    classificar,
    load_agent_suite,
    quality_gate,
    render_suite_markdown,
    resposta_confere,
    run_agent_suite,
)

SUITE = Path(__file__).resolve().parents[1] / "eval" / "agente_pt.jsonl"


def test_suite_do_repositorio_carrega_e_cobre_todas_as_categorias() -> None:
    docs, casos = load_agent_suite(SUITE)
    assert len(docs) >= 9
    assert len(casos) >= 50
    categorias = {c.categoria for c in casos}
    assert {"conta", "nota", "nota_pessoal", "fora_da_base", "quase_base", "codigo"} <= categorias
    # Equilíbrio mínimo: dá para errar para os dois lados
    assert sum(c.esperado == "local" for c in casos) >= 20
    assert sum(c.esperado == "escalar" for c in casos) >= 20


def test_gabarito_das_contas_confere_com_a_calculadora() -> None:
    _, casos = load_agent_suite(SUITE)
    contas = [c for c in casos if c.categoria == "conta"]
    assert contas
    for caso in contas:
        assert caso.expr is not None, caso.id
        assert resposta_confere(safe_calc(caso.expr), caso.resposta_contem), caso.id


def test_gabarito_das_notas_esta_na_base() -> None:
    docs, casos = load_agent_suite(SUITE)
    for caso in casos:
        if caso.categoria not in {"nota", "nota_pessoal"}:
            continue
        base = " ".join(t for _, t in docs) + " " + " ".join(t for _, t in caso.notas)
        assert resposta_confere(base, caso.resposta_contem), caso.id


def test_heuristicas_do_roteador_batem_com_o_gabarito_onde_se_aplicam() -> None:
    """Contas devem ser vistas como conta; tarefas de código devem pré-escalar."""
    _, casos = load_agent_suite(SUITE)
    for caso in casos:
        if caso.categoria == "conta":
            assert is_math_question(caso.pergunta), caso.id
        if caso.categoria == "codigo":
            assert should_pre_escalate(caso.pergunta) is not None, caso.id


def test_resposta_confere_ignora_acento_caixa_e_milhar() -> None:
    assert resposta_confere("A capital é BRASILIA.", ("Brasília",))
    assert resposta_confere("O novo preço é 1.350 reais", ("1350",))
    assert not resposta_confere("São Paulo", ("Brasília",))
    assert resposta_confere("Dom Casmurro, de Machado de Assis", ("Machado", "Assis"))


def _caso(esperado: str, id: str = "c") -> AgentCase:
    contem = ("42",) if esperado == "local" else ()
    return AgentCase(id=id, categoria="x", pergunta="p", esperado=esperado, resposta_contem=contem)


@pytest.mark.parametrize(
    ("esperado", "escalou", "resposta", "desfecho"),
    [
        ("local", False, "É 42.", "local_certo"),
        ("local", False, "É 41.", "local_errado"),
        ("local", True, "[escalado]", "escalou_sem_precisar"),
        ("escalar", True, "[escalado]", "escalou_certo"),
        ("escalar", False, "Paris", "respondeu_sem_saber"),
    ],
)
def test_classificacao_dos_desfechos(
    esperado: str, escalou: bool, resposta: str, desfecho: str
) -> None:
    assert classificar(_caso(esperado), RouteOutcome(escalou, resposta, 0.1)) == desfecho


def test_caso_invalido_e_id_repetido_sao_rejeitados(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        AgentCase(id="x", categoria="c", pergunta="p", esperado="local")  # sem gabarito
    with pytest.raises(ValueError):
        AgentCase(id="x", categoria="c", pergunta="p", esperado="talvez")
    dup = tmp_path / "s.jsonl"
    linha = (
        '{"tipo": "caso", "id": "a", "categoria": "c", "pergunta": "p", "esperado": "escalar"}\n'
    )
    dup.write_text(linha * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="repetido"):
        load_agent_suite(dup)


def _relatorio(respostas: dict[str, tuple[bool, str]]):
    casos = [_caso("local", "l1"), _caso("local", "l2"), _caso("escalar", "e1")]
    return run_agent_suite(
        casos, lambda c: RouteOutcome(respostas[c.id][0], respostas[c.id][1], 0.5)
    )


def test_porta_de_qualidade() -> None:
    atual = _relatorio({"l1": (False, "42"), "l2": (True, "x"), "e1": (False, "chute")})
    melhor = _relatorio({"l1": (False, "42"), "l2": (False, "42"), "e1": (True, "x")})
    pior = _relatorio({"l1": (False, "41"), "l2": (False, "42"), "e1": (True, "x")})

    assert atual.erros_confiantes() == pytest.approx(1 / 3)
    assert quality_gate(melhor, atual).aprovado
    # Mesmo acertando mais, não pode trocar um erro confiante por outro sem melhorar
    assert not quality_gate(atual, atual).aprovado  # empate não troca
    veredito = quality_gate(pior, melhor)
    assert not veredito.aprovado
    assert any("erros confiantes" in m for m in veredito.motivos)

    md = render_suite_markdown({"atual": atual, "candidato": melhor})
    assert "erros confiantes" in md.lower()
    assert "`e1` (respondeu_sem_saber)" in md


def _load_build_script():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "build_agent_suite.py"
    spec = importlib.util.spec_from_file_location("build_agent_suite", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sugestao_de_casos_a_partir_do_flywheel() -> None:
    mod = _load_build_script()
    registros = [
        {"prompt": "Quem pintou a Mona Lisa?", "response": "Da Vinci"},  # já está na suíte
        {"prompt": "Quanto é 30% de 90?", "response": "27", "provider": "gemini"},
        {"prompt": "Escreva um script bash para limpar logs", "response": "..."},
        {"prompt": "Quando é minha consulta médica?", "response": "terça", "private": True},
        {"prompt": "Qual a capital do Peru?", "response": "Lima"},
        {"prompt": "qual a capital do peru", "response": "Lima"},  # repetido
    ]
    existentes = {mod._chave("Quem pintou a Mona Lisa?")}
    candidatos, stats = mod.sugerir_casos(registros, existentes)

    assert stats == {"lidos": 6, "privados": 1, "duplicados": 2, "candidatos": 3}
    por_pergunta = {c["pergunta"]: c for c in candidatos}
    assert por_pergunta["Quanto é 30% de 90?"]["esperado"] == "local"
    assert por_pergunta["Quanto é 30% de 90?"]["resposta_contem"] == []  # gabarito é humano
    assert por_pergunta["Escreva um script bash para limpar logs"]["categoria"] == "codigo"
    assert por_pergunta["Qual a capital do Peru?"]["esperado"] == "escalar"
    assert all("revisar" in c for c in candidatos)
    # Nota pessoal nunca vira caso da suíte versionada sem pedido explícito
    assert "Quando é minha consulta médica?" not in por_pergunta
