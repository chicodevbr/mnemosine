"""Ciclo do flywheel: só registros aprovados, sem dado pessoal, sem vazar para as suítes."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from mnemosine.agents import (
    AGENT_PROTOCOL_ESCALAR,
    AGENT_PROTOCOL_V0,
    AgentStep,
    RouteResult,
    ToolRegistry,
    load_trajectories_jsonl,
    make_bm25_search_tool,
    make_calc_tool,
    save_trajectories_jsonl,
    uses_private_docs,
)
from mnemosine.agents.flywheel import (
    is_approved,
    records_to_trajectories,
    search_query_from_question,
)
from mnemosine.rag import BM25Retriever

REPO = Path(__file__).resolve().parents[1]

DOCS = [
    ("brasil_geografia.txt", "A capital do Brasil é Brasília, no Centro-Oeste."),
    ("astronomia.txt", "Júpiter é o maior planeta do Sistema Solar."),
    ("quimica_basica.txt", "A fórmula química da água é H2O."),
]


def _registry() -> ToolRegistry:
    retriever = BM25Retriever.from_texts(DOCS, max_chars=400, overlap=50)
    return ToolRegistry(
        [make_calc_tool(), make_bm25_search_tool(retriever, top_k=1, min_score=0.5)]
    )


def _row(prompt: str, **kw: object) -> dict[str, object]:
    base: dict[str, object] = {
        "prompt": prompt,
        "response": "resposta",
        "provider": "gemini",
        "rating": 1,
        "verified": False,
        "private": False,
        "source": "teacher",
    }
    base.update(kw)
    return base


def test_aprovado_por_padrao_so_com_verificacao_humana() -> None:
    assert is_approved({"verified": True})
    assert not is_approved({"rating": 1})  # Gemini aprovado sozinho não basta
    assert is_approved({"rating": 1}, accept_rating=True)
    assert not is_approved({"rating": 0}, accept_rating=True)


def test_consulta_de_busca_tira_acento_e_palavras_vazias() -> None:
    assert search_query_from_question("Qual é a capital do Peru?") == "capital peru"


def test_registros_viram_trajetorias_certas() -> None:
    rows = [
        _row("Quem foi Anita Garibaldi?", verified=True),  # escalada certa -> busca + escalar
        _row("Escreva um script Python que leia um CSV.", verified=True),  # código -> direto
        _row("Qual a capital do Peru?", rating=1),  # Gemini sem 👍: fica de fora
        _row("Como se chama meu gato?", verified=True, private=True),  # nota pessoal: fora
        _row("Quem pintou a Mona Lisa?", verified=True),  # está na suíte: fora
        _row("Quanto é 30% de 90?", verified=True),  # conta: separada para revisão
        _row(
            "Qual o maior planeta do Sistema Solar?",
            verified=True,
            provider="mnemosine",
            source="user",
            response="Júpiter é o maior planeta.",
        ),  # local com evidência
        _row(
            "Quem ganhou o Oscar de 1999?",
            verified=True,
            provider="mnemosine",
            source="user",
            response="Não sei.",
        ),  # local sem evidência: fora
        _row("quem foi anita garibaldi", verified=True),  # repetida: conta uma vez
    ]
    trajs, stats = records_to_trajectories(
        rows, _registry(), exclude_questions={"Quem pintou a Mona Lisa?"}
    )
    assert stats.nao_aprovados == 1
    assert stats.privados == 1
    assert stats.em_suite == 1
    assert stats.repetidos == 1
    assert stats.contas == ["Quanto é 30% de 90?"]
    assert stats.sem_evidencia == 1
    assert stats.escalada == 2
    assert stats.resposta_local == 1

    por_tipo = {t.question: t for t in trajs}
    assert len(trajs) == 3
    anita = next(t for q, t in por_tipo.items() if "anita" in q.lower())
    assert anita.segments[-1] == ("<escalar>fora da base</escalar>", True)
    csv = por_tipo["Escreva um script Python que leia um CSV."]
    assert csv.segments[-1] == ("<escalar>tarefa complexa</escalar>", True)
    planeta = por_tipo["Qual o maior planeta do Sistema Solar?"]
    assert planeta.kind == "search"
    assert "Júpiter" in planeta.segments[2][0]  # a observação tem a evidência
    assert planeta.segments[-1] == ("<resposta>Júpiter é o maior planeta.</resposta>", True)
    # Tudo no prompt do protocolo escalar-v1
    assert all("<escalar>" in t.segments[0][0] for t in trajs)

    # Com --aceitar-rating, o registro automático do Gemini também entra
    trajs_rating, _ = records_to_trajectories(rows, _registry(), accept_rating=True)
    assert any(t.question == "Qual a capital do Peru?" for t in trajs_rating)


def test_trajetorias_salvas_recusam_outro_protocolo(tmp_path: Path) -> None:
    trajs, _ = records_to_trajectories(
        [_row("Quem foi Anita Garibaldi?", verified=True)], _registry()
    )
    path = tmp_path / "t.jsonl"
    save_trajectories_jsonl(trajs, path, protocol=AGENT_PROTOCOL_ESCALAR)
    lidas = load_trajectories_jsonl(path, protocol=AGENT_PROTOCOL_ESCALAR)
    assert lidas == trajs
    with pytest.raises(ValueError, match="protocolo"):
        load_trajectories_jsonl(path, protocol=AGENT_PROTOCOL_V0)


def test_aprovar_resposta_local_baseada_em_nota_pessoal_fica_privada() -> None:
    """O botão 👍 gravava private=False mesmo quando a resposta usou nota pessoal."""
    local = RouteResult(
        question="Como se chama o gato?",
        answer="Bolinha",
        provider="mnemosine",
        provider_label="Mnemosine",
        steps=[
            AgentStep(
                "<tool>busca(gato)</tool>", "busca", "gato", "[gato.txt] O gato se chama Bolinha."
            )
        ],
    )
    assert uses_private_docs(local, {"gato.txt"})
    assert not uses_private_docs(local, {"outra.txt"})
    assert not uses_private_docs(local, None)
    externo = RouteResult(
        question="q", answer="a", provider="gemini", provider_label="G", context_docs=["gato.txt"]
    )
    assert uses_private_docs(externo, {"gato.txt"})
    # E o app usa essa checagem no botão de aprovar
    app = (REPO / "spaces" / "mnemosine" / "app.py").read_text(encoding="utf-8")
    assert "private=False)" not in app
    assert "uses_private_docs(res," in app


def _rodar_script(tmp_path: Path, rows: list[dict[str, object]], *extra: str) -> Path:
    log = tmp_path / "escalations.jsonl"
    log.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    out = tmp_path / "ciclo"
    spec = importlib.util.spec_from_file_location(
        "flywheel_cycle", REPO / "scripts" / "flywheel_cycle.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    argv = sys.argv
    sys.argv = [
        "flywheel_cycle.py",
        "--log",
        str(log),
        "--output-dir",
        str(out),
        "--suite",
        str(REPO / "eval" / "agente_pt.jsonl"),
        "--prompts-chat",
        str(REPO / "eval" / "prompts_pt.jsonl"),
        *extra,
    ]
    try:
        mod.main()
    finally:
        sys.argv = argv
    return out


def test_script_do_ciclo_respeita_o_minimo_e_grava_resumo(tmp_path: Path) -> None:
    rows = [_row(f"Quem foi o personagem histórico número {i}?", verified=True) for i in range(3)]
    out = _rodar_script(tmp_path, rows, "--minimo", "5")
    assert json.loads((out / "resumo.json").read_text())["trajetorias"] == 3
    assert not (out / "trajetorias.jsonl").exists()  # abaixo do mínimo, não treina

    out2 = _rodar_script(tmp_path, rows, "--minimo", "2")
    lidas = load_trajectories_jsonl(out2 / "trajetorias.jsonl", protocol=AGENT_PROTOCOL_ESCALAR)
    assert len(lidas) == 3
