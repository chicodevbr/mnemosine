"""Notas pessoais não saem para APIs externas, e pedidos sobre elas ficam no modelo local."""

from __future__ import annotations

import io
import json
import urllib.request
from typing import Any

import pytest

from mnemosine.agents import (
    AgentResult,
    GeminiAPIProvider,
    HybridRouter,
    drop_private_snippets,
    private_notes_to_apis_allowed,
)
from mnemosine.agents.router import is_kb_grounded

NOTA_ANA = (
    "reuniao_ana.txt",
    "Reunião com a Ana em 20/12: decidimos lançar o site em janeiro e revisar o orçamento.",
)
NOTA_GEO = ("brasil_geografia.txt", "A capital do Brasil é Brasília, no Distrito Federal.")
NOTA_LIVRO = (
    "literatura_brasil.txt",
    "Dom Casmurro é um romance escrito por Machado de Assis e publicado em 1899, no "
    "final do século XIX. A obra narra a história de Bentinho e Capitu.",
)
PRIVADAS = {"reuniao_ana.txt"}


class _Local:
    name = "mnemosine"
    label = "Mnemosine 332M (local)"

    def __init__(self, answer: str = "Lançar o site em janeiro.") -> None:
        self.answer = answer
        self.calls: list[str] = []

    def ask(self, question: str) -> AgentResult:
        self.calls.append(question)
        return AgentResult(question, self.answer, [], "")


class _Api:
    name = "gemini"
    model_name = "gemini-3.5-flash-lite"
    label = "gemini-3.5-flash-lite (API Google)"
    is_configured = True

    def __init__(self) -> None:
        self.calls: list[tuple[str, list[tuple[str, str]] | None]] = []

    def ask(self, question: str, context_snippets: list[tuple[str, str]] | None = None) -> str:
        self.calls.append((question, context_snippets))
        return "Resposta da API"


def _router(api: Any, notas: list[tuple[str, str]], **kw: Any) -> tuple[HybridRouter, _Local]:
    local = _Local()
    router = HybridRouter(
        mnemosine=local,  # type: ignore[arg-type]
        gemini=api,
        retriever_fn=lambda _q: list(notas),
        provider_chain=("gemini",),
        **kw,
    )
    return router, local


@pytest.mark.parametrize(
    "pergunta",
    [
        "Resuma a reunião com a Ana",
        "Me dê um resumo da reunião com a Ana",
        "Cite um trecho da reunião com a Ana",
    ],
)
def test_resumir_ou_citar_nota_pessoal_casa_com_a_nota(pergunta: str) -> None:
    assert is_kb_grounded(pergunta, [NOTA_ANA], private_docs=PRIVADAS)


def test_cite_sem_objeto_de_citacao_e_nomear() -> None:
    assert is_kb_grounded("Cite a capital do Brasil", [NOTA_GEO])


@pytest.mark.parametrize(
    "pergunta",
    ["Escreva um poema sobre a reunião com a Ana", "Traduza a reunião com a Ana"],
)
def test_produzir_texto_novo_a_partir_da_nota_pessoal_continua_escalando(pergunta: str) -> None:
    assert not is_kb_grounded(pergunta, [NOTA_ANA], private_docs=PRIVADAS)


def test_resumo_de_nota_da_base_geral_continua_escalando() -> None:
    # A ficha geral só cita a obra; resumir Dom Casmurro é com a API
    assert not is_kb_grounded("Resuma Dom Casmurro", [NOTA_LIVRO], private_docs=PRIVADAS)


def test_resumo_da_reuniao_fica_no_local_sem_chamar_a_api() -> None:
    api = _Api()
    router, local = _router(api, [NOTA_ANA])
    res = router.route("Resuma a reunião com a Ana", private_docs=PRIVADAS)
    assert res.provider == "mnemosine"
    assert res.escalated is False
    assert local.calls == ["Resuma a reunião com a Ana"]
    assert api.calls == []


def test_escalada_no_auto_nao_leva_nota_pessoal_para_a_api() -> None:
    api = _Api()
    router, _ = _router(api, [NOTA_ANA, NOTA_GEO], share_private_notes=False)
    res = router.route("Escreva um poema sobre a reunião com a Ana", private_docs=PRIVADAS)
    assert res.provider == "gemini"
    assert len(api.calls) == 1
    _, ctx = api.calls[0]
    assert ctx == [NOTA_GEO]  # a nota geral vai; a pessoal fica
    assert res.context_docs == ["brasil_geografia.txt"]


def test_modo_explicito_da_api_tambem_nao_leva_nota_pessoal() -> None:
    api = _Api()
    router, _ = _router(api, [NOTA_ANA], share_private_notes=False)
    router.route("O que decidimos na reunião com a Ana?", mode="gemini", private_docs=PRIVADAS)
    assert api.calls[0][1] == []


def test_opt_in_leva_a_nota_pessoal() -> None:
    api = _Api()
    router, _ = _router(api, [NOTA_ANA], share_private_notes=True)
    router.route("Escreva um poema sobre a reunião com a Ana", private_docs=PRIVADAS)
    assert api.calls[0][1] == [NOTA_ANA]


def test_opt_in_vem_do_ambiente(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MNEMOSINE_NOTAS_PESSOAIS_NAS_APIS", raising=False)
    assert private_notes_to_apis_allowed() is False
    assert HybridRouter(mnemosine=_Local()).share_private_notes is False  # type: ignore[arg-type]
    monkeypatch.setenv("MNEMOSINE_NOTAS_PESSOAIS_NAS_APIS", "1")
    assert private_notes_to_apis_allowed() is True
    assert HybridRouter(mnemosine=_Local()).share_private_notes is True  # type: ignore[arg-type]


def test_busca_de_notas_das_apis_tira_as_pessoais() -> None:
    assert drop_private_snippets([NOTA_ANA, NOTA_GEO], PRIVADAS) == [NOTA_GEO]
    assert drop_private_snippets([NOTA_ANA], None) == [NOTA_ANA]


def test_texto_da_nota_pessoal_nao_chega_na_requisicao_http(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ponta a ponta com o provedor Gemini real: confere o corpo que sairia pela rede."""
    enviados: list[str] = []

    class _Resp(io.BytesIO):
        def __enter__(self) -> _Resp:
            return self

        def __exit__(self, *_a: object) -> bool:
            return False

    def fake_urlopen(req: Any, timeout: float = 0.0) -> _Resp:
        enviados.append(req.data.decode("utf-8"))
        payload = {"candidates": [{"content": {"parts": [{"text": "Um poema."}]}}]}
        return _Resp(json.dumps(payload).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.delenv("MNEMOSINE_NOTAS_PESSOAIS_NAS_APIS", raising=False)
    gemini = GeminiAPIProvider(api_key="CHAVE_DE_TESTE", model_name="gemini-3.5-flash-lite")
    router, _ = _router(gemini, [NOTA_ANA, NOTA_GEO])

    res = router.route("Escreva um poema sobre a reunião com a Ana", private_docs=PRIVADAS)
    assert res.provider == "gemini"
    assert len(enviados) == 1
    corpo = json.dumps(json.loads(enviados[0]), ensure_ascii=False)
    assert "orçamento" not in corpo and "reuniao_ana.txt" not in corpo
    assert "Distrito Federal" in corpo
