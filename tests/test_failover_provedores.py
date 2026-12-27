"""Failover entre APIs: não repete ações, compartilha o contexto e não vaza segredos."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from mnemosine.agents import (
    FlywheelLogger,
    GeminiAPIProvider,
    HybridCodingCLI,
    OpenAICompatProvider,
    WorkspaceToolbox,
    redact_secrets,
)
from mnemosine.agents import router as router_mod


class _Resp:
    def __init__(self, data: dict[str, Any]) -> None:
        self._data = json.dumps(data).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> _Resp:
        return self

    def __exit__(self, *_args: object) -> bool:
        return False


def _gemini_write(path: str, content: str) -> _Resp:
    call = {"functionCall": {"name": "write_file", "args": {"path": path, "content": content}}}
    return _Resp({"candidates": [{"content": {"parts": [call]}}]})


def _groq_write(path: str, content: str) -> _Resp:
    args = json.dumps({"path": path, "content": content})
    call = {"id": "c1", "type": "function", "function": {"name": "write_file", "arguments": args}}
    msg = {"content": "", "tool_calls": [call]}
    return _Resp({"choices": [{"message": msg, "finish_reason": "tool_calls"}]})


def _texto(provedor: str, texto: str) -> _Resp:
    if provedor == "gemini":
        return _Resp({"candidates": [{"content": {"parts": [{"text": texto}]}}]})
    return _Resp({"choices": [{"message": {"content": texto}, "finish_reason": "stop"}]})


def _cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flywheel: FlywheelLogger | None = None
) -> tuple[HybridCodingCLI, Path]:
    monkeypatch.setattr(router_mod.time, "sleep", lambda _s: None)
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "a.txt").write_text("linha\n", encoding="utf-8")
    cli = HybridCodingCLI(
        toolbox=WorkspaceToolbox(root=ws),
        gemini_provider=GeminiAPIProvider(api_key="chave-falsa-gemini"),
        extra_providers={"groq": OpenAICompatProvider("groq", api_key="chave-falsa-groq")},
        provider_chain=("gemini", "groq"),
        mnemosine_loader=None,
        flywheel_logger=flywheel,
    )
    return cli, ws


def _http_429(url: str) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(url, 429, "quota", {}, None)  # type: ignore[arg-type]


def test_api_que_cai_depois_de_editar_passa_adiante_sem_repetir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli, ws = _cli(tmp_path, monkeypatch)
    chamadas: list[str] = []
    enviado_ao_groq: list[str] = []

    def fake(req: Any, timeout: float = 0.0) -> _Resp:
        if "generativelanguage" in req.full_url:
            chamadas.append("gemini")
            if chamadas.count("gemini") == 1:
                return _gemini_write("a.txt", "linha\nGEMINI\n")
            raise _http_429(req.full_url)
        chamadas.append("groq")
        enviado_ao_groq.append(json.dumps(json.loads(req.data)["messages"], ensure_ascii=False))
        return _texto("groq", "Conferi: a linha já estava lá. Pronto.")

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    aprovacoes: list[str] = []
    res = cli.ask(
        "acrescente uma linha no a.txt",
        mode="auto",
        confirm_fn=lambda p: aprovacoes.append(p.summary) or True,
    )
    assert res.provider == "groq"
    assert "429" in (res.failover or "")
    assert len(aprovacoes) == 1  # ninguém refez a edição
    assert (ws / "a.txt").read_text(encoding="utf-8") == "linha\nGEMINI\n"
    # O Groq soube o que o Gemini já tinha feito, e o resultado mostra as duas partes
    assert "write_file(a.txt) [ok]" in enviado_ao_groq[0]
    assert "Não repita" in enviado_ao_groq[0]
    assert [ev.tool_name for ev in res.tool_events] == ["write_file"]
    # O histórico do Gemini fica fechado (sem chamada de ferramenta pendurada)
    gem_hist = cli.coding_agents["gemini"].history
    assert all("functionCall" not in json.dumps(m) for m in gem_hist)
    assert gem_hist[-1]["parts"][0]["text"].startswith("Conferi")


def test_api_que_cai_depois_de_so_ler_faz_failover_normal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli, _ws = _cli(tmp_path, monkeypatch)
    gemini: list[int] = []
    enviado_ao_groq: list[str] = []

    def fake(req: Any, timeout: float = 0.0) -> _Resp:
        if "generativelanguage" in req.full_url:
            gemini.append(1)
            if len(gemini) == 1:
                call = {"functionCall": {"name": "read_file", "args": {"path": "a.txt"}}}
                return _Resp({"candidates": [{"content": {"parts": [call]}}]})
            raise _http_429(req.full_url)
        enviado_ao_groq.append(json.dumps(json.loads(req.data)["messages"], ensure_ascii=False))
        return _texto("groq", "O arquivo tem uma linha.")

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    res = cli.ask("leia o a.txt e me diga quantas linhas tem", mode="auto")
    assert res.provider == "groq"
    assert "Não repita" not in enviado_ao_groq[0]  # leitura não conta como ação feita


def test_api_com_cota_esgotada_fica_em_pausa_na_proxima_pergunta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli, _ws = _cli(tmp_path, monkeypatch)
    chamadas: list[str] = []

    def fake(req: Any, timeout: float = 0.0) -> _Resp:
        if "generativelanguage" in req.full_url:
            chamadas.append("gemini")
            raise _http_429(req.full_url)
        chamadas.append("groq")
        return _texto("groq", "ok")

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    cli.ask("explique listas em Python", mode="auto")
    gemini_na_primeira = chamadas.count("gemini")
    res = cli.ask("explique tuplas em Python", mode="auto")
    assert res.provider == "groq"
    assert chamadas.count("gemini") == gemini_na_primeira  # nem tentou o Gemini
    assert "em pausa" in (res.failover or "")

    # Passada a pausa, o Gemini volta a ser o primeiro
    for nome in list(cli._cooldown_until):
        cli._cooldown_until[nome] = 0.0
    cli.ask("explique dicionários em Python", mode="auto")
    assert chamadas.count("gemini") > gemini_na_primeira


def test_api_que_cai_antes_de_agir_ainda_faz_failover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli, _ws = _cli(tmp_path, monkeypatch)

    def fake(req: Any, timeout: float = 0.0) -> _Resp:
        if "generativelanguage" in req.full_url:
            raise _http_429(req.full_url)
        return _texto("groq", "Resposta do Groq.")

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    res = cli.ask("explique o que é um decorator em Python", mode="auto")
    assert res.provider == "groq"
    assert cli.coding_agents["gemini"].history[-1]["parts"][0]["text"] == "Resposta do Groq."


def test_proxima_pergunta_volta_ao_gemini_sabendo_o_que_o_groq_fez(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli, _ws = _cli(tmp_path, monkeypatch)
    gemini_fora = [True]
    enviado_ao_gemini: list[dict[str, Any]] = []

    def fake(req: Any, timeout: float = 0.0) -> _Resp:
        body = json.loads(req.data)
        if "generativelanguage" in req.full_url:
            if gemini_fora[0]:
                raise _http_429(req.full_url)
            enviado_ao_gemini.append(body)
            return _texto("gemini", "Testes adicionados.")
        if body["messages"][-1]["role"] == "user":
            return _groq_write("a.txt", "linha\nnova\n")
        return _texto("groq", "Linha acrescentada no a.txt.")

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    primeiro = cli.ask("acrescente uma linha no a.txt", mode="auto", confirm_fn=lambda _p: True)
    assert primeiro.provider == "groq"

    gemini_fora[0] = False
    cli._cooldown_until.clear()  # passou a pausa de 60 s da cota
    segundo = cli.ask("agora escreva um teste para essa mudança", mode="auto")
    assert segundo.provider == "gemini"
    conversa = json.dumps(enviado_ao_gemini[0]["contents"], ensure_ascii=False)
    assert "Linha acrescentada no a.txt." in conversa
    assert "Ações executadas por" in conversa and "write_file(a.txt) [ok]" in conversa


def test_modo_explicito_tambem_compartilha_o_turno(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli, _ws = _cli(tmp_path, monkeypatch)
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda req, timeout=0.0: _texto("groq", "Oi do Groq.")
    )
    cli.ask("oi", mode="groq")
    assert cli.coding_agents["gemini"].history[-1]["parts"][0]["text"] == "Oi do Groq."


def test_chave_da_openrouter_vai_para_a_openrouter(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-falsa")
    assert OpenAICompatProvider("openai").base_url == "https://openrouter.ai/api/v1"
    # Com a chave da OpenAI, continua indo para a OpenAI; OPENAI_BASE_URL vence as duas
    monkeypatch.setenv("OPENAI_API_KEY", "sk-falsa")
    assert OpenAICompatProvider("openai").base_url == "https://api.openai.com/v1"
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    assert OpenAICompatProvider("openai").base_url == "http://localhost:11434/v1"


@pytest.mark.parametrize(
    ("texto", "segredo"),
    [
        ("configure GROQ_API_KEY=gsk_abcdefghijklmnopqrstuvwx1234", "gsk_abcdef"),
        ("minha chave é AIzaSyA1234567890abcdefghijklmnopqrstuv, use ela", "AIzaSyA123"),
        ('export OPENAI_API_KEY="sk-proj-abcdefghijklmnopqrstuvwxyz"', "sk-proj"),
        ("use sk-or-v1-0123456789abcdef0123456789abcdef", "sk-or-v1"),
        ("token do bot 123456789:AAHabcdefghijklmnopqrstuvwxyz0123456", "AAHabc"),
        ("ghp_abcdefghijklmnopqrstuvwxyz0123456789 no git", "ghp_abc"),
        ("SENHA: hunter2hunter2", "hunter2"),
    ],
)
def test_segredos_saem_do_texto(texto: str, segredo: str) -> None:
    limpo = redact_secrets(texto)
    assert segredo not in limpo
    assert "[segredo removido]" in limpo


@pytest.mark.parametrize(
    "texto", ["quanto é 30% de 90?", "o MAX_TOKENS=8192 do Gemini", "chame get_token(x)"]
)
def test_texto_comum_fica_intacto(texto: str) -> None:
    assert redact_secrets(texto) == texto


def test_flywheel_nao_grava_chave_colada_no_prompt(tmp_path: Path) -> None:
    log = FlywheelLogger(tmp_path / "esc.jsonl")
    log.log_record(
        prompt="configure GEMINI_API_KEY=AIzaSyA1234567890abcdefghijklmnopqrstuv no .env",
        response="Pronto, usei a chave AIzaSyA1234567890abcdefghijklmnopqrstuv.",
        rejected="não sei",
    )
    gravado = (tmp_path / "esc.jsonl").read_text(encoding="utf-8")
    assert "AIzaSyA123" not in gravado
    assert "[segredo removido]" in gravado


def test_flywheel_guarda_motivo_limpo_e_so_aprova_o_gemini_sozinho(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = FlywheelLogger(tmp_path / "esc.jsonl")
    cli, _ws = _cli(tmp_path, monkeypatch, flywheel=log)
    gemini_fora = [True]

    def fake(req: Any, timeout: float = 0.0) -> _Resp:
        if "generativelanguage" in req.full_url:
            if gemini_fora[0]:
                raise _http_429(req.full_url)
            return _texto("gemini", "Resposta do Gemini.")
        return _texto("groq", "Resposta do Groq.")

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    res = cli.ask("explique o que é um decorator em Python", mode="auto")
    assert res.failover is not None and "429" in res.failover
    assert res.display_reason is not None and "429" in res.display_reason
    gemini_fora[0] = False
    cli._cooldown_until.clear()  # passou a pausa de 60 s da cota
    cli.ask("e um context manager?", mode="auto")

    rows = [json.loads(linha) for linha in log.path.read_text(encoding="utf-8").splitlines()]
    groq, gemini = rows
    assert groq["provider"] == "groq" and groq["rating"] == 0  # pendente até /aprovar
    assert "429" not in str(groq["escalation_reason"]) and "429" in groq["failover"]
    assert gemini["provider"] == "gemini" and gemini["rating"] == 1
    assert "failover" not in gemini


def test_registro_web_de_api_externa_e_professor(tmp_path: Path) -> None:
    from mnemosine.agents import RouteResult

    log = FlywheelLogger(tmp_path / "esc.jsonl")
    rec = log.log_route(
        RouteResult(question="q", answer="a", provider="deepseek", provider_label="DS"),
        rating=0,
    )
    assert rec is not None and rec["source"] == "teacher"  # antes virava "user"


def test_leitura_a_toa_nao_marca_pergunta_de_fato_como_codigo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = FlywheelLogger(tmp_path / "esc.jsonl")
    cli, _ws = _cli(tmp_path, monkeypatch, flywheel=log)
    respostas = iter(
        [
            _Resp({"candidates": [{"content": {"parts": [
                {"functionCall": {"name": "list_files", "args": {}}}
            ]}}]}),
            _texto("gemini", "«Ao vencedor, as batatas!»"),
        ]
    )
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=0.0: next(respostas))
    res = cli.ask("cite um trecho de machado de assis", mode="auto")
    assert res.escalation_reason != "tarefa de código/workspace"
    linha = json.loads(log.path.read_text(encoding="utf-8").splitlines()[0])
    assert linha["escalation_reason"] != "tarefa de código/workspace"


def test_limite_de_passos_no_gemini_faz_failover_para_groq_no_auto(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli, _ws = _cli(tmp_path, monkeypatch)
    # Limite baixo no teste para simular o Gemini em loop de ferramentas sem responder
    cli.coding_agents["gemini"].max_tool_rounds = 2
    groq_prompts: list[str] = []

    def fake(req: Any, timeout: float = 0.0) -> _Resp:
        if "generativelanguage" in req.full_url:
            return _Resp(
                {
                    "candidates": [
                        {
                            "content": {
                                "parts": [{"functionCall": {"name": "list_files", "args": {}}}]
                            }
                        }
                    ]
                }
            )
        body = json.loads(req.data.decode("utf-8"))
        groq_prompts.append(body["messages"][-1]["content"])
        return _texto("groq", "Concluído pelo Groq após o Gemini atingir o limite de passos.")

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    res = cli.ask("liste os arquivos do projeto", mode="auto")
    assert res.provider == "groq"
    assert "Concluído pelo Groq" in res.answer
    assert res.failover is not None and "limite de 2 passos" in res.failover
    assert groq_prompts and "list_files" in groq_prompts[0]
    # Histórico do Gemini ficou fechado (sem functionResponse solta)
    assert cli.coding_agents["gemini"].history[-1]["role"] == "model"
