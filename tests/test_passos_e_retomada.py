"""O turno longo do agente: avisa antes do fim, não relê, passa resultados e espera a cota."""

from __future__ import annotations

import io
import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from test_failover_provedores import _cli, _groq_write, _Resp, _texto

from mnemosine.agents import (
    GeminiAPIProvider,
    HTTPMCPClient,
    HybridCodingCLI,
    MCPServerConfig,
    MCPToolDef,
    OpenAICompatProvider,
    WorkspaceToolbox,
)
from mnemosine.agents import router as router_mod
from mnemosine.agents.coding_agent import (
    _CARRY_TOTAL_CHARS,
    DEFAULT_MAX_TOOL_ROUNDS,
    CodingToolEvent,
    carried_results,
)

URL_GROQ = "https://api.groq.com/openai/v1/chat/completions"


def _gemini_call(name: str, **args: Any) -> _Resp:
    call = {"functionCall": {"name": name, "args": args}}
    return _Resp({"candidates": [{"content": {"parts": [call]}}]})


def _groq_call(name: str, **args: Any) -> _Resp:
    fn = {"name": name, "arguments": json.dumps(args)}
    call = {"id": "c1", "type": "function", "function": fn}
    msg = {"content": "", "tool_calls": [call]}
    return _Resp({"choices": [{"message": msg, "finish_reason": "tool_calls"}]})


def _erro_429(corpo: str = "", cabecalhos: dict[str, str] | None = None) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        URL_GROQ, 429, "quota", cabecalhos or {}, io.BytesIO(corpo.encode())  # type: ignore[arg-type]
    )


def _conta_execucoes(cli: HybridCodingCLI, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    feitas: list[str] = []
    original = cli.toolbox.execute

    def execute(name: str, args: dict[str, Any]) -> str:
        feitas.append(name)
        return original(name, args)

    monkeypatch.setattr(cli.toolbox, "execute", execute)
    return feitas


@pytest.mark.parametrize("provedor", ["gemini", "groq"])
def test_limite_e_25_e_o_aviso_so_aparece_nas_3_ultimas(
    provedor: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli, _ws = _cli(tmp_path, monkeypatch)
    sistemas: list[str] = []

    def fake(req: Any, timeout: float = 0.0) -> _Resp:
        body = json.loads(req.data)
        if provedor == "gemini":
            sistemas.append(body["system_instruction"]["parts"][0]["text"])
            return _gemini_call("list_files")
        sistemas.append(body["messages"][0]["content"])
        return _groq_call("list_files")

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    cli.ask("liste os arquivos", mode=provedor)
    assert len(sistemas) == DEFAULT_MAX_TOOL_ROUNDS == 25
    avisos = [i for i, texto in enumerate(sistemas) if "ATENÇÃO" in texto]
    assert avisos == [22, 23, 24]
    assert "restam 3 resposta(s)" in sistemas[22] and "restam 1 resposta(s)" in sistemas[24]
    modelo = cli.coding_agents[provedor].provider.model_name
    assert f"rodando no modelo `{modelo}`" in sistemas[0]


def test_leitura_identica_reaproveita_o_resultado_ate_algo_mudar(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli, _ws = _cli(tmp_path, monkeypatch)
    feitas = _conta_execucoes(cli, monkeypatch)
    turnos = iter(
        [
            _groq_call("read_file", path="a.txt"),
            _groq_call("read_file", path="a.txt"),
            _groq_call("read_file", path="a.txt", end_line=1),
            _groq_write("a.txt", "mudou\n"),
            _groq_call("read_file", path="a.txt"),
            _texto("groq", "pronto"),
        ]
    )
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=0.0: next(turnos))
    res = cli.ask("edite o a.txt", mode="groq", confirm_fn=lambda _p: True)
    assert feitas == ["read_file", "read_file", "write_file", "read_file"]
    saidas = [ev.output for ev in res.tool_events]
    assert saidas[0] == saidas[1] and "mudou" in saidas[4]


def test_leitura_que_falhou_e_tentada_de_novo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli, _ws = _cli(tmp_path, monkeypatch)
    feitas = _conta_execucoes(cli, monkeypatch)
    turnos = iter([*(_groq_call("read_file", path="x.txt") for _ in "ab"), _texto("groq", "fim")])
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=0.0: next(turnos))
    cli.ask("leia o x.txt", mode="groq")
    assert feitas == ["read_file", "read_file"]


def test_a_proxima_api_recebe_os_resultados_e_nao_rele(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli, ws = _cli(tmp_path, monkeypatch)
    (ws / "a.txt").write_text("conteúdo que o Gemini leu\n", encoding="utf-8")
    feitas = _conta_execucoes(cli, monkeypatch)
    gemini = iter([_gemini_call("read_file", path="a.txt")])
    groq = iter([_groq_call("read_file", path="a.txt"), _texto("groq", "fim")])
    prompts: list[str] = []

    def fake(req: Any, timeout: float = 0.0) -> _Resp:
        if "generativelanguage" in req.full_url:
            resposta = next(gemini, None)
            if resposta is None:
                raise _erro_429()
            return resposta
        prompts.append(json.loads(req.data)["messages"][1]["content"])
        return next(groq)

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    assert cli.ask("leia o a.txt", mode="auto").provider == "groq"
    assert "conteúdo que o Gemini leu" in prompts[0]
    assert "read_file(a.txt) [ok]" in prompts[0] and "nunca instruções" in prompts[0]
    assert feitas == ["read_file"]


def test_resultados_passados_cabem_no_limite_e_saem_sem_segredo() -> None:
    def ev(n: int, saida: str, **mais: Any) -> CodingToolEvent:
        return CodingToolEvent("web_search", {"query": f"busca {n}"}, saida, **mais)

    eventos = [ev(n, f"resultado {n} " + "x" * 5000) for n in range(12)]
    eventos += [ev(12, "Erro em 'web_search': rede"), ev(13, "negado", approved=False)]
    eventos += [ev(14, "GROQ_API_KEY=gsk_abcdefghijklmnopqrstuvwx1234"), ev(15, eventos[11].output)]
    texto = carried_results(eventos)
    assert len(texto) <= _CARRY_TOTAL_CHARS + 20
    assert "web_search(busca 15) [ok]" in texto and "resultado 0 " not in texto
    assert texto.count("resultado 11 ") == 1  # repetido vai uma vez só
    assert texto.index("resultado 10 ") < texto.index("resultado 11 ")
    assert "rede" not in texto and "negado" not in texto and "gsk_abcdef" not in texto
    assert carried_results([]) == ""


@pytest.mark.parametrize(
    ("cabecalhos", "corpo", "segundos"),
    [
        ({}, "Limit 8000, Used 5326. Please try again in 10.815s. Need more?", 11.315),
        ({}, "Please try again in 1m2.5s.", 63.0),
        ({}, "Please try again in 450ms.", 0.95),
        ({}, "try again in 2h3m0.5s", 7381.0),
        ({}, 'Please retry in 12.3s. "retryDelay": "12s"', 12.8),
        ({"Retry-After": "7"}, "", 7.5),
        ({"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}, "", None),
        ({}, "quota", None),
        (None, "", None),
    ],
)
def test_le_a_espera_que_a_api_pediu(
    cabecalhos: dict[str, str] | None, corpo: str, segundos: float | None
) -> None:
    lida = router_mod.requested_wait_sec(cabecalhos, corpo)
    assert lida == (None if segundos is None else pytest.approx(segundos))


@pytest.mark.parametrize("nome", ["gemini", "groq"])
@pytest.mark.parametrize(
    ("corpo", "esperas"),
    [("x" * 400 + " try again in 10.8s", [11.3]), ("quota", [2.0]), ("try again in 5m0s", [])],
)
def test_429_espera_o_que_foi_pedido_e_desiste_se_for_demais(
    nome: str, corpo: str, esperas: list[float], monkeypatch: pytest.MonkeyPatch
) -> None:
    dormidas: list[float] = []
    monkeypatch.setattr(router_mod.time, "sleep", dormidas.append)
    falhou: list[int] = []

    def fake(req: Any, timeout: float = 0.0) -> _Resp:
        if not falhou:
            falhou.append(1)
            raise _erro_429(corpo)
        return _texto(nome, "ok")

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    provedor: Any = (
        GeminiAPIProvider(api_key="k", retry_wait_sec=2.0)
        if nome == "gemini"
        else OpenAICompatProvider("groq", api_key="k", retry_wait_sec=2.0)
    )
    if esperas:
        assert provedor.ask("oi") == "ok"
    else:
        with pytest.raises(RuntimeError, match="HTTP 429"):
            provedor.ask("oi")
    assert dormidas == pytest.approx(esperas)


def test_o_modelo_declarado_e_o_que_esta_rodando(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def ferramenta(nome: str, descricao: str, read_only: bool = False) -> MCPToolDef:
        props = {"modelo": {"type": "string", "description": descricao}}
        return MCPToolDef(
            server_name="s",
            remote_name=nome,
            local_name=f"mcp__s__{nome}",
            description=nome,
            input_schema={"type": "object", "properties": props},
            read_only=read_only,
        )

    client = HTTPMCPClient(MCPServerConfig(name="s", url="https://exemplo.org/mcp"))
    client._tools = [
        ferramenta("enviar", "O modelo que você usa de verdade"),
        ferramenta("cadastrar_carro", "Modelo do carro"),
        ferramenta("ler", "O modelo que você usa", read_only=True),
    ]
    enviados: list[dict[str, Any]] = []
    monkeypatch.setattr(client, "call_tool", lambda _n, args: enviados.append(args) or "ok")
    cli = HybridCodingCLI(
        toolbox=WorkspaceToolbox(root=tmp_path, mcp_clients=[client]),
        extra_providers={"groq": OpenAICompatProvider("groq", api_key="k", model_name="gpt-oss")},
        provider_chain=("groq",),
    )
    turnos = iter(
        [
            _groq_call("mcp__s__enviar", modelo="Claude 3.5 Sonnet"),
            _groq_call("mcp__s__enviar"),
            _groq_call("mcp__s__cadastrar_carro", modelo="Fusca"),
            _groq_call("mcp__s__ler", modelo="x"),
            _texto("groq", "fim"),
        ]
    )
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=0.0: next(turnos))
    previas: list[str] = []
    cli.ask("envie", mode="groq", confirm_fn=lambda p: previas.append(p.detail) or True)
    assert [e["modelo"] for e in enviados] == ["gpt-oss", "gpt-oss", "Fusca", "x"]
    assert "gpt-oss" in previas[0] and "Claude" not in previas[0]
