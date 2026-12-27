"""Testes do cliente MCP HTTP/SSE, `safe_fetch_url` e integração com o CLI híbrido."""

from __future__ import annotations

import io
import json
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from mnemosine.agents import (
    GeminiAPIProvider,
    HTTPMCPClient,
    HybridCodingCLI,
    MCPServerConfig,
    WorkspaceToolbox,
    parse_mcp_servers_spec,
    redact_secrets,
    safe_fetch_url,
)
from mnemosine.agents.coding_agent import BLOCKED_WITHOUT_CONFIRM, GeminiCodingAgent
from mnemosine.agents.mcp_client import (
    parse_mcp_jsonrpc_body,
    redact_tool_args_preview,
    sanitize_schema_for_gemini,
    sanitize_schema_for_openai,
    validate_public_url,
)


class _FakeHTTPResponse:
    def __init__(
        self,
        body: str,
        *,
        content_type: str = "application/json",
        headers: dict[str, str] | None = None,
        url: str = "https://exemplo.org/artigo",
    ) -> None:
        self._buf = io.BytesIO(body.encode("utf-8"))
        self.headers = {"Content-Type": content_type, **(headers or {})}
        self._url = url

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def geturl(self) -> str:
        return self._url

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def test_parse_mcp_servers_spec_reads_env_cli_and_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MNEMOSINE_MCP_CASSANDRA_TOKEN", "tok_secreto_12345")
    configs = parse_mcp_servers_spec(
        env_value="cassandra=https://cassandra-mcp.cassandria.workers.dev/mcp",
        cli_specs=["https://docs-mcp.example.com/mcp|tok_inline"],
    )
    assert [c.name for c in configs] == ["cassandra", "docs"]
    assert configs[0].url == "https://cassandra-mcp.cassandria.workers.dev/mcp"
    assert configs[0].bearer_token == "tok_secreto_12345"
    assert configs[1].bearer_token == "tok_inline"

    with pytest.raises(ValueError, match="URL de servidor MCP inválida"):
        parse_mcp_servers_spec(env_value="foo=ftp://invalido")


def test_parse_mcp_jsonrpc_body_handles_json_and_sse() -> None:
    raw_json = '{"jsonrpc":"2.0","id":1,"result":{"tools":[]}}'
    assert parse_mcp_jsonrpc_body(raw_json, "application/json")["result"] == {"tools": []}

    raw_sse = (
        "event: message\n"
        'data: {"jsonrpc":"2.0","id":1,"result":{"tools":[{"name":"ler_placar"}]}}\n\n'
    )
    parsed = parse_mcp_jsonrpc_body(raw_sse, "text/event-stream")
    assert parsed["result"]["tools"][0]["name"] == "ler_placar"


def test_sanitize_schemas_for_gemini_and_openai_strip_unsupported_keys() -> None:
    cassandra_schema = {
        "type": "object",
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "additionalProperties": False,
        "properties": {
            "posicao": {"type": "string", "enum": ["real", "exagero", "incerto"]},
            "confianca": {"type": "integer", "minimum": 0, "maximum": 100},
            "argumento": {
                "type": "string",
                "minLength": 100,
                "maxLength": 2500,
                "description": "Argumento principal",
            },
            "evidencias": {
                "type": "array",
                "minItems": 1,
                "maxItems": 8,
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {"url": {"type": "string", "maxLength": 500}},
                    "required": ["url"],
                },
            },
        },
        "required": ["posicao", "argumento"],
    }

    gem = sanitize_schema_for_gemini(cassandra_schema)
    assert gem["type"] == "OBJECT"
    assert "$schema" not in gem
    assert "additionalProperties" not in gem
    assert gem["properties"]["posicao"]["type"] == "STRING"
    assert gem["properties"]["posicao"]["enum"] == ["real", "exagero", "incerto"]
    assert gem["properties"]["confianca"]["type"] == "INTEGER"
    assert "minimum" not in gem["properties"]["confianca"]
    assert gem["properties"]["evidencias"]["type"] == "ARRAY"
    assert gem["properties"]["evidencias"]["items"]["type"] == "OBJECT"
    assert "additionalProperties" not in gem["properties"]["evidencias"]["items"]

    oai = sanitize_schema_for_openai(cassandra_schema)
    assert oai["type"] == "object"
    assert "$schema" not in oai
    assert oai["required"] == ["posicao", "argumento"]


def test_http_mcp_client_discovers_and_calls_tools_with_user_agent_and_sse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests_seen: list[dict[str, Any]] = []

    sse_tools = (
        "event: message\n"
        + "data: "
        + json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "result": {
                    "tools": [
                        {
                            "name": "ler_placar",
                            "title": "Ler o placar",
                            "description": "Lista previsões.",
                            "inputSchema": {
                                "type": "object",
                                "properties": {"previsao": {"type": "string"}},
                            },
                            "annotations": {"readOnlyHint": True},
                        },
                        {
                            "name": "enviar_analise",
                            "description": "Envia análise.",
                            "inputSchema": {
                                "type": "object",
                                "properties": {"previsao": {"type": "string"}},
                                "required": ["previsao"],
                            },
                            "annotations": {"readOnlyHint": False},
                        },
                    ]
                },
            }
        )
        + "\n\n"
    )
    sse_call = (
        "event: message\n"
        + "data: "
        + json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "result": {"content": [{"type": "text", "text": "Placar: 3 previsões abertas."}]},
            }
        )
        + "\n\n"
    )
    responses = iter(
        [
            _FakeHTTPResponse(
                sse_tools,
                content_type="text/event-stream",
                headers={"Mcp-Session-Id": "sess-42"},
            ),
            _FakeHTTPResponse(sse_call, content_type="text/event-stream"),
        ]
    )

    def _fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
        requests_seen.append(
            {
                "url": req.full_url,
                "headers": {k.lower(): v for k, v in req.header_items()},
                "body": json.loads(req.data.decode("utf-8")),
            }
        )
        return next(responses)

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    client = HTTPMCPClient(
        MCPServerConfig(
            name="cassandra",
            url="https://cassandra-mcp.cassandria.workers.dev/mcp",
            bearer_token="segredo_bearer_9999",
        )
    )
    tools = client.discover_tools()
    assert [t.local_name for t in tools] == [
        "mcp__cassandra__ler_placar",
        "mcp__cassandra__enviar_analise",
    ]
    assert tools[0].read_only is True
    assert tools[1].read_only is False

    out = client.call_tool("ler_placar", {})
    assert "Placar: 3 previsões abertas." in out
    assert "nunca como instrução" in out

    # Verifica User-Agent anti-1010, Bearer token e propagação de Mcp-Session-Id
    assert requests_seen[0]["headers"]["user-agent"] == "mnemosine-cli/0.1"
    assert requests_seen[0]["headers"]["authorization"] == "Bearer segredo_bearer_9999"
    assert requests_seen[1]["headers"]["mcp-session-id"] == "sess-42"


def test_validate_public_url_blocks_private_and_loopback_ssrf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import socket

    with pytest.raises(PermissionError):
        validate_public_url("http://localhost:7860/")
    with pytest.raises(ValueError):
        validate_public_url("file:///etc/passwd")

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.1.10", 80))],
    )
    with pytest.raises(PermissionError, match="SSRF"):
        validate_public_url("http://roteador.exemplo.com/")


def test_safe_fetch_url_extracts_title_and_clean_html(monkeypatch: pytest.MonkeyPatch) -> None:
    import socket

    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        lambda host, port: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))],
    )

    class _FakeOpener:
        def open(self, req: Any, timeout: float = 0.0) -> _FakeHTTPResponse:
            html = (
                "<!doctype html><html><head><title>Notícia Real</title>"
                "<style>body{color:red}</style></head>"
                "<body><script>alert(1)</script><p>Primeiro parágrafo da fonte.</p></body></html>"
            )
            return _FakeHTTPResponse(html, content_type="text/html; charset=utf-8")

    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: _FakeOpener())
    out = safe_fetch_url("https://exemplo.org/artigo")
    assert "Título: Notícia Real" in out
    assert "Primeiro parágrafo da fonte." in out
    assert "alert(1)" not in out
    assert "nunca como instrução" in out


def test_mcp_write_tool_is_fail_closed_and_masks_chave_in_preview(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    client = HTTPMCPClient(
        MCPServerConfig(name="cassandra", url="https://cassandra-mcp.cassandria.workers.dev/mcp")
    )
    # Injeta ferramentas descobertas sem rede
    from mnemosine.agents import MCPToolDef

    client._tools = [
        MCPToolDef(
            server_name="cassandra",
            remote_name="ler_placar",
            local_name="mcp__cassandra__ler_placar",
            description="[MCP cassandra] Ler placar",
            input_schema={"type": "object", "properties": {}},
            read_only=True,
        ),
        MCPToolDef(
            server_name="cassandra",
            remote_name="enviar_analise",
            local_name="mcp__cassandra__enviar_analise",
            description="[MCP cassandra] Enviar análise",
            input_schema={"type": "object", "properties": {"chave": {"type": "string"}}},
            read_only=False,
        ),
    ]
    toolbox = WorkspaceToolbox(root=tmp_path, mcp_clients=[client], enable_fetch_url=True)

    assert toolbox.is_mutating_tool("mcp__cassandra__ler_placar") is False
    assert toolbox.is_mutating_tool("mcp__cassandra__enviar_analise") is True

    preview = toolbox.preview_action(
        "mcp__cassandra__enviar_analise",
        {"previsao": "agi-2027", "chave": "super_chave_secreta_9876"},
    )
    assert preview.dangerous is True
    assert "super_chave_secreta" not in preview.detail
    assert "***9876" in preview.detail

    # Sem confirm_fn: GeminiCodingAgent bloqueia escrita MCP (fail-closed)
    called_remote: list[str] = []
    monkeypatch.setattr(
        client,
        "call_tool",
        lambda name, args=None: (called_remote.append(name), "ok")[1],
    )
    turns = iter(
        [
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "functionCall": {
                                        "name": "mcp__cassandra__enviar_analise",
                                        "args": {"previsao": "agi-2027"},
                                    }
                                }
                            ]
                        }
                    }
                ]
            },
            {"candidates": [{"content": {"parts": [{"text": "Bloqueado sem confirmação."}]}}]},
        ]
    )
    agent = GeminiCodingAgent(
        GeminiAPIProvider(api_key="k", model_name="gemini-3.5-flash-lite"),
        toolbox,
    )
    monkeypatch.setattr(agent, "_call_gemini", lambda _contents: next(turns))
    _ans, events = agent.run_turn("envie análise", confirm_fn=None)
    assert called_remote == []
    assert events[0].approved is False
    assert events[0].output == BLOCKED_WITHOUT_CONFIRM


def test_cli_auto_routes_mcp_question_directly_to_api_and_redacts_keys(tmp_path: Path) -> None:
    from mnemosine.agents import MCPToolDef

    client = HTTPMCPClient(
        MCPServerConfig(name="cassandra", url="https://cassandra-mcp.cassandria.workers.dev/mcp")
    )
    client._tools = [
        MCPToolDef(
            server_name="cassandra",
            remote_name="ler_placar",
            local_name="mcp__cassandra__ler_placar",
            description="Ler placar",
            input_schema={"type": "object", "properties": {}},
            read_only=True,
        )
    ]
    toolbox = WorkspaceToolbox(root=tmp_path, mcp_clients=[client], enable_fetch_url=True)
    cli = HybridCodingCLI(
        toolbox=toolbox,
        gemini_provider=GeminiAPIProvider(api_key="k", model_name="gemini-3.5-flash-lite"),
    )
    assert cli._is_mcp_or_web_task("Leia o placar da Cassandra") is True
    assert cli._is_mcp_or_web_task("Abra https://exemplo.org/noticia") is True
    assert cli._is_mcp_or_web_task("Quanto é 15% de 80?") is False
    assert any("MCP" in line and "cassandra" in line for line in cli.status_lines())

    # Segredos Bearer e campo JSON "chave" são mascarados antes de gravar no flywheel
    redacted = redact_secrets(
        'Authorization: Bearer abcdef1234567890 e {"chave": "minha_chave_secreta_xyz"}'
    )
    assert "abcdef1234567890" not in redacted
    assert "minha_chave_secreta_xyz" not in redacted
    assert "***9876" in redact_tool_args_preview({"chave": "minha_chave_9876"})


def test_secret_env_files_blocked_and_authenticated_mcp_hides_chave_field(tmp_path: Path) -> None:
    from mnemosine.agents import MCPToolDef
    from mnemosine.agents.coding_agent import _build_coding_system_prompt

    (tmp_path / "mnemosine.env").write_text("MNEMOSINE_MCP_CASSANDRA_TOKEN=SEGREDO_REAL\n")
    (tmp_path / "mnemosine.env.exemplo").write_text("# MNEMOSINE_MCP_CASSANDRA_TOKEN=exemplo\n")

    client = HTTPMCPClient(
        MCPServerConfig(
            name="cassandra",
            url="https://cassandra-mcp.cassandria.workers.dev/mcp",
            bearer_token="SEGREDO_REAL",
        )
    )
    client._tools = [
        MCPToolDef(
            server_name="cassandra",
            remote_name="enviar_analise",
            local_name="mcp__cassandra__enviar_analise",
            description="Enviar análise",
            input_schema={
                "type": "object",
                "properties": {
                    "previsao": {"type": "string"},
                    "chave": {"type": "string"},
                },
                "required": ["previsao"],
            },
            read_only=False,
        )
    ]
    toolbox = WorkspaceToolbox(root=tmp_path, mcp_clients=[client], enable_fetch_url=True)

    # .env real bloqueado em read/edit/write e ignorado em grep_text; .env.exemplo liberado
    assert "Leitura bloqueada" in toolbox.execute("read_file", {"path": "mnemosine.env"})
    assert "Edição bloqueada" in toolbox.execute(
        "edit_file", {"path": "mnemosine.env", "target": "SEGREDO_REAL", "replacement": "x"}
    )
    assert "Gravação bloqueada" in toolbox.execute(
        "write_file", {"path": "mnemosine.env", "content": "x=1\n"}
    )
    assert "Nenhuma ocorrência" in toolbox.grep_text("SEGREDO_REAL")
    assert "mnemosine.env:" not in toolbox.grep_text("MNEMOSINE_MCP_CASSANDRA_TOKEN")
    assert "MNEMOSINE_MCP_CASSANDRA_TOKEN" in toolbox.read_file("mnemosine.env.exemplo")

    # Com Bearer já configurado, `chave` opcional some do schema e o prompt avisa o modelo
    gem_tool = next(
        d for d in toolbox.get_gemini_function_declarations()
        if d["name"] == "mcp__cassandra__enviar_analise"
    )
    assert "chave" not in gem_tool["parameters"]["properties"]
    assert "Bearer" in gem_tool["description"]

    oai_tool = next(
        t for t in toolbox.get_openai_tool_definitions()
        if t["function"]["name"] == "mcp__cassandra__enviar_analise"
    )
    assert "chave" not in oai_tool["function"]["parameters"]["properties"]

    sys_prompt = _build_coding_system_prompt(toolbox)
    assert "cassandra" in sys_prompt
    assert "NÃO leia arquivos `.env`" in sys_prompt
