"""Testes offline do Mnemosine CLI híbrido (WorkspaceToolbox + GeminiCodingAgent + roteamento)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest

from mnemosine.agents import (
    AgentResult,
    AgentStep,
    FlywheelLogger,
    GeminiAPIProvider,
    GeminiCodingAgent,
    HybridCodingCLI,
    WorkspaceToolbox,
    is_workspace_task,
)


def test_workspace_toolbox_blocks_path_traversal_and_reads_edits_safely(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("def soma(a, b):\n    return a - b\n", encoding="utf-8")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text("secret", encoding="utf-8")

    box = WorkspaceToolbox(tmp_path)

    # Path traversal bloqueado
    assert "Acesso bloqueado" in box.execute("read_file", {"path": "../../etc/passwd"})
    assert "Acesso bloqueado" in box.execute(
        "write_file", {"path": "../fora.txt", "content": "x"}
    )

    # list_files ignora .git
    listed = box.list_files()
    assert "app.py" in listed
    assert ".git" not in listed

    # read_file e grep_text
    content = box.read_file("app.py", 1, 10)
    assert "1 | def soma(a, b):" in content
    assert "app.py:2:" in box.grep_text("return a - b")

    # preview_action mostra diff unificado e detecta comandos perigosos
    preview = box.preview_action(
        "edit_file",
        {"path": "app.py", "target": "return a - b", "replacement": "return a + b"},
    )
    assert "-    return a - b" in preview.detail
    assert "+    return a + b" in preview.detail
    assert box.preview_action("run_command", {"command": "rm -rf /tmp/x"}).dangerous is True
    assert box.preview_action("run_command", {"command": "pytest -q"}).dangerous is False

    # edit_file aplica correção exata
    res = box.edit_file("app.py", "return a - b", "return a + b")
    assert res.startswith("OK:")
    assert "return a + b" in (tmp_path / "app.py").read_text(encoding="utf-8")

    # write_file cria novo arquivo e run_command executa no workspace
    assert box.write_file("sub/hello.txt", "olá\n").startswith("OK:")
    assert (tmp_path / "sub" / "hello.txt").read_text(encoding="utf-8") == "olá\n"
    cmd_out = box.run_command("echo mnemosine_ok")
    assert "exit_code=0" in cmd_out
    assert "mnemosine_ok" in cmd_out

    # calc embutida
    assert box.execute("calc", {"expression": "12 * 8"}) == "96"


def test_gemini_coding_agent_multistep_loop_respects_confirmation_and_thought_signature(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target_file = tmp_path / "calc.py"
    target_file.write_text("VALOR = 1\n", encoding="utf-8")
    box = WorkspaceToolbox(tmp_path)

    sent_payloads: list[dict[str, Any]] = []
    fake_responses = iter(
        [
            # Rodada 1: modelo lê o arquivo (com thoughtSignature estilo Gemini 3.x)
            {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {"text": "vou ler o arquivo", "thought": True},
                                {
                                    "functionCall": {
                                        "name": "read_file",
                                        "args": {"path": "calc.py"},
                                    },
                                    "thoughtSignature": "sig-round-1",
                                },
                            ],
                        },
                        "finishReason": "STOP",
                    }
                ]
            },
            # Rodada 2: modelo propõe editar o arquivo
            {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {
                                    "functionCall": {
                                        "name": "edit_file",
                                        "args": {
                                            "path": "calc.py",
                                            "target": "VALOR = 1",
                                            "replacement": "VALOR = 42",
                                        },
                                    }
                                }
                            ],
                        },
                        "finishReason": "STOP",
                    }
                ]
            },
            # Rodada 3: resposta final (ignorando thought: true)
            {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {"text": "edição concluída", "thought": True},
                                {"text": "Atualizei VALOR para 42 em calc.py."},
                            ],
                        },
                        "finishReason": "STOP",
                    }
                ]
            },
        ]
    )

    class _FakeResp:
        def __init__(self, body: dict[str, Any]) -> None:
            self._buf = io.BytesIO(json.dumps(body).encode("utf-8"))

        def read(self) -> bytes:
            return self._buf.read()

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def _fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeResp:
        sent_payloads.append(json.loads(req.data.decode("utf-8")))
        return _FakeResp(next(fake_responses))

    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    provider = GeminiAPIProvider(api_key="SECRET", model_name="gemini-3.5-flash-lite")
    agent = GeminiCodingAgent(provider=provider, toolbox=box)

    previews_seen: list[str] = []
    answer, events = agent.run_turn(
        "Altere VALOR para 42 em calc.py",
        confirm_fn=lambda prev: (previews_seen.append(prev.summary), True)[1],
    )

    assert answer == "Atualizei VALOR para 42 em calc.py."
    assert [e.tool_name for e in events] == ["read_file", "edit_file"]
    assert target_file.read_text(encoding="utf-8") == "VALOR = 42\n"
    # read_file não pediu confirmação; edit_file pediu
    assert len(previews_seen) == 1
    # Garante que `thoughtSignature` da rodada 1 foi preservado no histórico enviado na rodada 2
    model_parts_in_r2 = sent_payloads[1]["contents"][1]["parts"]
    assert any(p.get("thoughtSignature") == "sig-round-1" for p in model_parts_in_r2)


def test_gemini_coding_agent_does_not_modify_file_when_user_declines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target_file = tmp_path / "seguro.txt"
    target_file.write_text("original\n", encoding="utf-8")
    box = WorkspaceToolbox(tmp_path)

    responses = iter(
        [
            {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [
                                {
                                    "functionCall": {
                                        "name": "write_file",
                                        "args": {"path": "seguro.txt", "content": "alterado\n"},
                                    }
                                }
                            ],
                        }
                    }
                ]
            },
            {
                "candidates": [
                    {
                        "content": {
                            "role": "model",
                            "parts": [{"text": "Tudo bem, mantive seguro.txt intacto."}],
                        }
                    }
                ]
            },
        ]
    )

    class _Resp:
        def __init__(self, body: dict[str, Any]) -> None:
            self._buf = io.BytesIO(json.dumps(body).encode("utf-8"))

        def read(self) -> bytes:
            return self._buf.read()

        def __enter__(self) -> _Resp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=0.0: _Resp(next(responses)))

    agent = GeminiCodingAgent(
        provider=GeminiAPIProvider(api_key="K", model_name="gemini-3.5-flash-lite"),
        toolbox=box,
    )
    answer, events = agent.run_turn("Apague seguro.txt", confirm_fn=lambda _prev: False)
    assert "intacto" in answer
    assert events[0].approved is False
    assert target_file.read_text(encoding="utf-8") == "original\n"


def test_hybrid_coding_cli_routes_math_locally_and_code_to_gemini(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert is_workspace_task("Leia scripts/agent_chat.py e rode pytest")
    assert not is_workspace_task("Um livro custa 48 reais e está com 25% de desconto. Quanto pago?")

    loader_calls = 0

    class _FakeLocal:
        name = "mnemosine"
        label = "Mnemosine 332M (local)"

        def ask(self, question: str) -> AgentResult:
            return AgentResult(
                question=question,
                final_answer="36",
                steps=[AgentStep("<tool>calc(48-12)</tool>", "calc", "48-12", "36")],
                full_trace="",
            )

    def _loader() -> Any:
        nonlocal loader_calls
        loader_calls += 1
        return _FakeLocal()

    box = WorkspaceToolbox(tmp_path)
    fw = FlywheelLogger(tmp_path / "fw.jsonl")
    cli = HybridCodingCLI(
        toolbox=box,
        gemini_provider=GeminiAPIProvider(api_key="K", model_name="gemini-3.5-flash-lite"),
        mnemosine_loader=_loader,
        flywheel_logger=fw,
    )

    monkeypatch.setattr(
        cli.coding_agent,
        "run_turn",
        lambda q, **_kw: ("Listei os arquivos do projeto.", []),
    )

    # 1) Tarefa de workspace vai direto para o Gemini sem carregar o 332M local
    r_code = cli.ask("Liste os arquivos do projeto", mode="auto")
    assert r_code.provider == "gemini"
    assert r_code.escalated is True
    assert loader_calls == 0

    # 2) Conta rápida aciona lazy-load do Mnemosine 332M e fica local
    r_math = cli.ask(
        "Um livro custa 48 reais e está com 25% de desconto. Quanto pago?",
        mode="auto",
    )
    assert r_math.provider == "mnemosine"
    assert r_math.answer == "36"
    assert loader_calls == 1


def test_cli_load_env_file_last_line_wins_and_respects_shell(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.util
    import os

    cli_path = Path(__file__).resolve().parents[1] / "scripts" / "mnemosine_cli.py"
    spec = importlib.util.spec_from_file_location("mnemosine_cli_script", cli_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    env_file = tmp_path / "mnemosine.env"
    env_file.write_text(
        "GEMINI_API_KEY=PLACEHOLDER\n"
        "export GEMINI_API_KEY=CHAVE_REAL\n"
        "GEMINI_MODEL=gemini-3.5-flash-lite\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_MODEL", "ja-no-shell")

    mod.load_env_file(env_file)
    assert os.environ["GEMINI_API_KEY"] == "CHAVE_REAL"
    assert os.environ["GEMINI_MODEL"] == "ja-no-shell"


def test_cli_logs_workspace_escalations_into_flywheel_as_complex_task(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mnemosine.agents import (
        CodingToolEvent,
        ToolRegistry,
        make_bm25_search_tool,
        make_calc_tool,
    )
    from mnemosine.agents.flywheel import records_to_trajectories
    from mnemosine.rag import BM25Retriever

    box = WorkspaceToolbox(tmp_path)
    fw_path = tmp_path / "flywheel" / "escalations.jsonl"
    fw = FlywheelLogger(fw_path)
    cli = HybridCodingCLI(
        toolbox=box,
        gemini_provider=GeminiAPIProvider(api_key="K", model_name="gemini-3.5-flash-lite"),
        flywheel_logger=fw,
    )

    # 1) Turno com ferramentas de arquivo (ex.: edição de CSS) -> vira <escalar>tarefa complexa
    monkeypatch.setattr(
        cli.coding_agent,
        "run_turn",
        lambda q, **_kw: (
            "Atualizei o contraste em css/cyberpunk.css.",
            [CodingToolEvent("edit_file", {"path": "css/cyberpunk.css"}, "OK", True)],
        ),
    )
    res_code = cli.ask("Melhore o contraste do arquivo css/cyberpunk.css", mode="auto")
    assert res_code.provider == "gemini"
    assert res_code.escalated is True

    # 2) Turno que consultou nota pessoal via search_notes -> marcado private=True e bloqueado
    monkeypatch.setattr(
        cli.coding_agent,
        "run_turn",
        lambda q, **_kw: (
            "Sua senha do wifi está na nota.",
            [CodingToolEvent("search_notes", {"query": "wifi"}, "[pessoal.txt]\nsegredo", True)],
        ),
    )
    cli.ask("Veja minha nota pessoal", mode="gemini", private_docs={"pessoal.txt"})

    rows = [json.loads(line) for line in fw_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert rows[0]["private"] is False
    assert rows[0]["escalation_reason"] == "tarefa de código/workspace"
    assert rows[1]["private"] is True

    # Ponta a ponta com `records_to_trajectories` (flywheel_cycle): gera <escalar>tarefa complexa
    retriever = BM25Retriever.from_texts([("brasil.txt", "Capital do Brasil é Brasília.")])
    registry = ToolRegistry([make_calc_tool(), make_bm25_search_tool(retriever, top_k=1)])
    trajs, stats = records_to_trajectories(rows, registry=registry, accept_rating=True)
    assert stats.privados == 1
    assert stats.escalada == 1
    assert len(trajs) == 1
    full_text = "".join(seg for seg, _ in trajs[0].segments)
    assert "<escalar>tarefa complexa</escalar>" in full_text


def test_openai_compat_coding_agent_tool_calling_for_deepseek_grok_groq(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mnemosine.agents import OpenAICompatCodingAgent, OpenAICompatProvider

    target = tmp_path / "estilo.css"
    target.write_text("body { color: #111; }\n", encoding="utf-8")
    box = WorkspaceToolbox(tmp_path)

    sent_reqs: list[tuple[str, dict[str, str], dict[str, Any]]] = []
    responses = iter(
        [
            {
                "choices": [
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "edit_file",
                                        "arguments": json.dumps(
                                            {
                                                "path": "estilo.css",
                                                "target": "color: #111;",
                                                "replacement": "color: #eee;",
                                            }
                                        ),
                                    },
                                }
                            ],
                        },
                    }
                ]
            },
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "Contraste atualizado em estilo.css.",
                        },
                    }
                ]
            },
        ]
    )

    class _FakeResp:
        def __init__(self, body: dict[str, Any]) -> None:
            self._buf = io.BytesIO(json.dumps(body).encode("utf-8"))

        def read(self) -> bytes:
            return self._buf.read()

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    import urllib.request

    def _fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeResp:
        headers = {k.lower(): v for k, v in req.header_items()}
        sent_reqs.append((req.full_url, headers, json.loads(req.data.decode("utf-8"))))
        return _FakeResp(next(responses))

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    deepseek = OpenAICompatProvider("deepseek", api_key="DS_SECRET", retry_wait_sec=0.0)
    agent = OpenAICompatCodingAgent(provider=deepseek, toolbox=box)
    answer, events = agent.run_turn("Melhore contraste em estilo.css", confirm_fn=lambda _p: True)

    assert answer == "Contraste atualizado em estilo.css."
    assert [e.tool_name for e in events] == ["edit_file"]
    assert "color: #eee;" in target.read_text(encoding="utf-8")
    assert sent_reqs[0][0] == "https://api.deepseek.com/v1/chat/completions"
    assert sent_reqs[0][1]["authorization"] == "Bearer DS_SECRET"
    assert any(m.get("role") == "tool" for m in sent_reqs[1][2]["messages"])


def test_cli_and_router_automatic_429_failover_across_providers_and_flywheel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mnemosine.agents import (
        CodingToolEvent,
        HybridRouter,
        OpenAICompatProvider,
        ToolRegistry,
        make_bm25_search_tool,
        make_calc_tool,
    )
    from mnemosine.agents.flywheel import records_to_trajectories
    from mnemosine.rag import BM25Retriever

    box = WorkspaceToolbox(tmp_path)
    fw_path = tmp_path / "escalations.jsonl"
    fw = FlywheelLogger(fw_path)

    gem = GeminiAPIProvider(api_key="G_KEY", model_name="gemini-3.5-flash-lite")
    deepseek = OpenAICompatProvider("deepseek", api_key="DS_KEY", model_name="deepseek-chat")
    grok = OpenAICompatProvider("grok", api_key="XAI_KEY", model_name="grok-3-mini")

    cli = HybridCodingCLI(
        toolbox=box,
        gemini_provider=gem,
        extra_providers={"deepseek": deepseek, "grok": grok},
        provider_chain=("gemini", "deepseek", "grok"),
        flywheel_logger=fw,
    )

    def _boom(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("Erro HTTP 429 na API Gemini: quota")

    monkeypatch.setattr(cli.coding_agents["gemini"], "run_turn", _boom)
    monkeypatch.setattr(
        cli.coding_agents["deepseek"],
        "run_turn",
        lambda q, **_kw: (
            "Criei o arquivo via DeepSeek.",
            [CodingToolEvent("write_file", {"path": "x.py"}, "OK", True)],
        ),
    )

    # 1) Gemini bate 429 -> failover automático para DeepSeek + grava no Flywheel
    res = cli.ask("Crie o arquivo x.py", mode="auto")
    assert res.provider == "deepseek"
    assert res.escalated is True
    assert res.failover is not None and "429" in res.failover
    assert res.escalation_reason == "tarefa de código/workspace"  # motivo limpo p/ o flywheel

    # 2) Troca manual para /grok também funciona e grava no Flywheel
    monkeypatch.setattr(
        cli.coding_agents["grok"],
        "run_turn",
        lambda q, **_kw: ("Revisei com xAI Grok.", []),
    )
    res_grok = cli.ask("Revise o arquivo x.py", mode="grok")
    assert res_grok.provider == "grok"

    # 3) Flywheel aceita tanto DeepSeek quanto Grok como professores (`TEACHER_PROVIDERS`),
    # mas eles entram pendentes (rating=0) até `/aprovar`; só o Gemini é aprovado sozinho
    rows = [json.loads(line) for line in fw_path.read_text(encoding="utf-8").splitlines()]
    assert [r["provider"] for r in rows] == ["deepseek", "grok"]
    assert [r["rating"] for r in rows] == [0, 0]
    assert "429" in rows[0]["failover"]
    for r in rows:
        r["verified"] = True  # o que o /aprovar grava
    retriever = BM25Retriever.from_texts([("b.txt", "Capital do Brasil é Brasília.")])
    registry = ToolRegistry([make_calc_tool(), make_bm25_search_tool(retriever, top_k=1)])
    trajs, stats = records_to_trajectories(rows, registry=registry, accept_rating=True)
    assert stats.escalada == 2
    assert len(trajs) == 2

    # 4) Failover automático também funciona no HybridRouter (interface web)
    class _StubLocal:
        name = "mnemosine"
        label = "Mnemosine 332M (local)"

        def ask(self, q: str) -> AgentResult:
            return AgentResult(q, "Não sei.", [], "")

    monkeypatch.setattr(gem, "ask", _boom)
    monkeypatch.setattr(grok, "ask", lambda q, **_kw: "Resposta pelo Grok.")
    router = HybridRouter(
        mnemosine=_StubLocal(),  # type: ignore[arg-type]
        gemini=gem,
        extra_providers={"grok": grok},
        provider_chain=("gemini", "grok"),
        flywheel_logger=fw,
    )
    r_web = router.route("Explique gravidade quântica.", mode="auto")
    assert r_web.provider == "grok"
    assert r_web.escalated is True
    assert r_web.failover is not None and "429" in r_web.failover
    assert r_web.display_reason is not None and "429" in r_web.display_reason
