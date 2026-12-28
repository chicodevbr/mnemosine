"""Groq grátis (8000 tokens por minuto): cada pedido do CLI cabe no limite."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from mnemosine.agents import OpenAICompatProvider, WorkspaceToolbox
from mnemosine.agents.coding_agent import (
    OpenAICompatCodingAgent,
    estimate_tokens,
    fit_history,
)


class _Resp:
    def __init__(self, data: dict[str, Any]) -> None:
        self._data = json.dumps(data).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self) -> _Resp:
        return self

    def __exit__(self, *_a: object) -> bool:
        return False


def test_groq_reserva_menos_saida_e_tem_orcamento_de_entrada(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in ("GROQ_CODING_MAX_OUTPUT_TOKENS", "GROQ_MAX_INPUT_TOKENS"):
        monkeypatch.delenv(var, raising=False)
    box = WorkspaceToolbox(root=tmp_path)
    groq = OpenAICompatCodingAgent(OpenAICompatProvider("groq", api_key="k"), box)
    assert groq.max_output_tokens == 1536
    assert groq.max_input_tokens == 5000
    # Outros provedores seguem como antes
    deepseek = OpenAICompatCodingAgent(OpenAICompatProvider("deepseek", api_key="k"), box)
    assert deepseek.max_output_tokens == 4096
    assert deepseek.max_input_tokens is None

    monkeypatch.setenv("GROQ_CODING_MAX_OUTPUT_TOKENS", "2048")
    monkeypatch.setenv("GROQ_MAX_INPUT_TOKENS", "0")
    groq2 = OpenAICompatCodingAgent(OpenAICompatProvider("groq", api_key="k"), box)
    assert groq2.max_output_tokens == 2048
    assert groq2.max_input_tokens is None


def _turno_antigo(i: int) -> list[dict[str, Any]]:
    return [
        {"role": "user", "content": f"pergunta antiga {i} " + "x" * 3000},
        {"role": "assistant", "content": f"resposta antiga {i} " + "y" * 3000},
    ]


def test_fit_history_corta_turnos_antigos_e_saidas_velhas() -> None:
    antigos = [m for i in range(5) for m in _turno_antigo(i)]
    call = {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
    atual = [
        {"role": "user", "content": "conserte o mcp_client"},
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": "A" * 9000},
        {"role": "assistant", "content": "", "tool_calls": [dict(call, id="c2")]},
        {"role": "tool", "tool_call_id": "c2", "content": "B" * 3000},
    ]
    historia = antigos + atual
    cortada = fit_history(historia, budget=2500, turn_start=len(antigos))

    assert cortada[0]["role"] == "user"
    assert [m.get("role") for m in cortada[-5:]] == [m["role"] for m in atual]
    assert "pergunta antiga 0" not in json.dumps(cortada)
    assert "saída encurtada" in cortada[-3]["content"]  # saída antiga encolhida
    assert cortada[-1]["content"] == "B" * 3000  # a última saída fica inteira
    total = sum(estimate_tokens(json.dumps(m, ensure_ascii=False)) for m in cortada)
    assert total <= 2500 + 200
    assert historia[len(antigos) + 2]["content"] == "A" * 9000  # o original não muda


def test_pedido_ao_groq_cabe_nos_8000_tokens_por_minuto(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sessão longa + arquivo grande lido: entrada + saída reservada cabem no limite."""
    for var in ("GROQ_CODING_MAX_OUTPUT_TOKENS", "GROQ_MAX_INPUT_TOKENS"):
        monkeypatch.delenv(var, raising=False)
    (tmp_path / "grande.py").write_text(
        "\n".join(f"linha_{i} = '{'z' * 80}'" for i in range(400)), encoding="utf-8"
    )
    enviados: list[dict[str, Any]] = []
    respostas = iter(
        [
            {
                "choices": [
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "c1",
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": json.dumps({"path": "grande.py"}),
                                    },
                                }
                            ],
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            },
            {"choices": [{"message": {"content": "Pronto."}, "finish_reason": "stop"}]},
        ]
    )

    def fake(req: Any, timeout: float = 0.0) -> _Resp:
        enviados.append(json.loads(req.data.decode("utf-8")))
        return _Resp(next(respostas))

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    agente = OpenAICompatCodingAgent(
        OpenAICompatProvider("groq", api_key="k"), WorkspaceToolbox(root=tmp_path)
    )
    for i in range(6):  # turnos anteriores da sessão (inclusive os de outras APIs)
        agente.add_text_turn(f"pergunta {i} " + "p" * 2000, f"resposta {i} " + "r" * 2000)

    resposta, _ = agente.run_turn("leia grande.py e me diga o que tem")
    assert resposta == "Pronto."
    for payload in enviados:
        entrada = estimate_tokens(json.dumps(payload["messages"], ensure_ascii=False))
        entrada += estimate_tokens(json.dumps(payload["tools"], ensure_ascii=False))
        assert payload["max_tokens"] == 1536
        assert entrada + payload["max_tokens"] < 8000
