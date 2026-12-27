"""Testes do roteador híbrido (Mnemosine 332M -> Google Gemini / Qwen local)."""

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
    HybridRouter,
    QwenLocalProvider,
    mnemosine_abstained,
    should_pre_escalate,
)
from mnemosine.posttrain.feedback import load_feedback_examples


class _StubMnemosine:
    name = "mnemosine"
    label = "Mnemosine 332M (local)"

    def __init__(self, result: AgentResult) -> None:
        self.result = result
        self.calls: list[str] = []

    def ask(self, question: str) -> AgentResult:
        self.calls.append(question)
        return self.result


class _StubQwen:
    name = "qwen"
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    label = "Qwen2.5-1.5B-Instruct (local)"
    is_loaded = False

    def __init__(self, reply: str = "Resposta Qwen local") -> None:
        self.reply = reply
        self.calls: list[tuple[str, list[tuple[str, str]] | None]] = []

    def ask(
        self,
        question: str,
        context_snippets: list[tuple[str, str]] | None = None,
    ) -> str:
        self.is_loaded = True
        self.calls.append((question, context_snippets))
        return self.reply


class _StubGemini:
    name = "gemini"
    model_name = "gemini-3.5-flash-lite"
    label = "gemini-3.5-flash-lite (API Google)"

    def __init__(self, reply: str = "Resposta Gemini", configured: bool = True) -> None:
        self.reply = reply
        self.is_configured = configured
        self.calls: list[tuple[str, list[tuple[str, str]] | None]] = []

    def ask(
        self,
        question: str,
        context_snippets: list[tuple[str, str]] | None = None,
    ) -> str:
        self.calls.append((question, context_snippets))
        return self.reply


def test_should_pre_escalate_detects_code_and_long_prompts() -> None:
    assert should_pre_escalate("Um livro custa 48 reais e está com 25% de desconto.") is None
    assert should_pre_escalate("Qual é a capital do Brasil?") is None
    assert should_pre_escalate("Quem escreveu Dom Casmurro?") is None
    assert should_pre_escalate("Escreva um script Python para listar arquivos") is not None
    assert should_pre_escalate("Corrija o bug neste trecho:\n```python\nx=1/0\n```") is not None
    assert should_pre_escalate("Traduza para o inglês: bom dia") is not None
    assert should_pre_escalate("a" * 520) is not None


def test_mnemosine_abstained_distinguishes_grounded_vs_abstention() -> None:
    calc_ok = AgentResult(
        question="Quanto é 7 * 8?",
        final_answer="56",
        steps=[AgentStep("<tool>calc(7*8)</tool>", "calc", "7*8", "56")],
        full_trace="<tool>calc(7*8)</tool><obs>56</obs><resposta>56</resposta>",
    )
    assert mnemosine_abstained(calc_ok) is None

    search_ok = AgentResult(
        question="Qual a capital do Brasil?",
        final_answer="A capital do Brasil é Brasília.",
        steps=[AgentStep("<tool>busca(capital Brasil)</tool>", "busca", "capital", "Brasília.")],
        full_trace="",
    )
    assert mnemosine_abstained(search_ok) is None

    search_empty = AgentResult(
        question="Quem ganha a Copa 2034?",
        final_answer="Não tenho como prever eventos futuros.",
        steps=[
            AgentStep(
                "<tool>busca(copa 2034)</tool>",
                "busca",
                "copa 2034",
                "Nenhum documento relevante encontrado.",
            )
        ],
        full_trace="",
    )
    assert mnemosine_abstained(search_empty) is not None


def test_hybrid_router_auto_keeps_local_when_mnemosine_resolves() -> None:
    mn = _StubMnemosine(
        AgentResult(
            question="Quanto é 19 * 9?",
            final_answer="171",
            steps=[AgentStep("<tool>calc(19 * 9)</tool>", "calc", "19 * 9", "171")],
            full_trace="<tool>calc(19 * 9)</tool><obs>171</obs><resposta>171</resposta>",
        )
    )
    gem = _StubGemini()
    qwen = _StubQwen()
    router = HybridRouter(mnemosine=mn, qwen=qwen, gemini=gem)  # type: ignore[arg-type]

    res = router.route("Quanto é 19 * 9?", mode="auto")
    assert res.provider == "mnemosine"
    assert res.answer == "171"
    assert res.escalated is False
    assert len(mn.calls) == 1
    assert len(gem.calls) == 0
    assert len(qwen.calls) == 0


def test_hybrid_router_auto_pre_escalates_code_directly_to_gemini() -> None:
    mn = _StubMnemosine(AgentResult("q", "x", [], ""))
    gem = _StubGemini(reply="Aqui está o script Python...")
    router = HybridRouter(
        mnemosine=mn,  # type: ignore[arg-type]
        qwen=_StubQwen(),  # type: ignore[arg-type]
        gemini=gem,  # type: ignore[arg-type]
        retriever_fn=lambda _q: [("nota.txt", "Projeto usa Python 3.12")],
    )

    res = router.route("Escreva um script Python para backup", mode="auto")
    assert res.provider == "gemini"
    assert res.escalated is True
    assert res.escalation_reason is not None
    assert res.context_docs == ["nota.txt"]
    # Não desperdiçou tempo rodando Mnemosine 332M em tarefa de código
    assert len(mn.calls) == 0
    assert len(gem.calls) == 1


def test_hybrid_router_auto_escalates_on_abstention_and_handles_no_key() -> None:
    abstain_res = AgentResult(
        question="Qual a previsão do tempo?",
        final_answer="Não tenho acesso a dados em tempo real.",
        steps=[
            AgentStep(
                "<tool>busca(previsao tempo)</tool>",
                "busca",
                "previsao tempo",
                "Nenhum documento relevante encontrado.",
            )
        ],
        full_trace="",
    )
    mn = _StubMnemosine(abstain_res)
    gem = _StubGemini(reply="Não consigo ver o clima agora, mas posso explicar...")
    router = HybridRouter(mnemosine=mn, qwen=_StubQwen(), gemini=gem)  # type: ignore[arg-type]

    res = router.route("Qual a previsão do tempo?", mode="auto")
    assert res.provider == "gemini"
    assert res.escalated is True
    assert len(res.steps) == 1  # preserva traço do Mnemosine para transparência

    # Sem chave Gemini: devolve abstenção honesta do Mnemosine com dica
    router_no_key = HybridRouter(
        mnemosine=mn,  # type: ignore[arg-type]
        qwen=_StubQwen(),  # type: ignore[arg-type]
        gemini=_StubGemini(configured=False),  # type: ignore[arg-type]
    )
    res_local = router_no_key.route("Qual a previsão do tempo?", mode="auto")
    assert res_local.provider == "mnemosine"
    assert res_local.escalated is False
    assert res_local.escalation_reason is not None
    assert "GEMINI_API_KEY" in res_local.escalation_reason


def test_hybrid_router_on_demand_qwen_receives_bm25_notes() -> None:
    mn = _StubMnemosine(AgentResult("q", "x", [], ""))
    qwen = _StubQwen(reply="A reunião é quinta às 14h.")
    router = HybridRouter(
        mnemosine=mn,  # type: ignore[arg-type]
        qwen=qwen,  # type: ignore[arg-type]
        gemini=_StubGemini(configured=False),  # type: ignore[arg-type]
        retriever_fn=lambda _q: [("reuniao.txt", "A reunião será quinta às 14h.")],
    )

    res = router.route("Quando é a reunião?", mode="qwen")
    assert res.provider == "qwen"
    assert res.answer == "A reunião é quinta às 14h."
    assert res.context_docs == ["reuniao.txt"]
    assert len(mn.calls) == 0
    assert len(qwen.calls) == 1


def test_gemini_api_provider_sends_header_key_and_parses_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}

    class _FakeResponse:
        def __init__(self, body: dict[str, Any]) -> None:
            self._buf = io.BytesIO(json.dumps(body).encode("utf-8"))

        def read(self) -> bytes:
            return self._buf.read()

        def __enter__(self) -> _FakeResponse:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def _fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeResponse:
        captured["url"] = req.full_url
        captured["headers"] = dict(req.header_items())
        captured["body"] = json.loads(req.data.decode("utf-8"))
        captured["timeout"] = timeout
        return _FakeResponse(
            {
                "candidates": [
                    {"content": {"parts": [{"text": "Resposta via API Gemini!"}]}}
                ]
            }
        )

    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)

    provider = GeminiAPIProvider(api_key="TEST_SECRET_KEY", model_name="gemini-3.5-flash-lite")
    answer = provider.ask(
        "Resuma minha nota.",
        context_snippets=[("nota.txt", "Mnemosine roda no Mac mini em 9,8s.")],
    )
    assert answer == "Resposta via API Gemini!"
    # Segurança: a chave vai no header e NUNCA na URL
    assert "TEST_SECRET_KEY" not in captured["url"]
    headers_lower = {k.lower(): v for k, v in captured["headers"].items()}
    assert headers_lower["x-goog-api-key"] == "TEST_SECRET_KEY"
    user_text = captured["body"]["contents"][0]["parts"][0]["text"]
    assert "nota.txt" in user_text


def test_qwen_provider_defaults_and_ui_badge_formatting() -> None:
    qwen = QwenLocalProvider()
    assert qwen.model_id == "Qwen/Qwen2.5-1.5B-Instruct"
    assert qwen.is_loaded is False

    import importlib.util

    app_path = Path(__file__).resolve().parents[1] / "spaces" / "mnemosine" / "app.py"
    spec = importlib.util.spec_from_file_location("mnemosine_space_app_router", app_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    html_out = mod.format_agent_reply(
        answer="Aqui está o script.",
        full_trace="",
        num_steps=0,
        elapsed_sec=1.2,
        show_trace=True,
        provider_label="gemini-3.5-flash-lite (API Google)",
        escalated=True,
        escalation_reason="tarefa de código",
        context_docs=["nota.txt"],
    )
    assert "gemini-3.5-flash-lite (API Google)" in html_out
    assert "escalado: tarefa de código" in html_out
    assert "nota.txt" in html_out


def test_flywheel_logger_integrates_with_posttrain_feedback_and_privacy(tmp_path: Path) -> None:
    log_path = tmp_path / "flywheel" / "escalations.jsonl"
    logger = FlywheelLogger(log_path)

    abstain_res = AgentResult(
        question="Explique o que é Docker em poucas linhas.",
        final_answer="Não tenho informações suficientes sobre esse assunto.",
        steps=[
            AgentStep(
                "<tool>busca(docker)</tool>",
                "busca",
                "docker",
                "Nenhum documento relevante encontrado.",
            )
        ],
        full_trace="",
    )
    mn = _StubMnemosine(abstain_res)
    gem = _StubGemini(
        reply="Docker empacota aplicações e dependências em contêineres isolados e portáveis."
    )
    qwen = _StubQwen(reply="A reunião privada está marcada para sexta às 15h.")

    router = HybridRouter(
        mnemosine=mn,  # type: ignore[arg-type]
        qwen=qwen,  # type: ignore[arg-type]
        gemini=gem,  # type: ignore[arg-type]
        retriever_fn=lambda q: (
            [("reuniao_privada.txt", "Reunião sexta às 15h")] if "reunião" in q else []
        ),
        flywheel_logger=logger,
    )

    # 1) Escalada direta para Gemini (fora da base local) -> entra como aprovado (`source=teacher`)
    res1 = router.route(
        "Explique o que é Docker em poucas linhas.",
        mode="auto",
        private_docs={"reuniao_privada.txt"},
    )
    assert res1.provider == "gemini"
    assert res1.escalated is True

    # 2) Resposta usando nota pessoal -> marcada `private=True` e BLOQUEADA no treino
    res2 = router.route(
        "Quando é a minha reunião?",
        mode="qwen",
        private_docs={"reuniao_privada.txt"},
    )
    assert res2.provider == "qwen"

    # 3) Escalada pós-abstenção (sem retriever_fn -> Mnemosine roda e abstém -> salva `rejected`)
    router_post = HybridRouter(
        mnemosine=mn,  # type: ignore[arg-type]
        qwen=qwen,  # type: ignore[arg-type]
        gemini=gem,  # type: ignore[arg-type]
        flywheel_logger=logger,
    )
    res3 = router_post.route("Explique o que é Docker em poucas linhas.", mode="auto")
    assert res3.local_answer == abstain_res.final_answer

    # 4) Resposta somente do Mnemosine -> não gera linha automática de teacher
    router.route("Quanto é 2 + 2?", mode="mnemosine")

    total, approved = logger.count_records()
    assert total == 3
    assert approved == 2

    # Compatibilidade ponta a ponta com `mnemosine.posttrain.feedback.load_feedback_examples`
    examples, stats = load_feedback_examples(log_path)
    assert stats == {"records": 3, "approved": 2}
    assert len(examples) == 2
    assert examples[0].prompt == "Explique o que é Docker em poucas linhas."
    assert "contêineres" in examples[0].response

    # Garante privacidade e gravação de `rejected` para futuro DPO
    rows = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["source"] == "teacher"
    assert rows[0]["private"] is False
    assert rows[1]["private"] is True
    assert rows[2]["rejected"] == abstain_res.final_answer


def test_auto_mode_escalates_partial_bm25_false_positive_like_sao_paulo() -> None:
    """'sao paulo é capital de qual lugar?' não deve ficar presa na nota sobre Brasília."""
    from mnemosine.agents.router import is_kb_grounded, is_math_question
    from mnemosine.rag import BM25Retriever

    docs = [
        (
            "brasil_geografia.txt",
            "A capital do Brasil é Brasília, localizada no Distrito Federal, "
            "na região Centro-Oeste.",
        ),
        (
            "historia_brasil.txt",
            "A independência do Brasil foi proclamada em 7 de setembro de 1822 por Dom Pedro I, "
            "às margens do rio Ipiranga, em São Paulo.",
        ),
        (
            "literatura_brasil.txt",
            "Dom Casmurro é um romance escrito por Machado de Assis e publicado em 1899.",
        ),
    ]
    retriever = BM25Retriever.from_texts(docs, max_chars=400, overlap=50)

    def retrieve(q: str) -> list[tuple[str, str]]:
        return [(c.source, c.text) for c, s in retriever.search(q, top_k=2) if s >= 0.5]

    assert is_math_question("Um livro custa 48 reais e está com 25% de desconto. Quanto pago?")
    assert not is_math_question("sao paulo é capital de qual lugar?")

    # Cobertura verdadeira fica local
    assert is_kb_grounded("Qual é a capital do Brasil?", retrieve("Qual é a capital do Brasil?"))
    assert is_kb_grounded("Quem escreveu Dom Casmurro?", retrieve("Quem escreveu Dom Casmurro?"))
    # Falso positivo parcial (só 'capital' ou só 'paulo') NÃO fica local
    assert not is_kb_grounded(
        "sao paulo é capital de qual lugar?",
        retrieve("sao paulo é capital de qual lugar?"),
    )
    assert not is_kb_grounded(
        "Qual é a capital da França?",
        retrieve("Qual é a capital da França?"),
    )

    mn = _StubMnemosine(
        AgentResult("q", "A capital do Brasil é Brasília.", [], "")
    )
    gem = _StubGemini(reply="São Paulo é a capital do estado de São Paulo.")
    router = HybridRouter(
        mnemosine=mn,  # type: ignore[arg-type]
        qwen=_StubQwen(),  # type: ignore[arg-type]
        gemini=gem,  # type: ignore[arg-type]
        retriever_fn=retrieve,
    )

    res_sp = router.route("sao paulo é capital de qual lugar?", mode="auto")
    assert res_sp.provider == "gemini"
    assert res_sp.escalated is True
    assert len(mn.calls) == 0

    res_br = router.route("Qual é a capital do Brasil?", mode="auto")
    assert res_br.provider == "mnemosine"
    assert res_br.escalated is False
    assert len(mn.calls) == 1

    # Pedido de citação/trecho sobre obra presente na ficha local deve escalar direto
    res_quote = router.route("cite um trecho de Dom Casmurro", mode="auto")
    assert res_quote.provider == "gemini"
    assert res_quote.escalated is True
    assert len(mn.calls) == 1


# ---------------------------------------------------------------------------------------
# Inconsistências de escalada encontradas rodando no Mac mini
# ---------------------------------------------------------------------------------------


class _FailingGemini(_StubGemini):
    def ask(
        self,
        question: str,
        context_snippets: list[tuple[str, str]] | None = None,
    ) -> str:
        self.calls.append((question, context_snippets))
        raise RuntimeError("Erro HTTP 429 na API Gemini: quota esgotada")


def _abstaining_mnemosine(frase: str) -> _StubMnemosine:
    return _StubMnemosine(AgentResult("q", frase, [], ""))


@pytest.mark.parametrize(
    "frase",
    [
        # Frases de abstenção usadas no treino do agente (scripts/train_tool_agent.py)
        "Não encontrei essa informação nos documentos disponíveis.",
        "Não tenho informações sobre eventos fictícios ou futuros.",
        "Os documentos consultados não informam o clima em tempo real em Brasília.",
        # Variações sem acento e genéricas
        "nao encontrei nada sobre isso",
        "Não sei responder.",
    ],
)
def test_todas_as_frases_de_abstencao_do_treino_escalam(frase: str) -> None:
    assert mnemosine_abstained(AgentResult("q", frase, [], "")) is not None


def test_resposta_com_calc_que_falhou_nao_e_confiavel() -> None:
    falhou = AgentResult(
        "Qual a raiz de 144?",
        "A raiz é 14.",
        [
            AgentStep(
                "<tool>calc(sqrt(144))</tool>", "calc", "sqrt(144)", "Erro: expressão inválida"
            )
        ],
        "",
    )
    assert mnemosine_abstained(falhou) is not None

    funcionou = AgentResult(
        "Quanto é 12 + 30?",
        "42",
        [AgentStep("<tool>calc(12 + 30)</tool>", "calc", "12 + 30", "42")],
        "",
    )
    assert mnemosine_abstained(funcionou) is None


@pytest.mark.parametrize(
    ("pergunta", "esperado"),
    [
        ("Quanto é 15% de 80?", True),  # com acento: antes caía como texto
        ("quanto e 15% de 80?", True),
        ("Quanto é o dobro de 21?", True),
        ("Calcule 12 + 30", True),
        ("Um livro custa 48 reais e está com 25% de desconto. Quanto pago?", True),
        ("Comprei 3 pacotes com 12 balas cada. Quantas balas tenho?", True),
        ("Em 2022, qual foi o total de votos do Lula?", False),  # 1 número + palavra ambígua
        ("Qual o país mais populoso em 2024?", False),
        ("Qual a raiz quadrada de 144?", False),  # a calc local não tem raiz
        ("Quem escreveu Dom Casmurro?", False),
    ],
)
def test_deteccao_de_conta(pergunta: str, esperado: bool) -> None:
    from mnemosine.agents.router import is_math_question

    assert is_math_question(pergunta) is esperado


def test_verbo_generico_nao_ancora_pergunta_em_nota_pessoal() -> None:
    from mnemosine.agents.router import filter_grounded_snippets, is_kb_grounded

    nota = [("gato.txt", "O gato do Chico se chama Bolinha e tem três anos.")]
    privadas = {"gato.txt"}
    assert not is_kb_grounded("Quantos anos tem a Terra?", nota, private_docs=privadas)
    assert is_kb_grounded("Como se chama o gato?", nota, private_docs=privadas)
    assert is_kb_grounded("Quantos anos tem o gato Bolinha?", nota, private_docs=privadas)

    brasilia = [("brasil_geografia.txt", "A capital do Brasil é Brasília, no Centro-Oeste.")]
    assert filter_grounded_snippets("Qual é a capital da França?", brasilia) == []
    assert filter_grounded_snippets("Qual é a capital do Brasil?", brasilia) == brasilia


def test_qwen_nao_recebe_nota_sem_relacao_com_a_pergunta() -> None:
    qwen = _StubQwen(reply="Paris.")
    router = HybridRouter(
        mnemosine=_abstaining_mnemosine("x"),  # type: ignore[arg-type]
        qwen=qwen,  # type: ignore[arg-type]
        retriever_fn=lambda _q: [("brasil_geografia.txt", "A capital do Brasil é Brasília.")],
    )
    res = router.route("Qual é a capital da França?", mode="qwen")
    assert res.answer == "Paris."
    assert qwen.calls[0][1] == []
    assert res.context_docs == []


def test_gemini_fora_do_ar_no_auto_nao_derruba_a_resposta() -> None:
    frase = "Não encontrei essa informação nos documentos disponíveis."
    mn = _abstaining_mnemosine(frase)
    gem = _FailingGemini()

    # Sem fallback: fica com a resposta do Mnemosine e explica a falha
    router = HybridRouter(mnemosine=mn, gemini=gem)  # type: ignore[arg-type]
    res = router.route("Quem pintou a Mona Lisa?", mode="auto")
    assert res.provider == "mnemosine"
    assert res.answer == frase
    assert res.escalation_reason is not None and "429" in res.escalation_reason

    # Com fallback ligado: o Qwen local responde e o motivo registra a falha do Gemini
    qwen = _StubQwen(reply="Leonardo da Vinci.")
    router_fb = HybridRouter(
        mnemosine=mn,  # type: ignore[arg-type]
        qwen=qwen,  # type: ignore[arg-type]
        gemini=gem,  # type: ignore[arg-type]
        qwen_fallback=True,
    )
    res_fb = router_fb.route("Quem pintou a Mona Lisa?", mode="auto")
    assert res_fb.provider == "qwen"
    assert res_fb.answer == "Leonardo da Vinci."
    assert res_fb.escalated is True
    assert res_fb.local_answer == frase
    assert res_fb.escalation_reason == "Mnemosine se absteve (fora da base local)"
    assert res_fb.failover is not None and "429" in res_fb.failover


def test_fallback_qwen_tambem_vale_sem_chave_do_gemini() -> None:
    mn = _abstaining_mnemosine("Não sei.")
    qwen = _StubQwen(reply="Resposta local do Qwen.")
    router = HybridRouter(
        mnemosine=mn,  # type: ignore[arg-type]
        qwen=qwen,  # type: ignore[arg-type]
        gemini=_StubGemini(configured=False),  # type: ignore[arg-type]
        qwen_fallback=True,
    )
    res = router.route("Explique fotossíntese.", mode="auto")
    assert res.provider == "qwen"


class _FakeGeminiResponse:
    def __init__(self, body: dict[str, Any]) -> None:
        self._buf = io.BytesIO(json.dumps(body).encode("utf-8"))

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self) -> _FakeGeminiResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None


def _gemini_with_body(monkeypatch: pytest.MonkeyPatch, body: dict[str, Any]) -> GeminiAPIProvider:
    import urllib.request

    monkeypatch.setattr(
        urllib.request, "urlopen", lambda req, timeout=0.0: _FakeGeminiResponse(body)
    )
    return GeminiAPIProvider(api_key="k", model_name="gemini-3.5-flash-lite")


def test_gemini_ignora_raciocinio_e_explica_respostas_vazias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    com_raciocinio = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {"text": "pensando no problema...", "thought": True},
                        {"text": "Resposta final."},
                    ]
                }
            }
        ]
    }
    assert _gemini_with_body(monkeypatch, com_raciocinio).ask("oi") == "Resposta final."

    cortada = {
        "candidates": [{"content": {"parts": [{"text": "Começo"}]}, "finishReason": "MAX_TOKENS"}]
    }
    assert "cortada" in _gemini_with_body(monkeypatch, cortada).ask("oi")

    so_raciocinio = {
        "candidates": [{"content": {"role": "model"}, "finishReason": "MAX_TOKENS"}],
        "usageMetadata": {"thoughtsTokenCount": 1020},
    }
    with pytest.raises(RuntimeError, match="GEMINI_THINKING_LEVEL"):
        _gemini_with_body(monkeypatch, so_raciocinio).ask("oi")

    bloqueada = {"candidates": [{"finishReason": "SAFETY"}]}
    with pytest.raises(RuntimeError, match="SAFETY"):
        _gemini_with_body(monkeypatch, bloqueada).ask("oi")


def test_gemini_repete_uma_vez_em_429_e_envia_thinking_level(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import urllib.error
    import urllib.request

    chamadas: list[dict[str, Any]] = []

    def _urlopen(req: Any, timeout: float = 0.0) -> _FakeGeminiResponse:
        chamadas.append(json.loads(req.data.decode("utf-8")))
        if len(chamadas) == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "quota", {}, io.BytesIO(b"{}"))  # type: ignore[arg-type]
        return _FakeGeminiResponse({"candidates": [{"content": {"parts": [{"text": "ok"}]}}]})

    monkeypatch.setattr(urllib.request, "urlopen", _urlopen)
    provider = GeminiAPIProvider(
        api_key="k", model_name="gemini-3.5-flash-lite", thinking_level="minimal",
        retry_wait_sec=0.0,
    )
    assert provider.ask("oi") == "ok"
    assert len(chamadas) == 2
    assert chamadas[0]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "minimal"}

    # Sem thinking_level: não manda thinkingConfig (modelos 2.x não aceitam)
    monkeypatch.delenv("GEMINI_THINKING_LEVEL", raising=False)
    chamadas.clear()
    sem_nivel = GeminiAPIProvider(api_key="k", model_name="m", retry_wait_sec=0.0)
    sem_nivel.ask("oi")
    assert "thinkingConfig" not in chamadas[-1]["generationConfig"]


def test_flywheel_keeps_qwen_pending_until_manual_approval(tmp_path: Path) -> None:
    """Qwen local grava como pendente (`rating=0`); só entra no SFT se aprovado manualmente."""
    log_path = tmp_path / "escalations.jsonl"
    logger = FlywheelLogger(log_path)
    router = HybridRouter(
        mnemosine=_StubMnemosine(AgentResult("q", "x", [], "")),  # type: ignore[arg-type]
        qwen=_StubQwen(reply="São Paulo é a capital do Brasil."),  # type: ignore[arg-type]
        gemini=_StubGemini(reply="Brasília é a capital do Brasil."),  # type: ignore[arg-type]
        flywheel_logger=logger,
    )

    qwen_res = router.route("Qual é a capital do Brasil?", mode="qwen")
    router.route("Qual é a capital da França?", mode="gemini")

    examples, stats = load_feedback_examples(log_path)
    assert stats == {"records": 2, "approved": 1}
    assert len(examples) == 1
    assert examples[0].prompt == "Qual é a capital da França?"

    # Se o usuário aprovar manualmente via botão 👍, aí entra como verificado
    logger.log_route(qwen_res, rating=1, verified=True)
    examples_after, stats_after = load_feedback_examples(log_path)
    assert stats_after == {"records": 3, "approved": 2}
    assert len(examples_after) == 2


@pytest.mark.parametrize(
    "pergunta",
    [
        "cite um trecho de machado de assis",
        "Cite um trecho de Dom Casmurro",
        "Escreva um poema sobre Brasília",
        "Resuma Dom Casmurro",
    ],
)
def test_pedido_de_trecho_ou_texto_nao_casa_com_nota_que_so_cita_a_obra(pergunta: str) -> None:
    from mnemosine.agents.router import is_kb_grounded

    notas = [
        (
            "literatura_brasil.txt",
            "Dom Casmurro é um romance escrito por Machado de Assis e publicado em 1899, no "
            "final do século XIX. A obra narra a história de Bentinho e Capitu.",
        ),
        ("brasil_geografia.txt", "A capital do Brasil é Brasília, no Distrito Federal."),
    ]
    assert not is_kb_grounded(pergunta, notas)


def test_pedido_de_trecho_casa_quando_a_nota_traz_o_trecho() -> None:
    from mnemosine.agents.router import is_kb_grounded

    nota = [("poema.txt", "Trecho do poema da Ana: o mar guarda o que a areia esquece.")]
    assert is_kb_grounded("cite o trecho do poema da Ana", nota)
    assert is_kb_grounded(
        "brasilia é capital de qual país?",
        [("geo.txt", "A capital do Brasil é Brasília, no Distrito Federal.")],
    )

    # Ponta a ponta no modo auto: nota local com o trecho fica no Mnemosine (não pré-escala)
    mn = _StubMnemosine(
        AgentResult("cite o trecho do poema da Ana", "O mar guarda o que a areia esquece.", [], "")
    )
    gem = _StubGemini(reply="Gemini não deveria ser chamado")
    router = HybridRouter(
        mnemosine=mn,  # type: ignore[arg-type]
        qwen=_StubQwen(),  # type: ignore[arg-type]
        gemini=gem,  # type: ignore[arg-type]
        retriever_fn=lambda _q: nota,
    )
    res = router.route("cite o trecho do poema da Ana", mode="auto")
    assert res.provider == "mnemosine"
    assert res.escalated is False
    assert len(gem.calls) == 0


@pytest.mark.parametrize(
    ("texto", "esperado"),
    [
        ("um bilhão e 200 milhões a 115% por ano", [1.2e9, 115.0]),
        ("1.000 reais", [1000.0]),
        ("3,5 vezes 2", [3.5, 2.0]),
        ("1.2e9*1.15", [1.2e9, 1.15]),
        ("R$ 1.380.000.000,00", [1.38e9]),
        ("3.3333", [3.3333]),
        ("Rende 1,38 bilhão.", [1.38e9]),
        ("meio bilhão e cem mil", [500_100_000.0]),
        ("algum milhão qualquer", []),
    ],
)
def test_parse_pt_numbers(texto: str, esperado: list[float]) -> None:
    from mnemosine.agents.router import parse_pt_numbers

    assert parse_pt_numbers(texto) == pytest.approx(esperado)


def _resultado_calc(pergunta: str, expressao: str, obs: str, resposta: str) -> object:
    from mnemosine.agents.loop import AgentResult, AgentStep

    passo = AgentStep(
        generated_before_obs="", tool_name="calc", tool_arg=expressao, observation=obs
    )
    return AgentResult(question=pergunta, final_answer=resposta, steps=[passo], full_trace="")


@pytest.mark.parametrize(
    ("pergunta", "expressao", "obs", "resposta", "motivo"),
    [
        # Caso real: a calc rodou sobre números que não estavam na pergunta
        (
            "um bilhao e 200 milhoes a 115% por ano, rende quanto?",
            "200*2",
            "400",
            "400",
            "não usou os números",
        ),
        ("Quanto é 12 vezes 3?", "12*3", "36", "O resultado é 38.", "não bate"),
        ("Quanto é 12 vezes 3?", "12*3", "36", "O resultado é 36.", None),
        ("Quanto é 10 dividido por 3?", "10/3", "3.3333", "Dá aproximadamente 3,33.", None),
        (
            "um bilhão e 200 milhões a 115% por ano, rende quanto?",
            "1200000000*1.15",
            "1380000000",
            "Rende 1,38 bilhão por ano.",
            None,
        ),
    ],
)
def test_conta_local_conferida_contra_pergunta_e_calculadora(
    pergunta: str, expressao: str, obs: str, resposta: str, motivo: str | None
) -> None:
    from mnemosine.agents.router import mnemosine_abstained

    resultado = _resultado_calc(pergunta, expressao, obs, resposta)
    reason = mnemosine_abstained(resultado)  # type: ignore[arg-type]
    if motivo is None:
        assert reason is None
    else:
        assert reason is not None and motivo in reason
