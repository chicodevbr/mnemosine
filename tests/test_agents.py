import torch

from mnemosine.agents import (
    ToolAgent,
    ToolRegistry,
    encode_masked_segments,
    extract_final_answer,
    generate_math_tool_trajectories,
    generate_search_tool_trajectories,
    make_bm25_search_tool,
    make_calc_tool,
    parse_tool_call,
    safe_calc,
)
from mnemosine.model import MnemosineLM, ModelConfig
from mnemosine.posttrain import IGNORE_INDEX
from mnemosine.rag import BM25Retriever
from mnemosine.tokenizer import CharTokenizer
from mnemosine.utils import seed_everything


def test_safe_calc_arithmetic_and_security() -> None:
    assert safe_calc("68 - 5") == "63"
    assert safe_calc("(12 + 8) × 3") == "60"
    assert safe_calc("15 ÷ 4") == "3.75"
    assert safe_calc("2 ** 10") == "1024"
    assert "divisão por zero" in safe_calc("10 / 0")

    # Deve rejeitar execução arbitrária de código Python e expoentes gigantes
    assert safe_calc("__import__('os').system('echo pwn')").startswith("Erro:")
    assert safe_calc("10 ** 10000").startswith("Erro:")
    assert safe_calc("open('/etc/passwd')").startswith("Erro:")


def test_parse_tool_call_handles_nested_parens_and_quotes() -> None:
    assert parse_tool_call("<tool>calc(68 - 5)</tool>") == ("calc", "68 - 5")
    assert parse_tool_call("Vou calcular: <tool>calc((12 + 8) * 3)</tool> fim") == (
        "calc",
        "(12 + 8) * 3",
    )
    assert parse_tool_call('<tool>busca("capital do Brasil")</tool>') == (
        "busca",
        '"capital do Brasil"',
    )
    assert parse_tool_call("Sem chamada de ferramenta aqui.") is None


def test_registry_with_calc_and_bm25_search() -> None:
    docs = [
        ("brasil.txt", "A capital do Brasil é Brasília, na região Centro-Oeste."),
        ("planetas.txt", "Júpiter é o maior planeta do Sistema Solar."),
    ]
    retriever = BM25Retriever.from_texts(docs)
    registry = ToolRegistry([make_calc_tool(), make_bm25_search_tool(retriever, top_k=1)])

    assert registry.execute("calc", "'7 * 9'") == "63"
    obs = registry.execute("busca", "capital do Brasil")
    assert "Brasília" in obs
    assert "brasil.txt" in obs
    assert registry.execute("inexistente", "x").startswith("Erro:")


def test_encode_masked_segments_masks_prompt_and_observations() -> None:
    segments = [
        ("Usuário: Quanto é 2+2?\nAssistente: ", False),
        ("<tool>calc(2 + 2)</tool>", True),
        ("\n<obs>4</obs>\n", False),
        ("<resposta>4</resposta>", True),
    ]
    full_text = "".join(t for t, _ in segments)
    tok = CharTokenizer.train(full_text)

    x, y = encode_masked_segments(segments, tokenizer=tok, max_length=256)
    assert len(x) == len(y)

    # Reconstrói exatamente quais tokens de `y` ficaram ativos (não-mascarados)
    active_ids = [tid for tid in y if tid != IGNORE_INDEX]
    active_text = tok.decode(active_ids, skip_special_tokens=True)
    assert active_text == "<tool>calc(2 + 2)</tool><resposta>4</resposta>"
    # O último alvo deve ser <|eos|>
    assert y[-1] == tok.special_tokens["<|eos|>"]


def test_generate_math_and_search_trajectories_valid() -> None:
    retriever = BM25Retriever.from_texts([("brasil.txt", "A capital do Brasil é Brasília.")])
    registry = ToolRegistry([make_calc_tool(), make_bm25_search_tool(retriever, top_k=1)])

    math_trajs = generate_math_tool_trajectories(12, registry=registry, difficulty="mixed", seed=1)
    assert len(math_trajs) == 12
    for traj in math_trajs:
        full = "".join(t for t, _ in traj.segments)
        assert "<tool>calc(" in full
        assert "<obs>" in full
        assert extract_final_answer(full) == traj.expected_answer

    search_trajs = generate_search_tool_trajectories(
        [("Qual a capital do Brasil?", "capital Brasil", "Brasília.")],
        registry=registry,
    )
    assert len(search_trajs) == 1
    assert "Brasília" in "".join(t for t, _ in search_trajs[0].segments)


def test_tool_agent_executes_multistep_loop_with_injected_obs() -> None:
    """Valida que `ToolAgent.run()` intercepta `</tool>`, executa `calc` e injeta `<obs>`."""
    seed_everything(0)
    tok = CharTokenizer.train(
        "Usuário: Assistente: <tool>calc(68 - 5)</tool>\n<obs>63</obs>\n<resposta>63</resposta>"
        "Pergunta: Você é um assistente em português com acesso às ferramentas: ()-.,0123456789"
    )
    cfg = ModelConfig(
        vocab_size=tok.vocab_size,
        context_length=256,
        n_layers=1,
        n_heads=2,
        n_kv_heads=1,
        d_model=16,
        d_ff=32,
    )
    model = MnemosineLM(cfg)
    registry = ToolRegistry([make_calc_tool()])
    agent = ToolAgent(model=model, tokenizer=tok, registry=registry, device=torch.device("cpu"))

    # Simula 2 turnos do modelo: 1º emite <tool>calc(68 - 5)</tool>, 2º vê <obs>63</obs> e responde
    scripted_outputs = iter(["<tool>calc(68 - 5)</tool>", "<resposta>63</resposta>"])
    observed_contexts: list[str] = []

    def fake_generate(prompt_ids, **_kwargs):  # type: ignore[no-untyped-def]
        observed_contexts.append(tok.decode(prompt_ids))
        return next(scripted_outputs)

    agent._generate_until_stop = fake_generate  # type: ignore[method-assign]
    res = agent.run("Quanto é 68 - 5?", max_steps=3)

    assert len(res.steps) == 1
    assert res.steps[0].tool_name == "calc"
    assert res.steps[0].tool_arg == "68 - 5"
    assert res.steps[0].observation == "63"
    assert "<obs>63</obs>" in observed_contexts[1]
    assert res.final_answer == "63"


def test_safe_calc_overflow_and_nan_return_error_instead_of_raising() -> None:
    assert safe_calc("1e308 * 10").startswith("Erro:")
    assert safe_calc("-1e308 * 10").startswith("Erro:")
    assert safe_calc("1e308 * 10 - 1e308 * 10").startswith("Erro:")


def test_registry_calc_overflow_keeps_agent_loop_alive() -> None:
    registry = ToolRegistry([make_calc_tool()])
    assert registry.execute("calc", "1e308 * 10").startswith("Erro:")
