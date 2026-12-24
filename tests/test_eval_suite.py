import json
from pathlib import Path

import pytest

from mnemosine.eval.suite import (
    filter_prompts,
    load_eval_prompts,
    render_markdown_report,
    summarize_results,
    text_metrics,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_bundled_suite_is_valid_and_covers_abstention() -> None:
    prompts = load_eval_prompts(REPO_ROOT / "eval" / "prompts_pt.jsonl")
    assert len(prompts) >= 20
    categories = {p.category for p in prompts}
    assert {
        "continuacao",
        "factual",
        "raciocinio",
        "instrucao",
        "abstencao",
        "controle",
    } <= categories
    base = filter_prompts(prompts, "base")
    chat = filter_prompts(prompts, "chat")
    assert base and chat
    assert all(p.base_prompt for p in base)
    assert all(p.chat_prompt for p in chat)


def test_load_eval_prompts_rejects_duplicates_and_bad_mode(tmp_path: Path) -> None:
    path = tmp_path / "prompts.jsonl"
    row = {"id": "a", "category": "factual", "mode": "chat", "chat_prompt": "Oi?"}
    path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicado"):
        load_eval_prompts(path)

    bad = dict(row, id="b", mode="video")
    path.write_text(json.dumps(bad) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="inválido"):
        load_eval_prompts(path)


def test_text_metrics_flags_repetition() -> None:
    repetitive = text_metrics("o gato preto dorme " * 10)
    varied = text_metrics(
        "Brasília é a capital do Brasil e fica no Distrito Federal, "
        "na região Centro-Oeste do país."
    )
    assert repetitive["repeated_4gram_rate"] > 0.5
    assert varied["repeated_4gram_rate"] == 0.0
    assert varied["distinct_2"] > repetitive["distinct_2"]


def test_report_and_summary_group_by_model() -> None:
    results = [
        {
            "model": "332M-base",
            "prompt_id": "fat-capital",
            "category": "factual",
            "mode": "chat",
            "prompt": "Qual é a capital?",
            "reference": "Brasília.",
            "decoding": "greedy",
            "generation": "Brasília.",
            "generated_tokens": 3,
            "stopped_eos": True,
            "metrics": text_metrics("Brasília."),
        },
        {
            "model": "123M-base",
            "prompt_id": "fat-capital",
            "category": "factual",
            "mode": "chat",
            "prompt": "Qual é a capital?",
            "reference": "Brasília.",
            "decoding": "greedy",
            "generation": "A capital é a capital é a capital é",
            "generated_tokens": 9,
            "stopped_eos": False,
            "metrics": text_metrics("A capital é a capital é a capital é"),
        },
    ]
    summary = summarize_results(results)
    assert summary["332M-base"]["eos_stop_rate"] == 1.0
    assert summary["123M-base"]["eos_stop_rate"] == 0.0
    report = render_markdown_report(results)
    assert "332M-base" in report and "123M-base" in report
    assert "fat-capital" in report


def test_suite_prompts_do_not_leak_into_abstention_training() -> None:
    # A suíte mede generalização: nenhum prompt dela pode estar nos exemplos
    # sintéticos de abstenção que entram no treino do SFT.
    from mnemosine.posttrain import abstention_pool, normalize_for_dedup

    prompts = load_eval_prompts(REPO_ROOT / "eval" / "prompts_pt.jsonl")
    suite = {normalize_for_dedup(p.prompt_for("chat")) for p in filter_prompts(prompts, "chat")}
    train = {normalize_for_dedup(ex.prompt) for ex in abstention_pool(seed=42)}
    assert suite.isdisjoint(train)
