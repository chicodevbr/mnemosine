import json
from pathlib import Path

from mnemosine.posttrain import SFTExample
from mnemosine.posttrain.feedback import (
    build_flywheel_dataset,
    load_feedback_examples,
    parse_feedback_record,
    write_sft_jsonl,
)
from mnemosine.posttrain.mixture import (
    abstention_pool,
    dedupe_examples,
    make_abstention_examples,
    normalize_for_dedup,
    quality_filter,
)


def test_normalize_and_dedupe_ignore_accents_case_and_punctuation() -> None:
    assert normalize_for_dedup("O que é IA?") == normalize_for_dedup("o que e ia")
    examples = [
        SFTExample("O que é IA?", "Inteligência artificial."),
        SFTExample("o que e ia", "Outra resposta qualquer."),
        SFTExample("Qual a capital?", "Brasília."),
    ]
    kept, stats = dedupe_examples(examples)
    assert [ex.prompt for ex in kept] == ["O que é IA?", "Qual a capital?"]
    assert stats["dropped_duplicates"] == 1


def test_quality_filter_drops_short_and_repetitive() -> None:
    examples = [
        SFTExample("Pergunta boa?", "Resposta completa e razoável sobre o tema."),
        SFTExample("Curta?", "x"),
        SFTExample("Repete?", " ".join(["palavra"] * 30)),
    ]
    kept, stats = quality_filter(examples)
    assert len(kept) == 1
    assert stats["kept"] == 1


def test_abstention_examples_count_and_content() -> None:
    examples = make_abstention_examples(10, seed=42)
    assert len(examples) == 10
    joined = " ".join(ex.response.lower() for ex in examples)
    assert "não" in joined
    assert make_abstention_examples(0) == []


def test_abstention_examples_never_repeat_a_prompt() -> None:
    # Pedir mais do que o pool devolve só o pool, sem repetir perguntas.
    examples = make_abstention_examples(400, seed=42)
    prompts = [ex.prompt for ex in examples]
    assert len(prompts) == len(set(prompts))
    assert len(examples) == len(abstention_pool(seed=42))


def test_feedback_requires_approval_and_rejects_private() -> None:
    base = {"prompt": "Quanto é 2+2?", "response": "4.", "source": "correction"}
    assert parse_feedback_record({**base, "rating": 1}) is not None
    assert parse_feedback_record({**base, "verified": True}) is not None
    assert parse_feedback_record(base) is None  # sem aprovação não entra
    assert parse_feedback_record({**base, "rating": -1}) is None
    assert parse_feedback_record({**base, "rating": 1, "private": True}) is None
    assert parse_feedback_record({**base, "rating": 1, "source": "desconhecida"}) is None


def test_flywheel_mixes_replay_and_feedback_wins_duplicates(tmp_path: Path) -> None:
    feedback_path = tmp_path / "feedback.jsonl"
    rows = [
        {"prompt": "Qual a capital?", "response": "Brasília.", "source": "correction",
         "rating": 1},
        {"prompt": "qual a capital", "response": "Resposta duplicada.", "source": "teacher",
         "verified": True},
        {"prompt": "Sem aprovação?", "response": "Não entra.", "source": "user"},
    ]
    feedback_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    feedback, load_stats = load_feedback_examples(feedback_path)
    assert load_stats == {"records": 3, "approved": 2}

    replay = [
        SFTExample("Qual a capital?", "Resposta antiga do replay."),
        SFTExample("O que é um LLM?", "Um modelo de linguagem grande."),
        SFTExample("Como funciona o RoPE?", "Rotaciona consultas e chaves."),
    ]
    dataset, stats = build_flywheel_dataset(feedback, replay, replay_ratio=1.0, seed=42)
    prompts = [normalize_for_dedup(ex.prompt) for ex in dataset]
    assert len(prompts) == len(set(prompts))  # sem duplicados
    capital = [ex for ex in dataset if normalize_for_dedup(ex.prompt) == "qual a capital"]
    assert capital[0].response == "Brasília."  # feedback vence o replay
    assert stats["feedback_kept"] == 1  # duplicado do professor caiu no dedup

    out = tmp_path / "flywheel.jsonl"
    write_sft_jsonl(dataset, out)
    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == len(dataset)
    assert all(set(line) == {"prompt", "response"} for line in lines)
