"""Suíte fixa de prompts PT-BR para comparar checkpoints do Mnemosine.

A ideia é simples e deliberadamente chata: os mesmos prompts, a mesma
decodificação e as mesmas métricas automáticas para todo checkpoint
(123M vs 332M, base vs SFT), para a comparação ser sobre o modelo —
não sobre o humor de quem digitou o prompt naquele dia.

As métricas automáticas (repetição, distinct-n, parada em EOS) não
substituem leitura humana; elas só flagrantemente apontam degeneração.
O julgamento de qualidade continua sendo ler as respostas lado a lado
no relatório Markdown gerado por ``scripts/compare_checkpoints.py``.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

VALID_MODES = ("base", "chat", "both")


@dataclass(frozen=True)
class EvalPrompt:
    """Um prompt da suíte fixa."""

    id: str
    category: str
    mode: str  # "base" (continuação), "chat" (instrução) ou "both"
    base_prompt: str = ""
    chat_prompt: str = ""
    reference: str = ""  # nota do que uma boa resposta contém (leitura humana)

    def prompt_for(self, mode: str) -> str:
        if mode == "base":
            return self.base_prompt or self.chat_prompt
        if mode == "chat":
            return self.chat_prompt or self.base_prompt
        raise ValueError(f"Modo desconhecido: {mode!r} (use 'base' ou 'chat')")


def load_eval_prompts(path: Path) -> list[EvalPrompt]:
    """Carrega e valida a suíte JSONL (um objeto por linha)."""
    prompts: list[EvalPrompt] = []
    seen_ids: set[str] = set()
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        prompt = EvalPrompt(
            id=str(row.get("id", "")).strip(),
            category=str(row.get("category", "")).strip(),
            mode=str(row.get("mode", "")).strip(),
            base_prompt=str(row.get("base_prompt", "")).strip(),
            chat_prompt=str(row.get("chat_prompt", "")).strip(),
            reference=str(row.get("reference", "")).strip(),
        )
        if not prompt.id or not prompt.category:
            raise ValueError(f"{path}:{lineno}: 'id' e 'category' são obrigatórios")
        if prompt.id in seen_ids:
            raise ValueError(f"{path}:{lineno}: id duplicado {prompt.id!r}")
        if prompt.mode not in VALID_MODES:
            raise ValueError(
                f"{path}:{lineno}: mode {prompt.mode!r} inválido (use {VALID_MODES})"
            )
        if prompt.mode in ("base", "both") and not prompt.base_prompt:
            raise ValueError(f"{path}:{lineno}: mode={prompt.mode} exige 'base_prompt'")
        if prompt.mode in ("chat", "both") and not prompt.chat_prompt:
            raise ValueError(f"{path}:{lineno}: mode={prompt.mode} exige 'chat_prompt'")
        seen_ids.add(prompt.id)
        prompts.append(prompt)
    if not prompts:
        raise ValueError(f"Suíte vazia: {path}")
    return prompts


def filter_prompts(prompts: list[EvalPrompt], mode: str) -> list[EvalPrompt]:
    """Prompts aplicáveis ao modo ('base', 'chat' ou 'all')."""
    if mode == "all":
        return list(prompts)
    if mode not in ("base", "chat"):
        raise ValueError(f"Modo desconhecido: {mode!r} (use 'base', 'chat' ou 'all')")
    return [p for p in prompts if p.mode in (mode, "both")]


_WORD_RE = re.compile(r"[0-9A-Za-zÀ-ÖØ-öø-ÿ]+")


def _ngrams(words: list[str], n: int) -> list[tuple[str, ...]]:
    return [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]


def text_metrics(text: str) -> dict[str, float | int]:
    """Métricas automáticas baratas de degeneração/repetição de uma geração."""
    words = [w.lower() for w in _WORD_RE.findall(text)]
    bigrams = _ngrams(words, 2)
    fourgrams = _ngrams(words, 4)
    distinct_2 = len(set(bigrams)) / len(bigrams) if bigrams else 0.0
    if fourgrams:
        counts = Counter(fourgrams)
        repeated = sum(c - 1 for c in counts.values() if c > 1)
        repeated_4gram_rate = repeated / len(fourgrams)
    else:
        repeated_4gram_rate = 0.0
    return {
        "words": len(words),
        "chars": len(text),
        "distinct_2": round(distinct_2, 4),
        "repeated_4gram_rate": round(repeated_4gram_rate, 4),
    }


def summarize_results(results: list[dict[str, Any]]) -> dict[str, dict[str, float | int]]:
    """Agrega métricas por modelo (médias sobre os prompts gerados)."""
    by_model: dict[str, list[dict[str, Any]]] = {}
    for row in results:
        by_model.setdefault(str(row["model"]), []).append(row)
    summary: dict[str, dict[str, float | int]] = {}
    for model, rows in by_model.items():
        n = len(rows)
        summary[model] = {
            "prompts": n,
            "mean_words": round(sum(r["metrics"]["words"] for r in rows) / n, 1),
            "mean_distinct_2": round(sum(r["metrics"]["distinct_2"] for r in rows) / n, 4),
            "mean_repeated_4gram_rate": round(
                sum(r["metrics"]["repeated_4gram_rate"] for r in rows) / n, 4
            ),
            "eos_stop_rate": round(sum(1 for r in rows if r["stopped_eos"]) / n, 4),
        }
    return summary


def render_markdown_report(
    results: list[dict[str, Any]],
    *,
    title: str = "Comparação de checkpoints — Mnemosine",
) -> str:
    """Relatório Markdown lado a lado, pronto para leitura humana."""
    summary = summarize_results(results)
    lines: list[str] = [f"# {title}", ""]
    lines.append("## Resumo automático")
    lines.append("")
    lines.append(
        "| Modelo | Prompts | Palavras (média) | distinct-2 | "
        "4-gramas repetidos | Parou em EOS |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|")
    for model, stats in summary.items():
        lines.append(
            f"| {model} | {stats['prompts']} | {stats['mean_words']} | "
            f"{stats['mean_distinct_2']} | {stats['mean_repeated_4gram_rate']} | "
            f"{stats['eos_stop_rate']} |"
        )
    lines.append("")
    lines.append(
        "> distinct-2 alto e 4-gramas repetidos perto de 0 indicam pouca "
        "degeneração. Qualidade factual/estilo se julga lendo abaixo."
    )
    lines.append("")

    prompt_ids: list[str] = []
    for row in results:
        if row["prompt_id"] not in prompt_ids:
            prompt_ids.append(row["prompt_id"])
    for prompt_id in prompt_ids:
        rows = [r for r in results if r["prompt_id"] == prompt_id]
        first = rows[0]
        lines.append(f"## {prompt_id} ({first['category']}, modo {first['mode']})")
        lines.append("")
        lines.append(f"**Prompt:** {first['prompt']}")
        if first.get("reference"):
            lines.append("")
            lines.append(f"**Referência:** {first['reference']}")
        for row in rows:
            lines.append("")
            lines.append(
                f"### {row['model']} — {row['decoding']} "
                f"({row['generated_tokens']} tokens, EOS={row['stopped_eos']})"
            )
            lines.append("")
            lines.append(row["generation"].strip() or "_(geração vazia)_")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
