"""Flywheel de aprendizado contínuo barato: feedback -> dataset -> LoRA.

O Mnemosine não aprende atualizando pesos a cada conversa (isso gera
esquecimento catastrófico e envenenamento fácil). Ele aprende em lote:

1. **Memória/RAG** (custo zero de GPU): fatos e correções entram num índice
   de busca e já valem na próxima resposta, sem tocar nos pesos.
2. **Feedback curado** (este módulo): correções do usuário, respostas de um
   modelo professor e trajetórias de ferramenta verificadas viram exemplos
   SFT, deduplicados e misturados com replay de exemplos antigos.
3. **LoRA periódico** (minutos de GPU): treina um adaptador candidato,
   avalia na suíte fixa e só promove se ganhar do atual — com rollback.

Formato de entrada (JSONL, um registro por linha)::

    {"prompt": "...", "response": "...", "source": "correction|teacher|tool|user",
     "rating": 1, "verified": true, "ts": "2026-12-23T20:00:00-03:00"}

Só entram registros aprovados: ``rating`` positivo ou ``verified=true``,
e nunca registros marcados com ``private=true`` (dado pessoal não vira treino).
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from mnemosine.posttrain.mixture import dedupe_examples, quality_filter
from mnemosine.posttrain.sft import SFTExample

APPROVED_SOURCES = ("correction", "teacher", "tool", "user", "self_verified")


def parse_feedback_record(row: dict[str, Any]) -> SFTExample | None:
    """Converte um registro de feedback aprovado em exemplo SFT (ou None)."""
    if row.get("private") is True:
        return None
    prompt = str(row.get("prompt") or "").strip()
    response = str(row.get("response") or row.get("chosen") or "").strip()
    if not prompt or not response:
        return None
    source = str(row.get("source") or "user").strip()
    if source not in APPROVED_SOURCES:
        return None
    rating = row.get("rating")
    approved = row.get("verified") is True or (
        isinstance(rating, (int, float)) and rating > 0
    )
    if not approved:
        return None
    return SFTExample(prompt=prompt, response=response)


def load_feedback_examples(path: Path) -> tuple[list[SFTExample], dict[str, int]]:
    """Lê um JSONL de feedback e devolve só os exemplos aprovados."""
    examples: list[SFTExample] = []
    total = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        total += 1
        ex = parse_feedback_record(json.loads(line))
        if ex is not None:
            examples.append(ex)
    return examples, {"records": total, "approved": len(examples)}


def build_flywheel_dataset(
    feedback: list[SFTExample],
    replay: list[SFTExample],
    *,
    replay_ratio: float = 1.0,
    seed: int = 42,
) -> tuple[list[SFTExample], dict[str, int]]:
    """Mistura feedback novo com replay antigo para não esquecer o SFT base.

    ``replay_ratio=1.0`` significa um exemplo antigo para cada exemplo novo.
    Sem replay, um LoRA treinado só em correções recentes degrada o resto —
    o erro clássico de aprendizado contínuo ingênuo.
    """
    if replay_ratio < 0:
        raise ValueError("replay_ratio deve ser >= 0")
    deduped, dedup_stats = dedupe_examples(feedback)
    filtered, filter_stats = quality_filter(deduped)
    rng = random.Random(seed)
    replay_pool = list(replay)
    rng.shuffle(replay_pool)
    n_replay = min(len(replay_pool), int(round(len(filtered) * replay_ratio)))
    combined = filtered + replay_pool[:n_replay]
    # Dedup final: replay pode repetir um prompt que o feedback corrigiu;
    # o feedback vem primeiro e vence.
    combined, _ = dedupe_examples(combined)
    rng.shuffle(combined)
    stats = {
        "feedback_in": len(feedback),
        "feedback_kept": len(filtered),
        "dropped_duplicates": dedup_stats["dropped_duplicates"],
        "replay_used": n_replay,
        "total": len(combined),
    }
    stats.update({k: v for k, v in filter_stats.items() if k.startswith("dropped_")})
    return combined, stats


def write_sft_jsonl(examples: list[SFTExample], path: Path) -> None:
    """Escreve exemplos no formato que ``scripts/sft_pt.py --jsonl`` consome."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(
                json.dumps(
                    {"prompt": ex.prompt, "response": ex.response}, ensure_ascii=False
                )
                + "\n"
            )
