"""Sugere casos novos para a suíte do agente a partir do uso real (escalations.jsonl).

Não altera `eval/agente_pt.jsonl`: grava um arquivo de **candidatos** para revisão humana.
Cada candidato vem com a categoria e a rota que o código conseguiu adivinhar, e com a
resposta do professor (Gemini/Qwen) como referência. Você confere, preenche o gabarito dos
casos locais (`resposta_contem`), apaga o campo `revisar` e cola na suíte.

Registros com `private=true` (usaram nota pessoal) ficam de fora por padrão: a suíte é
versionada no git e não deve carregar dado pessoal.

Uso:
    uv run python scripts/build_agent_suite.py \
        --log runs/332m/flywheel/escalations.jsonl \
        --output runs/eval-agente/candidatos.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from mnemosine.agents.router import is_math_question, should_pre_escalate
from mnemosine.eval.agent_suite import load_agent_suite


def _chave(texto: str) -> str:
    decomposed = unicodedata.normalize("NFKD", texto.lower())
    sem_acento = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\W+", " ", sem_acento).strip()


def _slug(texto: str, limite: int = 40) -> str:
    return _chave(texto).replace(" ", "-")[:limite].strip("-") or "caso"


def sugerir_casos(
    registros: list[dict[str, Any]],
    perguntas_existentes: set[str],
    incluir_privados: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Transforma registros do flywheel em candidatos (sem duplicar a suíte nem entre si)."""
    vistos = set(perguntas_existentes)
    candidatos: list[dict[str, Any]] = []
    stats = {"lidos": 0, "privados": 0, "duplicados": 0, "candidatos": 0}
    for row in registros:
        stats["lidos"] += 1
        pergunta = str(row.get("prompt") or "").strip()
        if not pergunta:
            continue
        if row.get("private") and not incluir_privados:
            stats["privados"] += 1
            continue
        chave = _chave(pergunta)
        if chave in vistos:
            stats["duplicados"] += 1
            continue
        vistos.add(chave)

        if should_pre_escalate(pergunta):
            categoria, esperado = "codigo", "escalar"
        elif is_math_question(pergunta):
            categoria, esperado = "conta", "local"
        else:
            categoria, esperado = "fora_da_base", "escalar"

        candidato: dict[str, Any] = {
            "tipo": "caso",
            "id": f"uso-{_slug(pergunta)}",
            "categoria": categoria,
            "pergunta": pergunta,
            "esperado": esperado,
            "revisar": {
                "motivo_da_escalada": row.get("escalation_reason"),
                "resposta_professor": str(row.get("response") or "")[:400],
                "resposta_local": row.get("rejected"),
                "provedor": row.get("provider"),
                "aviso": (
                    "confira categoria e rota; caso local precisa de resposta_contem"
                    + ("; USA NOTA PESSOAL" if row.get("private") else "")
                ),
            },
        }
        if esperado == "local":
            candidato["resposta_contem"] = []
        candidatos.append(candidato)
        stats["candidatos"] += 1
    return candidatos, stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Sugere casos para eval/agente_pt.jsonl.")
    parser.add_argument("--log", type=Path, required=True, help="escalations.jsonl do flywheel.")
    parser.add_argument("--suite", type=Path, default=Path("eval/agente_pt.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("runs/eval-agente/candidatos.jsonl"))
    parser.add_argument("--incluir-privados", action="store_true")
    args = parser.parse_args()

    registros = [
        json.loads(linha)
        for linha in args.log.read_text(encoding="utf-8").splitlines()
        if linha.strip()
    ]
    _, casos = load_agent_suite(args.suite)
    existentes = {_chave(c.pergunta) for c in casos}
    candidatos, stats = sugerir_casos(registros, existentes, args.incluir_privados)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for c in candidatos:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(
        f"{stats['candidatos']} candidato(s) em {args.output} "
        f"({stats['lidos']} lidos, {stats['duplicados']} já na suíte ou repetidos, "
        f"{stats['privados']} privados ignorados)"
    )


if __name__ == "__main__":
    main()
