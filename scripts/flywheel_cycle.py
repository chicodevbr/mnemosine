"""Prepara um ciclo do flywheel: registros aprovados -> trajetórias para o treino do agente.

O ciclo completo (veja docs/ciclo-flywheel.md):
1. **preparar** (este script, no Mac mini, sem GPU): lê o escalations.jsonl, fica só com o
   que você aprovou e gera as trajetórias do protocolo escalar-v1;
2. **treinar** (Colab): LoRA candidato com `train_tool_agent.py --extra-trajetorias ...`;
3. **porta de qualidade**: `eval_agent.py --gate` compara candidato e modelo atual;
4. **trocar**: só se a porta aprovar, e por decisão sua.

Por padrão só entram registros que você confirmou (`verified=true`: botão 👍 ou correção).
`--aceitar-rating` inclui também o que o logger aprova sozinho (respostas do Gemini).

Uso:
    uv run python scripts/flywheel_cycle.py \
        --log runs/332m/flywheel/escalations.jsonl \
        --output-dir runs/332m/flywheel/ciclo-01
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from mnemosine.agents import (
    AGENT_PROTOCOL_ESCALAR,
    ToolRegistry,
    make_bm25_search_tool,
    make_calc_tool,
    save_trajectories_jsonl,
)
from mnemosine.agents.flywheel import records_to_trajectories
from mnemosine.eval.agent_suite import load_agent_suite
from mnemosine.eval.suite import filter_prompts, load_eval_prompts
from mnemosine.rag import BM25Retriever


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepara um ciclo do flywheel do agente.")
    parser.add_argument("--log", type=Path, required=True, help="escalations.jsonl")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--suite",
        type=Path,
        default=Path("eval/agente_pt.jsonl"),
        help="Suíte do agente: suas perguntas ficam fora do treino e seus documentos são a "
        "base usada nas buscas (a mesma do app).",
    )
    parser.add_argument("--prompts-chat", type=Path, default=Path("eval/prompts_pt.jsonl"))
    parser.add_argument(
        "--aceitar-rating",
        action="store_true",
        help="Aceita também registros com rating>0 sem verified (Gemini aprovado sozinho).",
    )
    parser.add_argument(
        "--minimo",
        type=int,
        default=20,
        help="Abaixo disso o ciclo não vale um treino: avisa e não grava trajetórias.",
    )
    args = parser.parse_args()

    rows = [
        json.loads(linha)
        for linha in args.log.read_text(encoding="utf-8").splitlines()
        if linha.strip()
    ]
    docs, casos = load_agent_suite(args.suite)
    excluir = {c.pergunta for c in casos}
    if args.prompts_chat.is_file():
        chat = filter_prompts(load_eval_prompts(args.prompts_chat), "chat")
        excluir |= {p.prompt_for("chat") for p in chat}

    retriever = BM25Retriever.from_texts(docs, max_chars=400, overlap=50)
    registry = ToolRegistry(
        [make_calc_tool(), make_bm25_search_tool(retriever, top_k=1, min_score=0.5)]
    )
    trajs, stats = records_to_trajectories(
        rows, registry, exclude_questions=excluir, accept_rating=args.aceitar_rating
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    resumo = {"trajetorias": len(trajs), **stats.as_dict()}
    (args.output_dir / "resumo.json").write_text(
        json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if stats.contas:
        (args.output_dir / "contas_para_revisar.txt").write_text(
            "\n".join(stats.contas) + "\n", encoding="utf-8"
        )

    print(json.dumps(resumo, ensure_ascii=False, indent=2))
    if len(trajs) < args.minimo:
        print(
            f"\nSó {len(trajs)} trajetória(s) aprovada(s) (mínimo {args.minimo}). "
            "Aprove mais respostas no app (botão 👍) antes de treinar. Nada foi gravado."
        )
        return

    destino = args.output_dir / "trajetorias.jsonl"
    save_trajectories_jsonl(trajs, destino, protocol=AGENT_PROTOCOL_ESCALAR)
    print(
        f"\n{len(trajs)} trajetória(s) em {destino}\n"
        "Próximo passo (Colab, GPU):\n"
        "  python -u scripts/train_tool_agent.py --checkpoint <agente atual em fp32> \\\n"
        "      --tokenizer <tokenizer.json> --output-dir <ciclo>/candidato \\\n"
        "      --protocol escalar-v1 --use-lora --epochs 2 \\\n"
        f"      --extra-trajetorias {destino}\n"
        "Depois: scripts/eval_agent.py --model atual=... --model candidato=... --gate"
    )


if __name__ == "__main__":
    main()
