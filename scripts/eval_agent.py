"""Roda a suíte fixa do agente (eval/agente_pt.jsonl) e compara modelos.

Mede o que importa no Mac mini: quantas perguntas o Mnemosine resolve certo sozinho,
quantas ele erra sem avisar (erros confiantes), quantas escala sem precisar e a latência.
O roteador é o mesmo do app (modo auto, mesmos limites de busca); o Gemini é trocado por
um registrador que só anota a escalada, então nada sai para a rede e não gasta API.

Uso (um modelo):
    uv run python scripts/eval_agent.py \
        --model atual=runs/332m/tool_agent_int8.pt --tokenizer runs/332m/tokenizer.json

Porta de qualidade (o candidato só passa se não piorar os erros confiantes):
    uv run python scripts/eval_agent.py --tokenizer runs/332m/tokenizer.json \
        --model atual=runs/332m/tool_agent_int8.pt \
        --model candidato=runs/flywheel/ciclo-01/tool_agent_best.pt --gate
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from mnemosine.agents import (
    HybridRouter,
    MnemosineLocalProvider,
    ToolAgent,
    ToolRegistry,
    agent_protocol_from_payload,
    make_bm25_search_tool,
    make_calc_tool,
)
from mnemosine.eval.agent_suite import (
    AgentCase,
    RouteOutcome,
    SuiteReport,
    load_agent_suite,
    quality_gate,
    render_suite_markdown,
    run_agent_suite,
)
from mnemosine.quant import optimize_for_cpu_inference
from mnemosine.rag import BM25Retriever
from mnemosine.tokenizer import BPETokenizer
from mnemosine.train import load_checkpoint
from mnemosine.utils import get_device, seed_everything


class _RegistraEscalada:
    """Faz o papel do Gemini: está "configurado" e só devolve um marcador."""

    name = "externo"
    label = "externo (registrado, sem chamada)"
    model_name = "externo"
    is_configured = True

    def ask(self, question: str, context_snippets: list[tuple[str, str]] | None = None) -> str:
        return "[escalado]"


def _parse_model(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        path = Path(spec)
        return path.stem, path
    name, path = spec.split("=", 1)
    return name, Path(path)


def avaliar_modelo(
    checkpoint: Path,
    tokenizer_path: Path,
    docs: list[tuple[str, str]],
    casos: list[AgentCase],
    cpu_backend: str,
    device_name: str,
) -> SuiteReport:
    device = get_device(device_name)
    tokenizer = BPETokenizer.load(tokenizer_path)
    model, payload = load_checkpoint(checkpoint, device=device)
    model, _ = optimize_for_cpu_inference(model, backend=cpu_backend)
    agent = ToolAgent(
        model=model,
        tokenizer=tokenizer,
        registry=ToolRegistry([make_calc_tool()]),
        device=device,
        protocol=agent_protocol_from_payload(payload),
    )
    print(f"  protocolo do agente: {agent.protocol}", flush=True)

    def rotear(caso: AgentCase) -> RouteOutcome:
        base = list(docs) + list(caso.notas)
        retriever = BM25Retriever.from_texts(base, max_chars=400, overlap=50)
        # Mesmos limites do app (spaces/mnemosine/app.py)
        agent.registry = ToolRegistry(
            [make_calc_tool(), make_bm25_search_tool(retriever, top_k=1, min_score=0.5)]
        )

        def retrieve(question: str) -> list[tuple[str, str]]:
            hits = retriever.search(question, top_k=2)
            return [(c.source, c.text) for c, s in hits if s >= 0.5]

        router = HybridRouter(
            mnemosine=MnemosineLocalProvider(
                agent=agent, max_steps=3, max_tokens_per_step=90, temperature=0.0
            ),
            gemini=_RegistraEscalada(),  # type: ignore[arg-type]
            retriever_fn=retrieve,
        )
        t0 = time.perf_counter()
        res = router.route(
            caso.pergunta, mode="auto", private_docs={n for n, _ in caso.notas}
        )
        return RouteOutcome(
            escalou=res.provider != "mnemosine",
            resposta=res.answer,
            segundos=time.perf_counter() - t0,
            motivo=res.escalation_reason,
        )

    return run_agent_suite(casos, rotear)


def main() -> int:
    parser = argparse.ArgumentParser(description="Suíte fixa do agente Mnemosine (rota + acerto).")
    parser.add_argument("--model", action="append", required=True, help="nome=checkpoint.pt")
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--suite", type=Path, default=Path("eval/agente_pt.jsonl"))
    parser.add_argument("--cpu-backend", default="auto")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/eval-agente"))
    parser.add_argument(
        "--gate",
        action="store_true",
        help="Com 2 modelos (atual, candidato): aplica a porta de qualidade; sai com código 1 "
        "se o candidato não passar.",
    )
    parser.add_argument("--tolerancia-acertos", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    docs, casos = load_agent_suite(args.suite)
    print(f"Suíte: {len(casos)} casos, {len(docs)} documentos na base")

    relatorios: dict[str, SuiteReport] = {}
    for spec in args.model:
        nome, ckpt = _parse_model(spec)
        print(f"\n== {nome} ({ckpt})", flush=True)
        relatorios[nome] = avaliar_modelo(
            ckpt, args.tokenizer, docs, casos, args.cpu_backend, args.device
        )
        print(json.dumps(relatorios[nome].resumo(), ensure_ascii=False, indent=2))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    markdown = render_suite_markdown(relatorios)
    resumo: dict[str, Any] = {nome: rep.resumo() for nome, rep in relatorios.items()}

    codigo_saida = 0
    if args.gate:
        if len(relatorios) != 2:
            parser.error("--gate precisa de exatamente 2 modelos: atual e candidato, nessa ordem.")
        (nome_atual, atual), (nome_cand, cand) = list(relatorios.items())
        veredito = quality_gate(cand, atual, tolerancia_acertos=args.tolerancia_acertos)
        resumo["porta_de_qualidade"] = {
            "aprovado": veredito.aprovado,
            "motivos": list(veredito.motivos),
        }
        status = "APROVADO" if veredito.aprovado else "REPROVADO"
        markdown += f"\n## Porta de qualidade: {nome_cand} vs {nome_atual}: **{status}**\n"
        for motivo in veredito.motivos:
            markdown += f"- {motivo}\n"
        codigo_saida = 0 if veredito.aprovado else 1

    (args.output_dir / "relatorio.md").write_text(markdown, encoding="utf-8")
    (args.output_dir / "resumo.json").write_text(
        json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n" + markdown)
    print(f"Relatório em {args.output_dir / 'relatorio.md'}")
    return codigo_saida


if __name__ == "__main__":
    sys.exit(main())
