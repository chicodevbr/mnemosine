"""Agrega o log do flywheel do Mnemosine (escalations.jsonl).

Fecha o buraco apontado no roteiro do primeiro ciclo: medir, sem grep,
a fração resolvida localmente vs. escalada, por provedor, e quantos
exemplos aprovados (verified=true) já existem rumo ao próximo ciclo.

Uso:
    uv run python scripts/flywheel_stats.py \
        --log runs/332m/flywheel/escalations.jsonl
    uv run python scripts/flywheel_stats.py --log ... --dias 7
    uv run python scripts/flywheel_stats.py --log ... --json

Somente leitura: nunca escreve no log. Linhas inválidas são contadas
e ignoradas, nunca derrubam a agregação. Campos lidos (todos opcionais,
ausência vira "desconhecido"): escalated, verified, provider, source,
rating, failover, e timestamp/ts/created_at/date para o filtro --dias.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path


def parse_ts(record: dict) -> datetime | None:
    for key in ("timestamp", "ts", "created_at", "date"):
        value = record.get(key)
        if isinstance(value, (int, float)):
            return datetime.fromtimestamp(value, tz=timezone.utc)
        if isinstance(value, str) and value:
            try:
                parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
            except ValueError:
                continue
            return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
    return None


def aggregate(records: list[dict], invalid: int, meta_aprovados: int) -> dict:
    total = len(records)
    escalated = sum(1 for r in records if r.get("escalated") is True)
    verified = sum(1 for r in records if r.get("verified") is True)
    by_provider = Counter(
        str(r.get("provider") or "desconhecido")
        for r in records
        if r.get("escalated") is True
    )
    return {
        "total": total,
        "linhas_invalidas": invalid,
        "resolvidos_localmente": total - escalated,
        "escalados": escalated,
        "fracao_local": round((total - escalated) / total, 4) if total else None,
        "aprovados_verified": verified,
        "meta_aprovados": meta_aprovados,
        "faltam_para_meta": max(0, meta_aprovados - verified),
        "escalados_por_provedor": dict(by_provider.most_common()),
        "failovers": sum(1 for r in records if r.get("failover")),
        "por_source": dict(
            Counter(str(r.get("source") or "desconhecido") for r in records).most_common()
        ),
        "rating_1": sum(1 for r in records if r.get("rating") == 1),
    }


def render(stats: dict, dias: int | None) -> str:
    janela = f"últimos {dias} dias" if dias else "log inteiro"
    if not stats["total"]:
        return f"Flywheel ({janela}): nenhum registro válido ainda."
    pct = f"{stats['fracao_local'] * 100:.1f}%".replace(".", ",")
    lines = [
        f"Flywheel ({janela}): {stats['total']} registros",
        f"  resolvidos localmente: {stats['resolvidos_localmente']} ({pct})",
        f"  escalados: {stats['escalados']}",
    ]
    for provider, count in stats["escalados_por_provedor"].items():
        lines.append(f"    {provider}: {count}")
    if stats["failovers"]:
        lines.append(f"  failovers: {stats['failovers']}")
    lines.append(
        f"  aprovados (verified=true): {stats['aprovados_verified']}"
        f" de {stats['meta_aprovados']} da meta"
        + (f" — faltam {stats['faltam_para_meta']}" if stats["faltam_para_meta"] else " — meta batida 🎉")
    )
    if stats["linhas_invalidas"]:
        lines.append(f"  linhas inválidas ignoradas: {stats['linhas_invalidas']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Estatísticas do log do flywheel.")
    parser.add_argument("--log", type=Path, required=True, help="caminho do escalations.jsonl")
    parser.add_argument("--dias", type=int, default=None, help="só registros dos últimos N dias")
    parser.add_argument("--meta-aprovados", type=int, default=30,
                        help="meta de verified=true pro próximo ciclo (default: 30)")
    parser.add_argument("--json", action="store_true", help="saída em JSON")
    args = parser.parse_args(argv)

    if not args.log.exists():
        print(f"log não encontrado: {args.log}", file=sys.stderr)
        return 2

    cutoff = (
        datetime.now(timezone.utc) - timedelta(days=args.dias)
        if args.dias
        else None
    )
    records, invalid = [], 0
    for line in args.log.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            invalid += 1
            continue
        if not isinstance(record, dict):
            invalid += 1
            continue
        if cutoff is not None:
            ts = parse_ts(record)
            if ts is None or ts < cutoff:
                continue
        records.append(record)

    stats = aggregate(records, invalid, args.meta_aprovados)
    print(json.dumps(stats, ensure_ascii=False, indent=2) if args.json
          else render(stats, args.dias))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
