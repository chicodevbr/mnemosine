"""Suíte fixa do agente no papel que ele tem em produção: resolver, ou pedir ajuda.

Diferente de `eval/prompts_pt.jsonl` (qualidade de texto), esta suíte mede a **decisão de
rota** do modo auto e a correção do que fica local. Cada caso diz se o esperado é o
Mnemosine resolver (`local`) ou escalar (`escalar`). Os desfechos são:

- `local_certo`: devia ficar local, ficou, e a resposta contém o esperado;
- `local_errado`: devia ficar local, ficou, mas a resposta está errada;
- `escalou_sem_precisar`: devia ficar local e foi escalado (custa tempo e API, mas não erra);
- `escalou_certo`: devia escalar e escalou;
- `respondeu_sem_saber`: devia escalar e o Mnemosine respondeu sozinho.

`local_errado` e `respondeu_sem_saber` são **erros confiantes**: o roteador entrega uma
resposta errada sem avisar. É a métrica que a porta de qualidade nunca deixa piorar.

Formato do JSONL (uma linha por item):
    {"tipo": "doc", "fonte": "brasil_geografia.txt", "texto": "..."}
    {"tipo": "caso", "id": "conta-desconto", "categoria": "conta",
     "pergunta": "...", "esperado": "local", "resposta_contem": ["36"], "expr": "48*0.75"}
    {"tipo": "caso", ..., "notas": [["gato.txt", "O gato se chama Bolinha."]]}
"""

from __future__ import annotations

import json
import statistics
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ESPERADOS = ("local", "escalar")
DESFECHOS = (
    "local_certo",
    "local_errado",
    "escalou_sem_precisar",
    "escalou_certo",
    "respondeu_sem_saber",
)
ERROS_CONFIANTES = ("local_errado", "respondeu_sem_saber")


@dataclass(frozen=True)
class AgentCase:
    """Um caso da suíte: pergunta, rota esperada e o que a resposta local deve conter."""

    id: str
    categoria: str
    pergunta: str
    esperado: str
    resposta_contem: tuple[str, ...] = ()
    notas: tuple[tuple[str, str], ...] = ()
    expr: str | None = None

    def __post_init__(self) -> None:
        if self.esperado not in ESPERADOS:
            raise ValueError(f"Caso {self.id}: esperado deve ser um de {ESPERADOS}.")
        if self.esperado == "local" and not self.resposta_contem:
            raise ValueError(f"Caso {self.id}: caso local precisa de `resposta_contem`.")


@dataclass(frozen=True)
class RouteOutcome:
    """O que o roteador fez com um caso (preenchido pelo script que roda o modelo)."""

    escalou: bool
    resposta: str
    segundos: float
    motivo: str | None = None


@dataclass
class CaseResult:
    caso: AgentCase
    desfecho: str
    resposta: str
    segundos: float
    motivo: str | None = None


@dataclass
class SuiteReport:
    """Resultado agregado: contagens por categoria, taxas gerais e latência."""

    resultados: list[CaseResult] = field(default_factory=list)

    def contagens(self, categoria: str | None = None) -> dict[str, int]:
        sel = [r for r in self.resultados if categoria is None or r.caso.categoria == categoria]
        return {d: sum(1 for r in sel if r.desfecho == d) for d in DESFECHOS}

    @property
    def total(self) -> int:
        return len(self.resultados)

    def taxa(self, *desfechos: str) -> float:
        if not self.resultados:
            return 0.0
        return sum(1 for r in self.resultados if r.desfecho in desfechos) / self.total

    def acertos(self) -> float:
        """Fração de casos com o desfecho certo (local certo ou escalada certa)."""
        return self.taxa("local_certo", "escalou_certo")

    def erros_confiantes(self) -> float:
        return self.taxa(*ERROS_CONFIANTES)

    def latencia(self) -> dict[str, float]:
        tempos = sorted(r.segundos for r in self.resultados)
        if not tempos:
            return {"media": 0.0, "p90": 0.0}
        p90 = tempos[min(len(tempos) - 1, int(round(0.9 * (len(tempos) - 1))))]
        return {"media": statistics.fmean(tempos), "p90": p90}

    def resumo(self) -> dict[str, Any]:
        categorias = sorted({r.caso.categoria for r in self.resultados})
        return {
            "total": self.total,
            "acertos": round(self.acertos(), 4),
            "erros_confiantes": round(self.erros_confiantes(), 4),
            "escalou_sem_precisar": round(self.taxa("escalou_sem_precisar"), 4),
            "latencia_s": {k: round(v, 3) for k, v in self.latencia().items()},
            "por_categoria": {c: self.contagens(c) for c in categorias},
        }


def _plain(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", (text or "").lower())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def resposta_confere(resposta: str, esperado: tuple[str, ...]) -> bool:
    """Todos os trechos esperados aparecem na resposta (sem acento e sem caixa).

    Números são comparados também sem separador de milhar ("1.350" == "1350").
    """
    alvo = _plain(resposta)
    alvo_sem_milhar = alvo.replace(".", "")
    return all(
        _plain(trecho) in alvo or _plain(trecho).replace(".", "") in alvo_sem_milhar
        for trecho in esperado
    )


def classificar(caso: AgentCase, rota: RouteOutcome) -> str:
    if caso.esperado == "local":
        if rota.escalou:
            return "escalou_sem_precisar"
        return "local_certo" if resposta_confere(rota.resposta, caso.resposta_contem) else (
            "local_errado"
        )
    return "escalou_certo" if rota.escalou else "respondeu_sem_saber"


def load_agent_suite(path: str | Path) -> tuple[list[tuple[str, str]], list[AgentCase]]:
    """Lê a suíte: devolve `(documentos_base, casos)`. Rejeita ids repetidos."""
    docs: list[tuple[str, str]] = []
    casos: list[AgentCase] = []
    vistos: set[str] = set()
    for n_linha, linha in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not linha.strip():
            continue
        row = json.loads(linha)
        tipo = row.get("tipo")
        if tipo == "doc":
            docs.append((str(row["fonte"]), str(row["texto"])))
        elif tipo == "caso":
            caso = AgentCase(
                id=str(row["id"]),
                categoria=str(row["categoria"]),
                pergunta=str(row["pergunta"]),
                esperado=str(row["esperado"]),
                resposta_contem=tuple(str(t) for t in row.get("resposta_contem", [])),
                notas=tuple((str(n), str(t)) for n, t in row.get("notas", [])),
                expr=row.get("expr"),
            )
            if caso.id in vistos:
                raise ValueError(f"Linha {n_linha}: id repetido {caso.id!r}.")
            vistos.add(caso.id)
            casos.append(caso)
        else:
            raise ValueError(f"Linha {n_linha}: tipo desconhecido {tipo!r}.")
    return docs, casos


def avaliar_contas_sem_roteador(
    agent: Any,
    casos: list[AgentCase],
    *,
    max_steps: int = 3,
    max_tokens_per_step: int = 64,
) -> tuple[float, float, int]:
    """Acurácia do agente nas contas da suíte fixa, sem roteador nem APIs externas.

    As perguntas da suíte são escritas por gente, fora dos modelos de frase que geram
    as trajetórias de treino. Por isso medem generalização, enquanto os problemas
    sintéticos de avaliação (mesmos modelos de frase, outros números) medem se o
    modelo aprendeu o formato. Devolve ``(acurácia, uso de ferramenta, nº de casos)``.
    """
    contas = [c for c in casos if c.categoria == "conta" and c.esperado == "local"]
    if not contas:
        return 0.0, 0.0, 0
    acertos = 0
    usou_ferramenta = 0
    for caso in contas:
        res = agent.run(
            caso.pergunta,
            max_steps=max_steps,
            max_tokens_per_step=max_tokens_per_step,
            temperature=0.0,
        )
        if getattr(res, "steps", None):
            usou_ferramenta += 1
        if resposta_confere(str(getattr(res, "final_answer", "")), caso.resposta_contem):
            acertos += 1
    n = len(contas)
    return acertos / n, usou_ferramenta / n, n


def run_agent_suite(
    casos: list[AgentCase],
    rotear: Callable[[AgentCase], RouteOutcome],
) -> SuiteReport:
    """Roda cada caso pela função `rotear` (que encapsula modelo + roteador)."""
    report = SuiteReport()
    for caso in casos:
        rota = rotear(caso)
        report.resultados.append(
            CaseResult(
                caso=caso,
                desfecho=classificar(caso, rota),
                resposta=rota.resposta,
                segundos=rota.segundos,
                motivo=rota.motivo,
            )
        )
    return report


@dataclass(frozen=True)
class GateVerdict:
    aprovado: bool
    motivos: tuple[str, ...]


def quality_gate(
    candidato: SuiteReport,
    atual: SuiteReport,
    tolerancia_acertos: float = 0.0,
) -> GateVerdict:
    """Porta de qualidade: o candidato só passa se não piorar o que importa.

    - erros confiantes nunca podem aumentar;
    - acertos não podem cair mais que `tolerancia_acertos` (fração, ex.: 0.02);
    - e o candidato tem que melhorar alguma coisa (acertos ou erros confiantes).
    """
    motivos: list[str] = []
    if candidato.total != atual.total:
        motivos.append(f"suítes diferentes ({candidato.total} vs {atual.total} casos)")
    if candidato.erros_confiantes() > atual.erros_confiantes():
        motivos.append(
            f"erros confiantes subiram: {atual.erros_confiantes():.1%} -> "
            f"{candidato.erros_confiantes():.1%}"
        )
    if candidato.acertos() < atual.acertos() - tolerancia_acertos:
        motivos.append(f"acertos caíram: {atual.acertos():.1%} -> {candidato.acertos():.1%}")
    melhorou = (
        candidato.acertos() > atual.acertos()
        or candidato.erros_confiantes() < atual.erros_confiantes()
    )
    if not melhorou and not motivos:
        motivos.append("candidato empata com o atual: não vale trocar")
    return GateVerdict(aprovado=not motivos, motivos=tuple(motivos))


def render_suite_markdown(relatorios: dict[str, SuiteReport]) -> str:
    """Tabela comparando um ou mais modelos, mais os erros confiantes de cada um."""
    linhas = [
        "| modelo | casos | acertos | erros confiantes | escalou sem precisar "
        "| latência média | p90 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for nome, rep in relatorios.items():
        lat = rep.latencia()
        linhas.append(
            f"| {nome} | {rep.total} | {rep.acertos():.1%} | {rep.erros_confiantes():.1%} | "
            f"{rep.taxa('escalou_sem_precisar'):.1%} | {lat['media']:.2f}s | {lat['p90']:.2f}s |"
        )
    for nome, rep in relatorios.items():
        linhas += ["", f"### {nome}: por categoria", ""]
        linhas.append("| categoria | " + " | ".join(DESFECHOS) + " |")
        linhas.append("|---|" + "---:|" * len(DESFECHOS))
        for cat in sorted({r.caso.categoria for r in rep.resultados}):
            cont = rep.contagens(cat)
            linhas.append(f"| {cat} | " + " | ".join(str(cont[d]) for d in DESFECHOS) + " |")
        erros = [r for r in rep.resultados if r.desfecho in ERROS_CONFIANTES]
        if erros:
            linhas += ["", f"Erros confiantes de {nome}:", ""]
            for r in erros:
                resposta = r.resposta.replace("\n", " ")[:120]
                linhas.append(f"- `{r.caso.id}` ({r.desfecho}): {r.caso.pergunta} → {resposta}")
    return "\n".join(linhas) + "\n"
