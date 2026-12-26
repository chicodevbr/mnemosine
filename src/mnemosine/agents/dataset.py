"""Geração de trajetórias sintéticas de Tool Calling em PT-BR com observation loss masking.

Princípio fundamental de treinamento de agentes (Claude / GPT / Gemini):
Durante o SFT de tool calling, mascaramos (`IGNORE_INDEX = -100`) tanto o prompt
do usuário quanto os blocos `<obs>...</obs>` retornados pelas ferramentas. Assim o
modelo gasta 100% da capacidade aprendendo a:
1. Decidir qual ferramenta chamar e com quais argumentos (`<tool>...</tool>`);
2. Ler o resultado exato em `<obs>...</obs>` e concluir `<resposta>...</resposta>`.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

from mnemosine.agents.tools import ToolRegistry, safe_calc, sanitize_user_question
from mnemosine.posttrain.sft import IGNORE_INDEX, format_chat_prompt
from mnemosine.tokenizer.base import Tokenizer

# Protocolos do agente. O prompt faz parte do que o modelo aprendeu no treino, então um
# checkpoint treinado com um protocolo deve rodar com o mesmo prompt. O protocolo fica
# gravado no checkpoint (`extra.agent_protocol`); checkpoints antigos não têm o campo e
# usam o protocolo original.
AGENT_PROTOCOL_V0 = "resposta-v0"
AGENT_PROTOCOL_ESCALAR = "escalar-v1"
AGENT_PROTOCOLS = (AGENT_PROTOCOL_V0, AGENT_PROTOCOL_ESCALAR)

# Motivos que o agente aprende a escrever em <escalar>...</escalar>
ESCALATION_OUT_OF_BASE = "fora da base"
ESCALATION_COMPLEX_TASK = "tarefa complexa"
ESCALATION_REASONS = (ESCALATION_OUT_OF_BASE, ESCALATION_COMPLEX_TASK)


def _check_protocol(protocol: str) -> None:
    if protocol not in AGENT_PROTOCOLS:
        raise ValueError(f"Protocolo do agente desconhecido: {protocol!r} ({AGENT_PROTOCOLS}).")


def agent_protocol_from_payload(payload: dict[str, object]) -> str:
    """Protocolo gravado no checkpoint; ausente = protocolo original (`resposta-v0`)."""
    extra = payload.get("extra")
    protocol = AGENT_PROTOCOL_V0
    if isinstance(extra, dict) and extra.get("agent_protocol"):
        protocol = str(extra["agent_protocol"])
    _check_protocol(protocol)
    return protocol


def build_tool_prompt(
    question: str,
    registry: ToolRegistry,
    protocol: str = AGENT_PROTOCOL_V0,
) -> str:
    """Monta instrução de sistema compacta listando as ferramentas disponíveis.

    `resposta-v0` é o prompt original, idêntico ao usado no treino dos checkpoints atuais.
    `escalar-v1` acrescenta a saída `<escalar>motivo</escalar>` para pedir ajuda a um
    modelo maior em vez de inventar uma resposta.
    """
    _check_protocol(protocol)
    safe_q = sanitize_user_question(question)
    if protocol == AGENT_PROTOCOL_ESCALAR:
        regras = (
            "Se a pergunta pedir código ou um texto longo, escreva "
            f"<escalar>{ESCALATION_COMPLEX_TASK}</escalar>. Se a busca não trouxer a resposta "
            f"de um fato, escreva <escalar>{ESCALATION_OUT_OF_BASE}</escalar> em vez de "
            "inventar. Se envolver futuro, tempo real ou dado privado, admita que não possui "
            "essa informação em <resposta>...</resposta>."
        )
    else:
        regras = (
            "Se a busca não trouxer evidência suficiente ou envolver futuro, tempo real ou dado "
            "privado, admita que não possui essa informação em <resposta>...</resposta>."
        )
    return (
        "Você é um assistente em português com acesso às ferramentas:\n"
        f"{registry.describe()}\n"
        "Use <tool>nome(argumento)</tool> sempre que precisar calcular ou consultar fatos. "
        "Depois de ler <obs>...</obs>, escreva a resposta final em <resposta>...</resposta>. "
        f"{regras}\n\n"
        f"Pergunta: {safe_q}"
    )


@dataclass(frozen=True)
class ToolTrajectory:
    """Trajetória multi-passo composta por segmentos `(texto, calcular_loss)`."""

    question: str
    expected_answer: str
    segments: list[tuple[str, bool]]
    kind: str = "math"


def encode_masked_segments(
    segments: list[tuple[str, bool]],
    tokenizer: Tokenizer,
    max_length: int,
) -> tuple[list[int], list[int]]:
    """Codifica segmentos `(texto, compute_loss)` mascarando prompt e `<obs>...</obs>`."""
    full_ids: list[int] = []
    trainable: list[bool] = []

    for text, compute_loss in segments:
        seg_ids = tokenizer.encode(text)
        full_ids.extend(seg_ids)
        trainable.extend([compute_loss] * len(seg_ids))

    eos_id = tokenizer.special_tokens.get("<|eos|>")
    if eos_id is not None:
        full_ids.append(eos_id)
        trainable.append(True)

    full_ids = full_ids[: max_length + 1]
    trainable = trainable[: max_length + 1]
    if len(full_ids) < 2:
        raise ValueError("Trajetória produziu menos de 2 tokens.")

    input_ids = full_ids[:-1]
    targets = [
        tid if is_train else IGNORE_INDEX
        for tid, is_train in zip(full_ids[1:], trainable[1:], strict=True)
    ]
    return input_ids, targets


def generate_math_tool_trajectories(
    num_examples: int,
    registry: ToolRegistry,
    difficulty: str = "mixed",
    seed: int = 42,
    protocol: str = AGENT_PROTOCOL_V0,
) -> list[ToolTrajectory]:
    """Gera trajetórias verificáveis de 1 e 2 passos usando `<tool>calc(...)</tool>`."""
    rng = random.Random(seed)
    names = ["Ana", "Bruno", "Carla", "Diego", "Elena", "Felipe", "Julia", "Lucas", "Marina"]
    items = ["livros", "cadernos", "canetas", "maçãs", "figurinhas", "lápis", "moedas"]

    trajectories: list[ToolTrajectory] = []
    for _ in range(num_examples):
        level = difficulty if difficulty != "mixed" else rng.choice(["easy", "medium"])
        name = rng.choice(names)
        item = rng.choice(items)

        if level == "easy":
            kind = rng.choice(["add", "sub", "mul", "mul_direct"])
            if kind == "add":
                a, b = rng.randint(5, 95), rng.randint(5, 95)
                q = f"{name} tinha {a} {item} e ganhou mais {b}. Quantos {item} {name} tem agora?"
                expr = f"{a} + {b}"
            elif kind == "sub":
                a = rng.randint(25, 150)
                b = rng.randint(5, a - 1)
                q = f"{name} tinha {a} reais e gastou {b} reais. Com quantos reais ficou?"
                expr = f"{a} - {b}"
            elif kind == "mul":
                a, b = rng.randint(2, 15), rng.randint(3, 15)
                q = f"Há {a} caixas com {b} {item} em cada uma. Quantos {item} existem ao todo?"
                expr = f"{a} * {b}"
            else:
                a, b = rng.randint(3, 19), rng.randint(3, 19)
                template = rng.choice(
                    [
                        "Quanto é {a} vezes {b}?",
                        "Me diga quanto é {a} vezes {b}.",
                        "Calcule {a} x {b}.",
                    ]
                )
                q = template.format(a=a, b=b)
                expr = f"{a} * {b}"

            ans = safe_calc(expr)
            prompt = format_chat_prompt(build_tool_prompt(q, registry, protocol))
            segments = [
                (prompt, False),
                (f"<tool>calc({expr})</tool>", True),
                (f"\n<obs>{ans}</obs>\n", False),
                (f"<resposta>{ans}</resposta>", True),
            ]
        else:
            # Problemas de 2 passos: duas chamadas encadeadas à calculadora!
            kind = rng.choice(["mul_add", "mul_sub", "add_mul", "discount", "double_age"])
            if kind == "mul_add":
                a, b, c = rng.randint(2, 12), rng.randint(3, 15), rng.randint(4, 35)
                q = (
                    f"{name} comprou {a} pacotes com {b} {item} cada e ainda tinha {c} {item} "
                    f"em casa. Quantos {item} possui no total?"
                )
                expr1 = f"{a} * {b}"
                obs1 = safe_calc(expr1)
                expr2 = f"{obs1} + {c}"
                ans = safe_calc(expr2)
            elif kind == "mul_sub":
                a, b = rng.randint(3, 12), rng.randint(4, 12)
                expr1 = f"{a} * {b}"
                obs1 = safe_calc(expr1)
                c = rng.randint(2, int(obs1) - 1)
                q = rng.choice(
                    [
                        (
                            f"Uma sala tem {a} filas com {b} cadeiras cada. Se {c} cadeiras "
                            f"forem retiradas, quantas cadeiras restam?"
                        ),
                        (
                            f"Uma caixa tem {a} pacotes com {b} {item} cada. Tiro {c} {item}. "
                            f"Quantos restam?"
                        ),
                    ]
                )
                expr2 = f"{obs1} - {c}"
                ans = safe_calc(expr2)
            elif kind == "add_mul":
                a, b, c = rng.randint(3, 20), rng.randint(3, 20), rng.randint(2, 8)
                q = (
                    f"Em cada dia {name} lê {a} páginas de manhã e {b} páginas à noite. "
                    f"Quantas páginas lê em {c} dias?"
                )
                expr1 = f"{a} + {b}"
                obs1 = safe_calc(expr1)
                expr2 = f"{obs1} * {c}"
                ans = safe_calc(expr2)
            elif kind == "discount":
                pct = rng.choice([10, 20, 25, 50])
                base_unit = 4 if pct == 25 else (10 if pct == 10 else (5 if pct == 20 else 2))
                a = base_unit * rng.randint(4, 30)
                prod = rng.choice(["um livro", "uma mochila", "uma camisa", "um fone"])
                q = (
                    f"{prod.capitalize()} custa {a} reais e está com {pct}% de desconto. "
                    "Quanto pago?"
                )
                expr1 = f"{a} * {pct} / 100"
                obs1 = safe_calc(expr1)
                expr2 = f"{a} - {obs1}"
                ans = safe_calc(expr2)
            else:
                other = rng.choice([n for n in names if n != name])
                a = rng.randint(6, 25)
                b = rng.randint(2, 12)
                q = (
                    f"{name} tem o dobro da idade de {other}. {other} tem {a} anos. "
                    f"Quantos anos {name} terá daqui a {b} anos?"
                )
                expr1 = f"{a} * 2"
                obs1 = safe_calc(expr1)
                expr2 = f"{obs1} + {b}"
                ans = safe_calc(expr2)

            prompt = format_chat_prompt(build_tool_prompt(q, registry, protocol))
            segments = [
                (prompt, False),
                (f"<tool>calc({expr1})</tool>", True),
                (f"\n<obs>{obs1}</obs>\n", False),
                (f"<tool>calc({expr2})</tool>", True),
                (f"\n<obs>{ans}</obs>\n", False),
                (f"<resposta>{ans}</resposta>", True),
            ]

        trajectories.append(
            ToolTrajectory(question=q, expected_answer=ans, segments=segments, kind="math")
        )

    return trajectories


def generate_search_tool_trajectories(
    qa_facts: list[tuple[str, str, str]],
    registry: ToolRegistry,
    protocol: str = AGENT_PROTOCOL_V0,
) -> list[ToolTrajectory]:
    """Gera trajetórias `busca(...) -> <obs> -> <resposta>` de `(pergunta, query, resposta)`."""
    trajectories: list[ToolTrajectory] = []
    for question, query, answer in qa_facts:
        obs = registry.execute("busca", query)
        prompt = format_chat_prompt(build_tool_prompt(question, registry, protocol))
        segments = [
            (prompt, False),
            (f"<tool>busca({query})</tool>", True),
            (f"\n<obs>{obs}</obs>\n", False),
            (f"<resposta>{answer}</resposta>", True),
        ]
        trajectories.append(
            ToolTrajectory(
                question=question,
                expected_answer=answer,
                segments=segments,
                kind="search",
            )
        )
    return trajectories


def generate_abstention_tool_trajectories(
    qa_abstentions: list[tuple[str, str, str]],
    registry: ToolRegistry,
    protocol: str = AGENT_PROTOCOL_V0,
) -> list[ToolTrajectory]:
    """Gera trajetórias de abstenção ancorada: `busca(...)` sem evidência -> 'não sei'."""
    trajectories: list[ToolTrajectory] = []
    for question, query, abstention_answer in qa_abstentions:
        obs = registry.execute("busca", query)
        prompt = format_chat_prompt(build_tool_prompt(question, registry, protocol))
        segments = [
            (prompt, False),
            (f"<tool>busca({query})</tool>", True),
            (f"\n<obs>{obs}</obs>\n", False),
            (f"<resposta>{abstention_answer}</resposta>", True),
        ]
        trajectories.append(
            ToolTrajectory(
                question=question,
                expected_answer=abstention_answer,
                segments=segments,
                kind="abstention",
            )
        )
    return trajectories


def generate_escalation_tool_trajectories(
    search_then_escalate: list[tuple[str, str]],
    direct_escalate: list[str],
    registry: ToolRegistry,
    protocol: str = AGENT_PROTOCOL_ESCALAR,
) -> list[ToolTrajectory]:
    """Ensina a pedir ajuda em vez de inventar (protocolo `escalar-v1`).

    - `search_then_escalate` `(pergunta, consulta)`: o agente busca, lê a observação (que
      pode trazer um documento parecido mas que não responde, como Brasília numa pergunta
      sobre a capital do Peru) e escreve `<escalar>fora da base</escalar>`;
    - `direct_escalate`: pedidos de código ou texto longo vão direto para
      `<escalar>tarefa complexa</escalar>`, sem gastar ferramenta.

    A observação vem do registry real, então o modelo aprende com o mesmo tipo de
    documento "quase certo" que o BM25 devolve em produção.
    """
    if protocol != AGENT_PROTOCOL_ESCALAR:
        raise ValueError("Trajetórias de escalada só existem no protocolo escalar-v1.")
    trajectories: list[ToolTrajectory] = []
    for question, query in search_then_escalate:
        obs = registry.execute("busca", query)
        prompt = format_chat_prompt(build_tool_prompt(question, registry, protocol))
        segments = [
            (prompt, False),
            (f"<tool>busca({query})</tool>", True),
            (f"\n<obs>{obs}</obs>\n", False),
            (f"<escalar>{ESCALATION_OUT_OF_BASE}</escalar>", True),
        ]
        trajectories.append(
            ToolTrajectory(
                question=question,
                expected_answer=f"<escalar>{ESCALATION_OUT_OF_BASE}</escalar>",
                segments=segments,
                kind="escalation",
            )
        )
    for question in direct_escalate:
        prompt = format_chat_prompt(build_tool_prompt(question, registry, protocol))
        segments = [
            (prompt, False),
            (f"<escalar>{ESCALATION_COMPLEX_TASK}</escalar>", True),
        ]
        trajectories.append(
            ToolTrajectory(
                question=question,
                expected_answer=f"<escalar>{ESCALATION_COMPLEX_TASK}</escalar>",
                segments=segments,
                kind="escalation",
            )
        )
    return trajectories


def save_trajectories_jsonl(
    trajectories: list[ToolTrajectory],
    path: str | Path,
    protocol: str,
) -> None:
    """Grava trajetórias com o protocolo do prompt, para o treino conferir antes de usar."""
    _check_protocol(protocol)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for traj in trajectories:
            row = {
                "protocol": protocol,
                "kind": traj.kind,
                "question": traj.question,
                "expected_answer": traj.expected_answer,
                "segments": [[text, bool(loss)] for text, loss in traj.segments],
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_trajectories_jsonl(path: str | Path, protocol: str) -> list[ToolTrajectory]:
    """Lê trajetórias e recusa as gravadas com outro protocolo (prompt diferente do treino)."""
    _check_protocol(protocol)
    trajectories: list[ToolTrajectory] = []
    for n_linha, linha in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not linha.strip():
            continue
        row = json.loads(linha)
        if row.get("protocol") != protocol:
            raise ValueError(
                f"{path}:{n_linha}: trajetória do protocolo {row.get('protocol')!r}, "
                f"mas o treino usa {protocol!r}."
            )
        trajectories.append(
            ToolTrajectory(
                question=str(row["question"]),
                expected_answer=str(row["expected_answer"]),
                segments=[(str(t), bool(loss)) for t, loss in row["segments"]],
                kind=str(row.get("kind", "flywheel")),
            )
        )
    return trajectories
