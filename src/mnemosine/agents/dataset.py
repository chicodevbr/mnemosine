"""Geração de trajetórias sintéticas de Tool Calling em PT-BR com observation loss masking.

Princípio fundamental de treinamento de agentes (Claude / GPT / Gemini):
Durante o SFT de tool calling, mascaramos (`IGNORE_INDEX = -100`) tanto o prompt
do usuário quanto os blocos `<obs>...</obs>` retornados pelas ferramentas. Assim o
modelo gasta 100% da capacidade aprendendo a:
1. Decidir qual ferramenta chamar e com quais argumentos (`<tool>...</tool>`);
2. Ler o resultado exato em `<obs>...</obs>` e concluir `<resposta>...</resposta>`.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from mnemosine.agents.tools import ToolRegistry, safe_calc, sanitize_user_question
from mnemosine.posttrain.sft import IGNORE_INDEX, format_chat_prompt
from mnemosine.tokenizer.base import Tokenizer


def build_tool_prompt(question: str, registry: ToolRegistry) -> str:
    """Monta instrução de sistema compacta listando as ferramentas disponíveis."""
    safe_q = sanitize_user_question(question)
    return (
        "Você é um assistente em português com acesso às ferramentas:\n"
        f"{registry.describe()}\n"
        "Use <tool>nome(argumento)</tool> sempre que precisar calcular ou consultar fatos. "
        "Depois de ler <obs>...</obs>, escreva a resposta final em <resposta>...</resposta>. "
        "Se a busca não trouxer evidência suficiente ou envolver futuro, tempo real ou dado "
        "privado, admita que não possui essa informação em <resposta>...</resposta>.\n\n"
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
            prompt = format_chat_prompt(build_tool_prompt(q, registry))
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

            prompt = format_chat_prompt(build_tool_prompt(q, registry))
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
) -> list[ToolTrajectory]:
    """Gera trajetórias `busca(...) -> <obs> -> <resposta>` de `(pergunta, query, resposta)`."""
    trajectories: list[ToolTrajectory] = []
    for question, query, answer in qa_facts:
        obs = registry.execute("busca", query)
        prompt = format_chat_prompt(build_tool_prompt(question, registry))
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
) -> list[ToolTrajectory]:
    """Gera trajetórias de abstenção ancorada: `busca(...)` sem evidência -> 'não sei'."""
    trajectories: list[ToolTrajectory] = []
    for question, query, abstention_answer in qa_abstentions:
        obs = registry.execute("busca", query)
        prompt = format_chat_prompt(build_tool_prompt(question, registry))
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
