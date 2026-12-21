"""Tarefas verificáveis (RLVR) em português e funções de recompensa para GRPO.

Inspirado no DeepSeek-R1: em vez de depender de um Reward Model neural sujeito a
reward hacking, usamos problemas de matemática e raciocínio em português cuja
resposta final pode ser verificada deterministicamente por código.

Formato esperado das respostas do modelo:
    <pensamento>
    ... raciocínio passo a passo ...
    </pensamento>
    <resposta>42</resposta>
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

from mnemosine.posttrain.sft import SFTExample

COT_SYSTEM_INSTRUCTION = (
    "Resolva o problema passo a passo em português. "
    "Escreva seu raciocínio dentro de <pensamento>...</pensamento> e o número final "
    "exato dentro de <resposta>...</resposta>."
)

_THINK_RE = re.compile(r"<pensamento>(.*?)</pensamento>", flags=re.DOTALL | re.IGNORECASE)
_ANSWER_RE = re.compile(r"<resposta>\s*([-+]?\d+)\s*</resposta>", flags=re.DOTALL | re.IGNORECASE)
_STRICT_FORMAT_RE = re.compile(
    r"^\s*<pensamento>.+?</pensamento>\s*<resposta>\s*[-+]?\d+\s*</resposta>\s*$",
    flags=re.DOTALL | re.IGNORECASE,
)
_LAST_INT_RE = re.compile(r"[-+]?\d+")


@dataclass(frozen=True)
class VerifiableTask:
    """Problema verificável com resposta numérica exata e solução passo a passo."""

    prompt: str
    answer: int
    reasoning: str

    def full_cot_target(self) -> str:
        return f"<pensamento>\n{self.reasoning}\n</pensamento>\n<resposta>{self.answer}</resposta>"


def extract_xml_answer(text: str) -> int | None:
    """Extrai o inteiro dentro de `<resposta>...</resposta>`, se existir."""
    match = _ANSWER_RE.search(text)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def has_valid_cot_format(text: str) -> bool:
    """Verifica formato estrito `<pensamento>...</pensamento><resposta>N</resposta>`."""
    return bool(_STRICT_FORMAT_RE.match(text))


def compute_verifiable_reward(
    completion: str,
    expected_answer: int,
) -> tuple[float, dict[str, float]]:
    """Calcula recompensa determinística (correção + formato XML) para uma tentativa.

    Esquema de recompensas:
    - `+1.00` se o número dentro de `<resposta>...</resposta>` for exatamente `expected_answer`.
    - `+0.15` (bônus parcial de bootstrap) se não houve `<resposta>`, mas o último número
      gerado coincide com `expected_answer`.
    - `+0.25` se seguir o formato estrito `<pensamento>...</pensamento><resposta>N</resposta>`.
    - `+0.10` (parcial) se contiver ambas as tags mesmo com texto extra em volta.
    """
    xml_ans = extract_xml_answer(completion)
    exact_correct = xml_ans is not None and xml_ans == expected_answer

    reward = 0.0
    if exact_correct:
        reward += 1.0
    elif xml_ans is None:
        nums = _LAST_INT_RE.findall(completion)
        if nums and int(nums[-1]) == expected_answer:
            reward += 0.15

    strict_fmt = has_valid_cot_format(completion)
    if strict_fmt:
        reward += 0.25
    elif _THINK_RE.search(completion) and xml_ans is not None:
        reward += 0.10

    info = {
        "correct": 1.0 if exact_correct else 0.0,
        "format_ok": 1.0 if strict_fmt else 0.0,
    }
    return reward, info


def generate_pt_math_tasks(
    num_tasks: int,
    difficulty: str = "mixed",
    seed: int = 42,
) -> list[VerifiableTask]:
    """Gera problemas verificáveis de aritmética e lógica em português (1 e 2 passos)."""
    if difficulty not in {"easy", "medium", "mixed"}:
        raise ValueError(f"difficulty inválida: {difficulty!r}. Use 'easy', 'medium' ou 'mixed'.")

    rng = random.Random(seed)
    names = ["Ana", "Bruno", "Carla", "Diego", "Elena", "Felipe", "Julia", "Lucas"]
    items = ["livros", "cadernos", "canetas", "maçãs", "figurinhas", "lápis"]

    tasks: list[VerifiableTask] = []
    for _ in range(num_tasks):
        level = difficulty if difficulty != "mixed" else rng.choice(["easy", "medium"])
        name = rng.choice(names)
        item = rng.choice(items)

        if level == "easy":
            kind = rng.choice(["add", "sub", "mul"])
            if kind == "add":
                a, b = rng.randint(5, 60), rng.randint(5, 60)
                ans = a + b
                q = f"{name} tinha {a} {item} e ganhou mais {b}. Quantos {item} {name} tem agora?"
                steps = f"Somamos {a} + {b} = {ans}."
            elif kind == "sub":
                a = rng.randint(20, 90)
                b = rng.randint(5, a - 1)
                ans = a - b
                q = f"{name} tinha {a} reais e gastou {b} reais. Com quantos reais ficou?"
                steps = f"Subtraímos {a} - {b} = {ans}."
            else:
                a, b = rng.randint(2, 12), rng.randint(3, 12)
                ans = a * b
                q = f"Há {a} caixas com {b} {item} em cada uma. Quantos {item} existem ao todo?"
                steps = f"Multiplicamos {a} × {b} = {ans}."
        else:
            kind = rng.choice(["mul_add", "mul_sub", "add_mul"])
            if kind == "mul_add":
                a, b, c = rng.randint(2, 9), rng.randint(3, 12), rng.randint(4, 25)
                subtotal = a * b
                ans = subtotal + c
                q = (
                    f"{name} comprou {a} pacotes com {b} {item} cada e ainda tinha {c} {item} "
                    f"em casa. Quantos {item} possui no total?"
                )
                steps = (
                    f"1. Nos pacotes há {a} × {b} = {subtotal} {item}.\n"
                    f"2. Somando os {c} que já tinha: {subtotal} + {c} = {ans}."
                )
            elif kind == "mul_sub":
                a, b = rng.randint(3, 10), rng.randint(4, 10)
                subtotal = a * b
                c = rng.randint(2, subtotal - 1)
                ans = subtotal - c
                q = (
                    f"Uma sala tem {a} filas com {b} cadeiras cada. Se {c} cadeiras forem "
                    f"retiradas, quantas cadeiras restam?"
                )
                steps = (
                    f"1. Total inicial de cadeiras: {a} × {b} = {subtotal}.\n"
                    f"2. Retirando {c} cadeiras: {subtotal} - {c} = {ans}."
                )
            else:
                a, b, c = rng.randint(3, 15), rng.randint(3, 15), rng.randint(2, 6)
                subtotal = a + b
                ans = subtotal * c
                q = (
                    f"Em cada dia {name} lê {a} páginas de manhã e {b} páginas à noite. "
                    f"Quantas páginas lê em {c} dias?"
                )
                steps = (
                    f"1. Por dia lê {a} + {b} = {subtotal} páginas.\n"
                    f"2. Em {c} dias: {subtotal} × {c} = {ans} páginas."
                )

        full_prompt = f"{COT_SYSTEM_INSTRUCTION}\n\nProblema: {q}"
        tasks.append(VerifiableTask(prompt=full_prompt, answer=ans, reasoning=steps))

    return tasks


def make_cold_start_sft_examples(tasks: list[VerifiableTask]) -> list[SFTExample]:
    """Converte tarefas verificáveis em pares SFT para cold-start (estilo DeepSeek-R1)."""
    return [SFTExample(prompt=t.prompt, response=t.full_cot_target()) for t in tasks]
