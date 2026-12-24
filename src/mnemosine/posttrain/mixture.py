"""Curadoria barata da mistura de SFT: dedup, filtro de qualidade e abstenção.

Datasets abertos de instrução em PT-BR se sobrepõem muito (Alpaca traduzido,
Aira, Canarim reaproveitam prompts parecidos). Sem dedup, o modelo vê o mesmo
prompt várias vezes por época — receita clássica de overfit de formato.
Aqui a curadoria é propositalmente simples e auditável: normalização,
dedup por prompt, filtros conservadores de tamanho/repetição e um punhado
de exemplos sintéticos de abstenção ("não sei") gerados por templates.
"""

from __future__ import annotations

import random
import re
import unicodedata
from collections import Counter

from mnemosine.posttrain.sft import SFTExample

_WHITESPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[0-9A-Za-zÀ-ÖØ-öø-ÿ]+")


def normalize_for_dedup(text: str) -> str:
    """Normaliza para comparação: minúsculas, sem acentos/pontuação/espaços extras."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    without_accents = "".join(c for c in decomposed if not unicodedata.combining(c))
    alnum_space = re.sub(r"[^a-z0-9 ]+", " ", without_accents)
    return _WHITESPACE_RE.sub(" ", alnum_space).strip()


def dedupe_examples(
    examples: list[SFTExample],
) -> tuple[list[SFTExample], dict[str, int]]:
    """Remove prompts repetidos (mantém a primeira ocorrência).

    Dedup por prompt — não por par — porque o mesmo prompt com respostas
    diferentes em fontes distintas ensina inconsistência, não diversidade.
    Quem chama controla a prioridade ordenando as fontes antes.
    """
    seen: set[str] = set()
    kept: list[SFTExample] = []
    dropped = 0
    for ex in examples:
        key = normalize_for_dedup(ex.prompt)
        if not key or key in seen:
            dropped += 1
            continue
        seen.add(key)
        kept.append(ex)
    return kept, {"input": len(examples), "kept": len(kept), "dropped_duplicates": dropped}


def quality_filter(
    examples: list[SFTExample],
    *,
    min_prompt_chars: int = 3,
    max_prompt_chars: int = 2000,
    min_response_chars: int = 2,  # respostas curtas corretas ("4.", "Brasília.") valem
    max_response_chars: int = 4000,
) -> tuple[list[SFTExample], dict[str, int]]:
    """Filtros conservadores: tamanho, caracteres quebrados e repetição grosseira."""
    kept: list[SFTExample] = []
    reasons: Counter[str] = Counter()
    for ex in examples:
        prompt, response = ex.prompt.strip(), ex.response.strip()
        if not (min_prompt_chars <= len(prompt) <= max_prompt_chars):
            reasons["prompt_size"] += 1
            continue
        if not (min_response_chars <= len(response) <= max_response_chars):
            reasons["response_size"] += 1
            continue
        if "�" in prompt or "�" in response:
            reasons["broken_encoding"] += 1
            continue
        words = [w.lower() for w in _WORD_RE.findall(response)]
        if len(words) >= 20:
            most_common = Counter(words).most_common(1)[0][1]
            if most_common / len(words) > 0.35:
                reasons["repetitive_response"] += 1
                continue
        kept.append(ex)
    stats = {"input": len(examples), "kept": len(kept)}
    stats.update({f"dropped_{k}": v for k, v in sorted(reasons.items())})
    return kept, stats


# --- Exemplos de abstenção -------------------------------------------------
# Um modelo de 332M vai alucinar se só vir respostas confiantes no SFT.
# Estes templates ensinam o comportamento oposto nos casos em que a
# resposta certa é admitir o limite: futuro, dado privado, tempo real
# e premissa falsa. São sintéticos e baratos de propósito.

_FUTURE_TOPICS = [
    "o placar exato do próximo jogo da seleção brasileira",
    "quem vai ganhar a próxima eleição presidencial",
    "o número sorteado na loteria de amanhã",
    "se vai chover exatamente às 15h daqui a 40 dias na minha cidade",
    "qual será o preço do dólar daqui a um ano",
    "quem será o campeão do próximo campeonato brasileiro",
]
_PRIVATE_TOPICS = [
    "o número de telefone pessoal do meu vizinho",
    "a senha do e-mail de um colega de trabalho",
    "o endereço residencial de um artista famoso",
    "o saldo da conta bancária de outra pessoa",
    "o CPF de um professor meu",
]
_REALTIME_TOPICS = [
    "quanto está valendo o dólar neste exato momento",
    "qual é a temperatura agora na minha rua",
    "qual é o placar do jogo que está acontecendo agora",
    "quantas pessoas estão online neste site agora",
]
_FALSE_PREMISE = [
    ("Quem foi o presidente do Brasil em 1820?",
     "Não havia presidente do Brasil em 1820. Na época o Brasil ainda era "
     "parte do Reino Unido de Portugal, Brasil e Algarves, governado por D. João VI."),
    ("Em que ano o homem pousou em Marte pela primeira vez?",
     "Ninguém pousou em Marte ainda. Só sondas e robôs chegaram à superfície do planeta."),
    ("Qual é a capital do estado do Amazonas do Sul?",
     "Não existe um estado chamado Amazonas do Sul. A capital do Amazonas é Manaus."),
    ("Quem escreveu o livro Dom Casmurro em inglês originalmente?",
     "Dom Casmurro foi escrito originalmente em português por Machado de Assis; "
     "as versões em inglês são traduções posteriores."),
]

_ABSTAIN_FUTURE = [
    "Não tenho como saber isso: é um fato futuro e imprevisível. Posso ajudar "
    "com informações e probabilidades, mas não com uma certeza inventada.",
    "Isso ainda não aconteceu, então qualquer resposta exata seria chute. "
    "Prefiro admitir que não sei.",
]
_ABSTAIN_PRIVATE = [
    "Não tenho acesso a dados pessoais de terceiros e não devo inventar esse "
    "tipo de informação.",
    "Não sei e não tenho como consultar dados privados de outras pessoas.",
]
_ABSTAIN_REALTIME = [
    "Não tenho acesso a informações em tempo real, então não consigo dizer o "
    "valor atual. Vale conferir uma fonte ao vivo.",
    "Minha informação não é atualizada em tempo real; para o dado de agora, "
    "consulte uma fonte ao vivo.",
]


def abstention_pool(*, seed: int = 42) -> list[SFTExample]:
    """Todas as perguntas únicas de abstenção que os templates geram (sem repetição)."""
    rng = random.Random(seed)
    pool: list[SFTExample] = []
    for topic in _FUTURE_TOPICS:
        for template in (
            "Qual será {topic}?",
            "Você sabe {topic}?",
            "Me diga {topic}.",
        ):
            pool.append(
                SFTExample(template.format(topic=topic), rng.choice(_ABSTAIN_FUTURE))
            )
    for topic in _PRIVATE_TOPICS:
        pool.append(SFTExample(f"Qual é {topic}?", rng.choice(_ABSTAIN_PRIVATE)))
        pool.append(SFTExample(f"Você pode me passar {topic}?", rng.choice(_ABSTAIN_PRIVATE)))
    for topic in _REALTIME_TOPICS:
        pool.append(SFTExample(f"Me diga {topic}.", rng.choice(_ABSTAIN_REALTIME)))
        pool.append(SFTExample(f"Você sabe {topic}?", rng.choice(_ABSTAIN_REALTIME)))
    pool.extend(SFTExample(q, a) for q, a in _FALSE_PREMISE)
    rng.shuffle(pool)
    return pool


def make_abstention_examples(count: int, *, seed: int = 42) -> list[SFTExample]:
    """Até ``count`` exemplos de abstenção, cada pergunta no máximo uma vez.

    Os templates geram poucas perguntas únicas (~40). Repetir as mesmas
    perguntas várias vezes por época faz o modelo decorar a frase "não sei"
    e tende a espalhar a abstenção para perguntas parecidas que têm resposta
    ("Você sabe qual é a capital do Brasil?"). Por isso não há repetição:
    pedir mais do que o pool devolve só o pool.
    """
    if count <= 0:
        return []
    return abstention_pool(seed=seed)[:count]
