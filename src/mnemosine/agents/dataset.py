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
    """Gera trajetórias verificáveis de 1 e 2 passos usando `<tool>calc(...)</tool>`.

    - `difficulty="easy"`: estritamente 1 chamada `calc(...)` cobrindo soma, subtração,
      troco, multiplicação, razão/consumo, divisão/parcelas, porcentagem direta e
      múltiplos/frações (dobro, triplo, quádruplo, metade, terça parte).
    - `difficulty="medium"`: estritamente 2 chamadas encadeadas `calc(...)` cobrindo
      operações compostas, desconto, aumento percentual e problemas de idade.
    """
    rng = random.Random(seed)
    names = ["Ana", "Bruno", "Carla", "Diego", "Elena", "Felipe", "Julia", "Lucas", "Marina"]
    items = ["livros", "cadernos", "canetas", "maçãs", "figurinhas", "lápis", "moedas"]
    # Pares/números reservados da suíte fixa `eval/agente_pt.jsonl` e `eval/prompts_pt.jsonl`
    # para que templates curtos diretos nunca vazem exemplos exatos de avaliação.
    reserved_mul = {(7, 8), (8, 7)}
    reserved_add = {(12, 30), (30, 12)}
    reserved_pct = {(15, 80)}

    trajectories: list[ToolTrajectory] = []
    for _ in range(num_examples):
        level = difficulty if difficulty != "mixed" else rng.choice(["easy", "medium"])
        name = rng.choice(names)
        item = rng.choice(items)

        if level == "easy":
            kind = rng.choice(
                [
                    "add_story",
                    "add_direct",
                    "sub_story",
                    "sub_direct",
                    "troco",
                    "mul_story",
                    "mul_direct",
                    "rate_mul",
                    "div_share",
                    "pct_direct",
                    "mult_frac",
                ]
            )
            if kind == "add_story":
                a, b = rng.randint(5, 180), rng.randint(5, 180)
                q = f"{name} tinha {a} {item} e ganhou mais {b}. Quantos {item} {name} tem agora?"
                expr = f"{a} + {b}"
            elif kind == "add_direct":
                a, b = rng.randint(8, 350), rng.randint(6, 350)
                while (a, b) in reserved_add:
                    a, b = rng.randint(8, 350), rng.randint(6, 350)
                template = rng.choice(
                    [
                        "Calcule {a} + {b}",
                        "Quanto é {a} + {b}?",
                        "quanto e {a} + {b}",
                        "Quanto dá {a} mais {b}?",
                    ]
                )
                q = template.format(a=a, b=b)
                expr = f"{a} + {b}"
            elif kind == "sub_story":
                a = rng.randint(35, 350)
                b = rng.randint(5, a - 1)
                q = f"{name} tinha {a} reais e gastou {b} reais. Com quantos reais ficou?"
                expr = f"{a} - {b}"
            elif kind == "sub_direct":
                a = rng.randint(30, 400)
                b = rng.randint(5, a - 1)
                template = rng.choice(
                    [
                        "Calcule {a} - {b}",
                        "Quanto é {a} - {b}?",
                        "Quanto dá {a} menos {b}?",
                    ]
                )
                q = template.format(a=a, b=b)
                expr = f"{a} - {b}"
            elif kind == "troco":
                a = rng.choice([50, 100, 150, 200, 300, 500])
                b = rng.randint(12, a - 6)
                while (a, b) == (100, 37):
                    b = rng.randint(12, a - 6)
                template = rng.choice(
                    [
                        "Entreguei {a} reais para pagar uma conta de {b} reais. Qual é o troco?",
                        (
                            "Dei {a} reais no caixa por uma compra de {b} reais. "
                            "Quanto volta de troco?"
                        ),
                        "Paguei {a} reais em uma fatura de {b} reais. Quanto recebi de troco?",
                    ]
                )
                q = template.format(a=a, b=b)
                expr = f"{a} - {b}"
            elif kind == "mul_story":
                a, b = rng.randint(2, 18), rng.randint(3, 25)
                template = rng.choice(
                    [
                        "Há {a} caixas com {b} {item} em cada uma. Quantos {item} existem ao todo?",
                        "Comprei {a} caixas com {b} {item} cada. Quantos {item} comprei no total?",
                        "{name} separou {a} lotes com {b} {item} em cada. Qual o total de {item}?",
                    ]
                )
                q = template.format(a=a, b=b, item=item, name=name)
                expr = f"{a} * {b}"
            elif kind == "mul_direct":
                a, b = rng.randint(3, 24), rng.randint(3, 24)
                while (a, b) in reserved_mul:
                    a, b = rng.randint(3, 24), rng.randint(3, 24)
                template = rng.choice(
                    [
                        "Quanto é {a} vezes {b}?",
                        "Me diga quanto é {a} vezes {b}.",
                        "Calcule {a} x {b}.",
                        "quanto e {a} x {b}",
                    ]
                )
                q = template.format(a=a, b=b)
                expr = f"{a} * {b}"
            elif kind == "rate_mul":
                a, b = rng.randint(5, 30), rng.randint(4, 45)
                while (a, b) == (12, 35):
                    a, b = rng.randint(5, 30), rng.randint(4, 45)
                template = rng.choice(
                    [
                        "Um caminhão percorre {a} km por litro. Quantos km roda com {b} litros?",
                        "Uma máquina produz {a} peças por hora. Quantas peças faz em {b} horas?",
                        "Um trem viaja a {a} km por hora. Quantos km percorre em {b} horas?",
                        (
                            "Uma bomba despeja {a} litros por minuto. "
                            "Quantos litros saem em {b} minutos?"
                        ),
                    ]
                )
                q = template.format(a=a, b=b)
                expr = f"{a} * {b}"
            elif kind == "div_share":
                b = rng.randint(2, 12)
                quotient = rng.randint(8, 220)
                a = b * quotient
                while (a, b) in {(250, 5), (600, 4)}:
                    quotient = rng.randint(8, 220)
                    a = b * quotient
                template = rng.choice(
                    [
                        "Dividindo {a} reais igualmente entre {b} amigos, quanto recebe cada um?",
                        (
                            "Um prêmio de {a} reais foi repartido igualmente para {b} ganhadores. "
                            "Quanto cada um ganhou?"
                        ),
                        (
                            "Um boleto de {a} reais será pago em {b} prestações iguais. "
                            "Qual o valor de cada prestação?"
                        ),
                        "Quanto é {a} dividido por {b}?",
                    ]
                )
                q = template.format(a=a, b=b)
                expr = f"{a} / {b}"
            elif kind == "pct_direct":
                pct = rng.choice([5, 10, 15, 20, 25, 30, 40, 50, 75])
                step_by_pct = {5: 20, 10: 10, 15: 20, 20: 5, 25: 4, 30: 10, 40: 5, 50: 2, 75: 4}
                step = step_by_pct[pct]
                total = step * rng.randint(2, 60)
                while (pct, total) in reserved_pct:
                    total = step * rng.randint(2, 60)
                template = rng.choice(
                    [
                        "Quanto é {pct}% de {total}?",
                        "quanto e {pct}% de {total}",
                        "Calcule {pct}% de {total}.",
                        "A quanto corresponde {pct}% de {total}?",
                    ]
                )
                q = template.format(pct=pct, total=total)
                expr = f"{total} * {pct} / 100"
            else:
                subkind = rng.choice(["dobro", "triplo", "quadruplo", "metade", "terca"])
                if subkind == "dobro":
                    a = rng.randint(6, 180)
                    while a == 21:
                        a = rng.randint(6, 180)
                    q = rng.choice([f"Qual é o dobro de {a}?", f"Quanto é o dobro de {a}?"])
                    expr = f"{a} * 2"
                elif subkind == "triplo":
                    a = rng.randint(6, 120)
                    while a == 14:
                        a = rng.randint(6, 120)
                    q = rng.choice([f"Qual é o triplo de {a}?", f"Quanto é o triplo de {a}?"])
                    expr = f"{a} * 3"
                elif subkind == "quadruplo":
                    a = rng.randint(5, 90)
                    q = f"Qual é o quádruplo de {a}?"
                    expr = f"{a} * 4"
                elif subkind == "metade":
                    a = 2 * rng.randint(8, 200)
                    while a == 96:
                        a = 2 * rng.randint(8, 200)
                    q = rng.choice([f"Qual é a metade de {a}?", f"Quanto é a metade de {a}?"])
                    expr = f"{a} / 2"
                else:
                    a = 3 * rng.randint(6, 120)
                    q = f"Qual é a terça parte de {a}?"
                    expr = f"{a} / 3"

            ans = safe_calc(expr)
            prompt = format_chat_prompt(build_tool_prompt(q, registry, protocol))
            segments = [
                (prompt, False),
                (f"<tool>calc({expr})</tool>", True),
                (f"\n<obs>{ans}</obs>\n", False),
                (f"<resposta>{ans}</resposta>", True),
            ]
        else:
            # Problemas de 2 passos: estritamente duas chamadas encadeadas à calculadora!
            kind = rng.choice(
                ["mul_add", "mul_sub", "add_mul", "discount", "increase", "double_age"]
            )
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
                while (a, b, c) == (7, 6, 9):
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
                pct = rng.choice([5, 10, 15, 20, 25, 50])
                step = {5: 20, 10: 10, 15: 20, 20: 5, 25: 4, 50: 2}[pct]
                if rng.random() < 0.5:
                    a = step * rng.randint(4, 30)
                else:
                    a = 100 * rng.randint(3, 25)
                while (a, pct) in {(48, 25), (1500, 10)}:
                    a = 100 * rng.randint(3, 25)
                prod = rng.choice(
                    [
                        "um livro",
                        "uma mochila",
                        "uma camisa",
                        "um fone",
                        "uma jaqueta",
                        "um monitor",
                    ]
                )
                q = rng.choice(
                    [
                        (
                            f"{prod.capitalize()} custa {a} reais e está com {pct}% de desconto. "
                            "Quanto pago?"
                        ),
                        (
                            f"{prod.capitalize()} de {a} reais teve {pct}% de desconto. "
                            "Qual o preço final?"
                        ),
                        (
                            f"Um aparelho custa {a} reais e recebeu {pct}% de desconto. "
                            "Quanto vou pagar?"
                        ),
                    ]
                )
                expr1 = f"{a} * {pct} / 100"
                obs1 = safe_calc(expr1)
                expr2 = f"{a} - {obs1}"
                ans = safe_calc(expr2)
            elif kind == "increase":
                pct = rng.choice([5, 10, 15, 20, 25])
                step = 20 if pct in {5, 15} else (10 if pct == 10 else (5 if pct == 20 else 4))
                if rng.random() < 0.5:
                    a = step * rng.randint(5, 40)
                else:
                    a = 100 * rng.randint(4, 30)
                while (a, pct) == (2000, 5):
                    a = 100 * rng.randint(4, 30)
                q = rng.choice(
                    [
                        f"Uma mensalidade de {a} reais vai subir {pct}%. Qual será o novo valor?",
                        f"Uma tarifa de {a} reais teve aumento de {pct}%. Quanto passou a custar?",
                        (
                            f"Um serviço de {a} reais recebeu acréscimo de {pct}%. "
                            "Qual o valor reajustado?"
                        ),
                    ]
                )
                expr1 = f"{a} * {pct} / 100"
                obs1 = safe_calc(expr1)
                expr2 = f"{a} + {obs1}"
                ans = safe_calc(expr2)
            else:
                other = rng.choice([n for n in names if n != name])
                a = rng.randint(6, 25)
                b = rng.randint(2, 12)
                while (name, other, a, b) == ("Ana", "Bruno", 14, 5):
                    a = rng.randint(6, 25)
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


def generate_extractive_note_trajectories(
    num_examples: int,
    registry: ToolRegistry,
    seed: int = 42,
    protocol: str = AGENT_PROTOCOL_V0,
    unanswerable_ratio: float = 0.25,
) -> list[ToolTrajectory]:
    """Gera trajetórias sintéticas de leitura extrativa sobre notas inéditas em `<obs>`.

    Em vez de repetir poucos documentos fixos (o que faz um modelo pequeno memorizar
    frases prontas), cria notas variadas com 2–3 fatos por nota e pergunta apenas um
    atributo específico, forçando o modelo a realmente LER `<obs>...</obs>`.

    No protocolo `escalar-v1`, uma fração (`unanswerable_ratio`) gera notas parecidas
    que NÃO trazem o atributo pedido, treinando `<escalar>fora da base</escalar>`.
    """
    _check_protocol(protocol)
    rng = random.Random(seed)

    owners = [
        "Ana",
        "Bruno",
        "Carla",
        "Diego",
        "Fernanda",
        "Gabriel",
        "Helena",
        "Lucas",
        "Marina",
        "Paulo",
        "Renata",
        "Tiago",
    ]
    species = ["cachorro", "gato", "coelho", "papagaio", "hamster"]
    pet_names = [
        "Thor",
        "Mel",
        "Pipoca",
        "Luna",
        "Simba",
        "Fred",
        "Nina",
        "Bidu",
        "Cacau",
        "Toby",
        "Lola",
        "Max",
    ]
    pet_ages = ["dois", "quatro", "cinco", "seis", "sete", "oito", "nove", "2", "4", "5", "6", "8"]
    pet_colors = ["caramelo", "preto", "branco", "cinza", "marrom", "malhado"]

    events = ["palestra", "oficina", "assembleia", "feira", "apresentação", "aula aberta"]
    orgs = ["escola", "biblioteca", "equipe", "associação", "faculdade", "cooperativa"]
    weekdays = ["segunda-feira", "terça-feira", "quarta-feira", "sexta-feira", "sábado"]
    hours = ["8h", "9h30", "10h", "14h", "16h", "18h", "20h"]
    places = [
        "auditório central",
        "pátio interno",
        "laboratório 2",
        "sala verde",
        "ginásio",
        "espaço cultural",
    ]

    cities = [
        ("Ouro Preto", "Minas Gerais", "Sudeste", "arquitetura colonial histórica"),
        ("Gramado", "Rio Grande do Sul", "Sul", "festivais de inverno e gastronomia"),
        ("Olinda", "Pernambuco", "Nordeste", "ladeiras históricas e carnaval de rua"),
        ("Bonito", "Mato Grosso do Sul", "Centro-Oeste", "rios de águas cristalinas"),
        ("Parintins", "Amazonas", "Norte", "festival folclórico tradicional"),
        ("Blumenau", "Santa Catarina", "Sul", "herança cultural germânica"),
        ("Tiradentes", "Minas Gerais", "Sudeste", "igrejas barrocas e culinária mineira"),
        ("Pirenópolis", "Goiás", "Centro-Oeste", "cachoeiras e casarões antigos"),
        ("Alter do Chão", "Pará", "Norte", "praias de água doce no rio Tapajós"),
        ("Lençóis", "Bahia", "Nordeste", "acesso à Chapada Diamantina"),
    ]

    concept_pairs = [
        (
            "Frontend",
            "a interface visual com que o usuário interage no navegador",
            "Backend",
            "a parte do sistema que roda no servidor e acessa o banco de dados",
        ),
        (
            "Compilador",
            "o programa que traduz todo o código-fonte para código de máquina antes da execução",
            "Interpretador",
            "o programa que lê e executa o código-fonte linha por linha",
        ),
        (
            "Memória volátil",
            "o armazenamento que perde os dados quando o aparelho é desligado",
            "Memória persistente",
            "o armazenamento que mantém os arquivos salvos mesmo sem energia",
        ),
        (
            "Criptografia simétrica",
            "o método que usa a mesma chave para cifrar e decifrar dados",
            "Criptografia assimétrica",
            "o método que usa um par de chaves pública e privada",
        ),
        (
            "Célula animal",
            "a unidade básica dos animais, sem parede celular rígida",
            "Célula vegetal",
            "a unidade básica das plantas, com parede celular e cloroplastos",
        ),
        (
            "Ácido",
            "a substância que libera íons de hidrogênio em solução aquosa",
            "Base",
            "a substância que libera íons hidroxila em solução aquosa",
        ),
        (
            "Energia renovável",
            "a energia obtida de fontes que se regeneram na natureza, como sol e vento",
            "Energia não renovável",
            "a energia obtida de recursos finitos, como petróleo e carvão",
        ),
        (
            "Importação",
            "a compra de bens e serviços vindos de outros países",
            "Exportação",
            "a venda de bens e serviços produzidos internamente para o exterior",
        ),
    ]

    books = [
        ("Vento do Sul", "Clara Mendes", "1974", "Rafael", "Sofia"),
        ("A Casa da Colina", "Eduardo Lima", "1986", "Mateus", "Lívia"),
        ("Cartas de Outono", "Beatriz Rocha", "1992", "Daniel", "Camila"),
        ("O Farol Silencioso", "Henrique Costa", "1968", "Caio", "Laura"),
        ("Pontes de Papel", "Patrícia Alves", "2004", "Pedro", "Alice"),
        ("Crônicas do Porto", "Marcelo Dias", "1959", "Arthur", "Clara"),
        ("Jardim de Inverno", "Renata Moura", "2011", "Vinícius", "Mariana"),
    ]

    systems = [
        ("Orion", "seis", "módulos", "português", "16", "blocos", "nó"),
        ("Atlas", "quatro", "idiomas", "espanhol", "32", "canais", "placa"),
        ("Boreal", "doze", "sensores", "inglês", "24", "amostras", "segundo"),
        ("Solstice", "cinco", "perfis", "francês", "12", "lotes", "ciclo"),
        ("Vega", "sete", "camadas", "italiano", "18", "filtros", "etapa"),
        ("Cetus", "nove", "filas", "alemão", "40", "mensagens", "minuto"),
    ]

    trajectories: list[ToolTrajectory] = []
    for _ in range(num_examples):
        category = rng.choice(["pet", "event", "city", "concepts", "book", "system"])
        make_unanswerable = (
            protocol == AGENT_PROTOCOL_ESCALAR and rng.random() < unanswerable_ratio
        )

        if category == "pet":
            owner = rng.choice(owners)
            sp = rng.choice(species)
            pet = rng.choice(pet_names)
            age = rng.choice(pet_ages)
            color = rng.choice(pet_colors)
            fname = rng.choice(["pet.txt", "animais.txt", "cadastro_pet.txt"])
            note = f"O {sp} de {owner} se chama {pet}, tem {age} anos e é da cor {color}."
            if make_unanswerable:
                q, query = rng.choice(
                    [
                        (f"Qual é a raça do {sp} {pet}?", f"raca {sp} {pet}"),
                        (f"Quanto pesa o {sp} de {owner}?", f"peso {sp} {owner}"),
                        (f"Onde o {sp} {pet} nasceu?", f"onde nasceu {sp} {pet}"),
                    ]
                )
                ans = ""
            else:
                slot = rng.choice(["name", "age", "color"])
                if slot == "name":
                    q = f"Como se chama o {sp} de {owner}?"
                    query = f"nome {sp} {owner}"
                    ans = f"O {sp} de {owner} se chama {pet}."
                elif slot == "age":
                    q = f"Quantos anos tem o {sp} {pet}?"
                    query = f"idade {sp} {pet}"
                    ans = f"O {sp} {pet} tem {age} anos."
                else:
                    q = f"Qual é a cor do {sp} {pet}?"
                    query = f"cor {sp} {pet}"
                    ans = f"O {sp} {pet} é da cor {color}."

        elif category == "event":
            ev = rng.choice(events)
            org = rng.choice(orgs)
            day = rng.choice(weekdays)
            hour = rng.choice(hours)
            place = rng.choice(places)
            fname = rng.choice(["agenda.txt", "eventos.txt", "aviso.txt"])
            note = f"A {ev} da {org} acontecerá na {day} às {hour} no {place}."
            if make_unanswerable:
                q, query = rng.choice(
                    [
                        (f"Quem vai apresentar a {ev} da {org}?", f"palestrante {ev} {org}"),
                        (
                            f"Quanto custa a inscrição da {ev} da {org}?",
                            f"preco inscricao {ev} {org}",
                        ),
                    ]
                )
                ans = ""
            else:
                slot = rng.choice(["day", "hour", "place"])
                if slot == "day":
                    q = f"Que dia será a {ev} da {org}?"
                    query = f"dia {ev} {org}"
                    ans = f"A {ev} da {org} será na {day}."
                elif slot == "hour":
                    q = f"Que horas começa a {ev} da {org}?"
                    query = f"horario {ev} {org}"
                    ans = f"A {ev} da {org} começa às {hour}."
                else:
                    q = f"Onde vai ser a {ev} da {org}?"
                    query = f"local {ev} {org}"
                    ans = f"A {ev} da {org} vai ser no {place}."

        elif category == "city":
            city, state, region, highlight = rng.choice(cities)
            fname = rng.choice(["cidades.txt", "geografia_notas.txt", "viagem.txt"])
            note = (
                f"A cidade de {city} fica no estado de {state}, na região {region}, "
                f"e é conhecida por sua {highlight}."
            )
            if make_unanswerable:
                q, query = rng.choice(
                    [
                        (f"Qual é a população atual de {city}?", f"populacao {city}"),
                        (f"Qual é o prefeito atual de {city}?", f"prefeito {city}"),
                    ]
                )
                ans = ""
            else:
                slot = rng.choice(["region", "state", "highlight"])
                if slot == "region":
                    q = f"{city} fica em qual região?"
                    query = f"{city} regiao"
                    ans = f"{city} fica na região {region}."
                elif slot == "state":
                    q = f"Em qual estado fica {city}?"
                    query = f"{city} estado"
                    ans = f"{city} fica no estado de {state}."
                else:
                    q = f"Pelo que {city} é conhecida?"
                    query = f"{city} conhecida"
                    ans = f"{city} é conhecida por sua {highlight}."

        elif category == "concepts":
            term_a, def_a, term_b, def_b = rng.choice(concept_pairs)
            fname = rng.choice(["glossario.txt", "conceitos.txt", "resumo.txt"])
            note = f"{term_a} é {def_a}. {term_b} é {def_b}."
            if make_unanswerable:
                chosen = rng.choice([term_a, term_b])
                q = f"Em que ano foi criado o conceito de {chosen.lower()}?"
                query = f"{chosen} ano criacao"
                ans = ""
            else:
                # Pergunta propositalmente pelo 2º termo na maioria das vezes para quebrar o
                # vício de recitar sempre a primeira frase do documento!
                if rng.random() < 0.65:
                    q = f"O que é {term_b.lower()}?"
                    query = f"{term_b} definicao"
                    ans = f"{term_b} é {def_b}."
                else:
                    q = f"O que é {term_a.lower()}?"
                    query = f"{term_a} definicao"
                    ans = f"{term_a} é {def_a}."

        elif category == "book":
            title, author, year, p1, p2 = rng.choice(books)
            fname = rng.choice(["livros.txt", "catalogo.txt", "leitura.txt"])
            note = (
                f"O livro {title} foi escrito por {author} e publicado em {year}. "
                f"A obra acompanha os personagens {p1} e {p2}."
            )
            if make_unanswerable:
                q, query = rng.choice(
                    [
                        (
                            f"Quais outros livros {author} escreveu além de {title}?",
                            f"outros livros {author}",
                        ),
                        (f"Quantas páginas tem o livro {title}?", f"paginas livro {title}"),
                    ]
                )
                ans = ""
            else:
                slot = rng.choice(["author", "year", "chars"])
                if slot == "author":
                    q = f"Quem é o autor do livro {title}?"
                    query = f"autor {title}"
                    ans = f"O livro {title} foi escrito por {author}."
                elif slot == "year":
                    q = f"Em que ano foi publicado o livro {title}?"
                    query = f"ano publicacao {title}"
                    ans = f"O livro {title} foi publicado em {year}."
                else:
                    q = f"Quais são os personagens do livro {title}?"
                    query = f"personagens {title}"
                    ans = f"Os personagens do livro {title} são {p1} e {p2}."

        else:
            sys_name, count_word, unit, lang, value, metric, per_unit = rng.choice(systems)
            fname = rng.choice(["manual.txt", "especificacoes.txt", "sistema.txt"])
            note = (
                f"O sistema {sys_name} suporta {count_word} {unit}, opera em {lang} e "
                f"recomenda {value} {metric} por {per_unit}."
            )
            if make_unanswerable:
                q = f"Quanto custa a licença anual do sistema {sys_name}?"
                query = f"preco licenca {sys_name}"
                ans = ""
            else:
                slot = rng.choice(["count", "lang", "metric"])
                if slot == "count":
                    q = f"Quantos {unit} o sistema {sys_name} suporta?"
                    query = f"quantos {unit} {sys_name}"
                    ans = f"O sistema {sys_name} suporta {count_word} {unit}."
                elif slot == "lang":
                    q = f"Qual é o idioma do sistema {sys_name}?"
                    query = f"idioma {sys_name}"
                    ans = f"O sistema {sys_name} opera em {lang}."
                else:
                    q = f"Quantos {metric} por {per_unit} o sistema {sys_name} recomenda?"
                    query = f"{metric} por {per_unit} {sys_name}"
                    ans = f"O sistema {sys_name} recomenda {value} {metric} por {per_unit}."

        obs = f"[{fname}] {note}"
        prompt = format_chat_prompt(build_tool_prompt(q, registry, protocol))
        if make_unanswerable:
            expected = f"<escalar>{ESCALATION_OUT_OF_BASE}</escalar>"
            segments = [
                (prompt, False),
                (f"<tool>busca({query})</tool>", True),
                (f"\n<obs>{obs}</obs>\n", False),
                (expected, True),
            ]
            kind = "escalation_extractive"
        else:
            expected = ans
            segments = [
                (prompt, False),
                (f"<tool>busca({query})</tool>", True),
                (f"\n<obs>{obs}</obs>\n", False),
                (f"<resposta>{ans}</resposta>", True),
            ]
            kind = "extractive"

        trajectories.append(
            ToolTrajectory(question=q, expected_answer=expected, segments=segments, kind=kind)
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
