"""Exemplos de treino do protocolo `escalar-v1`: quando o agente deve pedir ajuda.

Disjuntos da suíte `eval/agente_pt.jsonl` (há teste garantindo): se a mesma pergunta
estivesse nos dois, a suíte mediria memorização, não a decisão.

- `ESCALATION_SEARCH_TRAIN`: fatos que a base local não tem. Parte deles divide palavras
  com a base ("capital", "planeta", "independência", "fórmula", "Machado"), para o BM25
  devolver um documento parecido que **não** responde: é o caso que hoje vira erro
  confiante ("capital do Peru" + documento de Brasília).
- `ESCALATION_DIRECT_TRAIN`: código e textos longos, que vão direto para o modelo maior.
"""

from __future__ import annotations

# (pergunta, consulta de busca)
ESCALATION_SEARCH_TRAIN: list[tuple[str, str]] = [
    # Quase na base: o BM25 acha algo parecido, mas a resposta não está lá
    ("Qual é a capital da Argentina?", "capital Argentina"),
    ("Qual a capital de Portugal?", "capital Portugal"),
    ("Qual é a capital do estado da Bahia?", "capital Bahia"),
    # Mesma forma inversa dos exemplos positivos de Brasília, mas fora da base
    ("Lima é a capital de qual país?", "Lima capital pais"),
    ("Salvador é capital de que estado?", "Salvador capital estado"),
    ("Qual planeta é conhecido como planeta vermelho?", "planeta vermelho"),
    ("Quantas luas tem Júpiter?", "luas Jupiter"),
    ("Qual é a estrela mais próxima da Terra depois do Sol?", "estrela proxima Terra"),
    ("Quando foi a independência do México?", "independencia Mexico"),
    ("Quem foi o primeiro presidente do Brasil?", "primeiro presidente Brasil"),
    ("Quando foi proclamada a República no Brasil?", "proclamacao Republica Brasil"),
    ("Qual é a fórmula química do gás carbônico?", "formula gas carbonico"),
    ("Qual a fórmula química da glicose?", "formula glicose"),
    ("Em que ano Machado de Assis nasceu?", "Machado de Assis nascimento"),
    ("Quem escreveu O Cortiço?", "autor O Cortico"),
    ("Quantos artigos tem a Constituição de 1988?", "artigos Constituicao 1988"),
    ("Qual é a população da cidade de São Paulo?", "populacao cidade Sao Paulo"),
    # Fora da base
    ("Quem pintou A Noite Estrelada?", "pintor Noite Estrelada"),
    ("Quem descobriu a penicilina?", "descoberta penicilina"),
    ("Para que serve a mitocôndria?", "mitocondria funcao"),
    ("Qual é o maior oceano do mundo?", "maior oceano mundo"),
    ("Quem compôs a Quinta Sinfonia?", "compositor Quinta Sinfonia"),
    ("O que causa as estações do ano?", "causa estacoes do ano"),
    ("Qual é a velocidade da luz?", "velocidade da luz"),
    ("Quem inventou o telefone?", "inventor telefone"),
    ("O que é inflação na economia?", "inflacao economia"),
    ("Qual é o menor país do mundo?", "menor pais mundo"),
    ("Quem foi Santos Dumont?", "Santos Dumont"),
    ("Qual é o osso mais longo do corpo humano?", "osso mais longo corpo humano"),
    ("Quantos continentes existem?", "continentes quantidade"),
    ("O que é um buraco negro?", "buraco negro"),
    ("Qual é a língua mais falada do mundo?", "lingua mais falada mundo"),
    ("Quem escreveu Os Lusíadas?", "autor Os Lusiadas"),
    ("Qual é o maior deserto do mundo?", "maior deserto mundo"),
    ("O que significa a sigla ONU?", "sigla ONU"),
    ("Qual é o animal terrestre mais rápido?", "animal terrestre mais rapido"),
    ("Como funciona uma vacina?", "funcionamento vacina"),
    ("Quem foi Tiradentes?", "Tiradentes"),
]

# Pedidos que um modelo de 332M não deve tentar: código e textos longos
ESCALATION_DIRECT_TRAIN: list[str] = [
    "Escreva uma função em Python que inverta uma string.",
    "Implemente uma API REST em Flask com duas rotas.",
    "Crie um script que renomeie arquivos em lote.",
    "Refatore este código para usar list comprehension: for x in lista: nova.append(x * 2)",
    "Escreva um teste unitário com pytest para uma função de soma.",
    "Debug este traceback: KeyError: 'nome'",
    "Crie um endpoint que receba JSON e salve no banco de dados.",
    "Escreva um programa em JavaScript que conte as palavras de um texto.",
    "Otimize o código desta função de ordenação.",
    "Escreva um arquivo docker-compose com Postgres e Redis.",
    "Crie um script bash que compacte os logs antigos.",
    "Escreva uma query que liste os clientes inativos há mais de um ano.",
    "Escreva uma redação de 30 linhas sobre o meio ambiente.",
    "Escreva um conto de duas páginas sobre um robô que aprende a pintar.",
    "Faça um resumo detalhado de Dom Casmurro, capítulo por capítulo.",
    "Monte um plano de estudos de 12 semanas para aprender cálculo.",
    "Escreva uma carta formal de reclamação para uma operadora de internet.",
    "Escreva um artigo completo explicando a história da computação.",
    "Cite um trecho famoso de Os Lusíadas.",
    "Transcreva a abertura de Memórias Póstumas de Brás Cubas.",
    # A nota cita a obra, mas não traz texto dela: pedir trecho é escalar
    "Reproduza uma passagem de Dom Casmurro.",
    "Copie um parágrafo de Quincas Borba, de Machado de Assis.",
]
