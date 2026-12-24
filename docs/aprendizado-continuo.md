# Aprendizado contínuo barato — o flywheel do Mnemosine

Sim, dá para o modelo ir aprendendo com o uso e com outros modelos sem
gastar muita GPU. O truque é **não** atualizar pesos a cada conversa.
Aprendizado online ingênuo gera esquecimento catastrófico (o modelo
desaprende o resto), envenenamento fácil (qualquer feedback ruim vira
treino) e nenhuma forma de desfazer. O desenho aqui separa três camadas,
da mais barata para a mais cara:

## Camada 1 — Memória/RAG (0 GPU, efeito imediato)

Fatos novos, correções e preferências entram num índice de busca (o repo já
tem BM25 em `src/mnemosine/rag/` e `scripts/rag_chat.py`). Na próxima
resposta o modelo já usa a informação via contexto, sem tocar nos pesos.
É onde "aprender com o uso" deve morar por padrão: rápido, auditável,
apagável e com proveniência (de onde veio cada fato).

Regras: guardar fonte e data de cada item; dado pessoal só com consentimento
e nunca como exemplo de treino; item vencido/contradito sai do índice.

## Camada 2 — Flywheel em lote (minutos de GPU por ciclo)

Periodicamente (semanal, ou quando juntar ~200+ casos), um agente monta um
dataset a partir de quatro fontes, sempre com verificação:

| Fonte | Como entra | Verificação |
|---|---|---|
| Correções do usuário | resposta corrigida vira exemplo | o próprio usuário aprovou |
| Modelo professor (ex.: Qwen 3B aberto) | responde prompts onde o Mnemosine falhou | filtro + dedup; professor só nos casos difíceis |
| Ferramentas | trajetórias calc/busca com resultado exato | o resultado confere mecanicamente |
| Auto-destilação | Mnemosine gera k respostas, verificador/professor escolhe a melhor | rejection sampling (STaR) |

O agente orquestra: o Mnemosine responde; se a confiança é baixa, se a
ferramenta discorda ou se o usuário corrige, o caso é registrado em
`feedback.jsonl` (formato em `src/mnemosine/posttrain/feedback.py`) e,
quando importa, escalado para o professor/RAG na hora. O aprendizado em
pesos acontece depois, em lote, nunca no caminho da conversa.

```bash
# 1. Curadoria: feedback aprovado + replay antigo (anti-esquecimento)
python scripts/curate_feedback.py \
    --feedback runs/feedback/feedback.jsonl \
    --replay runs/feedback/replay_sft.jsonl \
    --replay-ratio 1.0 \
    --output runs/feedback/flywheel_sft.jsonl

# 2. LoRA candidato sobre o SFT atual (minutos, não horas)
python -u scripts/sft_pt.py \
    --checkpoint $RUNS_DIR/sft-v1/sft_best.pt \
    --tokenizer $RUNS_DIR/tokenizer.json \
    --jsonl runs/feedback/flywheel_sft.jsonl \
    --output-dir runs/feedback/candidato \
    --epochs 2 --learning-rate 5e-5 \
    --use-lora --lora-rank 16 \
    --evals-per-epoch 2 --dtype bfloat16

# 3. Porta de qualidade: candidato vs atual na suíte fixa
python scripts/compare_checkpoints.py \
    --model atual=$RUNS_DIR/sft-v1/sft_best.pt \
    --model candidato=runs/feedback/candidato/sft_best.pt \
    --tokenizer $RUNS_DIR/tokenizer.json \
    --mode chat \
    --output-dir runs/feedback/eval
```

**Promoção só com vitória**: o adaptador candidato só substitui o atual se
ganhar na suíte fixa (e não regredir em abstenção/formato). Cada versão fica
salva com data e dataset usado — rollback é trocar o arquivo. Guarde uma
amostra do SFT original como `replay_sft.jsonl` desde o primeiro ciclo:
sem replay, treinar só em correções recentes degrada o resto.

Custo de um ciclo típico (500–2.000 exemplos): o professor roda em lote por
minutos, o LoRA treina em minutos numa L4/A100, e a avaliação são 20 prompts
greedy. Ordens de magnitude abaixo de um pré-treino.

## Camada 3 — Destilação direcionada (quando o eval aponta um buraco)

Se a suíte fixa mostra fraqueza numa categoria (ex.: raciocínio, formato),
gere dados sintéticos **daquela categoria** com o professor
(`scripts/distill_from_teacher.py` já faz RAG-QA e chat a partir de
Wikipedia/Alpaca) e rode um ciclo da camada 2. Destilar tudo, sempre, só
transforma o aluno num clone pior do professor — e gasta GPU à toa.

## O que não fazer

- **Atualizar pesos por conversa**: esquecimento, envenenamento, sem rollback.
- **Treinar com feedback sem verificação**: elogio/erro do usuário e saída
  do professor entram só aprovados (`rating>0` ou `verified=true`).
- **Dado privado em treino**: registros `private=true` são descartados na
  curadoria; memória pessoal mora na camada 1, apagável.
- **Promover sem eval**: "parece melhor" não é critério; a suíte fixa é.
- **GRPO/CPT longo como rotina**: caros demais para o orçamento; ficam como
  experimento pontual, se um dia fizer sentido.
