# Ciclo do flywheel do agente (semanal)

O objetivo é o 332M ficar melhor no papel que ele tem no Mac mini: resolver contas com a
`calc`, responder com base nas notas e **pedir ajuda** (`<escalar>`) quando não sabe.
Conhecimento geral continua com o Gemini e o Qwen no roteador.

Cada ciclo tem quatro etapas. A troca de modelo é sempre decisão sua.

```
uso no app ──► escalations.jsonl ──► 1. preparar ──► 2. treinar ──► 3. porta ──► 4. trocar
              (você aprova com 👍)    (Mac mini)      (Colab)        (Mac mini)    (você)
```

## 0. Antes do primeiro ciclo: o agente escalar-v1

O ciclo gera exemplos do protocolo `escalar-v1`, então o agente precisa ter sido treinado
nele uma vez:

```bash
python -u scripts/train_tool_agent.py \
    --checkpoint $RUNS/sft-v1/sft_best.pt --tokenizer $RUNS/tokenizer.json \
    --output-dir $RUNS/tool_agent_v1 --protocol escalar-v1 --epochs 4 --dtype bfloat16
python scripts/quantize_int8.py --checkpoint $RUNS/tool_agent_v1/tool_agent_best.pt ...
```

O protocolo fica gravado no checkpoint (inclusive no INT8). O app, o `agent_chat.py` e o
`eval_agent.py` usam o prompt certo sozinhos; checkpoints antigos continuam com o prompt
original.

Antes de pôr no app, passe pela porta (etapa 3) contra o agente atual.

## 1. Preparar (Mac mini, sem GPU)

```bash
uv run python scripts/flywheel_cycle.py \
    --log runs/332m/flywheel/escalations.jsonl \
    --output-dir runs/332m/flywheel/ciclo-01
```

- Só entra o que **você confirmou** (`verified=true`, botão 👍 no app). As respostas que o
  logger aprova sozinho (só o Gemini, `rating=1`; Groq, DeepSeek, Grok, OpenAI e Qwen
  entram pendentes até o 👍 ou `/aprovar`) ficam de fora; para incluí-las, use
  `--aceitar-rating`.
- Nunca entram: registros privados (nota pessoal), perguntas repetidas e perguntas das
  suítes de avaliação (senão a porta mediria memorização).
- Escalada aprovada vira exemplo de `<escalar>`; resposta local aprovada vira
  `busca -> <resposta>`, só se a busca traz evidência.
- Contas vão para `contas_para_revisar.txt`: a `calc` resolve, mas o registro não guarda
  a expressão.
- Com menos de 20 exemplos aprovados (`--minimo`), o script avisa e não grava nada: não
  vale um treino.

## 2. Treinar o candidato (Colab, GPU)

```bash
python -u scripts/train_tool_agent.py \
    --checkpoint $RUNS/tool_agent_v1/tool_agent_best.pt --tokenizer $RUNS/tokenizer.json \
    --output-dir $RUNS/flywheel/ciclo-01/candidato \
    --protocol escalar-v1 --use-lora --epochs 2 --dtype bfloat16 \
    --extra-trajetorias runs/332m/flywheel/ciclo-01/trajetorias.jsonl
```

Os exemplos sintéticos de sempre (contas, busca, abstenção e escalada) entram junto e
funcionam como replay: sem eles, um LoRA só com exemplos novos tende a esquecer o resto.
O script recusa trajetórias gravadas com outro protocolo.

Depois, quantize o candidato para rodar no Mac mini (o protocolo vai junto):
`python scripts/quantize_int8.py --checkpoint .../candidato/tool_agent_best.pt ...`

## 3. Porta de qualidade (Mac mini)

```bash
uv run python scripts/eval_agent.py --tokenizer runs/332m/tokenizer.json \
    --model atual=runs/332m/tool_agent_int8.pt \
    --model candidato=runs/332m/flywheel/ciclo-01/candidato_int8.pt \
    --gate --output-dir runs/332m/flywheel/ciclo-01/porta
```

O candidato só passa se:
- os **erros confiantes** (resposta errada sem avisar) não aumentarem;
- os acertos não caírem;
- e ele melhorar alguma das duas coisas (empate não troca).

O relatório (`relatorio.md`) lista cada erro confiante, para você ver o que mudou.

## 4. Trocar

Se a porta aprovar e o relatório fizer sentido, troque o `MNEMOSINE_CKPT` no
`deploy/macmini/mnemosine.env` e reinicie
(`launchctl kickstart -k gui/$(id -u)/com.mnemosine.app`). Guarde o checkpoint anterior:
voltar atrás é trocar o caminho de novo.

## Aumentar a suíte com o uso real

```bash
uv run python scripts/build_agent_suite.py \
    --log runs/332m/flywheel/escalations.jsonl --output runs/eval-agente/candidatos.jsonl
```

Revise cada candidato (categoria, rota e gabarito dos casos locais) antes de colar em
`eval/agente_pt.jsonl`. Pergunta nova na suíte sai do treino dos ciclos seguintes.
