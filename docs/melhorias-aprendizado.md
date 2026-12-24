# Melhorias para o aprendizado do Mnemosine

Análise feita sobre o pré-treino do 332M (`configs/large_pt_a100_350m.yaml`,
`src/mnemosine/train/`, `src/mnemosine/data/`) e o pós-treino. As melhorias
estão em ordem de **ganho esperado por custo**. As que já estão implementadas
nesta branch são opcionais: os padrões antigos continuam iguais, então as
configs atuais reproduzem os mesmos resultados.

| # | Melhoria | Status | Custo | Ganho esperado |
|---|---|---|---|---|
| 1 | Amostragem sem reposição (`sampling: epoch`) | ✅ implementado | zero | alto: ~1/3 do corpus nunca era visto |
| 2 | Schedule WSD + `stable.pt` (pré-treino continuado) | ✅ implementado | zero | médio, e destrava o item 3 |
| 3 | Estender o treino do 332M além de Chinchilla | proposta | GPU | alto |
| 4 | Recozimento (annealing) com dados de alta qualidade no decaimento | proposta | baixo | médio-alto |
| 5 | Filtro de qualidade por classificador (estilo FineWeb-Edu) | proposta | médio | alto |
| 6 | Validação maior e fixa (melhor escolha do `best.pt`) | proposta | baixo | evita escolher um checkpoint por ruído |
| 7 | Média de checkpoints do decaimento | proposta | zero | baixo-médio, grátis |
| 8 | Tokenizador treinado com mais texto / 32k | proposta | alto (refaz o pré-treino) | médio |
| 9 | Máscara de documento na atenção | proposta | médio | baixo com ctx 1024 |
| 10 | Um `.item()` por passo no loop | ✅ implementado | zero | throughput (+1–3%) |

---

## 1. Amostragem sem reposição: `sampling: epoch` ✅

**Problema.** `TokenMemmapDataset.sample_batch` sorteia o início de cada janela
**com reposição**. No 332M foram 6,66B tokens sorteados sobre ~6,18B tokens de
corpus (razão ≈ 1,08). Com reposição, a fração do corpus coberta pelo menos uma
vez é `1 − e^(−1,08) ≈ 66%`: **cerca de 2B tokens (34%) nunca foram vistos**,
e outra parte foi vista 2 ou 3 vezes. Ou seja, o modelo treinou o equivalente a
~4B tokens únicos, não 6,18B.

**Solução.** `EpochBlockSampler` (`src/mnemosine/data/dataset.py`) percorre
todos os blocos não sobrepostos numa ordem embaralhada por época, com um
deslocamento de fronteira sorteado a cada época. Ele não guarda estado: o lote
do micro-passo `i` depende só de `i` e da seed, então `--resume` continua do
ponto exato. O `metrics.jsonl` passa a registrar `epoch`.

```bash
uv run python scripts/pretrain.py --config configs/large_pt_a100_350m.yaml --sampling epoch
```

## 2. Schedule WSD (Warmup-Stable-Decay) e `stable.pt` ✅

**Problema.** O cosseno depende de `max_steps` desde o passo 0. Para treinar
mais tokens depois, ou se reinicia do zero ou se emenda um segundo cosseno, que
volta o LR para cima e perde parte do que foi ganho.

**Solução.** `lr_schedule: wsd` (`get_wsd_lr` em `src/mnemosine/train/optim.py`):
warmup, platô em `max_lr` e decaimento `1 − sqrt` nos últimos `decay_fraction`
dos passos (padrão 20%). Hägele et al. (2024, *Scaling Laws and Compute-Optimal
Training Beyond Fixed Training Durations*) mostram que isso iguala ou supera o
cosseno e deixa estender o treino. O trainer grava `stable.pt` no último passo
do platô. Para estender, basta retomar dele com um `max_steps` maior:

```bash
# treino original
uv run python scripts/pretrain.py --config configs/large_pt_a100_350m.yaml \
    --lr-schedule wsd --sampling epoch
# depois: +50% de tokens, sem refazer nada
uv run python scripts/pretrain.py --config configs/large_pt_a100_350m.yaml \
    --lr-schedule wsd --sampling epoch --max-steps 19050 \
    --resume runs/large-pt-350m-6p65b/stable.pt
```

Com WSD, vale usar `min_lr` bem menor (0 a 1% de `max_lr`): o decaimento curto
até perto de zero é de onde vem boa parte do ganho final.

## 3. Treinar o 332M além de Chinchilla (proposta)

Chinchilla (20 tokens/parâmetro) minimiza o custo **de treino**. Para um modelo
pequeno que vai rodar muito (agente offline, INT8), compensa treinar bem mais:
Llama 3 8B viu ~1.900 tokens/parâmetro e ainda melhorava. Para o 332M,
**15–30B tokens** é um alvo razoável. Repetir dados até ~4 épocas custa quase o
mesmo que dados novos (Muennighoff et al., 2023, *Scaling Data-Constrained
Language Models*). Com os itens 1 e 2 dá para fazer isso aos poucos, a partir
do `stable.pt`, sem decidir o total de antemão.

Ordem sugerida: (a) treinar de novo os 6,66B com `--sampling epoch --lr-schedule wsd`
e comparar em BPB no mesmo texto do Machado (hoje: 1,5411); (b) estender a
partir do `stable.pt` em blocos de +6B tokens, medindo o BPB a cada bloco.

## 4. Recozimento com dados de alta qualidade (proposta)

No decaimento do WSD, trocar a mistura para fontes de mais qualidade
(Wikipedia PT, texto educacional filtrado pelo item 5, uma fração pequena de
instruções). Isso é o que MiniCPM, Llama 3 e OLMo 2 chamam de *annealing* ou
*mid-training*. Custo baixo: basta gerar um `anneal.bin` com
`scripts/prepare_documents.py` e trocar `train_bin` ao retomar do `stable.pt`.
Isso exige um parâmetro `--train-bin` no `pretrain.py`.

## 5. Filtro de qualidade por classificador (proposta)

`passes_quality_filter` só olha tamanho, fração de letras e linhas repetidas.
O maior ganho por token na literatura recente vem de filtrar por valor
educacional (FineWeb-Edu: cerca de 3× menos tokens para o mesmo desempenho).
Receita barata e alinhada ao princípio "código orquestra, IA só julga":

1. o Qwen2.5-3B (já usado na destilação) dá nota de 0 a 5 a ~50k documentos
   PT, com saída JSON validada;
2. treinar um classificador leve (fastText ou regressão sobre embeddings) com
   essas notas;
3. aplicar no corpus inteiro e guardar a nota junto de cada documento, para
   ficar rastreável;
4. usar nota ≥ 3 no recozimento (item 4) e, se sobrar dado, no pré-treino todo.

## 6. Validação maior e fixa (proposta)

No 332M o `val.bin` já tem 31,5M tokens (42.434 documentos), mas o `evaluate.py`
usa `max_blocks=200` (~204k tokens) e `evaluate_model` no loop sorteia 20×16
janelas aleatórias dele. A diferença entre as duas medidas do 332M (2,6550 contra
2,6967 no loop) mostra o tamanho do ruído, e é com essa medida que o `best.pt`
é escolhido. Sugestão:

- no loop, avaliar blocos **fixos e não sobrepostos** (`val_dataset[i]`), não janelas sorteadas;
- aumentar `max_blocks` no `evaluate.py` quando houver `val.bin` grande;
- registrar BPB no loop também (bytes por token do `val.bin`), porque é a única
  métrica comparável entre tokenizadores.

## 7. Média de checkpoints do decaimento (proposta)

Fazer a média dos pesos dos últimos N checkpoints do decaimento (ou manter uma
EMA) costuma dar uma queda pequena e grátis de loss (*model soups*,
LAWA). É um script pequeno sobre `save_checkpoint`/`load_checkpoint`.

## 8. Tokenizador (proposta, refaz o pré-treino)

O BPE de 16.384 tokens foi treinado sobre **4M caracteres**. Isso é pouco para
cobrir o português da web, e mesmo assim chega a 4,08 bytes/token. Treinar com
≥500 MB de amostra e testar 32k de vocabulário deve melhorar a compressão: mais
texto por janela de 1024 e mais texto por FLOP. Como isso refaz o pré-treino,
só vale junto com o item 3. Antes, medir bytes/token no `val.bin` com 16k e 32k.

## 9. Máscara de documento na atenção (proposta)

O packing separa documentos com `<|eos|>`, mas a atenção ainda enxerga o
documento anterior dentro da janela. Com ctx 1024 o efeito é pequeno; se o
contexto subir para 2048–4096 (útil para RAG e agentes), vale usar
`flex_attention` com máscara por documento.

## 10. Um `.item()` por passo ✅

O loop chamava `out.loss.item()` em cada micro-lote, ou seja, 32 sincronizações
CPU↔GPU por passo no 332M. Agora a loss é acumulada no device e lida uma vez
por passo. Ganho pequeno de throughput, que vira mais tokens na mesma hora de A100.

---

## Pós-treino: pontos rápidos

- **SFT:** com `val_loss = 1,7538` e o gap de overfit já visto no 123M, o
  próximo ganho vem de qualidade, não de volume: mais pares destilados do
  professor e filtrados por verificação (o flywheel do `aprendizado-continuo.md`).
- **Base melhor antes de tudo:** os itens 1 a 4 melhoram o modelo base, e o
  ganho passa para SFT, DPO, GRPO e o agente sem mudar nada no pós-treino.
