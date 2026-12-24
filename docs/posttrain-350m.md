# Pós-treino do Mnemosine ~332M — roteiro barato em GPU

Ordem pensada para gastar pouca GPU: medir antes de treinar, um SFT curto,
e só depois qualquer coisa mais cara. Notebook pronto:
`notebooks/colab_posttrain_350m.ipynb`. Receita em `configs/sft_350m.yaml`.

## 0. Congelar o modelo base

Antes de qualquer SFT, copie `best.pt`, `latest.pt`, `tokenizer.json`,
`data_recipe.json` e o log final para uma pasta `base-freeze/` no Drive e
anote o hash (`sha256sum`). Sem isso, depois do SFT não dá para saber o que
o pré-treino de 6,66B tokens realmente comprou.

Se `data/processed/val.bin` ainda existir na sessão do Colab, copie para o
Drive também (~63 MB): ele é o conjunto de validação limpo (documentos fora
do treino) e não se regenera sem baixar o corpus de novo.

## 1. Avaliar o base (minutos de GPU)

Perplexidade no `val.bin` limpo, se disponível:

```bash
python scripts/evaluate.py \
    --checkpoint $RUNS_DIR/best.pt \
    --tokenizer $RUNS_DIR/tokenizer.json \
    --val-bin $RUNS_DIR/val.bin \
    --prompt "A inteligência artificial no Brasil" \
    --max-new-tokens 120
```

Comparação 123M vs 332M na suíte fixa (`eval/prompts_pt.jsonl`), modo
continuação, decodificação greedy (determinística):

Cada modelo tem o próprio tokenizador (cada corrida treina o seu BPE), então
passe o do 123M junto com o checkpoint dele:

```bash
python scripts/compare_checkpoints.py \
    --model 123M-base=$MEDIUM_DIR/best.pt:$MEDIUM_DIR/tokenizer.json \
    --model 332M-base=$RUNS_DIR/best.pt \
    --tokenizer $RUNS_DIR/tokenizer.json \
    --mode base \
    --output-dir $RUNS_DIR/eval
```

Perda e perplexidade de modelos com tokenizadores e `val.bin` diferentes não
se comparam. Para saber se o 332M ficou melhor que o 123M, meça os dois em
bits por byte no mesmo texto (roda em T4 ou CPU):

```bash
python scripts/download_pt_corpus.py   # data/raw/machado_pt.txt
python scripts/evaluate.py --checkpoint $RUNS_DIR/best.pt \
    --tokenizer $RUNS_DIR/tokenizer.json --text data/raw/machado_pt.txt
python scripts/evaluate.py --checkpoint $MEDIUM_DIR/best.pt \
    --tokenizer $MEDIUM_DIR/tokenizer.json --text data/raw/machado_pt.txt
```

Leia o `compare_base.md` lado a lado. As métricas automáticas
(distinct-2, 4-gramas repetidos, parada em EOS) só apontam degeneração;
qualidade se julga lendo.

## 2. SFT v1 (dezenas de minutos de GPU)

2 épocas, full fine-tuning, mistura Canarim/Aira/Alpaca com teto por fonte,
dedup entre fontes, ~40 exemplos sintéticos de abstenção (cada pergunta uma
vez só) e avaliação a cada meia época (o melhor checkpoint pode ser o de meia
época). Se a GPU apertar, `--epochs 1` entrega quase todo o ganho: no SFT
anterior a 2ª época levou a validação só de 1,7694 para 1,7538, e a 3ª piorou
(1,8229).

```bash
python -u scripts/sft_pt.py \
    --checkpoint $RUNS_DIR/best.pt \
    --tokenizer $RUNS_DIR/tokenizer.json \
    --output-dir $RUNS_DIR/sft-v1 \
    --source canarim aira alpaca \
    --source-cap canarim=12000 --source-cap aira=10000 --source-cap alpaca=8000 \
    --max-examples 30000 \
    --epochs 2 --evals-per-epoch 2 \
    --abstention-examples 40 \
    --batch-size 8 --grad-accum-steps 4 \
    --learning-rate 5e-5 \
    --dtype bfloat16
```

Saída em pasta separada (`sft-v1/sft_best.pt`) para nunca sobrescrever o base.

A `val_loss` do SFT v1 não se compara com a do SFT antigo (1,7538): a mistura
e o conjunto de validação são outros. A comparação entre os dois é a suíte fixa.

## 3. Avaliar o SFT na mesma suíte, modo chat

```bash
python scripts/compare_checkpoints.py \
    --model 332M-sft=$RUNS_DIR/sft-v1/sft_best.pt \
    --tokenizer $RUNS_DIR/tokenizer.json \
    --mode chat \
    --output-dir $RUNS_DIR/eval
```

Confira especialmente as categorias `abstencao` (deve admitir limite, não
inventar) e `instrucao` (formato pedido). Se o SFT regrediu em relação ao
esperado, o próximo passo é ajustar dados/LR — não treinar mais épocas.

## 4. Depois, nesta ordem de custo/benefício

1. **Tool calling + RAG** (`scripts/train_tool_agent.py`, `scripts/rag_chat.py`):
   um modelo de 332M com calculadora e busca BM25 é mais útil que um modelo
   maior sem ferramentas. Métrica objetiva: % de chamadas corretas.
2. **Flywheel de aprendizado contínuo** (`docs/aprendizado-continuo.md`):
   memória/RAG sem GPU + LoRA periódico de minutos, promovido só se ganhar
   na suíte fixa.
3. **DPO curto com LoRA**, só se o SFT sair verboso/repetitivo.
4. **Empacotar**: exportar, quantizar (int8 ≈ 330 MB), model card honesto,
   tabela 123M vs 332M no README.

Evitar por enquanto: modelo maior, CPT longo e GRPO — todos caros em GPU
para ganho incerto neste tamanho.
