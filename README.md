# Mnemosine

Projeto de estudo prático para construir, treinar e alinhar **Large Language Models (LLMs) do zero**, com foco inicial em **português (PT-BR)**.

## Roteiro de Estudo e Implementação

- [x] **Fase 0 — Fundação do Projeto**: estrutura modular, `uv`, configuração de experimentos, reprodutibilidade e testes.
- [x] **Fase 0.5 — Revisão de Backpropagation na Mão (`autograd/`)**: motor de diferenciação automática escalar e operações matriciais em NumPy (linear, softmax, cross-entropy, RMSNorm, attention) validadas contra PyTorch.
- [x] **Fase 1 — Tokenização (`tokenizer/`)**: tokenizador por caractere (`CharTokenizer`) e **BPE** do zero (`BPETokenizer`) avaliado em corpus em português.
- [x] **Fase 2 — Arquitetura Transformer (`model/`)**: Decoder-only moderno com `RMSNorm`, `RoPE`, `Causal Self-Attention` / `GQA`, `SwiGLU` e geração com `KV-Cache`.
- [x] **Fase 3 — Pré-treinamento (`data/`, `train/`)**: preparação de corpus em PT-BR com `memmap`, `AdamW`, *warmup + cosine decay*, *gradient clipping/accumulation* e *checkpointing*.
- [x] **Fase 4 — Pós-treinamento (`posttrain/`)**: SFT (*Supervised Fine-Tuning*) com *loss masking*, LoRA do zero e alinhamento com DPO.
- [x] **Fase 5 — Avaliação e Escala (`eval/`)**: *perplexity* determinística, *bits-per-byte* (BPB), comparação de decodificação, suporte automático `bf16`/`fp16` para GPU/Colab (`notebooks/colab_train_pt.ipynb`) e estimativa de FLOPs.

## Estrutura do Repositório

```text
mnemosine/
├── pyproject.toml           # Dependências e configuração de build/lint/test
├── configs/                 # Configurações YAML de experimentos (CPU e GPU)
├── data/                    # Organização de datasets PT-BR (dados brutos ignorados no git)
├── src/mnemosine/
│   ├── autograd/            # Fase 0.5: Backpropagation na mão (NumPy)
│   ├── tokenizer/           # Fase 1: CharTokenizer e BPETokenizer
│   ├── model/               # Fase 2: Blocos Transformer e KV-Cache
│   ├── data/                # Fase 3: Datasets com memmap e DataLoader
│   ├── train/               # Fase 3: Loop de pré-treinamento e schedulers
│   ├── posttrain/           # Fase 4: SFT, LoRA e DPO
│   ├── eval/                # Fase 5: Métricas e geração de texto
│   └── utils.py             # Seeds, detecção de device, config e logging
├── scripts/                 # Scripts CLI para treino, tokenização e inferência
├── notebooks/               # Cadernos exploratórios e visualizações
└── tests/                   # Testes unitários (pytest)
```

## Como Rodar

Instalar dependências com `uv`:

```bash
uv sync
```

Os scripts que baixam datasets do Hugging Face ou usam modelos open-weight (`datasets`, `transformers`, `accelerate`) ficam num extra opcional, com as versões fixadas no `pyproject.toml`:

```bash
uv sync --extra hf
```

Executar os testes:

```bash
uv run pytest
```

Verificar formatação/lint com Ruff:

```bash
uv run ruff check .
```

## Fluxo Completo (Local ou Google Colab)

```bash
# 1. Baixar corpus PT-BR (Machado de Assis), treinar BPE e gerar binários memmap
uv run python scripts/download_pt_corpus.py
uv run python scripts/train_tokenizer.py --vocab-size 2048
uv run python scripts/prepare_data.py --tokenizer runs/tokenizers/bpe_pt_2048.json

# 2. Pré-treinar o modelo (CPU ou GPU)
uv run python scripts/pretrain.py --config configs/tiny_pt_cpu.yaml

# 3. Avaliar Perplexity / Bits-per-Byte e gerar texto
uv run python scripts/evaluate.py --checkpoint runs/tiny-pt-cpu/best.pt
uv run python scripts/generate.py --checkpoint runs/tiny-pt-cpu/best.pt --prompt "Uma noite destas,"

# 4. Pós-treinamento (LoRA -> SFT -> Merge -> DPO)
uv run python scripts/demo_posttrain.py
```

Para treinar em GPU no **Google Colab**:
- Teste rápido (1M parâmetros, Machado de Assis): [notebooks/colab_train_pt.ipynb](notebooks/colab_train_pt.ipynb)
- Treino médio na **A100** (33,5M parâmetros, Wikipedia PT + SFT): [notebooks/colab_train_33m_a100.ipynb](notebooks/colab_train_33m_a100.ipynb)
- Treino em escala na **A100/L4** (~123M parâmetros, 1 GB FineWeb-2 + Wikipedia PT + SFT 30k): [notebooks/colab_train_125m_a100.ipynb](notebooks/colab_train_125m_a100.ipynb)
- **Receita Chinchilla 2,5B tokens** (~123M, dedup multi-fonte + filtro + packing `<|eos|>`): [notebooks/colab_train_125m_2p5b_chinchilla.ipynb](notebooks/colab_train_125m_2p5b_chinchilla.ipynb)
- Alinhamento **DPO + Context-Grounded SFT + RAG (BM25)** sobre o 123M (roda até em T4/L4): [notebooks/colab_dpo_rag_125m.ipynb](notebooks/colab_dpo_rag_125m.ipynb)
- **Open-Weight (`Qwen2.5-3B`) + RAG BM25 + Destilação Professor → Aluno (`Mnemosine 123M`)**: [notebooks/colab_qwen_rag_distill.ipynb](notebooks/colab_qwen_rag_distill.ipynb)
- **GRPO / RLVR (estilo DeepSeek-R1) do zero** em PT-BR (`Qwen2.5-1.5B` + `Mnemosine 123M`): [notebooks/colab_grpo_reasoning.ipynb](notebooks/colab_grpo_reasoning.ipynb)
- **Tool Calling & Agente do zero (`calc` AST + `busca` BM25 + `<obs>` loss masking)**: [notebooks/colab_tool_calling_agent.ipynb](notebooks/colab_tool_calling_agent.ipynb)
