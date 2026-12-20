# Scripts CLI

Esta pasta reunirá os pontos de entrada de linha de comando do projeto conforme avançarmos nas fases:

- `prepare_data.py` — baixa, limpa e pré-tokeniza textos em PT-BR para `.bin`.
- `train_tokenizer.py` — treina e salva o tokenizador (Char ou BPE).
- `pretrain.py` — executa o pré-treinamento a partir de um YAML em `configs/`.
- `generate.py` — gera texto a partir de um checkpoint salvo.
- `sft.py` / `dpo.py` — scripts de pós-treinamento.
