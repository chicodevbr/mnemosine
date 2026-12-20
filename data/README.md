# Dados (Corpus PT-BR)

As pastas `data/raw/` e `data/processed/` ficam fora do Git (`.gitignore`) para manter o repositório leve.

## Sugestões de fontes iniciais em português

1. **Validação rápida em CPU (1–5 MB):** obras em domínio público (ex.: Machado de Assis, Aluísio Azevedo) ou subconjunto de contos simples em PT-BR.
2. **Pré-treinamento pequeno em GPU (50–500 MB):** traduções/versões em PT-BR do *TinyStories*, Wikipedia em português limpa ou subconjuntos filtrados do FineWeb2 / CulturaX (PT).
3. **Pós-treinamento (SFT / DPO):** pares de instrução e resposta em português com licença aberta.
