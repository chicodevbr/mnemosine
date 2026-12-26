---
title: Mnemosine 332M
emoji: 🧠
colorFrom: indigo
colorTo: blue
sdk: gradio
sdk_version: 5.23.3
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Agente LLM 332M treinado do zero em português (INT8 + Tool Calling)
---

# Mnemosine 332M — Agente em Português (INT8)

Demonstração ao vivo 24/7 do **Mnemosine 332M**, um Large Language Model Decoder-Only
(`RMSNorm`, `RoPE`, `GQA`, `SwiGLU`, `KV-Cache`, `Byte-Level BPE 16k`) pré-treinado do zero
em **6,66 bilhões de tokens em PT-BR**, transformado em agente com **Tool Calling**
(`calc` seguro via AST + `busca` Okapi BM25 + abstenção ancorada + guardrail anti *prompt-injection*)
e comprimido para **INT8 por canal (~335 MB)** para rodar em CPU.

Código-fonte completo: [github.com/chicodevbr/mnemosine](https://github.com/chicodevbr/mnemosine)

## Senha e APIs externas

O modo Auto pode escalar para Gemini, Groq, DeepSeek, Grok ou OpenAI quando as chaves
estão nos secrets do Space. Para ninguém gastar a cota dessas chaves pelo link público,
o app só liga essas APIs quando existe `MNEMOSINE_AUTH=usuario:senha` (que também protege
a interface). `MNEMOSINE_ALLOW_PUBLIC_APIS=1` libera sem senha, por exemplo num Space privado.
