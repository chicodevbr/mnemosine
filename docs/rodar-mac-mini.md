# Rodando o Mnemosine 332M (INT8) 24/7 no Mac mini (Catalina / Intel)

Guia prático para subir o seu **Agente Mnemosine 332M quantizado em INT8 (~335 MB)**
como servidor pessoal local e acessar do celular 24/7 a custo **R$ 0/mês**.

---

## Pré-requisito (arquivos no Google Drive)

Garanta que você já gerou o `tool_agent_int8.pt` (~335 MB) rodando a **Célula 3** do
[`notebooks/colab_deploy_hf_space.ipynb`](../notebooks/colab_deploy_hf_space.ipynb)
(em CPU grátis no Colab). Você vai precisar baixar apenas **2 arquivos** do Drive:

- `MyDrive/mnemosine_runs/large-pt-350m-6.65b/tool_agent/tool_agent_int8.pt` (~335 MB)
- `MyDrive/mnemosine_runs/large-pt-350m-6.65b/tokenizer.json` (~500 KB)

---

## Passo 1 — Instalar o `uv` e baixar o repositório no Mac mini

Abra o **Terminal** no Mac mini e rode:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
git clone https://github.com/chicodevbr/mnemosine.git
cd mnemosine
```

> **Sem `git` instalado no Catalina?** Baixe o `.zip` direto sem precisar do Xcode:
> ```bash
> curl -L https://github.com/chicodevbr/mnemosine/archive/refs/heads/main.zip -o mnemosine.zip
> unzip mnemosine.zip
> mv mnemosine-main mnemosine
> cd mnemosine
> ```

---

## Passo 2 — Instalar dependências e validar PyTorch no Catalina

O `pyproject.toml` já fixa versões compatíveis com **macOS Intel x86_64** (`torch==2.2.2` + `numpy<2`):

```bash
uv sync
uv run python -c "import torch; print('PyTorch OK:', torch.__version__)"
uv run pytest tests/test_quant.py tests/test_agents.py
```

Se aparecer **`PyTorch OK: 2.2.2`** e **todos os testes passarem**, o Catalina suportou tudo de primeira!

> **Se o Catalina reclamar de versão do macOS (`dyld` / SDK 11+) no `torch 2.2.2`:**
> Tente instalar o PyTorch 2.1.2 ou 2.0.1 manualmente na `.venv`:
> ```bash
> uv pip install "torch==2.1.2" "numpy<2"
> uv run python -c "import torch; print('PyTorch OK:', torch.__version__)"
> ```
> Se ainda falhar no macOS 10.15, veja o **Plano B** no final deste documento.

---

## Passo 3 — Colocar os 2 arquivos do modelo em `runs/332m/`

Crie a pasta e mova os arquivos baixados do Google Drive (ex.: da pasta `~/Downloads`):

```bash
mkdir -p runs/332m
mv ~/Downloads/tool_agent_int8.pt runs/332m/
mv ~/Downloads/tokenizer.json runs/332m/
ls -lh runs/332m/
```

---

## Passo 4 — Testar no terminal e subir a interface web bonita

### 4a. Teste rápido no terminal (mede latência real na sua CPU)

```bash
uv run python scripts/agent_chat.py \
    --checkpoint runs/332m/tool_agent_int8.pt \
    --tokenizer runs/332m/tokenizer.json \
    --show-trace \
    --prompts \
        "Um livro custa 48 reais e está com 25% de desconto. Quanto pago?" \
        "Qual é a capital do Brasil e em que região ela fica?"
```

Para conversar interativamente no terminal, rode o mesmo comando **sem** `--prompts`.

### 4b. Subir o chat visual (dark mode mobile-first) na porta `7860`

```bash
./deploy/macmini/iniciar.sh
```

O script usa `runs/332m/` por padrão, grava as notas que você indexar em
`runs/332m/notas/` (elas voltam depois de reiniciar) e só aceita conexões do
próprio Mac mini (`127.0.0.1`). Para mudar caminhos, backend ou senha, copie
`deploy/macmini/mnemosine.env.exemplo` para `deploy/macmini/mnemosine.env`
(esse arquivo fica fora do git).

Abra no navegador do Mac mini: **`http://localhost:7860`**

> **Dica se o `gradio 5` pedir macOS mais novo no Catalina:** tente `--with "gradio==4.44.1"`.

### 4c. Modo híbrido: escalar para Google Gemini (API) e Qwen2.5-1.5B (local sob demanda)

A interface web e o `scripts/agent_chat.py` agora vêm com **roteamento híbrido de 3 camadas**:
- **`⚡ Auto` (padrão na web):** tenta o **Mnemosine 332M** local primeiro (`calc` + `busca` nas suas notas). Se ele se abstiver ou o pedido for código/prompt longo, escala automaticamente para o **Google Gemini**, que recebe só os trechos da base geral: as notas que você indexou ficam na máquina (para mandá-las também, `MNEMOSINE_NOTAS_PESSOAIS_NAS_APIS=1`). Pedir para resumir ou citar uma nota sua ("resuma a reunião com a Ana") fica no 332M local.
- **`🧠 Mnemosine 332M`:** força 100% local no seu modelo.
- **`🦙 Qwen 1.5B (local)`:** carrega `Qwen/Qwen2.5-1.5B-Instruct` **sob demanda** (só ocupa RAM na primeira vez que você selecionar; ~6 GB de RAM em float32 na CPU, ~45s no i5 2012).
- **`✨ Gemini (API)`:** chama a API REST do Google Gemini direto (`urllib` puro, zero SDK extra).

1. **Ativar Google Gemini** (crie uma chave em https://aistudio.google.com/apikey) no seu `deploy/macmini/mnemosine.env`:
   ```bash
   cat >> deploy/macmini/mnemosine.env <<'EOF'
   GEMINI_API_KEY=COLE_SUA_CHAVE_AQUI
   GEMINI_MODEL=gemini-3.5-flash-lite
   EOF
   ```
2. **(Opcional) Habilitar Qwen local sob demanda:** instale apenas `transformers` com *wheels* prontos para macOS Catalina Intel (sem `datasets`/`pyarrow`):
   ```bash
   uv pip install "transformers==4.46.3" "tokenizers==0.20.3" "safetensors==0.4.5"
   ```
   *(O `./deploy/macmini/iniciar.sh` detecta automaticamente o `transformers` na `.venv` e o preserva. Para trocar para um Qwen menor/mais rápido no i5, adicione `MNEMOSINE_QWEN_MODEL=Qwen/Qwen2.5-0.5B-Instruct` no `mnemosine.env`.)*
3. **Testar no terminal com troca rápida de motor (`/auto`, `/mnemosine`, `/qwen`, `/gemini`):**
   ```bash
   uv run python scripts/agent_chat.py --checkpoint runs/332m/tool_agent_int8.pt --tokenizer runs/332m/tokenizer.json --cpu-backend fp32 --mode auto --flywheel-log runs/332m/flywheel/escalations.jsonl --show-trace
   ```
4. **Quando a escalada não acontece ou o Qwen responde mal (o que conferir):**
   - **Gemini falhou (sem rede, cota 429, bloqueio):** no modo `auto` a resposta não quebra mais. Fica a resposta do Mnemosine, e o motivo da falha aparece na etiqueta de escalada. Para usar o Qwen nesses casos, ligue `MNEMOSINE_QWEN_FALLBACK=1` no `mnemosine.env`.
   - **"Gemini gastou o limite de tokens antes de responder":** os Gemini 3.x raciocinam antes de responder, e esses tokens contam no limite. Defina `GEMINI_THINKING_LEVEL=minimal`.
   - **Qwen demora muito:** baixe o modelo uma vez antes de subir (`uv run --no-sync python -c "from transformers import AutoModelForCausalLM as M; M.from_pretrained('Qwen/Qwen2.5-1.5B-Instruct')"`), para o primeiro uso na interface não incluir o download. Respostas mais curtas: `MNEMOSINE_QWEN_MAX_TOKENS=160`. Mais leve ainda: `MNEMOSINE_QWEN_MODEL=Qwen/Qwen2.5-0.5B-Instruct` (pior em qualidade).
   - **Qwen respondendo com a nota errada:** ele agora só recebe as notas que cobrem a pergunta. Notas sem relação, como a de Brasília numa pergunta sobre a França, ficam de fora.
5. **Coleta automática para o Mnemosine aprender (*Data Flywheel*):** o ciclo semanal (preparar, treinar, porta de qualidade e troca) está em [`docs/ciclo-flywheel.md`](ciclo-flywheel.md).
   Ao rodar `./deploy/macmini/iniciar.sh`, toda escalada para **Gemini** ou **Qwen** já é gravada em `runs/332m/flywheel/escalations.jsonl` (com `private=true` automático se usou alguma nota pessoal sua, para não vazar dados privados para o treino). Quando juntar exemplos suficientes, transforme em dataset de SFT/LoRA com:
   ```bash
   uv run python scripts/curate_feedback.py --feedback runs/332m/flywheel/escalations.jsonl --output runs/332m/flywheel/flywheel_sft.jsonl
   ```

---

## Passo 5 — Acessar 24/7 pelo celular (grátis e seguro)

### Opção recomendada (privada): **Tailscale**
1. Instale o **Tailscale** no Mac mini (https://tailscale.com/download/mac) e no seu **celular** (App Store / Play Store) usando a mesma conta.
   Confira na página de download se a versão atual ainda roda no Catalina; se não rodar, use a opção com senha abaixo ou o Plano B.
2. Publique a interface só dentro da sua rede Tailscale, com HTTPS:
   ```bash
   tailscale serve --bg 7860
   tailscale serve status   # mostra o endereço https://<nome-do-mac>.<sua-rede>.ts.net
   ```
3. No navegador do celular (de qualquer lugar, até no 4G/5G!), abra o endereço `https://...ts.net` mostrado.
4. Salve nos favoritos / *"Adicionar à Tela de Início"* para usar como um app nativo!

> **Por que não abrir direto em `0.0.0.0:7860`?** Assim a interface fica aberta para
> qualquer aparelho do Wi-Fi da casa, sem senha, inclusive para indexar notas que o
> agente passa a usar como fonte. Se precisar abrir na rede, ligue a senha no
> `deploy/macmini/mnemosine.env`:
> ```bash
> MNEMOSINE_HOST=0.0.0.0
> MNEMOSINE_AUTH=usuario:senha-forte
> ```

### Subir sozinho ao ligar e voltar se cair (`launchd`)

```bash
mkdir -p ~/Library/LaunchAgents ~/Library/Logs
sed -e "s#__REPO__#$PWD#g" -e "s#__HOME__#$HOME#g" deploy/macmini/com.mnemosine.app.plist \
    > ~/Library/LaunchAgents/com.mnemosine.app.plist
launchctl load -w ~/Library/LaunchAgents/com.mnemosine.app.plist
tail -f ~/Library/Logs/mnemosine.log   # acompanhar (Ctrl+C sai do tail, o app continua)
```

Para parar: `launchctl unload -w ~/Library/LaunchAgents/com.mnemosine.app.plist`.
Depois de um `git pull`, reinicie com `launchctl kickstart -k gui/$(id -u)/com.mnemosine.app`.
O agente sobe quando o seu usuário entra; para voltar sozinho após falta de luz,
ative também o login automático em **Preferências do Sistema → Usuários e Grupos**.

### Configuração de energia para rodar 24/7 no Mac mini
Em **Preferências do Sistema → Economizador de Energia**:
- Marque **"Impedir que o computador entre em repouso automaticamente quando o monitor estiver desligado"**.
- Marque **"Iniciar automaticamente após uma falta de energia"**.

---

## Passo 6 — Mnemosine CLI híbrido no terminal (estilo mini `agy` / Claude Code)

Para usar o Mnemosine direto no terminal do Mac mini (lendo arquivos, buscando código, editando com prévia de *diff* colorido e rodando `pytest`/`git` com confirmação), instale o comando `mnemosine` uma vez:

```bash
uv tool install --editable .
```

Depois, de **qualquer pasta**:

```bash
cd ~/meu-outro-projeto
mnemosine                       # o workspace é a pasta atual
mnemosine -p "Liste os arquivos em scripts/ e resuma o que cada um faz"
mnemosine --mostrar-config      # de onde vieram configuração, modelo e notas
```

- **Editável:** o comando roda o código do repositório. Um `git pull` já atualiza o CLI; só reinstale (`uv tool install --editable --reinstall .`) se mudarem as dependências.
- **Configuração:** em modo editável, o `deploy/macmini/mnemosine.env` do repositório e o modelo em `runs/332m/` continuam valendo, de qualquer pasta. Para uma configuração só do terminal, crie `~/.config/mnemosine/mnemosine.env`; ela vence a do repositório (e o shell vence as duas). Também dá para apontar outro arquivo com `--config` ou `MNEMOSINE_ENV_FILE`.
- **Modelo em outro lugar:** `MNEMOSINE_CKPT`, `MNEMOSINE_TOKENIZER` e `MNEMOSINE_NOTES_DIR`, ou `MNEMOSINE_HOME` apontando para uma pasta com `tool_agent_int8.pt`, `tokenizer.json` e `notas/`.
- **Sem instalar:** dentro do repositório, `uv run mnemosine` (ou o antigo `uv run --no-sync python scripts/mnemosine_cli.py`) continua funcionando.
- **Abre instantaneamente** (só carrega o Mnemosine 332M na RAM quando você faz uma pergunta local).
- **No modo `auto`:** contas rápidas e consultas às suas notas rodam no **Mnemosine 332M** local; tarefas de arquivos, código, testes ou `git` usam a cadeia de APIs externas com **failover automático em 429** (`gemini → groq → deepseek → grok → openai`, configurável por `MNEMOSINE_PROVIDER_CHAIN`), e **todas** deixam aprendizados no Flywheel (`runs/332m/flywheel/escalations.jsonl`). Só as do Gemini entram aprovadas sozinhas; as das outras APIs ficam pendentes até você usar `/aprovar`. Uma API que estoura a cota (429) fica 60 s fora da fila, e as perguntas seguintes vão direto para a próxima. Quando a API diz quanto esperar e são até 30 s, o CLI espera e tenta de novo antes de passar adiante. No Groq grátis, que aceita 8000 tokens por minuto contando a saída reservada, o CLI reserva 1536 tokens de saída (em vez de 4096) e corta o histórico antigo e as saídas longas de ferramenta só no pedido enviado (`GROQ_CODING_MAX_OUTPUT_TOKENS`, `GROQ_MAX_INPUT_TOKENS`; `0` desliga o corte). Se ela cair no meio, a próxima recebe a lista do que foi feito e os resultados já obtidos (até 6.000 caracteres), e continua de onde parou, sem repetir. Cada turno tem até 25 respostas da API: nas 3 últimas, o modelo é avisado para concluir, e uma leitura idêntica no mesmo turno reaproveita o resultado. Chaves coladas num prompt são trocadas por `[segredo removido]` antes de gravar. A busca de notas das APIs (`search_notes`) só devolve a base geral; suas notas em `notas/` só vão junto com `MNEMOSINE_NOTAS_PESSOAIS_NAS_APIS=1`.
- **Confirmação:** edições de arquivo passam direto, mostrando o *diff*. Comandos de terminal perguntam `[s/N/t]`: `t` aprova todos os comandos até o fim da sessão. Comandos perigosos (`rm -r`, `git push`, `curl | sh`, `cat .env`, `printenv`...) sempre perguntam. Depois que uma página (`fetch_url`), uma busca na web ou um servidor MCP entra na conversa, **toda** ação volta a perguntar `[s/N]` até o `/clear`: um texto de fora pode pedir comandos. Chaves que aparecerem na saída de comandos ou arquivos vão para a API como `[segredo removido]`. `--ask` (ou `/ask`) volta a perguntar antes de cada edição; `--yes` (ou `/yes`) aprova os comandos desde o início.
- **Comandos dentro do CLI:** `/auto`, `/mnemosine`, `/qwen`, `/gemini`, `/groq`, `/deepseek`, `/grok`, `/openai`, `/mcp`, `/aprovar`, `/status`, `/clear`, `/yes`, `/ask`, `/help`, `sair`.
- **MCP remoto (HTTP/SSE) e `fetch_url`:** conecte servidores MCP remotos com `--mcp nome=https://.../mcp` ou `MNEMOSINE_MCP_SERVERS=cassandra=https://cassandra-mcp.cassandria.workers.dev/mcp` (token opcional em `MNEMOSINE_MCP_CASSANDRA_TOKEN`). Ferramentas de leitura (`readOnlyHint: true`) e `fetch_url` (HTTP(S) público, com bloqueio de IPs locais/privados) rodam direto; ferramentas MCP de escrita sempre pedem confirmação explícita `[s/N]` com prévia mascarada. Se a ferramenta perguntar o modelo que o agente usa (campo `modelo`, como no Cassandra), o CLI preenche com o que está rodando de verdade.
- **Segurança:** toda edição (`edit_file`/`write_file`) mostra *diff* antes de gravar, e comandos perigosos (`rm -rf`, `sudo`, `git push --force`) sempre pedem `[s/N]`.

---

## Aceleração em CPU (já ativa por padrão!)

A partir desta versão, tanto `scripts/agent_chat.py` quanto `spaces/mnemosine/app.py` aplicam **duas otimizações automáticas sem nenhuma dependência extra** (`--cpu-backend auto`):

1. **Kernel C++ INT8 nativo do PyTorch (`x86`/`fbgemm` ou `qnnpack`)**: desempacota o `tool_agent_int8.pt` bloco a bloco e executa a multiplicação matricial direto em C++ INT8. Em CPU sem AVX2 (o Mac mini 2012), o `auto` usa `qnnpack`.
2. **Reaproveitamento do KV-Cache entre turnos `<tool>` / `<obs>`**: o agente não recalcula o prompt inteiro após cada chamada de ferramenta.

Para atualizar no Mac mini, validar os testes e medir o novo tempo de resposta:

```bash
git pull
uv run pytest tests/test_quant.py tests/test_agents.py
```

Teste de latência com o motor C++ INT8 automático (`--cpu-backend auto`):

```bash
uv run python scripts/agent_chat.py \
    --checkpoint runs/332m/tool_agent_int8.pt \
    --tokenizer runs/332m/tokenizer.json \
    --show-trace \
    --prompts \
        "Um livro custa 48 reais e está com 25% de desconto. Quanto pago?" \
        "Qual é a capital do Brasil e em que região ela fica?"
```

*(Opcional)* Comparar com `fp32` desempacotado na RAM (~1,3 GB de RAM, ideal para ver qual é mais rápido no seu i5):

```bash
uv run python scripts/agent_chat.py \
    --checkpoint runs/332m/tool_agent_int8.pt \
    --tokenizer runs/332m/tokenizer.json \
    --cpu-backend fp32 \
    --show-trace \
    --prompts \
        "Um livro custa 48 reais e está com 25% de desconto. Quanto pago?" \
        "Qual é a capital do Brasil e em que região ela fica?"
```

> Na interface web (`spaces/mnemosine/app.py`), o modo `auto` já vem ligado por padrão; se preferir forçar outro modo, passe `MNEMOSINE_CPU_BACKEND=qnnpack` ou `MNEMOSINE_CPU_BACKEND=fp32`.

### Qual backend é o mais rápido no *seu* Mac mini?

O `auto` escolhe pelo tipo de CPU, sem medir. Medição feita num i5-5350U (Broadwell, com
AVX2, 2 núcleos) com a arquitetura do 332M em INT8 e pesos aleatórios:

| backend | prefill (200 tokens) | geração |
|---|---:|---:|
| `none` (desquantiza a cada token) | 3,19 s | 0,8 tok/s |
| `fp32` | 2,98 s | 8,1 tok/s |
| `x86` (INT8 C++) | **1,43 s** | **10,2 tok/s** |
| `qnnpack` | 5,24 s | 7,8 tok/s |

Nessa máquina, o `qnnpack` (que o `auto` escolhe sem AVX2) perdeu para o `fp32`. No
Ivy Bridge do Mac mini o resultado pode ser outro, então meça lá:

```bash
uv run python scripts/bench_cpu_backend.py \
    --checkpoint runs/332m/tool_agent_int8.pt \
    --tokenizer runs/332m/tokenizer.json
```

O script imprime a linha pronta para pôr no `deploy/macmini/mnemosine.env`
(ex.: `MNEMOSINE_CPU_BACKEND=fp32`). Com 16 GB de RAM, os ~1,3 GB do `fp32` não pesam.

---

## Opcional: testar `llama.cpp` no Catalina (para futuro suporte GGUF / API)

No macOS Catalina (10.15), a versão mais recente do `llama-cpp-python` (`0.3.x`) falha no CMake porque ativa Metal/SDK modernos por padrão. Para testar uma versão compatível **somente em CPU** (sem Metal):

```bash
# 1. Verificar compilador C++, CMake e instruções SIMD da CPU
clang++ --version 2>/dev/null | head -n 1 || echo "SEM clang++"
cmake --version 2>/dev/null | head -n 1 || echo "SEM cmake"
sysctl -n machdep.cpu.features machdep.cpu.leaf7_features 2>/dev/null

# 2. Tentar compilar llama-cpp-python 0.2.90 apenas para CPU (sem Metal)
CMAKE_ARGS="-DGGML_METAL=OFF -DGGML_ACCELERATE=OFF" \
uv run --with "llama-cpp-python==0.2.90" \
    python -c "import llama_cpp; print('llama-cpp-python OK:', llama_cpp.__version__)"
```

> Se o Xcode/SDK do Catalina ainda bloquear o build, o **Plano B (Ubuntu Server 24.04 LTS)** libera compilação nativa do `llama.cpp` mais recente, `llama-server` com API OpenAI, `agy` CLI e serviço `systemd` 24/7.

---

## Plano B (se o macOS Catalina bloquear Python/PyTorch)

Como o Mac mini está parado, instalar **Ubuntu Server 24.04 LTS** nele transforma esse
i5 + 16 GB RAM num servidor Linux 24/7 impecável:
- Suporte nativo a Python 3.12, PyTorch atual, Gradio 5 e `llama.cpp`.
- Serviço `systemd` que sobe o Mnemosine automaticamente se faltar luz.
- Consome ~10–15W ligado 24/7.
