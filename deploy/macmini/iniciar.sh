#!/bin/bash
# Sobe a interface do Mnemosine no Mac mini. Chamado pelo launchd (com.mnemosine.app.plist),
# mas também funciona direto no Terminal: ./deploy/macmini/iniciar.sh
set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$REPO_DIR"

# Configuração local (fora do git): caminhos, backend e, se quiser, MNEMOSINE_AUTH.
ENV_FILE="$REPO_DIR/deploy/macmini/mnemosine.env"
if [ -f "$ENV_FILE" ]; then
    set -a
    # shellcheck disable=SC1090
    . "$ENV_FILE"
    set +a
fi

export MNEMOSINE_CKPT="${MNEMOSINE_CKPT:-$REPO_DIR/runs/332m/tool_agent_int8.pt}"
export MNEMOSINE_TOKENIZER="${MNEMOSINE_TOKENIZER:-$REPO_DIR/runs/332m/tokenizer.json}"
export MNEMOSINE_NOTES_DIR="${MNEMOSINE_NOTES_DIR:-$REPO_DIR/runs/332m/notas}"
export MNEMOSINE_FLYWHEEL_LOG="${MNEMOSINE_FLYWHEEL_LOG:-$REPO_DIR/runs/332m/flywheel/escalations.jsonl}"
# Só aceita conexões da própria máquina; o acesso de fora passa pelo `tailscale serve`.
export MNEMOSINE_HOST="${MNEMOSINE_HOST:-127.0.0.1}"
GRADIO_SPEC="${GRADIO_SPEC:-gradio>=5,<6}"

# O launchd roda com PATH mínimo: procura o uv nos lugares onde o instalador o coloca.
UV_BIN="$(command -v uv || true)"
for candidate in "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv" /usr/local/bin/uv; do
    if [ -z "$UV_BIN" ] && [ -x "$candidate" ]; then
        UV_BIN="$candidate"
    fi
done
if [ -z "$UV_BIN" ]; then
    echo "uv não encontrado; instale com: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
    exit 1
fi

for f in "$MNEMOSINE_CKPT" "$MNEMOSINE_TOKENIZER"; do
    if [ ! -f "$f" ]; then
        echo "Arquivo do modelo não encontrado: $f" >&2
        exit 1
    fi
done

echo "$(date '+%Y-%m-%d %H:%M:%S') iniciando Mnemosine em $MNEMOSINE_HOST:${PORT:-7860}" \
    "(backend=${MNEMOSINE_CPU_BACKEND:-auto})"

# Se gradio já estiver instalado na .venv, roda direto (enxerga tudo da .venv sem overlay)
if [ -x "$REPO_DIR/.venv/bin/python" ] && "$REPO_DIR/.venv/bin/python" -c "import gradio" >/dev/null 2>&1; then
    exec "$REPO_DIR/.venv/bin/python" spaces/mnemosine/app.py
fi

UV_EXTRA_ARGS=()
if [ "${MNEMOSINE_ENABLE_QWEN:-0}" = "1" ]; then
    UV_EXTRA_ARGS+=(--extra hf)
elif [ -x "$REPO_DIR/.venv/bin/python" ] && "$REPO_DIR/.venv/bin/python" -c "import transformers" >/dev/null 2>&1; then
    # `uv run --with` cria um ambiente isolado baseado no pyproject.toml e ignora pacotes
    # instalados via `uv pip install`; repassamos as versões exatas já presentes na .venv.
    QWEN_PKGS="$("$REPO_DIR/.venv/bin/python" -c "import importlib.metadata as m
for p in ('transformers', 'tokenizers', 'safetensors'):
    try:
        print(f'{p}=={m.version(p)}')
    except m.PackageNotFoundError:
        pass
")"
    while IFS= read -r spec; do
        [ -n "$spec" ] && UV_EXTRA_ARGS+=(--with "$spec")
    done <<< "$QWEN_PKGS"
    UV_EXTRA_ARGS+=(--no-sync)
fi

exec "$UV_BIN" run "${UV_EXTRA_ARGS[@]}" --with "$GRADIO_SPEC" python spaces/mnemosine/app.py
