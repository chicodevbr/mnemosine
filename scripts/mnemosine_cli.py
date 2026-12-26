"""Atalho compatível: o CLI agora mora em `mnemosine.cli` e vira o comando `mnemosine`.

    uv run python scripts/mnemosine_cli.py   # continua funcionando dentro do repositório
    uv run mnemosine                         # mesmo CLI, pelo comando do pacote
    mnemosine                                # depois de `uv tool install --editable .`
"""

from __future__ import annotations

from mnemosine.cli import *  # noqa: F403  (reexporta load_env_file etc. para scripts antigos)
from mnemosine.cli import main

if __name__ == "__main__":
    main()
