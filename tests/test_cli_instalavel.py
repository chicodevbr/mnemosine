"""CLI instalável: comando `mnemosine`, configuração fora do repositório e caminhos."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path

import pytest

from mnemosine import cli

REPO = Path(__file__).resolve().parents[1]

_VARS = (
    "MNEMOSINE_ENV_FILE",
    "MNEMOSINE_HOME",
    "MNEMOSINE_CKPT",
    "MNEMOSINE_TOKENIZER",
    "MNEMOSINE_NOTES_DIR",
    "XDG_CONFIG_HOME",
    "TESTE_VAR",
)


@pytest.fixture(autouse=True)
def _ambiente_limpo(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for var in _VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    # Sem repositório: simula o pacote instalado como wheel
    monkeypatch.setattr(cli, "REPO_ROOT", None)


def test_pyproject_declara_o_comando() -> None:
    dados = tomllib.loads((REPO / "pyproject.toml").read_text(encoding="utf-8"))
    assert dados["project"]["scripts"]["mnemosine"] == "mnemosine.cli:main"


def test_acha_o_repositorio_em_modo_editavel() -> None:
    assert cli.find_repo_root() == REPO


def test_config_do_usuario_e_lida_e_o_shell_vence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    conf = tmp_path / "xdg" / "mnemosine" / "mnemosine.env"
    conf.parent.mkdir(parents=True)
    conf.write_text("TESTE_VAR=do-arquivo\nMNEMOSINE_HOME=~/dados\n", encoding="utf-8")
    assert cli.load_config_files() == [conf]
    assert os.environ["TESTE_VAR"] == "do-arquivo"

    monkeypatch.setenv("TESTE_VAR", "do-shell")
    cli.load_config_files()
    assert os.environ["TESTE_VAR"] == "do-shell"


def test_config_explicita_vence_a_do_usuario(tmp_path: Path) -> None:
    usuario = tmp_path / "xdg" / "mnemosine" / "mnemosine.env"
    usuario.parent.mkdir(parents=True)
    usuario.write_text("TESTE_VAR=usuario\n", encoding="utf-8")
    explicita = tmp_path / "outro.env"
    explicita.write_text("TESTE_VAR=explicita\n", encoding="utf-8")
    assert cli.load_config_files(explicita) == [explicita, usuario]
    assert os.environ["TESTE_VAR"] == "explicita"


def test_config_explicita_inexistente_avisa(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="não encontrado"):
        cli.load_config_files(tmp_path / "nao-existe.env")


def test_caminhos_argumento_variavel_e_pasta_de_dados(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Sem nada: pasta de dados do usuário
    ckpt, tok, notas = cli.resolve_paths(None, None, None)
    padrao = Path.home() / ".local" / "share" / "mnemosine"
    assert (ckpt, tok, notas) == (
        padrao / "tool_agent_int8.pt",
        padrao / "tokenizer.json",
        padrao / "notas",
    )
    # MNEMOSINE_HOME muda a pasta de dados
    monkeypatch.setenv("MNEMOSINE_HOME", str(tmp_path / "dados"))
    assert cli.resolve_paths(None, None, None)[0] == tmp_path / "dados" / "tool_agent_int8.pt"
    # Variável específica vence a pasta de dados; argumento vence tudo
    monkeypatch.setenv("MNEMOSINE_CKPT", str(tmp_path / "env.pt"))
    assert cli.resolve_paths(None, None, None)[0] == tmp_path / "env.pt"
    assert cli.resolve_paths(tmp_path / "arg.pt", None, None)[0] == tmp_path / "arg.pt"


def test_no_repositorio_usa_runs_e_o_env_do_mac_mini(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "REPO_ROOT", REPO)
    assert cli.default_data_dir() == REPO / "runs" / "332m"
    assert cli.config_candidates()[-1] == REPO / "deploy" / "macmini" / "mnemosine.env"


def test_mostrar_config_nao_vaza_a_chave(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "segredo-que-nao-pode-aparecer")
    projeto = tmp_path / "projeto"
    projeto.mkdir()
    cli.main(["--mostrar-config", "--workspace", str(projeto)])
    saida = capsys.readouterr().out
    assert "segredo-que-nao-pode-aparecer" not in saida
    assert "GEMINI_API_KEY  : definida" in saida
    assert str(projeto.resolve()) in saida
    assert "não (instalado como pacote)" in saida
