"""O app do Space só liga as APIs pagas quando a interface tem senha."""

from __future__ import annotations

import importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_app():
    spec = importlib.util.spec_from_file_location(
        "mnemosine_space_app", REPO_ROOT / "spaces" / "mnemosine" / "app.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_paid_apis_need_password_or_explicit_override() -> None:
    app = _load_app()
    assert app.paid_apis_allowed(None, None) is False
    assert app.paid_apis_allowed("", None) is False
    assert app.paid_apis_allowed("so-usuario", None) is False  # malformado = sem senha
    assert app.paid_apis_allowed("chico:senha-forte", None) is True
    assert app.paid_apis_allowed(None, "1") is True
    assert app.paid_apis_allowed(None, "0") is False
    # Loopback local (Mac mini via iniciar.sh em 127.0.0.1) libera sem precisar de senha;
    # 0.0.0.0 continua exigindo MNEMOSINE_AUTH ou override.
    assert app.paid_apis_allowed(None, None, host="127.0.0.1") is True
    assert app.paid_apis_allowed(None, None, host="localhost") is True
    assert app.paid_apis_allowed(None, None, host="0.0.0.0") is False
