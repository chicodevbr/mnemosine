from pathlib import Path

import numpy as np
import pytest
import torch

from mnemosine.utils import ExperimentLogger, get_device, load_config, seed_everything

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_seed_everything_reproducibility() -> None:
    seed_everything(123)
    np_a = np.random.rand(4)
    torch_a = torch.randn(4)

    seed_everything(123)
    np_b = np.random.rand(4)
    torch_b = torch.randn(4)

    assert np.allclose(np_a, np_b)
    assert torch.allclose(torch_a, torch_b)


def test_get_device_explicit_and_auto() -> None:
    assert get_device("cpu") == torch.device("cpu")
    auto_device = get_device("auto")
    assert auto_device.type in {"cuda", "mps", "cpu"}


@pytest.mark.parametrize(
    "config_name",
    [
        "tiny_pt_cpu.yaml",
        "small_pt_gpu.yaml",
        "medium_pt_a100.yaml",
        "medium_pt_a100_2p5b.yaml",
        "large_pt_a100_350m.yaml",
    ],
)
def test_load_repo_configs(config_name: str) -> None:
    cfg = load_config(REPO_ROOT / "configs" / config_name)
    assert cfg["data"]["language"] == "pt-BR"
    assert cfg["model"]["d_model"] % cfg["model"]["n_heads"] == 0
    assert cfg["model"]["n_heads"] % cfg["model"]["n_kv_heads"] == 0


def test_experiment_logger_roundtrip(tmp_path: Path) -> None:
    logger = ExperimentLogger(tmp_path / "metrics.jsonl")
    logger.log(step=0, metrics={"train_loss": 4.2, "lr": 1e-4})
    logger.log(step=10, metrics={"train_loss": 3.5, "val_loss": 3.7})

    rows = logger.read_all()
    assert len(rows) == 2
    assert rows[0]["step"] == 0
    assert rows[1]["val_loss"] == pytest.approx(3.7)
