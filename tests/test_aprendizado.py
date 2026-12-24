"""Testes das melhorias de aprendizado: schedule WSD e amostragem sem reposição."""

from pathlib import Path

import numpy as np
import pytest
import torch

from mnemosine.data import EpochBlockSampler, TokenMemmapDataset
from mnemosine.model import MnemosineLM, ModelConfig
from mnemosine.train import (
    Pretrainer,
    TrainConfig,
    get_cosine_lr,
    get_lr,
    get_wsd_lr,
    load_checkpoint,
    wsd_decay_start,
)
from mnemosine.utils import ExperimentLogger, seed_everything


def test_wsd_tem_warmup_plato_e_decaimento() -> None:
    max_lr, min_lr, warmup, total = 1e-3, 0.0, 10, 100
    start = wsd_decay_start(warmup, total, 0.2)
    assert start == 80

    assert get_wsd_lr(0, max_lr, min_lr, warmup, total) == pytest.approx(max_lr / warmup)
    # Platô: LR constante entre o fim do warmup e o início do decaimento
    for step in (warmup, 40, start - 1):
        assert get_wsd_lr(step, max_lr, min_lr, warmup, total) == pytest.approx(max_lr)
    # Decaimento monotônico até min_lr
    decay = [get_wsd_lr(s, max_lr, min_lr, warmup, total) for s in range(start, total)]
    assert all(a >= b for a, b in zip(decay, decay[1:], strict=False))
    assert get_wsd_lr(total, max_lr, min_lr, warmup, total) == pytest.approx(min_lr)


def test_wsd_estendido_mantem_plato_ate_o_novo_decaimento() -> None:
    # Prefixo de um treino curto e de um longo são idênticos até o decaimento do curto:
    # é isso que permite retomar `stable.pt` com mais passos.
    curto = [get_wsd_lr(s, 1e-3, 0.0, 10, 100) for s in range(80)]
    longo = [get_wsd_lr(s, 1e-3, 0.0, 10, 300) for s in range(80)]
    assert curto == longo


def test_get_lr_despacha_e_rejeita_schedule_desconhecido() -> None:
    assert get_lr("cosine", 50, 1e-3, 1e-4, 10, 100) == get_cosine_lr(50, 1e-3, 1e-4, 10, 100)
    assert get_lr("wsd", 50, 1e-3, 1e-4, 10, 100) == get_wsd_lr(50, 1e-3, 1e-4, 10, 100)
    with pytest.raises(ValueError):
        get_lr("linear", 0, 1e-3, 1e-4, 10, 100)
    with pytest.raises(ValueError):
        wsd_decay_start(10, 100, 0.0)


def _dataset(tmp_path: Path, n_tokens: int = 1000, ctx: int = 16) -> TokenMemmapDataset:
    path = tmp_path / "train.bin"
    np.arange(n_tokens, dtype=np.uint16).tofile(path)
    return TokenMemmapDataset(path, context_length=ctx, dtype=np.uint16)


def test_sampler_por_epoca_ve_cada_bloco_uma_vez(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    sampler = EpochBlockSampler(ds, seed=7)
    n = sampler.blocks_per_epoch
    starts = sampler.starts_for(0, n)

    offset = int(starts[0]) % ds.context_length
    blocos = (starts - offset) // ds.context_length
    # Uma época = permutação completa dos blocos, sem repetição e sem sobreposição
    assert sorted(blocos.tolist()) == list(range(n))
    assert int(starts.max()) + ds.context_length + 1 <= ds.num_tokens


def test_sampler_e_deterministico_e_retomavel(tmp_path: Path) -> None:
    ds = _dataset(tmp_path)
    a = EpochBlockSampler(ds, seed=1)
    b = EpochBlockSampler(ds, seed=1)
    todos = a.starts_for(0, 200)  # atravessa várias épocas
    # Um sampler "novo" (como depois de --resume) gera o mesmo trecho
    assert np.array_equal(b.starts_for(120, 30), todos[120:150])
    # Épocas seguintes usam outra ordem
    n = a.blocks_per_epoch
    assert not np.array_equal(todos[:n], todos[n : 2 * n])

    x, y = a.batch(0, 4, torch.device("cpu"))
    assert x.shape == (4, ds.context_length)
    assert torch.equal(x[:, 1:], y[:, :-1])


def test_trainer_wsd_e_epoca_converge_e_grava_stable(tmp_path: Path) -> None:
    seed_everything(0)
    pattern = np.tile(np.arange(1, 17, dtype=np.uint16), 80)
    train_bin, val_bin = tmp_path / "train.bin", tmp_path / "val.bin"
    pattern.tofile(train_bin)
    pattern[:400].tofile(val_bin)

    model_cfg = ModelConfig(
        vocab_size=32,
        context_length=16,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        d_model=32,
        d_ff=64,
        dropout=0.0,
    )
    out_dir = tmp_path / "run"
    cfg = TrainConfig(
        output_dir=str(out_dir),
        device="cpu",
        batch_size=8,
        grad_accum_steps=1,
        max_steps=30,
        eval_interval=10,
        eval_batches=4,
        log_interval=10,
        learning_rate=1e-2,
        min_lr=0.0,
        warmup_steps=4,
        lr_schedule="wsd",
        decay_fraction=0.2,
        sampling="epoch",
    )
    trainer = Pretrainer(
        MnemosineLM(model_cfg),
        TokenMemmapDataset(train_bin, context_length=16),
        TokenMemmapDataset(val_bin, context_length=16),
        cfg,
    )
    summary = trainer.train(verbose=False)
    assert summary["val_loss"] < 1.0

    _, payload = load_checkpoint(out_dir / "stable.pt")
    assert payload["step"] == wsd_decay_start(4, 30, 0.2)

    logs = ExperimentLogger(out_dir / "metrics.jsonl").read_all()
    assert any("epoch" in row for row in logs)


def test_train_config_rejeita_opcoes_invalidas() -> None:
    with pytest.raises(ValueError):
        TrainConfig(lr_schedule="linear")
    with pytest.raises(ValueError):
        TrainConfig(sampling="shuffle")
