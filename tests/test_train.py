from pathlib import Path

import numpy as np
import pytest
import torch

from mnemosine.data import TokenMemmapDataset, choose_token_dtype, prepare_binary_dataset
from mnemosine.model import MnemosineLM, ModelConfig
from mnemosine.tokenizer import CharTokenizer
from mnemosine.train import (
    Pretrainer,
    TrainConfig,
    configure_optimizer,
    get_cosine_lr,
    load_checkpoint,
)
from mnemosine.utils import ExperimentLogger, seed_everything


def test_prepare_binary_dataset_and_memmap_shift(tmp_path: Path) -> None:
    text = ("Capitu tinha olhos de ressaca. Bento observava o mar calmo.\n") * 20
    raw_path = tmp_path / "sample_pt.txt"
    raw_path.write_text(text, encoding="utf-8")

    tok = CharTokenizer.train(text)
    train_bin = tmp_path / "train.bin"
    val_bin = tmp_path / "val.bin"
    stats = prepare_binary_dataset(raw_path, tok, train_bin, val_bin, val_fraction=0.2)

    assert stats["dtype"] == "uint16"
    assert int(stats["train_tokens"]) > int(stats["val_tokens"]) > 20

    ds = TokenMemmapDataset(train_bin, context_length=16, dtype=choose_token_dtype(tok.vocab_size))
    x0, y0 = ds[0]
    assert x0.shape == (16,)
    assert y0.shape == (16,)
    # Target y deve ser exatamente x deslocado em +1 token
    assert torch.equal(x0[1:], y0[:-1])

    xb, yb = ds.sample_batch(batch_size=4, device=torch.device("cpu"), rng=np.random.default_rng(0))
    assert xb.shape == (4, 16)
    assert yb.shape == (4, 16)
    assert torch.equal(xb[:, 1:], yb[:, :-1])


def test_cosine_lr_schedule_properties() -> None:
    max_lr, min_lr, warmup, total = 1e-3, 1e-4, 10, 100
    lr_start = get_cosine_lr(0, max_lr, min_lr, warmup, total)
    lr_peak = get_cosine_lr(warmup - 1, max_lr, min_lr, warmup, total)
    lr_mid = get_cosine_lr(warmup + (total - warmup) // 2, max_lr, min_lr, warmup, total)
    lr_end = get_cosine_lr(total, max_lr, min_lr, warmup, total)

    assert lr_start == pytest.approx(max_lr / warmup)
    assert lr_peak == pytest.approx(max_lr)
    assert lr_mid == pytest.approx(0.5 * (max_lr + min_lr))
    assert lr_end == pytest.approx(min_lr)


def test_configure_optimizer_selective_weight_decay() -> None:
    cfg = ModelConfig(
        vocab_size=64,
        context_length=16,
        n_layers=2,
        n_heads=2,
        n_kv_heads=2,
        d_model=16,
        d_ff=32,
    )
    model = MnemosineLM(cfg)
    opt = configure_optimizer(model, learning_rate=1e-3, weight_decay=0.1)

    assert len(opt.param_groups) == 2
    decay_group, no_decay_group = opt.param_groups
    assert decay_group["weight_decay"] == pytest.approx(0.1)
    assert no_decay_group["weight_decay"] == pytest.approx(0.0)
    assert all(p.ndim >= 2 for p in decay_group["params"])
    assert all(p.ndim < 2 for p in no_decay_group["params"])
    assert len(no_decay_group["params"]) > 0  # pesos das RMSNorm


def test_pretrainer_end_to_end_and_resume(tmp_path: Path) -> None:
    seed_everything(42)
    # Padrão repetitivo simples para validar convergência rápida em poucos passos
    pattern = np.tile(np.arange(1, 17, dtype=np.uint16), 80)
    train_bin = tmp_path / "train.bin"
    val_bin = tmp_path / "val.bin"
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
    train_ds = TokenMemmapDataset(train_bin, context_length=16, dtype=np.uint16)
    val_ds = TokenMemmapDataset(val_bin, context_length=16, dtype=np.uint16)

    out_dir = tmp_path / "run"
    train_cfg = TrainConfig(
        output_dir=str(out_dir),
        device="cpu",
        batch_size=8,
        grad_accum_steps=1,
        max_steps=35,
        eval_interval=15,
        eval_batches=4,
        log_interval=15,
        learning_rate=1e-2,
        min_lr=1e-3,
        warmup_steps=4,
    )

    trainer = Pretrainer(MnemosineLM(model_cfg), train_ds, val_ds, train_cfg)
    summary = trainer.train(verbose=False)

    assert summary["val_loss"] < 1.0
    assert (out_dir / "best.pt").exists()
    assert (out_dir / "latest.pt").exists()

    logs = ExperimentLogger(out_dir / "metrics.jsonl").read_all()
    assert len(logs) >= 4

    # Recarrega checkpoint e confirma equivalência exata dos logits
    reloaded, payload = load_checkpoint(out_dir / "latest.pt", device="cpu")
    assert payload["step"] == 35
    sample_x, _ = val_ds[0]
    with torch.no_grad():
        trainer.model.eval()
        reloaded.eval()
        logits_orig = trainer.model(sample_x.unsqueeze(0)).logits
        logits_loaded = reloaded(sample_x.unsqueeze(0)).logits
    assert torch.allclose(logits_orig, logits_loaded, atol=1e-6)

    # Testa retomada por mais 5 passos
    train_cfg.max_steps = 40
    resumed_trainer = Pretrainer(MnemosineLM(model_cfg), train_ds, val_ds, train_cfg)
    resumed_trainer.resume(out_dir / "latest.pt")
    assert resumed_trainer.start_step == 35
    resumed_trainer.train(verbose=False)
    _, payload2 = load_checkpoint(out_dir / "latest.pt", device="cpu")
    assert payload2["step"] == 40


class _InterrupcaoSimulada(Exception):
    """Simula a queda da sessão (ex.: Colab desconectado) no meio do treino."""


def _cenario_minimo(tmp_path: Path) -> tuple[ModelConfig, TokenMemmapDataset, TokenMemmapDataset]:
    pattern = np.tile(np.arange(1, 17, dtype=np.uint16), 80)
    train_bin = tmp_path / "train.bin"
    val_bin = tmp_path / "val.bin"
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
    )
    train_ds = TokenMemmapDataset(train_bin, context_length=16, dtype=np.uint16)
    val_ds = TokenMemmapDataset(val_bin, context_length=16, dtype=np.uint16)
    return model_cfg, train_ds, val_ds


def test_latest_checkpoint_saved_during_training_allows_resume(tmp_path: Path) -> None:
    seed_everything(0)
    model_cfg, train_ds, val_ds = _cenario_minimo(tmp_path)
    out_dir = tmp_path / "run"
    train_cfg = TrainConfig(
        output_dir=str(out_dir),
        device="cpu",
        batch_size=4,
        grad_accum_steps=1,
        max_steps=40,
        eval_interval=10,
        eval_batches=2,
        log_interval=10,
        warmup_steps=2,
    )
    trainer = Pretrainer(MnemosineLM(model_cfg), train_ds, val_ds, train_cfg)

    # Derruba o treino no 23º lote de treino (depois das avaliações dos passos 10 e 20)
    original_sample = train_ds.sample_batch
    calls = {"n": 0}

    def sample_que_cai(*args, **kwargs):  # type: ignore[no-untyped-def]
        calls["n"] += 1
        if calls["n"] == 23:
            raise _InterrupcaoSimulada
        return original_sample(*args, **kwargs)

    train_ds.sample_batch = sample_que_cai  # type: ignore[method-assign]
    with pytest.raises(_InterrupcaoSimulada):
        trainer.train(verbose=False)
    train_ds.sample_batch = original_sample  # type: ignore[method-assign]

    latest = out_dir / "latest.pt"
    assert latest.exists(), "latest.pt deve existir antes do fim do treino"
    assert not (out_dir / "latest.pt.tmp").exists()
    _, payload = load_checkpoint(latest, device="cpu")
    assert payload["step"] == 20

    resumed = Pretrainer(MnemosineLM(model_cfg), train_ds, val_ds, train_cfg)
    resumed.resume(latest)
    assert resumed.start_step == 20
    resumed.train(verbose=False)
    _, final_payload = load_checkpoint(latest, device="cpu")
    assert final_payload["step"] == 40


class _ObjetoArbitrario:
    """Classe fora da lista segura do `torch.load(weights_only=True)`."""


def test_load_checkpoint_rejects_arbitrary_pickled_objects(tmp_path: Path) -> None:
    model_cfg, _, _ = _cenario_minimo(tmp_path)
    model = MnemosineLM(model_cfg)
    malicioso = tmp_path / "malicioso.pt"
    torch.save(
        {
            "step": 1,
            "model_config": {"vocab_size": 32},
            "model_state_dict": model.state_dict(),
            "carga": _ObjetoArbitrario(),
        },
        malicioso,
    )
    with pytest.raises(Exception, match="(?i)weights_only|unpickl"):
        load_checkpoint(malicioso, device="cpu")


def test_save_checkpoint_without_optimizer_is_loadable(tmp_path: Path) -> None:
    from mnemosine.train import save_checkpoint

    model_cfg, _, _ = _cenario_minimo(tmp_path)
    model = MnemosineLM(model_cfg)
    ckpt = tmp_path / "weights_only.pt"
    save_checkpoint(ckpt, model=model, optimizer=None, step=7, best_val_loss=0.12)
    loaded, payload = load_checkpoint(ckpt, device="cpu")
    assert payload["step"] == 7
    assert "optimizer_state_dict" not in payload
    assert loaded.count_parameters() == model.count_parameters()
