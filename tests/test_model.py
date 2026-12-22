import math
from pathlib import Path

import pytest
import torch

from mnemosine.model import MnemosineLM, ModelConfig, apply_rope, precompute_rope_cache
from mnemosine.utils import load_config, seed_everything

REPO_ROOT = Path(__file__).resolve().parent.parent


def _tiny_config(**overrides: object) -> ModelConfig:
    base = {
        "vocab_size": 64,
        "context_length": 32,
        "n_layers": 2,
        "n_heads": 4,
        "n_kv_heads": 2,
        "d_model": 32,
        "d_ff": 96,
        "dropout": 0.0,
    }
    base.update(overrides)
    return ModelConfig(**base)  # type: ignore[arg-type]


def test_rope_relative_position_invariance() -> None:
    """<RoPE(q, m), RoPE(k, n)> deve depender apenas da distância relativa (m - n)."""
    seed_everything(0)
    cos, sin = precompute_rope_cache(seq_len=32, head_dim=16)
    q = torch.randn(1, 2, 1, 16)
    k = torch.randn(1, 2, 1, 16)

    q_m = apply_rope(q, cos, sin, position_offset=5)
    k_n = apply_rope(k, cos, sin, position_offset=2)
    dot_1 = (q_m * k_n).sum(dim=-1)

    # Deslocando ambos por +10, a distância relativa (m - n = 3) permanece igual
    q_m_shift = apply_rope(q, cos, sin, position_offset=15)
    k_n_shift = apply_rope(k, cos, sin, position_offset=12)
    dot_2 = (q_m_shift * k_n_shift).sum(dim=-1)

    assert torch.allclose(dot_1, dot_2, atol=1e-5)


def test_causality_no_future_leakage() -> None:
    """Alterar tokens futuros não pode alterar os logits de posições anteriores."""
    seed_everything(42)
    model = MnemosineLM(_tiny_config())
    model.eval()

    x1 = torch.randint(0, 64, (2, 12))
    x2 = x1.clone()
    x2[:, 7:] = (x2[:, 7:] + 1) % 64  # altera apenas do índice 7 em diante

    with torch.no_grad():
        logits1 = model(x1).logits
        logits2 = model(x2).logits

    assert torch.allclose(logits1[:, :7], logits2[:, :7], atol=1e-6)
    assert not torch.allclose(logits1[:, 7:], logits2[:, 7:], atol=1e-4)


def test_kv_cache_matches_full_forward_exact() -> None:
    """Prefill + passos incrementais (1 token e em bloco) devem bater com forward completo."""
    seed_everything(7)
    model = MnemosineLM(_tiny_config())
    model.eval()

    x = torch.randint(0, 64, (2, 14))
    with torch.no_grad():
        full_logits = model(x).logits

        # Prefill com 8 tokens -> bloco de 3 tokens -> 3 passos de 1 token
        out_prefill = model(x[:, :8], use_cache=True)
        out_chunk = model(x[:, 8:11], kv_caches=out_prefill.kv_caches, use_cache=True)

        step_logits = [out_prefill.logits, out_chunk.logits]
        caches = out_chunk.kv_caches
        for pos in range(11, 14):
            out_step = model(x[:, pos : pos + 1], kv_caches=caches, use_cache=True)
            step_logits.append(out_step.logits)
            caches = out_step.kv_caches

        cached_logits = torch.cat(step_logits, dim=1)

    assert torch.allclose(full_logits, cached_logits, atol=1e-5)


def test_generate_with_and_without_kv_cache_identical() -> None:
    """Geração gulosa (temperature=0) com e sem KV-Cache deve gerar os mesmos tokens."""
    seed_everything(11)
    model = MnemosineLM(_tiny_config(context_length=20))
    prompt = torch.randint(0, 64, (2, 6))

    # Gera além de context_length (6 + 18 = 24 > 20) para testar janela deslizante também!
    gen_cached = model.generate(prompt, max_new_tokens=18, temperature=0.0, use_cache=True)
    gen_nocache = model.generate(prompt, max_new_tokens=18, temperature=0.0, use_cache=False)

    assert gen_cached.shape == (2, 24)
    assert torch.equal(gen_cached, gen_nocache)


def test_generate_sampling_top_k_top_p_and_eos() -> None:
    seed_everything(19)
    model = MnemosineLM(_tiny_config())
    prompt = torch.randint(0, 64, (1, 4))

    out = model.generate(
        prompt,
        max_new_tokens=8,
        temperature=0.8,
        top_k=10,
        top_p=0.9,
        use_cache=True,
    )
    assert out.shape == (1, 12)
    assert int(out.min()) >= 0
    assert int(out.max()) < 64


def test_repetition_penalty_penalizes_positive_and_negative_logits() -> None:
    from mnemosine.model.transformer import _apply_repetition_penalty

    logits = torch.tensor([[2.0, -2.0, 1.5, -1.0]])
    generated = torch.tensor([[0, 1]])  # tokens 0 (positivo) e 1 (negativo) já apareceram

    penalized = _apply_repetition_penalty(logits, generated_ids=generated, penalty=2.0)
    # Token 0 (positivo): dividido por 2 -> 1.0 (menor)
    assert penalized[0, 0].item() == pytest.approx(1.0)
    # Token 1 (negativo): multiplicado por 2 -> -4.0 (mais negativo)
    assert penalized[0, 1].item() == pytest.approx(-4.0)
    # Tokens não vistos permanecem intactos
    assert penalized[0, 2].item() == pytest.approx(1.5)
    assert penalized[0, 3].item() == pytest.approx(-1.0)

    # Geração com repetition_penalty > 1 funciona com e sem KV-Cache de forma idêntica
    seed_everything(5)
    model = MnemosineLM(_tiny_config())
    prompt = torch.randint(0, 64, (1, 5))
    g1 = model.generate(
        prompt, max_new_tokens=10, temperature=0.0, repetition_penalty=1.3, use_cache=True
    )
    g2 = model.generate(
        prompt, max_new_tokens=10, temperature=0.0, repetition_penalty=1.3, use_cache=False
    )
    assert torch.equal(g1, g2)


def test_overfit_single_batch_sanity() -> None:
    """Sanity check: loss inicial ~ ln(vocab_size) e cai rapidamente em 1 batch."""
    seed_everything(123)
    cfg = _tiny_config(vocab_size=64, context_length=16)
    model = MnemosineLM(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)

    x = torch.randint(0, cfg.vocab_size, (4, 16))
    y = torch.roll(x, shifts=-1, dims=1)

    initial_loss = model(x, targets=y).loss.item()
    expected_init = math.log(cfg.vocab_size)
    assert abs(initial_loss - expected_init) < 0.5

    for _ in range(35):
        optimizer.zero_grad()
        loss = model(x, targets=y).loss
        loss.backward()
        optimizer.step()

    final_loss = model(x, targets=y).loss.item()
    assert final_loss < initial_loss * 0.3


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
def test_repo_yaml_configs_instantiate_model(config_name: str) -> None:
    raw_cfg = load_config(REPO_ROOT / "configs" / config_name)
    model_cfg = ModelConfig.from_experiment_config(raw_cfg)
    model = MnemosineLM(model_cfg)
    assert model.count_parameters() > 0

    dummy = torch.randint(0, model_cfg.vocab_size, (1, 8))
    out = model(dummy)
    assert out.logits.shape == (1, 8, model_cfg.vocab_size)
