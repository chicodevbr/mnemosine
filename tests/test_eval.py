import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from mnemosine.data import TokenMemmapDataset
from mnemosine.eval import (
    DEFAULT_STRATEGIES,
    compare_decoding_strategies,
    compute_bits_per_byte,
    estimate_train_flops_per_token,
    evaluate_memmap_perplexity,
    evaluate_text,
)
from mnemosine.model import MnemosineLM, ModelConfig
from mnemosine.tokenizer import CharTokenizer
from mnemosine.train.trainer import _resolve_autocast
from mnemosine.utils import seed_everything

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_compute_bits_per_byte_exact_identity() -> None:
    """Chute uniforme sobre 256 bytes (1 token/byte) deve dar exatamente 8.0 bits/byte."""
    bpb = compute_bits_per_byte(mean_loss_nats=math.log(256.0), num_tokens=100, num_bytes=100)
    assert bpb == pytest.approx(8.0, abs=1e-10)

    # Se um tokenizador comprime 2 bytes/token com mesma entropia por byte (4 bits/byte),
    # loss por token = 8 * ln(2), num_tokens = 50, num_bytes = 100 -> 4.0 bits/byte
    bpb2 = compute_bits_per_byte(mean_loss_nats=8.0 * math.log(2.0), num_tokens=50, num_bytes=100)
    assert bpb2 == pytest.approx(4.0, abs=1e-10)


def test_evaluate_memmap_and_text_consistency(tmp_path: Path) -> None:
    seed_everything(42)
    text = ("Dom Casmurro olhava o mar de ressaca em silêncio.\n") * 8
    tok = CharTokenizer.train(text)
    cfg = ModelConfig(
        vocab_size=tok.vocab_size,
        context_length=16,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        d_model=16,
        d_ff=32,
        dropout=0.0,
    )
    model = MnemosineLM(cfg)

    # Avaliação em texto UTF-8 com bits-per-byte
    report_text = evaluate_text(model, tok, text, batch_size=4)
    assert report_text.num_tokens == len(tok.encode(text)) - 1
    assert report_text.num_bytes == len(text.encode("utf-8"))
    assert report_text.perplexity == pytest.approx(math.exp(report_text.mean_loss), rel=1e-5)
    assert report_text.bits_per_byte is not None and report_text.bits_per_byte > 0.0

    # Avaliação determinística em memmap (duas execuções devem ser bit-a-bit idênticas)
    bin_path = tmp_path / "val.bin"
    np.asarray(tok.encode(text), dtype=np.uint16).tofile(bin_path)
    ds = TokenMemmapDataset(bin_path, context_length=16, dtype=np.uint16)

    rep_a = evaluate_memmap_perplexity(model, ds, batch_size=4)
    rep_b = evaluate_memmap_perplexity(model, ds, batch_size=4)
    assert rep_a.mean_loss == pytest.approx(rep_b.mean_loss, abs=1e-10)
    assert rep_a.perplexity == pytest.approx(rep_b.perplexity, abs=1e-10)

    # Estimativa de FLOPs cresce com o tamanho do modelo
    bigger_cfg = ModelConfig(
        vocab_size=tok.vocab_size,
        context_length=32,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        d_model=32,
        d_ff=64,
    )
    assert estimate_train_flops_per_token(bigger_cfg) > estimate_train_flops_per_token(cfg)


def test_compare_decoding_strategies_preserves_prompt() -> None:
    seed_everything(7)
    text = "Uma noite destas, vindo da cidade para o Engenho Novo."
    tok = CharTokenizer.train(text)
    cfg = ModelConfig(
        vocab_size=tok.vocab_size,
        context_length=64,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        d_model=16,
        d_ff=32,
    )
    model = MnemosineLM(cfg)
    prompt = "Uma noite"
    results = compare_decoding_strategies(model, tok, prompt=prompt, max_new_tokens=10)

    assert set(results.keys()) == set(DEFAULT_STRATEGIES.keys())
    for generated in results.values():
        assert generated.startswith(prompt)


def test_resolve_autocast_cpu_stays_float32() -> None:
    _, use_scaler, effective = _resolve_autocast(torch.device("cpu"), "bfloat16")
    assert not use_scaler
    assert effective == "float32"


@pytest.mark.parametrize(
    "notebook_name",
    [
        "colab_train_pt.ipynb",
        "colab_train_33m_a100.ipynb",
        "colab_train_125m_a100.ipynb",
        "colab_train_125m_2p5b_chinchilla.ipynb",
        "colab_train_350m_chinchilla.ipynb",
        "colab_posttrain_350m.ipynb",
        "colab_dpo_rag_125m.ipynb",
        "colab_qwen_rag_distill.ipynb",
        "colab_grpo_reasoning.ipynb",
        "colab_tool_calling_agent.ipynb",
        "colab_tool_calling_350m.ipynb",
        "colab_deploy_hf_space.ipynb",
    ],
)
def test_colab_notebook_is_valid_nbformat(notebook_name: str) -> None:
    nb_path = REPO_ROOT / "notebooks" / notebook_name
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 5
