"""Inspeciona arquiteturas do MnemosineLM e compara geração com vs sem KV-Cache.

Uso:
    uv run python scripts/inspect_model.py
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import torch

from mnemosine.model import MnemosineLM, ModelConfig
from mnemosine.utils import load_config, seed_everything

REPO_ROOT = Path(__file__).resolve().parent.parent


def kv_cache_bytes(cfg: ModelConfig, batch_size: int = 1, bytes_per_elem: int = 2) -> int:
    """Memória de KV-Cache (K e V) para um contexto completo em fp16/bf16."""
    return (
        2
        * cfg.n_layers
        * batch_size
        * cfg.n_kv_heads
        * cfg.context_length
        * cfg.head_dim
        * bytes_per_elem
    )


def main() -> None:
    seed_everything(42)

    print("=== Arquiteturas configuradas no repositório ===")
    for name in ["tiny_pt_cpu.yaml", "small_pt_gpu.yaml", "medium_pt_a100.yaml"]:
        cfg = ModelConfig.from_experiment_config(load_config(REPO_ROOT / "configs" / name))
        model = MnemosineLM(cfg)
        n_params = model.count_parameters()
        mb_fp32 = (n_params * 4) / (1024**2)

        gqa_kb = kv_cache_bytes(cfg) / 1024
        mha_cfg = ModelConfig(**{**cfg.__dict__, "n_kv_heads": cfg.n_heads})
        mha_kb = kv_cache_bytes(mha_cfg) / 1024

        print(
            f"- {name:18s} | params={n_params:>10,d} ({mb_fp32:5.1f} MB fp32) | "
            f"KV-Cache ctx={cfg.context_length}: {gqa_kb:6.1f} KB (GQA) vs {mha_kb:6.1f} KB (MHA)"
        )

    print("\n=== Benchmark de geração em CPU (tiny_pt_cpu.yaml, 64 novos tokens) ===")
    tiny_raw = load_config(REPO_ROOT / "configs/tiny_pt_cpu.yaml")
    tiny_cfg = ModelConfig.from_experiment_config(tiny_raw)
    model = MnemosineLM(tiny_cfg)
    prompt = torch.randint(0, tiny_cfg.vocab_size, (1, 16))
    targets = torch.roll(prompt, shifts=-1, dims=1)

    with torch.no_grad():
        init_loss = model(prompt, targets=targets).loss.item()
    expected = math.log(tiny_cfg.vocab_size)
    print(f"Loss inicial: {init_loss:.4f} (esperado teórico ln(vocab) = {expected:.4f})")

    t0 = time.perf_counter()
    out_nocache = model.generate(prompt, max_new_tokens=64, temperature=0.0, use_cache=False)
    t_nocache = time.perf_counter() - t0

    t0 = time.perf_counter()
    out_cached = model.generate(prompt, max_new_tokens=64, temperature=0.0, use_cache=True)
    t_cached = time.perf_counter() - t0

    assert torch.equal(out_nocache, out_cached), "Geração com e sem KV-Cache divergiu!"
    speedup = t_nocache / t_cached if t_cached > 0 else float("inf")
    print(f"Sem KV-Cache: {t_nocache * 1000:6.1f} ms ({64 / t_nocache:5.1f} tok/s)")
    print(
        f"Com KV-Cache: {t_cached * 1000:6.1f} ms ({64 / t_cached:5.1f} tok/s) "
        f"-> {speedup:.2f}x mais rápido"
    )


if __name__ == "__main__":
    main()
