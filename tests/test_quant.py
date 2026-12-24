from pathlib import Path

import torch
import torch.nn.functional as F

from mnemosine.model import MnemosineLM, ModelConfig
from mnemosine.quant import (
    INT8_QUANT_FORMAT,
    Int8Embedding,
    Int8Linear,
    dequantize_tensor_int8,
    load_int8_checkpoint,
    model_memory_bytes,
    quantize_model_int8,
    quantize_tensor_int8,
    save_int8_checkpoint,
)
from mnemosine.train import load_checkpoint
from mnemosine.utils import seed_everything


def _tiny_model(tie_weights: bool = True) -> MnemosineLM:
    seed_everything(42)
    cfg = ModelConfig(
        vocab_size=128,
        context_length=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_model=64,
        d_ff=128,
        tie_weights=tie_weights,
    )
    return MnemosineLM(cfg)


def test_quantize_dequantize_tensor_int8_preserves_values() -> None:
    seed_everything(0)
    w = torch.randn(32, 64) * 0.5
    q, scale = quantize_tensor_int8(w)
    assert q.dtype == torch.int8
    assert scale.dtype == torch.float16
    assert scale.shape == (32, 1)

    w_hat = dequantize_tensor_int8(q, scale, dtype=torch.float32)
    max_err = (w - w_hat).abs().max().item()
    assert max_err < 0.03
    cos_sim = F.cosine_similarity(w.reshape(-1), w_hat.reshape(-1), dim=0).item()
    assert cos_sim > 0.9995


def test_quantize_model_int8_reduces_memory_and_matches_logits(tmp_path: Path) -> None:
    model = _tiny_model(tie_weights=True)
    model.eval()
    x = torch.randint(0, 128, (2, 16))

    with torch.no_grad():
        fp32_logits = model(x).logits

    fp32_bytes = model_memory_bytes(model)
    quantize_model_int8(model, quantize_embeddings=True)
    int8_bytes = model_memory_bytes(model)

    assert isinstance(model.tok_emb, Int8Embedding)
    assert isinstance(model.lm_head, Int8Linear)
    # Weight tying deve permanecer preservado após quantização
    assert model.lm_head.weight_int8.data_ptr() == model.tok_emb.weight_int8.data_ptr()
    assert int8_bytes < fp32_bytes / 3.0

    with torch.no_grad():
        int8_logits = model(x).logits
    cos_sim = F.cosine_similarity(
        fp32_logits.reshape(-1), int8_logits.reshape(-1), dim=0
    ).item()
    assert cos_sim > 0.998

    # Persistência atômica + auto-detecção tanto em load_int8_checkpoint quanto load_checkpoint
    ckpt = tmp_path / "tiny_int8.pt"
    save_int8_checkpoint(ckpt, model=model, step=12, best_val_loss=1.5)

    loaded_explicit, payload1 = load_int8_checkpoint(ckpt, device="cpu")
    loaded_auto, payload2 = load_checkpoint(ckpt, device="cpu")
    assert payload1["quantization"] == INT8_QUANT_FORMAT
    assert payload2["quantization"] == INT8_QUANT_FORMAT
    assert loaded_auto.lm_head.weight_int8.data_ptr() == loaded_auto.tok_emb.weight_int8.data_ptr()

    with torch.no_grad():
        logits_loaded = loaded_explicit(x).logits
        logits_auto = loaded_auto(x).logits
    assert torch.allclose(int8_logits, logits_loaded)
    assert torch.allclose(int8_logits, logits_auto)

    # Geração com KV-Cache deve funcionar normalmente no modelo INT8
    gen = loaded_auto.generate(x[:1, :4], max_new_tokens=6, temperature=0.0, use_cache=True)
    assert gen.shape == (1, 10)
