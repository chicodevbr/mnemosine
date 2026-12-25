from pathlib import Path
from typing import Any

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
    optimize_for_cpu_inference,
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


def test_hf_space_app_format_helper_and_runtime_builder(tmp_path: Path) -> None:
    import importlib.util

    from mnemosine.tokenizer import BPETokenizer

    repo_root = Path(__file__).resolve().parents[1]
    app_path = repo_root / "spaces" / "mnemosine" / "app.py"
    spec = importlib.util.spec_from_file_location("mnemosine_space_app", app_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    from mnemosine.agents import AgentStep

    step = AgentStep(
        generated_before_obs="<tool>calc(48 - 12)</tool>",
        tool_name="calc",
        tool_arg="48 - 12",
        observation="36",
    )
    reply = mod.format_agent_reply(
        "36", "<tool>calc(48 - 12)</tool>", 1, 0.42, True, steps=[step]
    )
    assert "mn-answer" in reply
    assert "36" in reply
    assert "calc(48 - 12)" in reply
    assert "<details" in reply

    tok = BPETokenizer.train("Olá mundo em português! " * 20, vocab_size=265)
    tok_path = tmp_path / "tokenizer.json"
    tok.save(tok_path)
    model = MnemosineLM(
        ModelConfig(
            vocab_size=tok.vocab_size,
            context_length=32,
            n_layers=1,
            n_heads=2,
            n_kv_heads=1,
            d_model=32,
            d_ff=64,
        )
    )
    quantize_model_int8(model)
    ckpt_path = tmp_path / "agent_int8.pt"
    save_int8_checkpoint(ckpt_path, model=model, step=1)

    agent, info = mod.build_agent_runtime(ckpt_path, tok_path)
    assert "int8_per_channel" in info
    assert "calc" in agent.registry.names
    assert "busca" in agent.registry.names


def test_optimize_for_cpu_inference_converts_blocks_and_lm_head() -> None:
    model = _tiny_model(tie_weights=True).eval()
    x = torch.randint(0, 128, (1, 12))
    with torch.no_grad():
        fp32_logits = model(x).logits
    fp32_bytes = model_memory_bytes(model)

    quantize_model_int8(model, quantize_embeddings=True)

    # Modo 'none' não altera camadas
    same_model, tag_none = optimize_for_cpu_inference(model, backend="none")
    assert tag_none == "none"
    assert isinstance(same_model.lm_head, Int8Linear)

    # Modo 'auto' deve ativar motor C++ INT8 do PyTorch (ou fp32 fallback) e converter lm_head
    opt_model, tag_auto = optimize_for_cpu_inference(model, backend="auto")
    assert tag_auto.startswith(("pytorch-", "fp32-"))
    assert not isinstance(opt_model.lm_head, Int8Linear)
    if tag_auto.startswith("pytorch-"):
        assert hasattr(opt_model.lm_head, "_packed_params")
        assert hasattr(opt_model.blocks[0].attn.q_proj, "_packed_params")
        # Memória estimada deve continuar bem menor que fp32 e maior que apenas embeddings
        opt_bytes = model_memory_bytes(opt_model)
        assert fp32_bytes * 0.2 < opt_bytes < fp32_bytes * 0.7

    with torch.no_grad():
        opt_logits = opt_model(x).logits
    cos_sim = F.cosine_similarity(fp32_logits.reshape(-1), opt_logits.reshape(-1), dim=0).item()
    assert cos_sim > 0.99

    gen = opt_model.generate(x[:, :4], max_new_tokens=5, temperature=0.0, use_cache=True)
    assert gen.shape == (1, 9)


def test_optimize_for_cpu_inference_fp32_unpack() -> None:
    model = _tiny_model(tie_weights=True).eval()
    quantize_model_int8(model, quantize_embeddings=True)
    opt_model, tag = optimize_for_cpu_inference(model, backend="fp32")
    assert tag == "fp32-unpacked"
    assert isinstance(opt_model.lm_head, torch.nn.Linear)
    assert isinstance(opt_model.blocks[0].attn.q_proj, torch.nn.Linear)


def _load_space_app() -> Any:
    import importlib.util

    app_path = Path(__file__).resolve().parents[1] / "spaces" / "mnemosine" / "app.py"
    spec = importlib.util.spec_from_file_location("mnemosine_space_app_helpers", app_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_space_app_auth_e_nome_de_nota_seguro() -> None:
    mod = _load_space_app()
    assert mod.parse_auth("chico:segredo:com:dois-pontos") == ("chico", "segredo:com:dois-pontos")
    assert mod.parse_auth(None) is None
    assert mod.parse_auth("") is None
    assert mod.parse_auth("sem-senha") is None
    assert mod.parse_auth(":senha") is None

    assert mod.safe_note_filename("reunião quinta") == "reunião_quinta.txt"
    assert mod.safe_note_filename("../../etc/passwd") == "passwd.txt"
    assert mod.safe_note_filename("notas.md") == "notas.md"
    assert mod.safe_note_filename("  ") == "nota_usuario.txt"


def test_space_app_notas_persistem_em_disco(tmp_path: Path) -> None:
    mod = _load_space_app()
    notes_dir = tmp_path / "notas"
    assert mod.load_saved_notes(notes_dir) == []

    name = mod.save_note(notes_dir, "../reuniao", "A reunião será quinta às 14h.")
    assert name == "reuniao.txt"
    assert (notes_dir / "reuniao.txt").exists()
    assert not (tmp_path / "reuniao.txt").exists()  # não escapa da pasta

    mod.save_note(notes_dir, "b.md", "Outra nota com conteúdo suficiente.")
    assert mod.load_saved_notes(notes_dir) == [
        ("b.md", "Outra nota com conteúdo suficiente."),
        ("reuniao.txt", "A reunião será quinta às 14h."),
    ]
    # Sem pasta configurada (Spaces): não grava nada, só devolve o nome
    assert mod.save_note(None, "x", "conteúdo qualquer aqui") == "x.txt"


def test_probe_quant_engine_blocks_avx2_backends_without_avx2(monkeypatch: Any) -> None:
    import pytest

    from mnemosine.quant import int8 as int8_mod

    monkeypatch.setattr(int8_mod, "cpu_supports_avx2", lambda: False)
    assert int8_mod._probe_quant_engine("x86") is False
    assert int8_mod._probe_quant_engine("fbgemm") is False

    model = _tiny_model(tie_weights=True).eval()
    quantize_model_int8(model, quantize_embeddings=True)
    with pytest.raises(RuntimeError, match="não suportado"):
        optimize_for_cpu_inference(model, backend="x86")
