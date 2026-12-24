import copy
import math
from pathlib import Path

import pytest
import torch

from mnemosine.model import MnemosineLM, ModelConfig
from mnemosine.posttrain import (
    IGNORE_INDEX,
    DPOConfig,
    DPOPreference,
    LoRALinear,
    SFTConfig,
    SFTExample,
    apply_lora,
    dpo_loss,
    encode_sft_example,
    format_chat_prompt,
    lora_parameter_summary,
    merge_lora,
    run_dpo,
    run_sft,
    sequence_logprobs,
)
from mnemosine.tokenizer import CharTokenizer
from mnemosine.utils import seed_everything


def _make_model_and_tokenizer() -> tuple[MnemosineLM, CharTokenizer]:
    corpus = (
        "Usuário: O que é um LLM?\n"
        "Assistente: Um modelo de linguagem grande treinado para prever o próximo token.\n"
        "Usuário: Como funciona o RoPE?\n"
        "Assistente: Rotaciona consultas e chaves conforme a posição relativa.\n"
        "Não sei responder isso. Resposta ruim e vaga.\n"
    )
    tok = CharTokenizer.train(corpus)
    cfg = ModelConfig(
        vocab_size=tok.vocab_size,
        context_length=128,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_model=32,
        d_ff=64,
        dropout=0.0,
    )
    return MnemosineLM(cfg), tok


def test_lora_zero_init_and_exact_merge() -> None:
    seed_everything(42)
    model, tok = _make_model_and_tokenizer()
    model.eval()
    x = torch.randint(0, tok.vocab_size, (2, 12))

    with torch.no_grad():
        base_logits = model(x).logits.clone()

    # 1. Após apply_lora com B=0, a saída inicial deve ser idêntica ao modelo base
    n_adapted = apply_lora(model, rank=4, alpha=8.0)
    assert n_adapted == 2 * 4  # 2 camadas * (q, k, v, o)

    summary = lora_parameter_summary(model)
    assert 0 < summary["trainable_params"] < summary["total_params"]
    assert all(
        ("lora_" in name) == p.requires_grad for name, p in model.named_parameters()
    )

    with torch.no_grad():
        lora_init_logits = model(x).logits
    assert torch.allclose(base_logits, lora_init_logits, atol=1e-6)

    # 2. Altera pesos LoRA (simulando treino) e valida que merge_lora preserva saída exata
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, LoRALinear):
                m.lora_b.normal_(mean=0.0, std=0.1)
        trained_lora_logits = model(x).logits

    assert not torch.allclose(base_logits, trained_lora_logits, atol=1e-4)

    n_merged = merge_lora(model)
    assert n_merged == n_adapted
    assert not any(isinstance(m, LoRALinear) for m in model.modules())

    with torch.no_grad():
        merged_logits = model(x).logits
    assert torch.allclose(trained_lora_logits, merged_logits, atol=1e-5)


def test_sft_loss_masking_and_training_convergence(tmp_path: Path) -> None:
    seed_everything(7)
    model, tok = _make_model_and_tokenizer()
    ex = SFTExample(
        prompt="O que é um LLM?",
        response="Um modelo de linguagem grande.",
    )
    prompt_ids = tok.encode(format_chat_prompt(ex.prompt))
    x, y = encode_sft_example(ex, tokenizer=tok, max_length=128)

    # Todos os tokens do prompt devem estar mascarados com -100,
    # mas o 1º token da resposta e o <|eos|> final devem estar ativos!
    mask_len = len(prompt_ids) - 1
    assert all(t == IGNORE_INDEX for t in y[:mask_len])
    assert y[mask_len] != IGNORE_INDEX
    assert y[-1] == tok.special_tokens["<|eos|>"]

    # Treina SFT completo com validação e checkpointing
    examples = [
        ex,
        SFTExample("Como funciona o RoPE?", "Rotaciona consultas e chaves."),
    ]
    ckpt_dir = tmp_path / "sft_ckpt"
    losses = run_sft(
        model,
        examples=examples,
        val_examples=examples,
        tokenizer=tok,
        config=SFTConfig(
            epochs=30,
            batch_size=2,
            learning_rate=1e-2,
            min_lr=2e-3,
            device="cpu",
            checkpoint_dir=str(ckpt_dir),
        ),
    )
    assert losses[-1] < losses[0] * 0.4
    assert (ckpt_dir / "sft_best.pt").exists()
    assert (ckpt_dir / "sft_latest.pt").exists()
    assert (ckpt_dir / "sft_metrics.jsonl").exists()

    # Agora injeta LoRA nas projeções de atenção + MLP e confirma treino com poucos parâmetros
    apply_lora(
        model,
        rank=4,
        alpha=8.0,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "w_gate", "w_up", "w_down"),
    )
    lora_losses = run_sft(
        model,
        examples=examples,
        tokenizer=tok,
        config=SFTConfig(epochs=15, batch_size=2, learning_rate=5e-3, device="cpu"),
    )
    assert lora_losses[-1] < lora_losses[0]


def test_dpo_identity_and_alignment_improves_margin(tmp_path: Path) -> None:
    seed_everything(13)
    policy, tok = _make_model_and_tokenizer()
    ref = copy.deepcopy(policy)

    # Identidade teórica: se policy == ref, DPO loss == ln(2)
    lp = torch.tensor([-5.0, -3.2])
    loss0, m0 = dpo_loss(lp, lp - 1.0, lp, lp - 1.0, beta=0.1)
    assert loss0.item() == pytest.approx(math.log(2.0), abs=1e-6)
    assert m0["reward_margin"] == pytest.approx(0.0, abs=1e-6)

    # Verifica que sequence_logprobs ignora posições mascaradas
    x = torch.randint(0, tok.vocab_size, (1, 8))
    y_masked = torch.full((1, 8), IGNORE_INDEX, dtype=torch.long)
    assert sequence_logprobs(policy, x, y_masked).item() == pytest.approx(0.0, abs=1e-6)

    # Guarda cópia dos pesos do ref para garantir que permanece congelado
    ref_weight_before = ref.tok_emb.weight.detach().clone()

    prefs = [
        DPOPreference(
            prompt="O que é um LLM?",
            chosen="Um modelo de linguagem grande treinado para prever o próximo token.",
            rejected="Não sei responder isso.",
        ),
        DPOPreference(
            prompt="Como funciona o RoPE?",
            chosen="Rotaciona consultas e chaves conforme a posição relativa.",
            rejected="Resposta ruim e vaga.",
        ),
    ]

    dpo_dir = tmp_path / "dpo_ckpt"
    apply_lora(policy, rank=4, alpha=8.0)
    history = run_dpo(
        policy_model=policy,
        ref_model=ref,
        preferences=prefs,
        val_preferences=prefs,
        tokenizer=tok,
        config=DPOConfig(
            epochs=25,
            batch_size=2,
            grad_accum_steps=1,
            beta=0.2,
            learning_rate=5e-3,
            min_lr=1e-3,
            device="cpu",
            checkpoint_dir=str(dpo_dir),
        ),
    )

    assert history[0]["loss"] == pytest.approx(math.log(2.0), abs=1e-3)
    assert history[-1]["loss"] < 0.35
    assert history[-1]["reward_margin"] > 0.8
    assert history[-1]["reward_accuracy"] == pytest.approx(1.0)
    assert "val_loss" in history[-1]
    assert (dpo_dir / "dpo_best.pt").exists()
    assert (dpo_dir / "dpo_metrics.jsonl").exists()
    assert torch.equal(ref.tok_emb.weight, ref_weight_before)


def test_sft_evals_per_epoch_logs_mid_epoch(tmp_path: Path) -> None:
    import json

    seed_everything(11)
    model, tok = _make_model_and_tokenizer()
    examples = [
        SFTExample("O que é um LLM?", "Um modelo de linguagem grande."),
        SFTExample("Como funciona o RoPE?", "Rotaciona consultas e chaves."),
        SFTExample("O que é um LLM?", "Um modelo de linguagem grande."),
        SFTExample("Como funciona o RoPE?", "Rotaciona consultas e chaves."),
    ]
    ckpt_dir = tmp_path / "sft_mid"
    run_sft(
        model,
        examples=examples,
        val_examples=examples,
        tokenizer=tok,
        config=SFTConfig(
            epochs=2,
            batch_size=1,
            learning_rate=5e-3,
            device="cpu",
            checkpoint_dir=str(ckpt_dir),
            evals_per_epoch=2,
        ),
    )
    rows = [
        json.loads(line)
        for line in (ckpt_dir / "sft_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    epochs_logged = [row["epoch"] for row in rows]
    # Meia época (0.5, 1.5) e fim de época (1, 2) devem ter sido avaliados.
    assert 0.5 in epochs_logged
    assert 1.5 in epochs_logged
    assert (ckpt_dir / "sft_best.pt").exists()
