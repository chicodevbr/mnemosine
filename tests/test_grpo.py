from pathlib import Path

import pytest
import torch

from mnemosine.model import MnemosineLM, ModelConfig
from mnemosine.posttrain import (
    GRPOConfig,
    apply_lora,
    compute_group_advantages,
    compute_verifiable_reward,
    disable_lora,
    extract_xml_answer,
    generate_pt_math_tasks,
    grpo_loss,
    has_valid_cot_format,
    make_cold_start_sft_examples,
    run_grpo,
    schulman_kl_approx,
)
from mnemosine.tokenizer import CharTokenizer
from mnemosine.utils import seed_everything


def test_group_advantages_zero_mean_and_constant_group_safe() -> None:
    rewards = torch.tensor([0.0, 0.25, 1.0, 1.25])
    adv = compute_group_advantages(rewards)
    assert adv.mean().item() == pytest.approx(0.0, abs=1e-5)
    assert adv.std(unbiased=False).item() == pytest.approx(1.0, abs=1e-4)
    assert adv[-1] > adv[2] > adv[1] > adv[0]

    # Grupo com recompensas todas iguais -> vantagens exatamente 0 (sem NaN/explosão)
    equal_rewards = torch.tensor([0.25, 0.25, 0.25, 0.25])
    zero_adv = compute_group_advantages(equal_rewards)
    assert torch.allclose(zero_adv, torch.zeros_like(equal_rewards))


def test_schulman_kl_non_negative_and_zero_at_identity() -> None:
    seed_everything(0)
    lp = torch.randn(4, 16) - 2.0
    kl_zero = schulman_kl_approx(lp, lp)
    assert torch.allclose(kl_zero, torch.zeros_like(lp), atol=1e-6)

    # Desigualdade fundamental: exp(delta) - delta - 1 >= 0 para qualquer delta
    ref_lp = lp + torch.randn_like(lp) * 1.5
    kl_pos = schulman_kl_approx(lp, ref_lp)
    assert float(kl_pos.min().item()) >= -1e-6
    assert float(kl_pos.mean().item()) > 0.0


def test_grpo_loss_gradient_direction_and_clipping() -> None:
    # Vantagem positiva deve gerar gradiente negativo na loss -> aumenta policy_logps
    pol = torch.tensor([[-1.0, -1.5], [-1.0, -1.5]], requires_grad=True)
    old = pol.detach().clone()
    ref = pol.detach().clone()
    mask = torch.ones_like(pol)
    adv = torch.tensor([1.0, -1.0])

    loss, metrics = grpo_loss(pol, old, ref, mask, adv, clip_eps=0.2, kl_beta=0.04)
    loss.backward()

    assert metrics["mean_kl"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["clip_frac"] == pytest.approx(0.0, abs=1e-6)
    # Row 0 (adv=+1): grad < 0 (gradient descent AUMENTA log-prob!)
    assert float(pol.grad[0].max().item()) < 0.0
    # Row 1 (adv=-1): grad > 0 (gradient descent DIMINUI log-prob!)
    assert float(pol.grad[1].min().item()) > 0.0

    # Quando ratio ultrapassa 1 + clip_eps com adv > 0, clip_frac > 0
    pol_far = (old + 0.5).detach().requires_grad_(True)
    _, far_metrics = grpo_loss(pol_far, old, ref, mask, adv, clip_eps=0.2, kl_beta=0.04)
    assert far_metrics["clip_frac"] > 0.0


def test_verifiable_math_tasks_and_reward_scoring() -> None:
    tasks = generate_pt_math_tasks(20, difficulty="mixed", seed=7)
    assert len(tasks) == 20
    sft_ex = make_cold_start_sft_examples(tasks[:3])
    assert len(sft_ex) == 3

    for task in tasks:
        gold = task.full_cot_target()
        assert has_valid_cot_format(gold)
        assert extract_xml_answer(gold) == task.answer
        rew, info = compute_verifiable_reward(gold, expected_answer=task.answer)
        assert rew == pytest.approx(1.25)
        assert info["correct"] == 1.0
        assert info["format_ok"] == 1.0

    # Resposta errada com formato correto recebe apenas bônus de formato (0.25)
    wrong_fmt = "<pensamento>Errei a conta.</pensamento>\n<resposta>-99999</resposta>"
    rew_wrong, info_wrong = compute_verifiable_reward(wrong_fmt, expected_answer=42)
    assert rew_wrong == pytest.approx(0.25)
    assert info_wrong["correct"] == 0.0
    assert info_wrong["format_ok"] == 1.0

    # Sem tags mas terminando com o número certo recebe bônus parcial de bootstrap (0.15)
    rew_boot, _ = compute_verifiable_reward("A conta dá 42", expected_answer=42)
    assert rew_boot == pytest.approx(0.15)


def test_disable_lora_restores_exact_base_logits() -> None:
    seed_everything(3)
    cfg = ModelConfig(
        vocab_size=32,
        context_length=32,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        d_model=16,
        d_ff=32,
    )
    model = MnemosineLM(cfg)
    model.eval()
    x = torch.randint(0, 32, (2, 8))

    with torch.no_grad():
        base_logits = model(x).logits.clone()

    apply_lora(model, rank=4, alpha=8.0)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_b" in name:
                param.normal_(0.0, 0.2)
        adapted_logits = model(x).logits.clone()

    assert not torch.allclose(base_logits, adapted_logits, atol=1e-4)

    with torch.no_grad(), disable_lora(model):
        ref_logits = model(x).logits
    assert torch.allclose(base_logits, ref_logits, atol=1e-6)

    # Ao sair do contexto, LoRA volta a ficar ativo!
    with torch.no_grad():
        after_logits = model(x).logits
    assert torch.allclose(adapted_logits, after_logits, atol=1e-6)


def test_run_grpo_end_to_end_smoke(tmp_path: Path) -> None:
    seed_everything(42)
    tasks = generate_pt_math_tasks(4, difficulty="easy", seed=42)
    corpus = " ".join(t.prompt + " " + t.full_cot_target() for t in tasks) + " Usuário: Assistente:"
    tok = CharTokenizer.train(corpus)
    cfg = ModelConfig(
        vocab_size=tok.vocab_size,
        context_length=256,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        d_model=16,
        d_ff=32,
    )
    policy = MnemosineLM(cfg)
    ref = MnemosineLM(cfg)
    ref.load_state_dict(policy.state_dict())
    ref_emb_before = ref.tok_emb.weight.detach().clone()

    out_dir = tmp_path / "grpo_run"
    history = run_grpo(
        policy_model=policy,
        ref_model=ref,
        tasks=tasks,
        tokenizer=tok,
        config=GRPOConfig(
            num_steps=3,
            group_size=2,
            grpo_epochs=1,
            max_new_tokens=12,
            device="cpu",
            checkpoint_dir=str(out_dir),
            log_interval=1,
        ),
    )

    assert len(history) == 3
    assert (out_dir / "grpo_latest.pt").exists()
    assert (out_dir / "grpo_metrics.jsonl").exists()
    assert torch.equal(ref.tok_emb.weight, ref_emb_before)
