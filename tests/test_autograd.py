import math

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from mnemosine.autograd import (
    CrossEntropyWithLogits,
    Linear,
    RMSNorm,
    ScaledDotProductAttention,
    Value,
)


def test_scalar_value_matches_torch_with_branching() -> None:
    """Valida operações escalares e acumulação de gradiente quando nós se ramificam."""
    a, b, c = Value(2.0), Value(-3.0), Value(1.5)
    # `a` aparece em múltiplos caminhos -> testa acumulação com +=
    d = (a * b + a.tanh()) / (c**2 + 1.0)
    out = (d.exp() + (a * a).log()).relu()
    out.backward()

    at = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    bt = torch.tensor(-3.0, dtype=torch.float64, requires_grad=True)
    ct = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
    dt = (at * bt + torch.tanh(at)) / (ct**2 + 1.0)
    out_t = torch.relu(torch.exp(dt) + torch.log(at * at))
    out_t.backward()

    assert out.data == pytest.approx(out_t.item(), abs=1e-10)
    assert a.grad == pytest.approx(at.grad.item(), abs=1e-10)
    assert b.grad == pytest.approx(bt.grad.item(), abs=1e-10)
    assert c.grad == pytest.approx(ct.grad.item(), abs=1e-10)


@pytest.mark.parametrize("use_bias", [True, False])
def test_linear_matches_torch(use_bias: bool) -> None:
    rng = np.random.default_rng(7)
    x_np = rng.standard_normal((2, 5, 8))
    w_np = rng.standard_normal((6, 8))
    b_np = rng.standard_normal((6,)) if use_bias else None
    dout_np = rng.standard_normal((2, 5, 6))

    layer = Linear(w_np, b_np)
    y_np = layer.forward(x_np)
    dx_np = layer.backward(dout_np)

    x_t = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
    w_t = torch.tensor(w_np, dtype=torch.float64, requires_grad=True)
    b_t = torch.tensor(b_np, dtype=torch.float64, requires_grad=True) if use_bias else None
    y_t = F.linear(x_t, w_t, b_t)
    y_t.backward(torch.tensor(dout_np, dtype=torch.float64))

    assert np.allclose(y_np, y_t.detach().numpy(), atol=1e-10)
    assert np.allclose(dx_np, x_t.grad.numpy(), atol=1e-10)
    assert np.allclose(layer.grad_weight, w_t.grad.numpy(), atol=1e-10)
    if use_bias:
        assert np.allclose(layer.grad_bias, b_t.grad.numpy(), atol=1e-10)
    else:
        assert layer.grad_bias is None


def test_cross_entropy_with_logits_matches_torch_and_is_stable() -> None:
    rng = np.random.default_rng(13)
    # Adiciona +1000 para testar estabilidade numérica do log-sum-exp
    logits_np = rng.standard_normal((2, 4, 11)) + 1000.0
    targets_np = rng.integers(0, 11, size=(2, 4))

    ce = CrossEntropyWithLogits()
    loss_np = ce.forward(logits_np, targets_np)
    dlogits_np = ce.backward()

    logits_t = torch.tensor(logits_np, dtype=torch.float64, requires_grad=True)
    targets_t = torch.tensor(targets_np, dtype=torch.long)
    loss_t = F.cross_entropy(logits_t.reshape(-1, 11), targets_t.reshape(-1))
    loss_t.backward()

    assert loss_np == pytest.approx(loss_t.item(), abs=1e-10)
    assert np.allclose(dlogits_np, logits_t.grad.numpy(), atol=1e-10)


def test_rmsnorm_matches_torch() -> None:
    rng = np.random.default_rng(21)
    x_np = rng.standard_normal((2, 4, 12))
    w_np = rng.standard_normal((12,))
    dout_np = rng.standard_normal((2, 4, 12))
    eps = 1e-5

    norm = RMSNorm(w_np, eps=eps)
    y_np = norm.forward(x_np)
    dx_np = norm.backward(dout_np)

    x_t = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
    w_t = torch.tensor(w_np, dtype=torch.float64, requires_grad=True)
    rms_t = torch.rsqrt(torch.mean(x_t * x_t, dim=-1, keepdim=True) + eps)
    y_t = x_t * rms_t * w_t
    y_t.backward(torch.tensor(dout_np, dtype=torch.float64))

    assert np.allclose(y_np, y_t.detach().numpy(), atol=1e-10)
    assert np.allclose(dx_np, x_t.grad.numpy(), atol=1e-10)
    assert np.allclose(norm.grad_weight, w_t.grad.numpy(), atol=1e-10)


@pytest.mark.parametrize("causal", [True, False])
def test_scaled_dot_product_attention_matches_torch(causal: bool) -> None:
    rng = np.random.default_rng(33)
    b, h, t, d_k, d_v = 2, 3, 6, 8, 10
    q_np = rng.standard_normal((b, h, t, d_k))
    k_np = rng.standard_normal((b, h, t, d_k))
    v_np = rng.standard_normal((b, h, t, d_v))
    dout_np = rng.standard_normal((b, h, t, d_v))

    attn = ScaledDotProductAttention(causal=causal)
    out_np, probs_np = attn.forward(q_np, k_np, v_np)
    dq_np, dk_np, dv_np = attn.backward(dout_np)

    q_t = torch.tensor(q_np, dtype=torch.float64, requires_grad=True)
    k_t = torch.tensor(k_np, dtype=torch.float64, requires_grad=True)
    v_t = torch.tensor(v_np, dtype=torch.float64, requires_grad=True)

    scores_t = (q_t @ k_t.transpose(-1, -2)) / math.sqrt(d_k)
    if causal:
        mask = torch.triu(torch.ones((t, t), dtype=torch.bool), diagonal=1)
        scores_t = scores_t.masked_fill(mask, float("-inf"))
    probs_t = torch.softmax(scores_t, dim=-1)
    out_t = probs_t @ v_t
    out_t.backward(torch.tensor(dout_np, dtype=torch.float64))

    assert np.allclose(probs_np, probs_t.detach().numpy(), atol=1e-10)
    assert np.allclose(out_np, out_t.detach().numpy(), atol=1e-10)
    assert np.allclose(dq_np, q_t.grad.numpy(), atol=1e-10)
    assert np.allclose(dk_np, k_t.grad.numpy(), atol=1e-10)
    assert np.allclose(dv_np, v_t.grad.numpy(), atol=1e-10)


def test_composed_mini_transformer_step_matches_torch() -> None:
    """Encadeia RMSNorm -> Causal Attention -> Linear -> CrossEntropy na mão vs PyTorch."""
    rng = np.random.default_rng(99)
    b, t, d, vocab = 2, 5, 8, 13
    x_np = rng.standard_normal((b, t, d))
    norm_w = rng.standard_normal((d,))
    wq = rng.standard_normal((d, d))
    wk = rng.standard_normal((d, d))
    wv = rng.standard_normal((d, d))
    lm_w = rng.standard_normal((vocab, d))
    lm_b = rng.standard_normal((vocab,))
    targets_np = rng.integers(0, vocab, size=(b, t))

    # Forward + Backward manual
    norm = RMSNorm(norm_w)
    proj_q, proj_k, proj_v = Linear(wq), Linear(wk), Linear(wv)
    attn = ScaledDotProductAttention(causal=True)
    lm_head = Linear(lm_w, lm_b)
    criterion = CrossEntropyWithLogits()

    h = norm.forward(x_np)
    q, k, v = proj_q.forward(h), proj_k.forward(h), proj_v.forward(h)
    attn_out, _ = attn.forward(q, k, v)
    logits = lm_head.forward(attn_out)
    loss_np = criterion.forward(logits, targets_np)

    dlogits = criterion.backward()
    dattn_out = lm_head.backward(dlogits)
    dq, dk, dv = attn.backward(dattn_out)
    # Soma os 3 caminhos que saem de `h` (regra da cadeia multivariável!)
    dh = proj_q.backward(dq) + proj_k.backward(dk) + proj_v.backward(dv)
    dx_np = norm.backward(dh)

    # Referência PyTorch
    x_t = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
    norm_w_t = torch.tensor(norm_w, dtype=torch.float64, requires_grad=True)
    wq_t = torch.tensor(wq, dtype=torch.float64, requires_grad=True)
    wk_t = torch.tensor(wk, dtype=torch.float64, requires_grad=True)
    wv_t = torch.tensor(wv, dtype=torch.float64, requires_grad=True)
    lm_w_t = torch.tensor(lm_w, dtype=torch.float64, requires_grad=True)
    lm_b_t = torch.tensor(lm_b, dtype=torch.float64, requires_grad=True)
    targets_t = torch.tensor(targets_np, dtype=torch.long)

    h_t = x_t * torch.rsqrt(torch.mean(x_t * x_t, dim=-1, keepdim=True) + 1e-5) * norm_w_t
    q_t, k_t, v_t = F.linear(h_t, wq_t), F.linear(h_t, wk_t), F.linear(h_t, wv_t)
    scores_t = (q_t @ k_t.transpose(-1, -2)) / math.sqrt(d)
    mask = torch.triu(torch.ones((t, t), dtype=torch.bool), diagonal=1)
    probs_t = torch.softmax(scores_t.masked_fill(mask, float("-inf")), dim=-1)
    logits_t = F.linear(probs_t @ v_t, lm_w_t, lm_b_t)
    loss_t = F.cross_entropy(logits_t.reshape(-1, vocab), targets_t.reshape(-1))
    loss_t.backward()

    assert loss_np == pytest.approx(loss_t.item(), abs=1e-10)
    assert np.allclose(dx_np, x_t.grad.numpy(), atol=1e-10)
    assert np.allclose(norm.grad_weight, norm_w_t.grad.numpy(), atol=1e-10)
    assert np.allclose(proj_q.grad_weight, wq_t.grad.numpy(), atol=1e-10)
    assert np.allclose(lm_head.grad_weight, lm_w_t.grad.numpy(), atol=1e-10)
