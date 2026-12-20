"""Demonstração prática da Fase 0.5 (Backpropagation na mão).

Execute com:
    uv run python scripts/demo_autograd.py
"""

from __future__ import annotations

import numpy as np

from mnemosine.autograd import ScaledDotProductAttention, Value


def demo_scalar_training() -> None:
    print("=== 1. Autograd Escalar: treinando um neurônio simples ===")
    # Queremos aprender y = tanh(w1 * x1 + w2 * x2 + b) para 3 exemplos simples
    dataset = [
        ([1.0, 0.5], 0.8),
        ([-1.0, 0.2], -0.7),
        ([0.4, -0.9], -0.4),
    ]
    w1, w2, b = Value(0.1), Value(-0.2), Value(0.0)
    params = [w1, w2, b]
    lr = 0.2

    for step in range(1, 26):
        loss = Value(0.0)
        for (x1, x2), target in dataset:
            pred = (w1 * x1 + w2 * x2 + b).tanh()
            loss = loss + (pred - target) ** 2
        loss = loss / len(dataset)

        # Importante: zerar gradientes antes de cada backward (acumulação usa +=)
        for p in params:
            p.grad = 0.0
        loss.backward()

        for p in params:
            p.data -= lr * p.grad

        if step in {1, 5, 10, 25}:
            print(
                f"step={step:2d} | loss={loss.data:.6f} | "
                f"w1={w1.data:+.3f}, w2={w2.data:+.3f}, b={b.data:+.3f}"
            )


def demo_attention_scaling() -> None:
    print("\n=== 2. Por que dividimos QK^T por sqrt(d_k) na atenção? ===")
    rng = np.random.default_rng(42)
    t, d_k = 64, 512
    q = rng.standard_normal((1, t, d_k))
    k = rng.standard_normal((1, t, d_k))
    v = rng.standard_normal((1, t, d_k))
    dout = rng.standard_normal((1, t, d_k))

    for label, scale in [("COM 1/sqrt(d_k)", None), ("SEM escala (1.0)", 1.0)]:
        attn = ScaledDotProductAttention(causal=True, scale=scale)
        _, probs = attn.forward(q, k, v)
        dq, _, _ = attn.backward(dout)

        # Ignora a posição 0 (só vê a si mesma na máscara causal -> prob sempre 1.0)
        max_probs = np.max(probs[0, 1:], axis=-1)
        saturated_pct = 100.0 * float(np.mean(max_probs > 0.99))
        token_dq_norms = np.linalg.norm(dq[0, 1:], axis=-1)
        print(
            f"{label:18s} | prob máx média={np.mean(max_probs):.4f} | "
            f"saturadas (>0.99)={saturated_pct:5.1f}% | "
            f"mediana ||dQ_t||={np.median(token_dq_norms):.4f} | "
            f"máx ||dQ_t||={np.max(token_dq_norms):.4f}"
        )
    print(
        "Sem 1/sqrt(d_k), os logits crescem com desvio sqrt(d_k), quase todas as linhas "
        "saturam (gradiente quase zero na mediana) enquanto poucas linhas não saturadas "
        "geram picos enormes de gradiente — receita perfeita para treino instável."
    )


if __name__ == "__main__":
    demo_scalar_training()
    demo_attention_scaling()
