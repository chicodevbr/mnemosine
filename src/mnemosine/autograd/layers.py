"""Forward e Backward na mão (NumPy) para os blocos centrais de um LLM.

Blocos implementados:
- Linear: projeção afim Y = X @ W^T + b
- CrossEntropyWithLogits: log-softmax estável + NLL com gradiente simplificado (p - y)
- RMSNorm: normalização por raiz média quadrática (usada em LLaMA/Mistral/Gemma)
- ScaledDotProductAttention: atenção causal/não-causal com escala 1/sqrt(d_k)

Todos os gradientes aqui são validados contra `torch.autograd` em `tests/test_autograd.py`.
"""

from __future__ import annotations

import math

import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Softmax numericamente estável subtraindo o máximo ao longo do eixo."""
    x_max = np.max(x, axis=axis, keepdims=True)
    exp_x = np.exp(x - x_max)
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


class Linear:
    """Camada linear Y = X @ W^T + b seguindo a convenção de shapes do PyTorch.

    - weight: (out_features, in_features)
    - bias:   (out_features,) opcional
    """

    def __init__(self, weight: np.ndarray, bias: np.ndarray | None = None) -> None:
        self.weight = np.array(weight, dtype=np.float64, copy=True)
        self.bias = np.array(bias, dtype=np.float64, copy=True) if bias is not None else None

        self.grad_weight: np.ndarray | None = None
        self.grad_bias: np.ndarray | None = None
        self._cache_x: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """x: (..., in_features) -> y: (..., out_features)."""
        self._cache_x = x
        out = x @ self.weight.T
        if self.bias is not None:
            out = out + self.bias
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """Propaga dL/dY de volta para X, weight e bias.

        Como Y = X @ W^T + b:
        - dX = dY @ W
        - dW = dY_2d^T @ X_2d
        - db = sum(dY_2d, axis=0)
        """
        if self._cache_x is None:
            raise RuntimeError("Chame forward() antes de backward().")

        x = self._cache_x
        in_features = x.shape[-1]
        out_features = dout.shape[-1]

        x_2d = x.reshape(-1, in_features)
        dout_2d = dout.reshape(-1, out_features)

        self.grad_weight = dout_2d.T @ x_2d
        if self.bias is not None:
            self.grad_bias = np.sum(dout_2d, axis=0)

        return dout @ self.weight


class CrossEntropyWithLogits:
    """Cross-Entropy estável a partir de logits brutos (sem softmax prévio).

    Aceita logits com shape (..., vocab_size) e targets com shape (...).
    """

    def __init__(self) -> None:
        self._cache: tuple[np.ndarray, np.ndarray, tuple[int, ...]] | None = None

    def forward(self, logits: np.ndarray, targets: np.ndarray) -> float:
        """Retorna a perda média escalar usando o truque log-sum-exp."""
        orig_shape = logits.shape
        vocab_size = orig_shape[-1]

        logits_2d = logits.reshape(-1, vocab_size)
        targets_1d = targets.reshape(-1).astype(np.int64)
        n = logits_2d.shape[0]

        # Subtrair o máximo por linha evita overflow em exp(logits)
        shifted = logits_2d - np.max(logits_2d, axis=-1, keepdims=True)
        exp_shifted = np.exp(shifted)
        sum_exp = np.sum(exp_shifted, axis=-1, keepdims=True)

        probs = exp_shifted / sum_exp
        log_probs = shifted - np.log(sum_exp)

        loss = -float(np.mean(log_probs[np.arange(n), targets_1d]))
        self._cache = (probs, targets_1d, orig_shape)
        return loss

    def backward(self, dout: float = 1.0) -> np.ndarray:
        """Gradiente combinado de Softmax + Cross-Entropy.

        Para cada exemplo i:
            dL_i / dz_{i, c} = p_{i, c} - 1[c == target_i]
        Como a perda é a média sobre N tokens, dividimos por N.
        """
        if self._cache is None:
            raise RuntimeError("Chame forward() antes de backward().")

        probs, targets_1d, orig_shape = self._cache
        n = probs.shape[0]

        dlogits = probs.copy()
        dlogits[np.arange(n), targets_1d] -= 1.0
        dlogits = (dlogits / n) * dout
        return dlogits.reshape(orig_shape)


class RMSNorm:
    """Root Mean Square Layer Normalization: y = (x / rms(x)) * weight.

    Diferente da LayerNorm, não subtrai a média; normaliza apenas pela norma RMS.
    """

    def __init__(self, weight: np.ndarray, eps: float = 1e-5) -> None:
        self.weight = np.array(weight, dtype=np.float64, copy=True)
        self.eps = eps
        self.grad_weight: np.ndarray | None = None
        self._cache: tuple[np.ndarray, np.ndarray] | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        """x: (..., d_model) -> y: (..., d_model)."""
        ms = np.mean(x * x, axis=-1, keepdims=True)
        inv_rms = 1.0 / np.sqrt(ms + self.eps)
        x_hat = x * inv_rms

        self._cache = (x_hat, inv_rms)
        return x_hat * self.weight

    def backward(self, dout: np.ndarray) -> np.ndarray:
        """Derivada analítica da RMSNorm.

        Sendo x_hat = x * r e r = (mean(x^2) + eps)^(-1/2):
            dweight = sum_{batch} (dout * x_hat)
            dx_hat  = dout * weight
            dx      = r * (dx_hat - x_hat * mean(dx_hat * x_hat))

        Intuição geométrica: o termo `- x_hat * mean(dx_hat * x_hat)` remove
        a componente do gradiente na direção radial de x, mantendo a escala estável.
        """
        if self._cache is None:
            raise RuntimeError("Chame forward() antes de backward().")

        x_hat, inv_rms = self._cache
        reduce_axes = tuple(range(dout.ndim - 1))
        self.grad_weight = np.sum(dout * x_hat, axis=reduce_axes)

        dx_hat = dout * self.weight
        proj = np.mean(dx_hat * x_hat, axis=-1, keepdims=True)
        return inv_rms * (dx_hat - x_hat * proj)


class ScaledDotProductAttention:
    """Atenção escalada por produto escalar: softmax((Q @ K^T) * scale) @ V.

    Suporta tensores com dimensões de batch/heads arbitrárias: (..., T, D).
    O parâmetro `scale` pode ser alterado (ex.: 1.0) para observar na prática
    como a falta do fator 1/sqrt(d_k) satura o softmax e zera gradientes.
    """

    def __init__(self, causal: bool = True, scale: float | None = None) -> None:
        self.causal = causal
        self.scale = scale
        self._cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float] | None = None

    def forward(
        self,
        q: np.ndarray,
        k: np.ndarray,
        v: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Retorna (out, attn_probs)."""
        d_k = q.shape[-1]
        scale = (1.0 / math.sqrt(d_k)) if self.scale is None else self.scale

        scores = (q @ np.swapaxes(k, -1, -2)) * scale
        if self.causal:
            t_q, t_k = scores.shape[-2], scores.shape[-1]
            mask = np.triu(np.ones((t_q, t_k), dtype=bool), k=1)
            scores = np.where(mask, -np.inf, scores)

        probs = softmax(scores, axis=-1)
        out = probs @ v

        self._cache = (q, k, v, probs, scale)
        return out, probs

    def backward(self, dout: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Retorna (dQ, dK, dV) propagando pelo matmul, softmax e produto QK^T.

        Passo-chave — Jacobiano do Softmax por linha:
            ds_i = p_i * (dp_i - sum_j (dp_j * p_j))
        """
        if self._cache is None:
            raise RuntimeError("Chame forward() antes de backward().")

        q, k, v, probs, scale = self._cache

        # 1. out = probs @ V
        dprobs = dout @ np.swapaxes(v, -1, -2)
        dv = np.swapaxes(probs, -1, -2) @ dout

        # 2. probs = softmax(scores)  (posições mascaradas têm probs == 0 -> dscores == 0)
        dot = np.sum(dprobs * probs, axis=-1, keepdims=True)
        dscores = probs * (dprobs - dot)

        # 3. scores = (Q @ K^T) * scale
        dscores_scaled = dscores * scale
        dq = dscores_scaled @ k
        dk = np.swapaxes(dscores_scaled, -1, -2) @ q

        return dq, dk, dv
