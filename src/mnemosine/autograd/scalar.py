"""Motor de diferenciação automática escalar (estilo micrograd).

Cada instância de `Value` representa um nó em um grafo computacional dinâmico.
No `forward`, as operações criam novos nós guardando seus pais (`_prev`) e uma
função local (`_backward`) que sabe aplicar a regra da cadeia naquele nó.
No `backward()`, ordenamos o grafo topologicamente e propagamos os gradientes
da saída até as folhas.
"""

from __future__ import annotations

import math
from collections.abc import Callable


class Value:
    """Escalar com suporte a diferenciação automática (reverse-mode autodiff)."""

    def __init__(
        self,
        data: float,
        _children: tuple[Value, ...] = (),
        _op: str = "",
        label: str = "",
    ) -> None:
        self.data = float(data)
        self.grad = 0.0
        self._backward: Callable[[], None] = lambda: None
        self._prev = set(_children)
        self._op = _op
        self.label = label

    def __repr__(self) -> str:
        prefix = f"{self.label}=" if self.label else ""
        return f"Value({prefix}data={self.data:.4f}, grad={self.grad:.4f})"

    @staticmethod
    def _ensure_value(other: Value | int | float) -> Value:
        return other if isinstance(other, Value) else Value(float(other))

    def __add__(self, other: Value | int | float) -> Value:
        other_val = self._ensure_value(other)
        out = Value(self.data + other_val.data, (self, other_val), "+")

        def _backward() -> None:
            # d(a + b)/da = 1, d(a + b)/db = 1
            # Usamos += porque um mesmo nó pode alimentar múltiplos caminhos no grafo.
            self.grad += out.grad
            other_val.grad += out.grad

        out._backward = _backward
        return out

    def __radd__(self, other: Value | int | float) -> Value:
        return self + other

    def __mul__(self, other: Value | int | float) -> Value:
        other_val = self._ensure_value(other)
        out = Value(self.data * other_val.data, (self, other_val), "*")

        def _backward() -> None:
            # d(a * b)/da = b, d(a * b)/db = a
            self.grad += other_val.data * out.grad
            other_val.grad += self.data * out.grad

        out._backward = _backward
        return out

    def __rmul__(self, other: Value | int | float) -> Value:
        return self * other

    def __pow__(self, exponent: int | float) -> Value:
        if not isinstance(exponent, (int, float)):
            raise TypeError("Expoente precisa ser int ou float.")
        out = Value(self.data**exponent, (self,), f"**{exponent}")

        def _backward() -> None:
            # d(x^p)/dx = p * x^(p - 1)
            self.grad += (exponent * (self.data ** (exponent - 1))) * out.grad

        out._backward = _backward
        return out

    def __neg__(self) -> Value:
        return self * -1.0

    def __sub__(self, other: Value | int | float) -> Value:
        return self + (-self._ensure_value(other))

    def __rsub__(self, other: Value | int | float) -> Value:
        return self._ensure_value(other) + (-self)

    def __truediv__(self, other: Value | int | float) -> Value:
        return self * (self._ensure_value(other) ** -1.0)

    def __rtruediv__(self, other: Value | int | float) -> Value:
        return self._ensure_value(other) * (self**-1.0)

    def exp(self) -> Value:
        exp_val = math.exp(self.data)
        out = Value(exp_val, (self,), "exp")

        def _backward() -> None:
            # d(e^x)/dx = e^x
            self.grad += exp_val * out.grad

        out._backward = _backward
        return out

    def log(self) -> Value:
        if self.data <= 0:
            raise ValueError("log indefinido para valores <= 0.")
        out = Value(math.log(self.data), (self,), "log")

        def _backward() -> None:
            # d(ln(x))/dx = 1 / x
            self.grad += (1.0 / self.data) * out.grad

        out._backward = _backward
        return out

    def tanh(self) -> Value:
        t = math.tanh(self.data)
        out = Value(t, (self,), "tanh")

        def _backward() -> None:
            # d(tanh(x))/dx = 1 - tanh(x)^2
            self.grad += (1.0 - t * t) * out.grad

        out._backward = _backward
        return out

    def relu(self) -> Value:
        out = Value(self.data if self.data > 0.0 else 0.0, (self,), "relu")

        def _backward() -> None:
            self.grad += (1.0 if out.data > 0.0 else 0.0) * out.grad

        out._backward = _backward
        return out

    def backward(self) -> None:
        """Executa backpropagation em ordem topológica reversa a partir deste nó."""
        topo: list[Value] = []
        visited: set[Value] = set()

        def build_topo(node: Value) -> None:
            if node not in visited:
                visited.add(node)
                for parent in node._prev:
                    build_topo(parent)
                topo.append(node)

        build_topo(self)

        self.grad = 1.0
        for node in reversed(topo):
            node._backward()
