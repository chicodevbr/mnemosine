"""Interface comum para os tokenizadores do projeto Mnemosine."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class Tokenizer(ABC):
    """Contrato base para tokenizadores (Char, BPE, etc.)."""

    @property
    @abstractmethod
    def vocab_size(self) -> int:
        """Número total de tokens no vocabulário (incluindo tokens especiais)."""

    @property
    @abstractmethod
    def special_tokens(self) -> dict[str, int]:
        """Mapeamento de token especial (ex.: '<|eos|>') para seu ID."""

    @abstractmethod
    def encode(self, text: str) -> list[int]:
        """Converte uma string UTF-8 em uma sequência de IDs inteiros."""

    @abstractmethod
    def decode(self, ids: list[int]) -> str:
        """Reconstrói a string a partir de uma sequência de IDs."""

    @abstractmethod
    def save(self, path: str | Path) -> None:
        """Salva o tokenizador treinado em disco."""

    @classmethod
    @abstractmethod
    def load(cls, path: str | Path) -> Tokenizer:
        """Carrega um tokenizador salvo anteriormente."""
