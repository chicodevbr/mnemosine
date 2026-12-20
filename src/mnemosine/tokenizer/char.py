"""Tokenizador por caractere (CharTokenizer).

Excelente baseline didático: vocabulário minúsculo (~80-120 tokens em português),
implementação imediata e zero ambiguidade. Sua limitação principal é gerar
sequências longas (1 token = 1 caractere), consumindo mais janela de contexto
e obrigando o Transformer a aprender a ortografia inteira do zero.
"""

from __future__ import annotations

import json
from pathlib import Path

from mnemosine.tokenizer.base import Tokenizer

DEFAULT_SPECIAL_TOKENS = ("<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>")


class CharTokenizer(Tokenizer):
    """Mapeia cada caractere único observado no treino para um ID inteiro."""

    def __init__(
        self,
        chars: list[str],
        special_tokens: tuple[str, ...] | list[str] = DEFAULT_SPECIAL_TOKENS,
    ) -> None:
        # Remove duplicatas preservando ordem determinística
        unique_specials = list(dict.fromkeys(special_tokens))
        unique_chars = [c for c in dict.fromkeys(chars) if c not in unique_specials]

        self._itos: list[str] = unique_specials + unique_chars
        self._stoi: dict[str, int] = {tok: idx for idx, tok in enumerate(self._itos)}
        self._special_tokens: dict[str, int] = {tok: self._stoi[tok] for tok in unique_specials}

    @classmethod
    def train(
        cls,
        text: str,
        special_tokens: tuple[str, ...] | list[str] = DEFAULT_SPECIAL_TOKENS,
    ) -> CharTokenizer:
        """Constrói o vocabulário a partir de todos os caracteres presentes em `text`."""
        chars = sorted(set(text))
        return cls(chars=chars, special_tokens=special_tokens)

    @property
    def vocab_size(self) -> int:
        return len(self._itos)

    @property
    def special_tokens(self) -> dict[str, int]:
        return dict(self._special_tokens)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        """Codifica caractere por caractere; caracteres fora do vocabulário viram <|unk|>."""
        unk_id = self._special_tokens.get("<|unk|>")
        ids: list[int] = []

        if add_bos:
            if "<|bos|>" not in self._special_tokens:
                raise ValueError("Token '<|bos|>' não está registrado neste tokenizador.")
            ids.append(self._special_tokens["<|bos|>"])

        for ch in text:
            if ch in self._stoi:
                ids.append(self._stoi[ch])
            elif unk_id is not None:
                ids.append(unk_id)
            else:
                raise KeyError(f"Caractere desconhecido {ch!r} e '<|unk|>' não configurado.")

        if add_eos:
            if "<|eos|>" not in self._special_tokens:
                raise ValueError("Token '<|eos|>' não está registrado neste tokenizador.")
            ids.append(self._special_tokens["<|eos|>"])

        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        special_ids = set(self._special_tokens.values()) if skip_special_tokens else set()
        return "".join(self._itos[i] for i in ids if i not in special_ids)

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "type": "char",
            "special_tokens": list(self._special_tokens.keys()),
            "chars": [tok for tok in self._itos if tok not in self._special_tokens],
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> CharTokenizer:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("type") != "char":
            raise ValueError(f"Arquivo {path} não é um CharTokenizer válido.")
        return cls(chars=payload["chars"], special_tokens=payload["special_tokens"])
