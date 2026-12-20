"""Tokenizador Byte-Level BPE (Byte-Pair Encoding) implementado do zero.

Inspirado no GPT-2 / GPT-4 / minbpe, com foco em texto Unicode e português (PT-BR):
- Vocabulário base de 256 bytes UTF-8 (0..255): zero `<|unk|>`, reconstrução sem perda
  para qualquer acento (`á`, `ã`, `ç`, `ê`), símbolo ou emoji.
- Pré-tokenização com regex Unicode (separa letras, blocos de até 3 dígitos,
  pontuação e espaços) impedindo merges artificiais através de fronteiras de palavras.
- Treino otimizado sobre frequências de fragmentos únicos + índice invertido de pares,
  mantendo o algoritmo exato e rápido mesmo em CPU.
"""

from __future__ import annotations

import heapq
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from tqdm import tqdm

from mnemosine.tokenizer.base import Tokenizer

# Padrão Unicode usando apenas a biblioteca padrão `re`:
# - ` ?[^\W\d_]+`: espaço opcional + sequência de letras Unicode (inclui acentos PT-BR)
# - ` ?\d{1,3}`:   blocos de até 3 dígitos (padrão GPT-4 / LLaMA-3)
# - ` ?[^\s\w]+`:  pontuação e símbolos
# - ` ?_+`:        sublinhados
# - `\s+(?!\S)|\s+`: quebras de linha e espaços preservados sem perda
DEFAULT_PT_PATTERN = r" ?[^\W\d_]+| ?\d{1,3}| ?[^\s\w]+| ?_+|\s+(?!\S)|\s+"

DEFAULT_BPE_SPECIAL_TOKENS = ("<|pad|>", "<|bos|>", "<|eos|>")


def _merge_sequence(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """Substitui todas as ocorrências não sobrepostas de `pair` por `new_id`."""
    a, b = pair
    out: list[int] = []
    i = 0
    n = len(ids)
    while i < n:
        if i + 1 < n and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer(Tokenizer):
    """Tokenizador Byte-Level BPE treinável do zero."""

    def __init__(
        self,
        merges: dict[tuple[int, int], int] | None = None,
        special_tokens: dict[str, int] | None = None,
        pattern: str = DEFAULT_PT_PATTERN,
    ) -> None:
        self.merges: dict[tuple[int, int], int] = dict(merges or {})
        self._special_tokens: dict[str, int] = dict(special_tokens or {})
        self._inverse_special: dict[int, str] = {v: k for k, v in self._special_tokens.items()}
        self.pattern = pattern
        self._compiled_pattern = re.compile(pattern)

        # Vocabulário de bytes: IDs 0..255 são os bytes brutos; merges concatenam bytes
        self._vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for (a, b), new_id in sorted(self.merges.items(), key=lambda kv: kv[1]):
            self._vocab[new_id] = self._vocab[a] + self._vocab[b]

        self._special_regex = self._compile_special_regex()
        self._encode_cache: dict[bytes, tuple[int, ...]] = {}
        self._max_cache_size = 500_000

    def _compile_special_regex(self) -> re.Pattern[str] | None:
        if not self._special_tokens:
            return None
        # Ordena do maior para o menor para evitar conflito de prefixo
        escaped = [re.escape(tok) for tok in sorted(self._special_tokens, key=len, reverse=True)]
        return re.compile("(" + "|".join(escaped) + ")")

    @classmethod
    def train(
        cls,
        text: str,
        vocab_size: int,
        special_tokens: tuple[str, ...] | list[str] = DEFAULT_BPE_SPECIAL_TOKENS,
        pattern: str = DEFAULT_PT_PATTERN,
        show_progress: bool = False,
    ) -> BPETokenizer:
        """Treina merges BPE sobre `text` até atingir `vocab_size` (incluindo especiais)."""
        unique_specials = list(dict.fromkeys(special_tokens))
        min_vocab = 256 + len(unique_specials)
        if vocab_size < min_vocab:
            raise ValueError(
                f"vocab_size ({vocab_size}) deve ser >= 256 + len(special_tokens) ({min_vocab})."
            )

        num_merges = vocab_size - min_vocab
        compiled = re.compile(pattern)

        # 1. Pré-tokeniza e agrupa fragmentos idênticos por frequência
        chunk_counts: Counter[bytes] = Counter(
            chunk.encode("utf-8") for chunk in compiled.findall(text)
        )
        chunks: list[list[int]] = [list(chunk_bytes) for chunk_bytes in chunk_counts]
        freqs: list[int] = list(chunk_counts.values())

        # 2. Conta pares adjacentes iniciais e monta índice invertido par -> índices de chunks
        pair_counts: dict[tuple[int, int], int] = {}
        pair_to_chunks: dict[tuple[int, int], set[int]] = defaultdict(set)

        for idx, (seq, freq) in enumerate(zip(chunks, freqs, strict=True)):
            for i in range(len(seq) - 1):
                pair = (seq[i], seq[i + 1])
                pair_counts[pair] = pair_counts.get(pair, 0) + freq
                pair_to_chunks[pair].add(idx)

        # 3. Loop principal do BPE com max-heap (lazy deletion): O(log P) por merge
        heap: list[tuple[int, int, int]] = [
            (-count, a, b) for (a, b), count in pair_counts.items() if count > 0
        ]
        heapq.heapify(heap)

        merges: dict[tuple[int, int], int] = {}
        next_id = 256

        merge_iter = range(num_merges)
        if show_progress:
            merge_iter = tqdm(merge_iter, desc="Treinando BPE", unit="merge")

        for _ in merge_iter:
            best_pair: tuple[int, int] | None = None
            while heap:
                neg_count, a, b = heapq.heappop(heap)
                candidate = (a, b)
                current = pair_counts.get(candidate, 0)
                if current > 0 and -neg_count == current:
                    best_pair = candidate
                    break
            if best_pair is None:
                break

            merges[best_pair] = next_id
            affected_indices = list(pair_to_chunks.pop(best_pair, ()))
            pair_deltas: dict[tuple[int, int], int] = {}

            for idx in affected_indices:
                seq = chunks[idx]
                freq = freqs[idx]
                new_seq = _merge_sequence(seq, best_pair, next_id)
                chunks[idx] = new_seq

                old_c_map = Counter(zip(seq, seq[1:], strict=False))
                new_c_map = Counter(zip(new_seq, new_seq[1:], strict=False))

                for pair, old_c in old_c_map.items():
                    new_c = new_c_map.get(pair, 0)
                    if new_c != old_c:
                        pair_deltas[pair] = pair_deltas.get(pair, 0) + (new_c - old_c) * freq
                        if new_c == 0 and pair != best_pair:
                            pair_to_chunks[pair].discard(idx)

                for pair, new_c in new_c_map.items():
                    if pair not in old_c_map:
                        pair_deltas[pair] = pair_deltas.get(pair, 0) + new_c * freq
                        pair_to_chunks[pair].add(idx)

            pair_counts.pop(best_pair, None)
            for pair, delta in pair_deltas.items():
                if pair == best_pair or delta == 0:
                    continue
                new_total = pair_counts.get(pair, 0) + delta
                if new_total <= 0:
                    pair_counts.pop(pair, None)
                else:
                    pair_counts[pair] = new_total
                    heapq.heappush(heap, (-new_total, pair[0], pair[1]))

            next_id += 1

        # 4. Atribui IDs finais aos tokens especiais
        special_map = {tok: next_id + i for i, tok in enumerate(unique_specials)}
        return cls(merges=merges, special_tokens=special_map, pattern=pattern)

    @property
    def vocab_size(self) -> int:
        return len(self._vocab) + len(self._special_tokens)

    @property
    def special_tokens(self) -> dict[str, int]:
        return dict(self._special_tokens)

    def _encode_chunk_bytes(self, chunk_bytes: bytes) -> tuple[int, ...]:
        cached = self._encode_cache.get(chunk_bytes)
        if cached is not None:
            return cached

        ids = list(chunk_bytes)
        while len(ids) >= 2:
            # Escolhe o par adjacente que foi aprendido primeiro (menor rank/ID)
            best_pair: tuple[int, int] | None = None
            best_rank: int | None = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = self.merges.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None or best_rank is None:
                break
            ids = _merge_sequence(ids, best_pair, best_rank)

        result = tuple(ids)
        if len(self._encode_cache) < self._max_cache_size:
            self._encode_cache[chunk_bytes] = result
        return result

    def _encode_ordinary(self, text: str) -> list[int]:
        ids: list[int] = []
        for chunk in self._compiled_pattern.findall(text):
            ids.extend(self._encode_chunk_bytes(chunk.encode("utf-8")))
        return ids

    def encode(
        self,
        text: str,
        allowed_special: bool = True,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        """Codifica texto UTF-8 em IDs, reconhecendo tokens especiais se `allowed_special=True`."""
        ids: list[int] = []
        if add_bos:
            if "<|bos|>" not in self._special_tokens:
                raise ValueError("Token '<|bos|>' não está registrado neste tokenizador.")
            ids.append(self._special_tokens["<|bos|>"])

        if allowed_special and self._special_regex is not None:
            for part in self._special_regex.split(text):
                if not part:
                    continue
                if part in self._special_tokens:
                    ids.append(self._special_tokens[part])
                else:
                    ids.extend(self._encode_ordinary(part))
        else:
            ids.extend(self._encode_ordinary(text))

        if add_eos:
            if "<|eos|>" not in self._special_tokens:
                raise ValueError("Token '<|eos|>' não está registrado neste tokenizador.")
            ids.append(self._special_tokens["<|eos|>"])

        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        """Reconstrói a string UTF-8 a partir da lista de IDs."""
        parts: list[str] = []
        byte_buffer = bytearray()

        for token_id in ids:
            if token_id in self._inverse_special:
                if byte_buffer:
                    parts.append(byte_buffer.decode("utf-8", errors="replace"))
                    byte_buffer.clear()
                if not skip_special_tokens:
                    parts.append(self._inverse_special[token_id])
            elif token_id in self._vocab:
                byte_buffer.extend(self._vocab[token_id])
            else:
                raise KeyError(f"ID de token desconhecido: {token_id}")

        if byte_buffer:
            parts.append(byte_buffer.decode("utf-8", errors="replace"))

        return "".join(parts)

    def token_str(self, token_id: int) -> str:
        """Retorna representação legível de um único token (útil para inspeção)."""
        if token_id in self._inverse_special:
            return self._inverse_special[token_id]
        return self._vocab[token_id].decode("utf-8", errors="replace")

    def tokenize(self, text: str) -> list[str]:
        """Retorna a lista de subpalavras legíveis produzidas pelo tokenizador."""
        return [self.token_str(tid) for tid in self.encode(text)]

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ordered_merges = [
            [a, b, new_id]
            for (a, b), new_id in sorted(self.merges.items(), key=lambda kv: kv[1])
        ]
        payload = {
            "type": "bpe",
            "pattern": self.pattern,
            "special_tokens": self._special_tokens,
            "merges": ordered_merges,
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> BPETokenizer:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("type") != "bpe":
            raise ValueError(f"Arquivo {path} não é um BPETokenizer válido.")
        merges = {(int(a), int(b)): int(new_id) for a, b, new_id in payload["merges"]}
        special_tokens = {k: int(v) for k, v in payload["special_tokens"].items()}
        return cls(merges=merges, special_tokens=special_tokens, pattern=payload["pattern"])
