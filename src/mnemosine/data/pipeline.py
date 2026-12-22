"""Pipeline de dados em nível de documento: dedup, filtro, split e packing com EOS.

Diferenças para `prepare_binary_dataset` (que concatena o corpus inteiro e
fatia treino/val por caractere):

- Cada documento é tratado como unidade: deduplicação exata por hash do
  texto normalizado e filtro de qualidade simples antes de tokenizar.
- O split treino/val é feito **por documento** (hash determinístico com
  seed), então nenhum documento vaza metade no treino e metade na validação.
- Cada documento tokenizado termina com `<|eos|>`, marcando a fronteira
  entre documentos dentro das janelas de treino (packing).
- A escrita é em streaming: documentos são processados um a um e os tokens
  gravados direto nos `.bin`, sem carregar o corpus inteiro na RAM.
"""

from __future__ import annotations

import hashlib
import multiprocessing as mp
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from mnemosine.data.dataset import choose_token_dtype
from mnemosine.tokenizer.base import Tokenizer

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_document(text: str) -> str:
    """Normaliza espaços para fins de hash/dedup (não altera o texto gravado)."""
    return _WHITESPACE_RE.sub(" ", text).strip().lower()


def document_hash(text: str) -> str:
    """Hash SHA-256 do documento normalizado, usado em dedup e split."""
    return hashlib.sha256(normalize_document(text).encode("utf-8")).hexdigest()


def passes_quality_filter(
    text: str,
    min_chars: int = 200,
    min_alpha_ratio: float = 0.6,
    max_repeated_line_ratio: float = 0.5,
) -> bool:
    """Filtro de qualidade simples e conservador para texto web em PT-BR.

    Rejeita documentos muito curtos, com poucos caracteres alfabéticos
    (listas de links, boilerplate, tabelas) ou com linhas muito repetidas
    (menus, rodapés, spam de SEO).
    """
    stripped = text.strip()
    if len(stripped) < min_chars:
        return False
    alpha = sum(ch.isalpha() for ch in stripped)
    if alpha / len(stripped) < min_alpha_ratio:
        return False
    lines = [line.strip() for line in stripped.splitlines() if line.strip()]
    if len(lines) >= 4:
        repeated = len(lines) - len(set(lines))
        if repeated / len(lines) > max_repeated_line_ratio:
            return False
    return True


def is_validation_document(doc_hash: str, val_fraction: float, seed: int = 42) -> bool:
    """Decide treino/val pelo hash do documento (determinístico, sem estado).

    O mesmo documento sempre cai no mesmo lado para uma dada seed, e a
    fração esperada de validação é `val_fraction` dos documentos.
    """
    if not (0.0 < val_fraction < 1.0):
        raise ValueError(f"val_fraction ({val_fraction}) deve estar entre 0 e 1.")
    digest = hashlib.sha256(f"{seed}:{doc_hash}".encode()).hexdigest()
    bucket = int(digest[:8], 16) / 0xFFFFFFFF
    return bucket < val_fraction


@dataclass
class PipelineStats:
    """Contadores do pipeline, para registrar a receita de dados do treino."""

    documents_seen: int = 0
    documents_kept: int = 0
    duplicates_dropped: int = 0
    filtered_dropped: int = 0
    train_documents: int = 0
    val_documents: int = 0
    train_tokens: int = 0
    val_tokens: int = 0
    dtype: str = ""
    sources: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, int | str | dict[str, int]]:
        return {
            "documents_seen": self.documents_seen,
            "documents_kept": self.documents_kept,
            "duplicates_dropped": self.duplicates_dropped,
            "filtered_dropped": self.filtered_dropped,
            "train_documents": self.train_documents,
            "val_documents": self.val_documents,
            "train_tokens": self.train_tokens,
            "val_tokens": self.val_tokens,
            "dtype": self.dtype,
            "sources": dict(self.sources),
        }


def iter_unique_quality_documents(
    documents: Iterable[str],
    stats: PipelineStats,
    min_chars: int = 200,
    min_alpha_ratio: float = 0.6,
    seen_hashes: set[str] | None = None,
) -> Iterator[tuple[str, str]]:
    """Gera (texto, hash) dos documentos que passam no filtro e não duplicam."""
    seen = seen_hashes if seen_hashes is not None else set()
    for text in documents:
        stats.documents_seen += 1
        if not passes_quality_filter(
            text, min_chars=min_chars, min_alpha_ratio=min_alpha_ratio
        ):
            stats.filtered_dropped += 1
            continue
        doc_hash = document_hash(text)
        if doc_hash in seen:
            stats.duplicates_dropped += 1
            continue
        seen.add(doc_hash)
        stats.documents_kept += 1
        yield text.strip(), doc_hash


_WORKER_TOKENIZER: Tokenizer | None = None
_WORKER_EOS_ID: int | None = None


def _encode_document(text: str) -> list[int]:
    """Codifica um documento (+ EOS) no processo worker (fork herda o tokenizador)."""
    assert _WORKER_TOKENIZER is not None and _WORKER_EOS_ID is not None
    return [*_WORKER_TOKENIZER.encode(text), _WORKER_EOS_ID]


def _batched(items: Iterator[tuple[str, str]], size: int) -> Iterator[list[tuple[str, str]]]:
    batch: list[tuple[str, str]] = []
    for item in items:
        batch.append(item)
        if len(batch) >= size:
            yield batch
            batch = []
    if batch:
        yield batch


def prepare_document_dataset(
    documents: Iterable[str],
    tokenizer: Tokenizer,
    train_out: str | Path,
    val_out: str | Path,
    val_fraction: float = 0.005,
    seed: int = 42,
    min_chars: int = 200,
    min_alpha_ratio: float = 0.6,
    source_name: str | None = None,
    stats: PipelineStats | None = None,
    seen_hashes: set[str] | None = None,
    n_workers: int = 1,
) -> PipelineStats:
    """Tokeniza documentos com EOS ao final e grava `train.bin`/`val.bin`.

    - `documents`: qualquer iterável de textos (lista, gerador de streaming
      de um dataset, leitor de JSONL...). Processado em streaming.
    - Exige `<|eos|>` nos tokens especiais do tokenizador.
    - `val_fraction` é fração de **documentos** (padrão 0,5%: em corpus
      grande, validação não precisa de 5-10% dos dados).
    - Passe um `stats` existente para acumular várias fontes na mesma
      receita (os arquivos são abertos em append nesse caso).
    - `n_workers > 1` paraleliza a codificação BPE entre processos
      (fork; em plataformas sem fork, cai para sequencial). Dedup, filtro
      e split continuam sequenciais e determinísticos, na mesma ordem.
    """
    eos_id = tokenizer.special_tokens.get("<|eos|>")
    if eos_id is None:
        raise ValueError("Tokenizador sem '<|eos|>': necessário para packing por documento.")

    append = stats is not None
    stats = stats if stats is not None else PipelineStats()
    dtype = choose_token_dtype(tokenizer.vocab_size)
    stats.dtype = str(dtype)

    train_path = Path(train_out)
    val_path = Path(val_out)
    train_path.parent.mkdir(parents=True, exist_ok=True)
    val_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "ab" if append else "wb"

    kept_before = stats.documents_kept
    unique_docs = iter_unique_quality_documents(
        documents,
        stats,
        min_chars=min_chars,
        min_alpha_ratio=min_alpha_ratio,
        seen_hashes=seen_hashes,
    )

    def write_encoded(encoded: Iterable[tuple[str, list[int]]], f_train, f_val) -> None:  # noqa: ANN001
        for doc_hash, raw_ids in encoded:
            ids = np.asarray(raw_ids, dtype=dtype)
            if is_validation_document(doc_hash, val_fraction, seed=seed):
                ids.tofile(f_val)
                stats.val_documents += 1
                stats.val_tokens += int(ids.size)
            else:
                ids.tofile(f_train)
                stats.train_documents += 1
                stats.train_tokens += int(ids.size)

    with train_path.open(mode) as f_train, val_path.open(mode) as f_val:
        if n_workers > 1 and "fork" in mp.get_all_start_methods():
            global _WORKER_TOKENIZER, _WORKER_EOS_ID
            _WORKER_TOKENIZER = tokenizer
            _WORKER_EOS_ID = eos_id
            ctx = mp.get_context("fork")
            with ctx.Pool(processes=n_workers) as pool:
                for batch in _batched(unique_docs, size=256):
                    texts = [text for text, _ in batch]
                    hashes = [doc_hash for _, doc_hash in batch]
                    encoded = pool.imap(_encode_document, texts, chunksize=16)
                    write_encoded(zip(hashes, encoded, strict=True), f_train, f_val)
        else:
            write_encoded(
                ((h, [*tokenizer.encode(t), eos_id]) for t, h in unique_docs),
                f_train,
                f_val,
            )

    if source_name is not None:
        stats.sources[source_name] = stats.sources.get(source_name, 0) + (
            stats.documents_kept - kept_before
        )
    return stats
