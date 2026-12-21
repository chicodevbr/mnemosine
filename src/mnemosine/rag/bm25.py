"""Buscador Okapi BM25 implementado do zero com normalização para português (PT-BR).

Usa apenas biblioteca padrão Python (`math`, `re`, `unicodedata`) para:
- Normalizar acentos (`Brasília` == `brasilia`) e pontuação;
- Filtrar stopwords comuns do português;
- Dividir documentos longos em chunks sobrepostos;
- Ranquear os trechos mais relevantes por pontuação BM25 (IDF + saturação de TF).
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

PT_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "ao", "aos", "as", "com", "como", "da", "das", "de", "do", "dos",
        "e", "em", "entre", "era", "essa", "esse", "esta", "este", "foi", "ha",
        "mais", "mas", "na", "nas", "no", "nos", "o", "os", "ou", "para", "pela",
        "pelas", "pelo", "pelos", "por", "qual", "quais", "que", "se", "sem",
        "ser", "seu", "sua", "sao", "sobre", "um", "uma", "uns", "umas",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize_pt_tokens(text: str, remove_stopwords: bool = True) -> list[str]:
    """Converte texto PT-BR em lista de termos normalizados (sem acentos, minúsculos)."""
    decomposed = unicodedata.normalize("NFKD", text.lower())
    ascii_text = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    tokens = _TOKEN_RE.findall(ascii_text)
    if remove_stopwords:
        filtered = [t for t in tokens if len(t) > 1 and t not in PT_STOPWORDS]
        return filtered if filtered else tokens
    return tokens


@dataclass(frozen=True)
class DocumentChunk:
    """Fragmento indexável de um documento com metadados para citação."""

    text: str
    source: str
    chunk_id: int


def chunk_text(text: str, max_chars: int = 500, overlap: int = 80) -> list[str]:
    """Divide um texto longo em chunks respeitando parágrafos e preservando sobreposição."""
    if max_chars <= 0:
        raise ValueError("max_chars deve ser > 0.")
    if overlap < 0 or overlap >= max_chars:
        raise ValueError("overlap deve satisfazer 0 <= overlap < max_chars.")

    cleaned = re.sub(r"\n{3,}", "\n\n", text.replace("\r\n", "\n")).strip()
    if not cleaned:
        return []
    if len(cleaned) <= max_chars:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    n = len(cleaned)
    while start < n:
        end = min(start + max_chars, n)
        if end < n:
            # Tenta cortar em fim de parágrafo, frase ou espaço para não quebrar palavras
            for sep in ("\n\n", ". ", "\n", " "):
                cut = cleaned.rfind(sep, start + max_chars // 2, end)
                if cut != -1:
                    end = cut + (1 if sep == ". " else 0)
                    break

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= n:
            break
        start = max(end - overlap, start + 1)

    return chunks


class BM25Retriever:
    """Índice invertido Okapi BM25 para recuperação rápida de trechos em português."""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if not chunks:
            raise ValueError("BM25Retriever precisa de pelo menos 1 chunk.")

        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.num_docs = len(chunks)

        self._doc_term_freqs: list[Counter[str]] = []
        self._doc_lengths: list[int] = []
        self._inverted_index: dict[str, list[int]] = {}
        df: Counter[str] = Counter()

        for doc_idx, chunk in enumerate(chunks):
            terms = normalize_pt_tokens(chunk.text)
            tf = Counter(terms)
            self._doc_term_freqs.append(tf)
            self._doc_lengths.append(len(terms))
            for term in tf:
                df[term] += 1
                self._inverted_index.setdefault(term, []).append(doc_idx)

        self._avgdl = sum(self._doc_lengths) / max(1, self.num_docs)
        # IDF clássico do BM25 (sempre positivo com +1 no log)
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (self.num_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    @classmethod
    def from_texts(
        cls,
        documents: list[tuple[str, str]],
        max_chars: int = 500,
        overlap: int = 80,
    ) -> BM25Retriever:
        """Constrói índice a partir de pares `(source, text)` já aplicando chunking."""
        chunks: list[DocumentChunk] = []
        for source, text in documents:
            for idx, piece in enumerate(chunk_text(text, max_chars=max_chars, overlap=overlap)):
                chunks.append(DocumentChunk(text=piece, source=source, chunk_id=idx))
        return cls(chunks=chunks)

    def search(self, query: str, top_k: int = 3) -> list[tuple[DocumentChunk, float]]:
        """Retorna os `top_k` trechos mais relevantes ordenados por score BM25 decrescente."""
        query_terms = normalize_pt_tokens(query)
        if not query_terms or top_k <= 0:
            return []

        scores: dict[int, float] = {}
        for term in set(query_terms):
            idf = self._idf.get(term)
            if idf is None:
                continue
            for doc_idx in self._inverted_index[term]:
                tf = self._doc_term_freqs[doc_idx][term]
                dl = self._doc_lengths[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / max(1e-6, self._avgdl)))
                scores[doc_idx] = scores.get(doc_idx, 0.0) + idf * (tf * (self.k1 + 1.0) / denom)

        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_k]
        return [(self.chunks[doc_idx], score) for doc_idx, score in ranked]
