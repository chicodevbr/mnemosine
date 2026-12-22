from pathlib import Path

import numpy as np

from mnemosine.data import (
    document_hash,
    is_validation_document,
    passes_quality_filter,
    prepare_document_dataset,
)
from mnemosine.tokenizer import BPETokenizer

DOC_A = (
    "Capitu tinha olhos de ressaca, olhos de cigana oblíqua e dissimulada. "
    "Bento Santiago observava o mar calmo da enseada e pensava na vida, "
    "nos anos de seminário e nas promessas feitas à mãe em Itaguaí. " * 3
)
DOC_B = (
    "O Brasil é um país de dimensões continentais, com florestas, rios "
    "imensos e uma cultura formada por muitos povos ao longo dos séculos. "
    "Sua capital, Brasília, foi inaugurada em 1960 no Planalto Central. " * 3
)


def _tokenizer() -> BPETokenizer:
    return BPETokenizer.train(DOC_A + DOC_B, vocab_size=512)


def test_quality_filter_rejects_short_and_boilerplate() -> None:
    assert passes_quality_filter(DOC_A)
    assert not passes_quality_filter("texto curto demais")
    assert not passes_quality_filter("12345 !!! --- " * 40)
    assert not passes_quality_filter("menu principal do site\n" * 30)


def test_document_hash_ignores_case_and_whitespace() -> None:
    assert document_hash("Olá   Mundo\n") == document_hash("olá mundo")


def test_validation_split_is_deterministic() -> None:
    doc_hash = document_hash(DOC_A)
    first = is_validation_document(doc_hash, val_fraction=0.5, seed=42)
    assert first == is_validation_document(doc_hash, val_fraction=0.5, seed=42)


def test_prepare_document_dataset_dedup_filter_and_eos(tmp_path: Path) -> None:
    tok = _tokenizer()
    eos_id = tok.special_tokens["<|eos|>"]
    docs = [DOC_A, DOC_B, DOC_A.upper(), "curto"]  # duplicado normalizado + filtrado
    train_bin = tmp_path / "train.bin"
    val_bin = tmp_path / "val.bin"

    stats = prepare_document_dataset(
        docs, tok, train_bin, val_bin, val_fraction=0.5, seed=42, min_chars=100
    )

    assert stats.documents_seen == 4
    assert stats.documents_kept == 2
    assert stats.duplicates_dropped == 1
    assert stats.filtered_dropped == 1
    assert stats.train_documents + stats.val_documents == 2

    all_ids = np.concatenate(
        [np.fromfile(train_bin, dtype=np.uint16), np.fromfile(val_bin, dtype=np.uint16)]
    )
    # Um <|eos|> ao final de cada documento mantido (packing)
    assert int((all_ids == eos_id).sum()) == 2
    assert stats.train_tokens + stats.val_tokens == int(all_ids.size)


def test_prepare_document_dataset_accumulates_sources(tmp_path: Path) -> None:
    tok = _tokenizer()
    train_bin = tmp_path / "train.bin"
    val_bin = tmp_path / "val.bin"

    stats = prepare_document_dataset(
        [DOC_A], tok, train_bin, val_bin, val_fraction=0.5, min_chars=100,
        source_name="fonte_a",
    )
    stats = prepare_document_dataset(
        [DOC_B], tok, train_bin, val_bin, val_fraction=0.5, min_chars=100,
        source_name="fonte_b", stats=stats,
    )

    assert stats.documents_kept == 2
    assert stats.sources == {"fonte_a": 1, "fonte_b": 1}
    total = np.fromfile(train_bin, dtype=np.uint16).size + np.fromfile(
        val_bin, dtype=np.uint16
    ).size
    assert stats.train_tokens + stats.val_tokens == int(total)


def test_prepare_document_dataset_parallel_matches_sequential(tmp_path: Path) -> None:
    tok = _tokenizer()
    docs = [DOC_A, DOC_B]
    seq_train, seq_val = tmp_path / "seq_train.bin", tmp_path / "seq_val.bin"
    par_train, par_val = tmp_path / "par_train.bin", tmp_path / "par_val.bin"

    prepare_document_dataset(docs, tok, seq_train, seq_val, val_fraction=0.5, min_chars=100)
    stats = prepare_document_dataset(
        docs, tok, par_train, par_val, val_fraction=0.5, min_chars=100, n_workers=2
    )

    assert stats.documents_kept == 2
    assert par_train.read_bytes() == seq_train.read_bytes()
    assert par_val.read_bytes() == seq_val.read_bytes()


def test_prepare_document_dataset_deduplicates_across_sources(tmp_path: Path) -> None:
    tok = _tokenizer()
    train_bin = tmp_path / "train.bin"
    val_bin = tmp_path / "val.bin"
    seen: set[str] = set()

    stats = prepare_document_dataset(
        [DOC_A],
        tok,
        train_bin,
        val_bin,
        val_fraction=0.5,
        min_chars=100,
        source_name="fineweb2",
        seen_hashes=seen,
    )
    # Mesmo DOC_A (em maiúsculas) aparece na segunda fonte e deve ser descartado como duplicado
    stats = prepare_document_dataset(
        [DOC_A.upper(), DOC_B],
        tok,
        train_bin,
        val_bin,
        val_fraction=0.5,
        min_chars=100,
        source_name="wikipedia",
        stats=stats,
        seen_hashes=seen,
    )

    assert stats.documents_kept == 2
    assert stats.duplicates_dropped == 1
    assert stats.sources == {"fineweb2": 1, "wikipedia": 1}
