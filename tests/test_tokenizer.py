import re
from pathlib import Path

import pytest

from mnemosine.tokenizer import DEFAULT_PT_PATTERN, BPETokenizer, CharTokenizer

PT_SAMPLE = (
    "Uma noite destas, vindo da cidade para o Engenho Novo, encontrei no trem da Central "
    "um rapaz aqui do bairro, que eu conheço de vista e de chapéu. "
    "Cumprimentou-me, sentou-se ao pé de mim, falou da lua e dos ministros, "
    "e acabou recitando-me versos. A viagem era curta, e os versos pode ser que não fossem "
    "inteiramente maus. Coração, compreensão, ação, pão, não, então, iluminação! "
    "No ano de 2026 estudamos inteligência artificial em português.\n"
) * 6


def test_char_tokenizer_roundtrip_and_unk(tmp_path: Path) -> None:
    tok = CharTokenizer.train(PT_SAMPLE)
    assert tok.vocab_size > 30
    assert "<|bos|>" in tok.special_tokens
    assert "<|eos|>" in tok.special_tokens

    phrase = "Coração em português!"
    ids = tok.encode(phrase, add_bos=True, add_eos=True)
    assert ids[0] == tok.special_tokens["<|bos|>"]
    assert ids[-1] == tok.special_tokens["<|eos|>"]
    assert tok.decode(ids, skip_special_tokens=True) == phrase

    # Caractere fora do treino cai em <|unk|>
    unk_ids = tok.encode("😀")
    assert unk_ids == [tok.special_tokens["<|unk|>"]]

    # Persistência em disco
    save_path = tmp_path / "char.json"
    tok.save(save_path)
    loaded = CharTokenizer.load(save_path)
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.encode(phrase) == tok.encode(phrase)


def test_pt_pretokenizer_regex_is_lossless() -> None:
    pattern = re.compile(DEFAULT_PT_PATTERN)
    tricky_texts = [
        "Olá, mundo! Acentuação: áàâãéêíóôõúç ÁÀÂÃÉÊÍÓÔÕÚÇ.",
        "   espaços   múltiplos\n\tquebras\r\ne_sublinhados__1234567!",
        "Não-me-toque — 'aspas' e \"duplas\" + emojis 🧠🔥🚀",
        "",
    ]
    for text in tricky_texts:
        assert "".join(pattern.findall(text)) == text


def test_bpe_train_compression_and_lossless_roundtrip(tmp_path: Path) -> None:
    tok = BPETokenizer.train(PT_SAMPLE, vocab_size=340)
    assert tok.vocab_size == 340

    # Deve comprimir o texto em português em relação aos bytes UTF-8 brutos
    encoded = tok.encode(PT_SAMPLE)
    raw_byte_len = len(PT_SAMPLE.encode("utf-8"))
    assert len(encoded) < raw_byte_len
    assert tok.decode(encoded) == PT_SAMPLE

    # Byte-level BPE nunca produz <|unk|> mesmo para palavras novas ou emojis
    unseen = "Inconstitucionalissimamente: café, açaí, pingüim e 🚀 (2026)!"
    assert tok.decode(tok.encode(unseen)) == unseen

    # Persistência JSON
    save_path = tmp_path / "bpe.json"
    tok.save(save_path)
    loaded = BPETokenizer.load(save_path)
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.encode(unseen) == tok.encode(unseen)
    assert loaded.decode(loaded.encode(unseen)) == unseen


def test_bpe_special_tokens_handling() -> None:
    tok = BPETokenizer.train(PT_SAMPLE, vocab_size=300)
    bos = tok.special_tokens["<|bos|>"]
    eos = tok.special_tokens["<|eos|>"]

    text_with_specials = "<|bos|>Olá, Capitu!<|eos|>"
    ids = tok.encode(text_with_specials, allowed_special=True)
    assert ids[0] == bos
    assert ids[-1] == eos
    assert tok.decode(ids) == text_with_specials
    assert tok.decode(ids, skip_special_tokens=True) == "Olá, Capitu!"

    # Quando allowed_special=False, a string literal é tokenizada como texto comum
    literal_ids = tok.encode(text_with_specials, allowed_special=False)
    assert bos not in literal_ids
    assert eos not in literal_ids
    assert tok.decode(literal_ids) == text_with_specials


def test_bpe_rejects_vocab_size_too_small() -> None:
    with pytest.raises(ValueError):
        BPETokenizer.train("olá", vocab_size=200)


def test_train_tokenizer_streaming_slices_handles_large_utf8_files(tmp_path: Path) -> None:
    import importlib.util

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "train_tokenizer.py"
    spec = importlib.util.spec_from_file_location("train_tokenizer_script", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    corpus = tmp_path / "large_pt.txt"
    prefix = "Acentuação inicial: coração, pão, ação.\n" * 40
    middle = "Meio do corpus em português com várias palavras.\n" * 100
    suffix = "Trecho final de validação: inteligência artificial em 2026!\n" * 40
    corpus.write_text(prefix + middle + suffix, encoding="utf-8")

    train_text, val_text = module.load_train_val_slices(
        corpus,
        max_train_chars=300,
        max_val_chars=250,
        stream_threshold_bytes=1024,
    )
    assert len(train_text) == 300
    assert len(val_text) == 250
    assert train_text.startswith("Acentuação inicial:")
    assert val_text.endswith("inteligência artificial em 2026!\n")
