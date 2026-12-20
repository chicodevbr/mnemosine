"""Baixa um corpus inicial em português (Machado de Assis, domínio público).

Fonte: Project Gutenberg (UTF-8 plain text), removendo cabeçalhos e rodapés padrão.

Uso:
    uv run python scripts/download_pt_corpus.py
"""

from __future__ import annotations

import argparse
import re
import ssl
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

BOOKS: list[tuple[str, int]] = [
    ("Dom Casmurro", 55752),
    ("Memórias Póstumas de Brás Cubas", 54829),
    ("Quincas Borba", 55682),
]

START_RE = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I)
END_RE = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I)


def strip_gutenberg_boilerplate(text: str) -> str:
    """Remove licença/cabeçalho e rodapé do Project Gutenberg e normaliza quebras de linha."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    start_match = START_RE.search(text)
    if start_match:
        text = text[start_match.end() :]
    end_match = END_RE.search(text)
    if end_match:
        text = text[: end_match.start()]
    # Compacta sequências excessivas de linhas em branco
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def download_book(book_id: int) -> str:
    url = f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"
    req = urllib.request.Request(url, headers={"User-Agent": "mnemosine-llm-study/0.1"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8-sig")
    except urllib.error.URLError as err:
        if not isinstance(err.reason, ssl.SSLCertVerificationError):
            raise
        # Em macOS com Python standalone do uv, o OpenSSL embutido não lê o Keychain do sistema;
        # recorremos ao `curl` do SO (mantendo verificação TLS completa via Keychain).
        result = subprocess.run(
            ["curl", "-fsSL", "-A", "mnemosine-llm-study/0.1", url],
            check=True,
            capture_output=True,
        )
        raw = result.stdout.decode("utf-8-sig")
    return strip_gutenberg_boilerplate(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description="Baixa corpus inicial de Machado de Assis (PT-BR)")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/machado_pt.txt"),
        help="Caminho do arquivo de saída combinado.",
    )
    args = parser.parse_args()

    sections: list[str] = []
    for title, book_id in BOOKS:
        print(f"Baixando '{title}' (Gutenberg #{book_id})...")
        cleaned = download_book(book_id)
        print(f"  -> {len(cleaned):,} caracteres")
        sections.append(cleaned)

    combined = "\n\n<|eos|>\n\n".join(sections) + "\n"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(combined, encoding="utf-8")

    size_kb = args.output.stat().st_size / 1024
    print(f"\nCorpus salvo em {args.output} ({size_kb:.1f} KB, {len(combined):,} caracteres).")


if __name__ == "__main__":
    main()
