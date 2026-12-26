"""Quantiza um checkpoint do MnemosineLM (fp32 -> INT8 por canal) e compara tamanho/qualidade.

Reduz um checkpoint de ~332M de ~1,33 GB para ~335 MB (~4x menor), pronto para rodar
offline em CPU (ex.: Mac Intel/ARM) ou GPU sem dependências externas.

Uso:
    uv run python scripts/quantize_int8.py \
        --checkpoint runs/332m/tool_agent_best.pt \
        --output runs/332m/tool_agent_int8.pt \
        --tokenizer runs/332m/tokenizer.json \
        --eval-text data/raw/machado_pt.txt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from mnemosine.eval import evaluate_text
from mnemosine.quant import model_memory_bytes, quantize_model_int8, save_int8_checkpoint
from mnemosine.tokenizer import BPETokenizer, CharTokenizer, Tokenizer
from mnemosine.train import load_checkpoint
from mnemosine.utils import get_device


def load_any_tokenizer(path: Path) -> Tokenizer:
    meta = json.loads(path.read_text(encoding="utf-8"))
    tok_type = meta.get("type")
    if tok_type == "bpe":
        return BPETokenizer.load(path)
    if tok_type == "char":
        return CharTokenizer.load(path)
    raise ValueError(f"Tipo de tokenizador desconhecido em {path}: {tok_type!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantiza MnemosineLM para INT8 por canal.")
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="Checkpoint fp32 de entrada."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Destino do checkpoint INT8 (padrão: <nome>_int8.pt na mesma pasta).",
    )
    parser.add_argument(
        "--tokenizer", type=Path, default=None, help="Necessário se usar --eval-text."
    )
    parser.add_argument(
        "--eval-text",
        type=Path,
        default=None,
        help="Arquivo UTF-8 opcional para medir perda de Perplexity/BPB antes vs depois.",
    )
    parser.add_argument("--max-eval-chars", type=int, default=20_000)
    parser.add_argument("--keep-fp32-embeddings", action="store_true")
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    out_path = args.output or args.checkpoint.with_name(f"{args.checkpoint.stem}_int8.pt")
    device = get_device(args.device)

    print(f"Carregando checkpoint fp32: {args.checkpoint} (device={device})...", flush=True)
    model, payload = load_checkpoint(args.checkpoint, device=device)
    fp32_disk_mb = args.checkpoint.stat().st_size / (1024**2)
    fp32_ram_mb = model_memory_bytes(model) / (1024**2)

    tokenizer: Tokenizer | None = None
    eval_slice: str | None = None
    fp32_report = None
    if args.eval_text is not None:
        if args.tokenizer is None:
            raise SystemExit("Informe --tokenizer junto com --eval-text.")
        tokenizer = load_any_tokenizer(args.tokenizer)
        text = args.eval_text.read_text(encoding="utf-8")
        eval_slice = text[-args.max_eval_chars :]
        fp32_report = evaluate_text(model, tokenizer, eval_slice, device=device)

    t0 = time.perf_counter()
    quant_emb = not args.keep_fp32_embeddings
    quantize_model_int8(model, quantize_embeddings=quant_emb)
    elapsed = time.perf_counter() - t0

    int8_ram_mb = model_memory_bytes(model) / (1024**2)
    save_int8_checkpoint(
        out_path,
        model=model,
        step=int(payload.get("step", 0)),
        best_val_loss=payload.get("best_val_loss"),
        quantize_embeddings=quant_emb,
        # Mantém metadados como `agent_protocol` (o app escolhe o prompt por eles)
        extra=payload.get("extra"),
    )
    int8_disk_mb = out_path.stat().st_size / (1024**2)

    print(f"\n=== Quantização INT8 concluída em {elapsed:.2f}s ===")
    print(f"Arquivo salvo   : {out_path}")
    print(
        f"Tamanho em disco: {fp32_disk_mb:.1f} MB -> {int8_disk_mb:.1f} MB "
        f"({fp32_disk_mb / max(int8_disk_mb, 1e-6):.2f}x menor)"
    )
    print(
        f"Memória em RAM  : {fp32_ram_mb:.1f} MB -> {int8_ram_mb:.1f} MB "
        f"({fp32_ram_mb / max(int8_ram_mb, 1e-6):.2f}x menor)"
    )

    if eval_slice is not None and tokenizer is not None and fp32_report is not None:
        int8_report = evaluate_text(model, tokenizer, eval_slice, device=device)
        print("\n=== Impacto na qualidade (mesmo texto) ===")
        print(
            f"FP32 : loss={fp32_report.mean_loss:.4f} | PPL={fp32_report.perplexity:.2f} | "
            f"BPB={fp32_report.bits_per_byte:.4f}"
        )
        print(
            f"INT8 : loss={int8_report.mean_loss:.4f} | PPL={int8_report.perplexity:.2f} | "
            f"BPB={int8_report.bits_per_byte:.4f}"
        )
        delta_ppl = int8_report.perplexity - fp32_report.perplexity
        print(f"Delta: {delta_ppl:+.2f} PPL")


if __name__ == "__main__":
    main()
