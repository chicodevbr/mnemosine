"""Mede a velocidade de cada backend de CPU com o checkpoint real e recomenda o melhor.

O `--cpu-backend auto` escolhe pelo tipo de CPU (AVX2 -> `x86`, sem AVX2 -> `qnnpack`),
mas a escolha não é medida. Num i5 Broadwell com AVX2, o `qnnpack` ficou mais lento que
o `fp32` desempacotado (prefill 5,2 s contra 3,0 s em 200 tokens). Rode este script na
máquina que vai servir o modelo (ex.: o Mac mini) e use o backend que ele recomendar.

Uso:
    uv run python scripts/bench_cpu_backend.py \
        --checkpoint runs/332m/tool_agent_int8.pt \
        --tokenizer runs/332m/tokenizer.json
"""

from __future__ import annotations

import argparse
import gc
import time
from pathlib import Path

import torch

from mnemosine.quant import model_memory_bytes, optimize_for_cpu_inference
from mnemosine.tokenizer import BPETokenizer
from mnemosine.train import load_checkpoint

# Texto em PT só para ter um prompt com tamanho realista de turno do agente
_TEXTO_PROMPT = (
    "Você é um assistente que usa ferramentas. Ferramentas disponíveis: calc(expressão) "
    "para contas exatas e busca(consulta) para procurar nos documentos do usuário. "
    "Pergunta: um livro custa 48 reais e está com 25% de desconto. Quanto pago? "
)


def _prompt_ids(tokenizer_path: Path | None, n_tokens: int, vocab_size: int) -> torch.Tensor:
    if tokenizer_path is not None:
        ids = BPETokenizer.load(tokenizer_path).encode(_TEXTO_PROMPT)
        while len(ids) < n_tokens:
            ids = ids + ids
        return torch.tensor([ids[:n_tokens]], dtype=torch.long)
    gen = torch.Generator().manual_seed(0)
    return torch.randint(0, vocab_size, (1, n_tokens), generator=gen)


def _bench(
    checkpoint: Path,
    backend: str,
    prompt: torch.Tensor,
    new_tokens: int,
) -> dict[str, float | str]:
    model, _ = load_checkpoint(checkpoint, device="cpu")
    t0 = time.perf_counter()
    model, tag = optimize_for_cpu_inference(model, backend=backend)
    convert_s = time.perf_counter() - t0
    ram_mb = model_memory_bytes(model) / (1024**2)

    with torch.no_grad():
        model.generate(prompt[:, :8], max_new_tokens=2, temperature=0.0)  # aquecimento
        t0 = time.perf_counter()
        model(prompt)
        prefill_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        model.generate(prompt, max_new_tokens=new_tokens, temperature=0.0)
        total_s = time.perf_counter() - t0

    decode_s = max(total_s - prefill_s, 1e-6)
    del model
    gc.collect()
    return {
        "backend": backend,
        "tag": tag,
        "convert_s": convert_s,
        "ram_mb": ram_mb,
        "prefill_s": prefill_s,
        "decode_tok_s": new_tokens / decode_s,
        "turn_s": total_s,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compara backends de CPU do Mnemosine.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument(
        "--backends",
        nargs="+",
        default=["x86", "qnnpack", "fp32"],
        help="Backends a comparar (os que não existirem nesta máquina são pulados).",
    )
    parser.add_argument("--prompt-tokens", type=int, default=300)
    parser.add_argument("--new-tokens", type=int, default=48)
    args = parser.parse_args()

    print(f"PyTorch {torch.__version__} | threads={torch.get_num_threads()}")
    probe, _ = load_checkpoint(args.checkpoint, device="cpu")
    prompt = _prompt_ids(args.tokenizer, args.prompt_tokens, probe.config.vocab_size)
    del probe

    results: list[dict[str, float | str]] = []
    for backend in args.backends:
        try:
            res = _bench(args.checkpoint, backend, prompt, args.new_tokens)
        except (RuntimeError, ValueError) as exc:
            print(f"{backend:8s} pulado: {exc}")
            continue
        results.append(res)
        print(
            f"{backend:8s} -> {res['tag']:16s} | RAM {res['ram_mb']:6.0f} MB | "
            f"prefill {args.prompt_tokens} tok {res['prefill_s']:5.2f}s | "
            f"decode {res['decode_tok_s']:5.1f} tok/s | turno {res['turn_s']:5.2f}s",
            flush=True,
        )

    if not results:
        print("Nenhum backend funcionou nesta máquina.")
        return
    best = min(results, key=lambda r: float(r["turn_s"]))
    print(
        f"\nMais rápido aqui: {best['backend']} (turno de {best['turn_s']:.2f}s).\n"
        f"  terminal : --cpu-backend {best['backend']}\n"
        f"  interface: MNEMOSINE_CPU_BACKEND={best['backend']}"
    )


if __name__ == "__main__":
    main()
