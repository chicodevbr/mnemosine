"""Compara checkpoints do Mnemosine na suíte fixa de prompts PT-BR.

Mesmos prompts, mesma decodificação, mesma seed para todos os modelos —
a diferença no relatório é o modelo, não o sorteio.

Uso (base 123M vs base 332M, modo continuação):
    python scripts/compare_checkpoints.py \
        --model 123M-base=$MEDIUM_DIR/best.pt:$MEDIUM_DIR/tokenizer.json \
        --model 332M-base=$RUNS_DIR/best.pt \
        --tokenizer $RUNS_DIR/tokenizer.json \
        --mode base \
        --output-dir /content/drive/MyDrive/mnemosine_runs/large-pt-350m-6.65b/eval

Uso (SFT, modo chat): troque os checkpoints por sft_best.pt e use --mode chat.

Cada corrida treina o próprio BPE: modelos de corridas diferentes precisam do
próprio tokenizador, informado por modelo (``rotulo=checkpoint.pt:tokenizer.json``).
O ``--tokenizer`` vale só para quem não informar o seu. Os dois têm 16.384 tokens,
então um tokenizador trocado não dá erro: dá texto sem sentido.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from mnemosine.eval.suite import (
    filter_prompts,
    load_eval_prompts,
    render_markdown_report,
    summarize_results,
    text_metrics,
)
from mnemosine.posttrain import format_chat_prompt
from mnemosine.tokenizer import BPETokenizer, CharTokenizer, Tokenizer
from mnemosine.train import load_checkpoint
from mnemosine.utils import get_device, seed_everything


def load_any_tokenizer(path: Path) -> Tokenizer:
    meta = json.loads(path.read_text(encoding="utf-8"))
    tok_type = meta.get("type")
    if tok_type == "bpe":
        return BPETokenizer.load(path)
    if tok_type == "char":
        return CharTokenizer.load(path)
    raise ValueError(f"Tipo de tokenizador desconhecido em {path}: {tok_type!r}")


def parse_model_spec(spec: str, default_tokenizer: Path | None) -> tuple[str, Path, Path]:
    """'rotulo=ckpt.pt' ou 'rotulo=ckpt.pt:tokenizer.json'."""
    if "=" not in spec:
        raise ValueError(f"--model espera rotulo=checkpoint[:tokenizer], recebi: {spec!r}")
    label, rest = spec.split("=", 1)
    label = label.strip()
    if ":" in rest:
        ckpt_str, tok_str = rest.rsplit(":", 1)
        # Evita confundir 'C:' de caminho Windows com separador de tokenizador.
        if len(ckpt_str) > 1:
            return label, Path(ckpt_str), Path(tok_str)
    if default_tokenizer is None:
        raise ValueError(
            f"Modelo {label!r} sem tokenizador: use --tokenizer ou rotulo=ckpt:tokenizer"
        )
    return label, Path(rest), default_tokenizer


def generate_one(
    model: Any,
    tokenizer: Tokenizer,
    prompt: str,
    *,
    mode: str,
    max_new_tokens: int,
    temperature: float,
    seed: int,
    device: torch.device,
) -> tuple[str, int, bool]:
    """Gera uma continuação/resposta; devolve (texto, tokens gerados, parou em EOS)."""
    seed_everything(seed)
    formatted = format_chat_prompt(prompt) if mode == "chat" else prompt
    prompt_ids = tokenizer.encode(formatted)
    if not prompt_ids:
        raise ValueError("Prompt produziu sequência vazia de tokens")
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    eos_id = tokenizer.special_tokens.get("<|eos|>")
    out_ids = model.generate(
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=40 if temperature > 0 else None,
        top_p=0.9 if temperature > 0 else None,
        repetition_penalty=1.15,
        eos_token_id=eos_id,
        use_cache=True,
    )
    reply_ids = out_ids[0].tolist()[input_ids.shape[1] :]
    stopped_eos = bool(reply_ids and eos_id is not None and reply_ids[-1] == eos_id)
    text = tokenizer.decode(reply_ids, skip_special_tokens=True).strip()
    # No modo chat, corta qualquer turno inventado depois da resposta.
    if mode == "chat":
        text = text.split("\nUsuário:")[0].strip()
    return text, len(reply_ids), stopped_eos


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compara checkpoints na suíte fixa de prompts PT-BR."
    )
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        help="rotulo=checkpoint.pt[:tokenizer.json] (repita para cada modelo)",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=None,
        help="Tokenizador padrão para modelos sem tokenizador próprio.",
    )
    parser.add_argument("--prompts", type=Path, default=Path("eval/prompts_pt.jsonl"))
    parser.add_argument("--mode", choices=["base", "chat", "all"], default="all")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument(
        "--decoding",
        choices=["greedy", "sample", "both"],
        default="greedy",
        help="greedy = determinístico (recomendado p/ comparar); sample = temp 0.7.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/eval-compare"))
    args = parser.parse_args()

    device = get_device(args.device)
    prompts = filter_prompts(load_eval_prompts(args.prompts), args.mode)
    if not prompts:
        raise SystemExit(f"Nenhum prompt da suíte para o modo {args.mode!r}")
    decodings: list[tuple[str, float]] = []
    if args.decoding in ("greedy", "both"):
        decodings.append(("greedy", 0.0))
    if args.decoding in ("sample", "both"):
        decodings.append(("sample-t0.7", 0.7))

    specs = [parse_model_spec(spec, args.tokenizer) for spec in args.model]
    # Checkpoints de pastas (corridas) diferentes com o mesmo tokenizador quase
    # sempre é engano: cada corrida treina o próprio BPE com o mesmo tamanho.
    by_tokenizer: dict[Path, set[Path]] = {}
    for _, ckpt_path, tok_path in specs:
        by_tokenizer.setdefault(tok_path, set()).add(ckpt_path.parent)
    for tok_path, run_dirs in by_tokenizer.items():
        if len(run_dirs) > 1:
            print(
                f"[aviso] {tok_path} está sendo usado por checkpoints de pastas diferentes "
                f"({', '.join(sorted(str(d) for d in run_dirs))}). Se forem corridas "
                "diferentes, passe o tokenizador de cada uma: rotulo=ckpt.pt:tokenizer.json",
                flush=True,
            )

    results: list[dict[str, Any]] = []
    for label, ckpt_path, tok_path in specs:
        tokenizer = load_any_tokenizer(tok_path)
        model, payload = load_checkpoint(ckpt_path, device=device)
        print(
            f"[{label}] {ckpt_path} | step={payload.get('step')} | "
            f"params={model.count_parameters():,} | prompts={len(prompts)}",
            flush=True,
        )
        for prompt in prompts:
            mode = prompt.mode if prompt.mode in ("base", "chat") else (
                args.mode if args.mode in ("base", "chat") else "chat"
            )
            text_prompt = prompt.prompt_for(mode)
            for decoding_name, temperature in decodings:
                started = time.perf_counter()
                generation, n_tokens, stopped_eos = generate_one(
                    model,
                    tokenizer,
                    text_prompt,
                    mode=mode,
                    max_new_tokens=args.max_new_tokens,
                    temperature=temperature,
                    seed=args.seed,
                    device=device,
                )
                elapsed = time.perf_counter() - started
                results.append(
                    {
                        "model": label,
                        "checkpoint": str(ckpt_path),
                        "prompt_id": prompt.id,
                        "category": prompt.category,
                        "mode": mode,
                        "prompt": text_prompt,
                        "reference": prompt.reference,
                        "decoding": decoding_name,
                        "generation": generation,
                        "generated_tokens": n_tokens,
                        "stopped_eos": stopped_eos,
                        "seconds": round(elapsed, 3),
                        "metrics": text_metrics(generation),
                    }
                )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / f"compare_{args.mode}.json"
    md_path = args.output_dir / f"compare_{args.mode}.md"
    json_path.write_text(
        json.dumps(
            {"summary": summarize_results(results), "results": results},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    md_path.write_text(render_markdown_report(results), encoding="utf-8")
    print(f"\nRelatório: {md_path}\nDados:     {json_path}")
    for label, stats in summarize_results(results).items():
        print(
            f"  {label}: distinct-2={stats['mean_distinct_2']} | "
            f"rep-4gram={stats['mean_repeated_4gram_rate']} | "
            f"EOS={stats['eos_stop_rate']}"
        )


if __name__ == "__main__":
    main()
