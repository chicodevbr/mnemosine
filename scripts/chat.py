"""Chat interativo (ou em lote) em português com um checkpoint SFT do MnemosineLM.

Uso interativo (terminal):
    uv run python scripts/chat.py \
        --checkpoint runs/sft-pt/sft_best.pt \
        --tokenizer runs/tokenizers/bpe_pt_16384.json

Uso em lote (Google Colab):
    python scripts/chat.py \
        --checkpoint /content/drive/MyDrive/mnemosine_runs/small-pt-wikipedia/sft_best.pt \
        --tokenizer runs/tokenizers/bpe_pt_16384.json \
        --prompts "O que é inteligência artificial?" "Explique o que é Python."
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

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


def answer_prompt(
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
    top_p: float,
    repetition_penalty: float,
) -> str:
    formatted = format_chat_prompt(prompt)
    prompt_ids = tokenizer.encode(formatted)
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    eos_id = tokenizer.special_tokens.get("<|eos|>")

    out_ids = model.generate(  # type: ignore[operator]
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        eos_token_id=eos_id,
        use_cache=True,
    )
    reply_ids = out_ids[0].tolist()[len(prompt_ids) :]
    return tokenizer.decode(reply_ids, skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Conversa em português com o MnemosineLM (SFT).")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--prompts", nargs="*", default=None, help="Lista de perguntas (sem loop).")
    parser.add_argument("--max-new-tokens", type=int, default=140)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--repetition-penalty", type=float, default=1.15)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = get_device(args.device)
    tokenizer = load_any_tokenizer(args.tokenizer)
    model, payload = load_checkpoint(args.checkpoint, device=device)
    print(
        f"Mnemosine Chat pronto ({args.checkpoint.name} | step={payload['step']} | device={device})"
    )

    if args.prompts:
        for prompt in args.prompts:
            reply = answer_prompt(
                model=model,
                tokenizer=tokenizer,
                prompt=prompt,
                device=device,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
            )
            print(f"\nUsuário: {prompt}\nAssistente: {reply}")
        return

    print("Digite sua pergunta em português (ou 'sair' para encerrar).\n")
    while True:
        try:
            user_msg = input("Usuário: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nEncerrando chat.")
            break
        if not user_msg or user_msg.lower() in {"sair", "exit", "quit"}:
            break
        reply = answer_prompt(
            model=model,
            tokenizer=tokenizer,
            prompt=user_msg,
            device=device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
        )
        print(f"Assistente: {reply}\n")


if __name__ == "__main__":
    main()
