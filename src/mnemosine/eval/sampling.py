"""Comparação de estratégias de amostragem/decodificação em português."""

from __future__ import annotations

import torch

from mnemosine.model import MnemosineLM
from mnemosine.tokenizer.base import Tokenizer
from mnemosine.utils import seed_everything

DEFAULT_STRATEGIES: dict[str, dict[str, float | int | None]] = {
    "greedy (temp=0.0, rep=1.15)": {
        "temperature": 0.0,
        "top_k": None,
        "top_p": None,
        "repetition_penalty": 1.15,
    },
    "conservador (temp=0.7, top_k=20, rep=1.15)": {
        "temperature": 0.7,
        "top_k": 20,
        "top_p": None,
        "repetition_penalty": 1.15,
    },
    "equilibrado (temp=0.8, top_p=0.9, rep=1.15)": {
        "temperature": 0.8,
        "top_k": 40,
        "top_p": 0.9,
        "repetition_penalty": 1.15,
    },
    "criativo (temp=1.1, top_p=0.95)": {
        "temperature": 1.1,
        "top_k": None,
        "top_p": 0.95,
        "repetition_penalty": 1.0,
    },
}


@torch.no_grad()
def compare_decoding_strategies(
    model: MnemosineLM,
    tokenizer: Tokenizer,
    prompt: str,
    max_new_tokens: int = 50,
    seed: int = 42,
    device: str | torch.device = "cpu",
) -> dict[str, str]:
    """Gera continuações do mesmo prompt usando diferentes estratégias de amostragem."""
    dev = torch.device(device)
    model = model.to(dev)
    prompt_ids = tokenizer.encode(prompt)
    if not prompt_ids:
        raise ValueError("Prompt produziu sequência vazia.")

    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
    eos_id = tokenizer.special_tokens.get("<|eos|>")

    results: dict[str, str] = {}
    for name, kwargs in DEFAULT_STRATEGIES.items():
        seed_everything(seed)
        out_ids = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            temperature=float(kwargs["temperature"] or 0.0),
            top_k=int(kwargs["top_k"]) if kwargs["top_k"] is not None else None,
            top_p=float(kwargs["top_p"]) if kwargs["top_p"] is not None else None,
            repetition_penalty=float(kwargs.get("repetition_penalty") or 1.0),
            eos_token_id=eos_id,
            use_cache=True,
        )
        results[name] = tokenizer.decode(out_ids[0].tolist())
    return results
