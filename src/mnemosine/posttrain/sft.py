"""SFT (Supervised Fine-Tuning) com template de chat em PT-BR e loss masking.

No pré-treinamento calculamos cross-entropy em todos os tokens.
No SFT, mascaramos (`ignore_index = -100`) os tokens do prompt do usuário e
de padding para que o modelo aprenda a gerar *respostas* sem desperdiçar
capacidade tentando prever as perguntas do usuário.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mnemosine.model import MnemosineLM
from mnemosine.tokenizer.base import Tokenizer
from mnemosine.train.optim import configure_optimizer

IGNORE_INDEX = -100


@dataclass
class SFTExample:
    """Par instrução -> resposta em português."""

    prompt: str
    response: str


@dataclass
class SFTConfig:
    """Hiperparâmetros do ajuste fino supervisionado (SFT)."""

    epochs: int = 5
    batch_size: int = 4
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    device: str = "cpu"


def format_chat_prompt(prompt: str) -> str:
    """Formata a entrada no padrão de diálogo em português."""
    return f"Usuário: {prompt}\nAssistente: "


def encode_sft_example(
    example: SFTExample,
    tokenizer: Tokenizer,
    max_length: int,
) -> tuple[list[int], list[int]]:
    """Codifica um par (prompt, response) em `(input_ids, targets)` com loss masking.

    - Tokens cuja previsão pertence ao prompt recebem `IGNORE_INDEX` (-100).
    - A previsão do 1º token da resposta até `<|eos|>` é mantida na loss.
    """
    prompt_ids = tokenizer.encode(format_chat_prompt(example.prompt))
    response_ids = tokenizer.encode(example.response)

    eos_id = tokenizer.special_tokens.get("<|eos|>")
    if eos_id is not None:
        response_ids = [*response_ids, eos_id]

    full_ids = (prompt_ids + response_ids)[: max_length + 1]
    if len(full_ids) < 2:
        raise ValueError("Exemplo SFT produziu menos de 2 tokens.")

    input_ids = full_ids[:-1]
    targets = full_ids[1:]

    # Posição i prevê full_ids[i + 1]: se i + 1 < len(prompt_ids), ainda é token do prompt
    mask_len = min(max(0, len(prompt_ids) - 1), len(targets))
    for i in range(mask_len):
        targets[i] = IGNORE_INDEX

    return input_ids, targets


def collate_sft_batch(
    encoded_pairs: list[tuple[list[int], list[int]]],
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Alinha sequências de comprimentos diferentes com padding (mascarado com -100 em targets)."""
    max_len = max(len(x) for x, _ in encoded_pairs)
    batch_size = len(encoded_pairs)

    x_batch = torch.full((batch_size, max_len), pad_token_id, dtype=torch.long)
    y_batch = torch.full((batch_size, max_len), IGNORE_INDEX, dtype=torch.long)

    for row, (x, y) in enumerate(encoded_pairs):
        seq_len = len(x)
        x_batch[row, :seq_len] = torch.tensor(x, dtype=torch.long)
        y_batch[row, :seq_len] = torch.tensor(y, dtype=torch.long)

    return x_batch.to(device), y_batch.to(device)


def run_sft(
    model: MnemosineLM,
    examples: list[SFTExample],
    tokenizer: Tokenizer,
    config: SFTConfig,
    verbose: bool = False,
) -> list[float]:
    """Executa SFT (compatível tanto com treino completo quanto com LoRA).

    Retorna a loss média de cada época.
    """
    device = torch.device(config.device)
    model = model.to(device)
    pad_id = tokenizer.special_tokens.get("<|pad|>", 0)

    encoded = [
        encode_sft_example(ex, tokenizer=tokenizer, max_length=model.config.context_length)
        for ex in examples
    ]
    optimizer = configure_optimizer(
        model,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    epoch_losses: list[float] = []
    model.train()

    for epoch in range(1, config.epochs + 1):
        perm = torch.randperm(len(encoded)).tolist()
        running_loss = 0.0
        num_batches = 0

        for start in range(0, len(encoded), config.batch_size):
            batch_pairs = [encoded[i] for i in perm[start : start + config.batch_size]]
            x, y = collate_sft_batch(batch_pairs, pad_token_id=pad_id, device=device)

            optimizer.zero_grad(set_to_none=True)
            out = model(x, targets=y, ignore_index=IGNORE_INDEX)
            assert out.loss is not None
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                config.grad_clip,
            )
            optimizer.step()

            running_loss += float(out.loss.item())
            num_batches += 1

        mean_loss = running_loss / max(1, num_batches)
        epoch_losses.append(mean_loss)
        if verbose:
            print(f"[SFT epoch {epoch:2d}/{config.epochs}] loss={mean_loss:.4f}")

    return epoch_losses
