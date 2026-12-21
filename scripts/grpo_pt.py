"""Executa Cold-Start SFT + GRPO (RLVR estilo DeepSeek-R1) no seu MnemosineLM em PT-BR.

Pipeline:
1. Gera problemas verificáveis de aritmética/lógica em português (treino e avaliação).
2. (Opcional) Roda um Cold-Start SFT rápido para ensinar as tags `<pensamento>` e `<resposta>`.
3. Executa GRPO com recompensas verificáveis (correção exata + formato XML) e compara
   acurácia e amostras de raciocínio ANTES vs DEPOIS do GRPO!

Uso:
    python -u scripts/grpo_pt.py \
        --checkpoint /content/drive/MyDrive/mnemosine_runs/medium-pt-125m/dpo_best.pt \
        --tokenizer /content/drive/MyDrive/mnemosine_runs/medium-pt-125m/tokenizer.json \
        --output-dir /content/drive/MyDrive/mnemosine_runs/medium-pt-125m/grpo \
        --cold-start-examples 200 \
        --grpo-steps 100 \
        --group-size 4 \
        --dtype bfloat16
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import torch

from mnemosine.model import MnemosineLM
from mnemosine.posttrain import (
    GRPOConfig,
    SFTConfig,
    VerifiableTask,
    apply_lora,
    compute_verifiable_reward,
    format_chat_prompt,
    generate_pt_math_tasks,
    lora_parameter_summary,
    make_cold_start_sft_examples,
    run_grpo,
    run_sft,
)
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


@torch.no_grad()
def evaluate_reasoning(
    model: MnemosineLM,
    tokenizer: Tokenizer,
    eval_tasks: list[VerifiableTask],
    device: torch.device,
    max_new_tokens: int = 96,
) -> tuple[float, float, list[tuple[VerifiableTask, str, float]]]:
    model.eval()
    eos_id = tokenizer.special_tokens.get("<|eos|>")
    correct = 0.0
    fmt_ok = 0.0
    samples: list[tuple[VerifiableTask, str, float]] = []

    for task in eval_tasks:
        prompt_ids = tokenizer.encode(format_chat_prompt(task.prompt))
        x = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        out = model.generate(
            input_ids=x,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            eos_token_id=eos_id,
            use_cache=True,
        )
        reply = tokenizer.decode(out[0].tolist()[len(prompt_ids) :], skip_special_tokens=True)
        rew, info = compute_verifiable_reward(reply, expected_answer=task.answer)
        correct += info["correct"]
        fmt_ok += info["format_ok"]
        if len(samples) < 3:
            samples.append((task, reply.strip(), rew))

    n = max(1, len(eval_tasks))
    return correct / n, fmt_ok / n, samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina raciocínio com GRPO no MnemosineLM.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/grpo-pt"))
    parser.add_argument("--difficulty", choices=["easy", "medium", "mixed"], default="easy")
    parser.add_argument("--cold-start-examples", type=int, default=200)
    parser.add_argument("--cold-start-epochs", type=int, default=3)
    parser.add_argument("--grpo-steps", type=int, default=100)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--grpo-epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--use-lora", action="store_true")
    parser.add_argument(
        "--dtype", type=str, default="bfloat16", choices=["float32", "float16", "bfloat16"]
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = get_device(args.device)
    tokenizer = load_any_tokenizer(args.tokenizer)
    model, payload = load_checkpoint(args.checkpoint, device=device)

    print(
        f"Checkpoint carregado: {args.checkpoint} (step={payload['step']} | "
        f"params={model.count_parameters():,})",
        flush=True,
    )

    eval_tasks = generate_pt_math_tasks(24, difficulty=args.difficulty, seed=args.seed + 999)
    train_tasks = generate_pt_math_tasks(
        max(args.grpo_steps, 200), difficulty=args.difficulty, seed=args.seed + 1
    )

    if args.cold_start_examples > 0:
        print(
            f"\n=== Etapa 1: Cold-Start SFT ({args.cold_start_examples} exemplos CoT PT-BR) ===",
            flush=True,
        )
        cold_tasks = generate_pt_math_tasks(
            args.cold_start_examples, difficulty=args.difficulty, seed=args.seed
        )
        cold_sft = make_cold_start_sft_examples(cold_tasks)
        run_sft(
            model=model,
            examples=cold_sft,
            tokenizer=tokenizer,
            config=SFTConfig(
                epochs=args.cold_start_epochs,
                batch_size=4,
                grad_accum_steps=4,
                learning_rate=5e-5,
                device=str(device),
                dtype=args.dtype,
                log_interval=25,
            ),
            verbose=True,
        )

    acc_before, fmt_before, _ = evaluate_reasoning(model, tokenizer, eval_tasks, device)
    print(
        f"\n[Antes do GRPO] Acurácia exata: {acc_before * 100:.1f}% | "
        f"Formato CoT: {fmt_before * 100:.1f}%",
        flush=True,
    )

    ref_model = copy.deepcopy(model)
    if args.use_lora:
        targets = ("q_proj", "k_proj", "v_proj", "o_proj", "w_gate", "w_up", "w_down")
        apply_lora(model, rank=16, alpha=32.0, target_modules=targets)
        stats = lora_parameter_summary(model)
        print(
            f"LoRA GRPO ativo | treináveis={stats['trainable_params']:,} "
            f"({stats['trainable_pct']:.2f}%)",
            flush=True,
        )

    print(f"\n=== Etapa 2: GRPO ({args.grpo_steps} passos, G={args.group_size}) ===", flush=True)
    run_grpo(
        policy_model=model,
        ref_model=ref_model,
        tasks=train_tasks,
        tokenizer=tokenizer,
        config=GRPOConfig(
            num_steps=args.grpo_steps,
            group_size=args.group_size,
            grpo_epochs=args.grpo_epochs,
            learning_rate=args.learning_rate,
            device=str(device),
            dtype=args.dtype,
            checkpoint_dir=str(args.output_dir),
            log_interval=10,
        ),
        verbose=True,
    )

    acc_after, fmt_after, samples_after = evaluate_reasoning(model, tokenizer, eval_tasks, device)
    print(
        f"\n[Depois do GRPO] Acurácia exata: {acc_after * 100:.1f}% "
        f"(antes: {acc_before * 100:.1f}%) | "
        f"Formato CoT: {fmt_after * 100:.1f}% (antes: {fmt_before * 100:.1f}%)",
        flush=True,
    )
    print("\n=== Amostras pós-GRPO (validação inédita) ===", flush=True)
    for task, reply, rew in samples_after:
        short_q = task.prompt.split("Problema: ")[-1]
        print(f"\nProblema: {short_q}\nEsperado: {task.answer} | Reward: {rew:.2f}\n{reply}")


if __name__ == "__main__":
    main()
