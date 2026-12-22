"""Executa o NOSSO motor GRPO + LoRA do zero sobre um modelo open-weight (ex.: Qwen2.5-1.5B).

Reaproveita 100% da nossa própria implementação de:
- `apply_lora` / `disable_lora` (ref_model com ZERO VRAM extra!)
- `generate_pt_math_tasks` / `compute_verifiable_reward`
- `compute_group_advantages`, `token_logprobs`, `grpo_loss` (PPO clipped + Schulman k3 KL)

Roda liso em GPU T4 gratuita (15 GB VRAM) e mostra a recompensa, o formato XML
`<pensamento>...</pensamento><resposta>N</resposta>` e a acurácia subirem ao vivo!

Uso:
    python -u scripts/grpo_openweight.py \
        --model Qwen/Qwen2.5-1.5B-Instruct \
        --output-dir /content/drive/MyDrive/mnemosine_runs/qwen15b_grpo \
        --steps 60 \
        --group-size 4 \
        --difficulty mixed
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from mnemosine.posttrain import (
    IGNORE_INDEX,
    VerifiableTask,
    apply_lora,
    compute_group_advantages,
    compute_verifiable_reward,
    disable_lora,
    generate_pt_math_tasks,
    grpo_loss,
    lora_parameter_summary,
    token_logprobs,
)
from mnemosine.utils import ExperimentLogger, seed_everything


def _format_hf_prompt(tokenizer: object, task_prompt: str) -> str:
    messages = [
        {
            "role": "system",
            "content": "Você é um especialista em lógica e matemática em português.",
        },
        {"role": "user", "content": task_prompt},
    ]
    return str(
        tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)  # type: ignore[attr-defined]
    )


@torch.no_grad()
def evaluate_hf_reasoning(
    model: torch.nn.Module,
    tokenizer: object,
    tasks: list[VerifiableTask],
    max_new_tokens: int = 160,
) -> tuple[float, float, list[tuple[VerifiableTask, str, float]]]:
    model.eval()
    correct = 0.0
    fmt_ok = 0.0
    samples: list[tuple[VerifiableTask, str, float]] = []

    for task in tasks:
        prompt_str = _format_hf_prompt(tokenizer, task.prompt)
        inputs = tokenizer(prompt_str, return_tensors="pt").to(model.device)  # type: ignore[operator,attr-defined]
        plen = inputs["input_ids"].shape[1]
        out = model.generate(  # type: ignore[operator]
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,  # type: ignore[attr-defined]
        )
        reply = str(tokenizer.decode(out[0][plen:], skip_special_tokens=True)).strip()  # type: ignore[attr-defined]
        rew, info = compute_verifiable_reward(reply, expected_answer=task.answer)
        correct += info["correct"]
        fmt_ok += info["format_ok"]
        if len(samples) < 3:
            samples.append((task, reply, rew))

    n = max(1, len(tasks))
    return correct / n, fmt_ok / n, samples


def main() -> None:
    parser = argparse.ArgumentParser(description="GRPO + LoRA do zero sobre Qwen2.5 em PT-BR.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/qwen_grpo"))
    parser.add_argument("--difficulty", choices=["easy", "medium", "mixed"], default="mixed")
    parser.add_argument("--steps", type=int, default=60)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--grpo-epochs", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=float, default=32.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "Instale `transformers` e `accelerate`: "
            "uv sync --extra hf (ou pip install -e \".[hf]\")"
        ) from exc

    seed_everything(args.seed)
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    dtype = (
        torch.bfloat16
        if use_bf16
        else (torch.float16 if torch.cuda.is_available() else torch.float32)
    )

    print(f"Carregando {args.model} (dtype={dtype})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = int(tokenizer.pad_token_id)

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    # Aplica a NOSSA implementação de LoRA diretamente no Qwen2.5!
    n_lora = apply_lora(
        model,
        rank=args.lora_rank,
        alpha=args.lora_alpha,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
    )
    stats = lora_parameter_summary(model)
    print(
        f"Nosso LoRA aplicado em {n_lora} camadas do Qwen | "
        f"treináveis={stats['trainable_params']:,} / {stats['total_params']:,} "
        f"({stats['trainable_pct']:.2f}%)",
        flush=True,
    )

    eval_tasks = generate_pt_math_tasks(20, difficulty=args.difficulty, seed=args.seed + 999)
    train_tasks = generate_pt_math_tasks(
        max(args.steps, 120), difficulty=args.difficulty, seed=args.seed
    )

    # Avaliação antes do GRPO
    model.config.use_cache = True
    acc_before, fmt_before, _ = evaluate_hf_reasoning(
        model, tokenizer, eval_tasks, args.max_new_tokens
    )
    print(
        f"\n[Antes do GRPO] Acurácia exata: {acc_before * 100:.1f}% | "
        f"Formato CoT estrito: {fmt_before * 100:.1f}%",
        flush=True,
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.learning_rate, weight_decay=0.01)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    logger = ExperimentLogger(args.output_dir / "grpo_metrics.jsonl")
    recent_rewards: list[float] = []

    print(f"\n=== Iniciando GRPO ({args.steps} passos, G={args.group_size}) ===", flush=True)
    for step in range(1, args.steps + 1):
        task = train_tasks[(step - 1) % len(train_tasks)]
        prompt_str = _format_hf_prompt(tokenizer, task.prompt)
        prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        prompt_t = torch.tensor([prompt_ids], dtype=torch.long, device=model.device).repeat(
            args.group_size, 1
        )

        # 1. Rollout em grupo (use_cache=True acelera geração!)
        model.eval()
        model.config.use_cache = True
        with torch.no_grad():
            gen_ids = model.generate(
                input_ids=prompt_t,
                attention_mask=torch.ones_like(prompt_t),
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=args.temperature,
                top_p=0.95,
                pad_token_id=pad_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        eos_id = int(tokenizer.eos_token_id)
        comp_ids_list: list[list[int]] = []
        rewards_list: list[float] = []
        correct_list: list[float] = []
        fmt_list: list[float] = []

        for row in range(args.group_size):
            comp_ids = gen_ids[row].tolist()[len(prompt_ids) :]
            if eos_id in comp_ids:
                comp_ids = comp_ids[: comp_ids.index(eos_id) + 1]
            comp_text = tokenizer.decode(comp_ids, skip_special_tokens=True).strip()
            rew, info = compute_verifiable_reward(comp_text, expected_answer=task.answer)
            comp_ids_list.append(comp_ids)
            rewards_list.append(rew)
            correct_list.append(info["correct"])
            fmt_list.append(info["format_ok"])

        rewards_t = torch.tensor(rewards_list, dtype=torch.float32, device=model.device)
        advantages = compute_group_advantages(rewards_t)
        mean_rew = float(rewards_t.mean().item())
        acc = sum(correct_list) / len(correct_list)
        fmt = sum(fmt_list) / len(fmt_list)
        recent_rewards.append(mean_rew)
        ma15 = sum(recent_rewards[-15:]) / len(recent_rewards[-15:])

        loss_info = {"loss": 0.0, "mean_kl": 0.0, "clip_frac": 0.0}

        # 2. Atualização GRPO (ref_logps calculado via disable_lora -> ZERO VRAM extra!)
        if float(advantages.abs().max().item()) > 0.0 and all(len(c) > 0 for c in comp_ids_list):
            seqs_x: list[list[int]] = []
            seqs_y: list[list[int]] = []
            mask_len = max(0, len(prompt_ids) - 1)
            for comp in comp_ids_list:
                full = prompt_ids + comp
                x_seq = full[:-1]
                y_seq = full[1:]
                for i in range(mask_len):
                    y_seq[i] = IGNORE_INDEX
                seqs_x.append(x_seq)
                seqs_y.append(y_seq)

            max_l = max(len(s) for s in seqs_x)
            x_batch = torch.full((args.group_size, max_l), pad_id, dtype=torch.long)
            y_batch = torch.full((args.group_size, max_l), IGNORE_INDEX, dtype=torch.long)
            for r, (xs, ys) in enumerate(zip(seqs_x, seqs_y, strict=True)):
                x_batch[r, : len(xs)] = torch.tensor(xs, dtype=torch.long)
                y_batch[r, : len(ys)] = torch.tensor(ys, dtype=torch.long)
            x_batch = x_batch.to(model.device)
            y_batch = y_batch.to(model.device)
            resp_mask = (y_batch != IGNORE_INDEX).float()

            model.config.use_cache = False
            with torch.no_grad():
                old_logps = token_logprobs(model, x_batch, y_batch)
                with disable_lora(model):
                    ref_logps = token_logprobs(model, x_batch, y_batch)

            model.train()
            for _ in range(args.grpo_epochs):
                optimizer.zero_grad(set_to_none=True)
                pol_logps = token_logprobs(model, x_batch, y_batch)
                loss, loss_info = grpo_loss(
                    policy_logps=pol_logps,
                    old_logps=old_logps,
                    ref_logps=ref_logps,
                    response_mask=resp_mask,
                    advantages=advantages,
                    clip_eps=args.clip_eps,
                    kl_beta=args.kl_beta,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                optimizer.step()

        logger.log(
            step=step,
            metrics={
                "reward": round(mean_rew, 4),
                "ma15_reward": round(ma15, 4),
                "accuracy": round(acc, 4),
                "format_rate": round(fmt, 4),
                "mean_kl": round(loss_info["mean_kl"], 5),
            },
        )
        if step == 1 or step % 5 == 0 or step == args.steps:
            print(
                f"[GRPO {step:3d}/{args.steps}] reward={mean_rew:.3f} (ma15={ma15:.3f}) | "
                f"acc={acc * 100:5.1f}% | fmt={fmt * 100:5.1f}% | kl={loss_info['mean_kl']:.4f}",
                flush=True,
            )

    # Avaliação final depois do GRPO
    model.config.use_cache = True
    acc_after, fmt_after, samples_after = evaluate_hf_reasoning(
        model, tokenizer, eval_tasks, args.max_new_tokens
    )
    print(
        f"\n[Depois do GRPO] Acurácia exata: {acc_after * 100:.1f}% "
        f"(antes: {acc_before * 100:.1f}%) | "
        f"Formato CoT estrito: {fmt_after * 100:.1f}% (antes: {fmt_before * 100:.1f}%)",
        flush=True,
    )
    print("\n=== Amostras de raciocínio pós-GRPO (validação inédita) ===", flush=True)
    for task, reply, rew in samples_after:
        short_q = task.prompt.split("Problema: ")[-1]
        print(f"\nProblema: {short_q}\nEsperado: {task.answer} | Reward: {rew:.2f}\n{reply}")


if __name__ == "__main__":
    main()
