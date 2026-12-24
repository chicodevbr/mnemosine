"""Executa o pré-treinamento do MnemosineLM a partir de um arquivo YAML em configs/.

Uso:
    uv run python scripts/pretrain.py --config configs/tiny_pt_cpu.yaml
    uv run python scripts/pretrain.py --config configs/tiny_pt_cpu.yaml --max-steps 200
"""

from __future__ import annotations

import argparse
from pathlib import Path

from mnemosine.data import TokenMemmapDataset, choose_token_dtype
from mnemosine.model import MnemosineLM, ModelConfig
from mnemosine.train import Pretrainer, TrainConfig
from mnemosine.utils import load_config, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser(description="Pré-treina o MnemosineLM em corpus PT-BR.")
    parser.add_argument("--config", type=Path, default=Path("configs/tiny_pt_cpu.yaml"))
    parser.add_argument("--max-steps", type=int, default=None, help="Sobrescreve train.max_steps.")
    parser.add_argument(
        "--batch-size", type=int, default=None, help="Sobrescreve train.batch_size."
    )
    parser.add_argument(
        "--grad-accum-steps", type=int, default=None, help="Sobrescreve train.grad_accum_steps."
    )
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None, help="Diretório de checkpoints.")
    parser.add_argument(
        "--dtype", type=str, default=None, choices=["float32", "float16", "bfloat16"]
    )
    parser.add_argument(
        "--compile", action="store_true", help="Ativa torch.compile (recomendado em GPU)."
    )
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint para retomar treino.")
    parser.add_argument(
        "--lr-schedule",
        type=str,
        default=None,
        choices=["cosine", "wsd"],
        help="Sobrescreve train.lr_schedule (wsd permite estender o treino depois).",
    )
    parser.add_argument(
        "--decay-fraction",
        type=float,
        default=None,
        help="Fração final dos passos em decaimento no WSD (padrão 0.2).",
    )
    parser.add_argument(
        "--sampling",
        type=str,
        default=None,
        choices=["random", "epoch"],
        help="Sobrescreve train.sampling (epoch = sem reposição, cada token 1x por época).",
    )
    args = parser.parse_args()

    raw_cfg = load_config(args.config)
    model_cfg = ModelConfig.from_experiment_config(raw_cfg)
    train_cfg = TrainConfig.from_experiment_config(raw_cfg)

    if args.max_steps is not None:
        train_cfg.max_steps = args.max_steps
    if args.batch_size is not None:
        train_cfg.batch_size = args.batch_size
    if args.grad_accum_steps is not None:
        train_cfg.grad_accum_steps = args.grad_accum_steps
    if args.eval_interval is not None:
        train_cfg.eval_interval = args.eval_interval
    if args.log_interval is not None:
        train_cfg.log_interval = args.log_interval
    if args.output_dir is not None:
        train_cfg.output_dir = str(args.output_dir)
    if args.dtype is not None:
        train_cfg.dtype = args.dtype
    if args.compile:
        train_cfg.compile_model = True
    if args.lr_schedule is not None:
        train_cfg.lr_schedule = args.lr_schedule
    if args.decay_fraction is not None:
        train_cfg.decay_fraction = args.decay_fraction
    if args.sampling is not None:
        train_cfg.sampling = args.sampling
    train_cfg.__post_init__()

    seed_everything(train_cfg.seed)

    dtype = choose_token_dtype(model_cfg.vocab_size)
    train_ds = TokenMemmapDataset(
        bin_path=raw_cfg["data"]["train_bin"],
        context_length=model_cfg.context_length,
        dtype=dtype,
    )
    val_ds = TokenMemmapDataset(
        bin_path=raw_cfg["data"]["val_bin"],
        context_length=model_cfg.context_length,
        dtype=dtype,
    )

    model = MnemosineLM(model_cfg)
    trainer = Pretrainer(model=model, train_dataset=train_ds, val_dataset=val_ds, config=train_cfg)

    if args.resume is not None:
        trainer.resume(args.resume)
        print(f"Retomando treino a partir de {args.resume} (step={trainer.start_step})")

    print(
        f"Iniciando pré-treinamento | device={trainer.device} | "
        f"params={model.count_parameters():,} | "
        f"train_tokens={train_ds.num_tokens:,} | val_tokens={val_ds.num_tokens:,}"
    )

    summary = trainer.train(verbose=True)
    print(
        f"\nTreino finalizado! best_val_loss={summary['best_val_loss']:.4f} | "
        f"val_ppl={summary['val_ppl']:.2f} | checkpoints em {train_cfg.output_dir}"
    )


if __name__ == "__main__":
    main()
