"""Demonstração ponta a ponta da Fase 4: LoRA -> SFT -> Merge -> DPO em português.

Se existir um checkpoint pré-treinado em `runs/tiny-pt-cpu/best.pt` e o tokenizador
`runs/tokenizers/bpe_pt_2048.json`, usa-os diretamente; caso contrário cria um modelo
mini para demonstrar o fluxo completo em CPU.

Uso:
    uv run python scripts/demo_posttrain.py
"""

from __future__ import annotations

import copy
from pathlib import Path

import torch

from mnemosine.model import MnemosineLM, ModelConfig
from mnemosine.posttrain import (
    DPOConfig,
    DPOPreference,
    SFTConfig,
    SFTExample,
    apply_lora,
    lora_parameter_summary,
    merge_lora,
    run_dpo,
    run_sft,
)
from mnemosine.tokenizer import BPETokenizer, CharTokenizer, Tokenizer
from mnemosine.train import load_checkpoint
from mnemosine.utils import seed_everything

SFT_SAMPLES_PT = [
    SFTExample(
        prompt="O que é tokenização BPE?",
        response="BPE agrupa pares frequentes de bytes para formar subpalavras compactas.",
    ),
    SFTExample(
        prompt="Para que serve o KV-Cache?",
        response="Guarda chaves e valores de tokens anteriores para acelerar a geração.",
    ),
    SFTExample(
        prompt="O que faz a técnica LoRA?",
        response="Congela o modelo base e treina matrizes pequenas de posto baixo.",
    ),
    SFTExample(
        prompt="Qual a vantagem do DPO?",
        response="Alinha o modelo por pares de preferência sem precisar de um Reward Model.",
    ),
]

DPO_PREFERENCES_PT = [
    DPOPreference(
        prompt="O que é tokenização BPE?",
        chosen="BPE agrupa pares frequentes de bytes para formar subpalavras sem perda.",
        rejected="É algo aleatório que apaga letras do texto.",
    ),
    DPOPreference(
        prompt="Para que serve o KV-Cache?",
        chosen="Reutiliza projeções K e V de tokens passados para evitar recomputação.",
        rejected="Não serve para nada na inferência.",
    ),
    DPOPreference(
        prompt="O que faz a técnica LoRA?",
        chosen="Treina apenas adaptadores de posto baixo e reduz muito o uso de memória.",
        rejected="Retreina todos os bilhões de parâmetros do zero.",
    ),
]


def load_base_model_and_tokenizer() -> tuple[MnemosineLM, Tokenizer]:
    ckpt_path = Path("runs/tiny-pt-cpu/best.pt")
    tok_path = Path("runs/tokenizers/bpe_pt_2048.json")
    if ckpt_path.exists() and tok_path.exists():
        print(f"Carregando checkpoint base: {ckpt_path} + {tok_path}")
        model, _ = load_checkpoint(ckpt_path, device="cpu")
        return model, BPETokenizer.load(tok_path)

    print("Checkpoint base não encontrado; criando modelo mini para demonstração.")
    text = " ".join(ex.prompt + " " + ex.response for ex in SFT_SAMPLES_PT)
    text += " " + " ".join(p.chosen + " " + p.rejected for p in DPO_PREFERENCES_PT)
    tok = CharTokenizer.train(text)
    cfg = ModelConfig(
        vocab_size=tok.vocab_size,
        context_length=128,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_model=64,
        d_ff=128,
    )
    return MnemosineLM(cfg), tok


def main() -> None:
    seed_everything(42)
    model, tokenizer = load_base_model_and_tokenizer()

    print("\n=== 1. Injetando LoRA nas projeções de atenção ===")
    n_layers = apply_lora(model, rank=8, alpha=16.0)
    stats = lora_parameter_summary(model)
    print(
        f"Camadas adaptadas: {n_layers} | "
        f"treináveis={stats['trainable_params']:,} / {stats['total_params']:,} "
        f"({stats['trainable_pct']:.2f}%)"
    )

    print("\n=== 2. SFT (Supervised Fine-Tuning com loss masking) ===")
    run_sft(
        model=model,
        examples=SFT_SAMPLES_PT,
        tokenizer=tokenizer,
        config=SFTConfig(epochs=15, batch_size=2, learning_rate=5e-3),
        verbose=True,
    )

    print("\n=== 3. Fundindo pesos LoRA (merge_lora) ===")
    probe = torch.tensor([tokenizer.encode("Usuário: O que é LoRA?")], dtype=torch.long)
    model.eval()
    with torch.no_grad():
        before_merge = model(probe).logits
    n_merged = merge_lora(model)
    with torch.no_grad():
        after_merge = model(probe).logits
    max_diff = float((before_merge - after_merge).abs().max().item())
    print(f"Camadas fundidas: {n_merged} | erro máximo pós-merge: {max_diff:.2e}")

    print("\n=== 4. Alinhamento por Preferências (DPO + LoRA) ===")
    ref_model = copy.deepcopy(model)
    apply_lora(model, rank=4, alpha=8.0)
    run_dpo(
        policy_model=model,
        ref_model=ref_model,
        preferences=DPO_PREFERENCES_PT,
        tokenizer=tokenizer,
        config=DPOConfig(epochs=12, batch_size=3, beta=0.2, learning_rate=3e-3),
        verbose=True,
    )


if __name__ == "__main__":
    main()
