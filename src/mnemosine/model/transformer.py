"""Bloco Transformer Pre-Norm e modelo completo MnemosineLM (Decoder-Only)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from mnemosine.model.attention import CausalSelfAttention, KVCache
from mnemosine.model.config import ModelConfig
from mnemosine.model.ffn import SwiGLUFFN
from mnemosine.model.norm import RMSNorm
from mnemosine.model.rope import precompute_rope_cache


@dataclass
class ModelOutput:
    """Saída estruturada do forward do MnemosineLM."""

    logits: torch.Tensor
    loss: torch.Tensor | None = None
    kv_caches: list[KVCache] | None = None


class TransformerBlock(nn.Module):
    """Bloco Transformer Pre-Norm: RMSNorm -> GQA Attention -> RMSNorm -> SwiGLU."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.attn = CausalSelfAttention(config)
        self.ffn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.ffn = SwiGLUFFN(config)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        kv_cache: KVCache | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, KVCache | None]:
        attn_out, new_cache = self.attn(
            self.attn_norm(x),
            cos=cos,
            sin=sin,
            kv_cache=kv_cache,
            use_cache=use_cache,
        )
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, new_cache


def _apply_repetition_penalty(
    logits: torch.Tensor,
    generated_ids: torch.Tensor,
    penalty: float,
    window: int = 64,
) -> torch.Tensor:
    """Penaliza tokens já gerados recentemente (Keskar et al. / CTRL).

    Para cada token já visto na janela:
    - se logit > 0: divide por `penalty` (reduz probabilidade)
    - se logit < 0: multiplica por `penalty` (torna mais negativo)
    """
    if penalty == 1.0:
        return logits

    out = logits.clone()
    recent = generated_ids[:, -window:]
    for row in range(out.shape[0]):
        unique_ids = torch.unique(recent[row])
        scores = out[row, unique_ids]
        penalized = torch.where(scores > 0, scores / penalty, scores * penalty)
        out[row, unique_ids] = penalized
    return out


def _sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
) -> torch.Tensor:
    """Seleciona o próximo token a partir de logits (B, vocab_size)."""
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)

    scaled = logits / temperature

    if top_k is not None and top_k > 0:
        k = min(top_k, scaled.shape[-1])
        kth_vals = torch.topk(scaled, k, dim=-1).values[..., -1:]
        scaled = scaled.masked_fill(scaled < kth_vals, float("-inf"))

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)

        # Remove tokens além da massa acumulada top_p, mantendo sempre ao menos 1 token
        remove_mask = cum_probs > top_p
        remove_mask[..., 1:] = remove_mask[..., :-1].clone()
        remove_mask[..., 0] = False

        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
        probs = F.softmax(sorted_logits, dim=-1)
        sampled_sorted = torch.multinomial(probs, num_samples=1)
        return torch.gather(sorted_indices, dim=-1, index=sampled_sorted)

    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs, num_samples=1)


class MnemosineLM(nn.Module):
    """LLM Decoder-Only moderno (RMSNorm + RoPE + GQA + SwiGLU + KV-Cache)."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.emb_dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layers)])
        self.final_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_weights:
            self.lm_head.weight = self.tok_emb.weight

        # Tabelas RoPE pré-calculadas como buffers (acompanham `.to(device)`, não são treináveis)
        cos, sin = precompute_rope_cache(
            seq_len=config.context_length,
            head_dim=config.head_dim,
            theta=config.rope_theta,
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        """Inicialização estilo GPT-2 / LLaMA com reescala nas projeções residuais."""
        resid_std = 0.02 / math.sqrt(2.0 * self.config.n_layers)

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

        # Projeções que somam diretamente no fluxo residual recebem desvio menor
        for block in self.blocks:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=resid_std)
            nn.init.normal_(block.ffn.w_down.weight, mean=0.0, std=resid_std)

    def count_parameters(self, trainable_only: bool = True) -> int:
        """Conta parâmetros únicos do modelo (respeitando weight tying)."""
        params = (p for p in self.parameters() if (p.requires_grad or not trainable_only))
        return sum(p.numel() for p in params)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        kv_caches: list[KVCache] | None = None,
        use_cache: bool = False,
        ignore_index: int = -100,
    ) -> ModelOutput:
        """Executa forward pass e calcula cross-entropy loss se `targets` for fornecido.

        - `input_ids`: (B, T)
        - `targets`:   (B, T) opcional (suporta `ignore_index=-100` para loss masking no SFT)
        """
        past_len = kv_caches[0][0].shape[2] if kv_caches is not None else 0
        seq_len = input_ids.shape[1]
        if past_len + seq_len > self.config.context_length:
            raise ValueError(
                f"Sequência total ({past_len + seq_len}) excede context_length "
                f"({self.config.context_length})."
            )

        x = self.emb_dropout(self.tok_emb(input_ids))

        new_caches: list[KVCache] | None = [] if use_cache else None
        for idx, block in enumerate(self.blocks):
            layer_cache = kv_caches[idx] if kv_caches is not None else None
            x, updated_cache = block(
                x,
                cos=self.rope_cos,
                sin=self.rope_sin,
                kv_cache=layer_cache,
                use_cache=use_cache,
            )
            if use_cache and new_caches is not None and updated_cache is not None:
                new_caches.append(updated_cache)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss: torch.Tensor | None = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                ignore_index=ignore_index,
            )

        return ModelOutput(logits=logits, loss=loss, kv_caches=new_caches)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float = 1.0,
        eos_token_id: int | None = None,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """Gera tokens autoregressivamente com KV-Cache, top-k, top-p e repetition_penalty."""
        if repetition_penalty < 1.0:
            raise ValueError(f"repetition_penalty ({repetition_penalty}) deve ser >= 1.0.")

        was_training = self.training
        self.eval()

        generated = input_ids
        kv_caches: list[KVCache] | None = None
        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)

        try:
            for _ in range(max_new_tokens):
                if use_cache:
                    cache_len = kv_caches[0][0].shape[2] if kv_caches is not None else 0
                    if kv_caches is None or cache_len >= self.config.context_length:
                        # Prefill inicial ou recorte de janela deslizante ao atingir context_length
                        idx_cond = generated[:, -self.config.context_length :]
                        out = self.forward(idx_cond, kv_caches=None, use_cache=True)
                    else:
                        # Passo incremental: processa apenas o último token gerado
                        out = self.forward(generated[:, -1:], kv_caches=kv_caches, use_cache=True)
                    kv_caches = out.kv_caches
                else:
                    idx_cond = generated[:, -self.config.context_length :]
                    out = self.forward(idx_cond, kv_caches=None, use_cache=False)

                step_logits = _apply_repetition_penalty(
                    out.logits[:, -1, :],
                    generated_ids=generated,
                    penalty=repetition_penalty,
                )
                next_token = _sample_next_token(
                    step_logits,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                )

                if eos_token_id is not None:
                    next_token = torch.where(
                        finished.unsqueeze(-1),
                        torch.full_like(next_token, eos_token_id),
                        next_token,
                    )
                    finished = finished | (next_token.squeeze(-1) == eos_token_id)

                generated = torch.cat((generated, next_token), dim=1)

                if eos_token_id is not None and bool(finished.all()):
                    break
        finally:
            if was_training:
                self.train()

        return generated
