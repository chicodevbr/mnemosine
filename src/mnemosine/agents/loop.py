"""Loop de execução de agente com Tool Calling (intercepta `</tool>`, executa e injeta `<obs>`)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import torch

from mnemosine.agents.dataset import (
    AGENT_PROTOCOL_ESCALAR,
    AGENT_PROTOCOL_V0,
    _check_protocol,
    build_tool_prompt,
)
from mnemosine.agents.tools import ToolRegistry, parse_tool_call
from mnemosine.model import MnemosineLM
from mnemosine.model.attention import KVCache
from mnemosine.model.transformer import _apply_repetition_penalty, _sample_next_token
from mnemosine.posttrain.sft import format_chat_prompt
from mnemosine.tokenizer.base import Tokenizer

_FINAL_ANSWER_RE = re.compile(r"<resposta>(.*?)</resposta>", flags=re.DOTALL | re.IGNORECASE)
_ESCALATE_RE = re.compile(r"<escalar>(.*?)</escalar>", flags=re.DOTALL | re.IGNORECASE)


def _common_prefix_len(a: list[int], b: list[int]) -> int:
    limit = min(len(a), len(b))
    idx = 0
    while idx < limit and a[idx] == b[idx]:
        idx += 1
    return idx


def _slice_kv_caches(kv_caches: list[KVCache], length: int) -> list[KVCache]:
    return [(k[:, :, :length, :], v[:, :, :length, :]) for k, v in kv_caches]


@dataclass(frozen=True)
class AgentStep:
    """Um ciclo completo: emissão de `<tool>...</tool>` + observação retornada pela ferramenta."""

    generated_before_obs: str
    tool_name: str
    tool_arg: str
    observation: str


@dataclass(frozen=True)
class AgentResult:
    """Resultado completo da execução multi-passo do agente."""

    question: str
    final_answer: str
    steps: list[AgentStep]
    full_trace: str
    # Motivo escrito em <escalar>...</escalar> (protocolo escalar-v1); None = não pediu ajuda
    escalation: str | None = None


def extract_final_answer(trace: str) -> str:
    """Extrai o conteúdo do último `<resposta>...</resposta>` ou o trecho final após `</obs>`."""
    matches = _FINAL_ANSWER_RE.findall(trace)
    if matches:
        return matches[-1].strip()
    if "</obs>" in trace:
        return trace.rsplit("</obs>", 1)[-1].strip()
    return trace.strip()


def extract_escalation(trace: str) -> str | None:
    """Motivo do último `<escalar>...</escalar>` do traço (ou `None`)."""
    matches = _ESCALATE_RE.findall(trace)
    if not matches:
        return None
    motivo = matches[-1].strip()
    return motivo or "sem motivo"


class ToolAgent:
    """Loop de agente estilo ReAct / Function Calling para `MnemosineLM`.

    Em cada turno:
    1. Gera tokens incrementalmente com KV-Cache até encontrar `</tool>` ou `<|eos|>`.
    2. Se encontrou `<tool>nome(arg)</tool>`, executa no `ToolRegistry` e injeta
       `\\n<obs>resultado</obs>\\n` de volta no contexto.
    3. Repete até o modelo concluir com `<resposta>...</resposta><|eos|>` ou atingir `max_steps`.
    """

    def __init__(
        self,
        model: MnemosineLM,
        tokenizer: Tokenizer,
        registry: ToolRegistry,
        device: str | torch.device = "cpu",
        protocol: str = AGENT_PROTOCOL_V0,
    ) -> None:
        _check_protocol(protocol)
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.tokenizer = tokenizer
        self.registry = registry
        # Deve ser o mesmo protocolo do treino (veja `agent_protocol_from_payload`)
        self.protocol = protocol

    @torch.no_grad()
    def _generate_until_stop(
        self,
        prompt_ids: list[int],
        max_new_tokens: int,
        temperature: float,
        top_k: int | None,
        top_p: float | None,
        repetition_penalty: float,
        stop_strings: tuple[str, ...] = ("</tool>", "</resposta>"),
        cache_state: dict[str, Any] | None = None,
    ) -> str:
        """Gera incrementalmente com KV-Cache (reutilizando prefixo entre turnos de ferramenta)."""
        self.model.eval()
        ctx_len = self.model.config.context_length
        eos_id = self.tokenizer.special_tokens.get("<|eos|>")

        cond_ids = prompt_ids[-ctx_len:]
        generated = torch.tensor([cond_ids], dtype=torch.long, device=self.device)
        kv_caches: list[KVCache] | None = None
        cached_ids: list[int] = []
        pending_ids = cond_ids

        # Reaproveita o maior prefixo comum já presente no KV-Cache de turnos anteriores
        if cache_state is not None:
            prev_kv = cache_state.get("kv_caches")
            prev_ids = cache_state.get("ids") or []
            if prev_kv is not None and len(cond_ids) <= ctx_len:
                prefix_len = _common_prefix_len(prev_ids, cond_ids)
                reuse_len = min(prefix_len, len(cond_ids) - 1)
                if reuse_len > 0:
                    kv_caches = _slice_kv_caches(prev_kv, reuse_len)
                    cached_ids = list(cond_ids[:reuse_len])
                    pending_ids = cond_ids[reuse_len:]

        new_ids: list[int] = []

        for step_idx in range(max_new_tokens):
            if step_idx == 0:
                chunk_tensor = torch.tensor([pending_ids], dtype=torch.long, device=self.device)
                out = self.model(chunk_tensor, kv_caches=kv_caches, use_cache=True)
                kv_caches = out.kv_caches
                cached_ids = list(cond_ids)
            else:
                cache_len = kv_caches[0][0].shape[2] if kv_caches is not None else 0
                if kv_caches is None or cache_len >= ctx_len:
                    window = generated[:, -ctx_len:]
                    out = self.model(window, kv_caches=None, use_cache=True)
                    kv_caches = out.kv_caches
                    cached_ids = window[0].tolist()
                else:
                    last_tok = generated[:, -1:]
                    out = self.model(last_tok, kv_caches=kv_caches, use_cache=True)
                    kv_caches = out.kv_caches
                    cached_ids.append(int(last_tok[0, 0].item()))

            logits = _apply_repetition_penalty(
                out.logits[:, -1, :],
                generated_ids=generated,
                penalty=repetition_penalty,
            )
            next_tok = _sample_next_token(
                logits, temperature=temperature, top_k=top_k, top_p=top_p
            )
            tid = int(next_tok.item())
            if eos_id is not None and tid == eos_id:
                break

            new_ids.append(tid)
            generated = torch.cat((generated, next_tok), dim=1)

            decoded = self.tokenizer.decode(new_ids, skip_special_tokens=True)
            for stop in stop_strings:
                idx = decoded.find(stop)
                if idx != -1:
                    if cache_state is not None:
                        cache_state["kv_caches"] = kv_caches
                        cache_state["ids"] = cached_ids
                    return decoded[: idx + len(stop)]

        if cache_state is not None:
            cache_state["kv_caches"] = kv_caches
            cache_state["ids"] = cached_ids
        return self.tokenizer.decode(new_ids, skip_special_tokens=True)

    def run(
        self,
        question: str,
        max_steps: int = 4,
        max_tokens_per_step: int = 80,
        temperature: float = 0.0,
        top_k: int | None = 40,
        top_p: float | None = 0.9,
        repetition_penalty: float = 1.05,
    ) -> AgentResult:
        """Executa o loop multi-passo do agente até obter a resposta final."""
        running_context = format_chat_prompt(
            build_tool_prompt(question, self.registry, self.protocol)
        )
        stop_strings: tuple[str, ...] = ("</tool>", "</resposta>")
        if self.protocol == AGENT_PROTOCOL_ESCALAR:
            stop_strings += ("</escalar>",)
        trace_parts: list[str] = []
        generated_parts: list[str] = []  # só o que o modelo escreveu (sem <obs>)
        steps: list[AgentStep] = []
        cache_state: dict[str, Any] = {"ids": [], "kv_caches": None}

        for _ in range(max_steps):
            prompt_ids = self.tokenizer.encode(running_context)
            chunk = self._generate_until_stop(
                prompt_ids=prompt_ids,
                max_new_tokens=max_tokens_per_step,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                stop_strings=stop_strings,
                cache_state=cache_state,
            )
            trace_parts.append(chunk)
            generated_parts.append(chunk)
            running_context += chunk

            call = parse_tool_call(chunk)
            if call is None:
                break

            tool_name, tool_arg = call
            obs = self.registry.execute(tool_name, tool_arg)
            steps.append(
                AgentStep(
                    generated_before_obs=chunk.strip(),
                    tool_name=tool_name,
                    tool_arg=tool_arg,
                    observation=obs,
                )
            )
            obs_block = f"\n<obs>{obs}</obs>\n"
            trace_parts.append(obs_block)
            running_context += obs_block

        full_trace = "".join(trace_parts).strip()
        escalation: str | None = None
        final_answer = extract_final_answer(full_trace)
        if self.protocol == AGENT_PROTOCOL_ESCALAR:
            # Lê o pedido de ajuda só do texto gerado: um documento ou nota com "<escalar>"
            # dentro de uma <obs> não pode forçar o envio da pergunta para fora.
            escalation = extract_escalation("".join(generated_parts))
            if escalation is not None and not _FINAL_ANSWER_RE.search(full_trace):
                final_answer = ""  # pediu ajuda: não há resposta local para mostrar
        return AgentResult(
            question=question,
            final_answer=final_answer,
            steps=steps,
            full_trace=full_trace,
            escalation=escalation,
        )
