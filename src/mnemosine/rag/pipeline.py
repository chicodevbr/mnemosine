"""Pipeline RAG (Retrieval-Augmented Generation) ancorado em contexto para o MnemosineLM."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mnemosine.model import MnemosineLM
from mnemosine.posttrain.sft import format_chat_prompt
from mnemosine.rag.bm25 import BM25Retriever, DocumentChunk
from mnemosine.tokenizer.base import Tokenizer


def build_rag_prompt(question: str, contexts: list[str]) -> str:
    """Monta prompt instruindo o modelo a responder com base exclusiva no contexto recuperado."""
    joined = "\n".join(f"- {ctx.strip()}" for ctx in contexts if ctx.strip())
    return (
        "Responda à pergunta em português usando apenas as informações do contexto abaixo.\n\n"
        f"Contexto:\n{joined}\n\n"
        f"Pergunta: {question.strip()}"
    )


@dataclass
class RAGAnswer:
    """Resposta gerada pelo RAG acompanhada das fontes recuperadas."""

    question: str
    answer: str
    retrieved: list[tuple[DocumentChunk, float]]


class RAGAssistant:
    """Conecta `BM25Retriever` ao `MnemosineLM` para respostas factuais com citações."""

    def __init__(
        self,
        model: MnemosineLM,
        tokenizer: Tokenizer,
        retriever: BM25Retriever,
        device: str | torch.device = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.tokenizer = tokenizer
        self.retriever = retriever

    @torch.no_grad()
    def ask(
        self,
        question: str,
        top_k: int = 2,
        max_new_tokens: int = 100,
        temperature: float = 0.3,
        top_k_sampling: int = 30,
        top_p: float = 0.9,
        repetition_penalty: float = 1.15,
    ) -> RAGAnswer:
        """Recupera trechos via BM25, injeta no contexto e gera resposta ancorada."""
        retrieved = self.retriever.search(question, top_k=top_k)
        contexts = [chunk.text for chunk, _ in retrieved]

        if contexts:
            raw_prompt = build_rag_prompt(question=question, contexts=contexts)
        else:
            raw_prompt = question

        formatted = format_chat_prompt(raw_prompt)
        prompt_ids = self.tokenizer.encode(formatted)

        # Garante espaço para a geração dentro da janela context_length
        max_prompt_tokens = max(16, self.model.config.context_length - max_new_tokens)
        if len(prompt_ids) > max_prompt_tokens:
            prompt_ids = prompt_ids[-max_prompt_tokens:]

        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        eos_id = self.tokenizer.special_tokens.get("<|eos|>")

        out_ids = self.model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k_sampling,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            eos_token_id=eos_id,
            use_cache=True,
        )
        reply_ids = out_ids[0].tolist()[len(prompt_ids) :]
        answer = self.tokenizer.decode(reply_ids, skip_special_tokens=True).strip()
        return RAGAnswer(question=question, answer=answer, retrieved=retrieved)
