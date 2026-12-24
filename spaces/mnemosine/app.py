"""Interface web mobile-first (Gradio) do Agente Mnemosine 332M INT8 para Hugging Face Spaces.

Roda 24/7 em CPU gratuita no Hugging Face Spaces (~335 MB em INT8) ou localmente:
    gradio spaces/mnemosine/app.py
"""

from __future__ import annotations

import os
import time
from pathlib import Path

from mnemosine.agents import (
    ToolAgent,
    ToolRegistry,
    make_bm25_search_tool,
    make_calc_tool,
)
from mnemosine.quant import model_memory_bytes
from mnemosine.rag import BM25Retriever
from mnemosine.tokenizer import BPETokenizer
from mnemosine.train import load_checkpoint
from mnemosine.utils import get_device

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.environ.get("MNEMOSINE_CKPT", str(APP_DIR / "tool_agent_int8.pt")))
TOKENIZER_PATH = Path(os.environ.get("MNEMOSINE_TOKENIZER", str(APP_DIR / "tokenizer.json")))

INITIAL_KB_DOCS: list[tuple[str, str]] = [
    (
        "brasil_geografia.txt",
        "A capital do Brasil é Brasília, localizada no Distrito Federal, na região Centro-Oeste. "
        "A população brasileira ultrapassa 203 milhões de habitantes e o idioma oficial é o "
        "português.",
    ),
    (
        "computacao_basica.txt",
        "Hardware é a parte física do computador (CPU, memória RAM, GPU, SSD e teclado). "
        "Software é a parte lógica: os programas, sistemas operacionais e instruções de código.",
    ),
    (
        "projeto_mnemosine.txt",
        "Mnemosine é um projeto didático de criação de LLMs do zero em português usando "
        "Transformer Decoder-Only com Byte-Level BPE, RMSNorm, RoPE, GQA, SwiGLU, KV-Cache, "
        "LoRA, SFT, DPO, GRPO, RAG BM25, Tool Calling e Quantização INT8.",
    ),
    (
        "astronomia.txt",
        "O Sistema Solar possui oito planetas: Mercúrio, Vênus, Terra, Marte, Júpiter, Saturno, "
        "Urano e Netuno. Júpiter é o maior planeta do Sistema Solar e Mercúrio é o mais próximo "
        "do Sol.",
    ),
    (
        "historia_brasil.txt",
        "A independência do Brasil foi proclamada em 7 de setembro de 1822 por Dom Pedro I, às "
        "margens do rio Ipiranga, em São Paulo.",
    ),
    (
        "chinchilla_scaling.txt",
        "A regra de Chinchilla (DeepMind, 2022) indica que o equilíbrio ótimo entre tamanho do "
        "modelo e dados de pré-treinamento é de aproximadamente 20 tokens por parâmetro.",
    ),
    (
        "literatura_brasil.txt",
        "Dom Casmurro é um romance escrito por Machado de Assis e publicado em 1899, no final "
        "do século XIX. A obra narra a história de Bentinho e Capitu.",
    ),
    (
        "quimica_basica.txt",
        "A fórmula química da água é H2O, composta por dois átomos de hidrogênio (H) ligados a "
        "um átomo de oxigênio (O).",
    ),
    (
        "constituicao_brasil.txt",
        "A atual Constituição da República Federativa do Brasil foi promulgada em 5 de outubro "
        "de 1988, ficando conhecida como Constituição Cidadã.",
    ),
]


def build_agent_runtime(
    ckpt_path: Path,
    tok_path: Path,
    extra_docs: list[tuple[str, str]] | None = None,
) -> tuple[ToolAgent, str]:
    """Carrega modelo + tokenizador e cria `ToolAgent` pronto para inferência."""
    device = get_device("auto")
    tokenizer = BPETokenizer.load(tok_path)
    model, payload = load_checkpoint(ckpt_path, device=device)
    docs = list(INITIAL_KB_DOCS) + list(extra_docs or [])
    retriever = BM25Retriever.from_texts(docs, max_chars=400, overlap=50)
    registry = ToolRegistry(
        [make_calc_tool(), make_bm25_search_tool(retriever, top_k=1, min_score=0.5)]
    )
    agent = ToolAgent(model=model, tokenizer=tokenizer, registry=registry, device=device)
    quant = payload.get("quantization") or "fp32"
    ram_mb = model_memory_bytes(model) / (1024**2)
    info = f"{ckpt_path.name} · {quant} · {ram_mb:.0f} MB · {device}"
    return agent, info


def format_agent_reply(
    answer: str,
    full_trace: str,
    num_steps: int,
    elapsed_sec: float,
    show_trace: bool,
) -> str:
    """Formata a resposta para leitura limpa no celular (com traço opcional)."""
    parts = [f"**{answer}**"]
    if show_trace and full_trace:
        parts.append(f"\n```xml\n{full_trace}\n```")
    parts.append(f"\n<sub>⏱️ {elapsed_sec:.1f}s · 🛠️ {num_steps} ferramenta(s)</sub>")
    return "\n".join(parts)


def create_demo():  # noqa: ANN201
    import gradio as gr

    agent, model_info = build_agent_runtime(MODEL_PATH, TOKENIZER_PATH)
    custom_docs: list[tuple[str, str]] = []

    def _rebuild_registry() -> None:
        docs = list(INITIAL_KB_DOCS) + custom_docs
        retriever = BM25Retriever.from_texts(docs, max_chars=400, overlap=50)
        agent.registry = ToolRegistry(
            [make_calc_tool(), make_bm25_search_tool(retriever, top_k=1, min_score=0.5)]
        )

    def respond(message: str, history: list[dict[str, str]], show_trace: bool) -> str:
        text = message.strip()
        if not text:
            return "Digite uma pergunta para começar."
        t0 = time.perf_counter()
        res = agent.run(text, max_steps=3, max_tokens_per_step=90, temperature=0.0)
        elapsed = time.perf_counter() - t0
        return format_agent_reply(
            answer=res.final_answer,
            full_trace=res.full_trace,
            num_steps=len(res.steps),
            elapsed_sec=elapsed,
            show_trace=show_trace,
        )

    def add_memory_note(title: str, content: str) -> str:
        clean_title = (title or "nota_usuario.txt").strip()
        if not clean_title.endswith((".txt", ".md")):
            clean_title += ".txt"
        clean_content = (content or "").strip()
        if len(clean_content) < 10:
            return "Escreva pelo menos 10 caracteres no texto da nota."
        custom_docs.append((clean_title, clean_content))
        _rebuild_registry()
        return f"Nota '{clean_title}' indexada no BM25! Total de notas extras: {len(custom_docs)}."

    with gr.Blocks(title="Mnemosine 332M — Agente PT-BR", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            f"# 🧠 Mnemosine 332M — Agente PT-BR\n"
            f"LLM treinado do zero em **6,66B tokens** em português com **Tool Calling** "
            f"(`calc` AST + `busca` BM25 + abstenção ancorada).\n\n"
            f"`{model_info}`"
        )

        show_trace = gr.Checkbox(value=True, label="Mostrar traço <tool> / <obs>")

        gr.ChatInterface(
            fn=respond,
            type="messages",
            additional_inputs=[show_trace],
            examples=[
                ["Um livro custa 48 reais e está com 25% de desconto. Quanto pago?"],
                [
                    "Ana tem o dobro da idade de Bruno. Bruno tem 14 anos. "
                    "Quantos anos Ana terá daqui a 5 anos?"
                ],
                ["Qual é a capital do Brasil e em que região ela fica?"],
                ["Quem escreveu Dom Casmurro e em que ano foi publicado?"],
                ["Que seleção vai ganhar a Copa do Mundo de 2034?"],
            ],
        )

        with gr.Accordion("📚 Adicionar nota à memória (RAG BM25 instantâneo)", open=False):
            gr.Markdown(
                "Adicione um fato novo abaixo (Camada 1 — 0 GPU) e pergunte ao Mnemosine logo "
                "em seguida!"
            )
            note_title = gr.Textbox(label="Nome da nota", placeholder="ex.: meu_projeto.txt")
            note_body = gr.Textbox(
                label="Conteúdo",
                lines=3,
                placeholder="ex.: A reunião de alinhamento do projeto será quinta-feira às 14h.",
            )
            add_btn = gr.Button("Indexar nota no BM25", variant="secondary")
            add_status = gr.Markdown("")
            add_btn.click(add_memory_note, inputs=[note_title, note_body], outputs=[add_status])

    return demo


if __name__ == "__main__":
    app = create_demo()
    app.launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", "7860")))
