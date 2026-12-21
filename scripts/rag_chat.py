"""Chat com RAG (Okapi BM25 + MnemosineLM) ancorado em documentos em português.

Indexa arquivos `.txt`/`.md` de uma pasta (ou uma base de demonstração PT-BR embutida),
recupera os trechos mais relevantes com BM25 e responde com citações — comparando
opcionalmente a resposta SEM RAG vs COM RAG.

Uso:
    python scripts/rag_chat.py \
        --checkpoint runs/medium-pt-125m/rag_sft_best.pt \
        --tokenizer runs/medium-pt-125m/tokenizer.json \
        --compare-no-rag \
        --prompts "Qual é a capital do Brasil e em que região ela fica?" \
                  "Qual a diferença entre hardware e software?"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from mnemosine.posttrain import format_chat_prompt
from mnemosine.rag import BM25Retriever, RAGAssistant
from mnemosine.tokenizer import BPETokenizer, CharTokenizer, Tokenizer
from mnemosine.train import load_checkpoint
from mnemosine.utils import get_device, seed_everything

BUILTIN_PT_DOCS: list[tuple[str, str]] = [
    (
        "brasil_geografia.txt",
        "O Brasil é o maior país da América do Sul e o quinto maior do mundo em área territorial. "
        "Sua capital federal é Brasília, localizada no Distrito Federal, na região Centro-Oeste "
        "do país. A população brasileira ultrapassa 203 milhões de habitantes, e o idioma oficial "
        "é o português. O país é banhado pelo Oceano Atlântico a leste e abriga a maior parte da "
        "Floresta Amazônica e da bacia do rio Amazonas.",
    ),
    (
        "computacao_basica.txt",
        "Na computação, hardware corresponde à parte física do computador — os componentes "
        "eletrônicos e mecânicos que você pode tocar, como processador (CPU), memória RAM, placa "
        "de vídeo (GPU), disco SSD e teclado. Já software é a parte lógica: o conjunto de "
        "programas, sistemas operacionais e instruções de código que dizem ao hardware o que "
        "fazer.",
    ),
    (
        "inteligencia_artificial.txt",
        "Inteligência Artificial (IA) é o campo da ciência da computação dedicado a criar sistemas "
        "capazes de executar tarefas associadas à inteligência humana, como compreender linguagem, "
        "reconhecer padrões e tomar decisões. Redes neurais artificiais são modelos compostos por "
        "camadas de pesos ajustados via backpropagation e descida de gradiente para aprender "
        "representações diretamente a partir de dados.",
    ),
    (
        "projeto_mnemosine.txt",
        "Mnemosine é um projeto didático de criação e treinamento de Large Language Models (LLMs) "
        "do zero em português. Sua arquitetura Transformer Decoder-Only usa tokenização Byte-Level "
        "BPE, RMSNorm, RoPE, Grouped-Query Attention (GQA), SwiGLU e KV-Cache, além de pipelines "
        "de pré-treinamento, LoRA, SFT, DPO e RAG com Okapi BM25.",
    ),
]


def load_any_tokenizer(path: Path) -> Tokenizer:
    meta = json.loads(path.read_text(encoding="utf-8"))
    tok_type = meta.get("type")
    if tok_type == "bpe":
        return BPETokenizer.load(path)
    if tok_type == "char":
        return CharTokenizer.load(path)
    raise ValueError(f"Tipo de tokenizador desconhecido em {path}: {tok_type!r}")


def load_documents(docs_dir: Path | None) -> list[tuple[str, str]]:
    if docs_dir is None:
        return list(BUILTIN_PT_DOCS)

    docs: list[tuple[str, str]] = []
    if docs_dir.is_file():
        docs.append((docs_dir.name, docs_dir.read_text(encoding="utf-8")))
    else:
        for file_path in sorted(docs_dir.rglob("*")):
            if file_path.is_file() and file_path.suffix.lower() in {".txt", ".md"}:
                docs.append((file_path.name, file_path.read_text(encoding="utf-8")))
    if not docs:
        raise FileNotFoundError(f"Nenhum arquivo .txt/.md encontrado em {docs_dir}.")
    return docs


@torch.no_grad()
def answer_without_rag(
    model: torch.nn.Module,
    tokenizer: Tokenizer,
    question: str,
    device: torch.device,
    max_new_tokens: int,
) -> str:
    formatted = format_chat_prompt(question)
    ids = tokenizer.encode(formatted)
    x = torch.tensor([ids], dtype=torch.long, device=device)
    eos_id = tokenizer.special_tokens.get("<|eos|>")
    out = model.generate(  # type: ignore[operator]
        input_ids=x,
        max_new_tokens=max_new_tokens,
        temperature=0.3,
        top_k=30,
        top_p=0.9,
        repetition_penalty=1.15,
        eos_token_id=eos_id,
        use_cache=True,
    )
    return tokenizer.decode(out[0].tolist()[len(ids) :], skip_special_tokens=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat com RAG (BM25 + MnemosineLM).")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument(
        "--docs",
        type=Path,
        default=None,
        help="Arquivo ou pasta com .txt/.md para indexar (padrão: base PT-BR embutida).",
    )
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=90)
    parser.add_argument("--temperature", type=float, default=0.3)
    parser.add_argument("--compare-no-rag", action="store_true")
    parser.add_argument("--prompts", nargs="*", default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = get_device(args.device)
    tokenizer = load_any_tokenizer(args.tokenizer)
    model, payload = load_checkpoint(args.checkpoint, device=device)

    docs = load_documents(args.docs)
    retriever = BM25Retriever.from_texts(docs, max_chars=450, overlap=60)
    assistant = RAGAssistant(model=model, tokenizer=tokenizer, retriever=retriever, device=device)
    print(
        f"Mnemosine RAG pronto ({args.checkpoint.name} | step={payload['step']} | "
        f"chunks indexados={retriever.num_docs} | device={device})"
    )

    def handle_question(q: str) -> None:
        if args.compare_no_rag:
            seed_everything(args.seed)
            plain = answer_without_rag(model, tokenizer, q, device, args.max_new_tokens)
            print(f"\nPergunta   : {q}")
            print(f"[SEM RAG]  : {plain}")
        else:
            print(f"\nPergunta   : {q}")

        seed_everything(args.seed)
        res = assistant.ask(
            q,
            top_k=args.top_k,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
        )
        print(f"[COM RAG]  : {res.answer}")
        sources = ", ".join(f"{c.source} (score={s:.2f})" for c, s in res.retrieved)
        print(f"[Fontes]   : {sources}")

    if args.prompts:
        for q in args.prompts:
            handle_question(q)
        return

    print("Digite sua pergunta em português (ou 'sair' para encerrar).")
    while True:
        try:
            q = input("\nPergunta: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"sair", "exit", "quit"}:
            break
        handle_question(q)


if __name__ == "__main__":
    main()
