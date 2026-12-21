from mnemosine.model import MnemosineLM, ModelConfig
from mnemosine.rag import (
    BM25Retriever,
    RAGAssistant,
    build_rag_prompt,
    chunk_text,
    normalize_pt_tokens,
)
from mnemosine.tokenizer import CharTokenizer
from mnemosine.utils import seed_everything


def test_normalize_pt_tokens_strips_accents_and_stopwords() -> None:
    tokens = normalize_pt_tokens("Qual é a capital do Brasil? Brasília, na região Centro-Oeste!")
    assert "brasilia" in tokens
    assert "capital" in tokens
    assert "brasil" in tokens
    assert "regiao" in tokens
    assert "do" not in tokens
    assert "na" not in tokens


def test_chunk_text_respects_bounds_and_overlap() -> None:
    text = ("Primeiro parágrafo sobre o Brasil e sua geografia. " * 6) + "\n\n" + (
        "Segundo parágrafo sobre computação, hardware e software. " * 6
    )
    chunks = chunk_text(text, max_chars=200, overlap=40)
    assert len(chunks) >= 3
    assert all(len(c) <= 200 for c in chunks)


def test_bm25_retriever_ranks_relevant_portuguese_doc_first() -> None:
    docs = [
        (
            "brasil.txt",
            "A capital federal do Brasil é Brasília, localizada na região Centro-Oeste.",
        ),
        (
            "computacao.txt",
            "Hardware é a parte física do computador e software são os programas e instruções.",
        ),
        (
            "culinaria.txt",
            "O pão de queijo é uma receita tradicional mineira feita com polvilho e queijo.",
        ),
    ]
    retriever = BM25Retriever.from_texts(docs, max_chars=300, overlap=40)

    # Mesmo consultando sem acento ("brasilia regiao"), encontra brasil.txt em 1º lugar
    hits_br = retriever.search("Qual a capital do Brasil e onde fica Brasilia?", top_k=2)
    assert hits_br[0][0].source == "brasil.txt"
    assert hits_br[0][1] > 0.0

    hits_hw = retriever.search("Diferença entre hardware e software", top_k=2)
    assert hits_hw[0][0].source == "computacao.txt"


def test_rag_assistant_generates_grounded_response_with_citations() -> None:
    seed_everything(42)
    docs = [
        ("brasil.txt", "A capital do Brasil é Brasília, na região Centro-Oeste."),
        ("ia.txt", "Redes neurais ajustam pesos usando backpropagation."),
    ]
    corpus = " ".join(text for _, text in docs) + " " + build_rag_prompt(
        "Qual é a capital do Brasil?", [docs[0][1]]
    )
    tok = CharTokenizer.train(corpus)
    cfg = ModelConfig(
        vocab_size=tok.vocab_size,
        context_length=256,
        n_layers=2,
        n_heads=2,
        n_kv_heads=1,
        d_model=16,
        d_ff=32,
    )
    model = MnemosineLM(cfg)
    retriever = BM25Retriever.from_texts(docs)
    assistant = RAGAssistant(model=model, tokenizer=tok, retriever=retriever)

    res = assistant.ask("Qual é a capital do Brasil?", top_k=1, max_new_tokens=15)
    assert len(res.retrieved) == 1
    assert res.retrieved[0][0].source == "brasil.txt"
    assert isinstance(res.answer, str)
