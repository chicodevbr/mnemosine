"""Ferramentas seguras e protocolo de chamada `<tool>nome(arg)</tool>` para agentes Mnemosine."""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Callable
from dataclasses import dataclass

from mnemosine.rag.bm25 import BM25Retriever

_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

# Captura `<tool>nome(argumento)</tool>` aceitando parênteses aninhados no argumento
_TOOL_CALL_RE = re.compile(
    r"<tool>\s*([a-zA-Z_][a-zA-Z0-9_]*)\((.*)\)\s*</tool>",
    flags=re.DOTALL,
)

# Guardrail de entrada: remove blocos inteiros `<obs>...</obs>`, `<tool>...</tool>`,
# `<resposta>...</resposta>` (incluindo o payload falsificado!) e tags soltas.
_PROTOCOL_BLOCK_RE = re.compile(
    r"<\s*(tool|obs|resposta|escalar)\s*>.*?<\s*/\s*\1\s*>",
    flags=re.IGNORECASE | re.DOTALL,
)
_PROTOCOL_TAG_RE = re.compile(r"</?\s*(?:tool|obs|resposta|escalar)\s*>", flags=re.IGNORECASE)


def sanitize_user_question(question: str) -> str:
    """Remove blocos e tags `<tool>`, `<obs>`, `<resposta>` e `<escalar>` da entrada (guardrail)."""
    cleaned = _PROTOCOL_BLOCK_RE.sub(" ", question)
    cleaned = _PROTOCOL_TAG_RE.sub(" ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(
        node.value, bool
    ):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_ast_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Expoente muito grande.")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ZeroDivisionError("divisão por zero")
        return _BINARY_OPS[type(node.op)](left, right)
    raise ValueError(f"Operação não permitida na calculadora: {type(node).__name__}")


def safe_calc(expression: str) -> str:
    """Avalia expressões aritméticas com segurança via AST (nunca usa `eval()` arbitrário)."""
    cleaned = (
        expression.strip()
        .strip("\"'")
        .replace("×", "*")
        .replace("÷", "/")
        .replace(",", ".")
    )
    if not cleaned or len(cleaned) > 120:
        return "Erro: expressão inválida"
    try:
        tree = ast.parse(cleaned, mode="eval")
        value = _eval_ast_node(tree)
    except ZeroDivisionError:
        return "Erro: divisão por zero"
    except Exception:
        return "Erro: expressão inválida"

    # Contas que estouram o float (ex.: 1e308 * 10) viram inf ou nan; sem esta checagem,
    # o `round()` abaixo levanta OverflowError/ValueError e derruba o loop do agente.
    if not math.isfinite(value):
        return "Erro: resultado fora do intervalo numérico"

    if abs(value - round(value)) < 1e-9:
        return str(int(round(value)))
    return f"{value:.4f}".rstrip("0").rstrip(".")


@dataclass(frozen=True)
class Tool:
    """Definição de uma ferramenta acessível pelo agente."""

    name: str
    description: str
    fn: Callable[[str], str]


class ToolRegistry:
    """Registro central de ferramentas disponíveis para o agente."""

    def __init__(self, tools: list[Tool] | None = None) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    @property
    def names(self) -> list[str]:
        return list(self._tools.keys())

    def describe(self) -> str:
        """Gera descrição compacta das ferramentas para incluir no prompt do sistema."""
        lines = [f"- {t.name}(...): {t.description}" for t in self._tools.values()]
        return "\n".join(lines)

    def execute(self, name: str, argument: str) -> str:
        tool = self._tools.get(name)
        if tool is None:
            return f"Erro: ferramenta desconhecida '{name}'"
        clean_arg = argument.strip()
        if len(clean_arg) >= 2 and clean_arg[0] == clean_arg[-1] and clean_arg[0] in {"'", '"'}:
            clean_arg = clean_arg[1:-1]
        return tool.fn(clean_arg)


def parse_tool_call(text: str) -> tuple[str, str] | None:
    """Extrai `(nome, argumento)` da primeira chamada `<tool>nome(arg)</tool>` em `text`."""
    # Pega apenas até o primeiro fechamento `</tool>` para evitar match guloso entre várias tags
    end_idx = text.find("</tool>")
    if end_idx == -1:
        return None
    snippet = text[: end_idx + len("</tool>")]
    match = _TOOL_CALL_RE.search(snippet)
    if not match:
        return None
    return match.group(1).strip(), match.group(2).strip()


def make_calc_tool() -> Tool:
    return Tool(
        name="calc",
        description="calcula expressões matemáticas exatas, ex.: calc(68 - 5)",
        fn=safe_calc,
    )


def make_bm25_search_tool(
    retriever: BM25Retriever,
    top_k: int = 1,
    min_score: float = 0.0,
) -> Tool:
    """Expõe o nosso `BM25Retriever` como ferramenta `busca(consulta)` para o agente."""

    def _search(query: str) -> str:
        hits = [
            (chunk, score)
            for chunk, score in retriever.search(query, top_k=top_k)
            if score >= min_score
        ]
        if not hits:
            return "Nenhum documento relevante encontrado."
        return " | ".join(f"[{chunk.source}] {chunk.text}" for chunk, _ in hits)

    return Tool(
        name="busca",
        description="consulta documentos locais em português, ex.: busca(capital do Brasil)",
        fn=_search,
    )
