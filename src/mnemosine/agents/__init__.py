"""Agentes e Tool Calling do zero (`calc` seguro via AST, `busca` BM25 e loop ReAct)."""

from mnemosine.agents.coding_agent import (
    CodingToolEvent,
    CodingTurnResult,
    GeminiCodingAgent,
    HybridCodingCLI,
    is_workspace_task,
)
from mnemosine.agents.dataset import (
    ToolTrajectory,
    build_tool_prompt,
    encode_masked_segments,
    generate_abstention_tool_trajectories,
    generate_math_tool_trajectories,
    generate_search_tool_trajectories,
)
from mnemosine.agents.loop import AgentResult, AgentStep, ToolAgent, extract_final_answer
from mnemosine.agents.router import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_QWEN_MODEL,
    VALID_MODES,
    FlywheelLogger,
    GeminiAPIProvider,
    HybridRouter,
    MnemosineLocalProvider,
    QwenLocalProvider,
    RouteResult,
    mnemosine_abstained,
    should_pre_escalate,
)
from mnemosine.agents.tools import (
    Tool,
    ToolRegistry,
    make_bm25_search_tool,
    make_calc_tool,
    parse_tool_call,
    safe_calc,
    sanitize_user_question,
)
from mnemosine.agents.workspace_tools import (
    MUTATING_TOOLS,
    ToolActionPreview,
    WorkspaceToolbox,
)

__all__ = [
    "Tool",
    "ToolRegistry",
    "safe_calc",
    "sanitize_user_question",
    "parse_tool_call",
    "make_calc_tool",
    "make_bm25_search_tool",
    "ToolTrajectory",
    "build_tool_prompt",
    "encode_masked_segments",
    "generate_math_tool_trajectories",
    "generate_search_tool_trajectories",
    "generate_abstention_tool_trajectories",
    "AgentStep",
    "AgentResult",
    "ToolAgent",
    "extract_final_answer",
    "DEFAULT_QWEN_MODEL",
    "DEFAULT_GEMINI_MODEL",
    "VALID_MODES",
    "RouteResult",
    "FlywheelLogger",
    "MnemosineLocalProvider",
    "QwenLocalProvider",
    "GeminiAPIProvider",
    "HybridRouter",
    "should_pre_escalate",
    "mnemosine_abstained",
    "MUTATING_TOOLS",
    "ToolActionPreview",
    "WorkspaceToolbox",
    "CodingToolEvent",
    "CodingTurnResult",
    "GeminiCodingAgent",
    "HybridCodingCLI",
    "is_workspace_task",
]
