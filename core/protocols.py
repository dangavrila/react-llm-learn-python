"""
core/protocols.py — Protocol-based contracts for the agent system.

Design Pattern: INTERFACE SEGREGATION PRINCIPLE (SOLID)
.NET Equivalent: interfaces.

"""
from __future__ import annotations
from typing import Any, Protocol, runtime_checkable

from core.types import (
    AgentEvent,
    AgentMessage,
    AgentState,
    ToolCall,
    ToolResult,
)

# ─── Agent Contract ───
@runtime_checkable
class Agent(Protocol):
    """
    The fundamental agent interface.

    Design Pattern: STRATEGY (GoF)
    The orchestrator depends on this Protocol, not concrete agent classes.

    .NET equivalent: IAgent with Run and Reset methods.
    """

    @property
    def agent_id(self) -> str: ...

    async def run(self, messages: list[AgentMessage]) -> AgentMessage:
        """
        Execute the agent's core logic.

        For a ReAct agent, this runs the full Observe→Think→Act loop.
        For a pipeline stage, this processes one step and returns."""
        ...

    def reset(self) -> None:
        """Clears internal state for reuse (Object Pool pattern)."""
        ...

# ─── Tool Contract ───
class Tool(Protocol):
    """
    External capability the agent can invoke.

    Design Pattern: COMMAND (GoF) + ADAPTER (GoF)
    Each tool wraps an external API/service behind an interface.
    The agent just calls tool.execute(args).

    .NET equivalent: ICommand<TArgs, TResult>
    """

    @property
    def name(self) -> str: ...

    @property
    def description(self) -> str:
        ...

    @property
    def parameters_schema(self) -> dict[str, Any]:
        """JSON object as the tool's input — sent to the LLM as tool definition."""
        ...

# ─── Memory Contract ───

@runtime_checkable
class Memory(Protocol):
    """
    Conversation memory with retrieval.

    Design Pattern: REPOSITORY
    The memory strategy is swappable: sliding window, summarization,
    vector-backed RAG, or hybrid. The agent doesn't care.

    .NET equivalent: IRepository<AgentMessage> with query capabilities.
    """

    async def add(self, message: AgentMessage) -> None:
        """Appends a message to memory."""
        ...