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

    Design Pattern: strategy (GoF)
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

    Design Pattern: command & adapter (GoF)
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

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        """Executes the tool with the given arguments."""
        ...

# ─── Memory Contract ───

@runtime_checkable
class Memory(Protocol):
    """
    Conversation memory with retrieval.

    Design Pattern: repository
    The memory strategy is swappable: sliding window, summarization,
    vector-backed RAG, or hybrid. The agent doesn't care.

    .NET equivalent: IRepository<AgentMessage> with query capabilities.
    """

    async def add(self, message: AgentMessage) -> None:
        """Appends a message to memory."""
        ...

# ─── Event Log Contract ───
@runtime_checkable
class EventLog(Protocol):
    """
    Append-only event stream for agent execution traces.

    Design Pattern: event sourcing
    Every agent action (reasoning, tool call, observation) is recorded as
    an immutable event. You can replay the stream to reconstruct state,
    fork at any point, or audit the agent's decision-making.

    .NET equivalent: IEventStore from an ES/CQRS framework.
    """

    async def append(self, event: AgentEvent) -> None:
        """Appends an event to the log (never mutates existing events)."""
        ...

    async def get_events(
        self,
        agent_id: str,
        event_type: str | None = None,
    ) -> list[AgentEvent]:
        """
        Queries events by agent_id, optionally filtered by type.
        Always returns in chronological order.
        """
        ...

    async def replay(self, agent_id: str) -> AgentState:
        """
        Rebuild the agent state by left-folding over the event stream.
        This is the 'projection' in CQRS terminology.
        """
        ...



# ─── State Store Contract ───
@runtime_checkable
class StateStore(Protocol):
    """
    Checkpoint / restore for agent state.

    Design Pattern: memento (GoF)
    Captures snapshots at key points (before tool calls, between pipeline
    stages), so on failure it can restore or branch for parallel execution.

    .NET equivalent: IStateStore with Save/Load, like a distributed cache.
    """

    async def save(self, state: AgentState) -> str:
        """Persists a snapshot, return a checkpoint ID."""
        ...

    async def load(self, checkpoint_id: str) -> AgentState:
        """Restores state from a checkpoint."""
        ...

    async def list_checkpoints(self, agent_id: str) -> list[str]:
        """Lists all checkpoints for an agent (for branching/debugging)."""
        ...