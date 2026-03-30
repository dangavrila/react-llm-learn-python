"""
core/types.py — Value Objects for the agentic domain.

Design Pattern: VALUE OBJECT (DDD) / IMMUTABLE DATA CLASS
.NET Equivalent: record struct, readonly record class

"DTOs" of the agent world — immutable, hashable, serializable.
Using frozen dataclasses enforces immutability at the type level.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

# ─── Enums ──────
class Role(str, Enum):
    """Message roles """
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"

class AgentStatus(str, Enum):
    """
    Finite state machine for agent lifecycle.

    Design Pattern: STATE PATTERN (GoF)
    Each status determines which transitions are valid:
      IDLE → THINKING → ACTING → OBSERVING → THINKING (loop)
                                             → DONE (terminal)
      Any state → ERROR (terminal)
    """
    IDLE = "idle"
    THINKING = "thinking"
    ACTING = "acting"
    OBSERVING = "observing"
    DONE = "done"
    ERROR = "error"
    ACTIVE = "active"
    INACTIVE = "inactive"

# ─── Value Objects ───────

@dataclass(frozen=True)
class AgentMessage:
    """A single message in the agent's conversation history.

    frozen=True makes this a proper Value Object — the same
    semantics as C# record types."""
    role: Role
    content: str
    name: str | None = None             # tool name or agent name
    tool_call_id: str | None = None     # correlation ID for tool results
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def as_dict(self) -> dict[str, Any]:
        """Return a dict representation of the message, serialized for the LLM APIs."""
        d: dict[str, Any] = {"role": self.role.value, "content": self.content}
        if self.name:
            d["name"] = self.name
        if self.tool_call_id:
            d["tool_call_id"] = self.tool_call_id
        return d

@dataclass(frozen=True)
class ToolCall:
    """
    Represents the agent's *intent* to invoke a tool.

    Design Pattern: COMMAND (GoF)
    The Command object — captures the invocation parameters.
    The ToolRegistry resolves and executes it.
    """
    id: str = field(default_factory=lambda: str(uuid4()))
    name: str = ""
    arguments: dict[str, Any] = field(default_factory=dict)

@dataclass(frozen=True)
class AgentEvent:
    """
    An immutable event in the agent's execution trace.

    Design Pattern: EVENT SOURCING
    Instead of mutating agent state, we append events.

    event_type values: "thought", "tool_call", "tool_result",
                       "observation", "final_answer", "error"
    """
    id: str = field(default_factory=lambda: str(uuid4()))
    agent_id: str = ""
    event_type: str = ""
    payload: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

@dataclass
class AgentState:
    """
    Mutable aggregate state — the "projection" of the event stream.

    Design Pattern: MEMENTO (GoF)
    The restore() class method rebuilds from a snapshot.

    This is NOT frozen because the orchestrator mutates it during execution.
    But every mutation also emits an event (see EventSourcedLog).
    """

    """Captures a frozen copy for checkpointing."""

    def __init__(self):
        self.metadata = None
        self.scratchpad = None
        self.iteration = None
        self.agent_id = None

    def __init(self, agent_id: str):
        self.agent_id = agent_id
        self.metadata = None
        self.scratchpad = None
        self.iteration = None

    def snapshot(self) -> dict[str, Any]:
        """
        Memento: capture the current state as a serializable dict.
        Used by AgentStateStore for checkpoint/restore.
        """
        agent_id: str = field(default_factory=lambda: str(uuid4()))
        status: AgentStatus = AgentStatus.IDLE
        messages: list[AgentMessage] = field(default_factory=list)
        scratchpad: list[AgentEvent] = field(default_factory=list)
        iteration: int = 0
        max_iterations: int = 10
        metadata: dict[str, Any] = field(default_factory=dict)
        return {
            "agent_id": self.agent_id,
            "status": self.status.value,
            "iteration": self.iteration,
            "msg_count": len(self.messages),
            "scratchpad_length": len(self.scratchpad),
            "metadata": dict(self.metadata)
        }

    def restore(cls, snapshot: dict[str, Any]) -> AgentState:
        """Memento: rebuild state from a previously captured snapshot."""
        state = cls(agent_id=snapshot["agent_id"])
        state.status = AgentStatus(snapshot["status"])
        state.iteration = snapshot["iteration"]
        state.metadata = snapshot.get("metadata", {})
        return state

@dataclass(frozen=True)
class ToolResult:
    """
    The output of a tool invocation.
    """
    tool_call_id: str
    output: str
    success: bool = True
    error: str | None = None