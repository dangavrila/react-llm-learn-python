"""
Checkpoint for agent state.

Design pattern: memento (GoF)
It captures an object's internal state so it can be restored later, without
exposing implementation details. Components:
- originator: AgentState (has snapshot() and restore())
- memento: the serialized dict returned by snapshot()
- caretaker: AgentStateStore (manages the collection of mementos)

Use cases in agentic AI:
1. Checkpoint before a risky tool call (rollback on failure)
2. Save state between pipeline stages (resume on a crash)
3. Branch execution: save state, try path A, restore, try path B
4. Long-running agents: periodic checkpoints for crash recovery

.NET equivalent:
- IDistributedCache.SetAsync / GetAsync (Redis, SQL Server)
- ASP.NET Session State with serialization
- Akka.NET persistence snapshots

In production, to be backed by Redis, DynamoDB, or Postgres.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from core.types import AgentState

@dataclass
class Checkpoint:
    """
    Stored snapshot, the memento itself.
    Immutable.
    Contains the serialized state plus metadata for querying and debugging.
    """
    checkpoint_id: str
    agent_id: str
    state_data: dict[str, Any]
    created_at: str
    label: str = ""     #human readable label

@dataclass
class AgentStateStore:
    """
    In-memory state store with checkpoint/restore.
    Design pattern: caretaker + repository
    The store manages checkpoints without knowing what's inside them.
    It just stores and retrieves opaque snapshots - the AgentState class knows how to serialize and reserialize itself.
    """

    _checkpoints: dict[str, Checkpoint] = field(default_factory=dict)
    _agent_index: dict[str, list[str]] = field(
        default_factory=lambda: {}
    )

    async def save(self, state: AgentState, label: str = "") -> str:
        """
        Persists a snapshot, return a checkpoint ID.
        This is the caretaker storing a memento.
        The state.snapshot() call is the Originator creating the memento.
        """
        checkpoint_id = str(uuid4())

        checkpoint = Checkpoint(
            checkpoint_id=checkpoint_id,
            agent_id=state.agent_id,
            state_data=state.snapshot(),
            created_at=datetime.now(timezone.utc).isoformat(),
            label=label,
        )

        self._checkpoints[checkpoint_id] = checkpoint

        if state.agent_id not in self._agent_index:
            self._agent_index[state.agent_id] = []
        self._agent_index[state.agent_id].append(checkpoint_id)

        return checkpoint_id

    async def load(self, checkpoint_id: str) -> AgentState:
        """
        Restores state from a checkpoint.
        This is the Originator creating the memento.
        The AgentState.restore() class method knows how to rebuild from the serialized object.
        """
        checkpoint = self._checkpoints.get(checkpoint_id)
        if not checkpoint:
            raise KeyError(f"Checkpoint {checkpoint_id} not found.")

        return AgentState.restore(checkpoint.state_data)

    async def list_checkpoints(self, agent_id: str) -> list[str]:
        """Lists all checkpoints associated with a given agent."""
        return self._agent_index.get(agent_id, [])

    async def get_checkpoint_info(self, checkpoint_id: str) -> dict[str, Any]:
        """Gets metadata about a checkpoint, without loading the full state."""
        cp = self._checkpoints.get(checkpoint_id)
        if not cp:
            raise KeyError(f"Checkpoint {checkpoint_id} not found.")
        return {
            "checkpoint_id": cp.checkpoint_id,
            "agent_id": cp.agent_id,
            "created_at": cp.created_at,
            "label": cp.label
        }

    async def branch(self, checkpoint_id: str, new_agent_id: str) -> AgentState:
        """
        Branch a checkpoint to a new agent.
        This enables parallel exploration.
        Design pattern: prototype (GoF)
        """
        state = await self.load(checkpoint_id)
        state.agent_id = new_agent_id
        return state