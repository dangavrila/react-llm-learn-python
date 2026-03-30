"""
Event Sourced log for agent execution traces
Design pattern: event sourcing (Greg Young / CQRS)
Stores the sequence of events that produced it.
In agentic AI, this gives you:
- full audit trail of every thought, tool call and observation
- the ability to replay an agent's reasoning step by step
- fork-and-branch: replay up to event N, then try a different action
- debugging: "why did the agent call that tool?" — check the event before it

.NET equivalent: EventStoreDB / Marten event store

In production, you'd back this with:
- SQLite/Postgres for local dev (this implementation)
- EventStoreDB or Kafka for distributed systems
- Redis Streams for high-throughput, ephemeral traces
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from core.types import AgentEvent, AgentState, AgentStatus

@dataclass
class InMemoryEventLog:
    """
    In-memory event store (log) - for local development and learning purposes.

    The _streams dictionary is a map of {agent_id: event_log}. This is the "stream per aggregate" pattern
    from Event Sourcing: each agent is an aggregate root, and its events form a stream.

    For production, replace this with a persistent store. The protocol contract ensures
    the rest of the system doesn't care.
    """

    _streams: dict[str, list[AgentEvent]] = field(
        default_factory=lambda: defaultdict(list)
    )

    async def append(self, event: AgentEvent) -> None:
        """Append-only write. Events are not to be mutated."""
        self._streams[event.agent_id].append(event)

    async def get_events(
            self,
            agent_id: str,
            event_type: str | None = None) -> list[AgentEvent]:
        """
        Reads events from a stream, optionally filtered.
        This is ReadStreamForwards in EventStoreDB terminology.
        Filtering by event_type is a simple projection — in production
        you'd use read models / subscriptions for this.
        """
        events = self._streams.get(agent_id, [])
        if event_type:
            events = [e for e in events if e.event_type == event_type]
        return events

    async def replay(self, agent_id: str) -> AgentState:
        """
        Rebuilds agent state by the event stream.
        Design pattern: projection in CQRS, the "read model".
        The apply function is a big pattern match on event_type.
        In production, you'd use a proper projection handler with
        registered event handlers (Observer pattern).
        """
        events = await self.get_events(agent_id)
        state = AgentState(agent_id=agent_id)

        for event in events:
            state = self._apply(state, event)

        return state

    @staticmethod
    def _apply(state: AgentState, event: AgentEvent) -> AgentState:
        """
        State transition function — pure, no side effects.

        Pattern: reducer (like Redux)
        Each event type maps to a specific state mutation.
        """
        match event.event_type:
            case "thought":
                state.status = AgentStatus.THINKING
                state.scratchpad.append(event)

            case "tool_call":
                state.status = AgentStatus.ACTING
                state.scratchpad.append(event)

            case "tool_result":
                state.status = AgentStatus.OBSERVING
                state.scratchpad.append(event)
                state.iteration += 1

            case "final_answer":
                state.status = AgentStatus.DONE
                state.scratchpad.append(event)

            case "error":
                state.status = AgentStatus.ERROR
                state.metadata["last_error"] = event.payload.get("error", "")
                state.scratchpad.append(event)

        return state

    async def print_trace(self, agent_id: str) -> str:
        """
        Pretty-print the execution trace — useful for learning.
        Shows the full Observe → Think → Act → Observe loop.
        """
        events = await self.get_events(agent_id)
        lines = [f"=== Trace for agent {agent_id} ({len(events)} events) ==="]

        for i, event in enumerate(events):
            prefix = f"[{i:03d}] {event.event_type:14s}"
            payload_preview = str(event.payload)[:80]
            lines.append(f"{prefix} | {payload_preview}")

        return "\n".join(lines)

    async def fork_at(self, agent_id: str, event_index: int) -> str:
        """
        Fork the event stream at a given point — create a new stream
        with events up to (but not including) event_index.

        This enables "what if" debugging: replay to a decision point,
        then try a different tool call or reasoning path.

        Returns the new agent_id for the forked stream.
        """
        events = await self.get_events(agent_id)
        forked_id = f"{agent_id}__fork_at_{event_index}"

        for event in events[:event_index]:
            forked_event = AgentEvent(
                agent_id=forked_id,
                event_type=event.event_type,
                payload=event.payload,
                timestamp=event.timestamp,
            )
            await self.append(forked_event)

        return forked_id