""" The ReAct (Reasoning + Acting) agent loop.
Design patterns: iterator, strategy and template method.
The ReAct loop is the foundational control flow in agentic AI. It alternates
between "thinking", reasoning (chain-of-thought), and "acting" (tool invocation) on the current state.

The scratchpad (accumulated context) is essentially an EVENT LOG (Event Sourcing).
It can be replayed it to understand the agent's decision-making.

.NET equivalent:
- Polly retry loop with a Strategy for each retry decision
- a middleware pipeline where each iteration adds context
- the scratchpad is like building up an HttpContext through middleware layers

References:
- original ReAct paper: https://arxiv.org/abs/2210.03629
- Anthropic tool use: https://docs.anthropic.com/en/docs/build-with-claude/tool-use
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol
from uuid import uuid4

from core.types import (
    AgentEvent, AgentMessage, AgentState, AgentStatus, ToolCall, ToolResult, Role
)
from core.protocols import Memory
from tools.registry import ToolRegistry

# --- LLM client protocol ---
class LLMClient(Protocol):
    """
    Protocol for interacting with an LLM.
    Pattern: adapter
    Any LLM provider (Anthropic, OpenAI, local models) just needs to
    implement this interface.

    .NET equivalent: IHttpClient or a typed client interface
    """

    async def complete(
            self,
            messages: list[dict[str, Any]],
            tools: list[dict[str, Any]] | None = None,
            system: str = ""
    ) -> dict[str, Any]:
        """
        Sends a message to the LLM and returns the response.
        Returns a dict with the following:
        - "content": str the LLM's response
        - "tool_calls": list[dict] list of tool calls if any
        - "stop_reason": str ("end_turn" | "tool_use") the reason the LLM stopped generating tokens
        """

@dataclass
class ReactAgent:
    """
    A ReAct agent that loops through Observe -> Think -> Act -> Observe.
    Constructor dependencies (all injected):
    - llm: the language model client (Strategy for reasoning)
    - tool_registry: the tool registry (service locator)
    - memory: the agent's memory (repository)
    - event_log: execution trace (event store)
    - state_store: checkpoint/restore (memento caretaker)
    """
    llm: Any    # LLMClient Protocol — Any for flexibility with stubs
    tool_registry: ToolRegistry
    memory: Any     # Memory Protocol
    event_log: Any  # EventLog Protocol
    state_store: Any  # StateStore Protocol
    system_prompt: str = "You are a helpful assistant. Think step by step."
    max_iterations: int = 10
    _agent_id: str = field(default_factory=lambda: str(uuid4()))

    @property
    def agent_id(self) -> str:
        return self._agent_id

    async def run(self, input_messages: list[AgentMessage]) -> AgentMessage:
        """
        Executes the agent's core logic, the ReAct loop.
        This is the template method, the algorithm's skeleton, with each step
        (think, act, observe) that could be implemented by subclasses.
        The loop implements the iterator pattern: each iteration advances the
        agent's state by one step and the termination condition is checked after each iteration.

        Pseudocode:
            state = IDLE
            while state != FINISHED and iteration < max_iterations:
                thought = llm.think(state)
                event_log.append(ThoughtEvent(thought))

                if thought.wants_tool_call:
                    state_store.save_state(state)
                    result = registry.execute(thought.tool_call)
                    event_log.append(ToolCallEvent)
                    event_log.append(ToolResultEvent)
                    memory.save_result(result)
                else
                    return thought as final answer
        """

        state = AgentState(
            agent_id=self._agent_id,
            max_iterations=self.max_iterations
        )

        # Seed memory with input messages
        for message in input_messages:
            await self.memory.add(message)

        return AgentMessage(
            role=Role.ASSISTANT,
            content=f"I was unable to complete the task within {self.max_iterations} steps.",
        )