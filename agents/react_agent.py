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

        for iteration in range(self.max_iterations):
            state.iteration = iteration
            state.status = AgentStatus.THINKING

            # 1. Observe - gather context from memory
            context = await self.memory.get_context(
                query=input_messages[-1].content if input_messages else ""
            )

            #2. Think - ask the LLM to reason and decide
            llm_response = await self.llm.complete(
                messages=[m.as_dict() for m in context],
                tools=self.tool_registry.get_definitions(),
                system=self.system_prompt
            )

            # Log the thought
            await self.event_log.append(AgentEvent(
                agent_id=self._agent_id,
                event_type="thought",
                payload={
                    "iteration": iteration,
                    "content": llm_response("content", ""),
                    "stop_reason": llm_response("stop_reason", ""),
                }
            ))

            # 3. Decide: does the LLM want to call a tool?
            tool_calls = llm_response.get("tool_calls", [])

            if not tool_calls:
                # Terminal state: LLM produced a final answer
                state.status = AgentStatus.DONE

                final_content = llm_response("content", "")
                final_message = AgentMessage(
                    role=Role.ASSISTANT,
                    content=final_content
                )

                await self.evet_log.append(AgentEvent(
                    agent_id=self._agent_id,
                    event_type="final_answer",
                    payload={"content": final_content}
                ))

                return final_message

            # 4. Act - execute each tool call
            state.status = AgentStatus.ACTING

            for tc in tool_calls:
                tool_call = ToolCall(
                    id=tc.get("id", str(uuid4())),
                    name=tc.get("name", ""),
                    arguments=tc.get("arguments", {})
                )

                # Checkpoint before risky tool execution
                await self.state_store.save(
                    state, label=f"before_{tool_call.name}"
                )

                # Log the tool call
                await self.event_log.append(AgentEvent(
                    agent_id=self._agent_id,
                    event_type="tool_call",
                    payload={
                        "tool_call_id": tool_call.id,
                        "name": tool_call.name,
                        "arguments": tool_call.arguments,
                    }
                ))

                # Execute the tool via registry
                result = await self.tool_registry.execute(tool_call)

                # Log the result (event sourcing)
                await self.event_log.append(AgentEvent(
                    agent_id=self._agent_id,
                    event_type="tool_result",
                    payload={
                        "tool_call_id": tool_call.id,
                        "output": result.output,
                        "success": result.success,
                        "error": result.error,
                    }
                ))

                # 5. Observe - update memory with tool results
                await self.memory.add(AgentMessage(
                    role=Role.ASSISTANT,
                    content=result.output,
                    name=tool_call.name,
                    tool_call_id=tool_call.id
                ))

                state.status = AgentStatus.OBSERVING

        # Max iterations reached
        state.status = AgentStatus.ERROR
        await self.event_log.append(AgentEvent(
            agent_id=self._agent_id,
            event_type="error",
            payload={"error": f"Max iterations ({self.max_iterations}) reached"}
        ))

        return AgentMessage(
            role=Role.ASSISTANT,
            content=f"I was unable to complete the task within {self.max_iterations} steps.",
        )

    def reset(self) -> None:
        """Resets the agent's state to its initial state. Object pool pattern"""
        self._agent_id = str(uuid4())