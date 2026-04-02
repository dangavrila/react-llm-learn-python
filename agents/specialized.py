"""
Specialized agents for multi-agents pipelines

Pattern: template method

Each specialized agents inherits a behavioral structure
and overrides the system prompt and available tools.
The template method defines the algorithm in base class.

.NET Equivalent:
- abstract base class with virtual methods
- ASP.NET Core's Controller with overridden action methods
- the "skinny controller, fat service" patter where each service specializes
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from core.types import AgentMessage, Role
from agents.react_agent import ReactAgent
from tools.registry import ToolRegistry, WebSearchTool


# Agent Factory
# Patterns: factory method
# Instead of subclassing ReactAgent, we use factory functions that
# configure a ReachAgent with different system prompts and tool sets.
# This is composition over inheritance.

def create_planner_agent(
        llm: Any,
        event_log: Any,
        memory: Any,
        state_store: Any
) -> ReactAgent:
    """
    Factory method for creating a planner agent.
    The Planner is the orchestrator in the pipeline. It doesn't execute any tool;
    it produces a structured plan that downstream agents consume.

    Capabilities: reasoning only.
    Output (contract): a JSON array of sub-tasks with dependencies.

    .NET equivalent: a service that takes a WorkItem and returns a List<SubTask>;
    Pure business logic, no I/O.
    """
    from tools.registry import ToolRegistry
    registry: ToolRegistry = ToolRegistry() # No tools — planner is reasoning-only

    return ReactAgent(
        llm=llm,
        tool_registry=registry,
        memory=memory,
        event_log=event_log,
        state_store=state_store,
        system_prompt=PLANNER_PROMPT
    )

def create_researcher_agent(
        llm: Any,
        event_log: Any,
        memory: Any,
        state_store: Any,
        search_tool: Any = None
) -> ReactAgent:
    """
    Factory method for creating a researcher agent.
    The researcher is a ReAct agent that loops over search results
    until it has enough information to answer the question. It
    runs its own internal ReAct loop - this the Composite pattern
    (a pipeline stage that is itself an agent with a loop).
    Capabilities: web search tool
    Output (contract): a structured summary of findings
    """
    from tools.registry import ToolRegistry
    registry: ToolRegistry = ToolRegistry()
    registry.register(search_tool or WebSearchTool())

    return ReactAgent(
        llm=llm,
        tool_registry=registry,
        memory=memory,
        event_log=event_log,
        state_store=state_store,
        system_prompt=RESEARCHER_PROMPT,
        max_iterations=5
    )

def create_coder_agent(
        llm: Any,
        event_log: Any,
        memory: Any,
        state_store: Any,
        code_tool: Any = None
) -> ReactAgent:
    """
    Factory method for creating a coder agent.
    The coder can write and execute it (via a sandboxed tool);
    Then, inspect the output and iterate. This is the ReAct pattern
    applied to code generation: write -> run -> observe error -> fix -> run.
    Capabilities: as a Python program execution tool.
    Output: working code & results output
    """
    from tools.registry import CodeExecutionTool

    registry: ToolRegistry = ToolRegistry()
    registry.register(code_tool or CodeExecutionTool())

    return ReactAgent(
        llm=llm,
        tool_registry=registry,
        memory=memory,
        event_log=event_log,
        state_store=state_store,
        system_prompt=CODER_PROMPT,
        max_iterations=8
    )

# System Prompts
# These define each agent's capability and output contract.
# In production, these would be in separate config files or a prompt registry.

PLANNER_PROMPT: str = '''You are a task planner. Given a high-level goal, you:

1. Break it into discrete, ordered sub-tasks
2. Identify dependencies between tasks
3. Assign each (sub)task a type: "research", "code", "analysis", "writing"

Respond with a JSON structured plan like this one:
{
 "goal": "original goal",
  "sub_tasks": [
    {
      "id": 1,
      "description": "what to do",
      "type": "research|code|analysis|writing",
      "depends_on": []
    }
 ]
}

Keep plans to 3-5 tasks. Be specific and actionable.'''

RESEARCHER_PROMPT: str = '''You are a task research specialist. Your job is to:

1. Search for information relevant to the given topic
2. Synthesize findings into a clear, structured text summary
3. Cite your sources and note any conflicting information

Use the web_search tool to find information. Make multiple searches
if needed to get comprehensive coverage. Stop when you have enough
information to provide a thorough, comprehensive answer.
Do not go the rabbit-whole while researching.
Always respond with a structured text summary, not raw search results.'''

CODER_PROMPT: str = '''You are a programmer of code. Your job is to:
1. Write clean, well-documented Python code
2. Execute it to verify it works
3. Fix any errors ad re-execute until successful

Use the execute_python tool to run your code.
Iterate until the code runs without errors and produces the expected output.
Write unit tests to verify that your code works.

Follow these principles:
- write small, testable functions
- include error handling
- add docstrings and type annotations
- print results to console'''