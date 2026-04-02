"""Unit tests for agents/specialized.py factory methods."""

from dataclasses import dataclass, field
from typing import Any
from unittest.mock import MagicMock

import pytest

from agents.specialized import (
    CODER_PROMPT,
    PLANNER_PROMPT,
    RESEARCHER_PROMPT,
    create_coder_agent,
    create_planner_agent,
    create_researcher_agent,
)
from agents.react_agent import ReactAgent
from core.types import ToolResult


@dataclass
class FakeTool:
    """Minimal Tool protocol implementation for testing custom tool injection."""
    name: str = "fake_tool"
    description: str = "A fake tool for testing"
    parameters_schema: dict[str, Any] = field(default_factory=lambda: {
        "type": "object",
        "properties": {},
    })

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        return ToolResult(tool_call_id="", output="fake", success=True)


@pytest.fixture
def deps():
    """Shared mock dependencies for all factory methods."""
    return dict(
        llm=MagicMock(),
        event_log=MagicMock(),
        memory=MagicMock(),
        state_store=MagicMock(),
    )


# ─── Planner Agent ───


class TestCreatePlannerAgent:
    def test_returns_react_agent(self, deps):
        agent = create_planner_agent(**deps)
        assert isinstance(agent, ReactAgent)

    def test_has_no_tools(self, deps):
        agent = create_planner_agent(**deps)
        assert agent.tool_registry.tool_names == []

    def test_system_prompt(self, deps):
        agent = create_planner_agent(**deps)
        assert agent.system_prompt == PLANNER_PROMPT

    def test_default_max_iterations(self, deps):
        agent = create_planner_agent(**deps)
        assert agent.max_iterations == 10

    def test_receives_injected_dependencies(self, deps):
        agent = create_planner_agent(**deps)
        assert agent.llm is deps["llm"]
        assert agent.memory is deps["memory"]
        assert agent.event_log is deps["event_log"]
        assert agent.state_store is deps["state_store"]


# ─── Researcher Agent ───


class TestCreateResearcherAgent:
    def test_returns_react_agent(self, deps):
        agent = create_researcher_agent(**deps)
        assert isinstance(agent, ReactAgent)

    def test_has_web_search_tool(self, deps):
        agent = create_researcher_agent(**deps)
        assert "web_search" in agent.tool_registry.tool_names

    def test_custom_search_tool(self, deps):
        custom = FakeTool(name="custom_search")
        agent = create_researcher_agent(**deps, search_tool=custom)
        assert "custom_search" in agent.tool_registry.tool_names
        assert "web_search" not in agent.tool_registry.tool_names

    def test_system_prompt(self, deps):
        agent = create_researcher_agent(**deps)
        assert agent.system_prompt == RESEARCHER_PROMPT

    def test_max_iterations(self, deps):
        agent = create_researcher_agent(**deps)
        assert agent.max_iterations == 5


# ─── Coder Agent ───


class TestCreateCoderAgent:
    def test_returns_react_agent(self, deps):
        agent = create_coder_agent(**deps)
        assert isinstance(agent, ReactAgent)

    def test_has_code_execution_tool(self, deps):
        agent = create_coder_agent(**deps)
        assert "execute_python" in agent.tool_registry.tool_names

    def test_custom_code_tool(self, deps):
        custom = FakeTool(name="custom_executor")
        agent = create_coder_agent(**deps, code_tool=custom)
        assert "custom_executor" in agent.tool_registry.tool_names
        assert "execute_python" not in agent.tool_registry.tool_names

    def test_system_prompt(self, deps):
        agent = create_coder_agent(**deps)
        assert agent.system_prompt == CODER_PROMPT

    def test_max_iterations(self, deps):
        agent = create_coder_agent(**deps)
        assert agent.max_iterations == 8
