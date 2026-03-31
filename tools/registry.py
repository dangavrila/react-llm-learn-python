""" Dynamic too discovery and registration

Design pattern: service locator, abstract factory (GoF)

Serves two roles:
1. Through the service locator: agents look up tools by name at runtime
2. Through abstract factory: creates tool definitions for LLM function calling

In a ReAct agent, the LLM decides which tool to call based on the tool definitions.
The registry provides these definitions and resolves the actual tool implementation when the agent needs to execute.

.NET equivalent:
- IServiceProvider.GetService<T>() (ASP.NET Core DI)
- IHttpClientFactory (named factory resolution)
- MediatR's handler resolution

Production considerations:
- add authZ: not all agents should access all tools
- add rate limiting per tool
- add circuit breaker for external tools (Polly in .NET)
- consider tool versioning for backward compatibility
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any

from core.types import ToolCall, ToolResult
from core.protocols import Tool

@dataclass
class ToolRegistry:
    """
    Central registry for tool discovery and invocation.
    Pattern: service locator
    The agent produces a ToolCall (command) with a tool name.
    The registry resolves the Tool (service) and invokes it.
    """

    _tools: dict[str, Tool] = field(default_factory=dict)

    def register(self, tool: Tool) -> None:
        """
        Register a tool by name.
        Replaces any existing tool with the same name."""
        self._tools[tool.name] = tool

    def get(self, name:str)-> Tool:
        """Look up a tool by name. Raises KeyError if not found."""
        if name not in self._tools:
            raise KeyError(
                f"Tool '{name}' not found. "
                f"Available: {list(self._tools.keys())}"
            )
        return self._tools[name]

    def get_definitions(self) -> list[dict[str, Any]]:
        """
        Generates tool definitions for LLM function calling (API).
        This is what gets sent as the `tools` parameter in
        Anthropic's messages.create() or OpenAI's chat.completions.
        Pattern: abstract factory.
        """
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters_schema,
                }
            }
            for tool in self._tools.values()
        ]

    async def execute(self, tool_call: ToolCall) -> ToolResult:
        """
        Resolves and executes a tool call.
        Pattern: command execution.
        The ToolCall is the Command, the Tool is the Receiver,
        and the Registry is the Invoker.
        """
        try:
            tool = self.get(tool_call.name)
            return await tool.execute(tool_call.arguments)
        except KeyError as e:
            return ToolResult(
                tool_call_id=tool_call.id,
                output="",
                success=False,
                error=f"Tool execution failed with error: {e}",
            )
        except Exception as e:
            return ToolResult(
                tool_call_id=tool_call.id,
                output="",
                success=False,
                error=f"Tool execution failed with error: {e}",
            )

    @property
    def tool_names(self) -> list[str]:
        return list(self._tools.keys())

# ─── Example Tool Implementations ───
# These are simple examples. In production, each would be its own module.

@dataclass
class WebSearchTool:
    """
    Web search tool.
    In production, this would wrap a real search API (Tavily, Brave, etc).
    Here it's a stub showing the Tool Protocol contract.
    """

    name: str = "web_search"
    description: str = "Search the web for information."
    parameters_schema: dict[str, Any] = field(default_factory=lambda: {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "The search query"},
        },
        "required": ["query"],
    })

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        query = arguments["query"]
        # Stub — replace with actual API call
        return ToolResult(
            tool_call_id=arguments.get("tool_call_id", ""),
            output=f"Searching the web for '{query}'...",
            success=True,
        )


@dataclass
class CodeExecutionTool:
    """
    Example Python code execution tool.
    In production, this would use a sandboxed environment
    (Docker, E2B Execution to Bot, Modal cloud platform) to execute untrusted code safely.
    Pattern: adapter (GoF) — wraps a code execution service behind the Tool Protocol interface.
    """

    name: str = "execute_python"
    description: str = "Execute Python code and return the output."
    parameters_schema: dict[str, Any] = field(default_factory=lambda: {
        "type": "object",
        "properties": {
            "code": {
                "type": "string",
                "description": "Python code to execute",
            }
        },
        "required": ["code"],
    })

    async def execute(self, arguments: dict[str, Any]) -> ToolResult:
        code = arguments["code"]
        # Stub — replace with sandboxed execution
        return ToolResult(
            tool_call_id=arguments.get("tool_call_id", ""),
            output=f"Executed Python code ({len(code)} chars)",
            success=True,
        )