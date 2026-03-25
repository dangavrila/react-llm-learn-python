# Agentic AI Patterns — A Design Patterns Approach

A learning project that teaches agentic AI development through the lens of
classical software design patterns. Built for developers with OOP/enterprise
backgrounds (C#, Java, .NET) who want to bridge into AI agent orchestration.

## Pattern Index

| Module | GoF / Enterprise Pattern | Agentic Concept |
|---|---|---|
| `core/protocols.py` | **Interface Segregation** (Protocol) | Agent, Tool, Memory contracts |
| `core/types.py` | **Value Object** (frozen dataclass) | AgentMessage, ToolResult, AgentState |
| `storage/memory.py` | **Repository** + sliding window | Conversation memory (short/long term) |
| `storage/event_log.py` | **Event Sourcing** | Append-only agent trace / audit log |
| `storage/state_store.py` | **Memento** | Checkpoint / restore agent state |
| `agents/react_agent.py` | **Iterator** + **Strategy** | ReAct loop (Observe → Think → Act) |
| `agents/specialized.py` | **Template Method** | Planner, Researcher, Coder agents |
| `orchestration/pipeline.py` | **Pipes and Filters** / **Chain of Responsibility** | Sequential multi-agent pipeline |
| `orchestration/dag.py` | **Mediator** + **Observer** | DAG-based orchestration with fan-out |
| `tools/registry.py` | **Service Locator** / **Abstract Factory** | Dynamic tool discovery and binding |

## Quick Start

```bash
pip install anthropic      # or openai — swap the LLM adapter
python -m examples.react_example
python -m examples.pipeline_example
python -m examples.dag_example
```

## Architecture Principles

1. **Dependency Inversion** — All agents depend on `Protocol` abstractions, never concrete LLM clients.
2. **Single Responsibility** — Each agent owns exactly one capability (planning, research, code gen).
3. **Open/Closed** — Add new agents or tools without modifying the orchestrator.
4. **Event Sourcing** — Every agent action is an immutable event. Replay, debug, fork.
5. **Separation of Concerns** — Storage, orchestration, and agent logic are independent layers.

## Learning Path

1. Start with `core/` — understand the Protocol-based contracts (like C# interfaces)
2. Read `storage/` — see how Event Sourcing and Memento apply to agent state
3. Study `agents/react_agent.py` — the foundational ReAct loop
4. Explore `orchestration/pipeline.py` — chaining agents as middleware
5. Graduate to `orchestration/dag.py` — full DAG with fan-out/join
6. Run the examples to see it all wired together
