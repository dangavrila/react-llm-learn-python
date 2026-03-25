"""
Conversation memory impl
Design pattern: repository and strategy
Two main memory strategies:
1. SlidingWindowMemory - keeps the last N messages. Loses old context.
2. SummarizingMemory - when the window fills up, it compresses older messages int a summary and prepends it.
Retains more context at the const of one extra LLM call per compression cycle.

.NET equivalent:
- SlidingWindowMemory: a bounded ConcurrentQueue with FIFO eviction
- SummarizingMemory: a cache with a custom eviction policy that transforms evicted items rather than discarding them.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Awaitable

from core.types import AgentMessage, Role

@dataclass
class SlidingWindowMemory:
    """
    Fixed-size sliding window over conversation history.
    Design pattern: repository with bounded capacity.

    The window_size is measured in message count, not tokens.
    For token-based windowing, should integrate a tokenizer
    (tiktoken for OpenAI, langchain for HuggingFace, count_tokens for Claude).

    Trade-offs:
    + Predictable memory usage, O(1) retrieval
    + No extra LLM calls
    - Hard context boundary - once a message falls of, it's lost
    - No semantic retrieval - can't find "that thing we discussed earlier"
    """
    window_size: int = 20
    _messages: list[AgentMessage] = field(default_factory=list)

    async def add(self, message: AgentMessage) -> None:
        self._messages.append(message)

    async def get_context(self, query: str, max_tokens: int = 4000) -> list[AgentMessage]:
        """Returns the last window_size messages."""
        return self._messages[-self.window_size :]

    async def clear(self) -> None:
        self._messages.clear()

    @property
    def message_count(self) -> int:
        return len(self._messages)

@dataclass
class SummarizingMemory:
    """
    Memory that compresses old messages into a summary.
    Design pattern: strategy - the summarize_fn is injected

    When the buffer fills up (exceeds the threshold), the oldest messages are passed
    to the summarize_fn (typically an LLM call) and replaced with a single summary; the
    compaction from the log-structured storage systems, applied to conversation history.

    Flow:
    1. Add a new message to the buffer (_messages)
    2. When the buffer fills up, call summarize_fn on the oldest messages
    3. Replace the oldest messages with the summary
    4. Keep the most recent message intact

    Trade-offs:
    + Retains semantic context across long conversations
    + Bounded memory usage, degrades graceful
    - Extra LLM calls (per compaction: latency + token usage)
    - Lossy summaries: details get compressed away
    - Summary quality varies by LLM model
    """

    summarize_fn: Callable[[list[AgentMessage]], Awaitable[str]]
    threshold: int = 30         # triggers compaction after this many messages
    keep_recent: int = 10       # to keep the N most recent messages
    _messages: list[AgentMessage] = field(default_factory=list)
    _summary: str = ""

    async def add(self, message: AgentMessage) -> None:
        self._messages.append(message)
        if len(self._messages) > self.threshold:
            self._compact()

    async def _compact(self) -> None:
        """
        Compresses the oldest messages into a summary.

        Equivalent to:
        - log-structured merge tree compaction in databases
        - event stream projection snapshots in event stores
        - .NET's IMemoryCache with eviction policy
        """
        old_messages = self._messages[: self.keep_recent]
        recent_message = self._messages[-self.keep_recent:]

        self._summary = await self.summarize_fn(old_messages)       # strategy pattern
        self._messages = recent_message     # replace the old messages with the summary and recent message

    async def get_context(self, query: str, max_tokens: int = 4000) -> list[AgentMessage]:
        """Return the summary (if any) followed by recent messages."""
        context: list[AgentMessage] = []

        if self._summary:
            context.append(
                AgentMessage(
                    Role.SYSTEM,
                    content=f"[]\n{self._summary})"
                )
            )
        context.extend(self._messages)
        return context

    async def clear(self) -> None:
        self._messages.clear()
        self._summary = ""

    def create_memory(
            strategy: str = "sliding_window",
            **kwargs: Any
    ) -> SlidingWindowMemory | SummarizingMemory:
        """
        Factory method to create a memory instance following the strategy.
        Usage:
        memory = create_memory("sliding_window", window_size=50)
        memory = create_memory("summarizing", summarize_fn=my_llm_summarizer)
        """
        if strategy == "sliding_window":
            return SlidingWindowMemory(window_size=kwargs.get("window_size", 20))
        elif strategy == "summarizing":
            if "summarize_fn" not in kwargs:
                raise ValueError("SummarizingMemory requires a summarize_fn")
            return SummarizingMemory(
                summarize_fn=kwargs["summarize_fn"],
                threshold=kwargs.get("threshold", 30),
                keep_recent=kwargs.get("keep_recent", 10),
            )
        else:
            raise ValueError(f"Unknown memory strategy: {strategy}")