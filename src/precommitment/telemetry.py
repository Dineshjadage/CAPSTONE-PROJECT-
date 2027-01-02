"""Immutable, content-free records for a workflow execution and its observed spans."""

import json
import math
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Literal, get_args
from uuid import UUID

from precommitment.execution import RunError

Status = Literal["success", "error", "pending", "interrupted", "cancelled"]
Kind = Literal[
    "workflow", "chain", "llm", "retriever", "embedding", "prompt", "parser",
    "agent", "tool", "memory",
]
Source = Literal["local", "ollama", "langsmith"]
Operation = Literal["read", "search", "write", "delete", "clear"]


def _identifier(value: str) -> None:
    if type(value) is str and len(value) == 36:
        try:
            if str(UUID(value)) == value:
                return
        except ValueError:
            pass
    raise ValueError("Expected a canonical UUID")


def _choice(value: str, choices) -> None:
    if type(value) is not str or value not in get_args(choices):
        raise ValueError("Unsupported telemetry label")


def _count(value: int | None) -> None:
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError("Expected a nonnegative integer count")


def _measurement(value: float) -> None:
    if type(value) not in (int, float) or not 0 <= value < math.inf:
        raise ValueError("Expected a finite nonnegative measurement")


@dataclass(frozen=True, kw_only=True)
class Usage:
    """Per-span observations. Unknown values stay missing, including API cost."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    cost_usd: float | None = None

    def __post_init__(self):
        for count in (self.input_tokens, self.output_tokens, self.total_tokens):
            _count(count)
        if self.cost_usd is not None:
            _measurement(self.cost_usd)


@dataclass(frozen=True, kw_only=True)
class Span:
    span_id: str
    kind: Kind
    status: Status
    source: Source = "local"
    parent_id: str | None = None
    duration_ms: float | None = None
    usage: Usage = Usage()

    def __post_init__(self):
        _identifier(self.span_id)
        if self.parent_id is not None:
            _identifier(self.parent_id)
            if self.parent_id == self.span_id:
                raise ValueError("A span cannot parent itself")
        _choice(self.kind, Kind)
        _choice(self.status, Status)
        _choice(self.source, Source)
        if self.duration_ms is not None:
            _measurement(self.duration_ms)
        if type(self.usage) is not Usage:
            raise ValueError("Expected span usage")
        if type(self) is Span and self.kind in ("agent", "tool", "memory"):
            raise ValueError("Use the corresponding component span")


@dataclass(frozen=True, kw_only=True)
class AgentSpan(Span):
    kind: Kind = field(default="agent", init=False)
    agent_id: str

    def __post_init__(self):
        super().__post_init__()
        _identifier(self.agent_id)


@dataclass(frozen=True, kw_only=True)
class ToolSpan(Span):
    kind: Kind = field(default="tool", init=False)
    tool_id: str | None = None  # The redacted collector omits tool identity.

    def __post_init__(self):
        super().__post_init__()
        if self.tool_id is not None:
            _identifier(self.tool_id)


@dataclass(frozen=True, kw_only=True)
class MemorySpan(Span):
    kind: Kind = field(default="memory", init=False)
    memory_id: str
    operation: Operation
    item_count: int | None = None

    def __post_init__(self):
        super().__post_init__()
        _identifier(self.memory_id)
        _choice(self.operation, Operation)
        _count(self.item_count)


@dataclass(frozen=True, kw_only=True)
class Trace:
    """One connected span tree, independent of arrival order."""

    trace_id: str
    spans: tuple[Span, ...]

    def __post_init__(self):
        _identifier(self.trace_id)
        spans = tuple(self.spans)
        if any(type(s) not in (Span, AgentSpan, ToolSpan, MemorySpan) for s in spans):
            raise ValueError("Invalid span")
        ids = {s.span_id for s in spans}
        if len(ids) != len(spans):
            raise ValueError("Duplicate span ID")
        children: dict[str | None, list[Span]] = {}
        for span in spans:
            if span.parent_id is not None and span.parent_id not in ids:
                raise ValueError("Missing parent span")
            children.setdefault(span.parent_id, []).append(span)
        roots = children.get(None, [])
        if len(roots) != 1:
            raise ValueError("Expected exactly one root span")

        # Breadth-first ordering gives reproducible output without recursion.
        pending = deque(roots)
        ordered = []
        while pending:
            span = pending.popleft()
            ordered.append(span)
            pending.extend(sorted(children.get(span.span_id, ()), key=lambda s: s.span_id))
        if len(ordered) != len(spans):
            raise ValueError("Cycle in trace")
        object.__setattr__(self, "spans", tuple(ordered))

    @property
    def root(self) -> Span:
        return self.spans[0]


@dataclass(frozen=True, kw_only=True)
class Run:
    """A completed workflow outcome. Child failures remain visible in its trace."""

    run_id: str
    status: Literal["success", "error"]
    duration_ms: float
    error: RunError | None = None
    trace: Trace | None = None

    def __post_init__(self):
        _identifier(self.run_id)
        _measurement(self.duration_ms)
        if self.error is not None:
            _choice(self.error, RunError)
        expected = "success" if self.error is None else "error"
        if type(self.status) is not str or self.status != expected:
            raise ValueError("Inconsistent workflow outcome")
        if self.trace is not None and type(self.trace) is not Trace:
            raise ValueError("Invalid trace")

    def to_json(self) -> str:
        """Serialize only the schema fields. Identifiers remain linkable."""
        return json.dumps({"schema_version": 1, **asdict(self)}, allow_nan=False, sort_keys=True)
