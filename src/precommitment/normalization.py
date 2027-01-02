"""Convert existing adapter results without making requests or saving raw payloads."""

from collections.abc import Iterable

from precommitment.adapters.langsmith import RUN_TYPES, validate_ancestry
from precommitment.adapters.ollama import OllamaUsage
from precommitment.execution import RunResult
from precommitment.telemetry import Run, Span, ToolSpan, Trace, Usage


def run_from_result(result: RunResult, *, run_id: str, trace: Trace | None = None) -> Run:
    """Keep the execution outcome and timing. The workflow output stays private."""
    return Run(
        run_id=run_id, status="success" if result.succeeded else "error",
        duration_ms=result.elapsed_ms, error=result.error, trace=trace,
    )


def span_from_ollama(
    usage: OllamaUsage, *, span_id: str, parent_id: str | None = None,
) -> Span:
    """Normalize a completed generation, keeping missing counters unknown."""
    ns = usage.total_duration_ns
    if ns is not None and (type(ns) is not int or ns < 0):
        raise ValueError("Invalid Ollama duration")
    return Span(
        span_id=span_id, parent_id=parent_id, kind="llm", status="success", source="ollama",
        duration_ms=None if ns is None else ns / 1_000_000,
        usage=Usage(
            input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
            total_tokens=usage.total_tokens, cost_usd=usage.api_cost_usd,
        ),
    )


def _langsmith_span(row: dict) -> Span:
    parents = row["parent_run_ids"]
    seconds = row.get("latency_seconds")
    if seconds is not None and type(seconds) not in (int, float):
        raise ValueError("Invalid LangSmith duration")
    fields = dict(
        span_id=row["id"], parent_id=parents[-1] if parents else None,
        status=row["status"].lower(), source="langsmith",
        duration_ms=None if seconds is None else seconds * 1000,
        usage=Usage(
            input_tokens=row.get("prompt_tokens"), output_tokens=row.get("completion_tokens"),
            total_tokens=row.get("total_tokens"), cost_usd=row.get("total_cost"),
        ),
    )
    if row["run_type"] not in RUN_TYPES:
        raise ValueError("Unsupported LangSmith run type")
    if row["run_type"] == "TOOL":
        return ToolSpan(**fields)
    return Span(kind=row["run_type"].lower(), **fields)


def trace_from_langsmith(rows: Iterable[dict]) -> Trace | None:
    """Convert redacted collect_trace results. An empty query has no trace."""
    indexed = {}
    for row in rows:
        if not isinstance(row, dict) or not all(
            type(row.get(key)) is str for key in ("trace_id", "id", "run_type", "status")
        ):
            raise ValueError("Invalid LangSmith record")
        parents = row.get("parent_run_ids")
        if type(parents) is not list or any(type(p) is not str for p in parents):
            raise ValueError("Invalid LangSmith parent path")
        if row["id"] in indexed:
            raise ValueError("Duplicate LangSmith run")
        indexed[row["id"]] = row
    if not indexed:
        return None
    trace_id = next(iter(indexed.values()))["trace_id"]
    if any(row["trace_id"] != trace_id for row in indexed.values()):
        raise ValueError("Mixed LangSmith traces")
    validate_ancestry(indexed, trace_id)
    return Trace(trace_id=trace_id, spans=tuple(_langsmith_span(r) for r in indexed.values()))
