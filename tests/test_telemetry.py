"""Cross-adapter checks use synthetic identifiers and the offline LangSmith fixture."""

import json
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import pytest

from precommitment.adapters import langsmith
from precommitment.adapters.evoagentx import run_workflow
from precommitment.adapters.ollama import OllamaUsage
from precommitment.execution import RunResult
from precommitment.normalization import run_from_result, span_from_ollama, trace_from_langsmith
from precommitment.telemetry import AgentSpan, MemorySpan, Run, Span, ToolSpan, Trace, Usage

RUN, TRACE, ROOT, CHILD, LEAF, COMPONENT = (str(UUID(int=i)) for i in range(1, 7))
AGENT = AgentSpan(span_id=ROOT, agent_id=COMPONENT, status="success")
TOOL = ToolSpan(span_id=CHILD, parent_id=ROOT, tool_id=COMPONENT, status="error")
MEMORY = MemorySpan(span_id=LEAF, parent_id=ROOT, memory_id=COMPONENT,
                    operation="search", item_count=0, status="success")


def test_component_tree_is_immutable_and_serializes_deterministically():
    spans = [MEMORY, TOOL, AGENT]
    trace = Trace(trace_id=TRACE, spans=spans)
    spans.clear()
    assert trace.root == AGENT
    assert trace.spans == (AGENT, TOOL, MEMORY)
    with pytest.raises(FrozenInstanceError):
        trace.root.status = "error"
    result = RunResult(0, output={"message": "SYNTHETIC_PRIVATE"})
    run = run_from_result(result, run_id=RUN, trace=trace)
    assert run.status == "success" and run.duration_ms == 0
    assert run.to_json() == replace(run, trace=replace(trace, spans=(TOOL, AGENT, MEMORY))).to_json()
    assert "SYNTHETIC_PRIVATE" not in run.to_json()
    body = json.loads(run.to_json())
    assert body["schema_version"] == 1
    agent, tool, memory = body["trace"]["spans"]
    assert agent["kind"] == "agent" and agent["agent_id"] == COMPONENT
    assert tool["kind"] == "tool" and tool["status"] == "error"
    assert memory["kind"] == "memory" and memory["item_count"] == 0


@pytest.mark.parametrize("spans", [
    (), (AGENT, AGENT), (TOOL,), (AGENT, replace(TOOL, parent_id=None)),
    (AGENT, replace(TOOL, parent_id=LEAF)),
    (AGENT, replace(TOOL, parent_id=LEAF), replace(MEMORY, parent_id=CHILD)),
    (AGENT, {"inputs": "SYNTHETIC_PRIVATE"}),
])
def test_rejects_malformed_trace(spans):
    with pytest.raises(ValueError):
        Trace(trace_id=TRACE, spans=spans)


@pytest.mark.parametrize("span,changes", [
    (AGENT, {"agent_id": "name"}), (TOOL, {"tool_id": "tool name"}),
    (MEMORY, {"memory_id": "private text"}), (MEMORY, {"operation": "private text"}),
    (MEMORY, {"item_count": False}), (MEMORY, {"item_count": -1}),
    (AGENT, {"status": "private text"}), (AGENT, {"usage": {"prompt": "data"}}),
    (TOOL, {"parent_id": CHILD}), (TOOL, {"span_id": 42}),
])
def test_rejects_invalid_component_fields(span, changes):
    with pytest.raises(ValueError):
        replace(span, **changes)


@pytest.mark.parametrize("value", [True, -1, "1", float("nan"), float("inf")])
def test_invalid_measurements(value):
    with pytest.raises(ValueError):
        Usage(cost_usd=value)
    with pytest.raises(ValueError):
        replace(AGENT, duration_ms=value)
    with pytest.raises(ValueError):
        Run(run_id=RUN, status="success", duration_ms=value)


@pytest.mark.parametrize("value", [False, -1, 2.5, "1"])
def test_invalid_token_counts(value):
    for name in ("input_tokens", "output_tokens", "total_tokens"):
        with pytest.raises(ValueError):
            Usage(**{name: value})


def test_failed_workflow_preserves_only_safe_error_code():
    def fail(**kwargs):
        raise RuntimeError("SYNTHETIC_PRIVATE")

    result = run_workflow(SimpleNamespace(execute=fail))
    run = run_from_result(result, run_id=RUN)
    assert run.status == "error" and run.error == "execution_error"
    assert run.duration_ms == result.elapsed_ms and run.trace is None
    assert "SYNTHETIC_PRIVATE" not in run.to_json()
    with pytest.raises(ValueError):
        replace(run, status="success")
    with pytest.raises(ValueError):
        replace(run, error="SYNTHETIC_PRIVATE")


def test_ollama_measurements_keep_units_and_missing_values():
    usage = OllamaUsage.from_response({
        "done": True, "total_duration": 1_250_000, "prompt_eval_count": 8,
        "eval_count": 0, "response": "SYNTHETIC_PRIVATE",
    })
    span = span_from_ollama(usage, span_id=CHILD, parent_id=ROOT)
    assert span.kind == "llm" and span.parent_id == ROOT and span.duration_ms == 1.25
    assert span.usage == Usage(input_tokens=8, output_tokens=0, total_tokens=8)
    assert span.source == "ollama"
    assert span.usage.cost_usd is None and "SYNTHETIC_PRIVATE" not in repr(span)
    partial = span_from_ollama(OllamaUsage.from_response({"done": True}), span_id=ROOT)
    assert partial.duration_ms is None and partial.usage == Usage()


@pytest.fixture
def rows(monkeypatch):
    path = Path(__file__).parent / "fixtures" / "langsmith.json"
    pages = json.loads(path.read_text(encoding="utf-8"))
    root = pages[-1]["items"][0]
    monkeypatch.setenv("LANGSMITH_API_KEY", "SYNTHETIC_PRIVATE")
    monkeypatch.setenv("LANGSMITH_PROJECT_ID", root["project_id"])
    monkeypatch.delenv("LANGSMITH_ENDPOINT", raising=False)
    monkeypatch.setattr(langsmith, "_request", lambda *args: pages.pop(0))
    return langsmith.collect_trace(root["trace_id"], since=datetime.now(timezone.utc))


def test_redacted_pages_become_one_trace(rows):
    rows[0]["inputs"] = {"text": "SYNTHETIC_PRIVATE"}
    trace = trace_from_langsmith(iter(rows))
    root, child = trace.spans
    assert root.source == child.source == "langsmith"
    assert root.span_id == trace.trace_id == child.parent_id
    assert root.duration_ms == 250 and root.usage.cost_usd == 0
    assert root.usage.total_tokens is None
    assert child.status == "error" and child.kind == "llm" and child.duration_ms == 125
    assert child.usage == Usage(input_tokens=10, output_tokens=0, total_tokens=10)
    assert "SYNTHETIC_PRIVATE" not in repr(trace)
    assert trace_from_langsmith([]) is None


@pytest.mark.parametrize("status", ["PENDING", "INTERRUPTED", "CANCELLED"])
def test_tool_identity_stays_unknown_and_status_is_retained(rows, status):
    rows[0].update(run_type="TOOL", status=status, latency_seconds=None)
    tool = trace_from_langsmith(rows).spans[1]
    assert isinstance(tool, ToolSpan) and tool.tool_id is None
    assert tool.status == status.lower() and tool.duration_ms is None


def test_normalization_rechecks_trace_identity_and_ancestry(rows):
    child, root = rows
    for changed in ([child, root, root], [dict(child, trace_id=LEAF), root]):
        with pytest.raises(ValueError):
            trace_from_langsmith(changed)
    with pytest.raises(langsmith.TraceError):
        trace_from_langsmith([dict(child, parent_run_ids=[LEAF, root["id"]]), root])


@pytest.mark.parametrize("changes", [
    {"trace_id": None}, {"parent_run_ids": None}, {"run_type": "WORKFLOW"},
    {"status": "SYNTHETIC_PRIVATE"}, {"latency_seconds": False},
    {"total_cost": float("inf")}, {"latency_seconds": 1e308},
])
def test_bad_observations_fail_without_echoing_payload(rows, changes):
    rows[0].update(changes)
    with pytest.raises(ValueError) as exc:
        trace_from_langsmith(rows)
    assert "SYNTHETIC_PRIVATE" not in str(exc.value)


def test_all_collector_run_types_have_a_schema(rows):
    for kind in langsmith.RUN_TYPES:
        rows[0]["run_type"] = kind
        assert trace_from_langsmith(rows).spans[1].kind == kind.lower()


def test_deep_trace_is_iterative_and_order_independent():
    spans = [
        Span(span_id=str(UUID(int=n)), parent_id=str(UUID(int=n-1)) if n > 1 else None,
             status="success", kind="chain")
        for n in range(1, 1001)
    ]
    trace = Trace(trace_id=TRACE, spans=tuple(reversed(spans)))
    assert trace.spans == tuple(spans)
    assert json.loads(run_from_result(RunResult(1), run_id=RUN, trace=trace).to_json())
