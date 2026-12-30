from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

import pytest

from precommitment.adapters.evoagentx import run_workflow


@pytest.mark.parametrize("output", ["answer", {"score": 0}, "", {}, None])
def test_success_preserves_output_and_measures_runtime(output):
    workflow = Mock()
    workflow.execute.return_value = SimpleNamespace(status="success", result=output)
    with patch("precommitment.adapters.evoagentx.perf_counter", side_effect=[1, 1.25]):
        run = run_workflow(workflow)
    workflow.execute.assert_called_once_with(inputs=None)
    assert run.succeeded and run.output == output
    assert run.elapsed_ms == 250


def test_nested_inputs_are_independent():
    inputs = {"steps": ["original"]}

    def execute(*, inputs):
        inputs["steps"].append("extra")
        return SimpleNamespace(status="success", result=inputs)

    run = run_workflow(SimpleNamespace(execute=execute), inputs)
    assert run.output == {"steps": ["original", "extra"]}
    assert inputs == {"steps": ["original"]}


def test_reported_failure_drops_sensitive_details():
    workflow = Mock()
    workflow.execute.return_value = SimpleNamespace(
        status="failed", result="private", error_msg="private", displayable_error="private"
    )
    run = run_workflow(workflow)
    assert not run.succeeded and run.error == "workflow_failed"
    assert run.output is None and "private" not in repr(run)


def test_exception_is_recorded_without_retry():
    workflow = Mock()
    workflow.execute.side_effect = RuntimeError("private")
    run = run_workflow(workflow)
    workflow.execute.assert_called_once()
    assert run.error == "execution_error" and run.elapsed_ms >= 0
    assert "private" not in repr(run)


@pytest.mark.parametrize("response", [
    None, SimpleNamespace(status="pending"), SimpleNamespace(status="success"),
    SimpleNamespace(status="success", result=42),
])
def test_invalid_response_is_never_successful(response):
    workflow = Mock()
    workflow.execute.return_value = response
    assert run_workflow(workflow).error == "invalid_response"


def test_output_is_a_snapshot_across_runs():
    shared = {"scores": [1]}
    workflow = Mock()
    workflow.execute.return_value = SimpleNamespace(status="success", result=shared)
    first = run_workflow(workflow)
    shared["scores"].append(2)
    second = run_workflow(workflow)
    assert first.output == {"scores": [1]}
    assert second.output == {"scores": [1, 2]}


@pytest.mark.parametrize("field", ["status", "result"])
def test_unreadable_response_field_is_contained(field):
    response = Mock(status="success")
    setattr(type(response), field, PropertyMock(side_effect=ValueError("private")))
    workflow = Mock()
    workflow.execute.return_value = response
    run = run_workflow(workflow)
    workflow.execute.assert_called_once()
    assert run.error == "invalid_response" and run.output is None
    assert "private" not in repr(run)


def test_uncopyable_output_is_invalid():
    workflow = Mock()
    stream = (x for x in [1])
    workflow.execute.return_value = SimpleNamespace(status="success", result={"stream": stream})
    assert run_workflow(workflow).error == "invalid_response"
