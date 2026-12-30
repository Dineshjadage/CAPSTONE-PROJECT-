"""Run a caller-configured EvoAgentX workflow without importing its runtime."""

from copy import deepcopy
from time import perf_counter
from typing import Protocol

from precommitment.execution import RunResult


class Workflow(Protocol):
    def execute(self, *, inputs: dict | None) -> object: ...


def run_workflow(workflow: Workflow, inputs: dict | None = None) -> RunResult:
    """Execute once. Keep raw exception messages and tracebacks out of the result."""
    start = perf_counter()
    try:
        response = workflow.execute(inputs=deepcopy(inputs))
    except Exception:
        return RunResult((perf_counter() - start) * 1000, error="execution_error")

    elapsed = (perf_counter() - start) * 1000
    # A response can expose properties that raise or contain uncopyable data.
    try:
        status = getattr(response, "status", None)
        if status == "failed":
            return RunResult(elapsed, error="workflow_failed")
        if status == "success":
            output = getattr(response, "result")
            if output is None or isinstance(output, (dict, str)):
                return RunResult(elapsed, output=deepcopy(output))
    except Exception:
        return RunResult(elapsed, error="invalid_response")
    return RunResult(elapsed, error="invalid_response")
