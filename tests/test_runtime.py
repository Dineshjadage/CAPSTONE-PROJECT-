"""Exercise the optional workflow runtime without model calls or credentials."""

from importlib.util import find_spec
from uuid import uuid4

import pytest

from precommitment.adapters.evoagentx import run_workflow
from precommitment.normalization import run_from_result


@pytest.mark.skipif(find_spec("evoagentx") is None, reason="requires the workflow extra")
def test_local_workflow(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")

    # Only skip an absent runtime. Broken transitive imports must fail the test.
    from evoagentx.core.base_config import Parameter
    from evoagentx.workflow import ActionGraph, WorkFlow, WorkFlowGraph
    from evoagentx.workflow.workflow_graph import WorkFlowNode
    from evoagentx.workflow.workflow_manager import WorkFlowManager

    class LocalAction(ActionGraph):
        llm_config: None = None

        def execute(self, text, **kwargs):
            return {"answer": text.upper()}

    class LocalManager(WorkFlowManager):
        llm: None = None

    node = WorkFlowNode(
        name="convert",
        description="Convert to uppercase",
        inputs=[Parameter(name="text", type="string", description="Input")],
        outputs=[Parameter(name="answer", type="string", description="Output")],
        action_graph=LocalAction(name="upper", description="Uppercase"),
    )
    graph = WorkFlowGraph(goal="Uppercase text", nodes=[node])
    workflow = WorkFlow(graph=graph, workflow_manager=LocalManager())
    run = run_workflow(workflow, {"text": "test"})
    assert run.succeeded
    assert run.output == {"answer": "TEST"}
    record = run_from_result(run, run_id=str(uuid4()))
    assert record.status == "success" and record.duration_ms == run.elapsed_ms
    assert "TEST" not in record.to_json()
