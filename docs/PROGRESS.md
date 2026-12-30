# Development progress

## Milestone 1
Scope, roadmap and official title established in README.

## Milestone 2 — 29 December 2026
Added a minimal Python package, development dependency declaration, pytest smoke test, environment template and ignore rules. Local smoke test: 1 passed. External integrations are intentionally deferred to their respective milestones.

Setup (Python 3.10+): create and activate a virtual environment, then run:
```sh
python -m pip install -e ".[dev]"
python -m pytest -q
```

The Phase-I presentation describes an existing runner, monitoring, common schema and feature extraction; its source is not present in this repository. Reconcile that source when supplied rather than replacing working modules. No live integrations or research metrics are claimed.

## Milestone 3 — 30 December 2026

The workflow adapter is optional. The base development install runs 17 unit
tests and skips the runtime test. To exercise the runtime, use a fresh Python
3.12 environment. The framework imports its tools, retrieval and benchmark
modules at startup, so this extra includes large dependencies such as PyTorch.

For a CPU installation with uv, run these commands from the repository root.

```sh
uv pip install --torch-backend cpu -e ".[dev,workflow]"
uv pip check
python -m pytest -q
```

With pip, use `python -m pip install -e ".[dev,workflow]"` and
`python -m pip check` before testing. PyTorch's default Linux build may
download GPU libraries. No Docker daemon, model server or API key is required
for the local test.

```python
from precommitment.adapters.evoagentx import run_workflow

# Supply a configured WorkFlow and inputs matching its graph.
run = run_workflow(workflow, inputs)
if run.succeeded:
    output = run.output
else:
    print(run.error, run.elapsed_ms)
```

Each call copies inputs before execution and snapshots the returned data so
later changes to the workflow's dictionaries do not affect earlier results.
Unreadable response fields and uncopyable outputs produce `invalid_response`.
A successful result can have no output. Failures distinguish a reported
failure, an exception and an invalid response.
The adapter omits error text and tracebacks. Treat outputs
and external runtime logs as private. This wrapper does not sandbox execution.

The runtime test executes a single local action through the framework and
checks the returned text. It can detect missing imports and incompatible
runtime versions. It does not exercise a live model or measure model quality.

Next milestone covers local model configuration and health checks.
