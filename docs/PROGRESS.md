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

Added an optional adapter for a configured workflow. Install the pinned runtime
with `python -m pip install -e ".[dev,workflow]"`. The base package and offline
tests do not require this extra.

```python
from precommitment.adapters.evoagentx import run_workflow

# Supply a configured WorkFlow and inputs matching its graph.
run = run_workflow(workflow, inputs)
if run.succeeded:
    output = run.output
else:
    print(run.error, run.elapsed_ms)
```

Each call runs once and copies inputs before execution. A successful result can
have no output. Failures distinguish a reported failure, an exception and an
invalid response. The adapter omits error text and tracebacks. Treat outputs
and external runtime logs as private. This wrapper does not sandbox execution.

Checked the execute signature and result fields against the published 0.1.4
wheel. All 13 offline tests passed and the package built successfully.
Live execution with a configured graph and model remains unverified.

Next milestone covers local model configuration and health checks.
