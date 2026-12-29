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

Next: milestone 3, EvoAgentX adapter.
