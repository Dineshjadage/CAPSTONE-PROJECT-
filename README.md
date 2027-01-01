# Pre-Commitment Impact & Risk Prediction for Self-Evolving Multi-Agent Workflows

A final-year capstone project that predicts the impact and risk of proposed changes to self-evolving multi-agent workflows before they are committed. The system combines historical execution evidence, machine learning and explainable decision-making to support safer workflow evolution.

## Technology stack

EvoAgentX is the initial multi-agent framework under test, Ollama provides local LLM execution, and LangSmith provides tracing infrastructure. These are external dependencies. The prediction, risk assessment, decision engine and validation layer are the project's own development.

## Run the current milestones

From the repository root on Windows, run `py scripts/setup_workflow.py`.
On Linux or macOS, run `python3 scripts/setup_workflow.py`. This installs
the optional CPU workflow dependencies into a separate Python 3.12 environment
and runs the tests. The first run needs internet access and several GB of
free space. Your default Python can stay on 3.14.

For the lightweight install, Ollama checks or standalone LangSmith check,
see the [setup and verification guide](docs/PROGRESS.md).

## Scope

Given a proposed workflow change and historical execution evidence, estimate changes in quality, latency, resource usage and reliability; estimate regression, failure and cascade risk; then explain an ACCEPT, MODIFY or REJECT recommendation. Validate candidates in isolation before committing changes and preserve rollback versions.

## 30-day implementation plan (29 Dec 2026 – 27 Jan 2027)

Each day has a meaningful, reviewable deliverable. Existing Phase-I prototype code should be imported and reconciled when the team provides it; do not recreate working components unnecessarily.

| Day | Date | Planned deliverable |
|---:|---|---|
| 1 | Dec 29 | Define scope, roadmap and acceptance criteria |
| 2 | Dec 30 | Repository structure, packaging, environment example, gitignore, test setup |
| 3 | Dec 31 | EvoAgentX adapter, pinned compatible dependency and execution result handling |
| 4 | Jan 1 | Ollama configuration and health checks; distinguish tokens from API cost |
| 5 | Jan 2 | LangSmith trace collection adapter with offline fixtures and redaction |
| 6 | Jan 3 | Normalize run, trace, span, agent, tool and memory telemetry schemas |
| 7 | Jan 4 | Structured logging, error categorization, retry and observability tests |
| 8 | Jan 5 | Workflow version snapshots, graph validation, hashes and rollback metadata |
| 9 | Jan 6 | Proposed change representation and graph/prompt/model/tool/memory diff |
| 10 | Jan 7 | Benchmark task registry and reproducible train/dev/test splits |
| 11 | Jan 8 | Software-engineering evaluation and isolated code execution interface |
| 12 | Jan 9 | Paired baseline/candidate experiment runner with repetitions and controls |
| 13 | Jan 10 | Real evolution proposal adapter (SEW/TextGrad or AFlow, based on compatibility) |
| 14 | Jan 11 | Label generation: quality, latency, resource usage, reliability and risk |
| 15 | Jan 12 | Dataset export, missing-value handling and dataset audit |
| 16 | Jan 13 | Pre-decision feature extraction; leakage and schema tests |
| 17 | Jan 14 | Regression baseline and Random Forest impact training pipeline |
| 18 | Jan 15 | Logistic baseline and Random Forest risk training pipeline |
| 19 | Jan 16 | Grouped evaluation, model metrics, uncertainty and model versioning |
| 20 | Jan 17 | Decision policy, configurable thresholds, reasons and abstention |
| 21 | Jan 18 | Explanation and modification suggestions; decision unit tests |
| 22 | Jan 19 | Pre-commitment controller, validation gate and rollback |
| 23 | Jan 20 | Feedback store, predicted-versus-actual evaluation and retraining interface |
| 24 | Jan 21 | PostgreSQL schema and persistence layer |
| 25 | Jan 22 | FastAPI endpoints, request validation and integration tests |
| 26 | Jan 23 | React/Vite dashboard shell and workflow/trace views |
| 27 | Jan 24 | Change proposal, impact/risk prediction and decision screens |
| 28 | Jan 25 | Experiment comparison, model evaluation and feedback views |
| 29 | Jan 26 | End-to-end tests, security checks, failure recovery and performance review |
| 30 | Jan 27 | Documentation, setup guide, reproducible demo and release readiness review |

## Acceptance criteria

- External dependencies are not vendored or recreated.
- A proposed change is represented separately from the active workflow.
- The prediction inputs contain only information available before candidate execution.
- Actual outcomes come from controlled paired runs, not fabricated experimental results.
- Unknown cost or missing telemetry is distinguished from measured zero.
- Failed runs are retained and clearly labeled.
- Candidate execution is isolated, bounded and cannot access production credentials.
- Predictions distinguish uncertainty and insufficient evidence from low risk.
- Decisions are explainable, configurable and validated before activation.
- Tests and documentation distinguish mocked/offline demonstrations from live experiments.

## Development rules

Commit meaningful implementation and tests each day. Never commit API keys, environment secrets, private traces, personal data or generated datasets without permission. Do not report model performance or live integration as verified unless actual tests support it. Preserve existing team work and do not overwrite unrelated changes. If the prototype or runtime access is missing, continue with tested offline interfaces and clearly document the blocker.

The 30-day target is a working MVP; research-grade model accuracy depends on collecting representative labelled data and validating it on unseen tasks and workflow changes.
