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

The workflow adapter is optional. The base development install skips the
runtime test. Use Python 3.12 for the full workflow. The current framework
requires FAISS 1.8.0.post1 and NumPy 1.x. These and the pinned PyArrow
version lack Windows CPython 3.14 wheels. The standalone LangSmith check
and base package still work independently of those dependencies.

### Automated workflow setup

From the repository root on Windows, run the following command in PowerShell.

```powershell
py scripts/setup_workflow.py
```

On Linux or macOS use `python3 scripts/setup_workflow.py`. The script uses
uv, installing it temporarily if needed. It finds or downloads Python 3.12,
creates or reuses `.venv-workflow`, installs the CPU workflow dependencies,
checks them and runs the tests. Allow several GB for the first installation.
The script leaves the system interpreter unchanged and stops if an existing
environment has the wrong Python version. No credentials are needed.

For later runs in VS Code, select `.venv-workflow\Scripts\python.exe` on
Windows or `.venv-workflow/bin/python` on Linux or macOS.

### Manual installation in an activated Python 3.12 environment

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

## Milestone 4 — 31 December 2026

The local Ollama adapter checks whether the selected model appears in the
server inventory. It requires only the base installation. The optional workflow
extra also includes SOCKS support for environments where the framework imports
the Ollama SDK with an HTTPX proxy configured.

### Check a local model

Start the local service and choose a model from `ollama list`. Set the process
environment directly. The adapter does not automatically load a .env file.

```powershell
$env:OLLAMA_MODEL = "your-model:tag"
python -m precommitment.adapters.ollama
```

On Linux or macOS, use `export OLLAMA_MODEL="your-model:tag"` before the same
Python command. The default endpoint is `http://localhost:11434`.
`OLLAMA_BASE_URL` accepts a local HTTP origin on localhost, 127.0.0.1 or
[::1]. `OLLAMA_TIMEOUT_SECONDS` sets the socket timeout, default 10 seconds,
with a maximum of 300 seconds.

| Exit code | Status | Meaning |
|---|---|---|
| 0 | ready | The selected model is listed. An omitted tag means latest. |
| 1 | model_missing | The server responded but the selected model was absent. |
| 1 | timeout, unreachable | The service timed out or could not be reached. |
| 1 | http_error, invalid_response | The inventory request failed or returned unusable data. |
| 2 | invalid_config | Check the model, URL and timeout settings. |

The check requests only `GET /api/tags`. It never pulls a model or sends a
prompt. Model matching ignores case and fills in the default registry
(`registry.ollama.ai`), namespace (`library`) and tag (`latest`) when omitted.
Different registries, namespaces and tags remain distinct. A listed model
still needs a separate inference test.

### Record usage

Pass the final decoded generation response to
`OllamaUsage.from_response(response)` from `precommitment.adapters.ollama`.
Input and output counts come from `prompt_eval_count` and `eval_count`.
Missing counts stay unknown, and the total requires both counts. Duration
is in nanoseconds. API cost stays unknown even when counters are zero.
Partial records, failures and invalid counters raise `ValueError`. The parser
also rejects model load and unload responses even when they report completion.
The usage record excludes prompt and response text.

Offline tests use a loopback HTTP fixture and synthetic response fields.

### Live verification — 31 December 2026

A separate local check used Ollama 0.40.26 and `smollm2:135m-instruct-q4_K_M`.
Five spellings of the installed model passed the inventory check and generated
text. Four unavailable names returned `model_missing`, consistent with
`/api/show`. Streaming and non-streaming generation both returned usable final
token counts. The parser rejected intermediate chunks and real load and
unload responses. This check covers the adapter with one local model and
does not evaluate model quality or a full multi-agent workflow.

## Milestone 5 — 1 January 2027

The read-only adapter collects existing runs from one LangSmith Cloud project
and trace. It uses the [v2 run query](https://docs.langchain.com/langsmith/export-traces)
on `api.smith.langchain.com` by default. For an AWS US workspace set
`LANGSMITH_ENDPOINT=https://aws.api.smith.langchain.com`. The collector accepts
only these two HTTPS origins. Calling `collect_trace` never uploads traces or
writes files. The SDK is optional.

### Check the AWS US connection on Windows

With Python 3.10 or later, download `src/precommitment/adapters/langsmith.py`
and double-click the file, or run `py langsmith.py` from its folder.
This standalone check is for agent `precommitment-impact-risk` in its Local
environment. No package installation or environment file is required.

Connection check v4 is read-only by default. Enter a personal access token
for the agent's workspace at the hidden prompt. An empty entry cancels.
The script searches for a root named `Capstone connection test` from the last
14 days and requests only identifiers during discovery. It then reads that
trace through the collector. It reports `Verified` only for a successful
chain root in the expected project. It never saves the key or automatically
creates a trace if lookup fails.

For an initial setup with no existing test, run `py langsmith.py --send`
to submit one synthetic ping/pong trace. Both modes require a successful
chain root with no parents. The script retries reads up to five times
while the new trace is absent or pending. It submits only once.
If submission succeeded but verification failed, rerun
without `--send` to avoid duplicate submissions.

If project lookup returns 400 or 404, copy the agent's Local → Tracing URL
into the terminal when asked. The script extracts the project UUID locally.
For a key with access to multiple workspaces, set `LANGSMITH_WORKSPACE_ID`
to the workspace UUID. The collector normalizes case and recognized enum
prefixes. Unknown labels fail with the field name only.

### Offline verification

Run `python -m pytest -q tests/test_langsmith.py` with the development install.
The tests replace the HTTPS connection and use two synthetic pages, including
a failed child run and unexpected private fields. No credentials are needed.

### Read an existing trace

Set `LANGSMITH_API_KEY` and `LANGSMITH_PROJECT_ID` in the process environment.
Use the project UUID, separate from the `LANGSMITH_PROJECT` display name.
Leave `LANGSMITH_TRACING=false` to keep automatic tracing off. Call `collect_trace` to request runs. Supply a trace UUID and a timezone-aware
lower bound at or before the root run started.

```python
from datetime import datetime, timedelta, timezone
from precommitment.adapters.langsmith import collect_trace

# For a trace that started in the past day
runs = collect_trace(trace_id, since=datetime.now(timezone.utc) - timedelta(days=1))
```

The collector requests only IDs, ancestry, run type, status, latency, token
counts and estimated cost. It checks project and trace IDs on every run,
then rebuilds each result from validated fields. It drops the project ID,
prompts, outputs, names, tags, metadata and error text. Run IDs remain
linkable, so keep results private. Missing measurements stay unknown.
A zero remains zero. Subtree usage aggregation is disabled.

After the last page, the collector validates each path from the root to
the direct parent, even when children arrived on earlier pages. Missing
ancestors, extra roots, cycles and inconsistent paths raise `TraceError`.
An empty list means no matching runs in the time window. A query failure,
duplicate run, missing root in a nonempty result or invalid page raises
`TraceError` without returning earlier pages. Requests use a 15-second
socket timeout, 100 runs per page, at most 10 pages and 2 MiB per page.

The offline request and pagination checks matched LangSmith Python SDK
0.18.4 using a mock transport. The AWS resolution, submission and read-back
requests were also checked against that SDK with mocked responses.

### Live verification — 1 January 2027

On Windows, version 2 submitted a synthetic connection test to LangSmith
AWS US but rejected a label during read-back. After the parser update,
version 3 authenticated and confirmed that the existing test had a successful
chain root in the Local environment. The read-only check sent no new trace.
This verifies the connection and retrieval of one synthetic run. Tracing a
complete multi-agent workflow remains untested.

## Milestone 6 — 2 January 2027

The shared telemetry schema records a completed workflow and its observed
steps. It uses the standard library and works with the base install.

| Record | Meaning |
|---|---|
| `Run` | One execution with its own UUID, outcome, elapsed time, safe error code and optional trace |
| `Trace` | One connected tree of spans with a single root |
| `Span` | One operation with a UUID, parent link, kind, source, status, duration and usage |
| `AgentSpan` | An agent invocation with a stable agent UUID |
| `ToolSpan` | A tool call with an optional tool UUID when identity is available |
| `MemorySpan` | A memory operation with a store UUID and optional item count |

Use canonical lowercase UUID strings. Supply the same component ID across
repeated invocations and a fresh span ID for each call. A trace rejects
duplicates, missing parents, cycles and multiple roots. Its spans appear
in breadth-first order with siblings sorted by ID. This order carries no
timing information. Child failures remain visible even if the workflow
recovers and succeeds.

### Convert a recorded execution

Given a workflow `result` and redacted `rows` from `collect_trace` for that
same execution, create a versioned JSON record in memory.

```python
from uuid import uuid4
from precommitment.normalization import run_from_result, trace_from_langsmith

trace = trace_from_langsmith(rows)
run = run_from_result(result, run_id=str(uuid4()), trace=trace)
record_json = run.to_json()
```

An empty query produces `None`. The caller associates a trace with its
workflow. The converter keeps LangSmith chains and retrievers as reported.
Record agent and memory operations explicitly when their identities are
known. For local generations, pass the final `OllamaUsage` to
`span_from_ollama(usage, span_id=span_id, parent_id=parent_id)`.

Durations use milliseconds. Token counts and USD costs stay separate.
Unknown measurements serialize as `null`, and measured zeros remain zero.
Do not add overlapping parent and child durations or count a generation
twice when both adapters observed it. Schema version 1 excludes raw inputs,
outputs, memory contents and exception messages. Keep the linkable IDs private.

Run `python -m pytest -q tests/test_telemetry.py` for offline checks.
On 2 January, the Python 3.12 workflow suite passed 187 tests from both
source and the installed wheel. A separate two-step local workflow used
SmolLM2 through Ollama in streaming and non-streaming modes. Both records
matched the final token counts and durations and excluded the prompt and
answer. LangSmith conversions used synthetic pages. Live end-to-end cloud
tracing remains unverified.

The next milestone covers structured logging, error categories and retries.
