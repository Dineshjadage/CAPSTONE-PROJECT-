"""Read redacted traces. The standalone AWS check is read-only unless --send is used."""

import json
import math
import os
from datetime import datetime, timedelta, timezone
from http.client import HTTPException, HTTPSConnection
from urllib.parse import urlsplit
from uuid import UUID, uuid4

_HOST = "api.smith.langchain.com"
_AWS = "aws.api.smith.langchain.com"
_AGENT = "precommitment-impact-risk"
_TEST_NAME = "Capstone connection test"
_PATH = "/api/v2/runs/query"
_MAX_PAGE_BYTES = 2 * 1024 * 1024
_MAX_PAGES = 10
_SELECTS = (
    "ID", "PROJECT_ID", "TRACE_ID", "PARENT_RUN_IDS", "RUN_TYPE", "STATUS",
    "LATENCY_SECONDS", "PROMPT_TOKENS", "COMPLETION_TOKENS", "TOTAL_TOKENS", "TOTAL_COST",
)
RUN_TYPES = frozenset({"TOOL", "CHAIN", "LLM", "RETRIEVER", "EMBEDDING", "PROMPT", "PARSER"})
_STATUSES = {"SUCCESS", "ERROR", "PENDING", "INTERRUPTED", "CANCELLED"}


class TraceError(Exception):
    """A safe failure description without response text or credentials."""


class _RequestError(TraceError):
    def __init__(self, stage: str, status: int):
        self.status = status
        super().__init__(f"LangSmith {stage} failed (HTTP {status})")


def _uuid(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("Expected a UUID string")
    return str(UUID(value))


def _label(value: object, field: str, allowed: set[str] | frozenset[str], prefixes: tuple[str, ...]) -> str:
    """Normalize case and enum prefixes without exposing untrusted labels."""
    if not isinstance(value, str) or not value.isascii():
        raise TraceError(f"Missing or invalid {field}")
    label = value.strip().upper()
    for prefix in prefixes:
        if label.startswith(prefix):
            label = label.removeprefix(prefix)
            break
    if label not in allowed:
        raise TraceError(f"Unrecognized {field}")
    return label


def _redact(run: dict, project: str, trace: str) -> dict:
    # Rebuild from validated fields. Never copy arbitrary nested payloads.
    if _uuid(run["project_id"]) != project or _uuid(run["trace_id"]) != trace:
        raise TraceError("Run outside requested project or trace")
    parents = run.get("parent_run_ids")
    if parents is not None and not isinstance(parents, list):
        raise TraceError("Invalid parent IDs")
    result = {
        "id": _uuid(run["id"]),
        "trace_id": trace,
        "parent_run_ids": [_uuid(parent) for parent in parents or []],
        "run_type": _label(run.get("run_type"), "run_type", RUN_TYPES, ("RUN_TYPE_",)),
        "status": _label(run.get("status"), "status", _STATUSES, ("RUN_STATUS_", "STATUS_")),
    }
    for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
        value = run.get(field)
        if value is not None and (type(value) is not int or value < 0):
            raise TraceError("Invalid token count")
        result[field] = value
    for field in ("latency_seconds", "total_cost"):
        value = run.get(field)
        if value is not None and (
            type(value) not in (int, float) or value < 0 or not math.isfinite(value)
        ):
            raise TraceError("Invalid latency or cost")
        result[field] = value
    return result


def _request(host: str, path: str, api_key: str, body: dict | None = None) -> dict:
    stage = {"/runs": "submission", _PATH: "read-back"}.get(path, "project lookup")
    headers = {"x-api-key": api_key}
    workspace = os.getenv("LANGSMITH_WORKSPACE_ID", "").strip()
    if workspace:
        try:
            headers["x-tenant-id"] = _uuid(workspace)
        except ValueError:
            raise TraceError("Invalid LANGSMITH_WORKSPACE_ID") from None
    conn = HTTPSConnection(host, timeout=15)
    try:
        if body is None:
            conn.request("GET", path, headers=headers)
        else:
            headers["Content-Type"] = "application/json"
            conn.request("POST", path, body=json.dumps(body).encode(), headers=headers)
        with conn.getresponse() as response:
            if not 200 <= response.status < 300:
                raise _RequestError(stage, response.status)
            if path == "/runs":
                return {}  # Ingestion can return a plain-text acknowledgment.
            data = response.read(_MAX_PAGE_BYTES + 1)
            if len(data) > _MAX_PAGE_BYTES:
                raise TraceError("Trace page too large")
            return json.loads(data)
    except (OSError, HTTPException):
        raise TraceError(f"LangSmith {stage} connection failed") from None
    except (ValueError, RecursionError):
        raise TraceError(f"Invalid LangSmith {stage} data") from None
    finally:
        conn.close()


def collect_trace(trace_id: str, *, since: datetime) -> list[dict]:
    """Read a trace since a timezone-aware lower bound. Never return partial pages."""
    api_key = os.getenv("LANGSMITH_API_KEY", "").strip()
    if not api_key:
        raise TraceError("Set LANGSMITH_API_KEY")
    try:
        project = _uuid(os.getenv("LANGSMITH_PROJECT_ID", "").strip())
        trace = _uuid(trace_id)
    except ValueError:
        raise TraceError("Invalid LANGSMITH_PROJECT_ID or trace ID") from None
    if not isinstance(since, datetime) or since.utcoffset() is None:
        raise TraceError("A timezone-aware start time is required")

    endpoint = os.getenv("LANGSMITH_ENDPOINT", "https://" + _HOST).strip().rstrip("/")
    if endpoint not in ("https://" + _HOST, "https://" + _AWS):
        raise TraceError("Unsupported LANGSMITH_ENDPOINT")
    return _collect(endpoint.removeprefix("https://"), api_key, project, trace, since)


def validate_ancestry(runs: dict[str, dict], trace: str) -> None:
    """Validate complete root-to-parent paths after all pages have arrived."""
    if not runs:
        return
    if trace not in runs:
        raise TraceError("Trace root missing. Check the start time")
    if runs[trace]["parent_run_ids"]:
        raise TraceError("Trace root must have no parents")
    for run_id, run in runs.items():
        if run_id == trace:
            continue
        path = run["parent_run_ids"]
        if not path or path[0] != trace:
            raise TraceError("Invalid trace ancestry")
        # Each edge must shorten the path by one. This also rules out cycles.
        parent = runs.get(path[-1])
        if parent is None or parent["parent_run_ids"] != path[:-1]:
            raise TraceError("Incomplete or inconsistent trace ancestry")


def _collect(host: str, api_key: str, project: str, trace: str, since: datetime) -> list[dict]:
    body = {
        "project_ids": [project], "trace_id": trace,
        "min_start_time": since.astimezone(timezone.utc).isoformat(),
        "selects": list(_SELECTS), "page_size": 100, "include_subtree_usage": False,
    }
    runs = {}
    cursors = set()
    for _ in range(_MAX_PAGES):
        try:
            page = _request(host, _PATH, api_key, body)
            if not isinstance(page, dict) or "error" in page or not isinstance(page.get("items"), list):
                raise TraceError("Invalid trace page")
            for item in page["items"]:
                run = _redact(item, project, trace)
                if run["id"] in runs:
                    raise TraceError("Duplicate run in trace")
                runs[run["id"]] = run
            cursor = page.get("next_cursor")
            if cursor is None or cursor == "":
                validate_ancestry(runs, trace)
                return list(runs.values())
            if not isinstance(cursor, str) or cursor in cursors:
                raise TraceError("Invalid pagination cursor")
            cursors.add(cursor)
            body["cursor"] = cursor
        except TraceError:
            raise
        except (ValueError, KeyError, TypeError, OverflowError, RecursionError):
            raise TraceError("Malformed trace data") from None
    raise TraceError("Trace exceeds page limit")


def _project_from_url(value: str) -> str:
    """Extract only the project UUID. Never request the pasted URL."""
    url = urlsplit(value.strip())
    parts = url.path.strip("/").split("/")
    if (
        url.scheme != "https" or url.netloc != "aws.smith.langchain.com"
        or len(parts) < 7 or parts[0] != "o"
        or parts[2:6] != ["a", _AGENT, "projects", "p"]
    ):
        raise TraceError("Expected the AWS Local tracing URL for this agent. Nothing sent.")
    return _uuid(parts[6])


def _resolve_aws(api_key: str) -> str:
    path = f"/api/v1/sessions/resolutions?kind=AGENT&id={_AGENT}&environment=LOCAL"
    try:
        session = _request(_AWS, path, api_key)
        return _uuid(session["session_id"])
    except _RequestError as error:
        if error.status not in (400, 404):
            raise
        print(error)
    print("No trace sent. Copy the address from the agent's Local > Tracing page.")
    value = input("Paste the page URL here, or press Enter to cancel: ")
    if not value.strip():
        raise TraceError("Cancelled.")
    return _project_from_url(value)


def _connection_verified(runs: list[dict], trace: str, *, allow_pending: bool) -> bool:
    """Use the same success criteria for both connection checks."""
    if not runs and allow_pending:
        return False
    root = next((run for run in runs if run["id"] == trace), None)
    if not root or root["run_type"] != "CHAIN" or root["parent_run_ids"]:
        raise TraceError("Could not confirm the connection test root")
    if root["status"] == "PENDING" and allow_pending:
        return False
    if root["status"] != "SUCCESS":
        raise TraceError(f"Connection test status: {root['status']}")
    return True


def _verify_existing(api_key: str) -> None:
    """Find the prior connection test using only identifiers, then check its root."""
    project = _resolve_aws(api_key)
    since = datetime.now(timezone.utc) - timedelta(days=14)
    lookup = {
        "project_ids": [project], "min_start_time": since.isoformat(),
        "filter": f'name:"{_TEST_NAME}"', "is_root": True, "page_size": 1,
        "selects": ["ID", "PROJECT_ID", "TRACE_ID"],
    }
    page = _request(_AWS, _PATH, api_key, lookup)
    if not isinstance(page, dict) or "error" in page or not isinstance(page.get("items"), list):
        raise TraceError("Invalid connection test search response")
    if not page["items"]:
        raise TraceError("No test found in the last 14 days. Check Local > Tracing.")
    candidate = page["items"][0]
    trace = _uuid(candidate["trace_id"])
    if _uuid(candidate["project_id"]) != project or _uuid(candidate["id"]) != trace:
        raise TraceError("Unexpected project or root in connection test search")
    runs = _collect(_AWS, api_key, project, trace, since)
    _connection_verified(runs, trace, allow_pending=False)
    print("Verified. Read the existing Capstone connection test. No new trace sent.")


def _check_aws(api_key: str) -> None:
    """Send one synthetic trace on explicit request and verify it by its new UUID."""
    from time import sleep

    project = _resolve_aws(api_key)
    trace = str(uuid4())
    start = datetime.now(timezone.utc)
    payload = {
        # Basic POST /runs derives trace_id and dotted_order from the root ID.
        "id": trace, "session_id": project,
        "name": _TEST_NAME, "run_type": "chain",
        "inputs": {"test": "ping"}, "outputs": {"result": "pong"},
        "start_time": start.isoformat(), "end_time": datetime.now(timezone.utc).isoformat(),
    }
    _request(_AWS, "/runs", api_key, payload)
    print("Test submitted. Checking that the collector can read it...")
    for delay in (1, 2, 3, 5, 8):
        sleep(delay)
        runs = _collect(_AWS, api_key, project, trace, start - timedelta(minutes=5))
        if _connection_verified(runs, trace, allow_pending=True):
            print("Verified. Open LangSmith > Local > Tracing to see Capstone connection test.")
            return
    raise TraceError("Read-back unconfirmed. Check Local > Tracing before running again.")


def main(args: tuple[str, ...] = ()) -> int:
    import getpass
    import sys
    import warnings

    if tuple(args) not in ((), ("--send",)):
        print("Usage: python langsmith.py [--send]")
        return 2
    action = "Send one new ping/pong trace" if args else "Read the existing test only"
    print(f"Connection check v4: {action} ({_AGENT}, AWS US, local).")
    print("Press Enter without a key to cancel. The key is not saved.")
    if not sys.stdin.isatty():
        print("Open this file in a terminal to enter the key privately.")
        return 1
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", getpass.GetPassWarning)
            key = getpass.getpass("LangSmith API key (hidden): ").strip()
        if not key:
            return 1
        if args:
            _check_aws(key)
        else:
            _verify_existing(key)
        return 0
    except TraceError as error:
        print(error)
    except (EOFError, KeyboardInterrupt, getpass.GetPassWarning):
        print("Cancelled.")
    except (OSError, HTTPException, KeyError, TypeError, ValueError, RecursionError):
        print("Could not verify the connection. Check your network and LangSmith workspace.")
    return 1


if __name__ == "__main__":
    import sys

    exit_code = main(tuple(sys.argv[1:]))
    try:
        input("Press Enter to close.")
    except (EOFError, KeyboardInterrupt):
        pass
    raise SystemExit(exit_code)
