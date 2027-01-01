"""Read one LangSmith trace without collecting prompts, outputs or free text."""

import json
import math
import os
from datetime import datetime, timezone
from http.client import HTTPException, HTTPSConnection
from uuid import UUID

_HOST = "api.smith.langchain.com"
_PATH = "/api/v2/runs/query"
_MAX_PAGE_BYTES = 2 * 1024 * 1024
_MAX_PAGES = 10
_SELECTS = (
    "ID", "PROJECT_ID", "TRACE_ID", "PARENT_RUN_IDS", "RUN_TYPE", "STATUS",
    "LATENCY_SECONDS", "PROMPT_TOKENS", "COMPLETION_TOKENS", "TOTAL_TOKENS", "TOTAL_COST",
)
_TYPES = {"TOOL", "CHAIN", "LLM", "RETRIEVER", "EMBEDDING", "PROMPT", "PARSER"}
_STATUSES = {"SUCCESS", "ERROR", "PENDING", "INTERRUPTED", "CANCELLED"}


class TraceError(Exception):
    """A safe failure description without response text or credentials."""


def _uuid(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError("Expected a UUID string")
    return str(UUID(value))


def _redact(run: dict, project: str, trace: str) -> dict:
    # Rebuild from validated fields. Never copy arbitrary nested payloads.
    if _uuid(run["project_id"]) != project or _uuid(run["trace_id"]) != trace:
        raise TraceError("Run outside requested project or trace")
    if run["run_type"] not in _TYPES or run["status"] not in _STATUSES:
        raise TraceError("Unrecognized run type or status")
    parents = run.get("parent_run_ids")
    if parents is not None and not isinstance(parents, list):
        raise TraceError("Invalid parent IDs")
    result = {
        "id": _uuid(run["id"]),
        "trace_id": trace,
        "parent_run_ids": [_uuid(parent) for parent in parents or []],
        "run_type": run["run_type"],
        "status": run["status"],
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


def _query(body: dict, api_key: str) -> dict:
    conn = HTTPSConnection(_HOST, timeout=15)
    try:
        headers = {"x-api-key": api_key, "Content-Type": "application/json"}
        conn.request("POST", _PATH, body=json.dumps(body).encode(), headers=headers)
        with conn.getresponse() as response:
            if response.status != 200:
                raise TraceError(f"LangSmith query failed (HTTP {response.status})")
            data = response.read(_MAX_PAGE_BYTES + 1)
            if len(data) > _MAX_PAGE_BYTES:
                raise TraceError("Trace page too large")
            return json.loads(data)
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

    body = {
        "project_ids": [project], "trace_id": trace,
        "min_start_time": since.astimezone(timezone.utc).isoformat(),
        "selects": list(_SELECTS), "page_size": 100, "include_subtree_usage": False,
    }
    runs = {}
    cursors = set()
    for _ in range(_MAX_PAGES):
        try:
            page = _query(body, api_key)
            if not isinstance(page, dict) or "error" in page or not isinstance(page.get("items"), list):
                raise TraceError("Invalid trace page")
            for item in page["items"]:
                run = _redact(item, project, trace)
                if run["id"] in runs:
                    raise TraceError("Duplicate run in trace")
                runs[run["id"]] = run
            cursor = page.get("next_cursor")
            if cursor is None or cursor == "":
                if runs and trace not in runs:
                    raise TraceError("Trace root missing. Check the start time")
                return list(runs.values())
            if not isinstance(cursor, str) or cursor in cursors:
                raise TraceError("Invalid pagination cursor")
            cursors.add(cursor)
            body["cursor"] = cursor
        except TraceError:
            raise
        except (ValueError, KeyError, TypeError, OverflowError, RecursionError):
            raise TraceError("Malformed trace data") from None
        except (OSError, HTTPException):
            raise TraceError("LangSmith connection failed") from None
    raise TraceError("Trace exceeds page limit")
