"""Offline tests. No credentials, cloud calls or captured user traces."""

import json
from datetime import datetime, timedelta, timezone
from http.client import IncompleteRead
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from precommitment.adapters import langsmith as adapter

PROJECT = "00000000-0000-4000-8000-000000000001"
TRACE = "00000000-0000-4000-8000-000000000002"
SINCE = datetime(2027, 1, 1, 6, tzinfo=timezone(timedelta(hours=5, minutes=30)))


@pytest.fixture
def pages():
    path = Path(__file__).parent / "fixtures" / "langsmith.json"
    return json.loads(path.read_text(encoding="utf-8"))


def response(page, status=200):
    reply = MagicMock()
    reply.__enter__.return_value = reply
    reply.status = status
    reply.read.return_value = json.dumps(page).encode()
    return reply


@pytest.fixture(autouse=True)
def connection(monkeypatch, pages):
    monkeypatch.setenv("LANGSMITH_PROJECT_ID", PROJECT)
    monkeypatch.setenv("LANGSMITH_API_KEY", "SYNTHETIC_PRIVATE credential")
    factory = MagicMock()
    factory.return_value.getresponse.side_effect = [response(page) for page in pages]
    monkeypatch.setattr(adapter, "HTTPSConnection", factory)
    return factory


def test_query_selects_safe_fields_and_redacts_unexpected_data(connection):
    runs = adapter.collect_trace(TRACE, since=SINCE)
    assert len(runs) == 2
    child, root = runs
    assert child["parent_run_ids"] == [root["id"]] == [TRACE]
    assert child["status"] == "ERROR" and root["status"] == "SUCCESS"
    assert child["latency_seconds"] == 0.125 and child["total_tokens"] == 10
    assert child["completion_tokens"] == 0 and root["completion_tokens"] is None
    assert child["total_cost"] is None and root["total_cost"] == 0
    assert "SYNTHETIC_PRIVATE" not in json.dumps(runs)
    connection.assert_called_with("api.smith.langchain.com", timeout=15)
    requests = connection.return_value.request.call_args_list
    assert len(requests) == connection.return_value.close.call_count == 2
    for i, request in enumerate(requests):
        assert request.args == ("POST", "/api/v2/runs/query")
        assert request.kwargs["headers"]["x-api-key"] == "SYNTHETIC_PRIVATE credential"
        body = json.loads(request.kwargs["body"])
        assert body["project_ids"] == [PROJECT] and body["trace_id"] == TRACE
        assert body["min_start_time"] == "2027-01-01T00:30:00+00:00"
        assert body.get("cursor") == ("fixture-next" if i else None)
        assert body["include_subtree_usage"] is False
        assert set(body["selects"]) == {
            "ID", "TRACE_ID", "PROJECT_ID", "RUN_TYPE", "PARENT_RUN_IDS",
            "STATUS", "LATENCY_SECONDS", "TOTAL_COST", "PROMPT_TOKENS",
            "COMPLETION_TOKENS", "TOTAL_TOKENS",
        }


@pytest.mark.parametrize("setting", ["LANGSMITH_API_KEY", "LANGSMITH_PROJECT_ID"])
def test_missing_configuration_never_connects(setting, connection, monkeypatch):
    monkeypatch.delenv(setting)
    with pytest.raises(adapter.TraceError):
        adapter.collect_trace(TRACE, since=SINCE)
    connection.assert_not_called()


@pytest.mark.parametrize("trace, since", [("invalid", SINCE), (TRACE, SINCE.replace(tzinfo=None))])
def test_invalid_request_never_connects(trace, since, connection):
    with pytest.raises(adapter.TraceError):
        adapter.collect_trace(trace, since=since)
    connection.assert_not_called()


def test_empty_query_is_distinct_from_failure(connection):
    connection.return_value.getresponse.side_effect = [response({"items": []})]
    assert adapter.collect_trace(TRACE, since=SINCE) == []


@pytest.mark.parametrize("field, bad", [
    ("project_id", TRACE), ("trace_id", PROJECT), ("id", "SYNTHETIC_PRIVATE"),
    ("parent_run_ids", ["SYNTHETIC_PRIVATE"]), ("parent_run_ids", TRACE),
    ("status", "SYNTHETIC_PRIVATE"), ("run_type", "SYNTHETIC_PRIVATE"),
    ("total_tokens", True), ("completion_tokens", -1), ("prompt_tokens", 3.2),
    ("latency_seconds", float("inf")), ("total_cost", float("nan")), ("total_cost", -1),
])
def test_rejects_foreign_or_malformed_runs(field, bad, connection, pages):
    pages[0]["items"][0][field] = bad
    connection.return_value.getresponse.side_effect = [response(p) for p in pages]
    with pytest.raises(adapter.TraceError) as caught:
        adapter.collect_trace(TRACE, since=SINCE)
    assert "SYNTHETIC_PRIVATE" not in str(caught.value)


@pytest.mark.parametrize("failure", [
    TimeoutError("SYNTHETIC_PRIVATE"), IncompleteRead(b"SYNTHETIC_PRIVATE"),
    response({"error": "SYNTHETIC_PRIVATE"}, 403), response({"items": "invalid"}),
])
def test_later_failure_discards_partial_result(failure, pages, connection):
    connection.return_value.getresponse.side_effect = [response(pages[0]), failure]
    with pytest.raises(adapter.TraceError) as caught:
        adapter.collect_trace(TRACE, since=SINCE)
    assert "SYNTHETIC_PRIVATE" not in str(caught.value)
    assert connection.return_value.close.call_count == 2


def test_pagination_loop_is_bounded(connection):
    page = {"items": [], "next_cursor": "same"}
    connection.return_value.getresponse.side_effect = [response(page), response(page)]
    with pytest.raises(adapter.TraceError, match="cursor"):
        adapter.collect_trace(TRACE, since=SINCE)


def test_repeated_run_rejected(connection, pages):
    connection.return_value.getresponse.side_effect = [response(pages[0]), response(pages[0])]
    with pytest.raises(adapter.TraceError, match="Duplicate"):
        adapter.collect_trace(TRACE, since=SINCE)


def test_missing_root_rejected(connection, pages):
    del pages[0]["next_cursor"]
    connection.return_value.getresponse.side_effect = [response(pages[0])]
    with pytest.raises(adapter.TraceError, match="root"):
        adapter.collect_trace(TRACE, since=SINCE)


def test_collection_limits(monkeypatch):
    monkeypatch.setattr(adapter, "_MAX_PAGES", 1)
    with pytest.raises(adapter.TraceError, match="page limit"):
        adapter.collect_trace(TRACE, since=SINCE)
    monkeypatch.setattr(adapter, "_MAX_PAGE_BYTES", 1)
    with pytest.raises(adapter.TraceError, match="too large"):
        adapter.collect_trace(TRACE, since=SINCE)
