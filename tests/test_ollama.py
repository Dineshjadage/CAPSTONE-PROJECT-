"""Offline inventory and generation fixtures. No models or user traces required."""

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread
from unittest.mock import patch

import pytest

from precommitment.adapters.ollama import OllamaConfig, OllamaUsage, check_health, main


def test_settings_from_environment():
    assert OllamaConfig.from_env({"OLLAMA_MODEL": " local "}) == OllamaConfig("local")
    config = OllamaConfig.from_env({
        "OLLAMA_MODEL": "local:small",
        "OLLAMA_BASE_URL": "http://[::1]:9000/",
        "OLLAMA_TIMEOUT_SECONDS": "2.5",
    })
    assert config == OllamaConfig("local:small", "http://[::1]:9000/", 2.5)


@pytest.mark.parametrize("override", [
    {"OLLAMA_MODEL": "  "}, {"OLLAMA_MODEL": "bad name"},
    {"OLLAMA_BASE_URL": "http://example.org"},
    {"OLLAMA_BASE_URL": "http://user:secret@localhost"},
    {"OLLAMA_BASE_URL": "http://localhost:65536"},
    {"OLLAMA_BASE_URL": "http://localhost/api"},
    {"OLLAMA_BASE_URL": "http://localhost?token=private"},
    {"OLLAMA_TIMEOUT_SECONDS": "abc"}, {"OLLAMA_TIMEOUT_SECONDS": "nan"},
    {"OLLAMA_TIMEOUT_SECONDS": "0"}, {"OLLAMA_TIMEOUT_SECONDS": "301"},
])
def test_rejects_invalid_configuration(override):
    with pytest.raises(ValueError):
        OllamaConfig.from_env({"OLLAMA_MODEL": "local", **override})


@pytest.fixture(scope="module")
def server():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/api/tags":
                self.send_error(404)
                return
            self.send_response(self.server.status)
            self.end_headers()
            self.wfile.write(self.server.body)

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as httpd:
        thread = Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            yield httpd
        finally:
            httpd.shutdown()
            thread.join()


@pytest.mark.parametrize("model, payload, expected", [
    ("local", {"models": [{"name": "local:latest"}]}, "ready"),
    ("local:small", {"models": [{"model": "local:small"}]}, "ready"),
    ("local", {"models": [{"name": "local:small"}]}, "model_missing"),
    ("local:large", {"models": [{"name": "local:latest"}]}, "model_missing"),
    ("local", {"models": []}, "model_missing"),
    ("smollm2:q4_k_m", {"models": [{"name": "smollm2:Q4_K_M"}]}, "ready"),
    ("library/local", {"models": [{"name": "local:latest"}]}, "ready"),
    ("registry.ollama.ai/library/local:small", {"models": [{"name": "local:small"}]}, "ready"),
    ("local", {"models": [{"model": "REGISTRY.OLLAMA.AI/Library/LOCAL:Latest"}]}, "ready"),
    ("team/local", {"models": [{"name": "registry.ollama.ai/team/local"}]}, "ready"),
    ("team/local", {"models": [{"name": "local"}]}, "model_missing"),
    ("other.test/library/local", {"models": [{"name": "local"}]}, "model_missing"),
    ("host:5000/team/local", {"models": [{"name": "host:5000/team/local:latest"}]}, "ready"),
    ("library/local:large", {"models": [{"name": "local:small"}]}, "model_missing"),
    ("local", {"models": [None]}, "invalid_response"),
    ("local", {"models": [{}]}, "invalid_response"),
    ("local", {"models": "local"}, "invalid_response"),
    ("local", {"error": "private", "models": []}, "invalid_response"),
])
def test_inventory(server, model, payload, expected):
    server.status = 200
    server.body = json.dumps(payload).encode()
    config = OllamaConfig(model, f"http://127.0.0.1:{server.server_port}")
    assert check_health(config) == expected


@pytest.mark.parametrize("status, expected", [(200, "invalid_response"), (503, "http_error")])
def test_bad_server_response(server, status, expected):
    server.status = status
    server.body = b"private, not JSON"
    assert check_health(OllamaConfig("local", f"http://127.0.0.1:{server.server_port}")) == expected


@pytest.mark.parametrize("error, expected", [(TimeoutError, "timeout"), (ConnectionRefusedError, "unreachable")])
def test_connection_errors(error, expected):
    with patch("http.client.HTTPConnection.request", side_effect=error):
        assert check_health(OllamaConfig("local")) == expected


def test_health_command(server, monkeypatch, capsys):
    monkeypatch.setenv("OLLAMA_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("OLLAMA_TIMEOUT_SECONDS", "2")
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    assert main() == 2
    monkeypatch.setenv("OLLAMA_MODEL", "local")
    server.status = 200
    server.body = b'{"models": []}'
    assert main() == 1
    server.body = b'{"models": [{"name": "local"}]}'
    assert main() == 0
    assert capsys.readouterr().out.splitlines() == ["invalid_config", "model_missing", "ready"]


def test_token_usage_does_not_imply_billing():
    usage = OllamaUsage.from_response({
        "done": True, "prompt_eval_count": 12, "eval_count": 3,
        "total_duration": 2000000, "response": "private",
    })
    assert usage.total_tokens == 15
    assert usage.total_duration_ns == 2000000
    assert usage.api_cost_usd is None
    assert "private" not in repr(usage)


def test_missing_counts_are_distinct_from_zero():
    usage = OllamaUsage.from_response({"done": True, "eval_count": 0})
    assert usage.output_tokens == 0
    assert usage.input_tokens is usage.total_tokens is usage.total_duration_ns is None
    zero = OllamaUsage.from_response({"done": True, "eval_count": 0, "prompt_eval_count": 0})
    assert zero.total_tokens == 0 and zero.api_cost_usd is None


@pytest.mark.parametrize("payload", [
    [], {}, {"done": False}, {"done": True, "error": "private"},
    {"done": True, "prompt_eval_count": -1}, {"done": True, "eval_count": True},
    {"done": True, "total_duration": 1.2}, {"done": True, "eval_count": "3"},
])
def test_partial_failed_or_malformed_usage_is_rejected(payload):
    with pytest.raises(ValueError):
        OllamaUsage.from_response(payload)


def test_oversized_inventory_is_rejected(server, monkeypatch):
    monkeypatch.setattr("precommitment.adapters.ollama._MAX_BODY", 10)
    server.status = 200
    server.body = b'{"models": []}'
    config = OllamaConfig("local", f"http://127.0.0.1:{server.server_port}")
    assert check_health(config) == "invalid_response"


@pytest.mark.parametrize("reason", ["load", "unload"])
def test_model_management_is_not_generation(reason):
    with pytest.raises(ValueError):
        OllamaUsage.from_response({"done": True, "done_reason": reason, "response": ""})


@pytest.mark.parametrize("reason", ["stop", "length"])
def test_generation_can_finish_without_all_counters(reason):
    usage = OllamaUsage.from_response({"done": True, "done_reason": reason, "eval_count": 1})
    assert usage.output_tokens == 1
    assert usage.input_tokens is usage.total_tokens is usage.api_cost_usd is None
