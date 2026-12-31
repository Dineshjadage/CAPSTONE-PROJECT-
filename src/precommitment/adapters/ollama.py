"""Local Ollama configuration, model availability and generation accounting."""

import json
import os
from dataclasses import dataclass, field
from http.client import HTTPConnection, HTTPException
from typing import Literal, Mapping
from urllib.parse import urlsplit

_DEFAULT_URL = "http://localhost:11434"
_MAX_BODY = 4 * 1024 * 1024


@dataclass(frozen=True)
class OllamaConfig:
    model: str
    base_url: str = _DEFAULT_URL
    timeout_seconds: float = 10.0

    def __post_init__(self) -> None:
        if not self.model or any(c.isspace() for c in self.model):
            raise ValueError("Set OLLAMA_MODEL to a local model name")
        if not 0 < self.timeout_seconds <= 300:
            raise ValueError("OLLAMA_TIMEOUT_SECONDS must be in (0, 300]")
        url = urlsplit(self.base_url)
        if (
            url.scheme != "http"
            or url.hostname not in {"localhost", "127.0.0.1", "::1"}
            or url.username is not None
            or url.path not in ("", "/")
            or url.query or url.fragment
            or url.port == 0
        ):
            raise ValueError("OLLAMA_BASE_URL must be a local HTTP origin")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> "OllamaConfig":
        settings = os.environ if env is None else env
        try:
            timeout = float(settings.get("OLLAMA_TIMEOUT_SECONDS", "10"))
        except ValueError:
            raise ValueError("OLLAMA_TIMEOUT_SECONDS must be numeric") from None
        return cls(
            model=settings.get("OLLAMA_MODEL", "").strip(),
            base_url=settings.get("OLLAMA_BASE_URL", _DEFAULT_URL).strip(),
            timeout_seconds=timeout,
        )


@dataclass(frozen=True)
class OllamaUsage:
    input_tokens: int | None
    output_tokens: int | None
    total_duration_ns: int | None
    # The native response supplies no billing amount, even for a local run.
    api_cost_usd: None = field(default=None, init=False)

    @property
    def total_tokens(self) -> int | None:
        if self.input_tokens is None or self.output_tokens is None:
            return None
        return self.input_tokens + self.output_tokens

    @classmethod
    def from_response(cls, data: Mapping[str, object]) -> "OllamaUsage":
        """Read only the final generation record, never a streaming fragment."""
        if not isinstance(data, Mapping) or data.get("done") is not True or "error" in data:
            raise ValueError("Expected a completed Ollama response")

        # Empty-prompt load and unload operations also return done=true.
        if data.get("done_reason") in ("load", "unload"):
            raise ValueError("Model management responses have no generation usage")

        def counter(key: str) -> int | None:
            value = data.get(key)
            if value is None:
                return None
            if type(value) is not int or value < 0:
                raise ValueError(f"Invalid Ollama counter: {key}")
            return value

        return cls(counter("prompt_eval_count"), counter("eval_count"), counter("total_duration"))


Health = Literal["ready", "model_missing", "timeout", "unreachable", "http_error", "invalid_response"]


def _canonical_name(name: str) -> str:
    """Expand omitted defaults while preserving custom registries and namespaces."""
    name = name.lower()
    if "/" not in name:
        name = "library/" + name
    if name.count("/") == 1:
        name = "registry.ollama.ai/" + name
    # A registry port is not a model tag.
    if ":" not in name.rsplit("/", 1)[-1]:
        name += ":latest"
    return name


def check_health(config: OllamaConfig) -> Health:
    """Check the local model inventory without starting inference or pulling models."""
    url = urlsplit(config.base_url)
    connection = HTTPConnection(url.hostname, url.port, timeout=config.timeout_seconds)
    try:
        connection.request("GET", "/api/tags")
        with connection.getresponse() as response:
            if response.status != 200:
                return "http_error"
            body = response.read(_MAX_BODY + 1)
            if len(body) > _MAX_BODY:
                return "invalid_response"
            payload = json.loads(body)
    except TimeoutError:
        return "timeout"
    except OSError:
        return "unreachable"
    except (HTTPException, ValueError, RecursionError):
        return "invalid_response"
    finally:
        connection.close()

    if not isinstance(payload, dict) or "error" in payload:
        return "invalid_response"
    if not isinstance(payload.get("models"), list):
        return "invalid_response"
    names = set()
    for entry in payload["models"]:
        if not isinstance(entry, dict):
            return "invalid_response"
        name = entry.get("name", entry.get("model"))
        if not isinstance(name, str) or not name.strip():
            return "invalid_response"
        names.add(_canonical_name(name))
    return "ready" if _canonical_name(config.model) in names else "model_missing"


def main() -> int:
    try:
        status = check_health(OllamaConfig.from_env())
    except ValueError:
        print("invalid_config")
        return 2
    print(status)
    return 0 if status == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
