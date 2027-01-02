"""Framework-independent outcome of one workflow run."""

from dataclasses import dataclass, field
from typing import Literal

RunError = Literal["workflow_failed", "execution_error", "invalid_response"]


@dataclass(frozen=True)
class RunResult:
    elapsed_ms: float
    output: dict | str | None = field(default=None, repr=False)
    error: RunError | None = None

    @property
    def succeeded(self) -> bool:
        return self.error is None
