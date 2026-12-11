"""Typed exception hierarchy for Proviso.

Every expected domain error inherits from ``ProvisoError``, carrying a stable
machine-readable ``code``, an HTTP status for the FastAPI layer, and a
read-only copy of structured ``details`` (never secrets or PII).
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import ClassVar


class ProvisoError(Exception):
    """Base exception for all Proviso application errors."""

    code: ClassVar[str] = "proviso_error"
    http_status: ClassVar[int] = 500

    def __init__(
        self,
        message: str,
        *,
        details: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(message)
        self.message: str = message
        copied: dict[str, object] = dict(details) if details is not None else {}
        self.details: Mapping[str, object] = MappingProxyType(copied)

    def to_dict(self) -> dict[str, object]:
        """Serialize the error into a JSON-safe envelope."""
        return {
            "code": self.code,
            "message": self.message,
            "details": dict(self.details),
        }


class ConfigError(ProvisoError):
    """Raised when environment settings or YAML config files are invalid."""

    code: ClassVar[str] = "config_error"
    http_status: ClassVar[int] = 500


class DataIntegrityError(ProvisoError):
    """Raised when a database write violates an immutability or integrity rule.

    For example, re-ingesting an existing ``clause_id`` with a different
    ``text_hash``, or failing a PostgreSQL constraint check.
    """

    code: ClassVar[str] = "data_integrity_error"
    http_status: ClassVar[int] = 409


class ParseError(ProvisoError):
    """Raised when a source PDF cannot be read or Docling conversion fails."""

    code: ClassVar[str] = "parse_error"
    http_status: ClassVar[int] = 422


class ExternalServiceError(ProvisoError):
    """Raised when an upstream external dependency fails."""

    code: ClassVar[str] = "external_service_error"
    http_status: ClassVar[int] = 502

    def __init__(
        self,
        message: str,
        *,
        service: str,
        details: Mapping[str, object] | None = None,
    ) -> None:
        merged: dict[str, object] = dict(details) if details is not None else {}
        merged["service"] = service
        super().__init__(message, details=merged)
        self.service: str = service


class LLMError(ExternalServiceError):
    """Raised when an LLM provider call or structured-output parse fails."""

    code: ClassVar[str] = "llm_error"
    http_status: ClassVar[int] = 502

    def __init__(
        self,
        message: str,
        *,
        service: str = "llm",
        details: Mapping[str, object] | None = None,
    ) -> None:
        super().__init__(message, service=service, details=details)


class BudgetExceededError(ProvisoError):
    """Raised before an LLM call would breach the per-claim cost or token cap.

    Maps to the ``ESCALATED`` run status (DESIGN §6.6): not a server crash.
    """

    code: ClassVar[str] = "budget_exceeded"
    http_status: ClassVar[int] = 409


class RunLimitExceededError(ProvisoError):
    """Raised when a dynamic agent run hits a code-enforced loop or timeout cap.

    Maps to the ``ESCALATED`` run status (DESIGN §6.6): the run hands off to a
    human claim handler with all evidence gathered so far rather than crashing.
    """

    code: ClassVar[str] = "run_limit_exceeded"
    http_status: ClassVar[int] = 409

    def __init__(
        self,
        limit_name: str,
        limit_value: int | float,
        observed: int | float,
        *,
        details: Mapping[str, object] | None = None,
    ) -> None:
        message = f"Run limit '{limit_name}' exceeded: observed {observed} (limit {limit_value})"
        merged: dict[str, object] = dict(details) if details is not None else {}
        merged.update(
            {
                "limit_name": limit_name,
                "limit_value": limit_value,
                "observed": observed,
            }
        )
        super().__init__(message, details=merged)
        self.limit_name: str = limit_name
        self.limit_value: int | float = limit_value
        self.observed: int | float = observed


class NotFoundError(ProvisoError):
    """Raised when a requested policy, clause, claim, or run does not exist."""

    code: ClassVar[str] = "not_found"
    http_status: ClassVar[int] = 404


__all__ = [
    "BudgetExceededError",
    "ConfigError",
    "DataIntegrityError",
    "ExternalServiceError",
    "LLMError",
    "NotFoundError",
    "ParseError",
    "ProvisoError",
    "RunLimitExceededError",
]
