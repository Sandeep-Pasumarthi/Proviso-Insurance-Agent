"""Typed exception hierarchy for Proviso.

M0.2 starts with the base error and configuration error. M0.3 extends this
module with external service, LLM, budget, run-limit, and not-found errors.
"""


class ProvisoError(Exception):
    """Base exception for all Proviso application errors."""

    code: str = "proviso_error"


class ConfigError(ProvisoError):
    """Raised when environment settings or YAML config files are invalid."""

    code: str = "config_error"
