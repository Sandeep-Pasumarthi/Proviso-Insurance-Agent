"""Proviso: AI claims advisor for Indian retail health insurance."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__: str = version("proviso")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
