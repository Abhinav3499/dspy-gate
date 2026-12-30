"""CI/CD regression gating and model migration for DSPy pipelines."""

from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _package_version

try:
    __version__ = _package_version("dspy-gate")
except _PackageNotFoundError:  # Source tree imported before editable install.
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
