# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Public SDK demo assets for Cadlag."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("cadlag-starter")
except PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = ["__version__"]
