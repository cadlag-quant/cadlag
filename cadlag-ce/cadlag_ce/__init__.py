# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("cadlag-ce")
except PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = ["__version__"]
