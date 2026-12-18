# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Test helpers for Cadlag Starter."""

from __future__ import annotations

import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))


def starter_root() -> Path:
    return PACKAGE_ROOT
