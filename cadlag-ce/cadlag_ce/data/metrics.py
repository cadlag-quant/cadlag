# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.


"""Module-level counters for data-module observability."""

from __future__ import annotations

import collections

METRICS: collections.defaultdict[str, int] = collections.defaultdict(int)


def reset_metrics() -> None:
    """Clear all counters. Exported for test isolation."""
    METRICS.clear()
