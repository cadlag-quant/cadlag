# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Label spec types, the label builder contract, composition, conformance, sampling and built-in label builders.

Label builders are named by import path, ``package.module:ClassName``.
"""

from __future__ import annotations

from cadlag_sdk.labels.base import BaseLabelBuilder, LabelBuildError, LabelConformanceError
from cadlag_sdk.labels.builtin import ForwardBinned, ForwardChange, ForwardReturn, ForwardValue
from cadlag_sdk.labels.compose import compose_labels
from cadlag_sdk.labels.conformance import check_label_builder_conformance
from cadlag_sdk.labels.sampling import sample_window_ends
from cadlag_sdk.labels.spec import LabelColumn, LabelSchema, LabelSpec

__all__ = [
    "BaseLabelBuilder",
    "ForwardBinned",
    "ForwardChange",
    "ForwardReturn",
    "ForwardValue",
    "LabelBuildError",
    "LabelColumn",
    "LabelConformanceError",
    "LabelSchema",
    "LabelSpec",
    "check_label_builder_conformance",
    "compose_labels",
    "sample_window_ends",
]
