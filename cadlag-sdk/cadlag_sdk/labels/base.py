# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Base class, errors and import-path resolution for label builders."""



from __future__ import annotations

import importlib
import re
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    from collections.abc import Mapping

    import pandas as pd

    from cadlag_sdk.labels.spec import LabelSchema

_PATH_RE = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*")


class LabelBuildError(ValueError):
    """A label could not be computed, or a builder's output broke a label rule."""


class LabelConformanceError(LabelBuildError):
    """A label builder failed the look-ahead conformance check."""


class BaseLabelBuilder(ABC):
    """Base class for a label builder.

    A builder is named by its import path, ``package.module:ClassName``, and
    is created with no arguments; all configuration comes in ``params``.
    Every builder class declares ``version``, a non-empty string with no
    whitespace. Change it whenever the builder's output changes.

    ``schema(params)`` validates ``params`` and returns the columns the
    builder produces, its ``horizon`` and its sampling. ``build(data, params)``
    returns those columns, in schema order, on ``data.index``. The label at
    row ``t`` may read rows up to ``t + horizon`` and no later row, and it
    must not depend on anything fitted over the whole input.
    """

    version: ClassVar[str]

    @abstractmethod
    def schema(self, params: Mapping[str, Any]) -> LabelSchema:
        """Validate *params* and return the label schema.

        Raises:
            LabelBuildError: If a key of *params* is missing or unknown, naming it.
        """

    @abstractmethod
    def build(self, data: pd.DataFrame, params: Mapping[str, Any]) -> pd.DataFrame:
        """Compute the label columns.

        Args:
            data: The feature frame: numeric columns on a unique, increasing
                UTC ``DatetimeIndex`` named ``timestamp``.
            params: The builder's parameters, already accepted by ``schema``.

        Returns:
            A frame on ``data.index`` holding exactly the schema's columns, in
            schema order. NaN marks a row with no label.
        """


def _resolve_builder(path: str) -> BaseLabelBuilder:
    """Import the builder class named by *path* and return an instance of it.

    Raises:
        LabelBuildError: If the path is malformed, does not import, does not
            name a ``BaseLabelBuilder`` subclass, lacks a valid ``version`` or
            cannot be instantiated with no arguments. The error names the path.
    """
    if not isinstance(path, str) or not _PATH_RE.fullmatch(path):
        raise LabelBuildError(f"label builder path {path!r} must have the form 'package.module:ClassName'")
    module_name, _, class_name = path.partition(":")
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:  # any failure while importing the user's module
        raise LabelBuildError(f"label builder path {path!r} does not import: {exc}") from exc
    cls = getattr(module, class_name, None)
    if not (isinstance(cls, type) and issubclass(cls, BaseLabelBuilder)):
        raise LabelBuildError(f"label builder path {path!r} does not name a BaseLabelBuilder subclass")
    version = getattr(cls, "version", None)
    if version is None:
        raise LabelBuildError(f"label builder {path!r} declares no version")
    if not isinstance(version, str) or not version or any(char.isspace() for char in version):
        raise LabelBuildError(
            f"label builder {path!r} version {version!r} must be a non-empty string with no whitespace"
        )
    try:
        return cls()
    except Exception as exc:  # abstract methods left, or required constructor arguments
        raise LabelBuildError(f"label builder {path!r} cannot be created with no arguments: {exc}") from exc


__all__ = ["BaseLabelBuilder", "LabelBuildError", "LabelConformanceError"]
