# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Label specification and label schema types."""



from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, field_validator, model_validator

_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


class LabelSpec(BaseModel):
    """The label requested for one training run.

    ``name`` is the label set name: 1 to 128 characters of letters, digits,
    ``_``, ``.`` and ``-``, starting with a letter or digit. It is
    case-sensitive. ``builder`` is the builder's import path,
    ``package.module:ClassName``, and ``params`` holds the builder's
    parameters. Every field is required and an unknown key is refused.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    builder: str
    params: dict[str, Any]

    @field_validator("name")
    @classmethod
    def _check_name(cls, value: str) -> str:
        if not _NAME_RE.fullmatch(value):
            raise ValueError(
                f"label set name {value!r} must be 1 to 128 characters of [A-Za-z0-9_.-], "
                "starting with a letter or digit"
            )
        return value


class LabelColumn(BaseModel):
    """One label column: a ``float`` value or a ``class`` index.

    A ``class`` column needs ``n_classes`` of at least 2; a ``float`` column
    has none.
    """

    name: str
    type: Literal["float", "class"]
    n_classes: StrictInt | None = None

    @model_validator(mode="after")
    def _check_n_classes(self) -> LabelColumn:
        if self.type == "class":
            if self.n_classes is None or self.n_classes < 2:
                raise ValueError(f"class label column {self.name!r} needs n_classes of at least 2")
        elif self.n_classes is not None:
            raise ValueError(f"float label column {self.name!r} takes no n_classes")
        return self


class LabelSchema(BaseModel):
    """The columns a label builder produces, its look-ahead and its sampling.

    ``columns`` holds one or more columns with distinct names, in output
    order. ``horizon`` is the number of bars ahead a label may read, at
    least 0. Under ``every_bar`` sampling every row except the last
    ``horizon`` rows is a sample; under ``events`` any row may be null.
    """

    columns: list[LabelColumn] = Field(min_length=1)
    horizon: StrictInt = Field(ge=0)
    sampling: Literal["every_bar", "events"]

    @field_validator("columns")
    @classmethod
    def _check_distinct(cls, columns: list[LabelColumn]) -> list[LabelColumn]:
        seen: set[str] = set()
        for column in columns:
            if column.name in seen:
                raise ValueError(f"label column {column.name!r} appears more than once")
            seen.add(column.name)
        return columns


__all__ = ["LabelColumn", "LabelSchema", "LabelSpec"]
