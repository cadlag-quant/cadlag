# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Render reST roles and literal blocks in docstrings as Markdown code."""

from __future__ import annotations

import re
import textwrap
from typing import Any

import griffe

ROLE = re.compile(r":(?:py:)?[a-z]+:`(~?)([^`]+)`")


def render_rest(text: str) -> str:
    """Return ``text`` with reST roles as inline code and ``::`` blocks as fenced Python blocks."""

    text = ROLE.sub(lambda match: f"`{match[2].rsplit('.', 1)[-1] if match[1] else match[2]}`", text)
    output: list[str] = []
    lines = text.split("\n")
    while lines:
        line = lines.pop(0)
        if not line.rstrip().endswith("::"):
            output.append(line)
            continue
        pad = line[: len(line) - len(line.lstrip())]
        block: list[str] = []
        while lines and (not lines[0].strip() or lines[0].startswith(pad + " ")):
            block.append(lines.pop(0))
        body = textwrap.dedent("\n".join(block)).strip("\n").split("\n")
        output += [
            line.rstrip()[:-1],
            "",
            pad + "```python",
            *(pad + item if item else "" for item in body),
            pad + "```",
            "",
        ]
    return "\n".join(output)


class RestRoles(griffe.Extension):
    """Rewrite each loaded object's docstring with ``render_rest``."""

    def on_instance(self, *, obj: griffe.Object, **kwargs: Any) -> None:
        """Rewrite the docstring of ``obj`` when it has one."""

        if obj.docstring is not None:
            obj.docstring.value = render_rest(obj.docstring.value)
