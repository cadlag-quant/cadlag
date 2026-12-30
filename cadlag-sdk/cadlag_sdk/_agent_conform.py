# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Commands that run the SDK's conformance checks on this machine, in a child process."""




from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from cadlag_sdk._agent_frame import (
    AgentCommand,
    CheckFailed,
    CheckNotCompleted,
    UsageError,
    body_of,
    encode_body,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from cadlag_sdk.client import CadlagClient

DEFAULT_CHECK_SECONDS = 300
MAX_CHECK_SECONDS = 3600
DEFAULT_TOLERANCE = 1e-9

DEFAULT_CHECK_ROWS = 5

# How long the output of a stopped child is read for: a process it started can hold its streams open.
_OUTPUT_SECONDS = 5


_IMPORT_PATH = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*")
_WHOLE_NUMBER = re.compile(r"-?[0-9]+")

_T = TypeVar("_T")

# ── argument values: each check takes the command line's text or a value of its type ──


def _number(value: object) -> float:
    try:
        if isinstance(value, (str, int, float)) and not isinstance(value, bool):
            return float(value)
    except (ValueError, OverflowError):
        pass
    return math.nan


def _whole_number(value: object) -> int | None:
    if isinstance(value, str) and _WHOLE_NUMBER.fullmatch(value) is not None:
        try:
            return int(value)
        except ValueError:  # Python does not read a number of thousands of digits.
            return None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def import_path(value: object) -> str:
    """Return a builder's import path, ``package.module:ClassName``."""
    if isinstance(value, str) and _IMPORT_PATH.fullmatch(value) is not None:
        return value
    raise UsageError(f"{value!r} is not an import path of the form package.module:ClassName")


def group_key(value: object) -> str:
    """Return a feature group's key, a text that is not empty."""
    if isinstance(value, str) and value:
        return value
    raise UsageError(f"{value!r} is not a group key")


def data_path(value: object) -> str:
    """Return the path of a Parquet or CSV file."""
    if isinstance(value, str) and value.lower().endswith((".parquet", ".csv")):
        return value
    raise UsageError(f"{value!r} does not name a .parquet or .csv file")


def cut_points(value: object) -> list[int]:
    """Return cut points as whole numbers; whether they lie in the input is the check's to say."""
    points = [_whole_number(item) for item in (value.split(",") if isinstance(value, str) else _items(value))]
    found = [point for point in points if point is not None]
    if not found or len(found) < len(points):
        raise UsageError(f"{value!r} is not a list of whole numbers joined by commas")
    return found


def _items(value: object) -> list[object]:
    return value if isinstance(value, list) else []


def tolerance(value: object) -> float:
    """Return a tolerance, a finite number of 0 or more."""
    number = _number(value)
    if 0 <= number < math.inf:
        return number
    raise UsageError(f"{value!r} is not a tolerance (a finite number of 0 or more)")


def check_rows(value: object) -> int:
    """Return how many rows a label check recomputes, a whole number of 2 or more."""
    number = _whole_number(value)
    if number is not None and number >= 2:
        return number
    raise UsageError(f"{value!r} is not a whole number of 2 or more")


def check_seconds(value: object) -> float:
    """Return a check's time limit, a number above 0 and at most 3600."""
    number = _number(value)
    if 0 < number <= MAX_CHECK_SECONDS:
        return number
    raise UsageError(f"{value!r} is not a number of seconds above 0 and at most {MAX_CHECK_SECONDS}")


def _option(check: Callable[[object], _T]) -> Callable[[str], _T]:
    """Return ``check`` as the type of a command-line option."""

    def parse(text: str) -> _T:
        try:
            return check(text)
        except UsageError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from None

    return parse


# ── the child process ───────────────────────────────────────────────────────


def _kill_group(child: subprocess.Popen[bytes]) -> None:
    # The child leads its own group. macOS refuses the signal for a group whose processes have all ended.
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(child.pid, signal.SIGKILL)


def _communicate(child: subprocess.Popen[bytes], limit: float) -> tuple[bool, bytes, bytes]:
    """Return whether the child ended within ``limit`` seconds, and what it wrote to its two streams."""
    try:
        stdout, stderr = child.communicate(timeout=limit)
        return True, stdout, stderr
    except subprocess.TimeoutExpired:
        _kill_group(child)
    except BaseException:  # An interrupt of this process does not reach the child's group.
        _kill_group(child)
        raise
    try:
        stdout, stderr = child.communicate(timeout=_OUTPUT_SECONDS)
    except subprocess.TimeoutExpired as exc:
        stdout, stderr = exc.output or b"", exc.stderr or b""
    return False, stdout, stderr


def _read_result(path: Path) -> dict[str, object] | None:
    try:
        result = json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None
    return result if isinstance(result, dict) else None


def run_check(request: dict[str, object], limit: float) -> dict[str, object]:
    """Run a check in a new child process, and return what it found with everything the child printed.

    A check that finds a problem raises ``CheckFailed`` with the SDK's error, and one that ends without a result
    ``CheckNotCompleted``. A child still running after ``limit`` seconds is killed with its process group.
    """
    encoded = encode_body(request)
    if not hasattr(os, "killpg"):
        raise CheckNotCompleted(
            "The conformance checks run on Linux and macOS, WSL2 included: this system has no process groups, "
            "so a check past its time limit could not be stopped.",
            {"stdout": "", "stderr": ""},
        )
    with tempfile.TemporaryDirectory(prefix="cadlag-conform-") as folder:
        asked, answered = Path(folder, "request.json"), Path(folder, "result.json")
        asked.write_bytes(encoded)
        with subprocess.Popen(
            # The working directory comes first on the child's import path, so the user's own modules import.
            [sys.executable, "-m", "cadlag_sdk._agent_conform_child", str(asked), str(answered)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        ) as child:
            in_time, stdout, stderr = _communicate(child, limit)
        result = _read_result(answered) if in_time else None
    output = {"stdout": stdout.decode(errors="replace"), "stderr": stderr.decode(errors="replace")}
    if not in_time:
        raise CheckNotCompleted(f"The check had not ended after {limit:g} seconds and was stopped.", output)
    if result is None:
        raise CheckNotCompleted(f"The check ended without a result (exit code {child.returncode}).", output)
    outcome, message = result.pop("outcome", None), str(result.pop("message", ""))
    if outcome == "failed":
        raise CheckFailed(message, output, str(result["type"]))
    if outcome != "passed":
        raise CheckNotCompleted(message, output)
    return {**result, **output}


# ── cadlag conform feature ──────────────────────────────────────────────────


def _conform_feature(_client: CadlagClient, args: argparse.Namespace) -> object:
    request: dict[str, object] = {
        "check": "feature",
        "body": body_of(args),
        "builder": import_path(args.builder),
        "group_key": group_key(args.group_key),
        "data": os.path.abspath(data_path(args.data)),
        "cut_points": None if args.cut_points is None else cut_points(args.cut_points),
        "tolerance": tolerance(args.tolerance),
    }
    return run_check(request, check_seconds(args.timeout))


def _add_timeout(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--timeout",
        metavar="SECONDS",
        type=_option(check_seconds),
        default=DEFAULT_CHECK_SECONDS,
        help=f"Stop the check after this long, at most {MAX_CHECK_SECONDS} seconds (default: %(default)s).",
    )


def _add_feature_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--builder",
        metavar="IMPORT_PATH",
        required=True,
        type=_option(import_path),
        help="The builder's class, as package.module:ClassName; it is created with no arguments.",
    )
    parser.add_argument(
        "--group-key", metavar="KEY", required=True, type=_option(group_key), help="The feature group's key."
    )
    parser.add_argument(
        "--data",
        metavar="PATH",
        required=True,
        type=_option(data_path),
        help="A .parquet or .csv file of bars: timestamp, open, high, low, close, volume and any other column.",
    )
    parser.add_argument(
        "--cut-points",
        metavar="N,...",
        type=_option(cut_points),
        help="The numbers of leading rows to recompute on (default: about 24, spread over the input).",
    )
    parser.add_argument(
        "--tolerance",
        metavar="X",
        type=_option(tolerance),
        default=DEFAULT_TOLERANCE,
        help="How far a recomputed value may differ, absolute and relative (default: %(default)s).",
    )
    _add_timeout(parser)


CONFORM_FEATURE = AgentCommand(
    words=("conform", "feature"),
    tool="conform_feature",
    summary="Check a feature builder for look-ahead, on this machine.",
    description="""\
Run an optional check of a feature builder on this machine.

The check computes one feature group on the whole input and again on some of its
leading rows. A value that changes when later rows are added is look-ahead. It
samples the rows, so it can find look-ahead but cannot prove there is none.

The body is the group's configuration, for example
{"settings": [{"name": ["rsi_14"], "timeperiod": 14}]}. A time without an offset
is read as UTC. The builder runs in a process of its own, started in the working
directory, and what it prints is part of the result. Nothing is sent to the
platform.""",
    add_arguments=_add_feature_arguments,
    call=_conform_feature,
    body="FeatureGroupDef",
    calls_platform=False,
)

# ── cadlag conform label ────────────────────────────────────────────────────


def _conform_label(_client: CadlagClient, args: argparse.Namespace) -> object:
    request: dict[str, object] = {
        "check": "label",
        "body": body_of(args),
        "data": os.path.abspath(data_path(args.data)),
        "check_rows": check_rows(args.check_rows),
    }
    return run_check(request, check_seconds(args.timeout))


def _add_label_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--data",
        metavar="PATH",
        required=True,
        type=_option(data_path),
        help="A .parquet or .csv file of a feature frame: timestamp and numeric columns.",
    )
    parser.add_argument(
        "--check-rows",
        metavar="N",
        type=_option(check_rows),
        default=DEFAULT_CHECK_ROWS,
        help="How many rows to recompute, at least 2 (default: %(default)s).",
    )
    _add_timeout(parser)


CONFORM_LABEL = AgentCommand(
    words=("conform", "label"),
    tool="conform_label",
    summary="Check a label builder's look-ahead bound, on this machine.",
    description="""\
Run an optional check of a label builder on this machine.

The check computes the labels on the whole input, and some of them again without
the rows beyond the label's horizon. A label that changes reads further ahead than
it says. It samples the rows, so it can find such a label but cannot prove there is
none.

The body is the label spec, in the form of a training request's "label":
{"name": ..., "builder": "package.module:ClassName", "params": {...}}. A time
without an offset is read as UTC. The builder runs in a process of its own,
started in the working directory, and what it prints is part of the result.
Nothing is sent to the platform.""",
    add_arguments=_add_label_arguments,
    call=_conform_label,
    body="LabelSpec",
    calls_platform=False,
)
