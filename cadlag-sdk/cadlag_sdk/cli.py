# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Cadlag SDK command-line interface.

Entry point: ``cadlag`` (declared in ``pyproject.toml`` ``[project.scripts]``).

The SDK owns the executable, its ``test`` command and the research commands.  It
discovers commands supplied by installed Cadlag packages through the
``cadlag.cli`` entry-point group, which keeps the SDK dependency-free with
respect to Cadlag CE and optional extensions.
"""

from __future__ import annotations

import argparse
import importlib.util
import pathlib
import subprocess
import sys
from collections.abc import Callable, Sequence
from importlib import metadata
from typing import Protocol, cast

from cadlag_sdk._agent_commands import add_agent_commands

CommandHandler = Callable[[argparse.Namespace], int]


class CommandRegistrar(Protocol):
    """Register package-owned commands on the root Cadlag CLI."""

    def __call__(
        self,
        subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
    ) -> None: ...


def _shipped_test_dirs() -> list[str]:
    """Return the package directories, declared in ``cadlag.tests``, that hold a test module."""
    directories: list[str] = []
    entry_points = sorted(metadata.entry_points(group="cadlag.tests"), key=lambda entry_point: entry_point.name)
    for entry_point in entry_points:
        spec = importlib.util.find_spec(entry_point.value.partition(":")[0])
        for location in (spec.submodule_search_locations or []) if spec is not None else []:
            if any(pathlib.Path(location).rglob("test_*.py")):
                directories.append(location)
    return directories


def _cmd_test(args: argparse.Namespace) -> int:
    """Run the tests that the installed Cadlag packages ship, using pytest.

    Args:
        args: Parsed CLI arguments (``args.markers``, ``args.verbose``).

    Returns:
        pytest exit code, or 0 when the installed packages ship no tests.
    """
    directories = _shipped_test_dirs()
    if not directories:
        print("The installed Cadlag packages ship no tests, so there is nothing to run.")
        return 0
    cmd = [sys.executable, "-m", "pytest"]
    if args.verbose:
        cmd.append("-v")
    if args.markers:
        cmd.extend(["-m", args.markers])
    cmd.extend(directories)
    result = subprocess.run(cmd, check=False)
    return result.returncode


def build_parser() -> argparse.ArgumentParser:
    """Build the root parser and load commands from installed packages."""
    parser = argparse.ArgumentParser(
        prog="cadlag",
        description="Cadlag SDK command-line interface.",
    )
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    test_parser = sub.add_parser("test", help="Run the tests that installed Cadlag packages ship, with pytest.")
    test_parser.add_argument("-v", "--verbose", action="store_true", help="Verbose pytest output.")
    test_parser.add_argument("-m", "--markers", default="", help="pytest marker expression.")
    test_parser.set_defaults(_cadlag_handler=_cmd_test)

    # Before the providers' commands, so a provider that takes one of these names fails the command.
    add_agent_commands(sub)

    entry_points = sorted(metadata.entry_points(group="cadlag.cli"), key=lambda entry_point: entry_point.name)
    for entry_point in entry_points:
        try:
            registrar = cast("CommandRegistrar", entry_point.load())
            registrar(sub)
        except Exception as exc:
            raise RuntimeError(
                f"Unable to register Cadlag CLI provider {entry_point.name!r} ({entry_point.value}): {exc}"
            ) from exc

    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Entry point for the ``cadlag`` CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    handler = cast("CommandHandler | None", getattr(args, "_cadlag_handler", None))
    if handler is None:
        parser.print_help()
        raise SystemExit(0)
    raise SystemExit(handler(args))


if __name__ == "__main__":
    main()
