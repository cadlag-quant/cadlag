# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for the extensible Cadlag SDK command-line interface."""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from cadlag_sdk import cli


class _EntryPoint:
    def __init__(self, name: str, value: str, loader: Callable[[], Any]) -> None:
        self.name = name
        self.value = value
        self._loader = loader

    def load(self) -> Any:
        return self._loader()


def test_sdk_only_parser_keeps_test_command() -> None:
    with patch("cadlag_sdk.cli.metadata.entry_points", return_value=[]):
        parser = cli.build_parser()

    args = parser.parse_args(["test", "--markers", "unit", "--verbose"])
    assert args.command == "test"
    assert args.markers == "unit"
    assert args.verbose is True


def test_provider_registrar_adds_and_dispatches_command() -> None:
    calls: list[str] = []

    def registrar(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
        parser = subparsers.add_parser("maintenance")
        parser.set_defaults(_cadlag_handler=lambda args: calls.append(args.command) or 7)

    entry_point = _EntryPoint("maintenance", "example:register", lambda: registrar)
    with (
        patch("cadlag_sdk.cli.metadata.entry_points", return_value=[entry_point]),
        pytest.raises(SystemExit, match="7"),
    ):
        cli.main(["maintenance"])

    assert calls == ["maintenance"]


def test_registrars_load_in_deterministic_name_order() -> None:
    loaded: list[str] = []

    def make_entry_point(name: str) -> _EntryPoint:
        def loader() -> Callable[[Any], None]:
            loaded.append(name)
            return lambda subparsers: None

        return _EntryPoint(name, f"example:{name}", loader)

    entries = [make_entry_point("zeta"), make_entry_point("alpha")]
    with patch("cadlag_sdk.cli.metadata.entry_points", return_value=entries):
        cli.build_parser()

    assert loaded == ["alpha", "zeta"]


def test_registration_failure_names_provider() -> None:
    entry_point = _EntryPoint("broken", "example:broken", lambda: (_ for _ in ()).throw(ValueError("boom")))
    with (
        patch("cadlag_sdk.cli.metadata.entry_points", return_value=[entry_point]),
        pytest.raises(RuntimeError, match=r"broken.*example:broken.*boom"),
    ):
        cli.build_parser()


def _package(root: Path, name: str, *, shipped_test: bool) -> Path:
    package = root / name
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    if shipped_test:
        (package / "tests").mkdir()
        (package / "tests/test_shipped.py").write_text("def test_shipped() -> None:\n    pass\n", encoding="utf-8")
    return package


def _test_entry_points(*entries: _EntryPoint) -> Callable[..., list[_EntryPoint]]:
    def entry_points(*, group: str) -> list[_EntryPoint]:
        return list(entries) if group == "cadlag.tests" else []

    return entry_points


def test_cadlag_test_runs_only_the_tests_installed_packages_ship(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shipped = _package(tmp_path, "cli_shipping_pkg", shipped_test=True)
    _package(tmp_path, "cli_bare_pkg", shipped_test=False)
    monkeypatch.syspath_prepend(str(tmp_path))
    entries = (
        _EntryPoint("shipping", "cli_shipping_pkg", lambda: None),
        _EntryPoint("bare", "cli_bare_pkg", lambda: None),
    )
    with (
        patch("cadlag_sdk.cli.metadata.entry_points", side_effect=_test_entry_points(*entries)),
        patch("cadlag_sdk.cli.subprocess.run", return_value=subprocess.CompletedProcess([], 0)) as run,
        pytest.raises(SystemExit, match="0"),
    ):
        cli.main(["test", "--verbose", "--markers", "unit"])

    run.assert_called_once_with([sys.executable, "-m", "pytest", "-v", "-m", "unit", str(shipped)], check=False)


def test_cadlag_test_says_so_when_installed_packages_ship_no_tests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _package(tmp_path, "cli_empty_pkg", shipped_test=False)
    monkeypatch.syspath_prepend(str(tmp_path))
    entries = (_EntryPoint("empty", "cli_empty_pkg", lambda: None),)
    with (
        patch("cadlag_sdk.cli.metadata.entry_points", side_effect=_test_entry_points(*entries)),
        patch("cadlag_sdk.cli.subprocess.run") as run,
        pytest.raises(SystemExit, match="0"),
    ):
        cli.main(["test"])

    run.assert_not_called()
    assert "ship no tests" in capsys.readouterr().out
