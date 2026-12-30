# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for the extensible Cadlag SDK command-line interface."""

from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

import cadlag_sdk
from cadlag_sdk import _agent_person, _agent_tools, cli
from cadlag_sdk._agent_commands import AGENT_COMMANDS

# The research commands the SDK adds itself, by their first word.
_AGENT_COMMANDS = (
    *(
        "health",
        "get",
        "lineage",
        "register",
        "data",
        "conform",
        "train",
        "validate",
        "predictions",
        "runs",
        "backtest",
    ),
    *("params", "strategy", "deploy", "session", "live", "mcp"),
)
# Names the bundle's launcher and the platform package use, and one kept for a later command.
_RESERVED = {
    *("up", "down", "restart", "status", "logs", "backup", "restore", "destroy"),
    *("maintenance", "instance", "init"),
}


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

    def handler(args: argparse.Namespace) -> int:
        calls.append(args.command)
        return 7

    def registrar(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
        subparsers.add_parser("maintenance").set_defaults(_cadlag_handler=handler)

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


def _sdk_commands() -> set[str]:
    with patch("cadlag_sdk.cli.metadata.entry_points", return_value=[]):
        parser = cli.build_parser()
    (action,) = (action for action in parser._actions if isinstance(action, argparse._SubParsersAction))
    return set(action.choices)


def test_root_parser_holds_the_sdk_commands() -> None:
    assert _sdk_commands() == {"test", *_AGENT_COMMANDS}


def test_sdk_commands_take_no_reserved_name() -> None:
    assert not _sdk_commands() & _RESERVED


@pytest.mark.parametrize("name", _AGENT_COMMANDS)
def test_registrar_taking_an_sdk_command_name_fails_the_command(name: str) -> None:
    def registrar(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
        subparsers.add_parser(name)

    entry_point = _EntryPoint("taker", "example:register", lambda: registrar)
    with (
        patch("cadlag_sdk.cli.metadata.entry_points", return_value=[entry_point]),
        pytest.raises(RuntimeError, match=rf"taker.*example:register.*{name}"),
    ):
        cli.main([name])


def test_command_descriptions_fit_the_width_of_the_cli_reference() -> None:
    # argparse prints a description as written, and the public CLI reference has 88 columns.
    described = [(command.name, command.description) for command in AGENT_COMMANDS]
    described.append(("live confirm-params", _agent_person._DESCRIPTION))
    described.append(("mcp", _agent_tools.MCP_DESCRIPTION))
    wide = [(name, line) for name, text in described for line in text.splitlines()]

    assert [(name, line) for name, line in wide if len(line) > 88] == []


def _without_mcp(monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every import of ``mcp`` fail, as it does where the extra is not installed."""
    # A None entry fails its import. A loaded submodule would import past a block of mcp alone.
    for name in ["mcp", *(name for name in sys.modules if name.startswith("mcp."))]:
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.delitem(sys.modules, "cadlag_sdk._agent_mcp", raising=False)
    if hasattr(cadlag_sdk, "_agent_mcp"):
        monkeypatch.delattr(cadlag_sdk, "_agent_mcp")


def test_parser_and_help_import_no_mcp(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    _without_mcp(monkeypatch)
    # The command modules are loaded again, to run their own imports.
    loaded = [name for name in sys.modules if name == "cadlag_sdk.cli" or name.startswith("cadlag_sdk._agent")]
    for module in loaded:
        attribute = module.rpartition(".")[2]
        monkeypatch.setattr(cadlag_sdk, attribute, getattr(cadlag_sdk, attribute))
        monkeypatch.delitem(sys.modules, module)
    fresh = importlib.import_module("cadlag_sdk.cli")
    monkeypatch.setattr(fresh.metadata, "entry_points", lambda **_group: [])

    assert fresh is not cli
    commands = importlib.import_module("cadlag_sdk._agent_commands").AGENT_COMMANDS
    for arguments in ([], *(command.words for command in commands), ["mcp"]):
        with pytest.raises(SystemExit) as stopped:
            fresh.main([*arguments, "--help"])
        assert stopped.value.code == 0
        assert capsys.readouterr().out.startswith("usage: cadlag")


def _run_mcp(*arguments: str) -> object:
    """Run ``cadlag mcp`` with no provider command, and return its exit code."""
    with patch("cadlag_sdk.cli.metadata.entry_points", return_value=[]), pytest.raises(SystemExit) as stopped:
        cli.main(["mcp", *arguments])
    return stopped.value.code


def test_cadlag_mcp_without_the_extra_exits_2_with_the_install_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("CADLAG_BASE_URL", raising=False)
    _without_mcp(monkeypatch)
    with patch("httpx.Client") as http_client:
        code = _run_mcp()

    captured = capsys.readouterr()
    assert (code, captured.out) == (2, "")
    assert captured.err == 'cadlag mcp needs the optional mcp extra: pip install "cadlag-sdk[mcp]"\n'
    http_client.assert_not_called()


def test_cadlag_mcp_raises_an_import_error_of_another_module(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("CADLAG_BASE_URL", raising=False)
    monkeypatch.setitem(sys.modules, "cadlag_sdk._agent_mcp", None)

    with (
        patch("cadlag_sdk.cli.metadata.entry_points", return_value=[]),
        pytest.raises(ImportError, match="_agent_mcp"),
    ):
        cli.main(["mcp"])

    assert "extra" not in capsys.readouterr().err


@pytest.mark.parametrize("variable", [False, True], ids=["option", "variable"])
def test_cadlag_mcp_refuses_a_bad_address_before_serving(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], variable: bool
) -> None:
    address = "http://platform.test:8000/?a=1"
    monkeypatch.delenv("CADLAG_BASE_URL", raising=False)
    if variable:
        monkeypatch.setenv("CADLAG_BASE_URL", address)
    # The server module cannot be imported, so the address must be refused before it is looked for.
    monkeypatch.setitem(sys.modules, "cadlag_sdk._agent_mcp", None)

    code = _run_mcp(*(() if variable else ("--url", address)))

    captured = capsys.readouterr()
    assert (code, captured.out) == (2, "")
    assert "usage: cadlag mcp" in captured.err and "is not a platform address" in captured.err


@pytest.mark.parametrize("command", ["health", "mcp"])
@pytest.mark.parametrize("variable", [False, True], ids=["option", "variable"])
@pytest.mark.parametrize("address", ["localhost:8000", "platform.test", "ftp://platform.test", "http:platform.test"])
def test_an_address_without_its_scheme_is_a_usage_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], address: str, variable: bool, command: str
) -> None:
    monkeypatch.delenv("CADLAG_BASE_URL", raising=False)
    if variable:
        monkeypatch.setenv("CADLAG_BASE_URL", address)
    # cadlag mcp must refuse the address before it looks for its server module, with or without the extra.
    monkeypatch.setitem(sys.modules, "cadlag_sdk._agent_mcp", None)
    with (
        patch("cadlag_sdk.cli.metadata.entry_points", return_value=[]),
        patch("httpx.Client") as http_client,
        pytest.raises(SystemExit) as stopped,
    ):
        cli.main([command, *(() if variable else ("--url", address))])

    captured = capsys.readouterr()
    assert (stopped.value.code, captured.out) == (2, "")
    source = "CADLAG_BASE_URL" if variable else "--url"
    assert f"cadlag {command}: error: {source} {address!r} is not a platform address" in captured.err
    http_client.assert_not_called()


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
