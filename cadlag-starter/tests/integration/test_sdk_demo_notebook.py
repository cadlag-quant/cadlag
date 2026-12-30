# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Tests for the Starter SDK demo notebook."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import Mock

import pytest

NOTEBOOK_PATH = Path(__file__).parents[2] / "cadlag_starter" / "examples" / "sdk_demo.ipynb"
STARTER_ROOT = NOTEBOOK_PATH.parents[2]


def _load_notebook() -> dict[str, Any]:
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert isinstance(notebook, dict)
    return cast("dict[str, Any]", notebook)


def _notebook_text(notebook: dict[str, Any]) -> str:
    parts: list[str] = []
    for cell in notebook["cells"]:
        source = cell.get("source", [])
        parts.append("".join(source) if isinstance(source, list) else str(source))
    return "\n".join(parts)


def _code_cells(notebook: dict[str, Any]) -> list[str]:
    parts: list[str] = []
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = cell.get("source", [])
        parts.append(("".join(source) if isinstance(source, list) else str(source)).rstrip())
    return parts


def _markdown_text(notebook: dict[str, Any]) -> str:
    parts: list[str] = []
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "markdown":
            continue
        source = cell.get("source", [])
        parts.append("".join(source) if isinstance(source, list) else str(source))
    return " ".join(" ".join(parts).split())


def _paper_start_index(code_cells: list[str]) -> int:
    (index,) = (index for index, source in enumerate(code_cells) if "client.deployments.create(" in source)
    return index


class _NoCallClient:
    """Stands in for the client where no cell may call the API."""

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"a cell used client.{name} although no paper deployment was made")


def _converted_script_text(notebook: dict[str, Any]) -> str:
    lines = [
        "# Auto-generated from sdk_demo.ipynb for integration verification.",
        "",
        "def _run_notebook() -> None:",
    ]

    for cell_source in _code_cells(notebook):
        if cell_source:
            lines.extend(f"    {line}" for line in cell_source.splitlines())
        lines.append("")

    lines.extend(
        [
            "    def _value(obj: object, field: str) -> object:",
            "        if isinstance(obj, dict):",
            "            return obj[field]",
            "        return getattr(obj, field)",
            "",
            "    try:",
            '        assert demo_ids["dataset_id"]',
            '        assert demo_ids["dataset_version_id"]',
            '        assert demo_ids["feature_set_definition_id"]',
            '        assert demo_ids["tensorflow_model_version_id"]',
            '        assert demo_ids["pytorch_model_version_id"]',
            '        assert demo_ids["strategy_version_id"]',
            '        assert demo_ids["research_backtest_id"]',
            '        assert demo_ids["promotion_backtest_id"]',
            '        assert demo_ids["validation_report_id"]',
            '        assert demo_ids["deployment_id"]',
            '        assert promotion_steps == ["TESTING", "VALIDATED", "PAPER_TRADING"]',
            "",
            "        if LIVE_DEMO:",
            '            assert _value(validation_report, "promotion_eligible") is True',
            "            assert len(sessions) >= 1",
            '            assert _value(stopped_deployment, "status") == "STOPPED"',
            "",
            "        import json as _json",
            "",
            "        print(",
            "            _json.dumps(",
            "                {",
            '                    "live_demo": LIVE_DEMO,',
            '                    "ids": demo_ids,',
            '                    "promotion_steps": promotion_steps,',
            '                    "session_count": len(sessions),',
            '                    "stopped_status": _value(stopped_deployment, "status") if LIVE_DEMO else None,',
            "                },",
            "                sort_keys=True,",
            "            )",
            "        )",
            "    finally:",
            "        if client is not None:",
            "            client.close()",
            "",
            "",
            'if __name__ == "__main__":',
            "    _run_notebook()",
        ]
    )
    return "\n".join(lines) + "\n"


def _write_converted_script(tmp_path: Path) -> Path:
    script_path = tmp_path / "sdk_demo_converted.py"
    script_path.write_text(_converted_script_text(_load_notebook()), encoding="utf-8")
    return script_path


def _cellwise_script_text() -> str:
    """Run each code cell in turn, as a user does, keeping a refused paper start and running the cells after it."""

    return (
        "import json\n"
        "from cadlag_sdk.client.exceptions import CadlagError\n"
        f"notebook = json.loads(open({str(NOTEBOOK_PATH)!r}, encoding='utf-8').read())\n"
        "namespace = {'__name__': 'cellwise'}\n"
        "refusal = None\n"
        "for cell in notebook['cells']:\n"
        "    if cell['cell_type'] != 'code':\n"
        "        continue\n"
        "    source = ''.join(cell['source'])\n"
        "    try:\n"
        "        exec(compile(source, 'notebook cell', 'exec'), namespace)\n"
        "    except CadlagError as exc:\n"
        "        if 'client.deployments.create(' not in source:\n"
        "            raise\n"
        "        refusal = f'{type(exc).__name__}: {exc}'\n"
        "if namespace.get('client') is not None:\n"
        "    namespace['client'].close()\n"
        "print(json.dumps({'refusal': refusal, 'deployment_made': 'deployment_id' in namespace['demo_ids']}))\n"
    )


def _run_converted_script(
    script_path: Path, *, live_demo: bool, workspace: Path, extra_env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["CADLAG_STARTER_DEMO_LIVE"] = "1" if live_demo else "0"
    env.update(extra_env or {})
    # The live run writes its ingest CSV under the workspace. In the product suites the API runs in the same
    # container, so it reads that path, and no file lands in the Starter package directory (the working directory).
    env["CADLAG_WORKSPACE"] = str(workspace)
    return subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(STARTER_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=1200,
        check=False,
    )


def _script_summary(result: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    for line in reversed(result.stdout.splitlines()):
        if not line.strip():
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return cast("dict[str, Any]", parsed)
    raise AssertionError(
        f"Converted notebook script did not emit a JSON summary.\nSTDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )


def _script_failure(result: subprocess.CompletedProcess[str]) -> str:
    return (
        f"Converted notebook script failed with exit code {result.returncode}.\n"
        f"STDOUT:\n{result.stdout}\nSTDERR:\n{result.stderr}"
    )


def test_sdk_demo_notebook_has_no_outputs() -> None:
    notebook = _load_notebook()

    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        assert cell.get("outputs") == []
        assert cell.get("execution_count") is None


def test_sdk_demo_notebook_has_public_attribution() -> None:
    notebook = _load_notebook()
    first_cell = notebook["cells"][0]

    assert first_cell["cell_type"] == "markdown"
    assert "Apache-2.0 Starter example" in "".join(first_cell["source"])


def test_sdk_demo_notebook_references_public_trainer_module_paths() -> None:
    text = _notebook_text(_load_notebook())

    assert "cadlag_starter.trainers.tensorflow_basic" in text
    assert "cadlag_starter.trainers.pytorch_basic" in text


def test_sdk_demo_notebook_training_payloads_pass_a_label_and_every_training_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CADLAG_STARTER_DEMO_LIVE", "0")
    notebook = _load_notebook()
    namespace: dict[str, Any] = {}
    for cell_source in _code_cells(notebook):
        exec(compile(cell_source, str(NOTEBOOK_PATH), "exec"), namespace)

    expected_label = {
        "name": "starter_demo_next_return",
        "builder": "cadlag_sdk.labels:ForwardReturn",
        "params": {"source": "close", "bars_ahead": 1, "method": "simple", "name": "next_return"},
    }
    for payload in (namespace["tensorflow_training_payload"], namespace["pytorch_training_payload"]):
        assert payload["label"] == expected_label
        # Every setting the server would otherwise fill, and report as a warning, is passed.
        assert isinstance(payload.get("label_check_rows"), int)
        hyperparameters = payload["hyperparameters"]
        for key in ("epochs", "batch_size", "learning_rate", "window_size", "device"):
            assert hyperparameters.get(key) is not None, key


def test_backtest_requests_share_the_strategy_risk_profile_and_explicit_costs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CADLAG_STARTER_DEMO_LIVE", "0")
    namespace: dict[str, Any] = {}
    for source in _code_cells(_load_notebook()):
        exec(source, namespace)

    profile = namespace["strategy_payload"]["risk_profile_id"]
    assert profile
    for name in ("research_backtest_payload", "promotion_backtest_payload"):
        payload = namespace[name]
        assert payload.get("use_platform_portfolio") is True, name
        assert payload.get("risk_profile_id") == profile, name
        assert payload.get("fill_sim_config") == {
            "spread_bps": 10.0,
            "slippage_bps": 5.0,
            "commission_per_lot": 7.0,
            "lot_size": 100_000.0,
        }, name


@pytest.fixture
def backtest_reports(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> dict[str, str]:
    """Build the demo offline, then run its two result cells with distinct responses."""
    monkeypatch.setenv("CADLAG_STARTER_DEMO_LIVE", "0")
    namespace: dict[str, Any] = {}
    code = _code_cells(_load_notebook())
    research, promotion = [i for i, source in enumerate(code) if "client.backtest.run(" in source]
    for source in code[:research]:
        exec(source, namespace)

    client = Mock()
    namespace.update(LIVE_DEMO=True, client=client)
    costs = {"spread_bps": 10.0}
    metrics = {"total_pnl": -2.0, "sharpe_ratio": -0.3, "max_drawdown": 0.1}
    # Vary the two flags independently so using either one for both is visible.
    responses = [
        SimpleNamespace(
            **metrics,
            run_id="open-only",
            total_trades=0,
            win_rate=0.0,
            fills=[{"quantity": 2.0}],
            equity_curve=[{"position_value": 0.0}, {"position_value": 24.0}],
            run_settings={"fill_sim_config": costs, "fill_applied": False, "risk_applied": True},
        ),
        SimpleNamespace(
            **metrics,
            run_id="partial-close",
            total_trades=1,
            win_rate=0.0,
            fills=[{"quantity": 2.0}, {"quantity": 1.0}],
            equity_curve=[{"position_value": -24.0}, {"position_value": -12.0}],
            run_settings={"fill_sim_config": costs, "fill_applied": True, "risk_applied": False},
        ),
        SimpleNamespace(
            **metrics,
            run_id="missing-audit",
            total_trades=0,
            win_rate=0.0,
            fills=None,
            equity_curve=[],
            run_settings=None,
        ),
        SimpleNamespace(
            run_id="no-fills",
            total_pnl=0.0,
            sharpe_ratio=0.0,
            max_drawdown=0.0,
            total_trades=0,
            win_rate=0.0,
            fills=[],
            equity_curve=[{"position_value": 0.0}],
            run_settings={"risk_applied": True},
        ),
        SimpleNamespace(
            **metrics,
            run_id="no-curve",
            total_trades=2,
            win_rate=0.5,
            fills=None,
            equity_curve=None,
            run_settings={"fill_applied": True},
        ),
        SimpleNamespace(
            **metrics,
            run_id="missing-mark",
            total_trades=0,
            win_rate=0.0,
            fills=[{"quantity": 1.0}],
            equity_curve=[{"position_value": 12.0}, {}],
            run_settings={"fill_sim_config": costs, "fill_applied": None, "risk_applied": None},
        ),
    ]
    capsys.readouterr()
    reports: dict[str, str] = {}
    for response in responses:
        client.backtest.run.return_value = response
        exec(code[promotion if reports else research], namespace)
        reports[response.run_id] = capsys.readouterr().out
    return reports


@pytest.mark.parametrize(
    ("case", "fill_applied", "risk_applied", "fills", "exposure", "trades", "win_rate"),
    [
        ("open-only", "False", "True", "1", "24.0", "0", "N/A"),
        ("partial-close", "True", "False", "2", "-12.0", "1", "0.0"),
        ("missing-audit", "unknown", "unknown", "unknown", "unknown", "0", "N/A"),
        ("no-fills", "unknown", "True", "0", "0.0", "0", "N/A"),
        ("no-curve", "True", "unknown", "unknown", "unknown", "2", "0.5"),
        ("missing-mark", "unknown", "unknown", "1", "unknown", "0", "N/A"),
    ],
)
def test_backtest_reports_distinguish_unknowns_zeroes_and_closed_trades(
    backtest_reports: dict[str, str],
    case: str,
    fill_applied: str,
    risk_applied: str,
    fills: str,
    exposure: str,
    trades: str,
    win_rate: str,
) -> None:
    report = backtest_reports[case]
    title = "Research backtest:" if case == "open-only" else "Promotion backtest:"
    assert report.startswith(title)
    values = dict(line.strip().split(": ", 1) for line in report.splitlines() if line.startswith("  "))
    assert values == {
        "run_id": case,
        "fill_applied": fill_applied,
        "risk_applied": risk_applied,
        "total_pnl": "0.0" if case == "no-fills" else "-2.0",
        "sharpe_ratio": "0.0" if case == "no-fills" else "-0.3",
        "max_drawdown": "0.0" if case == "no-fills" else "0.1",
        "fills": fills,
        "ending_exposure": exposure,
        "total_trades": trades,
        "win_rate": win_rate,
    }
    if fill_applied == "False":
        assert "warning" in report.lower() and "cost" in report.lower()
    else:
        assert "warning" not in report.lower()


def test_sdk_demo_notebook_stops_the_deployment_in_its_own_last_cell() -> None:
    code = _code_cells(_load_notebook())
    paper_start = _paper_start_index(code)
    watch = [index for index, source in enumerate(code) if "client.live.get_metrics(" in source]

    assert [index for index, source in enumerate(code) if "client.deployments.stop(" in source] == [len(code) - 1]
    assert watch, "no cell reads the session's metrics"
    assert all(paper_start < index < len(code) - 1 for index in watch)
    assert "list_sessions" not in code[-1]
    assert "_wait_for_live_sessions(" not in code[-1]


def test_sdk_demo_notebook_cells_after_the_paper_start_do_nothing_without_a_deployment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CADLAG_STARTER_DEMO_LIVE", "0")
    code = _code_cells(_load_notebook())
    paper_start = _paper_start_index(code)
    namespace: dict[str, Any] = {}
    for cell_source in code[: paper_start + 1]:
        exec(compile(cell_source, str(NOTEBOOK_PATH), "exec"), namespace)

    # A live run whose paper start was refused: the cell raised before it stored a deployment ID.
    namespace["LIVE_DEMO"] = True
    namespace["client"] = _NoCallClient()
    namespace["demo_ids"].pop("deployment_id")
    for cell_source in code[paper_start + 1 :]:
        exec(compile(cell_source, str(NOTEBOOK_PATH), "exec"), namespace)


@pytest.mark.parametrize("live_demo", [False, True])
def test_sdk_demo_notebook_connect_cell_prints_the_mode_and_what_to_set(
    live_demo: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setenv("CADLAG_STARTER_DEMO_LIVE", "1" if live_demo else "0")
    monkeypatch.setenv("CADLAG_STARTER_DEMO_SUFFIX", "mode-test")
    monkeypatch.setenv("CADLAG_BASE_URL", "http://127.0.0.1:8765")
    monkeypatch.setenv("CADLAG_WORKSPACE", str(tmp_path))

    namespace: dict[str, Any] = {}
    exec(compile(_code_cells(_load_notebook())[0], str(NOTEBOOK_PATH), "exec"), namespace)
    if namespace["client"] is not None:
        namespace["client"].close()
    printed = capsys.readouterr().out

    if live_demo:
        assert "offline preview" not in printed.lower()
        assert "http://127.0.0.1:8765" in printed
    else:
        assert "offline preview" in printed.lower()
        assert "CADLAG_STARTER_DEMO_LIVE=1" in printed
        assert "CADLAG_BASE_URL" in printed


def test_sdk_demo_notebook_text_names_the_demo_shortcuts() -> None:
    markdown = _markdown_text(_load_notebook())

    # The sample is synthetic, the naive-forecast check is off and the trading report is filed by hand.
    for term in ("synthetic", "beat_naive_forecast", "PASS"):
        assert term in markdown, term


def test_sdk_demo_notebook_writes_the_ingest_file_under_the_workspace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    workspace = tmp_path / "work"
    workspace.mkdir()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    # The live sample's Parquet file keeps a temporary path, which this test also keeps inside tmp_path.
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    monkeypatch.setenv("CADLAG_STARTER_DEMO_LIVE", "1")
    monkeypatch.setenv("CADLAG_STARTER_DEMO_SUFFIX", "workspace-test")
    monkeypatch.setenv("CADLAG_WORKSPACE", str(workspace))
    monkeypatch.chdir(tmp_path)

    # Only the connect cell runs, so the notebook makes no call to an API.
    namespace: dict[str, Any] = {}
    exec(compile(_code_cells(_load_notebook())[0], str(NOTEBOOK_PATH), "exec"), namespace)
    namespace["client"].close()

    csv_path = namespace["INGEST_FILE_PATH"]
    assert csv_path == workspace / "cadlag_starter_sdk_demo_workspace-test.csv"
    assert csv_path.read_text(encoding="utf-8").startswith("datetime,open,high,low,close,volume\n")
    assert sorted(path.name for path in tmp_path.iterdir()) == ["scratch", "work"]


def test_sdk_demo_notebook_writes_to_the_current_folder_without_a_workspace(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setenv("CADLAG_STARTER_DEMO_LIVE", "1")
    monkeypatch.setenv("CADLAG_STARTER_DEMO_SUFFIX", "cwd-test")
    monkeypatch.delenv("CADLAG_WORKSPACE", raising=False)
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)

    namespace: dict[str, Any] = {}
    exec(compile(_code_cells(_load_notebook())[0], str(NOTEBOOK_PATH), "exec"), namespace)
    namespace["client"].close()

    assert namespace["INGEST_FILE_PATH"] == cwd / "cadlag_starter_sdk_demo_cwd-test.csv"
    assert namespace["INGEST_FILE_PATH"].is_file()


def test_sdk_demo_notebook_converted_script_executes_without_network(tmp_path: Path) -> None:
    result = _run_converted_script(_write_converted_script(tmp_path), live_demo=False, workspace=tmp_path)

    assert result.returncode == 0, _script_failure(result)

    summary = _script_summary(result)

    assert summary["live_demo"] is False
    assert summary["promotion_steps"] == ["TESTING", "VALIDATED", "PAPER_TRADING"]
    assert summary["ids"]["tensorflow_model_version_id"] == "tensorflow-model-demo"
    assert summary["ids"]["pytorch_model_version_id"] == "pytorch-model-demo"


def test_sdk_demo_notebook_executes_against_dev_api(tmp_path: Path) -> None:
    if os.getenv("CADLAG_STARTER_DEMO_LIVE") != "1":
        pytest.skip("Set CADLAG_STARTER_DEMO_LIVE=1 with a reachable API to execute the notebook")

    result = _run_converted_script(_write_converted_script(tmp_path), live_demo=True, workspace=tmp_path)

    assert result.returncode == 0, _script_failure(result)

    summary = _script_summary(result)

    assert "Training default applied" not in result.stderr
    # Both trainings show their validation outcome, both backtests their metrics, and the session its metrics.
    assert result.stdout.count("predictive_pass") >= 2
    for metric in ("sharpe_ratio", "max_drawdown", "fills:", "ending_exposure:", "total_trades", "win_rate"):
        assert result.stdout.count(metric) >= 2, metric
    assert result.stdout.count("fill_applied: True") == 2
    assert result.stdout.count("risk_applied: True") == 2
    assert "pass_fail" in result.stdout
    assert "equity" in result.stdout
    assert summary["live_demo"] is True
    assert summary["session_count"] >= 1
    assert summary["stopped_status"] == "STOPPED"
    assert summary["ids"]["tensorflow_model_version_id"] != "tensorflow-model-demo"
    assert summary["ids"]["pytorch_model_version_id"] != "pytorch-model-demo"


@pytest.mark.slow
def test_sdk_demo_notebook_refused_paper_start_leaves_the_later_cells_quiet(tmp_path: Path) -> None:
    if os.getenv("CADLAG_STARTER_DEMO_LIVE") != "1":
        pytest.skip("Set CADLAG_STARTER_DEMO_LIVE=1 with a reachable API to execute the notebook")
    script_path = tmp_path / "sdk_demo_cellwise.py"
    script_path.write_text(_cellwise_script_text(), encoding="utf-8")

    # The default broker lists no symbol CADLAGDEMO, so the server refuses the paper start.
    result = _run_converted_script(
        script_path, live_demo=True, workspace=tmp_path, extra_env={"CADLAG_STARTER_SYMBOL": "CADLAGDEMO"}
    )

    assert result.returncode == 0, _script_failure(result)
    summary = _script_summary(result)
    assert summary["deployment_made"] is False
    assert summary["refusal"].startswith("ValidationError: ")
    assert "CADLAGDEMO" in summary["refusal"]
