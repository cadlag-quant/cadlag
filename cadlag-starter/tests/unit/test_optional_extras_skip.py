# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""The optional-extra tests skip, and nothing fails, when the extras are not installed."""

from __future__ import annotations

import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
_MODULES = (
    "tests/unit/test_feature_builders_optional.py",
    "tests/unit/test_models_sklearn_random_forest.py",
)
_BLOCKED = ("talib", "sklearn", "joblib")
_LIBRARY_BOUND = {
    "test_feature_builders_optional": {
        "test_talib_builders_match_starting_point_golden_values",
        "test_talib_builder_reads_declared_source",
        "test_sklearn_trend_matches_closed_form_ols",
        "test_sklearn_builder_rejects_short_window",
        "test_optional_builders_pass_sdk_conformance",
    },
    "test_models_sklearn_random_forest": {"test_random_forest_fit_save_load_predict_round_trip"},
}


def test_optional_extra_tests_skip_without_extras(tmp_path: Path) -> None:
    report = tmp_path / "report.xml"
    # A fresh interpreter in which importing any of the extras fails, as in an install without them.
    script = (
        "import sys\n"
        f"for name in {_BLOCKED!r}:\n"
        "    sys.modules[name] = None\n"
        "import pytest\n"
        "sys.exit(pytest.main(sys.argv[1:]))\n"
    )
    command = [
        sys.executable,
        "-c",
        script,
        "-p",
        "no:cacheprovider",
        "-q",
        "-rs",
        f"--junitxml={report}",
        *_MODULES,
    ]

    result = subprocess.run(command, cwd=_PACKAGE_ROOT, capture_output=True, text=True, timeout=300, check=False)

    assert result.returncode == 0, result.stdout + result.stderr
    outcomes: dict[tuple[str, str], str] = {}
    for case in ET.parse(report).getroot().iter("testcase"):
        module = case.get("classname", "").rsplit(".", 1)[-1]
        children = {child.tag for child in case}
        outcome = "failed" if children & {"failure", "error"} else "skipped" if "skipped" in children else "passed"
        outcomes[(module, case.get("name", ""))] = outcome
    assert "failed" not in outcomes.values(), outcomes
    for module, names in _LIBRARY_BOUND.items():
        for name in names:
            assert outcomes.get((module, name)) == "skipped", (module, name, outcomes)
    assert (
        outcomes[("test_feature_builders_optional", "test_sklearn_builder_rejects_unsupported_indicator")] == "passed"
    )
