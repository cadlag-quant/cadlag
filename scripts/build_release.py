# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Build each public wheel and sdist into one distribution directory.

The build runs in a fresh virtual environment that holds exactly the tool versions in
``build-toolchain.json``, without build isolation, so every build of the same release tag yields
distributions with the same content. Each package is copied twice, once for its sdist and once for its
wheel, so neither build sees the other's residue.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("cadlag-sdk", "cadlag-ce", "cadlag-starter", "cadlag-quant")
TOOLCHAIN = ROOT / "build-toolchain.json"
TOOLS = ("Cython", "pip", "setuptools", "wheel")
IGNORED = (".git", "__pycache__", ".pytest_cache", "*.egg-info", "build", "dist")
SDIST_CODE = "import sys\nfrom setuptools import build_meta\nprint(build_meta.build_sdist(sys.argv[1]))\n"
TIMEOUT = 900


def _run(command: list[str], cwd: Path | None = None) -> None:
    subprocess.run(command, check=True, timeout=TIMEOUT, cwd=cwd)


def _pins() -> list[str]:
    packages = json.loads(TOOLCHAIN.read_text(encoding="utf-8"))["packages"]
    if set(packages) != set(TOOLS):
        raise SystemExit(f"{TOOLCHAIN.name} must pin exactly {', '.join(TOOLS)}")
    return [f"{name}=={packages[name]}" for name in TOOLS]


def main() -> None:
    _run([sys.executable, str(ROOT / "scripts/check_release.py")])
    dist = ROOT / "dist"
    if any(dist.glob("*")):
        raise SystemExit("dist/ must be empty before building a release")
    dist.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cadlag-build-") as temporary:
        work = Path(temporary)
        _run([sys.executable, "-m", "venv", str(work / "venv")])
        python = str(work / "venv" / "bin" / "python")
        _run([python, "-m", "pip", "install", "--disable-pip-version-check", "--no-deps", *_pins()])
        for package in PACKAGES:
            for kind in ("sdist", "wheel"):
                source = work / kind / package
                shutil.copytree(ROOT / package, source, ignore=shutil.ignore_patterns(*IGNORED))
                if kind == "sdist":
                    _run([python, "-c", SDIST_CODE, str(dist)], cwd=source)
                else:
                    wheel = ["-m", "pip", "wheel", "--disable-pip-version-check", "--no-build-isolation", "--no-deps"]
                    _run([python, *wheel, "--wheel-dir", str(dist), str(source)], cwd=source)


if __name__ == "__main__":
    main()
