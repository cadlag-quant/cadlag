# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Check the public release's names, versions and dependency relationships."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import tomllib

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("cadlag-sdk", "cadlag-ce", "cadlag-starter", "cadlag-quant")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref", help="Require refs/tags/vVERSION to match all packages")
    args = parser.parse_args()
    projects = {}
    for name in PACKAGES:
        config = tomllib.loads((ROOT / name / "pyproject.toml").read_text())
        project = config["project"]
        assert project["name"] == name, f"Unexpected distribution name: {name}"
        assert (ROOT / name / project["readme"]).is_file(), f"Missing README: {name}"
        projects[name] = project
        for group, providers in project.get("entry-points", {}).items():
            assert group.startswith("cadlag."), group
            for provider in providers.values():
                module = provider.split(":")[0].replace(".", "/")
                assert any((ROOT / name / (module + suffix)).is_file() for suffix in (".py", "/__init__.py")), provider
        for provider in project.get("scripts", {}).values():
            module = provider.split(":")[0].replace(".", "/")
            assert (ROOT / name / (module + ".py")).is_file(), provider

    versions = {p["version"] for p in projects.values()}
    assert len(versions) == 1, f"Package versions differ: {versions}"
    version = versions.pop()
    if args.ref:
        assert args.ref == f"refs/tags/v{version}", f"Select tag v{version}; got {args.ref}"
    assert set(projects["cadlag-quant"]["dependencies"]) == {
        f"{name}=={version}" for name in PACKAGES if name != "cadlag-quant"
    }, "Umbrella must install exactly the three matching public releases"
    for name in ("cadlag-ce", "cadlag-starter"):
        assert any(dep.startswith(f"cadlag-sdk>={version},") for dep in projects[name]["dependencies"]), name

    skipped = {".git", "build", "dist", "__pycache__", ".pytest_cache", ".venv"}
    for path in ROOT.rglob("*"):
        if any(part in skipped or part.endswith(".egg-info") for part in path.relative_to(ROOT).parts):
            continue
        if not path.is_file():
            continue
        data = path.read_bytes()
        if b"\0" in data:
            continue
        try:
            source = data.decode("utf-8")
        except UnicodeDecodeError:
            continue
        if path.suffix == ".py":
            ast.parse(source, filename=str(path))
        elif path.suffix in {".json", ".ipynb"}:
            json.loads(source)

    bundle = ROOT / "cadlag-docker"
    metadata = json.loads((bundle / "release-metadata.json").read_text())
    assert set(metadata) == {
        "schema_version", "release_tag", "dependency_lock", "platform_config", "runtime_images", "payload_files"
    }, "Unexpected runtime manifest fields"
    assert metadata["schema_version"] == 1, "Unsupported runtime manifest version"
    assert set(metadata["platform_config"]) == {"rendered_sha256"}, "Unexpected platform config fields"
    for name, expected in metadata["payload_files"].items():
        actual = hashlib.sha256((bundle / name).read_bytes()).hexdigest()
        assert actual == expected, f"Docker payload checksum mismatch: {name}"
    assert metadata["dependency_lock"]["sha256"] == metadata["payload_files"]["requirements.lock"]
    assert metadata["platform_config"]["rendered_sha256"] == metadata["payload_files"]["configs/platform.yaml"]
    print(f"Validated four Cadlag {version} packages, plugin paths, source syntax and Docker payload checksums")


if __name__ == "__main__":
    main()
