# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Check the public release's names, versions and dependency relationships."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import stat
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = ("cadlag-sdk", "cadlag-ce", "cadlag-starter", "cadlag-quant")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ref", help="Require refs/tags/vVERSION to match all packages")
    mode.add_argument("--bundle-path", type=Path, help="Check only the Docker bundle at this path")
    args = parser.parse_args()
    if args.bundle_path is not None:
        check_bundle(args.bundle_path)
        print("Validated Docker payload checksums")
        return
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

    check_bundle(ROOT / "cadlag-docker", version)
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

    print(f"Validated four Cadlag {version} packages, plugin paths, source syntax and Docker payload checksums")


def require(condition: bool, detail: str) -> None:
    if not condition:
        raise ValueError(detail)


def check_layout(bundle: Path, files: set[str], legacy: bool) -> None:
    for directory in (bundle, bundle / "configs"):
        require(not directory.is_symlink() and directory.is_dir(), "Unexpected Docker directory")
        for entry in directory.iterdir():
            name = entry.relative_to(bundle).as_posix()
            mode = entry.lstat().st_mode
            if name == "configs":
                require(stat.S_ISDIR(mode), "Expected a Docker config directory")
                continue
            require(name in files and stat.S_ISREG(mode), f"Unexpected Docker entry: {name}")
            if not legacy or name == "cadlag":
                require(bool(mode & stat.S_IXUSR) == (name == "cadlag"), f"Wrong Docker Git mode: {name}")
            files.remove(name)
    require(not files, f"Missing Docker files: {sorted(files)}")


def check_wheels(bundle: Path, version: str, canonical: bool, metadata: dict[str, object]) -> None:
    packages = ("cadlag-ce", "cadlag-sdk", "cadlag-starter")
    data = (bundle / "wheels.lock").read_bytes()
    lines = data.decode("ascii").splitlines(keepends=True)
    require(len(lines) == len(packages), "Expected three runtime wheel pins")
    sums = (bundle.parent / "SHA256SUMS").read_bytes().splitlines() if canonical else []
    wheels = []
    for package, line in zip(packages, lines, strict=True):
        pin = f"{package}=={version} --hash=sha256:"
        match = re.fullmatch(re.escape(pin) + r"([0-9a-f]{64})\n", line)
        if not match:
            raise ValueError(f"Invalid wheel lock entry for {package}")
        digest = match[1]
        wheels.append({"name": package, "version": version, "sha256": digest})
        if canonical:
            filename = f"{package.replace('-', '_')}-{version}-py3-none-any.whl".encode()
            rows = [row for row in sums if row.endswith(b"  " + filename)]
            require(rows == [digest.encode() + b"  " + filename], f"Wheel differs from SHA256SUMS: {package}")
    identity = {"path": "wheels.lock", "sha256": hashlib.sha256(data).hexdigest(), "wheels": wheels}
    require(metadata["wheel_lock"] == identity, "Wheel lock identity mismatch")


def check_bundle(bundle: Path, version: str | None = None) -> None:
    require(not bundle.is_symlink() and bundle.is_dir(), "Invalid Docker bundle directory")
    path = bundle / "release-metadata.json"
    require(not path.is_symlink() and path.is_file(), "Expected regular Docker metadata")
    raw = path.read_bytes()
    metadata = json.loads(raw)
    require(isinstance(metadata, dict), "Expected a Docker metadata object")
    schema = metadata.get("schema_version")
    require(type(schema) is int and schema in (1, 2), "Unsupported runtime manifest version")
    legacy = schema == 1
    fields = {"schema_version", "release_tag", "dependency_lock", "platform_config", "runtime_images", "payload_files"}
    files = {
        "Dockerfile",
        "Dockerfile.dockerignore",
        "README.md",
        "cadlag",
        "configs/platform.yaml",
        "docker-compose.yml",
        "release.env.example",
        "requirements.lock",
    }
    if not legacy:
        fields.add("wheel_lock")
        files.update({"LICENSE", "wheels.lock"})
    require(set(metadata) == fields, "Unexpected runtime manifest fields")
    canonical = json.dumps(metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
    require(raw == canonical.encode(), "Noncanonical runtime manifest")
    check_layout(bundle, files | {path.name}, legacy)
    payload = metadata["payload_files"]
    require(isinstance(payload, dict) and set(payload) == files, "Unexpected Docker payload files")
    for name, expected in payload.items():
        actual = hashlib.sha256((bundle / name).read_bytes()).hexdigest()
        require(actual == expected, f"Docker payload checksum mismatch: {name}")
    require(metadata["platform_config"] == {"rendered_sha256": payload["configs/platform.yaml"]}, "Config mismatch")
    dependency = {
        "path": "requirements.lock",
        "sha256": payload["requirements.lock"],
        "python_version": "3.11",
        "platform": "linux_x86_64",
    }
    require(metadata["dependency_lock"] == dependency, "Dependency lock mismatch")
    tag = metadata["release_tag"]
    require(isinstance(tag, str) and bool(re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", tag)), "Invalid Docker release tag")
    require(version is None or tag == "v" + version, "Docker tag differs from packages")
    if legacy:
        require(version is None or not (bundle.parent / "SHA256SUMS").exists(), "Current releases require schema 2")
        return

    packages = set()
    for line in (bundle / "requirements.lock").read_text(encoding="utf-8").splitlines():
        pin = line.strip()
        if not pin or pin.startswith("#"):
            continue
        match = re.fullmatch(r"([A-Za-z0-9][A-Za-z0-9._-]*)==(\S+) --hash=sha256:[0-9a-f]{64}", pin)
        if not match:
            raise ValueError("Invalid dependency lock entry")
        name = match[1].lower().replace("_", "-")
        require(name not in packages and name != "triton" and not name.startswith("nvidia-"), "Invalid dependency")
        require(name != "torch" or match[2].endswith("+cpu"), "Expected CPU torch")
        packages.add(name)
    require(bool(packages), "Empty dependency lock")

    env = {}
    for line in (bundle / "release.env.example").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        key, sep, value = line.partition("=")
        require(bool(sep) and key not in env, "Invalid Docker release environment")
        env[key] = value
    require(env.pop("CADLAG_VERSION", None) == tag[1:], "Docker environment version mismatch")
    require(env.pop("CADLAG_SOURCE_COMMIT", None) == "unknown", "Unexpected Docker source identity")
    require(set(env) == {"CADLAG_POSTGRES_IMAGE", "CADLAG_QUESTDB_IMAGE", "CADLAG_PYTHON_BASE_IMAGE"}, "Image keys")
    for image in env.values():
        require(
            bool(re.fullmatch(r"[a-z0-9][a-z0-9._/-]*(?::[A-Za-z0-9._-]+)?@sha256:[0-9a-f]{64}", image)),
            "Docker image missing digest",
        )
    require(env == metadata["runtime_images"], "Docker image mismatch")

    # The public check runs before package installation. Pin the build inputs independently of the manifest.
    pins = {
        "docker-compose.yml": "c9a992b49743180ceff80f67d4d627a1556d19d054faf84fe7ceefa66f2c54b2",
        "Dockerfile.dockerignore": "ccf463c13ecb1470727ba47ee81603746fe912aee0b3fde08f129440e8af8a47",
    }
    for name, digest in pins.items():
        require(payload[name] == digest, f"Unexpected public build input: {name}")
    dockerfile = (bundle / "Dockerfile").read_bytes()
    template = dockerfile.replace(
        f"ARG CADLAG_VERSION={tag[1:]}\n".encode(), b"ARG CADLAG_VERSION={{CADLAG_VERSION}}\n", 1
    )
    require(
        template != dockerfile
        and hashlib.sha256(template).hexdigest() == "b68de0893137a03d7e894d250fe547474d45eb2e148ab31de5607250acb2d7c5",
        "Unexpected release Dockerfile",
    )
    check_wheels(bundle, tag[1:], version is not None, metadata)


if __name__ == "__main__":
    main()
