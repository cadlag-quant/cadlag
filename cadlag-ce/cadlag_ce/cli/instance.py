# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""The ``cadlag instance`` command: check a persistent instance, then serve it."""




from __future__ import annotations

import enum
import json
import os
import sys
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    import argparse

    from alembic.config import Config
    from alembic.script import ScriptDirectory
    from sqlalchemy.engine import Connection

    from cadlag_ce.core.config import StorageSettings

DATA_EPOCH: Final = 1
DATA_EPOCH_MARKER: Final = "cadlag-data-epoch.json"
_MARKER_TEMPORARY: Final = f"{DATA_EPOCH_MARKER}.tmp"
_VERSION_TABLE: Final = "alembic_version"
_TRUTHY: Final = frozenset({"1", "true"})


class InstanceRefused(Exception):  # noqa: N818 - the name the command's text and tests use
    """A start that the instance check refuses; the message is the text for the operator."""


class InstanceOutcome(enum.Enum):
    """What the instance check did when it let a start go on."""

    INITIALISED = "initialised"
    MARKED = "marked"
    CURRENT = "current"
    UPGRADED = "upgraded"


def _one_line(value: object) -> str:
    return " ".join(str(value).split())


def find_migration_tree() -> Path:
    """Return the ``migrations`` directory that sits beside the ``cadlag_ce`` package.

    The Cadlag Docker bundle and a source checkout have it; a wheel install does not.
    A directory counts only when it holds ``alembic.ini``, ``env.py`` and ``versions/``.
    """
    import cadlag_ce

    candidate = Path(cadlag_ce.__file__).resolve().parents[1] / "migrations"
    if (candidate / "alembic.ini").is_file() and (candidate / "env.py").is_file() and (candidate / "versions").is_dir():
        return candidate
    raise InstanceRefused(
        "no migration tree sits beside the cadlag_ce package. This command runs in the Cadlag Docker bundle "
        "(cadlag-docker/) or in a source checkout, not in a wheel install; see the README of the bundle"
    )


def _storage_roots(storage: StorageSettings) -> list[Path]:
    return [Path(value) for value in storage.model_dump().values() if isinstance(value, str)]


def lakehouse_is_empty(storage: StorageSettings) -> bool:
    """Return whether no file sits under any configured storage root.

    Directories alone do not count, and a root that does not exist is empty. The temporary file of an
    interrupted marker write is not data.
    """
    parquet_root = Path(storage.parquet_root)
    for root in _storage_roots(storage):
        if not root.exists():
            continue
        if not root.is_dir():
            return False
        for directory, _, names in os.walk(root):
            for name in names:
                if name == _MARKER_TEMPORARY and Path(directory) == parquet_root:
                    continue
                return False
    return True


def _marker_path(storage: StorageSettings) -> Path:
    return Path(storage.parquet_root) / DATA_EPOCH_MARKER


def _marker_present(storage: StorageSettings) -> bool:
    """Return whether the data-epoch marker exists; refuse one that is unreadable or of another epoch."""
    path = _marker_path(storage)
    if not path.exists():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise InstanceRefused(
            f"the data-epoch marker {path} cannot be read ({_one_line(error)}); it belongs to another data epoch "
            "or the lakehouse is damaged"
        ) from error
    epoch = payload.get("data_epoch") if isinstance(payload, dict) else None
    if type(epoch) is not int or epoch != DATA_EPOCH:
        raise InstanceRefused(
            f"the data-epoch marker {path} names data epoch {epoch!r}, and this platform serves data epoch {DATA_EPOCH}"
        )
    return True


def _write_marker(storage: StorageSettings) -> None:
    """Write the marker to a temporary file and move it into place."""
    path = _marker_path(storage)
    temporary = path.with_name(_MARKER_TEMPORARY)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps({"data_epoch": DATA_EPOCH}))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except OSError as error:
        raise InstanceRefused(f"cannot write the data-epoch marker {path}: {_one_line(error)}") from error


def _alembic(migrations: Path) -> tuple[Config, ScriptDirectory]:
    from alembic.config import Config
    from alembic.script import ScriptDirectory

    config = Config(str(migrations / "alembic.ini"))
    # A "%" in the path is doubled, as ConfigParser interpolation reads it.
    config.set_main_option("script_location", str(migrations).replace("%", "%%"))
    # The command's output is its own lines, so the migration environment adds no log output to it.
    config.attributes["configure_logger"] = False
    return config, ScriptDirectory.from_config(config)


def _recorded_revisions(connection: Connection, tables: list[str]) -> list[str]:
    from sqlalchemy import text

    if _VERSION_TABLE not in tables:
        return []
    return list(connection.execute(text(f"SELECT version_num FROM {_VERSION_TABLE}")).scalars())


def _any_rows(connection: Connection, tables: list[str]) -> bool:
    from sqlalchemy import text

    quote = connection.dialect.identifier_preparer.quote
    return any(
        connection.execute(text(f"SELECT EXISTS (SELECT 1 FROM public.{quote(table)})")).scalar()
        for table in tables
        if table != _VERSION_TABLE
    )


def _failing_revision(script: ScriptDirectory, error: BaseException) -> str | None:
    """Name the revision whose file the traceback of a failed migration passes through."""
    files = {str(Path(revision.path).resolve()): revision.revision for revision in script.walk_revisions()}
    for frame in reversed(traceback.extract_tb(error.__traceback__)):
        found = files.get(str(Path(frame.filename).resolve()))
        if found is not None:
            return found
    return None


def _migrate(config: Config, script: ScriptDirectory, current: str | None) -> None:
    """Migrate to head in the one transaction Alembic runs; a failure leaves the revision as it was."""
    from alembic import command

    try:
        command.upgrade(config, "head")
    except Exception as error:
        failing = _failing_revision(script, error)
        where = f"at revision {failing}" if failing else "before it reached head"
        raise InstanceRefused(
            f"migration to head failed {where}: {_one_line(error)}; the database stays at "
            f"{current if current else 'no revision'}"
        ) from error


def check_instance(storage: StorageSettings, migrations: Path, *, upgrade: bool) -> InstanceOutcome:
    """Check that the database, the lakehouse and the schema belong together, and migrate when allowed.

    A start that the check cannot let go on raises ``InstanceRefused``. The database is read through the
    PostgreSQL setting, the one URL that the migration environment reads too.
    """
    from sqlalchemy import create_engine, exc, inspect, pool

    from cadlag_ce.core.config import PostgresSettings

    marker = _marker_present(storage)
    url = PostgresSettings().sync_url()
    config, script = _alembic(migrations)
    head = script.get_current_head()
    if head is None:
        raise InstanceRefused(f"the migration tree {migrations} holds no revision")
    engine = create_engine(url, poolclass=pool.NullPool)
    try:
        with engine.connect() as connection:
            tables = sorted(inspect(connection).get_table_names(schema="public"))
            revisions = _recorded_revisions(connection, tables)
            registry_rows = _any_rows(connection, tables)
    except exc.OperationalError as error:
        raise InstanceRefused(
            f"cannot reach the database at {url.host or 'the local socket'}"
            f"{f':{url.port}' if url.port else ''}: {_one_line(error.orig or error)}"
        ) from None
    finally:
        engine.dispose()

    if not tables:
        if marker or not lakehouse_is_empty(storage):
            raise InstanceRefused(
                "the database is empty beside a lakehouse that holds data (a data-epoch marker or files); "
                "restore a backup, or remove the lakehouse for a fresh start"
            )
        _migrate(config, script, None)
        _write_marker(storage)
        return InstanceOutcome.INITIALISED
    if len(revisions) != 1:
        raise InstanceRefused(
            "the database holds tables but no single recorded schema revision "
            f"({'none' if not revisions else ', '.join(sorted(revisions))})"
        )
    revision = revisions[0]
    if revision not in {known.revision for known in script.walk_revisions()}:
        raise InstanceRefused(
            f"the database is at revision {revision}, which this platform's migration tree does not know "
            f"(it is ahead of {head} or from another build)"
        )
    if revision == head:
        if marker:
            return InstanceOutcome.CURRENT
        if not registry_rows and lakehouse_is_empty(storage):
            _write_marker(storage)
            return InstanceOutcome.MARKED
        raise InstanceRefused(
            f"the database is at {head} with no data-epoch marker beside it, and it holds registry rows or the "
            "lakehouse holds files; restore a backup of the instance"
        )
    if not marker:
        raise InstanceRefused(
            f"the database is at revision {revision}, behind {head}, and has no data-epoch marker; "
            "restore a backup of the instance"
        )
    if not upgrade:
        raise InstanceRefused(
            f"the database is at revision {revision}, behind {head}; start with --upgrade "
            "(CADLAG_INSTANCE_UPGRADE=1) to migrate it, after a backup"
        )
    _migrate(config, script, revision)
    return InstanceOutcome.UPGRADED


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUTHY


def _server_environment(args: argparse.Namespace) -> dict[str, str]:
    """Return the environment of the server, with the user base of the overlay when a requirements file is named."""
    environment: dict[str, str] = dict(os.environ)
    if not args.requirements:
        return environment
    absent = [
        f"{flag} (or {variable})"
        for flag, variable, value in (
            ("--constraints", "CADLAG_INSTANCE_CONSTRAINTS", args.constraints),
            ("--overlay", "CADLAG_INSTANCE_OVERLAY", args.overlay),
        )
        if not value
    ]
    if absent:
        raise InstanceRefused(f"--requirements needs {' and '.join(absent)} beside it")
    from cadlag_ce.cli import instance_overlay

    paths = instance_overlay.OverlayPaths(Path(args.requirements), Path(args.constraints), Path(args.overlay))
    environment["PYTHONUSERBASE"] = str(instance_overlay.prepare_overlay(paths))
    return environment


def _outcome_line(outcome: InstanceOutcome, migrations: Path) -> str:
    """Name what the instance check did, and for a migration the revision it reached."""
    if outcome is InstanceOutcome.UPGRADED:
        _, script = _alembic(migrations)
        return f"{outcome.value} to {script.get_current_head()}"
    return str(outcome.value)


def _cmd_instance_start(args: argparse.Namespace) -> int:
    """Check the instance, prepare the overlay, then replace this process with the server.

    With ``--check-only`` it ends after the check, which includes the migration that ``--upgrade`` permits.
    """
    from cadlag_ce.core.config import Settings

    try:
        migrations = find_migration_tree()
        settings = Settings()
        outcome = check_instance(settings.storage, migrations, upgrade=bool(args.upgrade))
        if args.check_only:
            print(f"cadlag instance start: {_outcome_line(outcome, migrations)}")
            return 0
        environment = _server_environment(args)
    except InstanceRefused as error:
        print(f"cadlag instance start: {_one_line(error)}", file=sys.stderr)
        return 1
    except ValueError as error:
        print(f"cadlag instance start: the settings are invalid: {_one_line(error)}", file=sys.stderr)
        return 1

    command = [
        sys.executable,
        "-m",
        "uvicorn",
        "cadlag_ce.server:app",
        "--host",
        settings.server.host,
        "--port",
        str(settings.server.port),
        "--workers",
        "1",
        "--timeout-graceful-shutdown",
        "5",
    ]
    sys.stdout.flush()
    sys.stderr.flush()
    # The server replaces this process, so its interpreter reads the user site as it is by now.
    os.execve(sys.executable, command, environment)


def register_instance_command(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Register the CE instance command tree on the SDK root parser."""
    instance = subparsers.add_parser("instance", help="Run the persistent runtime instance.")
    commands = instance.add_subparsers(dest="instance_command", metavar="<command>")

    start = commands.add_parser(
        "start",
        help="Check the instance's database and lakehouse, then start the server.",
    )
    start.add_argument(
        "--upgrade",
        action="store_true",
        default=_env_flag("CADLAG_INSTANCE_UPGRADE"),
        help=(
            "Migrate a database that is behind the platform's schema to the current one before serving "
            "(default: on when CADLAG_INSTANCE_UPGRADE is 1 or true)."
        ),
    )
    start.add_argument(
        "--check-only",
        action="store_true",
        help=(
            "Check the instance, with the migration that --upgrade permits, print the outcome and exit "
            "without preparing the overlay or starting the server."
        ),
    )
    start.add_argument(
        "--requirements",
        metavar="FILE",
        default=os.environ.get("CADLAG_INSTANCE_REQUIREMENTS") or None,
        help=(
            "Install this requirements file into the overlay of user packages before serving; needs "
            "--constraints and --overlay (default: CADLAG_INSTANCE_REQUIREMENTS; none skips the overlay)."
        ),
    )
    start.add_argument(
        "--constraints",
        metavar="FILE",
        default=os.environ.get("CADLAG_INSTANCE_CONSTRAINTS") or None,
        help="The constraints file the overlay installs under (default: CADLAG_INSTANCE_CONSTRAINTS).",
    )
    start.add_argument(
        "--overlay",
        metavar="DIR",
        default=os.environ.get("CADLAG_INSTANCE_OVERLAY") or None,
        help="The directory that holds the overlay (default: CADLAG_INSTANCE_OVERLAY).",
    )
    start.set_defaults(_cadlag_handler=_cmd_instance_start)
