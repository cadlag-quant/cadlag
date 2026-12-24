# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Cadlag CE run-time settings.

Set ``CADLAG_CONFIG_FILE`` to the absolute path of a YAML file to replace
the default ``platform.yaml``. An installed package includes its own defaults.
Environment variables take precedence; the pattern is
``CADLAG_{SECTION}_{KEY}`` (e.g. ``CADLAG_SERVER_PORT``).

Note: The full four-level resolution order (defaults → YAML → env → DB
overrides) is handled by ConfigService. This module handles the first
three levels only, which is sufficient for server startup.
"""





from __future__ import annotations

import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import yaml
from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

if TYPE_CHECKING:
    from sqlalchemy.engine import URL

# The driver names of a PostgreSQL URL that ``PostgresSettings.sync_url()`` converts or keeps.
_POSTGRESQL_DRIVERS = frozenset({"postgresql", "postgresql+asyncpg", "postgresql+psycopg2"})


def _yaml_path(package: Path) -> Path:
    """Select the configuration independently of the working directory."""
    selected = os.environ.get("CADLAG_CONFIG_FILE")
    if selected is not None:
        return Path(selected)
    project = package.parent
    if project.name == "platform" and (project / "pyproject.toml").is_file():
        return project.parent / "configs" / "platform.yaml"
    return package / "platform.yaml"


def _load_yaml(path: Path) -> dict[str, Any]:
    """Load a YAML file, expanding ``${VAR:-default}`` placeholders.

    Only performs simple ``${VAR:-default}`` and ``${VAR}`` substitutions
    during YAML load. Complex expressions are not supported.

    Args:
        path: Path to the YAML file.

    Returns:
        Parsed config dict with env-var placeholders resolved.
    """
    if not path.is_absolute():
        raise ValueError(f"CADLAG_CONFIG_FILE must be an absolute path, got {path}")
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError, ValueError) as error:
        raise ValueError(f"cannot read platform configuration at {path}") from error

    def _replace(m: re.Match[str]) -> str:
        var, _, default = m.group(1).partition(":-")
        return os.environ.get(var, default)

    text = re.sub(r"\$\{([^}]+)\}", _replace, text)
    try:
        result = yaml.safe_load(text)
    except (yaml.YAMLError, ValueError, RecursionError):
        # Parser diagnostics can include credentials from the expanded YAML.
        raise ValueError(f"invalid YAML in platform configuration at {path}") from None
    if not isinstance(result, dict):
        raise ValueError(f"platform configuration at {path} must be a YAML mapping")
    return result


_YAML_PATH = _yaml_path(Path(__file__).resolve().parents[1])
_UNLOADED: dict[str, Any] = {}
_YAML_CONFIG = _UNLOADED


def _configuration() -> dict[str, Any]:
    """Defer file errors until settings construction so CLI plugins can register."""
    global _YAML_CONFIG
    if _YAML_CONFIG is _UNLOADED:
        _YAML_CONFIG = _load_yaml(_YAML_PATH)
    return _YAML_CONFIG


def _yaml(section: str, key: str, default: Any = None) -> Any:
    values = _configuration().get(section, {})
    if not isinstance(values, dict):
        raise ValueError(f"platform.yaml section {section} must be a mapping")
    value = values.get(key, default)
    if section == "database" and not isinstance(value, dict):
        raise ValueError(f"platform.yaml database.{key} must be a mapping")
    return value


class _UsesPlatformFile:
    """Require a valid configuration even when environment variables supply every field."""

    def __init__(self, **values: Any) -> None:
        _configuration()
        super().__init__(**values)


def _canonical_local_path(value: str) -> str:
    """Bind a configured local path to the process startup directory."""
    path = Path(value).expanduser()
    if path.is_absolute():
        return str(path)
    return str(path.resolve())


class ServerSettings(_UsesPlatformFile, BaseSettings):
    host: str = Field(
        default_factory=lambda: _yaml("server", "host", "127.0.0.1"),
        description="Address the API server listens on when `cadlag instance start` starts it.",
    )
    port: int = Field(
        default_factory=lambda: int(_yaml("server", "port", 8000)),
        description="Port the API server listens on when `cadlag instance start` starts it.",
    )
    safe_start: bool = Field(
        default_factory=lambda: _yaml("server", "safe_start", False),
        validate_default=True,
        description=(
            "Start without connecting brokers, starting the model watcher or recovering deployments, "
            "and refuse deployment and session writes."
        ),
    )
    cors_origins: list[str] = Field(
        default_factory=lambda: _yaml("server", "cors_origins", ["http://localhost:5173"]),
        description="Browser origins allowed to call the API from another origin (CORS).",
    )

    model_config = SettingsConfigDict(env_prefix="CADLAG_SERVER_", extra="ignore")


class PostgresSettings(_UsesPlatformFile, BaseSettings):
    url: str = Field(
        default_factory=lambda: _yaml("database", "postgresql", {}).get(
            "url",
            "postgresql+asyncpg://cadlag:cadlag_dev@localhost:5432/cadlag",
        ),
        description=(
            "URL of the PostgreSQL database that the server, the maintenance commands and the schema migrations "
            "connect to."
        ),
    )
    pool_size: int = Field(
        default_factory=lambda: int(_yaml("database", "postgresql", {}).get("pool_size", 20)),
        description=(
            "Largest number of connections that the PostgreSQL connection pool of the server, or of a maintenance "
            "command, opens."
        ),
    )

    model_config = SettingsConfigDict(env_prefix="CADLAG_DATABASE_POSTGRESQL_", extra="ignore")

    def sync_url(self) -> URL:
        """Return the configured URL with the synchronous ``psycopg2`` driver.

        The asyncpg URL the application uses, or a bare ``postgresql`` URL, is
        converted; the password stays as parsed, so a percent-encoded password
        survives. Any other backend or driver raises ``ValueError`` naming it.
        """
        from sqlalchemy.engine import make_url

        parsed = make_url(self.url)
        if parsed.drivername not in _POSTGRESQL_DRIVERS:
            raise ValueError(f"unsupported database backend {parsed.drivername!r}: only PostgreSQL is supported")
        return parsed.set(drivername="postgresql+psycopg2")


class QuestDBSettings(_UsesPlatformFile, BaseSettings):
    host: str = Field(
        default_factory=lambda: _yaml("database", "questdb", {}).get("host", "localhost"),
        description="Host name of the QuestDB server.",
    )
    port: int = Field(
        default_factory=lambda: int(_yaml("database", "questdb", {}).get("port", 9009)),
        description="Port for writes to QuestDB over Influx Line Protocol (ILP).",
    )
    http_port: int = Field(
        default_factory=lambda: int(_yaml("database", "questdb", {}).get("http_port", 9000)),
        description="Port of QuestDB's HTTP endpoint, which the server's health check probes.",
    )
    pg_port: int = Field(
        default_factory=lambda: int(_yaml("database", "questdb", {}).get("pg_port", 8812)),
        description="Port of QuestDB's PostgreSQL wire endpoint, which every SQL connection to QuestDB uses.",
    )
    pg_user: str = Field(
        default_factory=lambda: str(_yaml("database", "questdb", {}).get("pg_user", "admin")),
        description="User name for QuestDB's PostgreSQL wire endpoint.",
    )
    pg_password: SecretStr = Field(
        default_factory=lambda: SecretStr(str(_yaml("database", "questdb", {}).get("pg_password", "quest"))),
        description="Password for QuestDB's PostgreSQL wire endpoint.",
    )

    model_config = SettingsConfigDict(env_prefix="CADLAG_DATABASE_QUESTDB_", extra="ignore")


class StorageSettings(_UsesPlatformFile, BaseSettings):
    parquet_root: str = Field(
        default_factory=lambda: _yaml("storage", "parquet_root", "./lakehouse"),
        description=(
            "Root folder of the Parquet lakehouse: bars, dataset snapshots, features, models, predictions and backtest "
            "results are written under it."
        ),
    )
    model_artifacts: str = Field(
        default_factory=lambda: _yaml("storage", "model_artifacts", "./lakehouse/models"),
        description=(
            "Folder the instance checks for data and the development reset empties. "
            "Registry cleanup may delete files inside this folder. "
            "Models are written under `parquet_root`."
        ),
    )
    snapshots: str = Field(
        default_factory=lambda: _yaml("storage", "snapshots", "./lakehouse/snapshots"),
        description=(
            "Folder the instance checks for data and the development reset empties. "
            "Registry cleanup protects this folder and its ancestors. "
            "Dataset snapshots are written under `parquet_root`."
        ),
    )
    features: str = Field(
        default_factory=lambda: _yaml("storage", "features", "./lakehouse/features"),
        description=(
            "Folder the instance checks for data and the development reset empties. "
            "Registry cleanup may delete files inside this folder. "
            "Features are written under `parquet_root`."
        ),
    )
    predictions: str = Field(
        default_factory=lambda: _yaml("storage", "predictions", "./lakehouse/predictions"),
        description=(
            "Folder the instance checks for data and the development reset empties. "
            "Registry cleanup may delete files inside this folder. "
            "Predictions are written under `parquet_root`."
        ),
    )
    labels: str = Field(
        default_factory=lambda: _yaml("storage", "labels", "./lakehouse/labels"),
        description="Folder the label files of label set versions are written under.",
    )

    model_config = SettingsConfigDict(env_prefix="CADLAG_STORAGE_", extra="ignore")

    @field_validator("parquet_root", "model_artifacts", "snapshots", "features", "predictions", "labels", mode="after")
    @classmethod
    def _bind_local_path(cls, value: str) -> str:
        return _canonical_local_path(value)


class BrokerConfig(BaseSettings):
    """Base configuration for a broker provider."""

    type: str = Field(description="Broker type: `mt5` or `phantom`.")
    enabled: bool = Field(default=True, description="Whether the server connects this broker at startup.")
    server_timezone: str = Field(
        default="UTC",
        description=(
            "Clock of the broker server's times: an IANA time zone such as `UTC`, or one followed by a signed "
            "whole-hour offset such as `America/New_York+7`."
        ),
    )

    model_config = SettingsConfigDict(extra="ignore")

    @field_validator("server_timezone")
    @classmethod
    def _validate_timezone(cls, v: str) -> str:
        from cadlag_ce.core.broker_types import ServerClock

        ServerClock.parse(v)  # a zone, or a zone with a whole-hour offset; raises ValueError otherwise
        return v


class MT5BrokerConfig(BrokerConfig):
    """MT5-specific broker configuration."""

    bridge_url: str = Field(
        default="http://host.docker.internal:18812", description="URL of the MT5 bridge the server connects to."
    )
    bridge_api_key: str = Field(
        default="",
        description=(
            "API key sent to the MT5 bridge; when empty, the value of the `MT5_BRIDGE_API_KEY` environment variable, "
            "if set."
        ),
    )
    timeout: float = Field(default=30.0, description="Seconds to wait for a reply from the MT5 bridge.")
    health_check_interval: int = Field(
        default=30,
        description=(
            "Seconds between health checks of the MT5 connection. This release does not read this key, so setting it "
            "changes nothing."
        ),
    )
    circuit_failure_threshold: int = Field(
        default=5,
        description=(
            "Failed MT5 bridge calls in a row that open the circuit breaker. This release does not read this key, so "
            "setting it changes nothing."
        ),
    )
    circuit_reset_seconds: int = Field(
        default=60,
        description=(
            "Seconds an open circuit breaker waits before it tries the MT5 bridge again. This release does not read "
            "this key, so setting it changes nothing."
        ),
    )
    reconnect_delays: list[int] = Field(
        default_factory=lambda: [5, 10, 30],
        description=(
            "Seconds to wait before each reconnect attempt to the MT5 bridge. This release does not read this key, so "
            "setting it changes nothing."
        ),
    )

    model_config = SettingsConfigDict(extra="ignore")

    def __init__(self, **data: Any) -> None:
        # YAML resolves empty ${VAR:-} to None; coerce to empty string
        if data.get("bridge_api_key") is None:
            data["bridge_api_key"] = ""
        super().__init__(**data)


_BROKER_CONFIG_TYPES: dict[str, type[BrokerConfig]] = {
    "mt5": MT5BrokerConfig,
}


def _get_broker_config_types() -> dict[str, type[BrokerConfig]]:
    """Return broker config type dispatch, including lazy-loaded types."""
    if "phantom" not in _BROKER_CONFIG_TYPES:
        from cadlag_ce.data.phantom.config import PhantomBrokerConfig

        _BROKER_CONFIG_TYPES["phantom"] = PhantomBrokerConfig
    return _BROKER_CONFIG_TYPES


def _build_broker_configs(raw: dict[str, Any]) -> dict[str, BrokerConfig]:
    """Build typed BrokerConfig instances from the raw YAML brokers section."""
    types = _get_broker_config_types()
    result: dict[str, BrokerConfig] = {}
    for broker_id, values in raw.items():
        if not isinstance(values, dict):
            continue
        broker_type = values.get("type", broker_id)
        config_cls = types.get(broker_type, BrokerConfig)
        result[broker_id] = config_cls(**values)
    return result


class BrokersSettings(BaseSettings):
    """Multi-broker configuration loaded from the brokers: YAML section."""

    default_broker: str = Field(
        default="phantom",
        description=(
            "ID of the broker a deployment uses when its configuration names none, set by the top-level "
            "`default_broker` key; it must be one of the configured brokers."
        ),
    )
    configs: dict[str, BrokerConfig] = Field(
        default_factory=dict,
        description="The brokers by ID, from the `brokers` section; each entry's `type` selects its settings.",
    )

    model_config = SettingsConfigDict(extra="ignore")


def _build_brokers_settings() -> BrokersSettings:
    """Construct BrokersSettings from the YAML config."""
    config = _configuration()
    default_broker = config.get("default_broker", "phantom")
    raw_brokers = config.get("brokers", {})
    if not isinstance(raw_brokers, dict):
        raw_brokers = {}
    configs = _build_broker_configs(raw_brokers)
    if configs and default_broker not in configs:
        raise ValueError(
            f"default_broker '{default_broker}' is not defined in the brokers config. "
            f"Available brokers: {list(configs.keys())}"
        )
    return BrokersSettings(default_broker=default_broker, configs=configs)


class ExecutionSettings(_UsesPlatformFile, BaseSettings):
    max_concurrent_backtests: int = Field(
        default_factory=lambda: int(_yaml("execution", "max_concurrent_backtests", 3)),
        description="Most backtests that run at once; a further backtest request is refused until one finishes.",
    )
    default_initial_cash: float = Field(
        default_factory=lambda: float(_yaml("execution", "default_initial_cash", 10000.0)),
        description="Starting cash of a backtest when neither its request, its strategy nor its risk profile sets one.",
    )
    inference_pool_workers: int = Field(
        default_factory=lambda: int(_yaml("execution", "inference_pool_workers", 2)),
        description="Number of threads that run the model predictions of live and paper sessions.",
    )

    model_config = SettingsConfigDict(env_prefix="CADLAG_EXECUTION_", extra="ignore")


def _training_default(key: str) -> Any:
    """Return one ``pipeline.training_defaults`` value; platform.yaml is its only source."""
    defaults = _yaml("pipeline", "training_defaults", {})
    value = defaults.get(key) if isinstance(defaults, dict) else None
    if value is None:
        raise ValueError(f"platform.yaml must set pipeline.training_defaults.{key}")
    return value


class TrainingDefaultsSettings(_UsesPlatformFile, BaseSettings):
    """Values a training run uses for each training setting its request leaves out.

    Every value comes from ``pipeline.training_defaults`` in ``platform.yaml`` or its
    ``CADLAG_PIPELINE_TRAINING_DEFAULTS_*`` override. There is no built-in fallback, so a
    missing key fails with an error that names it.
    """

    epochs: int = Field(
        default_factory=lambda: _training_default("epochs"),
        gt=0,
        validate_default=True,
        description="Training epochs when the request sets none; greater than 0.",
    )
    batch_size: int = Field(
        default_factory=lambda: _training_default("batch_size"),
        gt=0,
        validate_default=True,
        description="Rows per training batch when the request sets none; greater than 0.",
    )
    learning_rate: float = Field(
        default_factory=lambda: _training_default("learning_rate"),
        gt=0,
        validate_default=True,
        description="Learning rate when the request sets none; greater than 0.",
    )
    window_size: int = Field(
        default_factory=lambda: _training_default("window_size"),
        gt=0,
        validate_default=True,
        description="Consecutive rows in one model input when the request sets none; greater than 0.",
    )
    device: Literal["auto", "cpu", "cuda"] = Field(
        default_factory=lambda: _training_default("device"),
        validate_default=True,
        description=(
            "Training device when the request sets none: `cpu`, `cuda`, or `auto`, which uses CUDA when the "
            "framework sees a GPU and the CPU otherwise."
        ),
    )

    model_config = SettingsConfigDict(env_prefix="CADLAG_PIPELINE_TRAINING_DEFAULTS_", extra="ignore")


class PipelineSettings(_UsesPlatformFile, BaseSettings):
    max_concurrent_trainings: int = Field(
        default_factory=lambda: int(_yaml("pipeline", "max_concurrent_trainings", 1)),
        description="Most training runs at once; a further training request is refused until one finishes.",
    )
    training_defaults: TrainingDefaultsSettings = Field(
        default_factory=TrainingDefaultsSettings,
        description="Values a training run uses for each training setting its request leaves out.",
    )

    model_config = SettingsConfigDict(env_prefix="CADLAG_PIPELINE_", extra="ignore")


class LabelsSettings(_UsesPlatformFile, BaseSettings):
    conformance_check_rows: int = Field(
        default_factory=lambda: int(_yaml("labels", "conformance_check_rows", 5)),
        ge=2,
        description=(
            "Rows on which the label look-ahead check runs when a training request sets no `label_check_rows`; at "
            "least 2."
        ),
    )

    model_config = SettingsConfigDict(env_prefix="CADLAG_LABELS_", extra="ignore")


class ModelWatcherSettings(_UsesPlatformFile, BaseSettings):
    scan_path: str = Field(
        default_factory=lambda: _yaml("model_watcher", "scan_path", "./lakehouse/models"),
        description=(
            "Folder the model watcher watches; a model folder whose `config.json` appears under it is registered."
        ),
    )

    model_config = SettingsConfigDict(env_prefix="CADLAG_MODEL_WATCHER_", extra="ignore")

    @field_validator("scan_path", mode="after")
    @classmethod
    def _bind_local_path(cls, value: str) -> str:
        return _canonical_local_path(value)


class LoggingSettings(_UsesPlatformFile, BaseSettings):
    level: str = Field(
        default_factory=lambda: _yaml("logging", "level", "INFO"),
        description="Lowest level of log entries written: `DEBUG`, `INFO`, `WARNING` or `ERROR`.",
    )
    format: str = Field(
        default_factory=lambda: _yaml("logging", "format", "json"),
        description="Log format: `json`, or `console` for readable text.",
    )
    file: str | None = Field(
        default_factory=lambda: _yaml("logging", "file", None),
        description="Path of a file that gets the same log entries as the standard output; none writes no file.",
    )

    model_config = SettingsConfigDict(env_prefix="CADLAG_LOGGING_", extra="ignore")


class RetentionSettings(_UsesPlatformFile, BaseSettings):
    questdb_hot_days: int = Field(
        default_factory=lambda: int(_yaml("retention", "questdb_hot_days", 90)),
        description=(
            "An automatically routed read takes bars newer than this many days from QuestDB and older ones from "
            "Parquet; also the default and lowest age that `cadlag maintenance purge-questdb` drops."
        ),
    )
    prediction_cache_days: int | None = Field(
        default_factory=lambda: _yaml("retention", "prediction_cache_days"),
        description=(
            "Age in days past which `cadlag maintenance purge-predictions` and `purge-registry` delete the "
            "prediction cache's PostgreSQL rows when no `--older-than` is given. Their Parquet copies stay. "
            "A null or missing value disables this age cutoff. When `purge-registry` deletes a retired model, "
            "an archived dataset or an archived feature set, it also deletes that entry's rows older than the "
            "registry cutoff (`registry_retention_days` or `--older-than`), even rows younger than this age."
        ),
    )
    registry_retention_days: int = Field(
        default_factory=lambda: int(_yaml("retention", "registry_retention_days", 180)),
        description=(
            "Age in days past which `cadlag maintenance purge-registry` may delete a registry entry in a final status: "
            "a retired or archived version, a finished pipeline run, or a stopped session or deployment, when no "
            "`--older-than` is given."
        ),
    )

    model_config = SettingsConfigDict(env_prefix="CADLAG_RETENTION_", extra="ignore")


class OhlcvSettings(_UsesPlatformFile, BaseSettings):
    lock_wait_seconds: float = Field(
        default_factory=lambda: float(_yaml("ohlcv", "lock_wait_seconds", 300)),
        gt=0,
        validate_default=True,
        description=(
            "Seconds an OHLCV operation waits for a busy lock on its symbol and interval before it is refused; greater "
            "than 0."
        ),
    )
    questdb_sync_seconds: float = Field(
        default_factory=lambda: float(_yaml("ohlcv", "questdb_sync_seconds", 10)),
        gt=0,
        validate_default=True,
        description=(
            "Seconds to wait for QuestDB to show the bars of a replace before its range is left for a later resync; "
            "greater than 0."
        ),
    )

    model_config = SettingsConfigDict(env_prefix="CADLAG_OHLCV_", extra="ignore")


class Settings(_UsesPlatformFile, BaseSettings):
    """Top-level Cadlag CE settings.

    Aggregates all sub-section settings. Each sub-section can be overridden
    via environment variables using the ``CADLAG_`` prefix pattern defined
    in the sub-section's ``model_config``.
    """

    server: ServerSettings = Field(
        default_factory=ServerSettings, description="Settings of the `server` section of `platform.yaml`."
    )
    postgres: PostgresSettings = Field(
        default_factory=PostgresSettings,
        description="Settings of the `database.postgresql` section of `platform.yaml`.",
    )
    questdb: QuestDBSettings = Field(
        default_factory=QuestDBSettings, description="Settings of the `database.questdb` section of `platform.yaml`."
    )
    storage: StorageSettings = Field(
        default_factory=StorageSettings, description="Settings of the `storage` section of `platform.yaml`."
    )
    brokers: BrokersSettings = Field(
        default_factory=lambda: _build_brokers_settings(),
        description="Settings of the `brokers` section and the `default_broker` key of `platform.yaml`.",
    )
    execution: ExecutionSettings = Field(
        default_factory=ExecutionSettings, description="Settings of the `execution` section of `platform.yaml`."
    )
    pipeline: PipelineSettings = Field(
        default_factory=PipelineSettings, description="Settings of the `pipeline` section of `platform.yaml`."
    )
    labels: LabelsSettings = Field(
        default_factory=LabelsSettings, description="Settings of the `labels` section of `platform.yaml`."
    )
    model_watcher: ModelWatcherSettings = Field(
        default_factory=ModelWatcherSettings, description="Settings of the `model_watcher` section of `platform.yaml`."
    )
    logging: LoggingSettings = Field(
        default_factory=LoggingSettings, description="Settings of the `logging` section of `platform.yaml`."
    )
    retention: RetentionSettings = Field(
        default_factory=RetentionSettings, description="Settings of the `retention` section of `platform.yaml`."
    )
    ohlcv: OhlcvSettings = Field(
        default_factory=OhlcvSettings, description="Settings of the `ohlcv` section of `platform.yaml`."
    )

    model_config = SettingsConfigDict(extra="ignore")
