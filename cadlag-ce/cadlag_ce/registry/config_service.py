# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Config service — reads settings then overlays DB overrides."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import structlog
from pydantic import BaseModel, SecretStr

if TYPE_CHECKING:
    from datetime import datetime
    from uuid import UUID

    import asyncpg

    from cadlag_ce.core.config import Settings

logger = structlog.get_logger(__name__)

# Same mask pydantic uses when it dumps a non-empty SecretStr.
SECRET_MASK = "**********"


@dataclass
class ConfigOverride:
    key_path: str
    value: dict[str, Any]
    id: UUID | None = None
    updated_at: datetime | None = None


class ConfigService:
    """Reads platform.yaml → env var resolution → DB overrides."""

    def __init__(self, pool: asyncpg.Pool, settings: Settings | None = None) -> None:
        self._pool = pool
        self._settings = settings
        self._settings_loaded = settings is not None

    def _ensure_settings(self) -> Settings:
        if not self._settings_loaded or self._settings is None:
            from cadlag_ce.core.config import Settings as _Settings

            self._settings = _Settings()
            self._settings_loaded = True
        return self._settings

    async def get_config(self) -> dict[str, Any]:
        """Return the resolved configuration tree with every secret setting masked."""
        settings = self._ensure_settings()
        config = settings.model_dump(mode="json")
        overrides = await self._load_overrides()
        resolved = _apply_overrides(config, overrides)
        return _mask_tree(resolved, _secret_paths(settings))

    async def get_value(self, key_path: str) -> Any:
        """Return one resolved value; a secret setting, or a tree holding one, is masked."""
        settings = self._ensure_settings()
        override_row = await self._lookup_override(key_path)
        if override_row is not None:
            value = _unwrap_config_value(override_row["value"])
        else:
            value = _walk_dotted(settings.model_dump(mode="json"), key_path)
        return _mask_value(key_path, value, _secret_paths(settings))

    async def set_value(self, key_path: str, value: dict[str, Any]) -> ConfigOverride:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """INSERT INTO config_overrides (key_path, value)
                   VALUES ($1, $2::jsonb)
                   ON CONFLICT (key_path) DO UPDATE
                   SET value = EXCLUDED.value, updated_at = now()
                   RETURNING *""",
                key_path,
                json.dumps(value),
            )
        return _row_to_override(row)

    async def list_overrides(self) -> list[ConfigOverride]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch("SELECT * FROM config_overrides ORDER BY key_path")
        return [_row_to_override(r) for r in rows]

    async def delete_override(self, key_path: str) -> bool:
        async with self._pool.acquire() as conn:
            tag = await conn.execute(
                "DELETE FROM config_overrides WHERE key_path = $1",
                key_path,
            )
        parts = tag.split()
        return len(parts) == 2 and int(parts[1]) > 0

    async def _load_overrides(self) -> list[ConfigOverride]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch("SELECT * FROM config_overrides ORDER BY key_path")
        return [_row_to_override(r) for r in rows]

    async def _lookup_override(self, key_path: str) -> Any:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT value FROM config_overrides WHERE key_path = $1",
                key_path,
            )
        if row is None:
            return None
        value = row["value"]
        if isinstance(value, str):
            value = json.loads(value)
        return {"value": value}


def _row_to_override(row: Any) -> ConfigOverride:
    value = row["value"]
    if isinstance(value, str):
        value = json.loads(value)
    return ConfigOverride(
        key_path=row["key_path"],
        value=value,
        id=row["id"],
        updated_at=row["updated_at"],
    )


def _unwrap_config_value(value: dict[str, Any]) -> Any:
    if len(value) == 1 and "value" in value:
        return value["value"]
    return value


def _apply_overrides(
    config: dict[str, Any],
    overrides: list[ConfigOverride],
) -> dict[str, Any]:
    result = copy.deepcopy(config)
    for override in overrides:
        parts = override.key_path.split(".")
        node: Any = result
        for part in parts[:-1]:
            if part not in node or not isinstance(node[part], dict):
                node[part] = {}
            node = node[part]
        leaf = parts[-1]
        node[leaf] = _unwrap_config_value(override.value)
    return result


def _walk_dotted(tree: dict[str, Any], path: str) -> Any:
    parts = path.split(".")
    node: Any = tree
    for part in parts:
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def _secret_paths(model: BaseModel, prefix: str = "") -> tuple[str, ...]:
    """Dotted paths of every ``SecretStr`` field in a settings model tree."""
    paths: list[str] = []
    for name in type(model).model_fields:
        value = getattr(model, name)
        path = f"{prefix}{name}"
        if isinstance(value, SecretStr):
            paths.append(path)
        elif isinstance(value, BaseModel):
            paths.extend(_secret_paths(value, f"{path}."))
    return tuple(paths)


def _mask_tree(tree: dict[str, Any], secret_paths: tuple[str, ...]) -> dict[str, Any]:
    """Replace each secret path present in ``tree`` with the mask, whatever its value."""
    for secret in secret_paths:
        parts = secret.split(".")
        node: Any = tree
        for part in parts[:-1]:
            if not isinstance(node, dict) or not isinstance(node.get(part), dict):
                node = None
                break
            node = node[part]
        if isinstance(node, dict) and node.get(parts[-1]) is not None:
            node[parts[-1]] = SECRET_MASK
    return tree


def _mask_value(key_path: str, value: Any, secret_paths: tuple[str, ...]) -> Any:
    """Mask a value read at ``key_path`` if it is, lies under, or contains a secret path."""
    if value is None:
        return None
    for secret in secret_paths:
        if key_path == secret or key_path.startswith(f"{secret}."):
            return SECRET_MASK
    if not isinstance(value, dict):
        return value
    prefix = f"{key_path}."
    nested = tuple(secret[len(prefix) :] for secret in secret_paths if secret.startswith(prefix))
    if not nested:
        return value
    return _mask_tree(copy.deepcopy(value), nested)
