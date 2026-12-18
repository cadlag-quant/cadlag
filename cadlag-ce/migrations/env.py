# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Alembic environment configuration for Cadlag CE."""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, pool

from cadlag_ce.core.config import PostgresSettings

config = context.config

# A caller that runs migrations inside its own process and owns the log output sets this attribute to False.
if config.config_file_name is not None and config.attributes.get("configure_logger", True):

    # from silencing previously-configured Cadlag loggers (e.g. when
    # integration tests run alembic.upgrade in a session-autouse fixture).
    fileConfig(config.config_file_name, disable_existing_loggers=False)








target_metadata = None


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode."""
    context.configure(
        url=PostgresSettings().sync_url(),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )

    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode."""
    connectable = create_engine(PostgresSettings().sync_url(), poolclass=pool.NullPool)

    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)

        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
