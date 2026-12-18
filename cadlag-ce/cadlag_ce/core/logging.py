# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""
Cadlag CE — Structured Logging

Configures structlog for the Cadlag platform.
All log entries include: timestamp (ISO 8601), level, module, event, request_id.

Usage:
    from cadlag_ce.core.logging import configure_logging, get_logger
    configure_logging(level="INFO", format="json")
    log = get_logger("execution")
    log.info("backtest.started", run_id=run_id, mode="simulation")
"""

from __future__ import annotations

import contextvars
import logging
import logging.handlers
import sys
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast

import structlog
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

if TYPE_CHECKING:
    from starlette.requests import Request
    from starlette.responses import Response
    from starlette.types import ASGIApp

__all__ = [
    "CadlagProcessor",
    "JsonSchemaProcessor",
    "RequestIdMiddleware",
    "configure_logging",
    "get_logger",
    "request_id_var",
]

# ---------------------------------------------------------------------------
# Context variable for request_id propagation
# ---------------------------------------------------------------------------

request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("request_id", default=None)

# ---------------------------------------------------------------------------
# Custom structlog processor
# ---------------------------------------------------------------------------


class CadlagProcessor:
    """Structlog processor that injects standard Cadlag fields.

    Adds to every log record:
    - timestamp (ISO 8601 UTC string)
    - request_id (from context var, or null)
    """

    def __call__(
        self,
        logger: Any,
        method: str,
        event_dict: dict[str, Any],
    ) -> dict[str, Any]:
        event_dict.setdefault(
            "timestamp",
            datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z",
        )
        event_dict.setdefault("request_id", request_id_var.get())
        return event_dict


# ---------------------------------------------------------------------------
# Public configuration API
# ---------------------------------------------------------------------------




class JsonSchemaProcessor:
    """Structlog processor that gives a JSON entry the documented log schema values.

    ``level`` becomes upper case, and ``module`` is taken from the logger name when the entry does not
    carry one: the package after ``cadlag_`` (``cadlag_ce.registry.model_watcher`` is ``registry``,
    ``cadlag_ce.server`` is ``api``), or the top-level name for any other logger.
    """

    def __call__(
        self,
        logger: Any,
        method: str,
        event_dict: dict[str, Any],
    ) -> dict[str, Any]:
        level = event_dict.get("level")
        if isinstance(level, str):
            event_dict["level"] = level.upper()
        if "module" not in event_dict:
            event_dict["module"] = self._module_of(str(event_dict.get("logger", "")))
        return event_dict

    @staticmethod
    def _module_of(logger_name: str) -> str:
        parts = logger_name.split(".")
        if len(parts) > 1 and parts[0].startswith("cadlag_"):
            return "api" if parts[1] == "server" else parts[1]
        return parts[0]


def configure_logging(level: str = "INFO", format: str = "json", file: str | None = None) -> None:
    """Set up structlog with JSON or console rendering.

    Args:
        level:  Log level string — DEBUG, INFO, WARNING, ERROR.
        format: Output format — "json" (production) or "console" (development). A console traceback is plain
                text and shows no local variables.
        file:   Optional path of a log file that gets the same entries as stdout, without terminal colors.
                It is opened before anything else changes, so an ``OSError`` leaves the previous logging
                in place, and it is reopened after an external log rotation.

    The configuration chains:
      CadlagProcessor (inject timestamp + request_id)
      → structlog.stdlib.add_log_level
      → structlog.stdlib.add_logger_name
      → JSON (traceback text, upper-case level, module, JSONRenderer) or ConsoleRenderer

    The ``watchdog`` loggers stay at WARNING, so a DEBUG level does not log every file event.
    """
    shared_processors: list[Any] = [
        CadlagProcessor(),
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.processors.StackInfoRenderer(),
    ]

    def make_formatter(*, colors: bool) -> structlog.stdlib.ProcessorFormatter:
        renderers: list[Any]
        if format == "json":
            renderers = [
                structlog.processors.format_exc_info,
                JsonSchemaProcessor(),
                structlog.processors.JSONRenderer(),
            ]
        else:
            # A plain traceback: the Rich default prints the local variables of every frame, which can write a
            # request header or a key into the log.
            renderers = [
                structlog.dev.ConsoleRenderer(colors=colors, exception_formatter=structlog.dev.plain_traceback)
            ]
        return structlog.stdlib.ProcessorFormatter(
            foreign_pre_chain=shared_processors,
            processors=[structlog.stdlib.ProcessorFormatter.remove_processors_meta, *renderers],
        )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(make_formatter(colors=sys.stderr.isatty()))
    handlers: list[logging.Handler] = [handler]
    if file:
        file_handler = logging.handlers.WatchedFileHandler(file, encoding="utf-8")
        file_handler.setFormatter(make_formatter(colors=False))
        handlers.append(file_handler)

    structlog.configure(
        processors=[
            *shared_processors,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )

    root = logging.getLogger()
    for previous in root.handlers:
        if isinstance(previous, logging.handlers.WatchedFileHandler):
            previous.close()
    root.handlers = handlers
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    logging.getLogger("watchdog").setLevel(logging.WARNING)


def get_logger(module: str) -> structlog.stdlib.BoundLogger:
    """Return a structlog BoundLogger bound with the module context field.

    Args:
        module: The originating module name (e.g.
                registry | execution | pipeline | data | api).

    Returns:
        A structlog BoundLogger with ``module`` pre-bound.
    """
    return cast("structlog.stdlib.BoundLogger", structlog.get_logger().bind(module=module))


# ---------------------------------------------------------------------------
# FastAPI / Starlette middleware for request_id propagation
# ---------------------------------------------------------------------------


class RequestIdMiddleware(BaseHTTPMiddleware):
    """ASGI middleware that propagates request_id to the context variable.

    Reads X-Request-ID header from incoming requests (or generates a new
    UUID if absent) and stores it in ``request_id_var`` for the duration
    of the request. All log entries within the request will automatically
    include this ID.
    """

    def __init__(self, app: ASGIApp) -> None:
        super().__init__(app)

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        import uuid as _uuid

        req_id = request.headers.get("X-Request-ID") or str(_uuid.uuid4())
        token = request_id_var.set(req_id)
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)
        response.headers["X-Request-ID"] = req_id
        return response
