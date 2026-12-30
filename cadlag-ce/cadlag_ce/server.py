# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.
"""Cadlag CE — FastAPI application factory.

Creates the FastAPI application with:
- CORS middleware
- Lifespan context for startup/shutdown hooks
- ``/health`` route (always enabled)
- All other routes commented out pending their implementation batches

Usage (development):
    uvicorn cadlag_ce.server:app --reload --host 0.0.0.0 --port 8000
"""





from __future__ import annotations

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from starlette.types import ASGIApp, Message, Receive, Scope, Send

    from cadlag_ce.registry.model_watcher import ModelWatcher

import asyncpg
import structlog
from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from cadlag_ce import __version__
from cadlag_ce.api.routes import refuse_unstorable_values
from cadlag_ce.api.routes.audit import router as audit_router
from cadlag_ce.api.routes.backtest import router as backtest_router
from cadlag_ce.api.routes.brokers import probe_broker
from cadlag_ce.api.routes.brokers import router as broker_router
from cadlag_ce.api.routes.config import router as config_router
from cadlag_ce.api.routes.data import router as data_router
from cadlag_ce.api.routes.datasets import router as dataset_router
from cadlag_ce.api.routes.deployments import router as deployment_router
from cadlag_ce.api.routes.experiments import router as experiment_router
from cadlag_ce.api.routes.feature_sets import router as feature_set_router
from cadlag_ce.api.routes.health import router as health_router
from cadlag_ce.api.routes.label_sets import router as label_set_router
from cadlag_ce.api.routes.live import router as live_router
from cadlag_ce.api.routes.models import router as model_router
from cadlag_ce.api.routes.pipeline import router as pipeline_router
from cadlag_ce.api.routes.risk import router as risk_router
from cadlag_ce.api.routes.strategies import router as strategy_router
from cadlag_ce.api.routes.validation import router as validation_router
from cadlag_ce.api.ws.audit import router as ws_audit_router
from cadlag_ce.api.ws.backtest import router as ws_backtest_router
from cadlag_ce.api.ws.data import router as ws_data_router
from cadlag_ce.api.ws.deployment import router as ws_deployment_router
from cadlag_ce.api.ws.live import router as ws_live_router
from cadlag_ce.api.ws.pipeline import router as ws_pipeline_router
from cadlag_ce.api.ws.sweep import router as ws_sweep_router
from cadlag_ce.core.config import Settings
from cadlag_ce.core.exceptions import (
    AdapterLoadError,
    BacktestCapacityError,
    ChainLimitExceededError,
    ConflictError,
    InvalidBindingError,
    InvalidRequestError,
    InvalidStateError,
    LicenseEntitlementError,
    LicenseValidationError,
    ProFeatureRequiredError,
    ResourceNotFoundError,
    TrainingCapacityError,
)
from cadlag_ce.core.extensions import ExtensionRegistry
from cadlag_ce.core.logging import RequestIdMiddleware, request_id_var

logger = structlog.get_logger(__name__)



def _internal_error_response(exc: Exception) -> JSONResponse:
    """Log an unhandled exception and build the standard 500 body."""
    request_id = request_id_var.get(None)
    logger.exception("unhandled_exception", error=str(exc), request_id=request_id)
    return JSONResponse(
        status_code=500,
        content={
            "error": "InternalError",
            "detail": "An unexpected error occurred.",
            "request_id": request_id,
        },
    )



class UnhandledErrorMiddleware:
    """Answer an unhandled exception with the 500 body and do not re-raise it.

    Starlette's ``ServerErrorMiddleware`` re-raises after it sends the 500, and uvicorn then closes the
    keep-alive connection, so the client's next request on it is reset. This middleware sits
    inside ``RequestIdMiddleware``, so the body also carries the request id. A response that has already
    started cannot be replaced, so that exception propagates and the connection closes.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        response_started = False

        async def tracking_send(message: Message) -> None:
            nonlocal response_started
            if message["type"] == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, receive, tracking_send)
        except Exception as exc:
            if response_started:
                raise
            await _internal_error_response(exc)(scope, receive, send)


class UserCodeStartsMiddleware:
    """Tie the user-code child processes of the lifespan and of each request to the server run they belong to.

    Work the startup or a request began, its tasks and worker threads included, starts no child process once
    that run has begun to shut down, even when the work first reaches a start after the shutdown or after a
    later startup in the same process.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        from cadlag_ce.core.user_code import bind_starts

        bind_starts()
        await self.app(scope, receive, send)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """FastAPI lifespan — startup and shutdown hooks.

    Initialize worker pools, discover extensions and configure broker services.
    Release owned resources on shutdown.
    """
    settings: Settings = app.state.settings


    from cadlag_ce.core.logging import configure_logging

    configure_logging(settings.logging.level, settings.logging.format, settings.logging.file or None)
    logger.info(
        "cadlag_ce_startup",
        host=settings.server.host,
        port=settings.server.port,
        log_level=settings.logging.level,
    )


    safe_start = settings.server.safe_start
    if safe_start:
        logger.info("safe_start")

    inference_pool: ThreadPoolExecutor | None = None
    backtest_pool: ThreadPoolExecutor | None = None
    gateway_registry: Any = getattr(app.state, "gateway_registry", None)
    gateway_registry_was_injected = gateway_registry is not None
    lifespan_pool: Any = getattr(app.state, "postgres_pool", None)
    lifespan_owns_pool = False
    registry: Any = getattr(app.state, "registry", None)
    live_runtime_manager: Any = getattr(app.state, "live_runtime_manager", None)
    model_watcher: ModelWatcher | None = None
    # A pipeline orchestrator this lifespan makes is closed by its shutdown and dropped after it, so a later
    # lifespan of the same app makes a fresh one; an injected one is kept.
    orchestrator_owned = False


    from cadlag_ce.core.user_code import start_server_record

    start_server_record()

    try:
        backtest_pool = ThreadPoolExecutor(
            max_workers=settings.execution.max_concurrent_backtests,
            thread_name_prefix="cadlag-backtest",
        )
        app.state.backtest_pool = backtest_pool

        inference_pool = ThreadPoolExecutor(
            max_workers=settings.execution.inference_pool_workers,
            thread_name_prefix="cadlag-inference",
        )
        app.state.inference_pool = inference_pool

        extension_registry = ExtensionRegistry()
        extension_registry.discover()
        app.state.extension_registry = extension_registry


        # An unreachable QuestDB warns and startup continues; the query path falls back to Parquet.
        from cadlag_ce.data.questdb_init import init_questdb_tables

        try:
            await asyncio.to_thread(init_questdb_tables, _questdb_config_from_settings(settings))
        except Exception as exc:
            logger.warning("questdb.init_skipped", error=str(exc))


        from cadlag_ce.core.broker_types import AccountDeclaration, GatewayCapabilities
        from cadlag_ce.core.config import BrokerConfig, MT5BrokerConfig
        from cadlag_ce.data.broker_provider_registry import BrokerProviderRegistry
        from cadlag_ce.data.gateway_registry import GatewayRegistry
        from cadlag_ce.data.mt5 import MT5BridgeClient, MT5BrokerConnection, MT5DataGateway, MT5OrderGateway
        from cadlag_ce.data.phantom.clock import PhantomClock
        from cadlag_ce.data.phantom.config import PhantomBrokerConfig  # noqa: TC001
        from cadlag_ce.data.phantom.data_gateway import PhantomDataGateway
        from cadlag_ce.data.phantom.order_gateway import PhantomOrderGateway

        def _mt5_factory(cfg: BrokerConfig) -> tuple[MT5DataGateway, MT5OrderGateway]:
            mt5_cfg: MT5BrokerConfig = cfg  # type: ignore[assignment]
            client = MT5BridgeClient(
                base_url=mt5_cfg.bridge_url,
                api_key=mt5_cfg.bridge_api_key,
                timeout=mt5_cfg.timeout,
            )
            conn = MT5BrokerConnection(client)
            dg = MT5DataGateway(conn, server_timezone=mt5_cfg.server_timezone)
            og = MT5OrderGateway(conn, server_timezone=mt5_cfg.server_timezone)
            return dg, og

        def _phantom_factory(cfg: BrokerConfig) -> tuple[PhantomDataGateway, PhantomOrderGateway]:
            phantom_cfg: PhantomBrokerConfig = cfg  # type: ignore[assignment]
            clock = PhantomClock()
            dg = PhantomDataGateway(phantom_cfg, clock)
            og = PhantomOrderGateway(phantom_cfg, clock)
            return dg, og

        broker_provider_registry = BrokerProviderRegistry()
        broker_provider_registry.register_provider(
            "mt5",
            GatewayCapabilities(
                supports_historical_bars=True,
                supports_price_snapshot=True,
                supports_streaming_prices=False,
                supports_streaming_bars=False,
                supported_source_types=frozenset({"ohlcv"}),
            ),
            factory=_mt5_factory,
        )
        broker_provider_registry.register_provider(
            "phantom",
            GatewayCapabilities(
                supports_historical_bars=True,
                supports_price_snapshot=True,
                supports_streaming_prices=False,
                supports_streaming_bars=True,
                supported_source_types=frozenset({"ohlcv"}),
            ),
            factory=_phantom_factory,
        )
        app.state.broker_provider_registry = broker_provider_registry

        if gateway_registry is None:
            gateway_registry = GatewayRegistry.create()
        app.state.gateway_registry = gateway_registry

        if not gateway_registry_was_injected and not safe_start:
            for broker_id, broker_cfg in settings.brokers.configs.items():
                if not broker_cfg.enabled:
                    logger.info("broker_skipped", broker_id=broker_id, reason="disabled")
                    continue
                try:
                    provider = broker_provider_registry.get_provider(broker_cfg.type)
                    dg, og = provider.factory(broker_cfg)

                    await dg.connect()
                    gateway_registry.register_provider_type(broker_id, broker_cfg.type)
                    gateway_registry.register_data(broker_id, dg)
                    gateway_registry.register_order(broker_id, og)
                    health = await probe_broker(dg)
                    if health.connected:
                        logger.info("broker_connected", broker_id=broker_id, type=broker_cfg.type)
                    else:
                        logger.warning(
                            "broker_unreachable",
                            broker_id=broker_id,
                            type=broker_cfg.type,
                            error=health.last_error or "Gateway reported disconnected",
                        )
                except KeyError:
                    logger.warning("broker_type_unknown", broker_id=broker_id, type=broker_cfg.type)
                except Exception:
                    logger.exception("broker_connect_failed", broker_id=broker_id)

        from cadlag_ce.data.data_service import DataService
        from cadlag_ce.execution.deployment_binding import DeploymentBindingResolver
        from cadlag_ce.execution.deployment_entitlement import DeploymentEntitlementService
        from cadlag_ce.execution.live_deployment_repository import LiveDeploymentRepository
        from cadlag_ce.execution.live_order_persister import LiveOrderPersister
        from cadlag_ce.execution.live_runtime_manager import LiveRuntimeManager
        from cadlag_ce.pipeline.input_shaper import SlidingWindowShaper
        from cadlag_ce.registry.registry import Registry

        data_service = getattr(app.state, "data_service", None)
        if registry is not None:
            lifespan_pool = registry.pool
        if lifespan_pool is None:
            lifespan_pool = await asyncpg.create_pool(
                _asyncpg_url(settings.postgres.url),
                min_size=5,
                max_size=settings.postgres.pool_size,
            )
            app.state.postgres_pool = lifespan_pool
            lifespan_owns_pool = True
        if registry is None:
            registry = Registry.create_from_pool(
                lifespan_pool,
                extension_registry=extension_registry,
                owns_pool=False,
            )
            app.state.registry = registry
        if data_service is None:
            data_service = DataService.from_settings(settings, lifespan_pool, gateway_registry=gateway_registry)
            app.state.data_service = data_service
        if registry.dataset is None:
            registry.attach_data_service(data_service)




        try:
            await data_service.resync_questdb(wait=False)
        except Exception as exc:
            logger.warning("questdb.startup_resync_failed", error=str(exc))

        input_shaper = getattr(app.state, "input_shaper", None)
        if input_shaper is None:
            input_shaper = SlidingWindowShaper()
            app.state.input_shaper = input_shaper

        from cadlag_ce.execution.backtest_result_repository import BacktestResultRepository
        from cadlag_ce.execution.router import ExecutionRouter
        from cadlag_ce.pipeline.orchestrator import PipelineOrchestrator

        backtest_repo = getattr(app.state, "backtest_result_repository", None)
        if backtest_repo is None:
            backtest_repo = BacktestResultRepository(lifespan_pool, settings.storage.parquet_root)
            app.state.backtest_result_repository = backtest_repo

        execution_router = getattr(app.state, "execution_router", None)
        if execution_router is None:
            execution_router = ExecutionRouter(
                registry,
                data_service,
                backtest_repo,
                input_shaper,
                settings,
                backtest_pool,
            )
            app.state.execution_router = execution_router

        pipeline_orchestrator = getattr(app.state, "pipeline_orchestrator", None)
        if pipeline_orchestrator is None:
            orchestrator_owned = True
            pipeline_orchestrator = PipelineOrchestrator(
                registry,
                data_service,
                execution_router,
                input_shaper,
                max_concurrent_trainings=settings.pipeline.max_concurrent_trainings,
            )
            app.state.pipeline_orchestrator = pipeline_orchestrator

        if not safe_start:
            try:
                await pipeline_orchestrator.end_unfinished_work()
            except Exception as exc:
                logger.warning("startup.unfinished_work_failed", error=str(exc))



        model_watcher = (
            None
            if safe_start
            else await _start_model_watcher(
                registry, settings, extension_registry, models_root=_training_models_root(data_service, settings)
            )
        )
        app.state.model_watcher = model_watcher

        if live_runtime_manager is None:
            repository = LiveDeploymentRepository(lifespan_pool)
            deployment_entitlement = DeploymentEntitlementService(
                repository,
                extension_registry.get_license_guard(),
            )
            app.state.deployment_entitlement_service = deployment_entitlement
            binding_resolver = DeploymentBindingResolver(
                registry,
                data_service,
                input_shaper,
                inference_pool,
                default_broker=settings.brokers.default_broker,
                configured_brokers=frozenset(settings.brokers.configs),
                broker_timeouts={
                    broker_id: float(timeout)
                    for broker_id, config in settings.brokers.configs.items()
                    if isinstance(timeout := getattr(config, "timeout", None), int | float)
                },
                account_declarations={
                    broker_id: AccountDeclaration(config.account_environment, config.expected_account_id)
                    for broker_id, config in settings.brokers.configs.items()
                },
            )
            order_persister = LiveOrderPersister(registry)
            live_runtime_manager = LiveRuntimeManager(
                registry,
                data_service,
                gateway_registry,
                repository,
                binding_resolver,
                order_persister,
                inference_pool,
                default_broker=settings.brokers.default_broker,
                deployment_entitlement=deployment_entitlement,
                extension_registry=extension_registry,
            )
            app.state.live_runtime_manager = live_runtime_manager
        if not safe_start:
            await live_runtime_manager.reconcile_on_startup()

        yield
    except BaseException:
        try:
            await _cleanup_lifespan_resources(
                live_runtime_manager=live_runtime_manager,
                gateway_registry=gateway_registry,
                model_watcher=model_watcher,
                registry=registry,
                lifespan_pool=lifespan_pool,
                lifespan_owns_pool=lifespan_owns_pool,
                inference_pool=inference_pool,
                backtest_pool=backtest_pool,
                gateway_registry_was_injected=gateway_registry_was_injected,
                pipeline_orchestrator=getattr(app.state, "pipeline_orchestrator", None),
            )
        finally:
            if orchestrator_owned:
                app.state.pipeline_orchestrator = None
        raise
    else:
        try:
            await _cleanup_lifespan_resources(
                live_runtime_manager=live_runtime_manager,
                gateway_registry=gateway_registry,
                model_watcher=model_watcher,
                registry=registry,
                lifespan_pool=lifespan_pool,
                lifespan_owns_pool=lifespan_owns_pool,
                inference_pool=inference_pool,
                backtest_pool=backtest_pool,
                gateway_registry_was_injected=gateway_registry_was_injected,
                pipeline_orchestrator=getattr(app.state, "pipeline_orchestrator", None),
            )
        finally:
            if orchestrator_owned:
                app.state.pipeline_orchestrator = None


def _training_models_root(data_service: Any, settings: Settings) -> str:
    """Return the folder the training pipeline saves its runs in: ``models`` under the data service's storage root."""
    parquet_root = getattr(data_service, "parquet_root", None)
    if not isinstance(parquet_root, str) or not parquet_root:
        parquet_root = settings.storage.parquet_root
    return str(Path(parquet_root) / "models")


async def _start_model_watcher(
    registry: Any, settings: Settings, extension_registry: Any, *, models_root: str | None = None
) -> ModelWatcher | None:
    """Create the scan directory and start the model watcher on it.

    *models_root* is the folder the training pipeline saves its runs in, ``models`` under the storage root when
    omitted; nothing in or below a run folder of it is discovered, whatever the scan directory.
    Discovery of models dropped on disk is optional, so a watcher that cannot start is logged and
    left out, and the server runs without it.
    """
    from cadlag_ce.registry.model_watcher import ModelWatcher

    scan_path = settings.model_watcher.scan_path
    if models_root is None:
        models_root = str(Path(settings.storage.parquet_root) / "models")
    try:



        watcher = ModelWatcher(
            registry.model, scan_path, extension_registry=extension_registry, models_root=models_root
        )

        def start() -> None:
            Path(scan_path).mkdir(parents=True, exist_ok=True)
            watcher.start()

        await asyncio.to_thread(start)
    except Exception as exc:
        logger.warning("model_watcher.start_failed", scan_path=scan_path, error=str(exc))
        return None
    return watcher


async def _cleanup_lifespan_resources(
    *,
    live_runtime_manager: Any,
    gateway_registry: Any,
    model_watcher: ModelWatcher | None,
    registry: Any,
    lifespan_pool: Any,
    lifespan_owns_pool: bool,
    inference_pool: ThreadPoolExecutor | None,
    backtest_pool: ThreadPoolExecutor | None,
    gateway_registry_was_injected: bool,
    pipeline_orchestrator: Any = None,
) -> None:
    logger.info("cadlag_ce_shutdown")
    from cadlag_ce.core.user_code import starts_closed

    # The drain's one deadline starts before anything else, closing the starts included.
    started = time.monotonic()
    # No child process that runs user code starts once the drain has begun, nor afterwards for work this run began.
    with starts_closed():
        await _drain(
            started=started,
            live_runtime_manager=live_runtime_manager,
            gateway_registry=gateway_registry,
            model_watcher=model_watcher,
            registry=registry,
            lifespan_pool=lifespan_pool,
            lifespan_owns_pool=lifespan_owns_pool,
            inference_pool=inference_pool,
            backtest_pool=backtest_pool,
            gateway_registry_was_injected=gateway_registry_was_injected,
            pipeline_orchestrator=pipeline_orchestrator,
        )


# The lifespan's share of the 10 s drain, after uvicorn's own 5 s, and the part kept for the steps after training.
_LIFESPAN_SHUTDOWN_SECONDS = 5.0
_LATER_STEPS_SECONDS = 2.0


async def _stop_training(pipeline_orchestrator: Any, started: float) -> None:



    from cadlag_ce.core.user_code import stop_children

    # Close the other routes before stopping training, which can itself kill a child.
    stop_other = getattr(pipeline_orchestrator, "stop_other_runs", None)
    if callable(stop_other):
        stop_other()
    stop_training = getattr(pipeline_orchestrator, "stop_training", None)
    if callable(stop_training):
        stop_training()
    stopped = stop_children()
    if stopped:
        logger.info("shutdown.user_code_processes_stopped", count=stopped)
    deadline = started + _LIFESPAN_SHUTDOWN_SECONDS - _LATER_STEPS_SECONDS

    async def wait(method: str, category: str) -> None:
        drain = getattr(pipeline_orchestrator, method, None)
        if callable(drain):
            unfinished = await drain(max(0.0, deadline - time.monotonic()))
            if unfinished:
                logger.warning(f"shutdown.{category}_runs_ended_unfinished", run_ids=unfinished)

    await asyncio.gather(wait("wait_training", "training"), wait("wait_other_runs", "pipeline"))


async def _drain(
    *,
    started: float,
    live_runtime_manager: Any,
    gateway_registry: Any,
    model_watcher: ModelWatcher | None,
    registry: Any,
    lifespan_pool: Any,
    lifespan_owns_pool: bool,
    inference_pool: ThreadPoolExecutor | None,
    backtest_pool: ThreadPoolExecutor | None,
    gateway_registry_was_injected: bool,
    pipeline_orchestrator: Any,
) -> None:
    from cadlag_ce.core.user_code import end_server_record

    await _stop_training(pipeline_orchestrator, started)
    end_server_record()
    if live_runtime_manager is not None:
        # A detach that failed or ran out of time leaves its rows as a crash would, and the next start recovers
        # them; the drain goes on, so the gateways, the pools and the workers still close.
        try:
            await live_runtime_manager.shutdown()
        except Exception as exc:
            logger.error("shutdown.live_runtime_detach_failed", error=str(exc))
    if gateway_registry is not None:
        await gateway_registry.shutdown_all()
    if model_watcher is not None:

        try:
            await asyncio.to_thread(model_watcher.stop)
        except Exception as exc:
            logger.error("shutdown.model_watcher_stop_failed", error=str(exc))
    # Workers can still schedule database writes on this loop while they finish.
    for worker_pool in (inference_pool, backtest_pool):
        if worker_pool is not None:
            await asyncio.to_thread(worker_pool.shutdown, wait=True, cancel_futures=False)
    if registry is not None:
        await registry.close()
    if lifespan_owns_pool and lifespan_pool is not None:
        await lifespan_pool.close()
    if not gateway_registry_was_injected:
        from cadlag_ce.data.gateway_registry import GatewayRegistry

        GatewayRegistry._reset()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application.

    Args:
        settings: Optional pre-built settings instance. When ``None``, a
            default ``Settings()`` is constructed from environment and YAML.

    Returns:
        Configured ``FastAPI`` instance.
    """
    if settings is None:
        settings = Settings()

    app = FastAPI(
        title="Cadlag CE",
        version=__version__,
        description="Cadlag Community Edition — Algorithmic Trading Platform",
        lifespan=lifespan,
        dependencies=[Depends(refuse_unstorable_values)],
    )
    app.state.settings = settings

    app.add_middleware(UnhandledErrorMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.server.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(RequestIdMiddleware)

    app.add_middleware(UserCodeStartsMiddleware)

    app.include_router(health_router, prefix="/api/v1")
    app.include_router(strategy_router, prefix="/api/v1/strategies")
    app.include_router(model_router, prefix="/api/v1/models")
    app.include_router(dataset_router, prefix="/api/v1/datasets")
    app.include_router(feature_set_router, prefix="/api/v1/feature-sets")
    app.include_router(label_set_router, prefix="/api/v1/label-sets")
    app.include_router(validation_router, prefix="/api/v1/validation")
    app.include_router(experiment_router, prefix="/api/v1/experiments")
    app.include_router(risk_router, prefix="/api/v1/risk")
    app.include_router(config_router, prefix="/api/v1/config")
    app.include_router(audit_router, prefix="/api/v1/audit")
    app.include_router(backtest_router, prefix="/api/v1/backtest")
    app.include_router(data_router, prefix="/api/v1/data")
    app.include_router(broker_router, prefix="/api/v1")
    app.include_router(deployment_router, prefix="/api/v1/deployments")
    app.include_router(live_router, prefix="/api/v1/live")
    app.include_router(pipeline_router, prefix="/api/v1/pipeline")
    app.include_router(ws_pipeline_router)
    app.include_router(ws_backtest_router)
    app.include_router(ws_data_router)
    app.include_router(ws_deployment_router)
    app.include_router(ws_live_router)
    app.include_router(ws_sweep_router)
    app.include_router(ws_audit_router)

    def _request_id() -> str | None:
        return request_id_var.get(None)

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        # Inputs can contain secrets or binary data, and validator contexts can contain exceptions.
        errors = [{"loc": error["loc"], "msg": error["msg"], "type": error["type"]} for error in exc.errors()]
        detail = "; ".join(f"{'.'.join(map(str, error['loc']))}: {error['msg']}" for error in errors)
        return JSONResponse(
            status_code=422,
            content={
                "error": "InvalidRequest",
                "detail": detail or "Request validation failed.",
                "request_id": _request_id(),
                "field_errors": errors,
            },
        )

    @app.exception_handler(HTTPException)
    async def http_error_handler(request: Request, exc: HTTPException) -> JSONResponse:
        codes = {404: "ResourceNotFound", 405: "MethodNotAllowed", 409: "Conflict", 422: "InvalidRequest"}
        body: dict[str, Any] = {
            "error": codes.get(exc.status_code, "HTTPError"),
            "detail": str(exc.detail),
            "request_id": _request_id(),
        }
        if exc.status_code == 422:
            body["field_errors"] = []
        return JSONResponse(status_code=exc.status_code, content=body, headers=exc.headers)

    @app.exception_handler(ResourceNotFoundError)
    async def not_found_handler(request: Request, exc: ResourceNotFoundError) -> JSONResponse:
        return JSONResponse(
            status_code=404,
            content={
                "error": "ResourceNotFound",
                "detail": str(exc),
                "request_id": _request_id(),
            },
        )

    @app.exception_handler(ConflictError)
    @app.exception_handler(InvalidStateError)
    async def conflict_handler(request: Request, exc: ConflictError) -> JSONResponse:
        return JSONResponse(
            status_code=409,
            content={
                "error": "Conflict",
                "detail": str(exc),
                "request_id": _request_id(),
            },
        )

    @app.exception_handler(AdapterLoadError)
    async def adapter_load_handler(request: Request, exc: AdapterLoadError) -> JSONResponse:

        return JSONResponse(
            status_code=400,
            content={
                "error": "AdapterLoadFailed",
                "detail": str(exc),
                "request_id": _request_id(),
            },
        )

    @app.exception_handler(InvalidBindingError)
    async def invalid_binding_handler(request: Request, exc: InvalidBindingError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": "InvalidBinding",
                "field_errors": [],
                "detail": str(exc),
                "request_id": _request_id(),
            },
        )

    @app.exception_handler(InvalidRequestError)
    async def invalid_request_handler(request: Request, exc: InvalidRequestError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": "InvalidRequest",
                "field_errors": [],
                "detail": str(exc),
                "request_id": _request_id(),
            },
        )

    @app.exception_handler(TrainingCapacityError)
    async def training_capacity_handler(request: Request, exc: TrainingCapacityError) -> JSONResponse:
        return JSONResponse(
            status_code=429,
            content={
                "error": "TrainingCapacityExhausted",
                "detail": str(exc),
                "request_id": _request_id(),
            },
            headers={"Retry-After": str(exc.retry_after_seconds)},
        )

    @app.exception_handler(BacktestCapacityError)
    async def backtest_capacity_handler(request: Request, exc: BacktestCapacityError) -> JSONResponse:
        return JSONResponse(
            status_code=429,
            content={
                "error": "BacktestCapacityExhausted",
                "detail": str(exc),
                "request_id": _request_id(),
            },
            headers={"Retry-After": str(exc.retry_after_seconds)},
        )

    @app.exception_handler(ProFeatureRequiredError)
    async def pro_feature_handler(request: Request, exc: ProFeatureRequiredError) -> JSONResponse:
        return JSONResponse(
            status_code=402,
            content={
                "error": "ProFeatureRequired",
                "detail": str(exc),
                "request_id": _request_id(),
                "capability": exc.capability,
                "docs_url": exc.docs_url,
            },
        )

    @app.exception_handler(LicenseEntitlementError)
    async def license_entitlement_handler(request: Request, exc: LicenseEntitlementError) -> JSONResponse:
        return JSONResponse(
            status_code=402,
            content={
                "error": "ProFeatureRequired",
                "detail": str(exc),
                "request_id": _request_id(),
                "capability": exc.capability,
                "docs_url": exc.docs_url,
            },
        )

    @app.exception_handler(LicenseValidationError)
    async def license_validation_handler(request: Request, exc: LicenseValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=402,
            content={
                "error": "ProFeatureRequired",
                "detail": str(exc),
                "request_id": _request_id(),
                "capability": exc.capability,
                "docs_url": exc.docs_url,
            },
        )

    @app.exception_handler(ChainLimitExceededError)
    async def chain_limit_handler(request: Request, exc: ChainLimitExceededError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": "chain limit exceeded",
                "field_errors": [],
                "detail": str(exc),
                "request_id": _request_id(),
                "max_chains": exc.max_chains,
                "requested": exc.requested,
            },
        )

    @app.exception_handler(Exception)
    async def unhandled_handler(request: Request, exc: Exception) -> JSONResponse:

        return _internal_error_response(exc)

    return app


# Module-level app instance for uvicorn / direct import.
app = create_app()


def _asyncpg_url(url: str) -> str:
    return url.replace("postgresql+asyncpg://", "postgresql://", 1)


def _questdb_config_from_settings(settings: Settings) -> dict[str, Any]:
    return {
        "host": settings.questdb.host,
        "ilp_port": settings.questdb.port,
        "http_port": settings.questdb.http_port,
        "pg_port": settings.questdb.pg_port,
        "pg_user": settings.questdb.pg_user,
        "pg_password": settings.questdb.pg_password.get_secret_value(),
        "parquet_root": settings.storage.parquet_root,
    }
