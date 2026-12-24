# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Broker status API routes."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

import structlog
from fastapi import APIRouter, Request
from pydantic import BaseModel

from cadlag_ce.core.broker_types import FeedFacts, GatewayHealthStatus, ServerClock

if TYPE_CHECKING:
    from cadlag_ce.core.broker_types import GatewayCapabilities
    from cadlag_ce.core.protocols import DataGateway
    from cadlag_ce.data.gateway_registry import GatewayRegistry

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["Brokers"])


class BrokerCapabilitiesResponse(BaseModel):
    """Serialised form of GatewayCapabilities."""

    supports_historical_bars: bool
    supports_price_snapshot: bool
    supports_streaming_prices: bool
    supports_streaming_bars: bool
    supported_source_types: list[str]
    server_clock: ServerClock | None
    feed: FeedFacts | None


class BrokerStatusResponse(BaseModel):
    """Status of a single registered broker."""

    broker_id: str
    type: str
    data_connected: bool
    order_connected: bool
    health: GatewayHealthStatus | None = None
    capabilities: BrokerCapabilitiesResponse | None = None


def _serialize_capabilities(caps: GatewayCapabilities) -> BrokerCapabilitiesResponse:
    return BrokerCapabilitiesResponse(
        supports_historical_bars=caps.supports_historical_bars,
        supports_price_snapshot=caps.supports_price_snapshot,
        supports_streaming_prices=caps.supports_streaming_prices,
        supports_streaming_bars=caps.supports_streaming_bars,
        supported_source_types=sorted(caps.supported_source_types),
        server_clock=caps.server_clock,
        feed=caps.feed,
    )


async def probe_broker(gateway: DataGateway) -> GatewayHealthStatus:
    """Report a failed probe as a disconnected gateway with its error."""
    try:
        return await gateway.health_check()
    except Exception as exc:
        return GatewayHealthStatus(
            connected=False,
            trade_allowed=False,
            last_check=datetime.now(UTC),
            last_error=str(exc) or type(exc).__name__,
        )


@router.get("/brokers", response_model=list[BrokerStatusResponse])
async def list_brokers(request: Request) -> list[BrokerStatusResponse]:
    """Return the status of all registered brokers."""

    registry: GatewayRegistry = request.app.state.gateway_registry
    data_gateways = registry.list_data()
    order_gateways = registry.list_order()

    broker_ids = sorted(set(data_gateways) | set(order_gateways))
    results: list[BrokerStatusResponse] = []
    for broker_id in broker_ids:
        dg = data_gateways.get(broker_id)
        og = order_gateways.get(broker_id)

        health = await probe_broker(dg) if dg is not None else None
        data_connected = health is not None and health.connected
        if health is not None and not health.connected:
            logger.warning("health_check_failed", broker_id=broker_id, error=health.last_error)

        try:
            broker_type = registry.get_provider_type(broker_id)
        except KeyError:
            broker_type = broker_id

        results.append(
            BrokerStatusResponse(
                broker_id=broker_id,
                type=broker_type,
                data_connected=data_connected,
                order_connected=data_connected and og is not None,
                health=health,
                capabilities=_serialize_capabilities(dg.get_capabilities()) if dg is not None else None,
            )
        )
    return results
