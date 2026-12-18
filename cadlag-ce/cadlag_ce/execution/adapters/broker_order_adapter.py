# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Execution-facing adapter for broker order gateways."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import structlog

from cadlag_ce.core.broker_types import BrokerOrder, BrokerOrderRequest, BrokerOrderResult, account_refusal
from cadlag_ce.core.exceptions import BrokerError
from cadlag_ce.core.order_comment import matches_client_order_id
from cadlag_ce.execution.adapters.base import OrderAdapter, OrderResult
from cadlag_ce.execution.order_identity import CADLAG_MAGIC_NUMBER, extract_magic_number

if TYPE_CHECKING:
    from cadlag_ce.core.protocols import OrderGateway

__all__ = ["BrokerOrderAdapter"]

log = structlog.get_logger()


class BrokerOrderAdapter(OrderAdapter):
    """Adapt a broker-facing OrderGateway to the execution OrderAdapter API."""

    def __init__(self, gateway: OrderGateway) -> None:
        self._gateway = gateway

    async def connect(self, config: dict[str, Any]) -> None:
        """Connect the underlying broker order gateway, and refuse an account that is not a netting account.

        The account is read once the gateway is connected. One that does not keep a single net position per symbol,
        or that does not say, raises ``BrokerError`` and the chain does not start; the gateway stays connected for
        the data side and for the other chains that share it.
        """
        _ = config
        await self._gateway.connect()

        refusal = account_refusal(await self._gateway.get_account())
        if refusal is not None:
            raise BrokerError(f"the broker account {refusal}")

    async def disconnect(self) -> None:
        """Release this adapter and leave the broker order gateway connected.

        The gateway is shared by every deployment on its broker, so stopping one chain must not disconnect it.
        The gateway registry disconnects it at application shutdown.
        """


    async def submit_order(
        self,
        symbol: str,
        direction: str,
        quantity: float,
        order_type: str,
        price: float | None = None,
        client_order_id: str | None = None,
    ) -> OrderResult:
        """Submit an order after open-order dedupe and broker pre-check."""
        existing = await self._check_existing_order(client_order_id)
        if existing is not None:
            return existing

        request = self._build_broker_order_request(symbol, direction, quantity, order_type, price, client_order_id)
        check = await self._gateway.check_order(request)
        if check.retcode != 0:
            return OrderResult(
                order_id=client_order_id or "",
                client_order_id=client_order_id,
                symbol=symbol,
                direction=direction.upper(),
                quantity=quantity,
                status="REJECTED",
                timestamp=datetime.now(UTC),
                error_message=check.comment or f"Broker pre-check failed with retcode {check.retcode}",
            )

        broker_result = await self._gateway.submit_order(request)
        result = self._broker_result_to_order_result(broker_result, request)
        if result.status == "PARTIALLY_FILLED":
            return await self._settle_part_fill(result)
        return result

    async def _settle_part_fill(self, result: OrderResult) -> OrderResult:
        """Return a part fill as cancelled when the broker no longer lists its order.

        An order that is filled in part and then cancelled by the broker, as an immediate-or-cancel order is,
        leaves no open order. When the result has no broker order id, or the read of the open orders fails in any
        way, it stays partially filled: an order that was sent is never cancelled on doubt, and a failed read never
        loses the result of an order that was sent.
        """
        if not result.broker_order_id:
            log.warning(
                "broker_order_adapter.part_fill_unsettled", order_id=result.order_id, reason="no broker order id"
            )
            return result
        try:
            open_orders = await self._gateway.get_open_orders()
        except Exception as exc:
            # The order is already sent and part filled, so no failure of this read may escape and lose its result.
            log.warning(
                "broker_order_adapter.part_fill_unsettled",
                order_id=result.order_id,
                reason=f"{type(exc).__name__}: {exc}",
            )
            return result
        if any(order.broker_order_id == result.broker_order_id for order in open_orders):
            return result
        return replace(result, status="CANCELLED")

    async def cancel_order(self, broker_order_id: str) -> bool:
        """Cancel a broker-native order id through the gateway."""
        return await self._gateway.cancel_order(broker_order_id)

    async def get_open_orders(self) -> list[OrderResult]:
        """Return currently open broker orders translated to OrderResult."""
        return [self._broker_order_to_order_result(order) for order in await self._gateway.get_open_orders()]

    async def get_positions(self) -> list[Any]:
        """Return broker positions without persistence-side translation."""
        return await self._gateway.get_positions()

    async def get_account(self) -> Any:
        """Return broker account information."""
        return await self._gateway.get_account()

    def _translate_direction(self, direction: str) -> str:
        normalized = direction.upper()
        if normalized == "BUY":
            return "buy"
        if normalized == "SELL":
            return "sell"
        raise ValueError(f"Unsupported order direction: {direction!r}")

    def _translate_order_type(self, order_type: str) -> str:
        normalized = order_type.upper()
        if normalized == "MARKET":
            return "market"
        if normalized == "LIMIT":
            return "limit"
        raise ValueError(f"Unsupported order type: {order_type!r}")

    def _translate_broker_status(self, broker_status: str) -> str:
        normalized = broker_status.strip().lower()
        if normalized in {"filled", "done"}:
            return "FILLED"
        if normalized in {"partial", "partially_filled", "partially-filled"}:
            return "PARTIALLY_FILLED"
        if normalized in {"rejected", "failed"}:
            return "REJECTED"
        if normalized in {"cancelled", "canceled"}:
            return "CANCELLED"
        if normalized == "expired":
            return "EXPIRED"
        if normalized in {"pending", "submitted", "accepted", "open", "placed"}:
            return "SUBMITTED"
        return "SUBMITTED"

    def _build_broker_order_request(
        self,
        symbol: str,
        direction: str,
        quantity: float,
        order_type: str,
        price: float | None,
        client_order_id: str | None,
    ) -> BrokerOrderRequest:
        magic_number = extract_magic_number(client_order_id) or CADLAG_MAGIC_NUMBER
        execution_tag = f"cadlag:{magic_number}"
        return BrokerOrderRequest(
            client_order_id=client_order_id or "",
            symbol=symbol,
            side=self._translate_direction(direction),
            order_type=self._translate_order_type(order_type),
            quantity=quantity,
            price=price,
            broker_comment=client_order_id or execution_tag,
            execution_tag=execution_tag,
            raw_payload={"magic_number": magic_number},
        )

    def _broker_result_to_order_result(self, bor: BrokerOrderResult, request: BrokerOrderRequest) -> OrderResult:
        status = self._translate_broker_status(bor.status)
        return OrderResult(
            order_id=bor.broker_order_id,
            client_order_id=bor.client_order_id,
            symbol=request.symbol,
            direction=request.side.upper(),
            # A gateway that rounds the quantity reports what it sent, so the order's fills can reach it.
            quantity=request.quantity if bor.accepted_quantity is None else bor.accepted_quantity,
            filled_quantity=bor.filled_quantity,
            status=status,
            fill_price=bor.filled_price if bor.filled_price > 0.0 else None,
            commission=bor.commission,
            timestamp=datetime.now(UTC),
            broker_order_id=bor.broker_order_id,
            error_message=bor.broker_comment if status == "REJECTED" else None,
        )

    async def _check_existing_order(self, client_order_id: str | None) -> OrderResult | None:
        if not client_order_id:
            return None
        for order in await self._gateway.get_open_orders():
            if matches_client_order_id(order.client_order_id, client_order_id):
                # An order carrying only the comment token reports the requested id.
                return self._broker_order_to_order_result(order, client_order_id)
        return None

    def _broker_order_to_order_result(self, order: BrokerOrder, client_order_id: str | None = None) -> OrderResult:
        return OrderResult(
            order_id=order.broker_order_id,
            client_order_id=client_order_id or order.client_order_id,
            symbol=order.symbol,
            direction=order.side.upper(),
            quantity=order.quantity,
            filled_quantity=order.filled_quantity,
            status=self._translate_broker_status(order.status),
            fill_price=None,
            timestamp=order.created_at,
            broker_order_id=order.broker_order_id,
        )
