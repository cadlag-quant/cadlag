# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Execution-facing adapter for broker order gateways."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import structlog

from cadlag_ce.core.broker_types import (
    AccountDeclaration,
    BrokerOrder,
    BrokerOrderRequest,
    BrokerOrderResult,
    account_refusal,
    declaration_refusal,
)
from cadlag_ce.core.exceptions import BrokerError
from cadlag_ce.core.order_comment import matches_client_order_id
from cadlag_ce.execution.adapters.base import OrderAdapter, OrderResult

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from cadlag_ce.core.protocols import OrderGateway

__all__ = ["AccountDeclarationError", "BrokerOrderAdapter", "SendWatch", "order_status_from_broker"]

log = structlog.get_logger()


_EXECUTION_TAG = "cadlag"


# A broker's "pending" means that the broker holds the order, so it is SUBMITTED here, not PENDING.
_ORDER_STATUS_BY_BROKER_STATUS: dict[str, str] = {
    "pending": "SUBMITTED",
    "partial": "PARTIALLY_FILLED",
    "filled": "FILLED",
    "cancelled": "CANCELLED",
    "expired": "EXPIRED",
    "rejected": "REJECTED",
}


def order_status_from_broker(status: str) -> str:
    """Return the platform's order status for a broker order status.

    ``status`` is one of ``BROKER_ORDER_STATUSES``, compared exactly. Any other value is logged and read as
    ``pending``, so an order is never closed on a status that is not known.
    """
    order_status = _ORDER_STATUS_BY_BROKER_STATUS.get(status)
    if order_status is None:
        log.warning("broker_order_adapter.unknown_broker_status", status=status)
        return _ORDER_STATUS_BY_BROKER_STATUS["pending"]
    return order_status


def _nothing_listed(_orders: Sequence[BrokerOrder]) -> None:
    return None



@dataclass(frozen=True)
class SendWatch:
    """What one send tells its sender while it runs, each at once and before anything else is awaited.

    ``reported`` takes each filled quantity that the broker reports for the order. ``before_send`` takes the open orders
    of the duplicate check when the order itself is not among them, and returns why the order must not be sent, or
    ``None``. ``listed`` takes every other list of open orders that the send reads.
    """

    reported: Callable[[float], None]
    before_send: Callable[[Sequence[BrokerOrder]], str | None] = _nothing_listed
    listed: Callable[[Sequence[BrokerOrder]], None] = _nothing_listed


_UNWATCHED = SendWatch(reported=lambda _quantity: None)




class AccountDeclarationError(BrokerError):
    """The broker is on another account than the one its configuration declares."""


class BrokerOrderAdapter(OrderAdapter):
    """Adapt a broker-facing OrderGateway to the execution OrderAdapter API."""

    def __init__(self, gateway: OrderGateway, *, declaration: AccountDeclaration | None = None) -> None:
        """Adapt ``gateway``; ``declaration`` is the account that the broker's configuration declares, if any."""
        self._gateway = gateway
        self._declaration = declaration or AccountDeclaration()

    async def connect(self, config: dict[str, Any]) -> None:
        """Connect the underlying broker order gateway, and refuse an account that the chain may not trade.

        The account is read once, when the gateway is connected. One that differs from a key the broker's
        configuration declares raises ``AccountDeclarationError``, and one that does not keep a single net position
        per symbol, or that does not say, raises ``BrokerError``. The chain does not start then; the gateway stays
        connected for the data side and for the other chains that share it. A key that is not set refuses nothing.
        """
        _ = config
        await self._gateway.connect()

        account = await self._gateway.get_account()
        refusal = declaration_refusal(account, self._declaration)
        if refusal is not None:
            raise AccountDeclarationError(refusal)
        refusal = account_refusal(account)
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
        return await self._submit_watched(symbol, direction, quantity, order_type, price, client_order_id, _UNWATCHED)

    async def _submit_watched(
        self,
        symbol: str,
        direction: str,
        quantity: float,
        order_type: str,
        price: float | None,
        client_order_id: str | None,
        watch: SendWatch,
    ) -> OrderResult:
        """Submit an order as ``submit_order()`` does, and tell ``watch`` what the broker shows meanwhile.

        An order that ``watch`` does not let go is returned as rejected with its reason; the broker is asked for no
        pre-check and gets no order then.
        """

        def rejected(reason: str) -> OrderResult:
            return OrderResult(
                order_id=client_order_id or "",
                client_order_id=client_order_id,
                symbol=symbol,
                direction=direction.upper(),
                quantity=quantity,
                status="REJECTED",
                timestamp=datetime.now(UTC),
                error_message=reason,
            )

        open_orders = await self._gateway.get_open_orders() if client_order_id else []
        existing = self._existing_order(open_orders, client_order_id)
        if existing is not None:
            watch.reported(_filled_quantity(existing))
            watch.listed(open_orders)
            return existing
        reason = watch.before_send(open_orders)
        if reason is not None:
            return rejected(reason)

        request = self._build_broker_order_request(symbol, direction, quantity, order_type, price, client_order_id)
        check = await self._gateway.check_order(request)
        if check.retcode != 0:
            return rejected(check.comment or f"Broker pre-check failed with retcode {check.retcode}")

        broker_result = await self._gateway.submit_order(request)
        result = self._broker_result_to_order_result(broker_result, request)
        watch.reported(_filled_quantity(result))
        if result.status == "PARTIALLY_FILLED":
            return await self._settle_part_fill(result, watch)
        return result

    async def _settle_part_fill(self, result: OrderResult, watch: SendWatch) -> OrderResult:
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
        listed = next((order for order in open_orders if order.broker_order_id == result.broker_order_id), None)
        if listed is not None:
            watch.reported(listed.filled_quantity)
        watch.listed(open_orders)
        if listed is not None:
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

    def _build_broker_order_request(
        self,
        symbol: str,
        direction: str,
        quantity: float,
        order_type: str,
        price: float | None,
        client_order_id: str | None,
    ) -> BrokerOrderRequest:
        return BrokerOrderRequest(
            client_order_id=client_order_id or "",
            symbol=symbol,
            side=self._translate_direction(direction),
            order_type=self._translate_order_type(order_type),
            quantity=quantity,
            price=price,
            broker_comment=client_order_id or "",
            execution_tag=_EXECUTION_TAG,
        )

    def _broker_result_to_order_result(self, bor: BrokerOrderResult, request: BrokerOrderRequest) -> OrderResult:
        status = order_status_from_broker(bor.status)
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

    def _existing_order(self, open_orders: Sequence[BrokerOrder], client_order_id: str | None) -> OrderResult | None:
        if not client_order_id:
            return None
        for order in open_orders:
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
            status=order_status_from_broker(order.status),
            fill_price=None,
            timestamp=order.created_at,
            broker_order_id=order.broker_order_id,
        )


def _filled_quantity(result: OrderResult) -> float:
    """Return what an answer reports as filled: the whole accepted quantity of a filled order."""
    return max(result.quantity, result.filled_quantity) if result.status == "FILLED" else result.filled_quantity
