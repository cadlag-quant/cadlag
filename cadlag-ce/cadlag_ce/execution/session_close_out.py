# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.

"""Close out one live or paper session: cancel its open orders, close its positions, record what the broker lacks."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from cadlag_ce.core.domain import FillResult, OHLCVBar, OrderIntent
from cadlag_ce.core.exceptions import BrokerError, ConflictError
from cadlag_ce.core.order_comment import order_comment_token
from cadlag_ce.execution.adapters.base import OrderResult
from cadlag_ce.execution.adapters.paper_order_adapter import PaperOrderAdapter
from cadlag_ce.execution.live_order_persister import external_close_fill_id, internal_offset_fill_id
from cadlag_ce.execution.order_identity import build_client_order_id

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
    from uuid import UUID

    from cadlag_ce.core.domain import OrderRecord
    from cadlag_ce.core.protocols import BarSource, OrderGateway
    from cadlag_ce.execution.adapters.base import OrderAdapter
    from cadlag_ce.execution.live_order_persister import LiveOrderPersister
    from cadlag_ce.execution.portfolio_book import PortfolioBook, Position

__all__ = [
    "CLOSE_OUT_FILL_SECONDS",
    "CloseOutContext",
    "CloseOutDeadline",
    "CloseOutResult",
    "ExternalClose",
    "close_out_session",
    "prepare_close_out",
]

# The longest a live close-out waits for the fills of its closing orders.
CLOSE_OUT_FILL_SECONDS = 10.0

_BROKER_ERRORS = (BrokerError, OSError, TimeoutError)
_OPEN_ORDER_STATUSES = frozenset({"PENDING", "SUBMITTED", "PARTIALLY_FILLED"})
_QUANTITY_TOLERANCE = 1e-9
# The pause between two fill checks when the session has no bar to read.
_POLL_SECONDS = 0.1


class CloseOutDeadline:
    """The one time limit of a session's waits for fills, started by the first wait that has to wait.

    A stop's prepare step and its close-out of the same session share one, so the session waits at most
    ``CLOSE_OUT_FILL_SECONDS`` in total. The clock is stopped between the two, so the time a stop spends on the
    other sessions in between is not the session's.
    """

    def __init__(self) -> None:
        self._at: float | None = None
        # The time left once the clock was stopped; None until it was.
        self._left: float | None = None

    def remaining(self) -> float:
        """Return the seconds left, starting the clock if no wait has started it since it was last stopped."""
        now = asyncio.get_running_loop().time()
        if self._at is None:
            self._at = now + (CLOSE_OUT_FILL_SECONDS if self._left is None else self._left)
        return self._at - now

    def stop_clock(self) -> None:
        """Keep the time left and stop counting; the next wait that has to wait counts it down again."""
        if self._at is not None:
            self._left = max(self._at - asyncio.get_running_loop().time(), 0.0)
            self._at = None


@dataclass(frozen=True)
class ExternalClose:
    """One position part recorded as closed outside the platform."""

    symbol: str
    direction: str
    quantity: float
    price: float
    order_id: UUID


@dataclass(frozen=True)
class CloseOutResult:
    """What a close-out recorded without a broker deal behind it."""

    external_closes: tuple[ExternalClose, ...] = ()


@dataclass
class CloseOutContext:
    """What a close-out needs to know about one session and how to reach its broker and its records.

    ``positions`` is the session's own open positions and ``other_net`` the signed net quantity the deployment's
    other sessions hold on a symbol (long positive). ``others_trading`` tells whether another session of the
    deployment trades a symbol. ``refresh_fills`` records the broker's new deals and applies every recorded fill
    the book lacks. ``fill_applied`` is told the ID of each external close and internal offset a live close-out
    applies to the book itself. ``deadline`` is the session's one limit for its waits for fills: a caller that
    prepares a session and then closes it out passes the same one to both.
    """

    session_id: UUID
    chain_id: str
    strategy_version: str
    symbol: str
    interval: str
    mode: str
    book: Callable[[], PortfolioBook]
    positions: Callable[[], Sequence[Position]]
    other_net: Callable[[str], float]
    others_trading: Callable[[str], bool]
    order_adapter: OrderAdapter
    order_gateway: OrderGateway | None
    bar_source: BarSource | None
    persister: LiveOrderPersister
    next_client_order_id: Callable[[], str]
    order_counter: Callable[[], int]
    refresh_fills: Callable[[], Awaitable[None]]
    fill_applied: Callable[[str], None]
    deadline: CloseOutDeadline = field(default_factory=CloseOutDeadline)
    clock: Callable[[], datetime] = lambda: datetime.now(UTC)


async def prepare_close_out(ctx: CloseOutContext) -> None:
    """Record the session's fills, cancel its open orders at the broker and record the fills again.

    A paper session has nothing to cancel. A refusal raises ``ConflictError`` and changes nothing else.
    """
    if ctx.mode != "live":
        return
    try:
        await _prepare_live(ctx, ctx.deadline)
    except _BROKER_ERRORS as exc:
        raise _refusal(ctx, ctx.symbol, f"broker error: {exc}") from exc
    # The close-out that follows takes the time left, whatever the stop does for other sessions in between.
    ctx.deadline.stop_clock()


async def close_out_session(ctx: CloseOutContext) -> CloseOutResult:
    """Close the session's positions as far as the broker covers them and record the rest.

    Position parts that offset each other are recorded as internal offsets, and what the broker lacks as an
    external close. Raises ``ConflictError`` on any refusal; nothing is recorded as closed outside the platform then.
    """
    if ctx.mode != "live":
        await _close_out_paper(ctx)
        return CloseOutResult()
    try:
        return await _close_out_live(ctx)
    except _BROKER_ERRORS as exc:
        raise _refusal(ctx, ctx.symbol, f"broker error: {exc}") from exc


def _refusal(ctx: CloseOutContext, symbol: str, answer: str) -> ConflictError:
    return ConflictError(f"cannot close out session {ctx.session_id} on {symbol}: {answer}")


def _gateway(ctx: CloseOutContext) -> OrderGateway:
    if ctx.order_gateway is None:
        raise RuntimeError("a live close-out requires an order gateway")
    return ctx.order_gateway


def _signed(position: Position) -> float:
    return position.size if position.direction == "LONG" else -position.size


def _closing_direction(position: Position) -> str:
    return "SELL" if position.direction == "LONG" else "BUY"


# --- live ---


async def _cancel_after_refusal(ctx: CloseOutContext, deadline: CloseOutDeadline) -> None:
    """Cancel the closing orders a refused close-out left working, keeping the refusal that is being raised."""
    with suppress(ConflictError, *_BROKER_ERRORS):
        await _cancel_open_orders(ctx, deadline)
        await ctx.refresh_fills()


async def _prepare_live(ctx: CloseOutContext, deadline: CloseOutDeadline) -> None:
    await ctx.refresh_fills()
    await _cancel_open_orders(ctx, deadline)
    # A fill that landed while the orders were cancelled is counted before positions are read.
    await ctx.refresh_fills()


async def _close_out_live(ctx: CloseOutContext) -> CloseOutResult:
    # Every wait for fills of this session, its prepare step's included, shares one limit.
    deadline = ctx.deadline
    await _prepare_live(ctx, deadline)
    # An order the broker answered as filled is counted before coverage: its position, or its exit, is in the book.
    recorded = await _orders_awaiting_recorded_fills(ctx)
    if recorded:
        await _wait_for_fills(ctx, recorded, deadline)
    closes, uncovered = await _plan(ctx)
    _refuse_shortfall_on_traded_symbol(ctx, uncovered)

    closing_order_ids: list[UUID] = []
    attempted = False
    try:
        for position, quantity in closes:
            attempted = True
            closing_order_ids.append(await _submit_closing_order(ctx, position, quantity))
        await ctx.refresh_fills()
        if closing_order_ids:
            await _wait_for_fills(ctx, closing_order_ids, deadline)

        # The broker is read once more: only what it still does not cover is closed outside the platform.
        await ctx.refresh_fills()
        closes, uncovered = await _plan(ctx)
        if closes:
            symbols = ", ".join(sorted({position.symbol for position, _ in closes}))
            raise _refusal(ctx, symbols, "the broker covers a quantity it did not cover before; retry the close-out")
        _refuse_shortfall_on_traded_symbol(ctx, uncovered)
        _ensure_no_working_orders(ctx)
    except (ConflictError, *_BROKER_ERRORS):
        if attempted:
            await _cancel_after_refusal(ctx, deadline)
        raise
    offsets, shortfalls = _split_offsets(uncovered)
    await _record_internal_offsets(ctx, offsets)
    external_closes = [await _record_external_close(ctx, position, quantity) for position, quantity in shortfalls]
    _ensure_flat(ctx)
    return CloseOutResult(external_closes=tuple(external_closes))


def _session_client_order_ids(ctx: CloseOutContext) -> set[str]:
    identities = {
        build_client_order_id(ctx.session_id, ctx.chain_id, sequence) for sequence in range(1, ctx.order_counter() + 1)
    }
    return identities | {order_comment_token(identity) for identity in identities}


async def _cancel_open_orders(ctx: CloseOutContext, deadline: CloseOutDeadline) -> None:
    """Cancel every open order of the session at the broker, recorded or not."""
    gateway = _gateway(ctx)
    records = await ctx.persister.get_orders_by_session(ctx.session_id)
    targets: dict[str, OrderRecord | None] = {
        record.broker_order_id: record
        for record in records
        if record.broker_order_id is not None and record.status.upper() in _OPEN_ORDER_STATUSES
    }
    session_ids = _session_client_order_ids(ctx)
    for open_order in await gateway.get_open_orders():
        # An order the broker accepted from a submit that failed has no persisted row.
        if open_order.client_order_id in session_ids and open_order.broker_order_id not in targets:
            targets[open_order.broker_order_id] = None

    for broker_order_id, record in targets.items():
        if await gateway.cancel_order(broker_order_id):
            await _mark_cancelled(ctx, record)
            continue
        # The broker did not cancel it: it may have filled meanwhile, which is no refusal.
        await ctx.refresh_fills()
        still_open = {order.broker_order_id for order in await gateway.get_open_orders()}
        if broker_order_id in still_open:
            symbol = record.symbol if record is not None else ctx.symbol
            raise _refusal(ctx, symbol, f"the broker refused to cancel its open order {broker_order_id}")
        if record is None:
            continue
        current = await _wait_for_the_deal(ctx, record, deadline)
        if current.status.upper() in _OPEN_ORDER_STATUSES:
            # No deal by the limit: an order that expired or was rejected never gets one, but one that just filled
            # may still. It is marked cancelled so that the retry no longer targets it, and this attempt refuses, so a
            # late deal has until the retry, whose first refresh records it.
            await _mark_cancelled(ctx, current)
            raise _refusal(
                ctx,
                current.symbol,
                f"the broker no longer lists order {broker_order_id}, which it refused to cancel, "
                f"and its deal is not recorded within {CLOSE_OUT_FILL_SECONDS:g} seconds; retry the close-out",
            )


async def _wait_for_the_deal(ctx: CloseOutContext, record: OrderRecord, deadline: CloseOutDeadline) -> OrderRecord:
    """Wait for the deal of an order whose cancel the broker refused and that it no longer lists.

    The order may have just filled, with its deal not listed yet; one that expired or was rejected never gets a
    deal, so the wait ends at the shared limit, where the caller marks the order cancelled and refuses once. No bar
    is read. Returns the order's latest record.
    """
    before = (await _recorded_quantities(ctx)).get(record.order_id, 0.0)
    while True:
        await ctx.refresh_fills()
        current = next(
            (
                order
                for order in await ctx.persister.get_orders_by_session(ctx.session_id)
                if order.order_id == record.order_id
            ),
            record,
        )
        recorded = (await _recorded_quantities(ctx)).get(record.order_id, 0.0)
        if current.status.upper() not in _OPEN_ORDER_STATUSES or recorded > before + _QUANTITY_TOLERANCE:
            return current
        remaining = deadline.remaining()
        if remaining <= 0.0:
            return current
        await asyncio.sleep(min(_POLL_SECONDS, remaining))


async def _mark_cancelled(ctx: CloseOutContext, record: OrderRecord | None) -> None:
    if record is None:
        return
    await ctx.persister.mark_order_cancelled(record.order_id)
    ctx.book().remove_working_order(str(record.order_id))


async def _broker_net_quantities(ctx: CloseOutContext) -> dict[str, float]:
    nets: dict[str, float] = {}
    for position in await _gateway(ctx).get_positions():
        sign = 1.0 if position.side.lower() in {"buy", "long"} else -1.0
        nets[position.symbol] = nets.get(position.symbol, 0.0) + sign * position.quantity
    return nets


async def _plan(ctx: CloseOutContext) -> tuple[list[tuple[Position, float]], list[tuple[Position, float]]]:
    """Share what the broker covers out over the session's positions, per symbol, on signed net quantities.

    Returns the position parts to close with a closing order and the parts the broker does not cover.
    """
    broker_nets = await _broker_net_quantities(ctx)
    by_symbol: dict[str, list[Position]] = {}
    for position in ctx.positions():
        by_symbol.setdefault(position.symbol, []).append(position)

    closes: list[tuple[Position, float]] = []
    uncovered: list[tuple[Position, float]] = []
    for symbol, positions in sorted(by_symbol.items()):
        ordered = sorted(positions, key=lambda position: (position.tag, position.position_id))
        session_net = sum(_signed(position) for position in ordered)
        available = broker_nets.get(symbol, 0.0) - ctx.other_net(symbol)
        covered = 0.0
        if session_net * available > 0.0:
            covered = min(abs(available), abs(session_net))
        if covered <= _QUANTITY_TOLERANCE:
            uncovered.extend((position, position.size) for position in ordered)
            continue
        # Closing orders go only in the net's direction and total at most the covered quantity, so a close-out
        # never opens a position. The positions against the net and what the covered quantity leaves of the others
        # net to what the broker lacks: they are the uncovered parts, of which the ones that offset each other are
        # recorded as internal offsets and the rest as an external close.
        net_sign = 1.0 if session_net > 0.0 else -1.0
        budget = covered
        for position in ordered:
            if _signed(position) * net_sign < 0.0:
                uncovered.append((position, position.size))
                continue
            quantity = min(position.size, budget)
            budget -= quantity
            if quantity > _QUANTITY_TOLERANCE:
                closes.append((position, quantity))
            if position.size - quantity > _QUANTITY_TOLERANCE:
                uncovered.append((position, position.size - quantity))
    return closes, uncovered


def _split_offsets(
    uncovered: list[tuple[Position, float]],
) -> tuple[list[tuple[Position, float]], list[tuple[Position, float]]]:
    """Split the uncovered position parts into those that offset each other and the shortfall that remains.

    Per symbol, the long parts and the short parts offset each other up to the smaller side's total, taken in
    order; what is left is the net the broker lacks.
    """
    by_symbol: dict[str, list[tuple[Position, float]]] = {}
    for part in uncovered:
        by_symbol.setdefault(part[0].symbol, []).append(part)
    offsets: list[tuple[Position, float]] = []
    shortfalls: list[tuple[Position, float]] = []
    for _symbol, parts in sorted(by_symbol.items()):
        sides = (
            [part for part in parts if part[0].direction == "LONG"],
            [part for part in parts if part[0].direction != "LONG"],
        )
        offset_total = min(sum(quantity for _, quantity in side) for side in sides)
        for side in sides:
            remaining = offset_total
            for position, quantity in side:
                offset = min(quantity, remaining)
                remaining -= offset
                if offset > _QUANTITY_TOLERANCE:
                    offsets.append((position, offset))
                if quantity - offset > _QUANTITY_TOLERANCE:
                    shortfalls.append((position, quantity - offset))
    return offsets, shortfalls


def _refuse_shortfall_on_traded_symbol(ctx: CloseOutContext, uncovered: list[tuple[Position, float]]) -> None:
    """Refuse when the broker lacks a net quantity on a symbol that another session of the deployment trades.

    The uncovered parts of a symbol that offset each other net to nothing, so they are no shortfall.
    """
    shortfall: dict[str, float] = {}
    for position, quantity in uncovered:
        sign = 1.0 if position.direction == "LONG" else -1.0
        shortfall[position.symbol] = shortfall.get(position.symbol, 0.0) + sign * quantity
    for symbol, net in sorted(shortfall.items()):
        if abs(net) > _QUANTITY_TOLERANCE and ctx.others_trading(symbol):
            raise _refusal(
                ctx,
                symbol,
                f"the broker does not cover a net {abs(net):g} and another session of the deployment trades the symbol",
            )


def _closing_intent(ctx: CloseOutContext, position: Position, direction: str, quantity: float) -> OrderIntent:
    return OrderIntent(
        timestamp=ctx.clock(),
        symbol=position.symbol,
        direction=direction,
        quantity=quantity,
        order_type="MARKET",
        reason="session_close_out",
        strategy_version=position.strategy_version,
        tag=position.tag,
        chain_id=position.chain_id,
    )


async def _submit_closing_order(ctx: CloseOutContext, position: Position, quantity: float) -> UUID:
    direction = _closing_direction(position)
    intent = _closing_intent(ctx, position, direction, quantity)
    result = await ctx.order_adapter.submit_order(
        symbol=position.symbol,
        direction=direction,
        quantity=quantity,
        order_type="MARKET",
        client_order_id=ctx.next_client_order_id(),
    )
    if result.status.upper() == "REJECTED":
        raise _refusal(ctx, position.symbol, result.error_message or "the broker rejected the closing order")
    order_id = await ctx.persister.persist_order(intent, result, ctx.session_id)
    ctx.book().record_submission(intent, replace(result, order_id=str(order_id)))
    return order_id


async def _orders_awaiting_recorded_fills(ctx: CloseOutContext) -> list[UUID]:
    """Return the session's orders that a broker answered as filled and whose recorded fills fall short."""
    orders = await ctx.persister.get_orders_by_session(ctx.session_id)
    filled = await _recorded_quantities(ctx)
    return [
        order.order_id
        for order in orders
        # An order with no broker order ID (an external close, an internal offset) has its fill written with it.
        if order.broker_order_id is not None
        and order.status.upper() == "FILLED"
        and filled.get(order.order_id, 0.0) + _QUANTITY_TOLERANCE < order.quantity
    ]


async def _recorded_quantities(ctx: CloseOutContext) -> dict[UUID, float]:
    filled: dict[UUID, float] = {}
    for fill in await ctx.persister.get_fills_by_session(ctx.session_id):
        filled[fill.order_id] = filled.get(fill.order_id, 0.0) + abs(fill.quantity)
    return filled


async def _fill_progress(ctx: CloseOutContext, order_ids: list[UUID]) -> tuple[bool, bool]:
    """Return whether every listed order has recorded fills that reach its quantity, and whether one is still open.

    An order whose row says it is filled but whose deal the platform has not recorded yet is not open: only a
    later read of the broker's deals completes it, so waiting for it needs no bar.
    """
    orders = {record.order_id: record for record in await ctx.persister.get_orders_by_session(ctx.session_id)}
    filled = await _recorded_quantities(ctx)
    unfilled = [
        orders[order_id]
        for order_id in order_ids
        if order_id in orders and filled.get(order_id, 0.0) + _QUANTITY_TOLERANCE < orders[order_id].quantity
    ]
    if not unfilled:
        return True, False
    return False, any(record.status.upper() != "FILLED" for record in unfilled)


async def _close_stream(stream: object) -> None:
    aclose = getattr(stream, "aclose", None)
    if aclose is not None:
        await aclose()


async def _next_bar(stream: AsyncIterator[OHLCVBar]) -> OHLCVBar:
    return await anext(stream)


async def _wait_for_fills(ctx: CloseOutContext, order_ids: list[UUID], deadline: CloseOutDeadline) -> None:
    """Wait for the listed orders' fills to be recorded, reading one bar at a time only while one is still open.

    Only the bar read and the pause between two checks are bounded by the time left; a refresh in flight is
    never cancelled, so a fill it persisted is always applied to the book. When the time is up during a bar read,
    the fills are refreshed and checked once more before the wait gives up.
    """
    stream: AsyncIterator[OHLCVBar] | None = None
    exhausted = ctx.bar_source is None
    order_open = True
    try:
        while True:
            await ctx.refresh_fills()
            filled, order_open = await _fill_progress(ctx, order_ids)
            if filled:
                return
            remaining = deadline.remaining()
            if remaining <= 0.0:
                break
            if exhausted or not order_open:
                await asyncio.sleep(min(_POLL_SECONDS, remaining))
                continue
            if stream is None:
                assert ctx.bar_source is not None
                stream = ctx.bar_source.subscribe(ctx.symbol, ctx.interval)
            try:
                await asyncio.wait_for(_next_bar(stream), remaining)
            except StopAsyncIteration:
                exhausted = True
            except TimeoutError:
                await ctx.refresh_fills()
                filled, order_open = await _fill_progress(ctx, order_ids)
                if filled:
                    return
                break
    finally:
        if stream is not None:
            await _close_stream(stream)
    if order_open:
        raise _refusal(ctx, ctx.symbol, f"an order was not filled within {CLOSE_OUT_FILL_SECONDS:g} seconds")
    raise _refusal(
        ctx,
        ctx.symbol,
        f"the broker filled an order whose deal was not recorded within {CLOSE_OUT_FILL_SECONDS:g} seconds",
    )


def _uncovered_part_order(
    ctx: CloseOutContext, position: Position, quantity: float
) -> tuple[OrderIntent, OrderResult, str]:
    """Return the intent and the filled result of the order that records a position part closed at its mark."""
    direction = _closing_direction(position)
    closed_at = ctx.clock()
    intent = _closing_intent(ctx, position, direction, quantity)
    result = OrderResult(
        order_id="",
        client_order_id=ctx.next_client_order_id(),
        symbol=position.symbol,
        direction=direction,
        quantity=quantity,
        filled_quantity=quantity,
        status="FILLED",
        fill_price=position.current_price,
        commission=0.0,
        timestamp=closed_at,
        broker_order_id=None,
    )
    return intent, result, direction


def _apply_uncovered_part(
    ctx: CloseOutContext, fill_id: str, order_id: UUID, intent: OrderIntent, result: OrderResult
) -> None:
    """Apply a recorded part to the book and tell the chain, with no await between the two."""
    ctx.fill_applied(fill_id)
    ctx.book().process_fill(
        FillResult(
            fill_price=result.fill_price if result.fill_price is not None else 0.0,
            quantity=result.quantity,
            direction=result.direction,
            commission=0.0,
            spread_cost_bps=0.0,
            slippage_cost_bps=0.0,
            timestamp=result.timestamp or ctx.clock(),
            order_id=str(order_id),
        ),
        intent,
    )


async def _record_internal_offsets(ctx: CloseOutContext, offsets: list[tuple[Position, float]]) -> None:
    """Record the parts that offset each other, a symbol's legs together in one write, nothing sent to the broker."""
    by_symbol: dict[str, list[tuple[Position, float]]] = {}
    for part in offsets:
        by_symbol.setdefault(part[0].symbol, []).append(part)
    for parts in by_symbol.values():
        legs = [_uncovered_part_order(ctx, position, quantity)[:2] for position, quantity in parts]
        order_ids = await ctx.persister.persist_internal_offsets(ctx.session_id, legs)
        # The legs are in the records: apply them to the book, with no await between the book and the set.
        for (intent, result), order_id in zip(legs, order_ids, strict=True):
            _apply_uncovered_part(ctx, internal_offset_fill_id(order_id), order_id, intent, result)


async def _record_external_close(ctx: CloseOutContext, position: Position, quantity: float) -> ExternalClose:
    """Record a position part the broker does not hold as closed at its mark, sending nothing to the broker."""
    intent, result, direction = _uncovered_part_order(ctx, position, quantity)
    price = position.current_price
    closed_at = result.timestamp or ctx.clock()
    order_id = await ctx.persister.persist_order(intent, result, ctx.session_id)
    await ctx.persister.persist_external_close(order_id, quantity, price, closed_at)
    # A refresh applies this fill when the line above recorded it and failed.
    _apply_uncovered_part(ctx, external_close_fill_id(order_id), order_id, intent, result)
    return ExternalClose(symbol=position.symbol, direction=direction, quantity=quantity, price=price, order_id=order_id)


# --- paper ---


async def _close_out_paper(ctx: CloseOutContext) -> None:
    adapter = ctx.order_adapter
    if not isinstance(adapter, PaperOrderAdapter):
        raise TypeError("a paper close-out requires a PaperOrderAdapter")
    costs = adapter.fill_sim_config
    for position in list(ctx.positions()):
        direction = _closing_direction(position)
        mark = position.current_price
        closed_at = ctx.clock()
        bar = OHLCVBar(
            symbol=position.symbol,
            timestamp=closed_at,
            open=mark,
            high=mark,
            low=mark,
            close=mark,
            volume=0.0,
            interval=ctx.interval,
        )
        intent = _closing_intent(ctx, position, direction, position.size)
        result = await adapter.submit_order_on_bar(
            position.symbol, direction, position.size, bar, client_order_id=ctx.next_client_order_id()
        )
        if result.status.upper() != "FILLED" or result.fill_price is None:
            raise _refusal(ctx, position.symbol, "the paper closing order was not filled")
        order_id = await ctx.persister.persist_order(intent, result, ctx.session_id)
        persisted = replace(result, order_id=str(order_id))
        await ctx.persister.persist_paper_fill(order_id, persisted, intent, bar, slippage_bps=costs.slippage_bps)
        ctx.book().process_fill(
            FillResult(
                fill_price=result.fill_price,
                quantity=result.filled_quantity if result.filled_quantity > 0.0 else result.quantity,
                direction=result.direction,
                commission=result.commission,
                spread_cost_bps=costs.spread_bps,
                slippage_cost_bps=costs.slippage_bps,
                timestamp=result.timestamp or closed_at,
                order_id=str(order_id),
            ),
            intent,
        )
    _ensure_flat(ctx)


# --- end state ---


def _ensure_no_working_orders(ctx: CloseOutContext) -> None:
    snapshot = ctx.book().snapshot(
        strategy_version=ctx.strategy_version, chain_id=ctx.chain_id, consume_intent_buffer=False
    )
    if snapshot.working_orders:
        raise _refusal(ctx, ctx.symbol, "the book still holds a working order")


def _ensure_flat(ctx: CloseOutContext) -> None:
    held = list(ctx.positions())
    if held:
        raise _refusal(ctx, held[0].symbol, "the book still holds a position")
    _ensure_no_working_orders(ctx)
