# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.


"""The broker account that a recovery verified, and the check that every broker answer the recovery uses is that account's."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeVar, cast

from cadlag_ce.core.broker_types import AccountDeclaration, account_id_of, declaration_refusal

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping
    from datetime import datetime

    from cadlag_ce.core.broker_types import BrokerDeal, BrokerOrder, BrokerPosition
    from cadlag_ce.core.protocols import OrderGateway

__all__ = ["RecoveryAccount", "RecoveryAccountError"]

_T = TypeVar("_T")


class RecoveryAccountError(Exception):
    """The broker left the account that a recovery verified, or its account could not be read again.

    It ends the recovery. It is no ``BrokerError``, ``TimeoutError`` or ``OSError``, which an ask about an order takes for
    a broker that cannot be asked: those are tried again, or leave the order unresolved.
    """


@dataclass(frozen=True)
class RecoveryAccount:
    """The account that a recovery read first and compared with the declared one and with each session's.

    ``record`` is that account as the sessions record it, and ``declaration`` the one that the broker's configuration
    declares.
    """

    record: Mapping[str, str]
    declaration: AccountDeclaration

    async def check(self, gateway: OrderGateway) -> None:
        """Read the broker's account and raise ``RecoveryAccountError`` unless it is still the verified one.

        Each declared key that is set is compared first, and then the account ID, exactly, also when no key is set.
        """
        try:
            account = await gateway.get_account()
            refusal = declaration_refusal(account, self.declaration)
            account_id = account_id_of(account) if refusal is None else None
        except Exception as exc:
            raise RecoveryAccountError(
                f"the broker's account could not be read again during the recovery: {str(exc) or type(exc).__name__}"
            ) from exc
        if refusal is not None:
            raise RecoveryAccountError(f"the broker changed account during the recovery: {refusal}")
        verified = self.record["broker_account_id"]
        if account_id != verified:
            raise RecoveryAccountError(
                f"the broker changed account during the recovery: it verified broker account {verified!r}, "
                f"and the broker is now on account {account_id!r}"
            )

    def reads(self, gateway: OrderGateway) -> OrderGateway:
        """Return the gateway's reads of orders, deals and positions, each checked before and right after it.

        It has no other method of a gateway: a recovery sends and cancels nothing.
        """
        return cast("OrderGateway", _CheckedReads(gateway, self))


class _CheckedReads:
    """Lets an answer of the broker through only when the account is the verified one before and after the read."""

    def __init__(self, gateway: OrderGateway, account: RecoveryAccount) -> None:
        self._gateway = gateway
        self._account = account

    async def _checked(self, read: Callable[[], Awaitable[_T]]) -> _T:
        await self._account.check(self._gateway)
        try:
            answer = await read()
        except Exception:
            # A failure says something about the recovery's orders only when the verified account's broker failed.
            await self._account.check(self._gateway)
            raise
        await self._account.check(self._gateway)
        return answer

    async def resolve_order(self, client_order_id: str, since: datetime) -> BrokerOrder | None:
        return await self._checked(lambda: self._gateway.resolve_order(client_order_id, since))

    async def get_deals(
        self, from_date: datetime | None = None, broker_order_ids: set[str] | None = None
    ) -> list[BrokerDeal]:
        return await self._checked(
            lambda: self._gateway.get_deals(from_date=from_date, broker_order_ids=broker_order_ids)
        )

    async def get_open_orders(self) -> list[BrokerOrder]:
        return await self._checked(self._gateway.get_open_orders)

    async def get_positions(self) -> list[BrokerPosition]:
        return await self._checked(self._gateway.get_positions)
