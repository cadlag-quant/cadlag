# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Deployment route SDK client."""

from __future__ import annotations

import warnings
from typing import Any

from cadlag_sdk.client.models.deployments import DeploymentResponse
from cadlag_sdk.client.modules import _AsyncModuleClient, _params, _SyncModuleClient

_BASE = "/api/v1/deployments"


class DeploymentsClient(_SyncModuleClient):
    """Client for the deployment routes.

    ``create()`` and ``add_chain()`` raise one ``UserWarning`` per entry of each chain's ``warnings``,
    worded ``chain <chain_id>: <message>``. ``get()``, ``list()``, ``remove_chain()`` and ``stop()``
    raise none.

    ``stop()`` and ``remove_chain()`` close out each session they end, which can wait up to 10 seconds
    per session for the broker, so each takes a ``read_timeout`` (seconds) that replaces the configured
    read timeout for that call.
    """

    def create(self, **payload: Any) -> DeploymentResponse:
        """Create a deployment; a ``UserWarning`` reports each chain warning the platform returns.

        The keyword arguments are the deployment request. ``params_revision`` goes on the shorthand
        and in each item of ``chains``: it names the revision of the strategy version's parameters
        the chain starts on, and a start whose parameters differ from the validated run must name
        the current one. ``ValidationError`` (422) reports a start that must name a revision and
        ``ConflictError`` (409) a revision that is not current.
        """
        return _warn(self._model("POST", f"{_BASE}/", DeploymentResponse, json=payload))

    def list(
        self, status: str | None = None, mode: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[DeploymentResponse]:
        return self._model_list(
            "GET", f"{_BASE}/", DeploymentResponse, params=_params(status=status, mode=mode, limit=limit, offset=offset)
        )

    def get(self, deployment_id: str) -> DeploymentResponse:
        return self._model("GET", f"{_BASE}/{deployment_id}", DeploymentResponse)

    def add_chain(self, deployment_id: str, **payload: Any) -> DeploymentResponse:
        """Add a chain; a ``UserWarning`` reports each chain warning the platform returns.

        ``params_revision`` names the revision of the strategy version's parameters the chain starts
        on, as in ``create()``.
        """
        return _warn(self._model("POST", f"{_BASE}/{deployment_id}/chains", DeploymentResponse, json=payload))

    def remove_chain(self, deployment_id: str, chain_id: str, read_timeout: float | None = None) -> DeploymentResponse:
        """Remove a chain, closing out its session first.

        ``ConflictError`` (409) is raised when the close-out is refused (a cancel the broker refuses, a
        rejected closing order, a closing order unfilled after the wait, a broker error, or a shortfall at
        the broker on a symbol that another session of the deployment trades): the chain stays configured
        and its session paused. A retry clears the first refusals once the broker answers, and the
        shortfall once the other session's fills are recorded; stopping the whole deployment completes it
        too. A repeat of a removal that completed returns the deployment and closes nothing.
        """
        return self._model(
            "DELETE",
            f"{_BASE}/{deployment_id}/chains/{chain_id}",
            DeploymentResponse,
            **_read_timeout_kwargs(read_timeout),
        )

    def stop(self, deployment_id: str, read_timeout: float | None = None) -> DeploymentResponse:
        """Stop the deployment, closing out each of its sessions first.

        ``ConflictError`` (409) is raised when the close-out is refused: every session stays paused and the
        deployment stays running, and a retry clears it once the broker answers (while a market is closed,
        pause and retry when it opens). A ``TimeoutError`` leaves the outcome unknown: the call is a POST
        and is not retried, so read the deployment again before repeating it.
        """
        return self._model(
            "POST", f"{_BASE}/{deployment_id}/stop", DeploymentResponse, **_read_timeout_kwargs(read_timeout)
        )


class AsyncDeploymentsClient(_AsyncModuleClient):
    """Async client for the deployment routes; its warning rule is that of ``DeploymentsClient``."""

    async def create(self, **payload: Any) -> DeploymentResponse:
        """Create a deployment; see ``DeploymentsClient.create``."""
        return _warn(await self._model("POST", f"{_BASE}/", DeploymentResponse, json=payload))

    async def list(
        self, status: str | None = None, mode: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[DeploymentResponse]:
        return await self._model_list(
            "GET", f"{_BASE}/", DeploymentResponse, params=_params(status=status, mode=mode, limit=limit, offset=offset)
        )

    async def get(self, deployment_id: str) -> DeploymentResponse:
        return await self._model("GET", f"{_BASE}/{deployment_id}", DeploymentResponse)

    async def add_chain(self, deployment_id: str, **payload: Any) -> DeploymentResponse:
        """Add a chain; see ``DeploymentsClient.add_chain``."""
        return _warn(await self._model("POST", f"{_BASE}/{deployment_id}/chains", DeploymentResponse, json=payload))

    async def remove_chain(
        self, deployment_id: str, chain_id: str, read_timeout: float | None = None
    ) -> DeploymentResponse:
        """Remove a chain, closing out its session first; see ``DeploymentsClient.remove_chain``."""
        return await self._model(
            "DELETE",
            f"{_BASE}/{deployment_id}/chains/{chain_id}",
            DeploymentResponse,
            **_read_timeout_kwargs(read_timeout),
        )

    async def stop(self, deployment_id: str, read_timeout: float | None = None) -> DeploymentResponse:
        """Stop the deployment, closing out each of its sessions first; see ``DeploymentsClient.stop``."""
        return await self._model(
            "POST", f"{_BASE}/{deployment_id}/stop", DeploymentResponse, **_read_timeout_kwargs(read_timeout)
        )


def _read_timeout_kwargs(read_timeout: float | None) -> dict[str, Any]:
    return {} if read_timeout is None else {"read_timeout": read_timeout}


def _warn(response: DeploymentResponse) -> DeploymentResponse:
    for chain in response.chains:
        for message in chain.warnings:
            warnings.warn(f"chain {chain.chain_id}: {message}", UserWarning, stacklevel=3)
    return response


__all__ = ["AsyncDeploymentsClient", "DeploymentsClient"]
