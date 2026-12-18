# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Pipeline route SDK client."""

from __future__ import annotations

import warnings
from typing import Any

from cadlag_sdk.client._parameter_files import with_selected_params
from cadlag_sdk.client.models.pipeline import PipelineRunResponse
from cadlag_sdk.client.modules import _AsyncModuleClient, _params, _SyncModuleClient

_BASE = "/api/v1/pipeline"


class PipelineClient(_SyncModuleClient):
    """Client for the pipeline routes.

    A method that returns one run raises one ``UserWarning`` per entry of the run's ``warnings``,
    on each call. ``list_runs()`` raises none.
    """

    def start_training(self, **payload: Any) -> PipelineRunResponse:
        """Start a training run.

        The keyword arguments are the training request. ``label`` is required: a mapping with
        ``name``, ``builder`` and ``params``. ``label_check_rows`` sets the look-ahead check rows per
        partition (at least 2). ``class_mapping`` maps each class index to its name and is required
        for a class label. A training setting that ``hyperparameters`` leaves out (``epochs``,
        ``batch_size``, ``learning_rate``, ``window_size``, ``device`` or ``feature_list``) is filled
        from the platform defaults, and so is ``label_check_rows``. The run reports each default it
        filled, and a ``UserWarning`` is raised for each report. ``selected_params`` takes a mapping, ``None``,
        or the path of a JSON file whose object is sent.
        """
        return _warn_run(
            self._model("POST", f"{_BASE}/training", PipelineRunResponse, json=with_selected_params(payload))
        )

    def start_validation(self, **payload: Any) -> PipelineRunResponse:
        """Start a validation run.

        The keyword arguments are the validation request. ``selected_params`` takes a mapping, ``None``,
        or the path of a JSON file whose object is sent.
        """
        return _warn_run(
            self._model("POST", f"{_BASE}/validation", PipelineRunResponse, json=with_selected_params(payload))
        )

    def list_runs(
        self, status: str | None = None, pipeline_type: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[PipelineRunResponse]:
        return self._model_list(
            "GET",
            f"{_BASE}/runs",
            PipelineRunResponse,
            params=_params(status=status, pipeline_type=pipeline_type, limit=limit, offset=offset),
        )

    def get_run(self, run_id: str) -> PipelineRunResponse:
        return _warn_run(self._model("GET", f"{_BASE}/runs/{run_id}", PipelineRunResponse))

    def cancel_run(self, run_id: str) -> PipelineRunResponse:
        return _warn_run(self._model("POST", f"{_BASE}/runs/{run_id}/cancel", PipelineRunResponse))

    def materialize_predictions(self, **payload: Any) -> PipelineRunResponse:
        return _warn_run(self._model("POST", f"{_BASE}/predictions/materialize", PipelineRunResponse, json=payload))


class AsyncPipelineClient(_AsyncModuleClient):
    """Async client for the pipeline routes; its warning rule is that of ``PipelineClient``."""

    async def start_training(self, **payload: Any) -> PipelineRunResponse:
        """Start a training run; see ``PipelineClient.start_training``."""
        return _warn_run(
            await self._model("POST", f"{_BASE}/training", PipelineRunResponse, json=with_selected_params(payload))
        )

    async def start_validation(self, **payload: Any) -> PipelineRunResponse:
        """Start a validation run; see ``PipelineClient.start_validation``."""
        return _warn_run(
            await self._model("POST", f"{_BASE}/validation", PipelineRunResponse, json=with_selected_params(payload))
        )

    async def list_runs(
        self, status: str | None = None, pipeline_type: str | None = None, limit: int = 100, offset: int = 0
    ) -> list[PipelineRunResponse]:
        return await self._model_list(
            "GET",
            f"{_BASE}/runs",
            PipelineRunResponse,
            params=_params(status=status, pipeline_type=pipeline_type, limit=limit, offset=offset),
        )

    async def get_run(self, run_id: str) -> PipelineRunResponse:
        return _warn_run(await self._model("GET", f"{_BASE}/runs/{run_id}", PipelineRunResponse))

    async def cancel_run(self, run_id: str) -> PipelineRunResponse:
        return _warn_run(await self._model("POST", f"{_BASE}/runs/{run_id}/cancel", PipelineRunResponse))

    async def materialize_predictions(self, **payload: Any) -> PipelineRunResponse:
        return _warn_run(
            await self._model("POST", f"{_BASE}/predictions/materialize", PipelineRunResponse, json=payload)
        )


def _warn_run(response: PipelineRunResponse) -> PipelineRunResponse:
    for message in response.warnings:
        warnings.warn(message, UserWarning, stacklevel=3)
    return response


__all__ = ["AsyncPipelineClient", "PipelineClient"]
