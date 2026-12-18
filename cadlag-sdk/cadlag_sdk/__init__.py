# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Cadlag SDK — public surface re-exports."""

from importlib.metadata import PackageNotFoundError, version

from cadlag_sdk.client.client import AsyncCadlagClient, CadlagClient
from cadlag_sdk.features import BaseFeatureBuilder, FeatureConfig
from cadlag_sdk.labels import BaseLabelBuilder, LabelSpec, compose_labels
from cadlag_sdk.losses.base import BaseLoss
from cadlag_sdk.models.base import BaseModel
from cadlag_sdk.strategies.base import BaseStrategy, OrderIntent
from cadlag_sdk.trainers.base import BaseTrainer

try:
    __version__ = version("cadlag-sdk")
except PackageNotFoundError:
    __version__ = "0+unknown"

__all__ = [
    "AsyncCadlagClient",
    "BaseFeatureBuilder",
    "BaseLabelBuilder",
    "BaseLoss",
    "BaseModel",
    "BaseStrategy",
    "BaseTrainer",
    "CadlagClient",
    "FeatureConfig",
    "LabelSpec",
    "OrderIntent",
    "__version__",
    "compose_labels",
]
