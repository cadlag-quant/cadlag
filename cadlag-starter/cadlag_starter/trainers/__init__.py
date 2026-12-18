# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Minimal public trainers for Cadlag Starter."""

from __future__ import annotations

from cadlag_starter.trainers.pytorch_basic import PyTorchBasicTrainer
from cadlag_starter.trainers.tensorflow_basic import TensorFlowBasicTrainer

__all__ = ["PyTorchBasicTrainer", "TensorFlowBasicTrainer"]
