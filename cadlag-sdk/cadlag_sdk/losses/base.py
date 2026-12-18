# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Base class for Cadlag loss functions.

Loss functions are framework-agnostic: they receive NumPy arrays and return
a scalar float.  Concrete implementations live in ``cadlag-starter``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy.typing as npt


class BaseLoss(ABC):
    """Abstract base class for framework-agnostic loss functions.

    Concrete implementations must define :meth:`compute` and
    :meth:`get_name`.
    """

    @abstractmethod
    def compute(self, predictions: npt.NDArray[Any], targets: npt.NDArray[Any]) -> float:
        """Compute the scalar loss value.

        Args:
            predictions: Model output array, shape ``(n_samples, output_dims)``.
            targets: Ground-truth array, shape ``(n_samples, ...)``.

        Returns:
            Scalar loss value.
        """

    @abstractmethod
    def get_name(self) -> str:
        """Return the human-readable name of this loss function."""
