# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Base class for Cadlag ML model inference.

Concrete model classes (in ``cadlag-starter`` or user code) extend
``BaseModel`` and implement the four abstract methods.  Training is
handled separately by ``BaseTrainer``.

Note on naming: this ``BaseModel`` is the Cadlag SDK model base class.
Where both are needed in the same file use::

    from pydantic import BaseModel as PydanticBaseModel
    from cadlag_sdk.models.base import BaseModel
"""




from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pathlib

    import numpy.typing as npt


class BaseModel(ABC):
    """Abstract base class for Cadlag inference models.

    Concrete subclasses must implement :meth:`load`, :meth:`predict`,
    :meth:`predict_batch`, and :meth:`get_model_info`.
    """

    @abstractmethod
    def load(self, path: str | pathlib.Path) -> None:
        """Load model weights and configuration from *path*.

        Args:
            path: Directory or file path produced by :meth:`~BaseTrainer.save`.
        """

    @abstractmethod
    def predict(self, data: Any) -> npt.NDArray[Any]:
        """Run inference on *data* and return predictions.

        Args:
            data: Input data in a format accepted by the concrete implementation
                (``pl.DataFrame``, ``np.ndarray``, etc.).

        Returns:
            Prediction array with shape ``(n_samples, output_dims)``.
        """

    @abstractmethod
    def predict_batch(self, data: Any, batch_size: int = 32) -> npt.NDArray[Any]:
        """Run batched inference on *data*.

        Args:
            data: Input data.  Must be indexable and support ``len()``.
            batch_size: Number of samples per inference call.

        Returns:
            Concatenated prediction array with shape ``(n_samples, output_dims)``.
        """

    @abstractmethod
    def get_model_info(self) -> dict[str, Any]:
        """Return metadata about this model instance.

        Returns:
            Dict containing at least ``"framework"``, ``"feature_names"``,
            and ``"output_dims"`` keys.
        """
