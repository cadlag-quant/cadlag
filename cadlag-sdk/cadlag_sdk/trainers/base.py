# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Base class and data-transfer objects for Cadlag training scripts.

The abstract interface here matches the Protocol that the CE pipeline
loader uses at runtime, so concrete trainers written against
``BaseTrainer`` automatically satisfy ``TrainerInterface`` without
needing to import CE.
"""




from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------


@dataclass
class TrainingResult:
    """Captures key metrics from a completed training run."""

    epochs_completed: int
    final_train_loss: float
    final_val_loss: float
    best_epoch: int
    best_val_loss: float
    history: dict[str, list[float]]
    duration_seconds: float


@dataclass
class ArtifactManifest:
    """Describes the artifacts saved by :meth:`BaseTrainer.save`.

    ``output_dims`` gives the output tensor shape: ``[3]`` for a 3-class
    classifier, ``[1]`` for a regressor, or ``[M]`` for multi-output where
    ``M`` is the number of label columns.
    """

    filename: str
    framework: str
    output_dims: list[int]
    feature_names: list[str]
    config_json: dict[str, Any]
    extra_files: list[str] | None = field(default=None)


# ---------------------------------------------------------------------------
# Abstract base class
# ---------------------------------------------------------------------------


class BaseTrainer(ABC):
    """Abstract base class for Cadlag pipeline-managed training scripts.

    Concrete trainers must implement all five abstract methods.  The
    execution order enforced by the CE pipeline is::

        configure(config) → build_model() → fit(train, val) → save(dir)

    :meth:`load` is called when resuming training or loading weights for
    evaluation.
    """

    @abstractmethod
    def configure(self, config: dict[str, Any]) -> None:
        """Receive and store training configuration.

        Args:
            config: Dict containing ``"epochs"``, ``"batch_size"``,
                ``"learning_rate"``, ``"feature_columns"``, ``"label_columns"``
                (always a list, in label schema order), ``"label_schema"``,
                ``"window_size"``, ``"output_dims"``, and ``"device"`` keys.
                ``"checkpoint_dir"`` is not a key the platform sets; it is a training
                hyperparameter, in ``config`` unchanged only when the training request's
                hyperparameters carry it.
        """

    @abstractmethod
    def build_model(self) -> None:
        """Construct the model architecture.

        Called once after :meth:`configure` and before :meth:`fit`.
        """

    @abstractmethod
    def fit(
        self,
        train_data: Any,
        val_data: Any,
        callbacks: list[Any] | None = None,
    ) -> TrainingResult:
        """Train the model and return a result summary.

        ``train_data`` and ``val_data`` are the training split's joined
        features-and-labels frame, cut in two by time. Both carry the columns
        named by ``label_columns``. ``train_data`` is the part up to the cut;
        the labels of its last ``horizon`` rows (``label_schema["horizon"]``)
        are null, because they read bars after the cut. ``val_data`` is the
        slice from the end of the training split, passed every epoch. It is
        never the validation split that the platform judges the model on,
        which no trainer receives.

        A trainer takes its targets from sample rows only. A row whose label
        columns are null is context only and is never a training target.
        Targets follow the sample-window rule, and
        :func:`cadlag_sdk.labels.sample_window_ends` returns the row positions
        that rule allows.

        Args:
            train_data: Joined features-and-labels frame of the training split
                up to the cut, the labels of its last ``horizon`` rows null.
            val_data: Joined features-and-labels slice from the end of the
                training split; never the validation split.
            callbacks: Optional list of framework-specific callbacks.

        Returns:
            :class:`TrainingResult` populated with loss metrics and history.
        """

    @abstractmethod
    def save(self, artifact_dir: str) -> ArtifactManifest:
        """Persist model weights and ``config.json`` to *artifact_dir*.

        Args:
            artifact_dir: Directory path (created if absent).

        Returns:
            :class:`ArtifactManifest` describing saved files.
        """

    @abstractmethod
    def load(self, artifact_dir: str) -> None:
        """Load a previously saved model from *artifact_dir*.

        Args:
            artifact_dir: Directory produced by :meth:`save`.
        """

    # ------------------------------------------------------------------
    # Convenience methods (non-abstract — may override)
    # ------------------------------------------------------------------

    def evaluate(self, data: Any, **kwargs: Any) -> dict[str, float]:
        """Evaluate the loaded model on *data*.

        Override to return framework-specific metrics.

        Args:
            data: Evaluation dataset.
            **kwargs: Framework-specific keyword arguments.

        Returns:
            Dict of metric names to scalar values.
        """
        return {}

    def load_checkpoint(self, checkpoint_path: str) -> None:
        """Resume from a mid-training checkpoint.

        Override to implement checkpoint recovery.  Default delegates to
        :meth:`load`.

        Args:
            checkpoint_path: Path to the checkpoint directory or file.
        """
        self.load(checkpoint_path)
