# Copyright (c) 2026 Cadlag. Licensed under BSL 1.1.


"""
Cadlag CE — Version Binding Validation

Enforcement modes:
  promotion_grade=False: optional bindings, schema mismatch → warning
    promotion_grade=True:  all 5 ML IDs mandatory, schema mismatch → hard error
        rule-based strict: strategy + feature-set + risk IDs mandatory; no ML model IDs
"""

from __future__ import annotations

from typing import Any

import structlog

from cadlag_ce.core.domain import DataSourceType, SchemaValidationResult, VersionBindings

log = structlog.get_logger()

__all__ = [
    "BindingLevel",
    "BindingMismatchError",
    "SourceTypeIncompatibleError",
    "VersionBindingValidator",
    "check_output_schema_compatibility",
    "check_provider_mismatch",
    "check_schema_compatibility",
    "validate_bindings",
    "validate_rule_bindings",
    "validate_source_type_compatibility",
]


# ---------------------------------------------------------------------------
# Enum for binding enforcement levels
# ---------------------------------------------------------------------------


class BindingLevel:
    """Binding enforcement level constants."""

    RESEARCH = "research"
    PROMOTION_PARITY = "promotion_parity"
    PROMOTION = "promotion"
    LIVE = "live"


# ---------------------------------------------------------------------------
# Exception
# ---------------------------------------------------------------------------


class BindingMismatchError(Exception):
    """Raised when a required binding is missing or schema is incompatible.

    Only raised when promotion_grade=True (strict enforcement).
    """

    def __init__(self, message: str, missing_ids: list[str] | None = None) -> None:
        self.missing_ids = missing_ids or []
        super().__init__(message)


class SourceTypeIncompatibleError(Exception):
    """Raised when the gateway cannot satisfy required data source types.

    Blocks deployment when the union of model and strategy source-type
    requirements is not a subset of gateway.supported_source_types.
    """

    def __init__(
        self,
        message: str,
        required: frozenset[DataSourceType],
        supported: frozenset[DataSourceType],
    ) -> None:
        self.required = required
        self.supported = supported
        self.unsatisfied = required - supported
        super().__init__(message)


# ---------------------------------------------------------------------------
# Standalone functions (thin wrappers used by tests and ExecutionRouter)
# ---------------------------------------------------------------------------


def validate_bindings(
    bindings: VersionBindings,
    promotion_grade: bool = False,
) -> None:
    """Validate that binding IDs satisfy the enforcement mode.

    promotion_grade=False (research): logs warning if missing IDs, no raise.
    promotion_grade=True (promotion): raises BindingMismatchError if any of
      the 5 required IDs are absent.
    """
    VersionBindingValidator().validate_bindings(bindings, promotion_grade)


def validate_rule_bindings(bindings: VersionBindings) -> None:
    """Validate strict rule-based strategy bindings.

    Rule-based strategies do not bind ML model IDs; feature-set lineage
    supplies the Feature Registry-resolved rule feature context. Callers use
    this path when ExecutionConfig.use_ml is false.
    """
    VersionBindingValidator().validate_rule_bindings(bindings)


def check_schema_compatibility(
    model_input_features: list[str],
    feature_set_columns: list[str],
) -> SchemaValidationResult:
    """Check that all model input features are present in the feature set columns.

    The model feature list must be a subset: model ⊆ feature_set.
    Extra feature set columns are permitted.
    """
    return VersionBindingValidator().check_schema_compatibility(model_input_features, feature_set_columns)


def check_output_schema_compatibility(
    model_output_schema: dict[str, Any] | None,
    strategy_expected_output_schema: dict[str, Any] | None,
) -> SchemaValidationResult:
    """Check model output shape against the strategy expected-output schema.

    A missing strategy expectation means no output-schema validation is required.
    When present, the strategy's ``expected_dims`` must match the model
    signature's ``output_dims`` exactly.
    """
    return VersionBindingValidator().check_output_schema_compatibility(
        model_output_schema,
        strategy_expected_output_schema,
    )


def validate_source_type_compatibility(
    model_source_types: frozenset[DataSourceType],
    strategy_source_types: frozenset[DataSourceType],
    gateway_source_types: frozenset[DataSourceType],
) -> None:
    """Validate that the gateway can satisfy all required data source types.

    Merges model and strategy source-type requirements (independent union),
    then checks that the merged set is a subset of gateway capabilities.
    Raises SourceTypeIncompatibleError when unsatisfied types exist.

    Args:
        model_source_types: Source types derived from the model's
            training_dataset_version_ids → dataset_versions.dataset_type.
        strategy_source_types: Source types from strategy.data_source_requirements.
        gateway_source_types: The gateway's supported_source_types frozenset.
    """
    required = model_source_types | strategy_source_types
    if not required <= gateway_source_types:
        unsatisfied = required - gateway_source_types
        raise SourceTypeIncompatibleError(
            f"Gateway cannot satisfy required source types. "
            f"Required: {sorted(required)}, "
            f"Supported: {sorted(gateway_source_types)}, "
            f"Unsatisfied: {sorted(unsatisfied)}",
            required=required,
            supported=gateway_source_types,
        )


def check_provider_mismatch(
    validation_providers: set[str],
    deployment_provider_type: str,
) -> bool:
    """Check for historical-vs-live provider mismatch.

    Returns True when the deployment provider type is NOT in the set of
    providers used during validation (informational — not a blocker).
    When True, the caller should emit an audit event.

    Args:
        validation_providers: Provider types from
            dataset_versions.source_providers (e.g., {"ibkr"}).
        deployment_provider_type: The broker type of the deployment gateway
            (resolved via gateway_registry.get_provider_type(broker_id), e.g., "mt5").
    """
    return deployment_provider_type not in validation_providers


# ---------------------------------------------------------------------------
# VersionBindingValidator — implements VersionBinding Protocol
# ---------------------------------------------------------------------------



class VersionBindingValidator:
    """Validates artifact version bindings and schema compatibility."""

    CAPABILITY_KEY: str = "version_binding"

    def validate_bindings(
        self,
        bindings: VersionBindings,
        promotion_grade: bool = False,
    ) -> None:
        """Validate that required binding IDs are present.

        Raises BindingMismatchError in strict (promotion_grade=True) mode.
        Logs a warning in research mode.
        """
        missing: list[str] = []

        if bindings.strategy_version_id is None:
            missing.append("strategy_version_id")
        if len(bindings.model_version_ids) == 0:
            missing.append("model_version_ids")

        if promotion_grade:
            if bindings.dataset_version_id is None:
                missing.append("dataset_version_id")
            if bindings.feature_set_version_id is None:
                missing.append("feature_set_version_id")
            if bindings.risk_profile_id is None:
                missing.append("risk_profile_id")

        if missing:
            if promotion_grade:
                raise BindingMismatchError(
                    f"Promotion-grade bindings incomplete — missing: {missing}",
                    missing_ids=missing,
                )
            log.warning(
                "version_binding.incomplete",
                missing_ids=missing,
                promotion_grade=promotion_grade,
            )

    def validate_rule_bindings(self, bindings: VersionBindings) -> None:
        """Validate strict bindings for rule-based promotion/live paths."""
        missing: list[str] = []

        if bindings.strategy_version_id is None:
            missing.append("strategy_version_id")
        if bindings.feature_set_version_id is None:
            missing.append("feature_set_version_id")
        if bindings.risk_profile_id is None:
            missing.append("risk_profile_id")

        if missing:
            raise BindingMismatchError(
                f"Rule-based promotion bindings incomplete — missing: {missing}",
                missing_ids=missing,
            )

    def check_schema_compatibility(
        self,
        model_input_features: list[str],
        feature_set_columns: list[str],
    ) -> SchemaValidationResult:
        """Check model_input_features ⊆ feature_set_columns.

        Extra feature set columns are permitted.
        Returns SchemaValidationResult; never raises.
        """
        feature_set = set(feature_set_columns)
        model_set = set(model_input_features)

        missing = sorted(model_set - feature_set)
        extra = sorted(feature_set - model_set)
        compatible = len(missing) == 0

        return SchemaValidationResult(
            compatible=compatible,
            missing_features=missing,
            extra_features=extra,
        )

    def check_output_schema_compatibility(
        self,
        model_output_schema: dict[str, Any] | None,
        strategy_expected_output_schema: dict[str, Any] | None,
    ) -> SchemaValidationResult:
        """Check model output schema against strategy expectations.

        Strategy versions may omit ``expected_output_schema``; that disables
        output-schema validation. Otherwise, ``ModelSignature.output_schema``
        must expose ``output_dims`` and the strategy schema must expose
        ``expected_dims`` with identical values.
        """
        if not strategy_expected_output_schema:
            return SchemaValidationResult(compatible=True, missing_features=[], extra_features=[])

        model_dims = (model_output_schema or {}).get("output_dims")
        expected_dims = strategy_expected_output_schema.get("expected_dims")
        compatible = model_dims is not None and expected_dims is not None and model_dims == expected_dims

        missing: list[str] = []
        extra: list[str] = []
        if not compatible:
            missing.append(f"output_schema.output_dims={model_dims!r}")
            extra.append(f"expected_output_schema.expected_dims={expected_dims!r}")

        return SchemaValidationResult(
            compatible=compatible,
            missing_features=missing,
            extra_features=extra,
        )
