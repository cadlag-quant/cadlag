# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""Research command that walks a record to every record it rests on."""




from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

from cadlag_sdk._agent_frame import AgentCommand, UsageError, to_data
from cadlag_sdk._agent_reads import GET_KINDS, check_kind, record_id

if TYPE_CHECKING:
    import argparse
    from collections.abc import Callable

    from cadlag_sdk.client import CadlagClient
    from cadlag_sdk.client.models import ValidationReportResponse

START_KINDS = ("validation-report", "backtest-result", "pipeline-run", "strategy", "model")

# The report list has no offset, so this is the most reports a strategy version or a model shows, newest first.
REPORT_LIMIT = 1000


@dataclass(frozen=True)
class Link:
    """One way a record leads to others.

    Attributes:
        path: Where the record holds the IDs, as dotted keys; for a link with its own read, the link's name.
        kind: The kind of record it leads to.
        read: Reads the linked records by the first record's ID, for a link the record itself does not hold.
            Returns each with its ID.
        not_followed: Paths left out for a record reached through this link.
    """

    path: str
    kind: str
    read: Callable[[CadlagClient, str], list[tuple[str, object]]] | None = None
    not_followed: tuple[str, ...] = ()


def _reports(client: CadlagClient, **filters: object) -> list[tuple[str, object]]:
    answer = GET_KINDS["validation-report"].read_records(client, {**filters, "limit": REPORT_LIMIT})
    return [(report.id, report) for report in cast("list[ValidationReportResponse]", answer)]


def _strategy_reports(client: CadlagClient, strategy_id: str) -> list[tuple[str, object]]:
    return _reports(client, strategy_version_id=strategy_id)


def _predictive_reports(client: CadlagClient, model_id: str) -> list[tuple[str, object]]:
    return _reports(client, report_type="PREDICTIVE", model_version_id=model_id)


def _promotion_status(client: CadlagClient, strategy_id: str) -> list[tuple[str, object]]:
    return [(strategy_id, client.validation.get_promotion_eligibility(strategy_id))]



LINKS: dict[str, tuple[Link, ...]] = {
    "strategy": (
        Link("validated_bindings_id", "backtest-result"),
        Link("risk_profile_id", "risk-profile"),
        Link("validation_reports", "validation-report", _strategy_reports),
        Link("promotion_status", "promotion-status", _promotion_status),
    ),
    "backtest-result": (
        Link("bindings.strategy_version_id", "strategy"),
        Link("bindings.model_version_ids", "model"),
        Link("bindings.dataset_version_id", "dataset-version"),
        Link("bindings.val_dataset_version_id", "dataset-version"),
        Link("bindings.feature_set_version_id", "feature-set-version"),
        Link("bindings.val_feature_set_version_id", "feature-set-version"),
        Link("bindings.risk_profile_id", "risk-profile"),
    ),
    "validation-report": (
        Link("strategy_version_id", "strategy"),
        Link("model_version_id", "model"),
        Link("backtest_run_id", "backtest-result"),
        Link("dataset_version_id", "dataset-version"),
        Link("feature_set_version_id", "feature-set-version"),
        Link("label_set_version_id", "label-set-version"),
    ),
    "pipeline-run": (
        Link("feature_set_version_id", "feature-set-version"),
        Link("result.output.model_version_id", "model"),
        Link("result.output.dataset_version_id", "dataset-version"),
        Link("result.output.feature_set_version_id", "feature-set-version"),
        Link("result.output.val_feature_set_version_id", "feature-set-version"),
        Link("result.output.label_set_version_id", "label-set-version"),
        Link("result.output.val_label_set_version_id", "label-set-version"),
        Link("result.output.chained_validation_run_id", "pipeline-run"),
    ),
    "model": (
        Link("config_json.training_dataset_version_ids", "dataset-version"),
        Link("config_json.training_feature_set_version_ids", "feature-set-version"),
        Link("config_json.training_label_set_version_ids", "label-set-version"),
        # A report can be filed under another strategy that used the model, which is no part of this record's lineage.
        Link("predictive_reports", "validation-report", _predictive_reports, not_followed=("strategy_version_id",)),
    ),
    "feature-set-version": (Link("dataset_version_id", "dataset-version"),),
    "label-set-version": (Link("feature_set_version_id", "feature-set-version"),),
}

# Only the kinds a walk starts from or a link leads to, so it holds no reader of a deployment or session.
_WALKED_KINDS = {*START_KINDS, *(link.kind for links in LINKS.values() for link in links)}
_READERS = {kind: GET_KINDS[kind].read_record for kind in _WALKED_KINDS}


def _linked_ids(record: object, path: str) -> list[str]:
    """Return the record IDs a record holds at a dotted path, one or a list; any other value is left out."""
    value = record
    for key in path.split("."):
        value = value.get(key) if isinstance(value, dict) else None
    found: list[str] = []
    for item in value if isinstance(value, list) else [value]:
        if isinstance(item, str):
            try:
                found.append(record_id(item))
            except UsageError:
                continue
    return found


def walk(client: CadlagClient, kind: str, start_id: str) -> dict[str, object]:
    """Return the tree of records that ``start_id`` leads to, depth first.

    Each record is read at most once and shown in full once; where it is reached again, a node with ``repeat``
    true and no ``record`` stands for it.
    """
    seen: set[tuple[str, str]] = set()

    def node(
        kind: str, identifier: str, via: str | None, answer: object = None, not_followed: tuple[str, ...] = ()
    ) -> dict[str, object]:
        repeat = (kind, identifier) in seen
        # Marked before its links are followed: two records can name each other.
        seen.add((kind, identifier))
        record: object = None
        children: list[dict[str, object]] = []
        if not repeat:
            record = to_data(_READERS[kind](client, identifier) if answer is None else answer)
            for link in LINKS.get(kind, ()):
                if link.path in not_followed:
                    continue
                if link.read is None:
                    children += [node(link.kind, linked, link.path) for linked in _linked_ids(record, link.path)]
                else:
                    children += [
                        node(link.kind, linked, link.path, found, link.not_followed)
                        for linked, found in link.read(client, identifier)
                    ]
        return {"kind": kind, "id": identifier, "via": via, "repeat": repeat, "record": record, "children": children}

    return node(kind, start_id, None)


def lineage_call(client: CadlagClient, args: argparse.Namespace) -> object:
    """Walk the record a command names."""
    check_kind(args.kind, START_KINDS)
    if args.id is None:
        raise UsageError("lineage inspect needs an ID")
    return walk(client, args.kind, record_id(args.id))


def _add_lineage_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("kind", metavar="KIND", choices=START_KINDS, help=f"One of {', '.join(START_KINDS)}.")
    parser.add_argument("id", metavar="ID", help="The record to start from.")


LINEAGE_INSPECT = AgentCommand(
    words=("lineage", "inspect"),
    tool="lineage",
    summary="Walk a record to every record it rests on.",
    description=f"""\
Walk a record to every record it rests on, and show them as one tree.

It follows the IDs each record holds: strategy version, validated backtest run,
models, dataset, feature-set and label-set versions, and risk profile. A strategy
version also shows its validation reports and promotion status, and a model its
PREDICTIVE reports (the newest {REPORT_LIMIT} of each). Deployments and sessions are
never read.

Each node holds "kind", "id", "via" (the link that led to it), "record" and
"children". A record reached again is a node with "repeat" true and no record.""",
    add_arguments=_add_lineage_arguments,
    call=lineage_call,
)
