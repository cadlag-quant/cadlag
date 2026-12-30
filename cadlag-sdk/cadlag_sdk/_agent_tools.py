# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""The MCP server's tools and its command: the tools' inputs, their texts and the call that runs a command as a tool."""





from __future__ import annotations

import argparse
import functools
import importlib
import math
import sys
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from cadlag_sdk._agent_commands import AGENT_COMMANDS
from cadlag_sdk._agent_frame import (
    EXIT_USAGE,
    AgentCommand,
    UsageError,
    add_frame_options,
    execute,
    failure_of,
    make_client,
)
from cadlag_sdk._agent_lineage import REPORT_LIMIT
from cadlag_sdk._agent_reads import GET_KINDS, _kind_help
from cadlag_sdk._agent_research import REGISTER_KINDS, _register_kind_help
from cadlag_sdk.client import ClientConfig

if TYPE_CHECKING:
    from collections.abc import Mapping

    from cadlag_sdk.client import CadlagClient

# ── the arguments of a tool ─────────────────────────────────────────────────

JsonType = Literal["string", "integer", "number", "boolean", "object", "string list", "integer list"]

# What only the command line has: a tool takes its body as an argument, uses the server's address and never waits.
COMMAND_LINE_ONLY = frozenset({"help", "url", "json", "file", "wait", "wait_timeout"})

# The arguments whose name says their unit; every other one has its command's name.
TOOL_NAMES = {"read_timeout": "read_timeout_seconds", "timeout": "timeout_seconds"}

# The type of each command argument, by its name in the parser. One with no entry fails its tool, so that no argument
# reaches a command unchecked.
ARGUMENT_TYPES: dict[str, JsonType] = {
    "kind": "string",
    "id": "string",
    "mode": "string",
    "strategy": "string",
    "status": "string",
    "run": "string",
    "reason": "string",
    "chain": "string",
    "builder": "string",
    "group_key": "string",
    "data": "string",
    "filter": "string list",
    "cut_points": "integer list",
    "revision": "integer",
    "check_rows": "integer",
    "read_timeout": "number",
    "timeout": "number",
    "tolerance": "number",
    "promotion_grade": "boolean",
}

_TYPE_NAMES: dict[JsonType, str] = {
    "string": "text",
    "integer": "a whole number",
    "number": "a number",
    "boolean": "true or false",
    "object": "a JSON object",
    "string list": "a list of texts",
    "integer list": "a list of whole numbers",
}

_DEFAULT_READ_TIMEOUT = f"{ClientConfig().read_timeout:g}"

# The arguments whose command-line help speaks of the command line.
_ARGUMENT_TEXTS = {
    "filter": "Narrow a list: one KEY=VALUE text for each filter, with the keys the tool's description lists.",
    "read_timeout": "How long each request of this call waits for the platform's answer, above 0 and at most "
    f"3600 seconds. Without it a request waits {_DEFAULT_READ_TIMEOUT} seconds.",
    "timeout": "Stop the check after this many seconds, above 0 and at most 3600.",
}


@dataclass(frozen=True)
class ToolArgument:
    """One argument of a tool.

    Attributes:
        name: Its name in the tool's input.
        dest: The command argument it sets.
        json_type: The JSON type its value must have.
        required: Whether a call must give it.
        description: What it is, for the agent.
        default: The value the command uses without it, or ``None`` when there is none to name.
        choices: The values it can take, or an empty tuple when they are not listed.
    """

    name: str
    dest: str
    json_type: JsonType
    required: bool
    description: str
    default: object = None
    choices: tuple[str, ...] = ()


def _command_actions(command: AgentCommand) -> list[argparse.Action]:
    """Return the arguments of a command as its own parser holds them, so a tool cannot drift from its command."""
    parser = argparse.ArgumentParser(add_help=False)
    command.add_arguments(parser)
    add_frame_options(parser, read_timeout=command.calls_platform, body=command.body)
    return parser._actions


def _body_text(command: AgentCommand) -> str:
    if not command.calls_platform:
        return f"A JSON object in the form of the SDK's {command.body}; the tool's description shows an example."
    if command.tool == "register":
        return "The JSON body of the kind's route, which the tool's description lists; the REST reference describes it."
    return f"The JSON body of {command.body}, as the platform's REST reference describes it."


def tool_arguments(command: AgentCommand) -> tuple[ToolArgument, ...]:
    """Return the arguments of a command's tool: the command's own, and one ``body`` when the command takes one.

    An argument with no JSON type in ``ARGUMENT_TYPES`` raises ``LookupError``.
    """
    arguments: list[ToolArgument] = []
    for action in _command_actions(command):
        dest = action.dest
        if dest in COMMAND_LINE_ONLY:
            continue
        if dest not in ARGUMENT_TYPES:
            raise LookupError(f"the argument {dest!r} of {command.name!r} has no JSON type")
        arguments.append(
            ToolArgument(
                name=TOOL_NAMES.get(dest, dest),
                dest=dest,
                json_type=ARGUMENT_TYPES[dest],
                required=action.required,
                description=_ARGUMENT_TEXTS.get(dest) or (action.help or "") % vars(action),
                default=None if action.default in ([], "") else action.default,
                choices=tuple(action.choices or ()),
            )
        )
    if command.body is not None:
        arguments.append(ToolArgument("body", "body", "object", True, _body_text(command)))
    return tuple(arguments)


def _property(argument: ToolArgument) -> dict[str, object]:
    item, is_list, _ = argument.json_type.partition(" list")
    schema: dict[str, object] = {"type": "array", "items": {"type": item}} if is_list else {"type": item}
    schema["description"] = argument.description
    if argument.choices:
        schema["enum"] = list(argument.choices)
    if argument.default is not None:
        schema["default"] = argument.default
    return schema


def input_schema(command: AgentCommand) -> dict[str, object]:
    """Return the JSON schema of a tool's input."""
    arguments = tool_arguments(command)
    return {
        "type": "object",
        "properties": {argument.name: _property(argument) for argument in arguments},
        "required": [argument.name for argument in arguments if argument.required],
        "additionalProperties": False,
    }


# ── the check of a call's arguments ─────────────────────────────────────────


class _WrongTypeError(Exception):
    """A value that does not have its argument's type; it says what the value is instead, never the value itself."""


def _described(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true or false"
    if isinstance(value, float) and not math.isfinite(value):
        return "a number that is not finite"
    if isinstance(value, (int, float)):
        return "a whole number" if value == int(value) else "a number with a fraction"
    return "text" if isinstance(value, str) else "a list" if isinstance(value, list) else "a JSON object"


def _items(value: object) -> list[object]:
    if not isinstance(value, list):
        raise _WrongTypeError(_described(value))
    return value


def _item(value: object, json_type: str) -> object:
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    if json_type == "integer" and is_number:
        # JSON does not tell 3.0 from 3, but the commands take a whole number only as an int.
        if isinstance(value, float) and value.is_integer():
            return int(value)
        fits = isinstance(value, int)
    elif json_type == "number":
        fits = is_number
    else:
        fits = isinstance(value, {"string": str, "boolean": bool, "object": dict}.get(json_type, ()))
    if not fits:
        raise _WrongTypeError(_described(value))
    return value


def _typed(value: object, json_type: JsonType) -> object:
    """Return a value as its command takes it, or raise ``_WrongTypeError``."""
    item_type, is_list, _ = json_type.partition(" list")
    if not is_list:
        return _item(value, item_type)
    typed: list[object] = []
    for item in _items(value):
        try:
            typed.append(_item(item, item_type))
        except _WrongTypeError as exc:
            raise _WrongTypeError(f"a list that holds {exc}") from None
    return typed


def tool_namespace(command: AgentCommand, arguments: Mapping[str, object]) -> argparse.Namespace:
    """Return a tool call's arguments as its command takes them.

    An argument the tool does not take, a required one left out and a value of the wrong type raise ``UsageError``.
    ``null`` stands for an argument that is not given. The command itself checks every value further.
    """
    taken = {argument.name: argument for argument in tool_arguments(command)}
    for name in arguments:
        if name not in taken:
            raise UsageError(f"this tool takes no argument {name!r}; its arguments: {', '.join(taken) or 'none'}")
    # The command line's own options are set too, at their defaults, since a command reads them.
    values = {action.dest: action.default for action in _command_actions(command)}
    for name, argument in taken.items():
        value = arguments.get(name)
        if value is None:
            if argument.required:
                raise UsageError(f"the argument {name!r} is required")
            continue
        try:
            values[argument.dest] = _typed(value, argument.json_type)
        except _WrongTypeError as exc:
            raise UsageError(f"the argument {name!r} takes {_TYPE_NAMES[argument.json_type]}, not {exc}") from None
    return argparse.Namespace(**values)


# ── a tool call ─────────────────────────────────────────────────────────────


def call_tool(client: CadlagClient, name: str, arguments: Mapping[str, object]) -> tuple[dict[str, object], bool]:
    """Run a tool and return its command's output document, and whether it is an error.

    A name that is no tool raises ``LookupError``; every other failure is a document.
    """
    command = next((command for command in AGENT_COMMANDS if command.tool == name), None)
    if command is None:
        raise LookupError(f"there is no tool {name!r}")
    try:
        document, _ = execute(command, tool_namespace(command, arguments), client)
    except UsageError as exc:
        error: dict[str, object] = {
            "type": UsageError.__name__,
            "status_code": None,
            "message": str(exc),
            "detail": None,
        }
    except Exception as exc:
        error, _ = failure_of(exc)
    else:
        return document, not document["ok"]
    return {"ok": False, "command": command.name, "error": error, "warnings": []}, True


# ── cadlag mcp ──────────────────────────────────────────────────────────────


MCP_DESCRIPTION = """\
Start an MCP server that offers the research commands as tools.

An agent's MCP client starts this command and talks to it over standard input
and output. The server opens no network port, and it offers no live tools.

It needs the optional mcp extra: pip install "cadlag-sdk[mcp]"."""


def serve_command(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    """Start the server for ``cadlag mcp`` and return its exit code."""
    try:
        client = make_client(args)
    except UsageError as exc:
        parser.error(str(exc))
    with client:
        try:
            server = importlib.import_module("cadlag_sdk._agent_mcp")
        except ImportError as exc:
            if (exc.name or "").partition(".")[0] != "mcp":
                raise
            print('cadlag mcp needs the optional mcp extra: pip install "cadlag-sdk[mcp]"', file=sys.stderr)
            return EXIT_USAGE
        code: int = server.serve(client)
    return code


def add_mcp_command(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add ``cadlag mcp`` to the root parser. It is not in the command table, so it is no tool."""
    parser = subparsers.add_parser(
        "mcp",
        help="Start an MCP server that offers these research commands to an agent.",
        description=MCP_DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    add_frame_options(parser, read_timeout=False, json=False)
    parser.set_defaults(_cadlag_handler=functools.partial(serve_command, parser))


# ── the texts ───────────────────────────────────────────────────────────────

INSTRUCTIONS = f"""\
These tools work with a Cadlag trading research platform: they read its records, add data and records, check \
builders, start training, validation and prediction runs, run backtests, and act on paper deployments and paper \
sessions. This server offers no live tools.

Results. Each result is one JSON object. On success it holds "ok": true, "command", "data" and "warnings". A call \
that is refused or fails is marked as an error and holds "ok": false and "error", with its "type", "status_code", \
"message" and "detail": read the message, and the detail when the platform answered with an error. The type \
UsageError means that an argument is wrong and no request was sent: correct it and call again.

Bodies. The "body" of a tool is the JSON body of the route its description names, sent as it is. The platform's REST \
reference, its /docs page, describes each route's body. A wrong or missing key comes back as the platform's error \
422, which names it.

Runs. No tool waits for a run. The tools train, validate and materialize_predictions return the run as it starts; \
read it with get, kind pipeline-run and the run's id, until its status is COMPLETED, FAILED or CANCELLED.

One call at a time. The server runs one call after another, so a long call holds the calls after it. Each request \
waits up to {_DEFAULT_READ_TIMEOUT} seconds for the platform's answer; pass read_timeout_seconds to a call that can \
take longer, such as a long backtest."""

_READ_THE_RUN = "The run is returned as it starts: read it with get, kind pipeline-run, until it ends."

TOOL_DESCRIPTIONS: dict[str, str] = {
    "health": """\
Show the platform's status and version.

"status" is healthy or degraded, and "dependencies" shows the state of each database. While the platform cannot reach \
its main database it answers with HTTP 503, which comes back as an error result.""",
    "get": f"""\
Read one record by its id, or a kind's list when no id is given.

A list can be narrowed with filter, such as ["status=COMPLETED", "limit=20"]; filters do not go with an id. The \
deployment and session kinds show paper deployments and paper sessions only: their lists hold no others, and the id \
of a live one is refused.

Kinds, with what the id names and the filter keys of the list:

{chr(10).join(_kind_help(kind) for kind in GET_KINDS.values())}""",
    "lineage": f"""\
Walk a record to every record it rests on, and return them as one tree.

It starts from a validation report, a backtest result, a pipeline run, a strategy version or a model, and follows the \
IDs each record holds: strategy version, validated backtest run, models, dataset, feature-set and label-set versions, \
and risk profile. A strategy version also shows its validation reports and promotion status, and a model its \
PREDICTIVE reports (the newest {REPORT_LIMIT} of each). Deployments and sessions are never read.

Each node holds "kind", "id", "via" (the link that led to it), "record" and "children". A record reached again is a \
node with "repeat" true and no record. The node of a backtest result holds its orders, fills and equity curve, so a \
tree can be large: start from the narrowest record that answers the question.""",
    "register": f"""\
Add one record.

The body is sent as it is to the kind's route. The id is the parent record's, for the kinds that name one, and is not \
a key of the body.

Kinds, with the route that takes the body and what the id names:

{chr(10).join(_register_kind_help(kind) for kind in REGISTER_KINDS.values())}""",
    "ingest": f"""\
Ingest bars of one symbol and interval.

A stored bar is kept as it is, and only times not yet stored are added. A body that sets "on_existing" to anything \
but "keep" is refused.

An ingest answers when its work is done, and can first wait for another one of the same bars, by default for up to \
300 seconds. Pass read_timeout_seconds when it may take more than {_DEFAULT_READ_TIMEOUT} seconds. After a timeout or \
an HTTP 500, bars may have been stored; the same ingest is safe to repeat.""",
    "conform_feature": """\
Run an optional check of a feature builder, on the machine that runs this server.

The check computes one feature group on the whole input and again on some of its leading rows. A value that changes \
when later rows are added is look-ahead. It samples the rows, so it can find look-ahead but cannot prove there is none.

The body is the group's configuration, for example {"settings": [{"name": ["rsi_14"], "timeperiod": 14}]}. A relative \
data path is read from the server's working directory, where the builder's module is looked for first. A time without \
an offset is read as UTC. The builder runs in a process of its own, and what it prints is part of the result. Nothing \
is sent to the platform.""",
    "conform_label": """\
Run an optional check of a label builder, on the machine that runs this server.

The check computes the labels on the whole input, and some of them again without the rows beyond the label's horizon. \
A label that changes reads further ahead than it says. It samples the rows, so it can find such a label but cannot \
prove there is none.

The body is the label spec, in the form of a training request's "label": {"name": ..., "builder": \
"package.module:ClassName", "params": {...}}. A relative data path is read from the server's working directory, where \
the builder's module is looked for first. A time without an offset is read as UTC. The builder runs in a process of \
its own, and what it prints is part of the result. Nothing is sent to the platform.""",
    "train": f"""\
Start a training run.

{_READ_THE_RUN} With "chain_validation" true in the body, the run also validates its model when training ends, which \
gives the model its PREDICTIVE evidence. A body with a key starting "chained_" is refused.""",
    "validate": f"""\
Start a validation run.

{_READ_THE_RUN} It writes the TRADING report only: the PREDICTIVE evidence of a model comes from train with \
"chain_validation" true. A body with a key starting "chained_" is refused.""",
    "materialize_predictions": f"""\
Start a run that computes and stores a model's predictions.

{_READ_THE_RUN} The body can leave out "feature_set_version_id": the run then picks a version that fits, or builds \
one.""",
    "cancel_run": """\
Ask the platform to cancel a pipeline run.

The answer is the run as it is when the request is read, which can be before it ends: read its end with get, kind \
pipeline-run. A feature build that a predictions run has started finishes first.""",
    "backtest": f"""\
Run one backtest and return its result.

The mode argument sets the body's "mode", and promotion_grade true sets its "promotion_grade"; each replaces the same \
key of the body.

A backtest answers when it is done. Pass read_timeout_seconds when it may take more than {_DEFAULT_READ_TIMEOUT} \
seconds. After a timeout the run may still finish; look for it with get, kind backtest-result.""",
    "stage_params": """\
Write the next parameter revision of a strategy version.

The body is {"selected_params": <object or null>}: the parameter values themselves, not the path of a file. A running \
session keeps the values it started with until it is resumed on a named revision.""",
    "set_strategy_status": """\
Move a strategy version to another status and return the version.

The status can be REGISTERED, TESTING, VALIDATED or PAPER_TRADING. Naming the status the version already has, with \
run, re-baselines it on that run. The platform checks each move and answers one it does not allow with an error.

The tool refuses a move to LIVE or RETIRED, any change of a LIVE version, and any change of a version that has a live \
session that is not STOPPED or ERROR. A person makes those changes through the SDK.""",
    "paper_deploy": """\
Start a paper deployment and return it.

The tool sets the body's "mode" to paper itself, and refuses a body that holds that key. "Paper" is Cadlag's paper \
mode, not a broker's demo account.""",
    "paper_stop": f"""\
Stop a paper deployment, closing out its sessions first.

The id of a live deployment is refused. The platform can wait up to 10 seconds for each session: pass \
read_timeout_seconds when a deployment of several chains may take more than {_DEFAULT_READ_TIMEOUT} seconds. After a \
timeout, read the deployment again before repeating the stop.""",
    "paper_add_chain": """\
Add a chain to a paper deployment and return the deployment.

The id of a live deployment is refused.""",
    "paper_remove_chain": f"""\
Remove a chain from a paper deployment, closing out its session first.

The id of a live deployment is refused. Pass read_timeout_seconds when closing out may take more than \
{_DEFAULT_READ_TIMEOUT} seconds. Repeating a removal that completed changes nothing.""",
    "paper_pause": """\
Pause a paper session and return it.

The id of a live session is refused.""",
    "paper_resume": """\
Resume a paused paper session and return it.

Without a revision the session keeps its own parameter revision and values. The id of a live session is refused.""",
}
