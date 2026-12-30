# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""The table of research commands, and the parsers built from it."""



from __future__ import annotations

import argparse
import functools

from cadlag_sdk._agent_actions import (
    DEPLOY_ADD_CHAIN,
    DEPLOY_PAPER,
    DEPLOY_REMOVE_CHAIN,
    DEPLOY_STOP,
    SESSION_PAUSE,
    SESSION_RESUME,
    STRATEGY_STATUS,
)
from cadlag_sdk._agent_conform import CONFORM_FEATURE, CONFORM_LABEL
from cadlag_sdk._agent_frame import AgentCommand, add_frame_options, run_command
from cadlag_sdk._agent_lineage import LINEAGE_INSPECT
from cadlag_sdk._agent_person import add_live_commands
from cadlag_sdk._agent_reads import GET, HEALTH
from cadlag_sdk._agent_research import (
    BACKTEST,
    DATA_INGEST,
    PARAMS_STAGE,
    PREDICTIONS,
    REGISTER,
    RUNS_CANCEL,
    TRAIN,
    VALIDATE,
)

AGENT_COMMANDS: tuple[AgentCommand, ...] = (
    HEALTH,
    GET,
    LINEAGE_INSPECT,
    REGISTER,
    DATA_INGEST,
    CONFORM_FEATURE,
    CONFORM_LABEL,
    TRAIN,
    VALIDATE,
    PREDICTIONS,
    RUNS_CANCEL,
    BACKTEST,
    PARAMS_STAGE,
    STRATEGY_STATUS,
    DEPLOY_PAPER,
    DEPLOY_STOP,
    DEPLOY_ADD_CHAIN,
    DEPLOY_REMOVE_CHAIN,
    SESSION_PAUSE,
    SESSION_RESUME,
)

# The help line of each first word that groups commands of two words.
_GROUP_SUMMARIES = {
    "conform": "Run an optional look-ahead check of a builder on this machine.",
    "data": "Add market data.",
    "deploy": "Act on paper deployments; the ID of a live one is refused.",
    "lineage": "Show what a record rests on.",
    "params": "Change a strategy version's parameters.",
    "runs": "Act on pipeline runs.",
    "session": "Act on paper sessions; the ID of a live one is refused.",
    "strategy": "Change a strategy version's status.",
}

_Subparsers = argparse._SubParsersAction  # argparse gives this class no public name.


def add_agent_commands(subparsers: _Subparsers[argparse.ArgumentParser]) -> None:
    """Add every research command to the root parser; a command of two words goes under its first word.

    The commands only a person runs and the MCP server come last. They are not in the table, so no other interface
    offers them.
    """
    from cadlag_sdk._agent_tools import add_mcp_command  # The tools are built from this module's table.

    groups: dict[str, _Subparsers[argparse.ArgumentParser]] = {}
    for command in AGENT_COMMANDS:
        parent = subparsers
        if len(command.words) == 2:
            first = command.words[0]
            if first not in groups:
                summary = _GROUP_SUMMARIES[first]
                group = subparsers.add_parser(first, help=summary, description=summary)
                groups[first] = group.add_subparsers(dest="subcommand", metavar="<subcommand>", required=True)
            parent = groups[first]
        parser = parent.add_parser(
            command.words[-1],
            help=command.summary,
            description=command.description,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        command.add_arguments(parser)
        add_frame_options(parser, read_timeout=command.calls_platform, body=command.body)
        parser.set_defaults(_cadlag_handler=functools.partial(run_command, command, parser))
    add_live_commands(subparsers)
    add_mcp_command(subparsers)
