# Copyright (c) 2026 Cadlag. Licensed under Apache 2.0.
"""The MCP server: offers the research commands as tools over standard input and output."""



from __future__ import annotations

import contextlib
import functools
import json
import os
import sys
from io import TextIOWrapper
from typing import TYPE_CHECKING, Any, BinaryIO

import anyio
import anyio.to_thread
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp.shared.exceptions import MCPError

import cadlag_sdk
from cadlag_sdk._agent_commands import AGENT_COMMANDS
from cadlag_sdk._agent_tools import INSTRUCTIONS, TOOL_DESCRIPTIONS, call_tool, input_schema

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from mcp.server.context import ServerRequestContext

    from cadlag_sdk.client import CadlagClient


def _tools() -> list[types.Tool]:
    return [
        types.Tool(name=command.tool, description=TOOL_DESCRIPTIONS[command.tool], input_schema=input_schema(command))
        for command in AGENT_COMMANDS
        if command.tool is not None
    ]


def _answer(client: CadlagClient, name: str, arguments: Mapping[str, object]) -> types.CallToolResult:
    document, is_error = call_tool(client, name, arguments)
    text = types.TextContent(type="text", text=json.dumps(document))
    return types.CallToolResult(content=[text], is_error=is_error)


def build_server(client: CadlagClient) -> Server[Any]:
    """Return a server whose tools run on ``client``, one call at a time."""
    tools = _tools()
    # A command's warnings and its redirected output belong to the whole process, so two calls must not overlap.
    turn = anyio.Lock()

    async def list_tools(
        _context: ServerRequestContext[Any], _params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        return types.ListToolsResult(tools=tools)

    async def run_tool(
        _context: ServerRequestContext[Any], params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        run = functools.partial(_answer, client, params.name, params.arguments or {})
        async with turn:
            try:
                # The thread keeps the event loop free to read messages. A call that has started may have sent a
                # change, so a cancel leaves it to end, and the lock is held until it has.
                return await anyio.to_thread.run_sync(run, abandon_on_cancel=False)
            except LookupError as exc:
                raise MCPError(types.INVALID_PARAMS, str(exc)) from None

    return Server(
        "cadlag",
        version=cadlag_sdk.__version__,
        instructions=INSTRUCTIONS,
        on_list_tools=list_tools,
        on_call_tool=run_tool,
    )


@contextlib.contextmanager
def protocol_output() -> Iterator[BinaryIO]:
    """Keep standard output for the protocol: yield it as a stream, and send every other write to standard error.

    Descriptor 1 points at standard error inside the block, so a print, a log line and a library's own write all go
    there. It is standard output again afterwards.
    """
    sys.stdout.flush()
    restore = os.dup(1)
    protocol = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    try:
        yield protocol
    finally:
        with contextlib.suppress(OSError):  # The client may be gone, and with it the reader of the last messages.
            protocol.close()
        sys.stdout.flush()
        os.dup2(restore, 1)
        os.close(restore)


async def _serve(server: Server[Any], output: BinaryIO) -> None:
    stream = anyio.wrap_file(TextIOWrapper(output, encoding="utf-8", newline="\n"))
    async with stdio_server(stdout=stream) as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


def serve(client: CadlagClient) -> int:
    """Serve on standard input and output until the client closes standard input, and return the exit code."""
    with protocol_output() as output:
        anyio.run(_serve, build_server(client), output)
    return 0
