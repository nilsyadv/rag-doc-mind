"""Reads emails through an MCP server. Our code calls its tools, and the model has none."""

import asyncio
import sys
from datetime import date
from typing import Any

from mcp import Client, MCPError, StdioServerParameters
from mcp.server.mcpserver import MCPServer
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from docmind.errors import MailboxError

_TIMEOUT_S = 10


class Header(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    sender: str
    subject: str
    received_on: date


class Email(Header):
    text: str


_HEADERS = TypeAdapter(list[Header])


class Mailbox:
    def __init__(self, server: StdioServerParameters | MCPServer) -> None:
        self._server = server

    def recent(self, days: int, limit: int) -> tuple[list[Email], int]:
        """The newest emails, at most `limit`, and how many there are in all."""
        try:
            return asyncio.run(self._recent(days, limit))
        # The library reports a server that does not start or stops as a group of errors.
        except (OSError, MCPError, ExceptionGroup, ValidationError, _ToolError) as err:
            raise MailboxError("cannot read the mailbox") from err

    async def _recent(self, days: int, limit: int) -> tuple[list[Email], int]:
        async with Client(self._server, read_timeout_seconds=_TIMEOUT_S) as client:
            listed = await _call(client, "list_emails", days=days)
            headers = _HEADERS.validate_python(listed.get("result"))
            return [
                Email.model_validate(await _call(client, "read_email", email_id=header.id))
                for header in headers[:limit]
            ], len(headers)


class _ToolError(Exception):
    """The server could not do it. Its message is left out, because it may hold private text."""


async def _call(client: Client, tool: str, **values: object) -> dict[str, Any]:
    result = await client.call_tool(tool, values)
    if result.is_error or not isinstance(result.structured_content, dict):
        raise _ToolError(tool)
    return result.structured_content


def open_mailbox() -> Mailbox:
    # The library passes on only harmless variables such as PATH, so the server gets no keys.
    return Mailbox(
        StdioServerParameters(command=sys.executable, args=["-m", "docmind.email.server"])
    )
