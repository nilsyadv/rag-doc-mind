"""A made-up, read-only mailbox as an MCP server. DocMind starts it as `python -m` with this name.

It can only list and read. For a real mailbox, write another server with the same two tools, and
give its login the right to read only.
"""

import json
from datetime import date, timedelta
from importlib.resources import files
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations

from docmind.email.mailbox import Email, Header

# No log of its own, because an error could hold text of an email.
server = MCPServer("docmind-mailbox", log_level=None)
_READ_ONLY = ToolAnnotations(read_only_hint=True)


@server.tool(annotations=_READ_ONLY)
def list_emails(days: int) -> list[Header]:
    """The emails of the last days, newest first, without their text."""
    recent = [row for row in _rows() if 0 <= row["days_ago"] < days]
    recent.sort(key=lambda row: int(row["days_ago"]))
    return [Header(**_header(row)) for row in recent]


@server.tool(annotations=_READ_ONLY)
def read_email(email_id: str) -> Email:
    """One email with its text."""
    row = next(row for row in _rows() if row["id"] == email_id)
    return Email(**_header(row), text=row["text"])


def _rows() -> list[dict[str, Any]]:
    path = files("docmind.email").joinpath("sample.json")
    rows: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))
    return rows


def _header(row: dict[str, Any]) -> dict[str, Any]:
    # Counted back from today, so that the made-up emails never get old.
    received = date.today() - timedelta(days=row["days_ago"])
    return {
        "id": row["id"],
        "sender": row["sender"],
        "subject": row["subject"],
        "received_on": received,
    }


if __name__ == "__main__":
    server.run()
