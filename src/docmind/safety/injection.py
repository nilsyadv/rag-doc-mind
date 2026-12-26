"""Limits what text from documents can do to the answer model, and through its answers."""

import re
from collections.abc import Iterable
from html import unescape

from docmind.logging import get_logger

log = get_logger(__name__)

# Characters that people cannot see but a model can read, or that change the order of text on
# screen. Joiners (U+200C, U+200D) and direction marks (U+200E, U+200F) stay, because Hindi,
# Arabic and emoji need them.
_HIDDEN = re.compile(
    "[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f"
    "\u200b\u202a-\u202e\u2060-\u2069\ufeff"
    "\U000e0000-\U000e007f\U000e0100-\U000e01ef]"
)

# Limits keep long, odd text from slowing the search down.
_IMAGE = re.compile(r"!\[([^\[\]]*)\]\([^)]{0,2000}+\)")
_LINK = re.compile(r"\[([^\[\]]*)\]\(\s{0,9}<?([^\s)>]{0,2000}+)[^)]{0,200}+\)")
# With a scheme, or one that a browser completes: //example.com and www.example.com.
_ADDRESS = re.compile(
    r"""[a-z][a-z0-9+.-]{0,30}://[^\s<>"]+|//[^\s<>"/]+\.[^\s<>"]+|\bwww\.[^\s<>"]+""",
    re.IGNORECASE,
)
_END_MARKS = ".,;:!?)]}'*_`"


def clean_text(text: str) -> str:
    return _HIDDEN.sub("", text)


def clean_links(text: str, sources: Iterable[str]) -> str:
    """Drop images, and every web address that is not word for word in `sources`.

    An address made up by the model can carry private text to its owner. An image does so without
    a click, as soon as an app shows it.
    """
    known = {_split(found)[0] for source in sources for found in _ADDRESS.findall(source)}
    removed = 0

    def check_link(link: re.Match[str]) -> str:
        nonlocal removed
        if unescape(link[2]) in known:
            return link[0]
        removed += 1
        return link[1]

    def check_address(found: re.Match[str]) -> str:
        nonlocal removed
        address, end = _split(found[0])
        if address in known:
            return address + end
        removed += 1
        return f"(link removed){end}"

    text, images = _IMAGE.subn(r"\1", text)
    # Whatever is left of an unusual image becomes a link, which needs a click.
    text = _LINK.sub(check_link, text.replace("![", "["))
    text = _ADDRESS.sub(check_address, text)
    if images or removed:
        log.warning("links_removed", images=images, links=removed)
    return text


def _split(found: str) -> tuple[str, str]:
    """The address, and the punctuation after it that belongs to the sentence."""
    address = found.rstrip(_END_MARKS)
    return unescape(address), found[len(address) :]
