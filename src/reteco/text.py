"""Query/document text normalisation."""
import html
import re

_TAG = re.compile(r"<[^>]+>")
_WS = re.compile(r"\s+")


def clean(text: str) -> str:
    """Strip HTML tags and entities from Stack Exchange-style query text (keeps link anchor text, drops URLs)."""
    return _WS.sub(" ", html.unescape(_TAG.sub(" ", text))).strip()
