"""String normalisation shared by target building and scoring."""

from __future__ import annotations

import re
import unicodedata

_WS = re.compile(r"\s+")
_EDGE = "\"'`.,;: "


def norm(s: str) -> str:
    """Case-fold, unify unicode and whitespace, and trim punctuation at the edges.

    "Naloxone", " naloxone." and "NALOXONE" all compare equal; internal punctuation
    ("[3H]-naloxone", "5-FU") is kept because it changes meaning.
    """
    s = unicodedata.normalize("NFKC", s).casefold()
    s = _WS.sub(" ", s).strip(_EDGE)
    return s
