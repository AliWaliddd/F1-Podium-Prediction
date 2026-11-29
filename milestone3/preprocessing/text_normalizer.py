"""Shared, deterministic normalization for English F1 questions and aliases.

Keep original user messages and canonical entity names for display and logging.
Use normalized text only for matching; do not remove temporal or numeric syntax.
"""
from __future__ import annotations

import re
import unicodedata


_PUNCTUATION = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u02bc": "'",
    "\u201c": '"', "\u201d": '"',
    "\u2010": "-", "\u2011": "-", "\u2012": "-",
    "\u2013": "-", "\u2014": "-", "\u2015": "-", "\u2212": "-",
})
_WHITESPACE = re.compile(r"\s+")
# Unicode letters and digits, excluding underscores (used in dataset refs).
_ALIAS_TOKENS = re.compile(r"[^\W_]+", flags=re.UNICODE)


def normalize_text(text: str) -> str:
    """Normalize case, accents, punctuation variants and whitespace.

    Preserve punctuation such as decimal points, minus signs, apostrophes,
    question marks and year-range separators for later intent/slot extraction.
    """
    text = unicodedata.normalize("NFKD", text.translate(_PUNCTUATION)).casefold()
    text = "".join(char for char in text if not unicodedata.category(char).startswith("M"))
    return _WHITESPACE.sub(" ", text).strip()


def normalize_alias(text: str) -> str:
    """Convert an entity name or reference to a space-separated lookup key.

    For example, 'Pérez-Sala' and 'perez sala' share a key. This deliberately
    loses punctuation, so it must not be used to parse years or feature values.
    """
    return " ".join(_ALIAS_TOKENS.findall(normalize_text(text)))


def compact_alias(text: str) -> str:
    """Remove alias-token separators for compact aliases such as 'redbull'.

    Catalogue lookups must retain collisions and match complete spans; this
    function alone does not establish entity identity or resolve ambiguity.
    """
    return normalize_alias(text).replace(" ", "")
