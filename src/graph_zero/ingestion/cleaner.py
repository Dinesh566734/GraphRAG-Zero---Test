"""Deterministic text cleaning utilities (zero LLM)."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_HSPACE_RE = re.compile(r"[ \t\f\v]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Normalize unicode, line endings, and redundant whitespace without losing structure."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_RE.sub("", text)
    lines = [_HSPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = _MULTI_NL_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def remove_repeated_lines(pages: list[str], ratio: float = 0.6) -> list[str]:
    """Remove boilerplate headers/footers repeating across > `ratio` of PDF pages."""
    if len(pages) < 3:
        return pages

    line_doc_counts: Counter[str] = Counter()
    for page in pages:
        unique_lines = {ln.strip() for ln in page.split("\n") if ln.strip()}
        for ln in unique_lines:
            if len(ln) <= 120:
                line_doc_counts[ln] += 1

    threshold = max(2, int(len(pages) * ratio))
    boilerplate = {ln for ln, count in line_doc_counts.items() if count >= threshold}
    if not boilerplate:
        return pages

    filtered: list[str] = []
    for page in pages:
        kept = [ln for ln in page.split("\n") if ln.strip() not in boilerplate]
        filtered.append("\n".join(kept))
    return filtered
