"""Grounded prompt construction and non-LLM citation validation."""

from __future__ import annotations

import re
from typing import Any

from graph_zero.schemas import RetrievedChunk

ABSTENTION_TEXT = (
    "I do not have enough evidence in the provided documents to answer this reliably."
)

SYSTEM_PROMPT = (
    "You are an evidence-grounded research assistant. "
    "Answer the user's question ONLY using the provided evidence passages [E1], [E2], ... . "
    "Rules:\n"
    "1. Cite supporting passages inline using bracketed IDs such as [E1] or [E2] for every factual claim.\n"
    "2. Do NOT invent facts, causal links, or relationships not explicitly stated in the passages.\n"
    "3. Note that passages retrieved together are semantically similar, NOT guaranteed to be causally related.\n"
    "4. If the provided evidence is insufficient to answer the question, reply with exactly: "
    f'"{ABSTENTION_TEXT}"\n'
    "5. Keep the answer concise, accurate, and directly tied to the quoted evidence."
)

_CITATION_RE = re.compile(r"[\[\u3010]E(\d+)[\]\u3011]")


def build_evidence_context(items: list[RetrievedChunk]) -> tuple[str, dict[str, dict[str, Any]]]:
    """Format retrieved chunks as numbered evidence blocks and return citation lookup."""
    blocks: list[str] = []
    registry: dict[str, dict[str, Any]] = {}
    for idx, item in enumerate(items, start=1):
        label = f"E{idx}"
        c = item.chunk
        header = (
            f"[{label}] Document: {c.title} | Section/Page: {c.page_or_section or 'n/a'} "
            f"| Community: {c.community_id} | HybridScore: {item.hybrid_score:.3f}"
        )
        blocks.append(f"{header}\n{c.text}")
        registry[label] = {
            "label": label,
            "chunk_id": c.chunk_id,
            "doc_id": c.doc_id,
            "doc_version": c.doc_version,
            "title": c.title,
            "source_uri": c.source_uri,
            "doc_type": c.doc_type,
            "page_or_section": c.page_or_section,
            "char_start": c.char_start,
            "char_end": c.char_end,
            "community_id": c.community_id,
            "vector_score": item.vector_score,
            "ppr_score": item.ppr_score,
            "hybrid_score": item.hybrid_score,
            "selection_reason": item.selection_reason,
        }
    return "\n\n---\n\n".join(blocks), registry


def build_user_prompt(query: str, evidence_context: str) -> str:
    return (
        f"Question:\n{query}\n\n"
        f"Evidence Passages:\n{evidence_context}\n\n"
        "Provide a grounded answer with inline [E#] citations."
    )


def extract_citations(
    answer_text: str,
    registry: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Validate emitted [E#] tags against the evidence registry (deterministic, non-LLM)."""
    seen: set[str] = set()
    valid: list[dict[str, Any]] = []
    invalid: list[str] = []
    for num in _CITATION_RE.findall(answer_text):
        label = f"E{num}"
        if label in seen:
            continue
        seen.add(label)
        if label in registry:
            valid.append(registry[label])
        else:
            invalid.append(label)
    return valid, invalid
