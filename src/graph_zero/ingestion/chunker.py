"""Recursive structural chunker with deterministic IDs and heading injection."""

from __future__ import annotations

import tiktoken

from graph_zero.config import IngestionConfig
from graph_zero.schemas import ChunkRecord, DocumentRecord, make_chunk_id

_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


class RecursiveChunker:
    """Splits DocumentRecords into overlapping token-bounded ChunkRecords."""

    def __init__(self, cfg: IngestionConfig | None = None) -> None:
        self.cfg = cfg or IngestionConfig()
        try:
            self._enc = tiktoken.get_encoding("cl100k_base")
        except Exception:
            self._enc = None

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        if self._enc is not None:
            return len(self._enc.encode(text, disallowed_special=()))
        return max(1, len(text.split()) * 4 // 3)

    def _split_recursive(self, text: str, sep_idx: int = 0) -> list[str]:
        if self.count_tokens(text) <= self.cfg.target_chunk_tokens:
            return [text] if text.strip() else []
        if sep_idx >= len(_SEPARATORS):
            # Hard character slice fallback
            approx_chars = max(200, self.cfg.max_chunk_tokens * 3)
            return [text[i : i + approx_chars] for i in range(0, len(text), approx_chars)]

        sep = _SEPARATORS[sep_idx]
        if sep == "":
            approx_chars = max(200, self.cfg.max_chunk_tokens * 3)
            return [text[i : i + approx_chars] for i in range(0, len(text), approx_chars)]

        parts = text.split(sep)
        if len(parts) == 1:
            return self._split_recursive(text, sep_idx + 1)

        pieces: list[str] = []
        current = ""
        for part in parts:
            candidate = f"{current}{sep}{part}" if current else part
            if self.count_tokens(candidate) <= self.cfg.target_chunk_tokens:
                current = candidate
            else:
                if current.strip():
                    pieces.append(current.strip())
                if self.count_tokens(part) > self.cfg.target_chunk_tokens:
                    pieces.extend(self._split_recursive(part, sep_idx + 1))
                    current = ""
                else:
                    current = part
        if current.strip():
            pieces.append(current.strip())
        return pieces

    def _apply_overlap(self, pieces: list[str]) -> list[str]:
        if self.cfg.chunk_overlap_tokens <= 0 or len(pieces) <= 1:
            return pieces
        overlapped: list[str] = [pieces[0]]
        for prev, curr in zip(pieces[:-1], pieces[1:]):
            prev_words = prev.split()
            overlap_words = prev_words[-self.cfg.chunk_overlap_tokens :]
            prefix = " ".join(overlap_words)
            combined = f"{prefix}\n{curr}".strip()
            if self.count_tokens(combined) <= self.cfg.max_chunk_tokens:
                overlapped.append(combined)
            else:
                overlapped.append(curr)
        return overlapped

    def chunk_document(self, doc: DocumentRecord) -> list[ChunkRecord]:
        chunks: list[ChunkRecord] = []
        chunk_index = 0
        sections = doc.sections or []

        for sec in sections:
            raw_pieces = self._split_recursive(sec.text)
            if not raw_pieces:
                continue
            pieces = self._apply_overlap(raw_pieces)

            cursor = sec.char_start
            for piece in pieces:
                text = piece.strip()
                if not text:
                    continue
                token_count = self.count_tokens(text)
                if token_count < self.cfg.min_chunk_tokens and len(pieces) > 1 and chunks:
                    # Merge tiny trailing fragment into previous chunk if within max limit
                    prev = chunks[-1]
                    merged = f"{prev.text}\n{text}"
                    if self.count_tokens(merged) <= self.cfg.max_chunk_tokens and prev.doc_id == doc.doc_id:
                        prev.text = merged
                        prev.token_count = self.count_tokens(merged)
                        prev.char_end = cursor + len(text)
                        prev.embed_text = self._make_embed_text(doc.title, prev.heading_path, prev.text)
                        continue

                start = cursor
                end = start + len(text)
                cursor = end
                embed_text = self._make_embed_text(doc.title, sec.heading_path, text)
                chunk_id = make_chunk_id(doc.doc_id, doc.doc_version, start, end)

                # Ensure uniqueness if overlap shifts offsets identically
                existing_ids = {c.chunk_id for c in chunks}
                while chunk_id in existing_ids:
                    end += 1
                    chunk_id = make_chunk_id(doc.doc_id, doc.doc_version, start, end)

                chunks.append(
                    ChunkRecord(
                        chunk_id=chunk_id,
                        doc_id=doc.doc_id,
                        doc_version=doc.doc_version,
                        source_uri=doc.source_uri,
                        title=doc.title,
                        doc_type=doc.doc_type,
                        chunk_index=chunk_index,
                        text=text,
                        embed_text=embed_text,
                        heading_path=sec.heading_path,
                        page_or_section=sec.page_or_section,
                        char_start=start,
                        char_end=end,
                        token_count=token_count,
                        is_active=True,
                        metadata=dict(doc.metadata),
                    )
                )
                chunk_index += 1

        return chunks

    def _make_embed_text(self, title: str, heading_path: str, body: str) -> str:
        if not self.cfg.inject_heading_context:
            return body
        prefix = heading_path or title
        if prefix and not body.startswith(prefix):
            return f"[{prefix}]\n{body}"
        return body
