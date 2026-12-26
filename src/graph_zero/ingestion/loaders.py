"""Document loaders for PDF, DOCX, TXT, Markdown, and Notion API."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from graph_zero.ingestion.cleaner import clean_text, remove_repeated_lines
from graph_zero.schemas import DocumentRecord, DocumentSection, make_doc_id, sha256_text

logger = logging.getLogger(__name__)

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


def _build_doc(
    source_uri: str,
    title: str,
    doc_type: str,
    sections: list[DocumentSection],
    metadata: dict[str, Any] | None = None,
) -> DocumentRecord:
    raw_parts: list[str] = []
    cursor = 0
    normalized_sections: list[DocumentSection] = []
    for sec in sections:
        cleaned = clean_text(sec.text)
        if not cleaned:
            continue
        start = cursor
        end = start + len(cleaned)
        normalized_sections.append(
            DocumentSection(
                text=cleaned,
                heading_path=sec.heading_path,
                page_or_section=sec.page_or_section,
                char_start=start,
                char_end=end,
            )
        )
        raw_parts.append(cleaned)
        cursor = end + 2  # account for "\n\n"

    raw_text = "\n\n".join(raw_parts)
    return DocumentRecord(
        doc_id=make_doc_id(source_uri),
        source_uri=source_uri,
        title=title,
        doc_type=doc_type,  # type: ignore[arg-type]
        content_hash=sha256_text(raw_text),
        raw_text=raw_text,
        sections=normalized_sections,
        metadata=metadata or {},
    )


def load_pdf(
    path: Path,
    remove_headers: bool = True,
    repeated_line_ratio: float = 0.6,
) -> DocumentRecord:
    """Load a PDF document using PyMuPDF (fitz), preserving page numbers."""
    import pymupdf as fitz

    doc = fitz.open(path)
    try:
        raw_pages = [page.get_text("text") or "" for page in doc]
        if remove_headers:
            raw_pages = remove_repeated_lines(raw_pages, ratio=repeated_line_ratio)

        sections: list[DocumentSection] = []
        for idx, page_text in enumerate(raw_pages, start=1):
            cleaned = clean_text(page_text)
            if not cleaned:
                continue
            sections.append(
                DocumentSection(
                    text=cleaned,
                    heading_path=path.stem,
                    page_or_section=f"page:{idx}",
                )
            )
        if not sections:
            logger.warning("PDF yielded no extractable text (possibly scanned): %s", path)

        meta = {
            "page_count": len(doc),
            "author": doc.metadata.get("author") or "",
            "file_size_bytes": path.stat().st_size,
        }
        title = (doc.metadata.get("title") or "").strip() or path.stem
    finally:
        doc.close()

    return _build_doc(str(path.resolve()), title, "pdf", sections, metadata=meta)


def load_docx(path: Path) -> DocumentRecord:
    """Load a DOCX document preserving heading hierarchy and paragraphs."""
    from docx import Document

    doc = Document(str(path))
    heading_stack: list[tuple[int, str]] = []
    current_lines: list[str] = []
    sections: list[DocumentSection] = []

    def flush() -> None:
        if current_lines:
            hp = " > ".join(h for _, h in heading_stack) or path.stem
            sections.append(
                DocumentSection(
                    text="\n".join(current_lines),
                    heading_path=hp,
                    page_or_section=hp,
                )
            )
            current_lines.clear()

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = (para.style.name or "").lower()
        if style_name.startswith("heading"):
            flush()
            digits = "".join(ch for ch in style_name if ch.isdigit())
            level = int(digits) if digits else 1
            heading_stack = [(lvl, h) for lvl, h in heading_stack if lvl < level]
            heading_stack.append((level, text))
            current_lines.append(text)
        else:
            current_lines.append(text)
    flush()

    return _build_doc(
        str(path.resolve()),
        path.stem,
        "docx",
        sections,
        metadata={"file_size_bytes": path.stat().st_size},
    )


def load_markdown(path: Path) -> DocumentRecord:
    """Load a Markdown file preserving ATX heading hierarchy."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    heading_stack: list[tuple[int, str]] = []
    current_lines: list[str] = []
    sections: list[DocumentSection] = []

    def flush() -> None:
        if current_lines:
            hp = " > ".join(h for _, h in heading_stack) or path.stem
            sections.append(
                DocumentSection(
                    text="\n".join(current_lines),
                    heading_path=hp,
                    page_or_section=hp,
                )
            )
            current_lines.clear()

    for line in raw.replace("\r\n", "\n").split("\n"):
        match = _MD_HEADING_RE.match(line.strip())
        if match:
            flush()
            level = len(match.group(1))
            heading = match.group(2).strip()
            heading_stack = [(lvl, h) for lvl, h in heading_stack if lvl < level]
            heading_stack.append((level, heading))
            current_lines.append(heading)
        else:
            current_lines.append(line)
    flush()

    return _build_doc(
        str(path.resolve()),
        path.stem,
        "md",
        sections,
        metadata={"file_size_bytes": path.stat().st_size},
    )


def load_txt(path: Path) -> DocumentRecord:
    """Load a plain text file."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    sections = [
        DocumentSection(text=raw, heading_path=path.stem, page_or_section="body")
    ]
    return _build_doc(
        str(path.resolve()),
        path.stem,
        "txt",
        sections,
        metadata={"file_size_bytes": path.stat().st_size},
    )


def load_file(
    path: str | Path,
    remove_headers: bool = True,
    repeated_line_ratio: float = 0.6,
) -> DocumentRecord:
    """Dispatch loader by file extension."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".pdf":
        return load_pdf(p, remove_headers=remove_headers, repeated_line_ratio=repeated_line_ratio)
    if ext == ".docx":
        return load_docx(p)
    if ext == ".md":
        return load_markdown(p)
    if ext == ".txt":
        return load_txt(p)
    raise ValueError(f"Unsupported file extension: {ext}")


def load_directory(
    directory: str | Path,
    supported_extensions: list[str] | None = None,
    remove_headers: bool = True,
    repeated_line_ratio: float = 0.6,
) -> list[DocumentRecord]:
    """Recursively load all supported documents from a directory."""
    root = Path(directory)
    if not root.exists():
        return []
    exts = {e.lower() for e in (supported_extensions or [".pdf", ".docx", ".txt", ".md"])}
    docs: list[DocumentRecord] = []
    for file_path in sorted(root.rglob("*")):
        if file_path.is_file() and file_path.suffix.lower() in exts:
            try:
                doc = load_file(
                    file_path,
                    remove_headers=remove_headers,
                    repeated_line_ratio=repeated_line_ratio,
                )
                if doc.raw_text:
                    docs.append(doc)
            except Exception as exc:
                logger.exception("Failed loading %s: %s", file_path, exc)
    return docs


def _extract_rich_text(items: list[dict[str, Any]]) -> str:
    return "".join(item.get("plain_text", "") for item in items).strip()


def _extract_page_title(page: dict[str, Any]) -> str:
    props = page.get("properties", {})
    for prop in props.values():
        if prop.get("type") == "title":
            title = _extract_rich_text(prop.get("title", []))
            if title:
                return title
    return page.get("id", "Untitled Notion Page")


class NotionLoader:
    """Official Notion API loader preserving page/heading hierarchy and provenance."""

    def __init__(self, api_key: str) -> None:
        from notion_client import Client

        self.client = Client(auth=api_key)

    def _fetch_block_children(self, block_id: str) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            resp = self.client.blocks.children.list(block_id=block_id, start_cursor=cursor)
            results.extend(resp.get("results", []))
            if not resp.get("has_more"):
                break
            cursor = resp.get("next_cursor")
        return results

    def _blocks_to_sections(
        self,
        block_id: str,
        page_title: str,
        heading_stack: list[tuple[int, str]] | None = None,
        depth: int = 0,
    ) -> list[DocumentSection]:
        if depth > 4:
            return []
        stack = list(heading_stack or [(0, page_title)])
        sections: list[DocumentSection] = []
        buffer: list[str] = []

        def flush() -> None:
            if buffer:
                hp = " > ".join(h for _, h in stack if h)
                sections.append(
                    DocumentSection(
                        text="\n".join(buffer),
                        heading_path=hp,
                        page_or_section=hp,
                    )
                )
                buffer.clear()

        for block in self._fetch_block_children(block_id):
            btype = block.get("type", "")
            data = block.get(btype, {})

            if btype in {"heading_1", "heading_2", "heading_3"}:
                flush()
                level = int(btype[-1])
                text = _extract_rich_text(data.get("rich_text", []))
                if text:
                    stack = [(lvl, h) for lvl, h in stack if lvl < level]
                    stack.append((level, text))
                    buffer.append(text)
            elif btype in {"paragraph", "callout", "quote", "toggle"}:
                text = _extract_rich_text(data.get("rich_text", []))
                if text:
                    buffer.append(text)
            elif btype in {"bulleted_list_item", "numbered_list_item"}:
                text = _extract_rich_text(data.get("rich_text", []))
                if text:
                    buffer.append(f"- {text}")
            elif btype == "to_do":
                text = _extract_rich_text(data.get("rich_text", []))
                mark = "x" if data.get("checked") else " "
                if text:
                    buffer.append(f"[{mark}] {text}")
            elif btype == "code":
                text = _extract_rich_text(data.get("rich_text", []))
                lang = data.get("language", "")
                if text:
                    buffer.append(f"```{lang}\n{text}\n```")

            if block.get("has_children") and btype != "child_page":
                flush()
                sections.extend(
                    self._blocks_to_sections(
                        block["id"],
                        page_title,
                        heading_stack=stack,
                        depth=depth + 1,
                    )
                )

        flush()
        return sections

    def load_page(self, page_id: str) -> DocumentRecord:
        page = self.client.pages.retrieve(page_id=page_id)
        title = _extract_page_title(page)
        sections = self._blocks_to_sections(page["id"], title)
        source_uri = f"notion://page/{page['id']}"
        metadata = {
            "notion_page_id": page["id"],
            "notion_url": page.get("url", ""),
            "last_edited_time": page.get("last_edited_time", ""),
            "created_time": page.get("created_time", ""),
        }
        return _build_doc(source_uri, title, "notion", sections, metadata=metadata)

    def load_database(self, database_id: str) -> list[DocumentRecord]:
        docs: list[DocumentRecord] = []
        cursor: str | None = None
        while True:
            resp = self.client.databases.query(database_id=database_id, start_cursor=cursor)
            for page in resp.get("results", []):
                try:
                    doc = self.load_page(page["id"])
                    if doc.raw_text:
                        docs.append(doc)
                except Exception as exc:
                    logger.exception("Failed loading Notion page %s: %s", page.get("id"), exc)
            if not resp.get("has_more"):
                break
            cursor = resp.get("next_cursor")
        return docs

    def load_sources(
        self,
        page_ids: list[str] | None = None,
        database_ids: list[str] | None = None,
    ) -> list[DocumentRecord]:
        docs: list[DocumentRecord] = []
        for pid in page_ids or []:
            doc = self.load_page(pid)
            if doc.raw_text:
                docs.append(doc)
        for did in database_ids or []:
            docs.extend(self.load_database(did))
        return docs
