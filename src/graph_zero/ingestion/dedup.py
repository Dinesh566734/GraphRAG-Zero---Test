"""SQLite-backed ingestion manifest for deduplication and incremental updates."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Literal

from graph_zero.schemas import DocumentRecord, utc_now_iso

IngestAction = Literal["skip", "new", "update"]


class IngestionManifest:
    """Tracks ingested documents, SHA-256 hashes, and version numbers."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS documents_manifest (
                    doc_id TEXT PRIMARY KEY,
                    source_uri TEXT UNIQUE NOT NULL,
                    title TEXT NOT NULL,
                    doc_type TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    doc_version INTEGER NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    ingested_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def check_status(self, doc: DocumentRecord) -> tuple[IngestAction, int]:
        """Return (action, version_to_assign) for an incoming DocumentRecord."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT content_hash, doc_version FROM documents_manifest WHERE doc_id = ?",
                (doc.doc_id,),
            ).fetchone()
        if row is None:
            return "new", 1
        if row["content_hash"] == doc.content_hash:
            return "skip", int(row["doc_version"])
        return "update", int(row["doc_version"]) + 1

    def record(self, doc: DocumentRecord) -> None:
        """Upsert document manifest record after successful ingestion."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO documents_manifest (
                    doc_id, source_uri, title, doc_type, content_hash, doc_version, is_active, ingested_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    title = excluded.title,
                    doc_type = excluded.doc_type,
                    content_hash = excluded.content_hash,
                    doc_version = excluded.doc_version,
                    is_active = excluded.is_active,
                    ingested_at = excluded.ingested_at
                """,
                (
                    doc.doc_id,
                    doc.source_uri,
                    doc.title,
                    doc.doc_type,
                    doc.content_hash,
                    doc.doc_version,
                    1 if doc.is_active else 0,
                    utc_now_iso(),
                ),
            )
            conn.commit()

    def list_documents(self) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents_manifest WHERE is_active = 1 ORDER BY ingested_at DESC"
            ).fetchall()
        return [dict(row) for row in rows]
