"""Stage 1: Document ingestion, deduplication, and chunking."""

from graph_zero.ingestion.chunker import RecursiveChunker
from graph_zero.ingestion.cleaner import clean_text, remove_repeated_lines
from graph_zero.ingestion.dedup import IngestionManifest
from graph_zero.ingestion.loaders import (
    NotionLoader,
    load_directory,
    load_file,
)

__all__ = [
    "IngestionManifest",
    "NotionLoader",
    "RecursiveChunker",
    "clean_text",
    "load_directory",
    "load_file",
    "remove_repeated_lines",
]
