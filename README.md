# Graph Zero

A modular, Python-first **GraphRAG** system built from first principles with **zero LLM extraction**.

> **Note:** This project is an attempt to replicate **Microsoft's GraphRAG** using a **Zero-LLM-Extraction ("GraphRAG Zero")** approach—replacing LLM entity/relationship extraction and community summarization with algorithmic embedding-derived graphs.

Instead of asking an LLM to extract entities, triples, or community summaries, **Graph Zero** constructs its knowledge graph entirely algorithmically from dense text embeddings, vector similarity, and graph theory. The **only** permitted LLM call is final grounded answer synthesis after retrieval completes.

## Architecture

```mermaid
flowchart LR
    A["PDF / DOCX / TXT / MD / Notion"] --> B["Clean, Dedup & Recursive Chunk"]
    B --> C["BGE-base-en-v1.5 Embeddings (L2-Normalized)"]
    C --> D["FAISS Index + Hybrid Mutual-kNN Graph"]
    D --> E["Neo4j / NetworkX + Leiden Communities"]
    E --> F["Vector Seeds + Weighted PPR + Community MMR"]
    F --> G["Groq Grounded Synthesis + Inline Citations"]
```

### Core Guarantees
- **Zero LLM extraction:** No LLM is ever called for entity extraction, edge creation, community detection, or retrieval.
- **Deterministic provenance:** Every chunk keeps an immutable `(doc_id, doc_version, source_uri, page_or_section, char_start, char_end)` trail.
- **Semantic edges ≠ factual relationships:** Undirected `SIMILAR_TO` edges represent embedding proximity only; structural `NEXT_CHUNK` and `PART_OF` edges preserve document order.
- **Incremental ingestion:** SQLite manifest tracks SHA-256 content hashes so unchanged documents are skipped and modified documents bump versions.

## Features
- **Stage 1 — Ingestion:** `PyMuPDF` (PDF), `python-docx` (DOCX), Markdown, TXT, and official **Notion API** loader with header/footer boilerplate stripping and recursive structural chunking.
- **Stage 2 — Embeddings:** `BAAI/bge-base-en-v1.5` (768-d, English-only, L2-normalized) with automatic CUDA detection (CPU fallback) and disk caching.
- **Stage 3 — Graph Construction:** Hybrid undirected **Mutual-kNN + similarity threshold + isolated-node fallback + degree cap**, plus **Leiden** community detection (`python-igraph` / `leidenalg`) and embedding centroid representatives.
- **Stage 4 — Hybrid Retrieval:** Supports four interchangeable strategies (`vector`, `ppr`, `ppr_mmr`, `community_mmr`) with weighted **Personalized PageRank**, **community-aware MMR**, and strict token-budget packing.
- **Stage 5 — Grounded Generation:** Groq API synthesis with inline citation validation (supports both `[E#]` and Unicode `【E#】` brackets) and explicit abstention when evidence is insufficient.
- **Built-in Web UI & API:** Zero-build FastAPI Q&A interface (`GET /`), interactive PyVis graph viewer (`GET /graph`), and REST endpoints (`/ingest`, `/retrieve`, `/query`, `/documents`, `/graph/stats`).

## Quick Start

### 1. Install Dependencies
```powershell
uv venv
.venv\Scripts\activate
uv pip install -e ".[dev]"
```

For NVIDIA GPU acceleration (CUDA), install a CUDA build of PyTorch in your venv (requires ~5–6 GB free disk space):
```powershell
uv pip install --reinstall torch --index-url https://download.pytorch.org/whl/cu124
```

### 2. Configure Environment
Copy `.env.example` to `.env` and fill in your credentials:

| Variable | Purpose | Required |
|---|---|---|
| `GROQ_API_KEY` | Stage 5 answer synthesis via Groq | For `/query` |
| `GROQ_MODEL` | Groq model ID (default: `openai/gpt-oss-120b`) | Optional |
| `NEO4J_URI` | Neo4j Bolt/Aura URI | Optional (falls back to NetworkX) |
| `NEO4J_USERNAME` | Neo4j username | Optional |
| `NEO4J_PASSWORD` | Neo4j password | Optional |
| `NEO4J_DATABASE` | Neo4j database name (default: `neo4j`) | Optional |
| `NOTION_API_KEY` | Official Notion integration token | Optional |
| `NOTION_PAGE_IDS` | Comma-separated Notion page IDs | Optional |
| `NOTION_DATABASE_IDS` | Comma-separated Notion database IDs | Optional |

### 3. Ingest Documents (Zero LLM)
Place PDF, DOCX, TXT, or Markdown files in `data/raw/` and run:
```powershell
python scripts/ingest.py
```
This builds chunks, embeddings, the FAISS index, the Neo4j (or NetworkX) graph, Leiden communities, and `data/artifacts/graph.html`.

### 4. Query via CLI or Web UI

**Web UI (recommended):**
```powershell
uvicorn graph_zero.api.main:app --reload
```
Open `http://127.0.0.1:8000/` for the Q&A UI (with clickable citations, strategy selector, retrieve-only toggle, and **Run Ingestion** button) and click **View Graph** to inspect the interactive PyVis graph.

**CLI:**
```powershell
# Stage 4 retrieval only (zero LLM calls)
python scripts/query.py "How does authentication work?" --retrieve-only

# Stage 4 + Stage 5 grounded answer via Groq
python scripts/query.py "How does authentication work?" --strategy community_mmr
```

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Minimal Q&A Web UI |
| `GET` | `/graph` | Interactive PyVis graph explorer |
| `GET` | `/health` | Health check |
| `GET` | `/graph/stats` | Active backend, doc, chunk, edge, and community counts |
| `GET` | `/documents` | List ingested documents from the manifest |
| `POST` | `/ingest` | Run Stages 1–3 ingestion & graph build (zero LLM) |
| `POST` | `/retrieve` | Run Stage 4 retrieval only (zero LLM) |
| `POST` | `/query` | Run Stage 4 retrieval + Stage 5 Groq synthesis |

## Project Structure

```text
configs/default.yaml              # Pipeline hyperparameters
scripts/
  ingest.py                       # CLI for Stages 1-3
  query.py                        # CLI for Stages 4-5
  verify_stack.py                 # Live Neo4j/Notion/FAISS/Groq diagnostics
src/graph_zero/
  config.py                       # Pydantic settings + .env loader
  schemas.py                      # Canonical Document, Chunk, Edge, Answer models
  ingestion/                      # Loaders (PDF/DOCX/TXT/MD/Notion), cleaner, dedup, chunker
  embeddings/                     # SentenceTransformers wrapper + L2 norm + cache
  graph/                          # FAISS store, Mutual-kNN builder, Leiden, Neo4j/NetworkX
  retrieval/                      # Weighted PPR, community-aware MMR, unified retriever
  generation/                     # Grounded prompt, Groq client, citation validation
  visualization/                  # PyVis interactive HTML renderer
  api/                            # FastAPI app + static/index.html Q&A UI
tests/test_core.py                # Unit & integration tests (zero LLM calls)
```

## Testing & Diagnostics

```powershell
# Unit & integration tests (offline, zero LLM)
pytest tests/ -v

# Full live stack check (Neo4j, Notion, FAISS, retrieval strategies, Groq)
python scripts/verify_stack.py
```

## Notes
- Raw documents (`data/raw/`), processed caches (`data/processed/`), generated indexes/graphs (`data/artifacts/`, `lib/`), and `.env` are excluded via `.gitignore`.
- Semantic graph edges reflect vector proximity under the configured embedding model—verify critical factual relationships directly in the cited source passages.
