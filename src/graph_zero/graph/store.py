"""Graph storage backends: NetworkX (local/fast) and Neo4j (persistent primary DB)."""

from __future__ import annotations

import logging
import pickle
from abc import ABC, abstractmethod
from collections import deque
from pathlib import Path
from typing import Any, Iterable

import networkx as nx

from graph_zero.config import AppConfig
from graph_zero.schemas import ChunkRecord, DocumentRecord, GraphEdge

logger = logging.getLogger(__name__)


class GraphStore(ABC):
    """Abstract interface allowing seamless switching between NetworkX and Neo4j."""

    @abstractmethod
    def upsert_documents(self, docs: list[DocumentRecord]) -> None: ...

    @abstractmethod
    def upsert_chunks(self, chunks: list[ChunkRecord]) -> None: ...

    @abstractmethod
    def upsert_edges(self, edges: list[GraphEdge]) -> None: ...

    @abstractmethod
    def update_communities(
        self,
        membership: dict[str, int],
        centroids: dict[int, str] | None = None,
        graph_version: int = 1,
    ) -> None: ...

    @abstractmethod
    def get_chunk(self, chunk_id: str) -> ChunkRecord | None: ...

    @abstractmethod
    def get_all_chunks(self) -> list[ChunkRecord]: ...

    @abstractmethod
    def get_k_hop_subgraph(
        self,
        seed_ids: list[str],
        k: int = 2,
        edge_types: Iterable[str] = ("SIMILAR_TO", "NEXT_CHUNK"),
    ) -> nx.Graph: ...

    @abstractmethod
    def get_stats(self) -> dict[str, Any]: ...

    @abstractmethod
    def to_networkx(self) -> nx.Graph: ...

    def close(self) -> None:
        return None


class NetworkXGraphStore(GraphStore):
    """In-memory + disk-persisted NetworkX MultiGraph store (great for tests & PyVis)."""

    def __init__(self, pickle_path: str | Path | None = None) -> None:
        self.pickle_path = Path(pickle_path) if pickle_path else None
        self.graph: nx.MultiGraph = nx.MultiGraph()
        self.documents: dict[str, DocumentRecord] = {}
        self.chunks: dict[str, ChunkRecord] = {}
        self.community_centroids: dict[int, str] = {}

    def upsert_documents(self, docs: list[DocumentRecord]) -> None:
        for doc in docs:
            self.documents[doc.doc_id] = doc
            self.graph.add_node(
                doc.doc_id,
                node_type="Document",
                title=doc.title,
                doc_type=doc.doc_type,
                source_uri=doc.source_uri,
                doc_version=doc.doc_version,
            )

    def upsert_chunks(self, chunks: list[ChunkRecord]) -> None:
        for chunk in chunks:
            self.chunks[chunk.chunk_id] = chunk
            self.graph.add_node(
                chunk.chunk_id,
                node_type="Chunk",
                doc_id=chunk.doc_id,
                title=chunk.title,
                chunk_index=chunk.chunk_index,
                community_id=chunk.community_id,
                token_count=chunk.token_count,
                is_active=chunk.is_active,
            )

    def upsert_edges(self, edges: list[GraphEdge]) -> None:
        for e in edges:
            # Replace existing edge of same type between (source, target)
            key = e.edge_type
            self.graph.add_edge(
                e.source,
                e.target,
                key=key,
                edge_type=e.edge_type,
                weight=float(e.weight),
                cosine_sim=e.cosine_sim,
                method=e.method,
                is_mutual=e.is_mutual,
                is_cross_doc=e.is_cross_doc,
                graph_version=e.graph_version,
            )

    def update_communities(
        self,
        membership: dict[str, int],
        centroids: dict[int, str] | None = None,
        graph_version: int = 1,
    ) -> None:
        for cid, comm_id in membership.items():
            if cid in self.chunks:
                self.chunks[cid].community_id = comm_id
            if cid in self.graph:
                self.graph.nodes[cid]["community_id"] = comm_id
        if centroids:
            self.community_centroids = dict(centroids)

    def get_chunk(self, chunk_id: str) -> ChunkRecord | None:
        return self.chunks.get(chunk_id)

    def get_all_chunks(self) -> list[ChunkRecord]:
        return [c for c in self.chunks.values() if c.is_active]

    def get_k_hop_subgraph(
        self,
        seed_ids: list[str],
        k: int = 2,
        edge_types: Iterable[str] = ("SIMILAR_TO", "NEXT_CHUNK"),
    ) -> nx.Graph:
        allowed = set(edge_types)
        visited: set[str] = set()
        queue: deque[tuple[str, int]] = deque()
        for sid in seed_ids:
            if sid in self.chunks and sid not in visited:
                visited.add(sid)
                queue.append((sid, 0))

        sub = nx.Graph()
        while queue:
            node, depth = queue.popleft()
            if node not in sub and node in self.chunks:
                sub.add_node(node, **self.graph.nodes[node])
            if depth >= k:
                continue
            for nbr in self.graph.neighbors(node):
                if nbr not in self.chunks:
                    continue
                edge_data = self.graph.get_edge_data(node, nbr) or {}
                best_weight = 0.0
                best_type = None
                for _, attrs in edge_data.items():
                    et = attrs.get("edge_type")
                    if et in allowed:
                        w = float(attrs.get("weight", 1.0))
                        if w >= best_weight:
                            best_weight = w
                            best_type = et
                if best_type is None:
                    continue
                sub.add_edge(node, nbr, weight=best_weight, edge_type=best_type)
                if nbr not in visited:
                    visited.add(nbr)
                    queue.append((nbr, depth + 1))
        return sub

    def to_networkx(self) -> nx.Graph:
        g = nx.Graph()
        for cid, chunk in self.chunks.items():
            g.add_node(
                cid,
                node_type="Chunk",
                doc_id=chunk.doc_id,
                title=chunk.title,
                chunk_index=chunk.chunk_index,
                community_id=chunk.community_id,
                token_count=chunk.token_count,
                text_preview=chunk.text[:240],
            )
        for u, v, _, attrs in self.graph.edges(keys=True, data=True):
            if u in self.chunks and v in self.chunks and attrs.get("edge_type") in {"SIMILAR_TO", "NEXT_CHUNK"}:
                g.add_edge(
                    u,
                    v,
                    edge_type=attrs.get("edge_type"),
                    weight=float(attrs.get("weight", 1.0)),
                    cosine_sim=attrs.get("cosine_sim"),
                    is_mutual=attrs.get("is_mutual", False),
                )
        return g

    def get_stats(self) -> dict[str, Any]:
        chunk_g = self.to_networkx()
        n = chunk_g.number_of_nodes()
        m = chunk_g.number_of_edges()
        sem_edges = sum(1 for _, _, d in chunk_g.edges(data=True) if d.get("edge_type") == "SIMILAR_TO")
        avg_deg = (2.0 * m / n) if n else 0.0
        components = nx.number_connected_components(chunk_g) if n else 0
        communities = len({c.community_id for c in self.chunks.values() if c.community_id is not None})
        return {
            "backend": "networkx",
            "documents": len(self.documents),
            "chunks": n,
            "total_chunk_edges": m,
            "semantic_edges": sem_edges,
            "avg_degree": round(avg_deg, 3),
            "connected_components": components,
            "communities": communities,
        }

    def save(self, path: str | Path | None = None) -> Path:
        target = Path(path or self.pickle_path or "data/artifacts/graph.pkl")
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "graph": self.graph,
            "documents": self.documents,
            "chunks": self.chunks,
            "community_centroids": self.community_centroids,
        }
        with target.open("wb") as f:
            pickle.dump(payload, f)
        return target

    @classmethod
    def load(cls, path: str | Path) -> NetworkXGraphStore:
        p = Path(path)
        with p.open("rb") as f:
            payload = pickle.load(f)
        store = cls(pickle_path=p)
        store.graph = payload["graph"]
        store.documents = payload["documents"]
        store.chunks = payload["chunks"]
        store.community_centroids = payload.get("community_centroids", {})
        return store


class Neo4jGraphStore(GraphStore):
    """Production Neo4j graph store matching the Graph Zero schema."""

    def __init__(
        self,
        uri: str,
        username: str,
        password: str,
        database: str = "neo4j",
    ) -> None:
        from neo4j import GraphDatabase

        self.uri = uri
        self.database = database
        self.driver = GraphDatabase.driver(uri, auth=(username, password))
        self._ensure_constraints()

    def close(self) -> None:
        self.driver.close()

    def _ensure_constraints(self) -> None:
        statements = [
            "CREATE CONSTRAINT doc_id_unique IF NOT EXISTS FOR (d:Document) REQUIRE d.doc_id IS UNIQUE",
            "CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE",
            "CREATE CONSTRAINT comm_id_unique IF NOT EXISTS FOR (m:Community) REQUIRE m.community_id IS UNIQUE",
            "CREATE INDEX chunk_doc_id IF NOT EXISTS FOR (c:Chunk) ON (c.doc_id)",
            "CREATE INDEX chunk_comm_id IF NOT EXISTS FOR (c:Chunk) ON (c.community_id)",
        ]
        with self.driver.session(database=self.database) as session:
            for stmt in statements:
                session.run(stmt)

    def upsert_documents(self, docs: list[DocumentRecord]) -> None:
        if not docs:
            return
        rows = [
            {
                "doc_id": d.doc_id,
                "source_uri": d.source_uri,
                "title": d.title,
                "doc_type": d.doc_type,
                "content_hash": d.content_hash,
                "doc_version": d.doc_version,
                "created_at": d.created_at,
                "ingested_at": d.ingested_at,
                "is_active": d.is_active,
            }
            for d in docs
        ]
        query = """
        UNWIND $rows AS row
        MERGE (d:Document {doc_id: row.doc_id})
        SET d += row
        """
        with self.driver.session(database=self.database) as session:
            session.run(query, rows=rows)

    def upsert_chunks(self, chunks: list[ChunkRecord]) -> None:
        if not chunks:
            return
        rows = [
            {
                "chunk_id": c.chunk_id,
                "doc_id": c.doc_id,
                "doc_version": c.doc_version,
                "source_uri": c.source_uri,
                "title": c.title,
                "doc_type": c.doc_type,
                "chunk_index": c.chunk_index,
                "text": c.text,
                "embed_text": c.embed_text,
                "heading_path": c.heading_path,
                "page_or_section": c.page_or_section,
                "char_start": c.char_start,
                "char_end": c.char_end,
                "token_count": c.token_count,
                "embedding_model": c.embedding_model,
                "community_id": c.community_id,
                "pagerank_global": c.pagerank_global,
                "is_active": c.is_active,
            }
            for c in chunks
        ]
        query = """
        UNWIND $rows AS row
        MERGE (c:Chunk {chunk_id: row.chunk_id})
        SET c += row
        """
        with self.driver.session(database=self.database) as session:
            for i in range(0, len(rows), 200):
                session.run(query, rows=rows[i : i + 200])

    def upsert_edges(self, edges: list[GraphEdge]) -> None:
        if not edges:
            return
        part_of = [e for e in edges if e.edge_type == "PART_OF"]
        next_chunk = [e for e in edges if e.edge_type == "NEXT_CHUNK"]
        similar_to = [e for e in edges if e.edge_type == "SIMILAR_TO"]

        with self.driver.session(database=self.database) as session:
            if part_of:
                rows = [{"source": e.source, "target": e.target} for e in part_of]
                q = """
                UNWIND $rows AS row
                MATCH (c:Chunk {chunk_id: row.source})
                MATCH (d:Document {doc_id: row.target})
                MERGE (c)-[:PART_OF]->(d)
                """
                for i in range(0, len(rows), 500):
                    session.run(q, rows=rows[i : i + 500])

            if next_chunk:
                rows = [{"source": e.source, "target": e.target, "weight": e.weight} for e in next_chunk]
                q = """
                UNWIND $rows AS row
                MATCH (a:Chunk {chunk_id: row.source})
                MATCH (b:Chunk {chunk_id: row.target})
                MERGE (a)-[r:NEXT_CHUNK]->(b)
                SET r.weight = row.weight
                """
                for i in range(0, len(rows), 500):
                    session.run(q, rows=rows[i : i + 500])

            if similar_to:
                rows = [
                    {
                        "source": e.source,
                        "target": e.target,
                        "weight": e.weight,
                        "cosine_sim": e.cosine_sim,
                        "method": e.method,
                        "is_mutual": e.is_mutual,
                        "is_cross_doc": e.is_cross_doc,
                        "embedding_model": e.embedding_model,
                        "graph_version": e.graph_version,
                    }
                    for e in similar_to
                ]
                # Store undirected canonical edge (source < target) and traverse undirectedly
                q = """
                UNWIND $rows AS row
                MATCH (a:Chunk {chunk_id: row.source})
                MATCH (b:Chunk {chunk_id: row.target})
                MERGE (a)-[r:SIMILAR_TO]-(b)
                SET r.weight = row.weight,
                    r.cosine_sim = row.cosine_sim,
                    r.method = row.method,
                    r.is_mutual = row.is_mutual,
                    r.is_cross_doc = row.is_cross_doc,
                    r.embedding_model = row.embedding_model,
                    r.graph_version = row.graph_version
                """
                for i in range(0, len(rows), 500):
                    session.run(q, rows=rows[i : i + 500])

    def update_communities(
        self,
        membership: dict[str, int],
        centroids: dict[int, str] | None = None,
        graph_version: int = 1,
    ) -> None:
        rows = [{"chunk_id": cid, "community_id": comm_id} for cid, comm_id in membership.items()]
        with self.driver.session(database=self.database) as session:
            for i in range(0, len(rows), 500):
                session.run(
                    """
                    UNWIND $rows AS row
                    MATCH (c:Chunk {chunk_id: row.chunk_id})
                    SET c.community_id = row.community_id
                    """,
                    rows=rows[i : i + 500],
                )
            if centroids:
                comm_rows = [
                    {
                        "community_id": comm_id,
                        "top_centroid_chunk_id": chunk_id,
                        "algorithm": "leiden",
                        "graph_version": graph_version,
                    }
                    for comm_id, chunk_id in centroids.items()
                ]
                session.run(
                    """
                    UNWIND $rows AS row
                    MERGE (m:Community {community_id: row.community_id})
                    SET m += row
                    """,
                    rows=comm_rows,
                )

    @staticmethod
    def _record_to_chunk(node: Any) -> ChunkRecord:
        props = dict(node)
        return ChunkRecord(
            chunk_id=props["chunk_id"],
            doc_id=props["doc_id"],
            doc_version=int(props.get("doc_version", 1)),
            source_uri=props.get("source_uri", ""),
            title=props.get("title", ""),
            doc_type=props.get("doc_type", ""),
            chunk_index=int(props.get("chunk_index", 0)),
            text=props.get("text", ""),
            embed_text=props.get("embed_text", ""),
            heading_path=props.get("heading_path", ""),
            page_or_section=props.get("page_or_section", ""),
            char_start=int(props.get("char_start", 0)),
            char_end=int(props.get("char_end", 0)),
            token_count=int(props.get("token_count", 0)),
            embedding_model=props.get("embedding_model", ""),
            community_id=props.get("community_id"),
            pagerank_global=float(props.get("pagerank_global", 0.0)),
            is_active=bool(props.get("is_active", True)),
        )

    def get_chunk(self, chunk_id: str) -> ChunkRecord | None:
        with self.driver.session(database=self.database) as session:
            rec = session.run(
                "MATCH (c:Chunk {chunk_id: $cid}) RETURN c",
                cid=chunk_id,
            ).single()
        return self._record_to_chunk(rec["c"]) if rec else None

    def get_all_chunks(self) -> list[ChunkRecord]:
        with self.driver.session(database=self.database) as session:
            rows = session.run("MATCH (c:Chunk {is_active: true}) RETURN c")
            return [self._record_to_chunk(r["c"]) for r in rows]

    def get_k_hop_subgraph(
        self,
        seed_ids: list[str],
        k: int = 2,
        edge_types: Iterable[str] = ("SIMILAR_TO", "NEXT_CHUNK"),
    ) -> nx.Graph:
        sub = nx.Graph()
        if not seed_ids:
            return sub
        rel_pattern = "|".join(sorted(set(edge_types)))
        query = f"""
        MATCH (s:Chunk)
        WHERE s.chunk_id IN $seed_ids AND s.is_active = true
        CALL (s) {{
            MATCH p = (s)-[:{rel_pattern}*0..{int(k)}]-(n:Chunk)
            WHERE n.is_active = true
            RETURN nodes(p) AS ns, relationships(p) AS rs
        }}
        WITH collect(ns) AS all_ns, collect(rs) AS all_rs
        UNWIND all_ns AS nlist
        UNWIND nlist AS n
        WITH collect(DISTINCT n) AS uniq_n, all_rs
        UNWIND all_rs AS rlist
        UNWIND rlist AS r
        WITH uniq_n, collect(DISTINCT r) AS uniq_r
        RETURN uniq_n, uniq_r
        """
        with self.driver.session(database=self.database) as session:
            rec = session.run(query, seed_ids=seed_ids).single()
            if not rec:
                return sub
            id_by_elem: dict[str, str] = {}
            for node in rec["uniq_n"]:
                cid = node["chunk_id"]
                id_by_elem[node.element_id] = cid
                sub.add_node(
                    cid,
                    doc_id=node.get("doc_id"),
                    title=node.get("title"),
                    community_id=node.get("community_id"),
                    token_count=node.get("token_count", 0),
                )
            for rel in rec["uniq_r"]:
                u = id_by_elem.get(rel.start_node.element_id)
                v = id_by_elem.get(rel.end_node.element_id)
                if u and v and u != v:
                    sub.add_edge(u, v, weight=float(rel.get("weight", 1.0)), edge_type=rel.type)
        return sub

    def to_networkx(self) -> nx.Graph:
        g = nx.Graph()
        with self.driver.session(database=self.database) as session:
            for rec in session.run("MATCH (c:Chunk {is_active: true}) RETURN c"):
                c = rec["c"]
                g.add_node(
                    c["chunk_id"],
                    node_type="Chunk",
                    doc_id=c.get("doc_id", ""),
                    title=c.get("title", ""),
                    chunk_index=c.get("chunk_index", 0),
                    community_id=c.get("community_id"),
                    token_count=c.get("token_count", 0),
                    text_preview=(c.get("text", "") or "")[:240],
                )
            for rec in session.run(
                """
                MATCH (a:Chunk {is_active: true})-[r:SIMILAR_TO|NEXT_CHUNK]-(b:Chunk {is_active: true})
                WHERE a.chunk_id < b.chunk_id
                RETURN a.chunk_id AS u, b.chunk_id AS v, type(r) AS et,
                       r.weight AS w, r.cosine_sim AS cs, r.is_mutual AS im
                """
            ):
                g.add_edge(
                    rec["u"],
                    rec["v"],
                    edge_type=rec["et"],
                    weight=float(rec["w"] or 1.0),
                    cosine_sim=rec["cs"],
                    is_mutual=bool(rec["im"]) if rec["im"] is not None else False,
                )
        return g

    def get_stats(self) -> dict[str, Any]:
        with self.driver.session(database=self.database) as session:
            doc_count = session.run("MATCH (d:Document {is_active: true}) RETURN count(d) AS c").single()["c"]
            chunk_count = session.run("MATCH (c:Chunk {is_active: true}) RETURN count(c) AS c").single()["c"]
            sem_count = session.run("MATCH ()-[r:SIMILAR_TO]-() RETURN count(DISTINCT r) AS c").single()["c"]
            comm_count = session.run(
                "MATCH (c:Chunk {is_active: true}) WHERE c.community_id IS NOT NULL "
                "RETURN count(DISTINCT c.community_id) AS c"
            ).single()["c"]
        avg_deg = (2.0 * sem_count / chunk_count) if chunk_count else 0.0
        return {
            "backend": "neo4j",
            "documents": int(doc_count),
            "chunks": int(chunk_count),
            "semantic_edges": int(sem_count),
            "avg_degree": round(avg_deg, 3),
            "communities": int(comm_count),
        }


def create_graph_store(cfg: AppConfig, fallback_to_networkx: bool = True) -> GraphStore:
    """Factory that initializes Neo4j when configured, or NetworkX locally."""
    if cfg.graph.backend == "neo4j":
        if cfg.env.neo4j_password:
            try:
                return Neo4jGraphStore(
                    uri=cfg.env.neo4j_uri,
                    username=cfg.env.neo4j_username,
                    password=cfg.env.neo4j_password,
                    database=cfg.env.neo4j_database,
                )
            except Exception as exc:
                if not fallback_to_networkx:
                    raise
                logger.warning("Neo4j unavailable (%s); falling back to NetworkX.", exc)
        else:
            if not fallback_to_networkx:
                raise ValueError("NEO4J_PASSWORD is not set in environment.")
            logger.warning("NEO4J_PASSWORD not set; falling back to NetworkX.")

    if cfg.paths.graph_pickle_path.exists():
        return NetworkXGraphStore.load(cfg.paths.graph_pickle_path)
    return NetworkXGraphStore(pickle_path=cfg.paths.graph_pickle_path)
