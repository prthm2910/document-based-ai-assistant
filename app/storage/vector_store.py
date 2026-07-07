import json
import time
from uuid import UUID

import psycopg2
import psycopg2.extras
from pgvector.psycopg2 import register_vector

from app.config import settings
from app.domain.models import Chunk
from app.logging_setup import get_logger

log = get_logger("storage")


class PGVectorStore:
    """PostgreSQL + pgvector vector store.

    Uses raw SQL for transparency. Stores chunks with their embeddings
    in a NeonDB Postgres instance with the pgvector extension.
    """

    SCHEMA_SQL = """
    CREATE EXTENSION IF NOT EXISTS vector;

    CREATE TABLE IF NOT EXISTS chunks (
        id          UUID PRIMARY KEY,
        doc_id      UUID NOT NULL,
        text        TEXT NOT NULL,
        page_num    INTEGER,
        heading     TEXT,
        bbox        JSONB,
        metadata    JSONB DEFAULT '{}',
        embedding   VECTOR(%(dims)s)
    );

    CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks (doc_id);
    """

    HNSW_SQL = """
    CREATE INDEX IF NOT EXISTS idx_chunks_embedding
        ON chunks
        USING hnsw (embedding vector_cosine_ops)
        WITH (m = 16, ef_construction = 64);
    """

    SEARCH_SQL = """
    SELECT id, doc_id, text, page_num, heading, bbox, metadata,
           1 - (embedding <=> %(query)s::vector) AS similarity
    FROM chunks
    WHERE doc_id = %(doc_id)s
    ORDER BY embedding <=> %(query)s::vector
    LIMIT %(k)s;
    """

    DELETE_SQL = "DELETE FROM chunks WHERE doc_id = %(doc_id)s;"

    def __init__(self, connection_string: str | None = None):
        self._conn_str = connection_string or settings.neon_database_url
        self._conn: psycopg2.extensions.connection | None = None
        self._schema_ensured = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_chunks(self, chunks: list[Chunk], vectors: list[list[float]], doc_id: UUID) -> None:
        t0 = time.perf_counter()
        self._ensure_ready()
        conn = self._get_conn()
        with conn.cursor() as cur:
            psycopg2.extras.execute_values(
                cur,
                """
                INSERT INTO chunks (id, doc_id, text, page_num, heading, bbox, metadata, embedding)
                VALUES %s
                ON CONFLICT (id) DO NOTHING
                """,
                [
                    (
                        str(c.id), str(c.doc_id), c.text,
                        c.page_num, c.heading,
                        json.dumps(c.bbox) if c.bbox else None,
                        json.dumps(c.metadata) if c.metadata else None,
                        vec,
                    )
                    for c, vec in zip(chunks, vectors)
                ],
                template="(%s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::vector)",
            )
        conn.commit()
        elapsed = int((time.perf_counter() - t0) * 1000)
        log.debug("Stored %d chunks in %dms (doc_id=%s)", len(chunks), elapsed, str(doc_id)[:8])

    def similarity_search(self, vector: list[float], k: int, doc_id: UUID | None = None) -> list[Chunk]:
        t0 = time.perf_counter()
        self._ensure_ready()
        conn = self._get_conn()
        with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
            cur.execute(
                self.SEARCH_SQL,
                {"query": vector, "doc_id": str(doc_id), "k": k},
            )
            rows = cur.fetchall()

        elapsed = int((time.perf_counter() - t0) * 1000)
        log.debug("Search returned %d results in %dms (doc_id=%s)", len(rows), elapsed, str(doc_id)[:8])
        return [
            Chunk(
                id=UUID(row["id"]),
                doc_id=UUID(row["doc_id"]),
                text=row["text"],
                page_num=row["page_num"],
                heading=row["heading"],
                bbox=json.loads(row["bbox"]) if isinstance(row.get("bbox"), str) else row.get("bbox"),
                metadata=row.get("metadata", {}) or {},
            )
            for row in rows
        ]

    def delete_document(self, doc_id: UUID) -> None:
        t0 = time.perf_counter()
        self._ensure_ready()
        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(self.DELETE_SQL, {"doc_id": str(doc_id)})
        conn.commit()
        log.debug("Deleted doc_id=%s in %dms", str(doc_id)[:8], int((time.perf_counter() - t0) * 1000))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_conn(self) -> psycopg2.extensions.connection:
        if self._conn is None or self._conn.closed:
            self._conn = psycopg2.connect(self._conn_str)
            register_vector(self._conn)
        return self._conn

    def _ensure_ready(self) -> None:
        """Lazily connect and ensure schema exists on first operation."""
        if not self._conn_str:
            log.error("NEON_DATABASE_URL not configured")
            raise ValueError(
                "NEON_DATABASE_URL not configured. "
                "Set it in .env or environment variables."
            )
        if not self._schema_ensured:
            log.info("Initializing NeonDB schema (first connection)")
            self._ensure_schema()
            self._schema_ensured = True
            log.info("NeonDB schema ready")

    def _ensure_schema(self) -> None:
        """Create the vector extension, table, and indexes if they don't exist yet.

        Idempotent — safe to call on every startup. Data survives restarts.
        register_vector() requires the extension to exist first, so we
        connect, create the extension, close, then re-connect with
        register_vector on the next _get_conn() call.
        """
        raw_conn = psycopg2.connect(self._conn_str)
        raw_conn.autocommit = True
        with raw_conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        raw_conn.close()
        self._conn = None  # force re-connect with register_vector

        conn = self._get_conn()
        with conn.cursor() as cur:
            cur.execute(self.SCHEMA_SQL, {"dims": settings.embedding_dimensions})
        conn.commit()
        # Create HNSW index (only once)
        with conn.cursor() as cur:
            cur.execute(self.HNSW_SQL)
        conn.commit()
