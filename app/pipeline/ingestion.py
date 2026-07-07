import time
from uuid import uuid4

from app.domain.models import Document
from app.embedding.nvidia import NvidiaEmbedder
from app.ingestion.chunker import LangChainSectionChunker
from app.ingestion.parser import DocumentParser
from app.logging_setup import get_logger
from app.storage.vector_store import PGVectorStore

log = get_logger("pipeline")


class IngestionPipeline:
    """Orchestrates document ingestion: parse -> chunk -> embed -> store."""

    def __init__(
        self,
        parser: DocumentParser,
        chunker: LangChainSectionChunker,
        embedder: NvidiaEmbedder,
        store: PGVectorStore,
    ):
        self._parser = parser
        self._chunker = chunker
        self._embedder = embedder
        self._store = store

    def run(self, file_bytes: bytes, filename: str) -> Document:
        """Ingest a PDF file and return its document metadata."""
        t0 = time.perf_counter()
        doc_id = uuid4()
        log.info("Starting ingestion: filename=%s, size=%d bytes", filename, len(file_bytes))

        # 1. Validate + parse
        self._parser.validate(file_bytes, filename)
        parse_result = self._parser.parse(file_bytes, filename)

        # Build page lookup maps for the chunker
        page_texts: dict[int, str] = {}
        page_items: dict[int, list[dict]] = {}
        for page in parse_result.pages:
            page_texts[page["page_num"]] = page["text"]
            page_items[page["page_num"]] = page["text_items"]

        # 2. Chunk
        chunks = self._chunker.chunk(
            parse_result.full_text,
            {
                "doc_id": doc_id,
                "title": filename,
                "page_texts": page_texts,
                "page_items": page_items,
            },
        )

        if not chunks:
            elapsed = int((time.perf_counter() - t0) * 1000)
            log.error("Ingestion failed: no chunks produced (took %dms)", elapsed)
            raise ValueError("No text could be extracted from this document.")

        # 3. Batch embed
        texts_to_embed = [c.text for c in chunks]
        vectors = self._embedder.embed_batch(texts_to_embed)

        # 4. Store
        self._store.add_chunks(chunks, vectors, doc_id)

        elapsed = int((time.perf_counter() - t0) * 1000)
        log.info(
            "Ingestion complete: %d pages, %d chunks in %dms (%.1f pages/sec, file=%s)",
            parse_result.page_count, len(chunks), elapsed,
            parse_result.page_count / (elapsed / 1000) if elapsed > 0 else 0,
            filename,
        )

        return Document(
            id=doc_id,
            title=filename,
            filename=filename,
            page_count=parse_result.page_count,
            chunk_count=len(chunks),
            pages=parse_result.pages,
        )
