from uuid import UUID

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from app.domain.models import Chunk
from app.logging_setup import get_logger

log = get_logger("ingestion")


class LangChainSectionChunker:
    """Splits markdown documents by heading then recursively by paragraph.

    Strategy:
        1. Split at `#` / `##` / `###` markdown headings → sections.
        2. Recursively split each section at paragraph boundaries.
        3. Prepend document context to each chunk so embeddings are
           self-contained and interpretable without the full doc.

    Each chunk carries its section heading, page number, and optional
    bounding box metadata for citation support.
    """

    def __init__(self, chunk_size: int = 512, overlap: int = 48):
        self._heading_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=[("#", "header"), ("##", "section"), ("###", "subsection")],
        )
        self._text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            separators=["\n\n", "\n", " ", ""],
            add_start_index=True,
        )

    def chunk(self, markdown_text: str, doc_metadata: dict) -> list[Chunk]:
        sections = self._heading_splitter.split_text(markdown_text)
        langchain_docs = self._text_splitter.split_documents(sections)

        title = doc_metadata.get("title", "Document")
        doc_id = doc_metadata["doc_id"]
        page_texts: dict[int, str] = doc_metadata.get("page_texts", {})
        page_items: dict[int, list[dict]] = doc_metadata.get("page_items", {})

        chunks: list[Chunk] = []
        for lc_doc in langchain_docs:
            # Resolve heading from any heading level (H1 = "header", H2 = "section", H3 = "subsection")
            heading = (
                lc_doc.metadata.get("subsection")
                or lc_doc.metadata.get("section")
                or lc_doc.metadata.get("header")
                or ""
            )

            # Determine page number via text fingerprint match
            page_num = self._resolve_page(lc_doc.page_content, page_texts)

            # Find bounding box for citation highlighting
            bbox = self._resolve_bbox(lc_doc.page_content, page_items.get(page_num, []))

            # Prepend context so the chunk is self-explanatory when embedded
            contextualized = (
                f"From {title}, section {heading}:\n{lc_doc.page_content}"
                if heading
                else f"From {title}:\n{lc_doc.page_content}"
            )

            chunks.append(Chunk(
                doc_id=doc_id,
                text=contextualized,
                page_num=page_num,
                heading=heading,
                bbox=bbox,
                metadata={
                    **lc_doc.metadata,
                    "title": title,
                    "original_text": lc_doc.page_content,
                    "chunk_index": len(chunks),
                },
            ))

        total_chars = sum(len(c.text) for c in chunks)
        avg = total_chars // len(chunks) if chunks else 0
        log.debug(
            "Chunked into %d chunks (avg %d chars, total %d chars, %d headings resolved)",
            len(chunks), avg, total_chars,
            sum(1 for c in chunks if c.heading),
        )
        return chunks

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_page(chunk_text: str, page_texts: dict[int, str]) -> int | None:
        """Find which page a chunk belongs to by matching its start against page text."""
        prefix = chunk_text.strip()[:80].strip()
        if not prefix:
            return None
        for page_num, text in page_texts.items():
            if prefix in text:
                return page_num
        # Fallback: try the first line
        first_line = chunk_text.split("\n")[0].strip()
        if first_line:
            for page_num, text in page_texts.items():
                if first_line in text:
                    return page_num
        return None

    @staticmethod
    def _resolve_bbox(
        chunk_text: str, text_items: list[dict]
    ) -> list[float] | None:
        """Find the bounding box of the first text item matching the chunk start."""
        fingerprint = chunk_text.strip()[:50].strip().lower()
        if not fingerprint or not text_items:
            return None
        for item in text_items:
            item_text = item.get("text", "").strip().lower()
            if item_text and (fingerprint.startswith(item_text) or item_text.startswith(fingerprint)):
                return [item["x"], item["y"], item["w"], item["h"]]
        # Return the first item's bbox as a rough approximation
        first = text_items[0]
        return [first["x"], first["y"], first["w"], first["h"]]
