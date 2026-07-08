from app.domain.models import Chunk, Citation


class CitationMapper:
    """Builds citation maps from retrieved chunks.

    Each chunk gets a sequential [N] ID. The citation map is used to:
    1. Format the LLM context with numbered references.
    2. Resolve [N] markers back to page/bbox for frontend highlighting.
    """

    def build_citation_map(self, chunks: list[Chunk], title: str = "") -> dict[int, Citation]:
        """Assign sequential citation IDs to chunks.

        Returns:
            Dict mapping citation_id → Citation metadata.
        """
        citation_map: dict[int, Citation] = {}
        for i, chunk in enumerate(chunks, start=1):
            citation = Citation(
                id=i,
                chunk_id=chunk.id,
                page_num=chunk.page_num,
                heading=chunk.heading,
                bbox=chunk.bbox,
                snippet=chunk.text[:200],
                text=chunk.text,
            )
            citation_map[i] = citation
        return citation_map

    def format_context(self, chunks: list[Chunk], citation_map: dict[int, Citation]) -> str:
        """Format chunks into a numbered context string for the LLM prompt.

        Example output:
            [1] From Annual Report, section Financial Highlights, page 3:
            Revenue grew 15% year-over-year...

            [2] From Annual Report, section Revenue Breakdown, page 4:
            SaaS segment drove 60%...
        """
        parts: list[str] = []
        for i, chunk in enumerate(chunks, start=1):
            meta = chunk.metadata
            title = meta.get("title", "Document")
            heading_str = f", section {chunk.heading}" if chunk.heading else ""
            page_str = f", page {chunk.page_num}" if chunk.page_num else ""
            original = meta.get("original_text", chunk.text)
            parts.append(
                f"[{i}] From {title}{heading_str}{page_str}:\n{original}"
            )
        return "\n\n".join(parts)

    @staticmethod
    def parse_citations(answer: str, citation_map: dict[int, Citation]) -> dict[int, Citation]:
        """Filter the citation map to only those actually referenced in the answer.

        Uses word-boundary matching so [1] doesn't false-match [10] or [11].
        """
        import re
        used: dict[int, Citation] = {}
        for cid, citation in citation_map.items():
            if re.search(rf"(?<!\w)\[{cid}\](?!\w)", answer):
                used[cid] = citation
        return used
