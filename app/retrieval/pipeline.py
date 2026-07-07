from typing import Generator
from uuid import UUID

from app.domain.models import QueryResult
from app.embedding.nvidia import NvidiaEmbedder
from app.generation.nvidia_llm import NvidiaLLMProvider
from app.logging_setup import get_logger
from app.retrieval.citation import CitationMapper
from app.storage.vector_store import PGVectorStore

log = get_logger("retrieval")


class RetrievalPipeline:
    """Orchestrates the retrieval + generation flow for a single user query.

    Only citations that the LLM actually references with [N] markers are
    returned — unreferenced chunks are filtered out.
    """

    def __init__(
        self,
        embedder: NvidiaEmbedder,
        store: PGVectorStore,
        llm: NvidiaLLMProvider,
        citation_mapper: CitationMapper,
        top_k: int = 10,
    ):
        self._embedder = embedder
        self._store = store
        self._llm = llm
        self._citation_mapper = citation_mapper
        self._top_k = top_k

    def run(
        self,
        query: str,
        doc_id: UUID,
        chat_history: list[dict] | None = None,
    ) -> QueryResult:
        """Execute a full retrieval + generation cycle."""
        query_vector = self._embedder.embed(query)
        chunks = self._store.similarity_search(query_vector, self._top_k, doc_id)
        citation_map = self._citation_mapper.build_citation_map(chunks)
        context_str = self._citation_mapper.format_context(chunks, citation_map)
        answer = self._llm.generate(query, context_str, chat_history)

        used_citations = self._citation_mapper.parse_citations(answer, citation_map)
        log.info(
            "Retrieval complete: query=%s, results=%d, citations_retrieved=%d, citations_used=%d, answer_len=%d",
            query[:60], len(chunks), len(citation_map), len(used_citations), len(answer),
        )
        return QueryResult(
            answer=answer,
            citations=list(used_citations.values()),
        )

    def stream(
        self,
        query: str,
        doc_id: UUID,
        chat_history: list[dict] | None = None,
    ) -> Generator[str | QueryResult, None, None]:
        """Stream the answer tokens, then yield the final QueryResult."""
        query_vector = self._embedder.embed(query)
        chunks = self._store.similarity_search(query_vector, self._top_k, doc_id)
        citation_map = self._citation_mapper.build_citation_map(chunks)
        context_str = self._citation_mapper.format_context(chunks, citation_map)

        log.debug(
            "Stream starting: query=%s, doc_id=%s, results=%d, context=%d chars",
            query[:60], str(doc_id)[:8], len(chunks), len(context_str),
        )

        answer_parts: list[str] = []
        for token in self._llm.stream(query, context_str, chat_history):
            answer_parts.append(token)
            yield token

        answer = "".join(answer_parts)
        used_citations = self._citation_mapper.parse_citations(answer, citation_map)
        log.info(
            "Stream complete: answer=%d chars, citations_retrieved=%d, citations_used=%d",
            len(answer), len(citation_map), len(used_citations),
        )
        yield QueryResult(answer=answer, citations=list(used_citations.values()))
