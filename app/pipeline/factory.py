"""Composition root — wires all dependencies.

Single place to configure which implementations are used. To swap a component
(e.g. Chroma instead of PGVector), change only this file.
"""

from functools import lru_cache

from app.config import settings
from app.embedding.nvidia import NvidiaEmbedder
from app.generation.nvidia_llm import NvidiaLLMProvider
from app.ingestion.chunker import LangChainSectionChunker
from app.ingestion.parser import DocumentParser
from app.pipeline.ingestion import IngestionPipeline
from app.retrieval.citation import CitationMapper
from app.retrieval.pipeline import RetrievalPipeline
from app.storage.vector_store import PGVectorStore


@lru_cache(maxsize=1)
def get_parser() -> DocumentParser:
    return DocumentParser(dpi=settings.liteparse_dpi)


@lru_cache(maxsize=1)
def get_chunker() -> LangChainSectionChunker:
    return LangChainSectionChunker(
        chunk_size=settings.chunk_size,
        overlap=settings.chunk_overlap,
    )


@lru_cache(maxsize=1)
def get_embedder() -> NvidiaEmbedder:
    return NvidiaEmbedder()


@lru_cache(maxsize=1)
def get_store() -> PGVectorStore:
    return PGVectorStore()


@lru_cache(maxsize=1)
def get_llm() -> NvidiaLLMProvider:
    return NvidiaLLMProvider()


@lru_cache(maxsize=1)
def get_citation_mapper() -> CitationMapper:
    return CitationMapper()


# ── Pipelines ────────────────────────────────────────────────────


def create_ingestion_pipeline() -> IngestionPipeline:
    """Build a fully wired ingestion pipeline."""
    return IngestionPipeline(
        parser=get_parser(),
        chunker=get_chunker(),
        embedder=get_embedder(),
        store=get_store(),
    )


def create_retrieval_pipeline() -> RetrievalPipeline:
    """Build a fully wired retrieval pipeline."""
    return RetrievalPipeline(
        embedder=get_embedder(),
        store=get_store(),
        llm=get_llm(),
        citation_mapper=get_citation_mapper(),
        top_k=settings.retrieval_top_k,
    )
