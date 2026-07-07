import time

from openai import OpenAI

from app.config import settings
from app.logging_setup import get_logger

log = get_logger("ingestion")


class NvidiaEmbedder:
    """Generates embeddings via NVIDIA NIM (nv-embedqa-e5-v5).

    Asymmetric model — uses different input_type for queries vs documents.
    Output: 1024-dimensional normalized vectors.
    """

    def __init__(self):
        self._client = OpenAI(
            base_url=settings.nvidia_base_url,
            api_key=settings.nvidia_api_key,
        )
        self._model = "nvidia/nv-embedqa-e5-v5"

    def embed(self, text: str) -> list[float]:
        """Embed a single text string (query mode)."""
        t0 = time.perf_counter()
        response = self._client.embeddings.create(
            model=self._model,
            input=[text],
            extra_body={"input_type": "query"},
        )
        vec = response.data[0].embedding
        log.debug("Query embed: %d dims in %dms", len(vec), int((time.perf_counter() - t0) * 1000))
        return vec

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts (document/passage mode)."""
        t0 = time.perf_counter()
        response = self._client.embeddings.create(
            model=self._model,
            input=texts,
            extra_body={"input_type": "passage"},
        )
        vectors = [d.embedding for d in sorted(response.data, key=lambda x: x.index)]
        elapsed = int((time.perf_counter() - t0) * 1000)
        log.debug(
            "Batch embed: %d texts -> %d vectors x %dd in %dms",
            len(texts), len(vectors), len(vectors[0]) if vectors else 0, elapsed,
        )
        return vectors
