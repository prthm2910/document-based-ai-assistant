import json
import time
from uuid import UUID

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

# Logging must be imported first to suppress LiteParse Rust noise
from app.logging_setup import get_logger  # noqa: E402

from pydantic import BaseModel

from app.pipeline.factory import create_ingestion_pipeline, create_retrieval_pipeline, get_store

log = get_logger("api")

app = FastAPI(title="E2M RAG API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory document registry ──────────────────────────────────

_documents: dict[UUID, dict] = {}
_ingestion = create_ingestion_pipeline()
_retrieval = create_retrieval_pipeline()


# ── Request models ───────────────────────────────────────────────

class ChatRequest(BaseModel):
    doc_id: str
    message: str


# ── Endpoints ────────────────────────────────────────────────────


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload a document and ingest it into the vector store."""
    t0 = time.perf_counter()
    file_bytes = await file.read()
    log.info(
        "POST /upload: filename=%s, size=%d bytes",
        file.filename, len(file_bytes),
    )

    try:
        doc = _ingestion.run(file_bytes, file.filename or "document.pdf")
    except ValueError as exc:
        log.error("Upload failed for %s: %s", file.filename, exc)
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    _documents[doc.id] = doc.model_dump()
    elapsed = int((time.perf_counter() - t0) * 1000)
    log.info(
        "Upload complete: doc_id=%s, %d pages, %d chunks in %dms",
        str(doc.id)[:8], doc.page_count, doc.chunk_count, elapsed,
    )
    return doc.model_dump()


@app.post("/chat/stream")
async def chat_stream(body: ChatRequest):
    """Stream an answer using SSE."""
    t0 = time.perf_counter()
    try:
        uid = UUID(body.doc_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid doc_id") from exc

    if uid not in _documents:
        raise HTTPException(status_code=404, detail="Document not found")

    log.info(
        "POST /chat/stream: doc_id=%s, query=%s",
        body.doc_id[:8], body.message[:60],
    )

    async def event_stream():
        result = None
        for event in _retrieval.stream(body.message, uid):
            if isinstance(event, str):
                yield f"data: {json.dumps({'token': event})}\n\n"
            else:
                result = event

        if result:
            yield f"data: {json.dumps({'citations': [c.model_dump() for c in result.citations]})}\n\n"
        yield "data: [DONE]\n\n"

        elapsed = int((time.perf_counter() - t0) * 1000)
        log.info("Chat stream finished in %dms", elapsed)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )



@app.get("/documents")
async def list_documents():
    """List all ingested documents."""
    return [doc.model_dump() if hasattr(doc, "model_dump") else doc for doc in _documents.values()]


@app.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    """Delete a document and its chunks."""
    try:
        uid = UUID(doc_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid doc_id") from exc

    if uid not in _documents:
        raise HTTPException(status_code=404, detail="Document not found")

    get_store().delete_document(uid)
    del _documents[uid]
    return {"status": "deleted", "doc_id": doc_id}
