<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://img.shields.io/badge/Document_Based_AI_Assistant-Real--Time_RAG_Q%26A-7C3AED?style=for-the-badge&logo=python&logoColor=white&labelColor=1E1B4B">
    <img alt="Document Based AI Assistant" src="https://img.shields.io/badge/Document_Based_AI_Assistant-Real--Time_RAG_Q%26A-7C3AED?style=for-the-badge&logo=python&logoColor=white&labelColor=ECE9FE" width="600">
  </picture>
</p>

<p align="center">
  <b>Upload a PDF -> Ask questions -> Get citation-grounded answers in real-time</b>
</p>

<p align="center">
  <a href="#-architecture"><img src="https://img.shields.io/badge/Architecture-8B5CF6?style=flat-square" alt="Architecture"></a>
  <a href="#-quick-start"><img src="https://img.shields.io/badge/Quick_Start-10B981?style=flat-square" alt="Quick Start"></a>
  <a href="#-how-it-works"><img src="https://img.shields.io/badge/How_It_Works-3B82F6?style=flat-square" alt="How It Works"></a>
  <a href="#-tech-stack"><img src="https://img.shields.io/badge/Tech_Stack-F59E0B?style=flat-square" alt="Tech Stack"></a>
  <a href="#-project-structure"><img src="https://img.shields.io/badge/Project_Structure-EC4899?style=flat-square" alt="Project Structure"></a>
</p>

---

## Overview

This is a **full-stack Retrieval-Augmented Generation (RAG)** application that turns uploaded PDFs into interactive Q&A documents. Ask questions in natural language -- the system retrieves relevant passages, streams an LLM-generated answer, and shows **clickable citations** that jump directly to the source.

```
+-----------------------------------------------------------------------+
|                                                                       |
|   [PDF] Upload  -->  [Parse & Chunk]  -->  [Embed & Store]           |
|                                                  |                    |
|   [Ask Question] -->  [Semantic Search] -->  [LLM Answer]             |
|                                                  |                    |
|               [Answer + Clickable Citations]                          |
|                                                                       |
+-----------------------------------------------------------------------+
```

---

## Architecture

```
+---------------------------------------------------------------------+
|                        APPLICATION LAYER                             |
|                                                                      |
|  +-------------+   +-----------+   +-----------+   +--------------+  |
|  |   Input     |   |   Store   |   |   Query   |   |  Generate    |  |
|  |             |   |           |   |           |   |              |  |
|  | LiteParse   |   |  pgvector |   | Semantic  |   |  NVIDIA NIM  |  |
|  |  (Parser)   |   |  (NeonDB) |   | Pipeline  |   |  Llama 3.1   |  |
|  |             |   |           |   |           |   |              |  |
|  | LangChain   |   |  Raw SQL  |   | Citation  |   |  Streaming   |  |
|  |  Chunker    |   |  HNSW idx |   |  Mapper   |   |  via SSE     |  |
|  +------+------+   +-----+-----+   +-----+-----+   +------+-------+  |
|         |                |               |                   |        |
|         +----------------+---------------+-------------------+        |
|                              |                                        |
|                Factory wires everything (DI)                          |
+---------------------------------------------------------------------+
           |                        |
           v                        v
+------------------------+  +-------------------------------+
|     FastAPI            |  |     Gradio UI                 |
|     (port 8000)        |  |     (port 7860)               |
|                        |  |                               |
|  POST /upload          |  |  Upload panel                 |
|  POST /chat/stream      |  |  Chat with streaming          |
|  GET /documents        |  |  Document sidebar             |
|  DELETE /documents     |  |  Citation pills + highlight   |
+------------------------+  +-------------------------------+
```

### Data Flow at a Glance

<table>
<tr>
<th>Ingestion</th>
<th>Query to Answer</th>
</tr>
<tr>
<td>

```
PDF Upload
    |
    v
LiteParse (Markdown + bbox)
    |
    v
LangChain Splitter
(Headings -> Recursive -> 512/48)
    |
    v
Contextual Prepending
"From [title], section [heading]:"
    |
    v
NVIDIA Embed (batch - 1 call)
    |
    v
pgvector INSERT + HNSW index
    |
    v
[Ready!]
```

</td>
<td>

```
User Question
    |
    v
NVIDIA Embed Query
    |
    v
pgvector Cosine Search (top-10)
    |
    v
Build Context with [1]...[N]
    |
    v
NVIDIA NIM Stream (SSE)
    |
    v
Gradio Renders Answer + Citation Pills
    |
    v
Click Pill -> Sidebar Scroll + Highlight
```

</td>
</tr>
</table>

---

## Quick Start

### Prerequisites

| Requirement | Detail |
|---|---|
| **Python** | `>= 3.13` |
| **NVIDIA NIM** | [Get API Key](https://build.nvidia.com) -- LLM inference + embeddings |
| **NeonDB** | [Get Database](https://console.neon.tech) -- PostgreSQL + pgvector |

### Setup

```bash
# 1. Clone & enter
git clone <repo-url>
cd e2m

# 2. Configure environment
cp .env.example .env
# Edit .env with your API keys (NVIDIA + NeonDB)

# 3. Install dependencies
pip install -e .

# 4. Start the API (Terminal 1)
python run_api.py         # -> http://localhost:8000

# 5. Start the UI (Terminal 2)
python run_ui.py          # -> http://localhost:7860
```

### Usage

```
http://localhost:7860
      |
      v
+-----------------------------+
|  1. Upload PDF (up to 10MB) |
|                             |
|  2. Wait for "Ready!"       |
|     (~1-3 seconds)          |
|                             |
|  3. Ask questions in chat   |
|     (answers stream live)   |
|                             |
|  4. Click [1] [2] [N] pills |
|     -> jumps to source in   |
|       sidebar + highlighted |
+-----------------------------+
```

---

## How It Works

### Chunking Strategy

```
Document
    |
    v
+--------------------------------------------------+
| 1. MarkdownHeaderTextSplitter                     |
|    Splits at H1, H2, H3 heading levels                  |
|    Output: sections with heading metadata         |
+------------------------+-------------------------+
                         |
                         v
+--------------------------------------------------+
| 2. RecursiveCharacterTextSplitter                 |
|    Paragraph -> Line -> Sentence                  |
|    512 tokens per chunk, 48 token overlap         |
+------------------------+-------------------------+
                         |
                         v
+--------------------------------------------------+
| 3. Contextual chunk prepend    |
|    "From [title], section [heading]:"             |
|    -> Chunks are self-explanatory when embedded   |
+--------------------------------------------------+
```

### Retrieval Pipeline

```
+----------+    +----------+    +------------+    +----------+
|  User    |    |  NVIDIA  |    |  pgvector  |    |  NVIDIA  |
|  Query   |--> |  Embed   |--> |  Cosine    |--> |  NIM     |
|          |    |          |    |  Search    |    |  Stream  |
+----------+    +----------+    +------------+    +----------+
                                    |
                                    v
                            +-------------------+
                            |  Top-10 Chunks    |
                            |  + Metadata       |
                            |  + [N] Markers    |
                            +-------------------+
```

### Citation Flow

```
LiteParse bbox
    | per text item
    v
Stored per chunk
    |
    v
LLM outputs [1] [2] markers
    |
    v
Frontend renders clickable pills
    |
    v
Click -> sidebar scrollToChunk() + yellow highlight
```

---

## Tech Stack

| Layer | Choice | Why |
|---|---|---|
| **Parser** | [LiteParse](https://developers.llamaindex.ai/liteparse/) | Fast local Rust parser, bounding boxes per text item for precise citations |
| **Chunking** | LangChain `MarkdownHeaderTextSplitter` + `RecursiveCharacterTextSplitter` | Reliable for nested headings + malformed Markdown |
| **Embeddings** | NVIDIA nv-embedqa-e5-v5 | 1024-dim, batch API |
| **Vector DB** | NeonDB + pgvector | Serverless, free tier, HNSW index for fast similarity search |
| **LLM** | NVIDIA NIM (`meta/llama-3.1-70b-instruct`) | OpenAI-compatible, streaming, generous free credits |
| **API** | FastAPI | Async, SSE streaming, auto-generated docs |
| **Frontend** | Gradio | Python-native, HTML sidebar with citation highlighting |

> **Why LangChain for chunking only?**
>
> LangChain's splitters are reliable for mechanical splitting (headings, nesting, malformed Markdown). Everything else -- entity extraction, retrieval orchestration, citation mapping, streaming -- is plain classes without abstract base classes. Every component is **swappable** without touching the rest of the system.

---

## Project Structure

```
.\
+--- main.py                     # Entry point
+--- run_api.py                  # FastAPI on :8000
+--- run_ui.py                   # Gradio on :7860
+--- pyproject.toml              # Dependencies
+--- .env.example                # API keys template
|
+--- app/
|   +--- config.py               # Pydantic settings (from env)
|   +--- logging_setup.py        # Log config
|   |
|   +--- domain/                 # DTOs (Pydantic models)
|   |   +--- models.py           # Chunk, Document, Citation, QueryResult
|   |
|   |
|   +--- ingestion/              # Parse & Chunk
|   |   +--- parser.py           # LiteParseParser
|   |   +--- chunker.py          # LangChainSectionChunker
|   |
|   +--- embedding/              # Embeddings
|   |   +--- nvidia.py           # NvidiaEmbedder
|   |
|   +--- storage/                # Vector Storage
|   |   +--- vector_store.py     # PGVectorStore (raw SQL)
|   |
|   +--- retrieval/              # Search
|   |   +--- pipeline.py         # RetrievalPipeline
|   |   +--- citation.py         # CitationMapper
|   |
|   +--- generation/             # LLM
|   |   +--- nvidia_llm.py       # NvidiaLLMProvider
|   |
|   +--- pipeline/               # Orchestration
|   |   +--- factory.py          # Composition root (DI)
|   |   +--- ingestion.py        # IngestionPipeline (Template Method)
|   |
|   +--- api/                    # FastAPI Routes
|   |   +--- routes.py           # /upload, /chat/stream, /documents
|   |
|   +--- frontend/               # Gradio UI
|       +--- gradio_app.py       # Chat + Sidebar + Citations
|
```

---

## Design Patterns

| Pattern | Where | Benefit |
|---|---|---|
| N/A | Interfaces removed — single-track design |
| **Template Method** | `IngestionPipeline.run()` = parse -> chunk -> embed -> store | Consistent pipeline, swappable steps |
| **Factory** | `pipeline/factory.py` (composition root) | Single place wiring all dependencies |
| **DTO** | `domain/models.py` (Pydantic) | Type-safe data across all layers |
| **DI** | All classes receive dependencies via constructor | Testable with mocks, no hidden imports |

---

## For Developers

### One-liner Setup

```bash
cp .env.example .env    # Edit with your keys
pip install -e .        # Install
python run_api.py &     # Terminal 1: API
python run_ui.py        # Terminal 2: UI
```

### Environment Variables

| Variable | Description |
|---|---|
| `NVIDIA_API_KEY` | LLM inference key |
| `GOOGLE_API_KEY` | (Optional) Gemini API key — currently unused |
| `NEON_DATABASE_URL` | PostgreSQL + pgvector connection string |
| `CHUNK_SIZE` | Token limit per chunk (default: 512) |
| `CHUNK_OVERLAP` | Overlap between chunks (default: 48) |
| `RETRIEVAL_TOP_K` | Chunks retrieved per query (default: 10) |
| `EMBEDDING_DIMENSIONS` | Vector dimensions (default: 1024, fixed by model) |

---

<p align="center">
  <b>Built with</b><br>
  <img src="https://img.shields.io/badge/Python-3.13+-blue?logo=python" alt="Python 3.13+">
  <img src="https://img.shields.io/badge/LiteParse-Rust-FF6F00?logo=rust" alt="LiteParse">
  <img src="https://img.shields.io/badge/FastAPI-Async-009688?logo=fastapi" alt="FastAPI">
  <img src="https://img.shields.io/badge/NeonDB-pgvector-00E599?logo=postgresql" alt="NeonDB pgvector">
  <img src="https://img.shields.io/badge/NVIDIA_NIM-Llama_3.1_70B-76B900?logo=nvidia" alt="NVIDIA NIM">
  <img src="https://img.shields.io/badge/Gradio-UI-FB7185?logo=gradio" alt="Gradio">
  <br><br>
  <i>Upload. Ask. Get cited answers.</i>
</p>
