"""Centralized logging configuration for the RAG application.

Usage:
    from app.logging_setup import logger
    logger.info("Parsed %d pages", page_count)

Log levels:
    - INFO  : pipeline steps, ingestion, retrieval, generation
    - WARN  : slow operations, retries, non-critical failures
    - ERROR : document parsing failures, API errors, DB errors
"""

import logging
import os
import sys

# ── Formatter ────────────────────────────────────────────────────

_FORMAT = "[%(asctime)s] [%(levelname)-5s] [%(name)s] %(message)s"
_DATE_FMT = "%Y-%m-%d %H:%M:%S"

_formatter = logging.Formatter(_FORMAT, datefmt=_DATE_FMT)

# ── Console handler ──────────────────────────────────────────────

_console = logging.StreamHandler(sys.stdout)
_console.setFormatter(_formatter)

# ── Root logger ──────────────────────────────────────────────────

_root = logging.getLogger()
_root.setLevel(logging.DEBUG)
_root.addHandler(_console)

# Suppress LiteParse Rust-native log lines
os.environ.setdefault("RUST_LOG", "error")

# ── Suppress noisy third-party loggers ──────────────────────────

_quiet = logging.WARNING  # suppress DEBUG + INFO from these

for name in [
    "liteparse",          # "[liteparse] extract: 123ms" lines
    "httpx",              # HTTP request traces
    "httpcore",           # HTTP connection traces
    "urllib3",            # HTTP traces
    "grpc",               # gRPC chatter
    "gradio",             # Gradio queue + routing logs
    "langsmith",          # LangChain tracing
    "langchain",          # LangChain internals
    "openai",             # OpenAI/NVIDIA client traces
    "openai._base_client",
    "anyio",              # Async IO traces
    "asyncio",            # Async event loop (Using proactor: IocpProactor)
    "starlette",          # FastAPI access logs (handled by uvicorn)
    "uvicorn.access",     # Access logs — we use our own
    "PIL",                # Image library
    "matplotlib",         # Plotting
]:
    logging.getLogger(name).setLevel(_quiet)

# ── Convenience accessor ────────────────────────────────────────


def get_logger(name: str) -> logging.Logger:
    """Get a logger by short name.

    Usage:
        from app.logging_setup import get_logger
        log = get_logger("ingestion")
    """
    return logging.getLogger(name)
