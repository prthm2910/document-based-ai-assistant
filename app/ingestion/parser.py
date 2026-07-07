import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from liteparse import LiteParse

from app.logging_setup import get_logger

log = get_logger("ingestion")


@dataclass
class ParseResult:
    """Structured output from document parsing."""

    full_text: str
    """Cleaned, normalized text of the entire document."""

    pages: list[dict]
    """Per-page data: [{page_num, text, text_items: [{text, x, y, w, h}]}]."""

    page_count: int

    source: str = ""
    """Original filename or source label."""


class DocumentParser:
    """Parses uploaded documents into structured text.

    Supported formats:
      - PDF, DOC, DOCX → LiteParse (Rust engine, bounding boxes)
      - TXT           → direct read (no bounding boxes)

    All output text is cleaned: Unicode normalized, control characters
    stripped, whitespace standardized.
    """

    MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB
    SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".doc", ".docx"}

    def __init__(self, dpi: int = 150, ocr_enabled: bool = False):
        self._liteparse = LiteParse(
            output_format="json",
            dpi=dpi,
            ocr_enabled=ocr_enabled,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def validate(self, file_bytes: bytes, filename: str) -> None:
        """Validate file type and size before parsing."""
        ext = Path(filename).suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type '{ext}'. "
                f"Supported: {', '.join(sorted(self.SUPPORTED_EXTENSIONS))}"
            )
        if len(file_bytes) > self.MAX_FILE_SIZE:
            raise ValueError(
                f"File exceeds maximum size of {self.MAX_FILE_SIZE // (1024*1024)} MB."
            )

    def parse(self, file_bytes: bytes, filename: str | None = None) -> ParseResult:
        """Parse a document from raw bytes.

        Routes to the correct internal parser based on file extension.
        """
        ext = Path(filename).suffix.lower() if filename else ".pdf"

        if ext == ".txt":
            log.debug("Parsing TXT: %s (%d bytes)", filename or "unknown", len(file_bytes))
            return self._parse_txt(file_bytes, source=filename or "document.txt")
        else:
            log.debug("Parsing document: %s (%d bytes, ext=%s)", filename or "unknown", len(file_bytes), ext)
            return self._parse_via_liteparse(file_bytes, source=filename or "document")

    # ------------------------------------------------------------------
    # LiteParse (PDF, DOC, DOCX)
    # ------------------------------------------------------------------

    def _parse_via_liteparse(self, file_bytes: bytes, source: str) -> ParseResult:
        try:
            result = self._liteparse.parse(file_bytes)
        except Exception as exc:
            log.error("LiteParse failed for %s: %s", source, exc)
            raise ValueError(f"Failed to parse document: {exc}") from exc

        pages = []
        for page in result.pages:
            text_items = [
                {
                    "text": item.text,
                    "x": item.x,
                    "y": item.y,
                    "w": item.width,
                    "h": item.height,
                }
                for item in page.text_items
            ]
            pages.append({
                "page_num": page.page_num,
                "text": self._clean_text(page.text),
                "text_items": text_items,
            })

        n_chars = len(self._clean_text(result.text))
        log.debug(
            "Parse complete: %d pages, %d chars, %d text items (source=%s)",
            len(pages), n_chars, sum(len(p["text_items"]) for p in pages), source,
        )
        return ParseResult(
            full_text=self._clean_text(result.text),
            pages=pages,
            page_count=len(pages),
            source=source,
        )

    # ------------------------------------------------------------------
    # TXT — direct read (no bbox, single "page")
    # ------------------------------------------------------------------

    def _parse_txt(self, file_bytes: bytes, source: str) -> ParseResult:
        try:
            text = file_bytes.decode("utf-8")
        except UnicodeDecodeError:
            try:
                text = file_bytes.decode("latin-1")
            except Exception as exc:
                raise ValueError(
                    "Could not decode text file as UTF-8 or Latin-1."
                ) from exc

        text = self._clean_text(text)
        pages = [
            {
                "page_num": 1,
                "text": text,
                "text_items": [],  # no bounding boxes for plain text
            }
        ]
        log.debug("TXT parse complete: %d chars (source=%s)", len(text), source)
        return ParseResult(
            full_text=text,
            pages=pages,
            page_count=1,
            source=source,
        )

    # ------------------------------------------------------------------
    # Text cleaning — applied to ALL document types
    # ------------------------------------------------------------------

    @staticmethod
    def _clean_text(text: str) -> str:
        """Normalize and clean raw text for consistent chunking/retrieval.

        Steps:
          1. Unicode NFC normalization (é == é, not two codepoints)
          2. Strip control characters except newlines/tabs
          3. Collapse multiple spaces
          4. Normalize newlines (Windows → Unix)
          5. Max one blank line (collapse 3+ newlines to 2)
          6. Strip trailing whitespace per line (preserves indentation)
          7. Final trim
        """
        text = unicodedata.normalize("NFC", text)
        text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = text.replace("\r\n", "\n")
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = "\n".join(line.rstrip() for line in text.split("\n"))
        return text.strip()
