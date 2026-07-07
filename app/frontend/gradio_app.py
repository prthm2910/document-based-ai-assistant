"""Gradio frontend for the E2M RAG application.

Layout: full-width chat panel. Document sidebar hidden in accordion.
Citations rendered as clickable pills; clicking opens doc panel + highlights.
"""


from uuid import UUID

import gradio as gr

# Logging must be imported first to suppress LiteParse Rust noise
from app.logging_setup import get_logger  # noqa: E402

from app.pipeline.factory import create_ingestion_pipeline, create_retrieval_pipeline

log = get_logger("frontend")

# ── Globals ──────────────────────────────────────────────────────

_ingestion = create_ingestion_pipeline()
_retrieval = create_retrieval_pipeline()

# ── JS injected into page head ───────────────────────────────────

JS_ON_LOAD = """
function scrollToPage(p) {
    // Open the document accordion
    var acc = document.querySelector('.document-accordion');
    if (acc) {
        var btn = acc.querySelector('button');
        if (btn && btn.getAttribute('aria-expanded') === 'false') btn.click();
    }
    // Scroll and highlight
    var el = document.getElementById('page-' + p);
    if (!el) return;
    document.querySelectorAll('.chunk-highlight').forEach(function(h) {
        h.classList.remove('chunk-highlight', 'pulse');
    });
    el.scrollIntoView({behavior:'smooth', block:'start'});
    el.classList.add('chunk-highlight', 'pulse');
    var ct = document.getElementById('content-page-' + p);
    if (ct) ct.classList.add('chunk-highlight');
    setTimeout(function(){ el.classList.remove('pulse'); }, 1000);
}
function showCitation(id, page, snippet) {
    // Set the citation preview text
    var preview = document.getElementById('citation-preview-text');
    if (preview) preview.textContent = 'Source [' + id + ']: ' + snippet;
    // Scroll to page & highlight in document sidebar
    scrollToPage(page);
}
"""

# ── Custom CSS ───────────────────────────────────────────────────

CUSTOM_CSS = """
.sidebar {
    overflow-y: auto;
    height: 50vh;
    padding: 12px 16px;
    font-size: 14px;
    line-height: 1.6;
    background: #fafafa;
    border: 1px solid #e0e0e0;
    border-radius: 8px;
}
.sidebar .page-marker {
    font-weight: 600;
    color: #666;
    margin: 20px 0 8px;
    padding-top: 12px;
    border-top: 1px solid #e0e0e0;
    font-size: 13px;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}
.sidebar .page-text {
    padding: 4px 0;
}
.chunk-highlight {
    background-color: #fff3cd;
    border-left: 4px solid #ffc107;
    padding: 4px 8px;
    border-radius: 4px;
    transition: background-color 0.3s ease;
}
.chunk-highlight.pulse {
    animation: pulse 1s ease;
}
@keyframes pulse {
    0% { background-color: #fff3cd; }
    50% { background-color: #ffe082; }
    100% { background-color: #fff3cd; }
}
.source-pill {
    display: inline-flex;
    align-items: center;
    background: #e8f0fe;
    color: #1967d2;
    border-radius: 16px;
    padding: 4px 14px;
    margin: 3px 4px;
    font-size: 13px;
    cursor: pointer;
    border: 1px solid #c6dafc;
    transition: background 0.15s;
    user-select: none;
}
.source-pill:hover {
    background: #c6dafc;
}
.source-pill .page-badge {
    background: #1967d2;
    color: white;
    border-radius: 10px;
    padding: 0 6px;
    margin-left: 6px;
    font-size: 11px;
}
.sources-section {
    margin-top: 8px;
    padding: 8px;
    background: #f8f9fa;
    border-radius: 8px;
    border: 1px solid #e0e0e0;
}
.sources-title {
    font-size: 13px;
    font-weight: 600;
    color: #555;
    margin-bottom: 6px;
}
.citation-preview {
    margin-top: 6px;
    padding: 8px 12px;
    background: #fffde7;
    border-left: 3px solid #f9a825;
    border-radius: 4px;
    font-size: 13px;
    line-height: 1.5;
    color: #333;
    white-space: pre-wrap;
}
.inline-citation {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: #e8f0fe;
    color: #1967d2;
    border-radius: 10px;
    padding: 0 8px;
    margin: 0 2px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    border: 1px solid #c6dafc;
    transition: background 0.15s;
    vertical-align: super;
    line-height: 1.6;
}
.inline-citation:hover {
    background: #c6dafc;
    text-decoration: none;
}
.upload-status {
    padding: 4px 0;
    font-size: 14px;
}
"""

# ── Helpers ──────────────────────────────────────────────────────


def _build_sidebar_html(pages: list[dict]) -> str:
    """Build sidebar HTML from per-page text with markers."""
    parts = ['<div class="sidebar">']
    for page in pages:
        pn = page["page_num"]
        parts.append(
            f'<div class="page-marker" id="page-{pn}">— Page {pn} —</div>\n'
        )
        parts.append(
            f'<div class="page-text" id="content-page-{pn}">{page["text"]}</div>\n'
        )
    parts.append("</div>")
    return "".join(parts)


def _build_sources_html(citations: list[dict]) -> str:
    """Build clickable source pills + a preview area below."""
    if not citations:
        return ""

    parts = ['<div class="sources-section">']
    parts.append('<div class="sources-title">Sources — click to see document</div>')
    for c in citations:
        page_label = f"p.{c.get('page_num', '?')}" if c.get("page_num") else "doc"
        snippet = c.get("snippet", "")[:120]
        heading = c.get("heading", "")
        label = heading[:40] if heading else f"Source {c['id']}"
        bbox = c.get("bbox", [])
        bbox_str = str(bbox)
        parts.append(
            f'<span class="source-pill" '
            f'onclick=\'showCitation({c["id"]}, {c.get("page_num", 1)}, `{snippet}`)\' '
            f'title="{snippet}">'
            f'{label} <span class="page-badge">{page_label}</span>'
            f"</span>"
        )
    # Preview area
    parts.append(
        '<div id="citation-preview-text" class="citation-preview">'
        "Click a source pill above to see the excerpt here."
        "</div>"
    )
    parts.append("</div>")
    return "".join(parts)


# ── Event handlers ───────────────────────────────────────────────


def on_upload(file: gr.File | None):
    """Handle file upload: validate -> parse -> chunk -> embed -> store.

    Returns (doc_id, sidebar_html, status_html, chatbot_messages).
    chatbot_messages is a list of dicts shown as the initial chat state.
    """
    if file is None:
        return (
            None, "",
            '<span class="upload-status">No file selected.</span>',
            [],
        )

    try:
        with open(file.name, "rb") as f:
            file_bytes = f.read()

        doc = _ingestion.run(file_bytes, file.name)
        sidebar_html = _build_sidebar_html(doc.pages)

        welcome = (
            f"I've read your document **{doc.title}** "
            f"&mdash; {doc.page_count} pages, {doc.chunk_count} chunks. "
            "Ask me anything about it!"
        )

        status = (
            f'<span class="upload-status" style="color:#2e7d32;">'
            f"Ready! {doc.page_count} pages, {doc.chunk_count} chunks.</span>"
        )
        return doc.id, sidebar_html, status, [
            {"role": "assistant", "content": welcome},
        ]

    except ValueError as exc:
        return None, "", f'<span class="upload-status" style="color:#c62828;">{exc}</span>', []
    except Exception as exc:
        log.error("Upload failed: %s", exc)
        return None, "", f'<span class="upload-status" style="color:#c62828;">Failed: {exc}</span>', []


def _format_answer_with_citations(answer: str, citations: list[dict]) -> str:
    """Replace [N] markers with clickable inline citation pills."""
    if not citations:
        return answer
    import re
    cite_map = {}
    for c in citations:
        cid = c.get("id")
        if cid:
            cite_map[cid] = c

    def _replace(m):
        cid = int(m.group(1))
        c = cite_map.get(cid)
        if c is None:
            return m.group(0)
        page = c.get("page_num", 1)
        snippet = c.get("snippet", "")[:100].replace("'", "\\'").replace('"', "&quot;")
        return (
            f'<span class="inline-citation" '
            f'onclick=\'showCitation({cid}, {page}, "{snippet}")\' '
            f'title="Click to see source">[{cid}]</span>'
        )
    return re.sub(r"(?<!\w)\[(\d+)\](?!\w)", _replace, answer)


def on_chat(
    message: str,
    history: list,
    doc_id_state: str | None,
):
    """Stream answer for a user query with Gradio 5+ message format."""
    if not doc_id_state:
        history = history or []
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": "Please upload a document first."})
        yield history, ""
        return

    doc_id = UUID(doc_id_state) if isinstance(doc_id_state, str) else doc_id_state

    history = history or []
    history.append({"role": "user", "content": message})

    full_answer = ""
    final_result = None

    for event in _retrieval.stream(message, doc_id):
        if isinstance(event, str):
            full_answer += event
            yield history + [{"role": "assistant", "content": full_answer}], ""
        else:
            final_result = event

    citations_data = [c.model_dump() for c in final_result.citations]
    formatted_answer = _format_answer_with_citations(full_answer, citations_data)
    sources_html = _build_sources_html(citations_data)
    yield history + [{"role": "assistant", "content": formatted_answer}], sources_html


# ── Build UI ─────────────────────────────────────────────────────


def create_app() -> gr.Blocks:
    with gr.Blocks(
        title="E2M — Document Q&A",
    ) as app:
        gr.Markdown(
            """
            # E2M — Document Q&A
            Upload a PDF or text file, then ask questions. Answers include citations you can click.
            """
        )

        # State
        doc_id_state = gr.State(None)

        # Chat area (full width)
        chatbot = gr.Chatbot(
            label="Chat",
            placeholder="Ask a question about your document...",
            height=400,
            sanitize_html=False,
        )
        msg = gr.Textbox(
            label="Your question",
            placeholder="Type your question and press Enter...",
        )

        with gr.Row():
            upload_btn = gr.UploadButton(
                "Upload PDF / TXT",
                file_types=[".pdf", ".txt"],
            )
            clear_btn = gr.ClearButton([chatbot, msg], value="Clear")

        upload_status = gr.HTML(value="", elem_classes="upload-status")
        sources_html = gr.HTML(value="", label="Sources")

        # Document sidebar (hidden in accordion — appears on citation click)
        with gr.Accordion(
            "Document", open=False, elem_classes="document-accordion"
        ):
            sidebar_html = gr.HTML(
                value='<div class="sidebar" style="color:#999;">Upload a document to preview it here.</div>',
            )

        # ── Events ──

        upload_event = upload_btn.upload(
            fn=on_upload,
            inputs=[upload_btn],
            outputs=[doc_id_state, sidebar_html, upload_status, chatbot],
            queue=False,
        )
        # Clear sources when uploading a new doc
        upload_event.then(
            fn=lambda: [],
            outputs=[chatbot],
            queue=False,
        )

        chat_event = msg.submit(
            fn=on_chat,
            inputs=[msg, chatbot, doc_id_state],
            outputs=[chatbot, sources_html],
            queue=True,
        )
        chat_event.then(
            fn=lambda: "",
            inputs=[],
            outputs=[msg],
            queue=False,
        )

    return app


demo = create_app()
