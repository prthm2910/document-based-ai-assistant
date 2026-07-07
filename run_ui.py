"""Gradio UI runner.

Usage:
    python run_ui.py
"""

import gradio as gr
from app.frontend.gradio_app import demo, CUSTOM_CSS, JS_ON_LOAD
from app.config import settings

if __name__ == "__main__":
    demo.launch(
        server_port=settings.gradio_port,
        share=False,
        theme=gr.themes.Soft(),
        css=CUSTOM_CSS,
        head=f"<script>{JS_ON_LOAD}</script>",
    )
