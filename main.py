"""Entry point.

Usage:
    python main.py api          Start the FastAPI server on port 8000
    python main.py ui           Start the Gradio UI on port 7860
    python main.py              Start both (API + UI)
"""

import sys
import subprocess
import signal
from app.config import settings


def main():
    args = sys.argv[1:]
    run_api = "api" in args or not args
    run_ui = "ui" in args or not args

    processes = []

    if run_api:
        processes.append(subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "app.api.routes:app",
             "--host", "0.0.0.0", "--port", str(settings.fastapi_port), "--reload"],
        ))
    if run_ui:
        processes.append(subprocess.Popen(
            [sys.executable, "-c",
             f"import gradio as gr; from app.frontend.gradio_app import demo; "
             f"demo.launch(server_port={settings.gradio_port}, share=False, theme=gr.themes.Soft())"],
        ))

    try:
        for p in processes:
            p.wait()
    except KeyboardInterrupt:
        for p in processes:
            p.terminate()


if __name__ == "__main__":
    main()
