"""FastAPI server runner.

Usage:
    python run_api.py
"""

import uvicorn
from app.api.routes import app
from app.config import settings

if __name__ == "__main__":
    uvicorn.run(
        "app.api.routes:app",
        host="0.0.0.0",
        port=settings.fastapi_port,
        reload=True,
    )
