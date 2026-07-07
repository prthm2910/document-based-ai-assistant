from pydantic_settings import BaseSettings
from dotenv import load_dotenv

load_dotenv()


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # API Keys
    nvidia_api_key: str = ""
    google_api_key: str = ""
    neon_database_url: str = ""

    # Chunking
    chunk_size: int = 512
    chunk_overlap: int = 48

    # Retrieval
    retrieval_top_k: int = 10

    # Embedding — nv-embedqa-e5-v5 outputs exactly 1024d vectors (not configurable)
    embedding_dimensions: int = 1024

    # NVIDIA NIM
    nvidia_model: str = "meta/llama-3.1-70b-instruct"
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"

    # LiteParse
    liteparse_dpi: int = 150

    # Servers
    fastapi_port: int = 8000
    gradio_port: int = 7860

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
