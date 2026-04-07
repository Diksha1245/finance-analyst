# config/settings.py
from pydantic_settings import BaseSettings
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent


class Settings(BaseSettings):
    # LLM
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    LLM_MODEL: str = "llama3"          # or mistral, phi3
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    # Paths
    DATA_DIR: Path = BASE_DIR / "data"
    FILINGS_DIR: Path = BASE_DIR / "data" / "filings"
    FAISS_INDEX_PATH: Path = BASE_DIR / "data" / "faiss_index"

    # API
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000

    # Analysis defaults
    LOOKBACK_YEARS: int = 5
    NEWS_MAX_ARTICLES: int = 20
    TOP_K_DOCS: int = 5

    class Config:
        env_file = ".env"


settings = Settings()
