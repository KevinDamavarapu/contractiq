from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration, loaded from environment variables and .env files."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_name: str = "ContractIQ"
    app_version: str = "0.1.0"
    environment: Literal["development", "test", "production"] = "development"
    log_level: str = "INFO"

    llm_api_key: SecretStr | None = None
    llm_model_name: str = "claude-opus-5-6"
    llm_max_tokens: int = Field(default=16000, ge=1)
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    embedding_batch_size: int = Field(default=32, ge=1)
    embedding_device: Literal["cpu", "cuda", "mps"] = "cpu"
    embedding_query_prefix: str = "Represent this sentence for searching relevant passages: "

    chunk_size: int = Field(default=1000, ge=1)
    chunk_overlap: int = Field(default=100, ge=0)
    chroma_path: str = "chroma_db"
    chroma_collection: str = "contract_chunks"
    reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = Field(default=20, ge=1)
    users_db_path: str = "users.db"


@lru_cache
def get_settings() -> Settings:
    """Return one shared Settings instance (created on first call)."""
    return Settings()
