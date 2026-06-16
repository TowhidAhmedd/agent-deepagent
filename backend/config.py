"""
AgentForge AI — Configuration Management
Centralized settings using Pydantic BaseSettings.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ----- Application -----
    app_name: str = "AgentForge AI"
    app_version: str = "1.0.0"
    app_host: str = Field(default="0.0.0.0")
    app_port: int = Field(default=8000)
    debug: bool = Field(default=False)
    log_level: str = Field(default="INFO")

    # ----- LLM Provider -----
    llm_provider: Literal["openai", "groq", "gemini"] = Field(default="groq")
    model_name: str = Field(default="llama-3.3-70b-versatile")

    # ----- API Keys -----
    openai_api_key: str = Field(default="")
    groq_api_key: str = Field(default="")
    gemini_api_key: str = Field(default="")

    # ----- Pinecone -----
    pinecone_api_key: str = Field(default="")
    pinecone_index_name: str = Field(default="agentforge-knowledge")
    pinecone_environment: str = Field(default="us-east-1")

    # ----- LangSmith -----
    langchain_tracing_v2: str = Field(default="true")
    langchain_api_key: str = Field(default="")
    langchain_project: str = Field(default="agentforge-ai")
    langchain_endpoint: str = Field(default="https://api.smith.langchain.com")

    # ----- Embeddings -----
    embedding_provider: Literal["openai", "huggingface"] = Field(default="huggingface")
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2"
    )

    # ----- Web Search -----
    tavily_api_key: str = Field(default="")

    # ----- Neo4j Graph RAG -----
    # Local:  bolt://localhost:7687
    # Cloud:  neo4j+s://xxxxxxxx.databases.neo4j.io
    neo4j_uri: str = Field(default="")
    neo4j_user: str = Field(default="neo4j")
    neo4j_password: str = Field(default="")
    neo4j_database: str = Field(default="neo4j")

    # ----- API Key Auth -----
    # Master key — only YOU know this. Use it to create/revoke shared keys.
    # Generate with: python -c "import secrets; print(secrets.token_hex(32))"
    master_api_key: str = Field(default="")
    # Set True in production so every endpoint requires X-API-Key header
    require_api_key: bool = Field(default=False)

    # ----- Security -----
    secret_key: str = Field(default="change-me-in-production")
    api_rate_limit: int = Field(default=100)

    # ----- Storage -----
    upload_dir: str = Field(default="./documents")
    max_upload_size_mb: int = Field(default=50)

    # ----- Agent Settings -----
    max_iterations: int = Field(default=10)
    max_retries: int = Field(default=3)
    temperature: float = Field(default=0.1)
    max_tokens: int = Field(default=4096)
    chunk_size: int = Field(default=1000)
    chunk_overlap: int = Field(default=200)
    top_k_retrieval: int = Field(default=5)


@lru_cache()
def get_settings() -> Settings:
    """Cached settings instance — call this everywhere."""
    return Settings()
