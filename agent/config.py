from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # demo = LLM à règles intégré, fonctionne sans clé API (tests, CI, démo)
    llm_provider: Literal["openai", "azure_openai", "anthropic", "bedrock", "mistral", "ollama", "demo"] = "demo"
    llm_model: str = "gpt-4o-mini"
    temperature: float = 0.0
    max_tokens: int = 1024

    azure_openai_endpoint: str | None = None
    azure_openai_api_version: str = "2024-10-21"
    aws_region: str = "eu-west-3"
    ollama_base_url: str = "http://localhost:11434/v1"

    # Base de connaissances (LlamaIndex)
    embedding_provider: Literal["hash", "openai", "huggingface"] = "hash"
    embedding_model: str = "text-embedding-3-small"
    knowledge_dir: str = "data/faq"
    kb_top_k: int = 3

    # Agent
    max_steps: int = 6
    max_history_messages: int = 20
    max_input_chars: int = 4000

    cors_origins: list[str] = ["http://localhost:5173"]


@lru_cache
def get_settings() -> Settings:
    return Settings()
