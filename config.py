"""Application configuration via environment variables."""

from pydantic_settings import BaseSettings
from pathlib import Path


class Settings(BaseSettings):
    # LLM provider: "claude", "openai", or "ollama"
    llm_provider: str = "claude"

    # API keys
    anthropic_api_key: str = ""
    openai_api_key: str = ""

    # Model names
    claude_model: str = "claude-sonnet-4-20250514"
    openai_model: str = "gpt-4o"
    openai_base_url: str = ""
    ollama_model: str = "llama3.1"
    ollama_base_url: str = "http://localhost:11434"

    # local-imager
    imager_base_url: str = "http://localhost:9100"
    imager_model: str = "z-image-turbo"
    imager_poll_interval: float = 3.0
    imager_timeout: float = 300.0

    # Paths
    output_dir: Path = Path(__file__).parent / "output"
    seeds_dir: Path = Path(__file__).parent / "seeds"

    # Story generation
    max_chapters: int = 10
    min_chapters: int = 4
    max_retries: int = 3

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
