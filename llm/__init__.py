"""LLM adapter factory."""

from .base import LLMAdapter
from config import settings


def get_llm() -> LLMAdapter:
    """Return the configured LLM adapter."""
    provider = settings.llm_provider.lower()
    if provider == "claude":
        from .claude_adapter import ClaudeAdapter
        return ClaudeAdapter()
    elif provider == "openai":
        from .openai_adapter import OpenAIAdapter
        return OpenAIAdapter()
    elif provider == "ollama":
        from .ollama_adapter import OllamaAdapter
        return OllamaAdapter()
    else:
        raise ValueError(f"Unknown LLM provider: {provider}")
