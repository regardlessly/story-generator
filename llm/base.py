"""Abstract LLM adapter interface."""

from abc import ABC, abstractmethod


class LLMAdapter(ABC):
    """Base class for LLM providers."""

    @abstractmethod
    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        """Generate text from the LLM. Returns raw text response."""
        ...

    @abstractmethod
    async def generate_json(self, system_prompt: str, user_prompt: str) -> dict:
        """Generate structured JSON from the LLM."""
        ...
