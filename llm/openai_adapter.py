"""OpenAI LLM adapter."""

import json
import re
from openai import AsyncOpenAI
from .base import LLMAdapter
from config import settings


class OpenAIAdapter(LLMAdapter):
    def __init__(self):
        kwargs = {"api_key": settings.openai_api_key}
        if settings.openai_base_url:
            kwargs["base_url"] = settings.openai_base_url
        self.client = AsyncOpenAI(**kwargs)
        self.model = settings.openai_model

    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        response = await self.client.chat.completions.create(
            model=self.model,
            max_tokens=4096,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content

    @staticmethod
    def _extract_json(text: str) -> dict:
        """Extract JSON from LLM output, handling think blocks and markdown fences."""
        text = text.strip()
        # Strip Qwen3-style <think>...</think> blocks
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        # Strip markdown fences
        if text.startswith("```"):
            text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()
        if text.startswith("json"):
            text = text[4:].strip()
        # Last resort: find first { ... } block
        if not text.startswith("{"):
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                text = match.group(0)
        return json.loads(text)

    async def generate_json(self, system_prompt: str, user_prompt: str) -> dict:
        full_system = (
            system_prompt
            + "\n\nYou MUST respond with valid JSON only. No markdown fences, no explanation. "
            "Do NOT include any thinking or reasoning. Output ONLY the JSON object."
        )
        text = await self.generate(full_system, user_prompt)
        return self._extract_json(text)
