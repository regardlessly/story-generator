"""Phase 1: Generate story outline from a seed via LLM."""

from __future__ import annotations

import json
from .schemas import StorySeed, StoryOutline, ChapterOutline
from llm.base import LLMAdapter

SYSTEM_PROMPT = """You are a master storyteller and literary architect. You create compelling,
original story outlines with vivid titles, evocative chapter names, and clear narrative arcs.

Your outlines should feel like they belong in a curated digital storybook library alongside
classics like "Animal Farm", "The Old Man and the Sea", and "Journey to the West"."""

USER_PROMPT_TEMPLATE = """Create a story outline based on this seed:

- **Genre**: {genre}
- **Theme**: {theme}
- **Setting**: {setting}
- **Narrative constraint**: {constraint}
- **Target chapters**: {target_chapters}

Respond with a JSON object:
{{
  "title": "The story title (evocative, memorable, 2-6 words)",
  "subtitle": "A one-line tagline that hints at the story's heart (under 15 words)",
  "byline": "An original fictional author attribution, e.g. 'A tale by [Fictional Author Name]'",
  "chapters": [
    {{
      "number": 1,
      "title": "Chapter title (2-5 words, evocative)",
      "emoji": "A single emoji that captures the chapter's essence",
      "synopsis": "2-3 sentences describing what happens in this chapter"
    }}
  ]
}}

Requirements:
- The story must have EXACTLY {target_chapters} chapters
- Each chapter title should be distinct and compelling
- The narrative arc should have rising action, climax, and resolution
- The final chapter should provide satisfying closure
- Do NOT use generic titles like "The Beginning" or "The End"
- The byline should NOT reference any real author"""


async def generate_outline(seed: StorySeed, llm: LLMAdapter, max_retries: int = 3) -> StoryOutline:
    """Generate a validated story outline from a seed."""
    prompt = USER_PROMPT_TEMPLATE.format(
        genre=seed.genre,
        theme=seed.theme,
        setting=seed.setting,
        constraint=seed.constraint,
        target_chapters=seed.target_chapters,
    )

    last_error = None
    for attempt in range(max_retries):
        try:
            data = await llm.generate_json(SYSTEM_PROMPT, prompt)
            chapters = [
                ChapterOutline(
                    number=ch["number"],
                    title=ch["title"],
                    emoji=ch["emoji"],
                    synopsis=ch["synopsis"],
                )
                for ch in data["chapters"]
            ]
            return StoryOutline(
                title=data["title"],
                subtitle=data["subtitle"],
                byline=data["byline"],
                chapters=chapters,
            )
        except (json.JSONDecodeError, KeyError, TypeError) as e:
            last_error = e
            continue

    raise RuntimeError(f"Failed to generate valid outline after {max_retries} attempts: {last_error}")
