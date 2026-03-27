"""Derive image generation prompts from story content via LLM."""

from __future__ import annotations

import json
from .schemas import StoryOutline, Chapter
from llm.base import LLMAdapter

STYLE_SUFFIX = (
    "Classic illustrated storybook art, oil painting style, warm rich colors, "
    "dramatic lighting, highly detailed, painterly brushstrokes. "
    "Do NOT include any text, letters, words, labels, or writing of any kind."
)

SYSTEM_PROMPT = """You create vivid, detailed image prompts for AI image generation.
Each prompt describes a single visual scene — no text, no speech bubbles, no labels.
Focus on composition, lighting, color palette, and emotional tone."""

PROMPTS_REQUEST = """Generate image prompts for each chapter of the story "{title}".

**Story overview:** {subtitle}

**Chapters:**
{chapter_details}

Respond as JSON:
{{
  "cover": "A prompt describing the cover illustration — an iconic, striking image that captures the whole story",
  "chapters": {{
    "1": "Image prompt for chapter 1...",
    "2": "Image prompt for chapter 2..."
  }},
  "end": "A prompt for the final reflections page — contemplative, symbolic, beautiful"
}}

Each prompt should:
- Be 1-3 sentences describing the visual scene
- Capture the KEY MOMENT of that chapter
- Include details about lighting, mood, and composition
- NOT mention any text, words, or labels"""


async def generate_image_prompts(
    outline: StoryOutline, chapters: list[Chapter], llm: LLMAdapter
) -> tuple[str, dict[int, str], str]:
    """Generate image prompts for cover, each chapter, and end page.

    Returns: (cover_prompt, {chapter_number: prompt}, end_prompt)
    """
    chapter_details = ""
    for ch in chapters:
        first_para = ch.paragraphs[0][:200] if ch.paragraphs else ""
        chapter_details += f"\n  Ch.{ch.number} {ch.emoji} {ch.title}: {first_para}..."

    prompt = PROMPTS_REQUEST.format(
        title=outline.title,
        subtitle=outline.subtitle,
        chapter_details=chapter_details,
    )

    data = await llm.generate_json(SYSTEM_PROMPT, prompt)

    cover_prompt = data["cover"] + " " + STYLE_SUFFIX
    end_prompt = data["end"] + " " + STYLE_SUFFIX

    chapter_prompts = {}
    for ch in chapters:
        key = str(ch.number)
        raw = data.get("chapters", {}).get(key, f"An illustration for chapter {ch.number}: {ch.title}")
        chapter_prompts[ch.number] = raw + " " + STYLE_SUFFIX

    return cover_prompt, chapter_prompts, end_prompt
