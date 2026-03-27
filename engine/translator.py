"""Translate story content to Simplified Chinese via LLM."""

from __future__ import annotations

import json
from .schemas import StoryOutline, Chapter, StoryTranslation, ChapterTranslation
from llm.base import LLMAdapter

SYSTEM_PROMPT = """You are an expert literary translator specializing in English to Simplified Chinese (简体中文).
You translate with elegance, preserving the tone, rhythm, and emotional impact of the original
while producing natural, flowing Chinese prose. Your translations read as if they were originally
written in Chinese."""

METADATA_PROMPT = """Translate the following story metadata to Simplified Chinese:

- Title: {title}
- Subtitle: {subtitle}
- Byline: {byline}

Also translate:
- End text: {end_text}
- End quote: {end_quote}

Respond as JSON:
{{
  "title_zh": "...",
  "subtitle_zh": "...",
  "byline_zh": "...",
  "end_title_zh": "终",
  "end_text_zh": "...",
  "end_quote_zh": "..."
}}"""

CHAPTER_PROMPT = """Translate Chapter {number} ("{title}") to Simplified Chinese.

English text:
{paragraphs_json}

Quote (may be null): {quote}

Respond as JSON:
{{
  "title_zh": "Chinese chapter title",
  "paragraphs_zh": ["Paragraph 1 in Chinese...", "Paragraph 2..."],
  "quote_zh": "Quote in Chinese or null"
}}

Preserve the exact number of paragraphs. Translate with literary quality."""


async def translate_story(
    outline: StoryOutline,
    chapters: list[Chapter],
    end_text: str,
    end_quote: str,
    llm: LLMAdapter,
) -> StoryTranslation:
    """Translate the full story to Simplified Chinese."""
    # Translate metadata
    meta_prompt = METADATA_PROMPT.format(
        title=outline.title,
        subtitle=outline.subtitle,
        byline=outline.byline,
        end_text=end_text,
        end_quote=end_quote,
    )
    meta = await llm.generate_json(SYSTEM_PROMPT, meta_prompt)

    # Translate chapters one by one
    chapter_translations: list[ChapterTranslation] = []
    for ch in chapters:
        prompt = CHAPTER_PROMPT.format(
            number=ch.number,
            title=ch.title,
            paragraphs_json=json.dumps(ch.paragraphs, ensure_ascii=False),
            quote=json.dumps(ch.quote, ensure_ascii=False) if ch.quote else "null",
        )
        data = await llm.generate_json(SYSTEM_PROMPT, prompt)
        chapter_translations.append(
            ChapterTranslation(
                number=ch.number,
                title_zh=data["title_zh"],
                paragraphs_zh=data["paragraphs_zh"],
                quote_zh=data.get("quote_zh"),
            )
        )

    return StoryTranslation(
        title_zh=meta["title_zh"],
        subtitle_zh=meta["subtitle_zh"],
        byline_zh=meta["byline_zh"],
        chapters=chapter_translations,
        end_title_zh=meta.get("end_title_zh", "终"),
        end_text_zh=meta.get("end_text_zh", ""),
        end_quote_zh=meta.get("end_quote_zh", ""),
    )
