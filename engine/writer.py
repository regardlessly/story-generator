"""Phase 2: Generate full chapter text from outline via LLM."""

from __future__ import annotations

import json
from .schemas import StoryOutline, Chapter
from llm.base import LLMAdapter

SYSTEM_PROMPT = """You are a gifted fiction writer. You write literary-quality prose with vivid
imagery, varied sentence structure, and a compelling narrative voice. Your writing shows rather
than tells, using sensory details and emotional depth.

Your style is polished but accessible — like the best illustrated storybook adaptations of
classic literature. Each chapter should feel complete yet drive the reader forward."""

CHAPTER_PROMPT_TEMPLATE = """Write Chapter {number} of the story "{title}".

**Story overview:**
- Title: {title}
- Subtitle: {subtitle}
- Byline: {byline}

**Full outline:**
{outline_text}

**Previous chapter summaries:**
{previous_summaries}

**This chapter:**
- Number: {number}
- Title: {chapter_title}
- Synopsis: {synopsis}

Write this chapter as a JSON object:
{{
  "paragraphs": [
    "First paragraph of prose...",
    "Second paragraph of prose...",
    "Third paragraph..."
  ],
  "quote": "A memorable pull-quote from this chapter (one powerful sentence or phrase, or null if none fits naturally)"
}}

Requirements:
- Write 3-8 paragraphs of rich, literary prose (200-800 words total)
- Each paragraph should be substantial (3-6 sentences)
- Include vivid sensory details and emotional depth
- Maintain consistency with previous chapters (character names, setting details)
- The quote should be the single most striking line — set it apart as a pull-quote
- If no line stands out as a natural pull-quote, set quote to null
- Do NOT include the chapter title in the prose"""

END_PROMPT_TEMPLATE = """Write the "Reflections" / epilogue section for the story "{title}".

**Story overview:**
- Title: {title}
- Subtitle: {subtitle}
- Byline: {byline}
- Genre: This is a {genre} story.

**Chapter summaries:**
{chapter_summaries}

Write a JSON object with:
{{
  "end_text": "A 2-4 sentence reflective paragraph about the story's themes and significance. Written in an elegant, contemplative tone — like an afterword in a fine edition. Do NOT summarize the plot.",
  "end_quote": "A memorable original quote that captures the story's essence (one sentence, NOT from the story text itself)"
}}"""


def _outline_text(outline: StoryOutline) -> str:
    lines = []
    for ch in outline.chapters:
        lines.append(f"  Ch.{ch.number} {ch.emoji} {ch.title}: {ch.synopsis}")
    return "\n".join(lines)


async def write_chapters(
    outline: StoryOutline, llm: LLMAdapter, max_retries: int = 3
) -> list[Chapter]:
    """Generate all chapters sequentially, maintaining continuity."""
    chapters: list[Chapter] = []
    outline_text = _outline_text(outline)

    for ch_outline in outline.chapters:
        # Build previous summaries context
        prev_summaries = "None (this is the first chapter)" if not chapters else ""
        for prev in chapters:
            quote_note = f' (Quote: "{prev.quote}")' if prev.quote else ""
            prev_summaries += f"\n  Ch.{prev.number} {prev.title}: {prev.paragraphs[0][:150]}...{quote_note}"

        prompt = CHAPTER_PROMPT_TEMPLATE.format(
            number=ch_outline.number,
            title=outline.title,
            subtitle=outline.subtitle,
            byline=outline.byline,
            outline_text=outline_text,
            previous_summaries=prev_summaries,
            chapter_title=ch_outline.title,
            synopsis=ch_outline.synopsis,
        )

        last_error = None
        for attempt in range(max_retries):
            try:
                data = await llm.generate_json(SYSTEM_PROMPT, prompt)
                chapter = Chapter(
                    number=ch_outline.number,
                    title=ch_outline.title,
                    emoji=ch_outline.emoji,
                    paragraphs=data["paragraphs"],
                    quote=data.get("quote"),
                )
                chapters.append(chapter)
                break
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                last_error = e
                continue
        else:
            raise RuntimeError(
                f"Failed to write chapter {ch_outline.number} after {max_retries} attempts: {last_error}"
            )

    return chapters


async def write_ending(
    outline: StoryOutline, chapters: list[Chapter], llm: LLMAdapter
) -> tuple[str, str]:
    """Generate the reflections/ending text and quote."""
    summaries = ""
    for ch in chapters:
        summaries += f"\n  Ch.{ch.number} {ch.title}: {ch.paragraphs[0][:200]}..."

    prompt = END_PROMPT_TEMPLATE.format(
        title=outline.title,
        subtitle=outline.subtitle,
        byline=outline.byline,
        genre="literary fiction",
        chapter_summaries=summaries,
    )

    data = await llm.generate_json(SYSTEM_PROMPT, prompt)
    return data["end_text"], data["end_quote"]
