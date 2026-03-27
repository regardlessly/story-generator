"""Pydantic models for the story generation pipeline."""

from __future__ import annotations
from typing import Optional, Dict, List
from pydantic import BaseModel, Field


class StorySeed(BaseModel):
    """Random combination that seeds a unique story."""
    genre: str
    theme: str
    setting: str
    constraint: str
    target_chapters: int = Field(ge=4, le=12)


class ChapterOutline(BaseModel):
    """Single chapter in the story outline."""
    number: int
    title: str
    emoji: str
    synopsis: str


class StoryOutline(BaseModel):
    """Phase 1 output: full story structure."""
    title: str
    subtitle: str
    byline: str
    chapters: List[ChapterOutline]


class Chapter(BaseModel):
    """A fully written chapter."""
    number: int
    title: str
    emoji: str
    paragraphs: List[str]
    quote: Optional[str] = None
    image_prompt: str = ""


class ChapterTranslation(BaseModel):
    """Chinese translation of a chapter."""
    number: int
    title_zh: str
    paragraphs_zh: List[str]
    quote_zh: Optional[str] = None


class StoryTranslation(BaseModel):
    """Full Chinese translation."""
    title_zh: str
    subtitle_zh: str
    byline_zh: str
    chapters: List[ChapterTranslation]
    end_title_zh: str = "终"
    end_text_zh: str = ""
    end_quote_zh: str = ""


class FullStory(BaseModel):
    """Complete generated story with all data needed for rendering."""
    slug: str
    outline: StoryOutline
    chapters: List[Chapter]
    translation: Optional[StoryTranslation] = None
    cover_image_prompt: str = ""
    end_image_prompt: str = ""
    end_text: str = ""
    end_quote: str = ""
    image_filenames: Dict[str, str] = Field(default_factory=dict)
