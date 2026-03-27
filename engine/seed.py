"""Random story seed generator from curated pools."""

from __future__ import annotations

import json
import random
from pathlib import Path

from .schemas import StorySeed
from config import settings


def _load_pool(name: str) -> list:
    path = settings.seeds_dir / f"{name}.json"
    with open(path) as f:
        return json.load(f)


def generate_seed(
    genre: str | None = None,
    theme: str | None = None,
    setting: str | None = None,
    constraint: str | None = None,
    target_chapters: int | None = None,
) -> StorySeed:
    """Generate a random story seed, with optional user overrides."""
    genres = _load_pool("genres")
    themes = _load_pool("themes")
    settings_pool = _load_pool("settings")
    constraints = _load_pool("constraints")

    chosen_genre = genre or random.choice(genres)
    if isinstance(chosen_genre, dict):
        chosen_genre = chosen_genre["name"]

    return StorySeed(
        genre=chosen_genre,
        theme=theme or random.choice(themes),
        setting=setting or random.choice(settings_pool),
        constraint=constraint or random.choice(constraints),
        target_chapters=target_chapters or random.randint(settings.min_chapters, settings.max_chapters),
    )
