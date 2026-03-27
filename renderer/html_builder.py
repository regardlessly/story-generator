"""Assemble final HTML from Jinja2 template + story data."""

import json
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

from engine.schemas import FullStory


TEMPLATE_DIR = Path(__file__).parent
ENV = Environment(loader=FileSystemLoader(str(TEMPLATE_DIR)), autoescape=False)


def _build_translations_json(story: FullStory) -> str:
    """Build the TRANSLATIONS JavaScript object for bilingual support."""
    trans: dict = {
        "ui": {
            "en": {
                "headerTitle": "Digital Storybook",
                "textSizeLabel": "Text Size:",
                "prevBtn": "← Previous",
                "nextBtn": "Next →",
                "ttsBtn": "🔊 Read Aloud",
                "ttsStop": "⏹ Stop Reading",
                "langBtn": "🌐 中文",
                "pageLabel": "Page {cur} of {total}",
            },
            "zh": {
                "headerTitle": "数字故事书",
                "textSizeLabel": "字号：",
                "prevBtn": "← 上一页",
                "nextBtn": "下一页 →",
                "ttsBtn": "🔊 朗读",
                "ttsStop": "⏹ 停止朗读",
                "langBtn": "🌐 English",
                "pageLabel": "第 {cur} 页 / 共 {total} 页",
            },
        }
    }

    if not story.translation:
        return json.dumps(trans, ensure_ascii=False, indent=2)

    t = story.translation

    # Page 0: Cover
    trans["page-0"] = {
        "en": {
            ".cover-title": story.outline.title,
            ".cover-subtitle": story.outline.subtitle,
            ".cover-byline": story.outline.byline,
        },
        "zh": {
            ".cover-title": t.title_zh,
            ".cover-subtitle": t.subtitle_zh,
            ".cover-byline": t.byline_zh,
        },
    }

    # Page 1: TOC
    toc_en = [f"{ch.title}" for ch in story.chapters]
    toc_zh = [ct.title_zh for ct in t.chapters]
    trans["page-1"] = {
        "en": {"h2": "Contents", ".toc-list": toc_en},
        "zh": {"h2": "目录", ".toc-list": toc_zh},
    }

    # Chapter pages
    for i, ch in enumerate(story.chapters):
        page_id = f"page-{i + 2}"
        ch_trans = t.chapters[i] if i < len(t.chapters) else None

        en_paragraphs = "".join(f"<p>{p}</p>" for p in ch.paragraphs)
        if ch.quote:
            en_paragraphs += f'<div class="story-quote">{ch.quote}</div>'

        en_data = {
            ".chapter-title": ch.title,
            ".story-text": en_paragraphs,
        }

        zh_data = {}
        if ch_trans:
            zh_paragraphs = "".join(f"<p>{p}</p>" for p in ch_trans.paragraphs_zh)
            if ch_trans.quote_zh:
                zh_paragraphs += f'<div class="story-quote">{ch_trans.quote_zh}</div>'
            zh_data = {
                ".chapter-title": ch_trans.title_zh,
                ".story-text": zh_paragraphs,
            }

        trans[page_id] = {"en": en_data, "zh": zh_data}

    # End page
    end_page_id = f"page-{len(story.chapters) + 2}"
    trans[end_page_id] = {
        "en": {
            ".end-title": "The End",
            ".end-text": story.end_text,
            ".end-quote": f'"{story.end_quote}"' if story.end_quote else "",
        },
        "zh": {
            ".end-title": t.end_title_zh or "终",
            ".end-text": t.end_text_zh,
            ".end-quote": f'"{t.end_quote_zh}"' if t.end_quote_zh else "",
        },
    }

    return json.dumps(trans, ensure_ascii=False, indent=2)


def render_story_html(story: FullStory) -> str:
    """Render a complete, self-contained HTML file for the story."""
    template = ENV.get_template("template.html")
    translations_json = _build_translations_json(story)
    return template.render(story=story, translations_json=translations_json)


def save_story_html(story: FullStory, output_dir: Path) -> Path:
    """Render and save the story HTML file. Returns the file path."""
    output_dir.mkdir(parents=True, exist_ok=True)
    html = render_story_html(story)
    path = output_dir / f"{story.slug}.html"
    path.write_text(html, encoding="utf-8")
    return path
