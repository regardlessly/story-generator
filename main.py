"""Story Generator Web App — FastAPI entry point."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from typing import Optional
from pydantic import BaseModel

from config import settings
from engine.schemas import FullStory, StorySeed
from engine.seed import generate_seed
from engine.outliner import generate_outline
from engine.writer import write_chapters, write_ending
from engine.translator import translate_story
from engine.image_prompter import generate_image_prompts
from images.client import ImageClient
from renderer.html_builder import save_story_html
from llm import get_llm

# ── Logging setup ──────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("story-gen")

# In-memory log buffer for the UI (ring buffer, last 500 lines)
_log_buffer: list[dict] = []
_LOG_MAX = 500


def _emit(job_id: str, msg: str, level: str = "info"):
    """Log a message and push it to the in-memory buffer for the UI."""
    entry = {"t": time.time(), "job": job_id, "msg": msg, "level": level}
    _log_buffer.append(entry)
    if len(_log_buffer) > _LOG_MAX:
        del _log_buffer[: len(_log_buffer) - _LOG_MAX]
    prefix = f"[{job_id}]"
    if level == "error":
        log.error(f"{prefix} {msg}")
    elif level == "warn":
        log.warning(f"{prefix} {msg}")
    else:
        log.info(f"{prefix} {msg}")


app = FastAPI(title="Story Generator", version="1.0.0")

# Mount output directories for serving generated content
settings.output_dir.mkdir(parents=True, exist_ok=True)
(settings.output_dir / "stories").mkdir(exist_ok=True)
(settings.output_dir / "images").mkdir(exist_ok=True)
app.mount("/output", StaticFiles(directory=str(settings.output_dir)), name="output")

# In-memory job tracking
jobs: dict[str, dict] = {}

# Sequential queue — stories run one at a time to avoid overloading Ollama / imager
_queue: asyncio.Queue = None  # initialized on startup
_worker_task: asyncio.Task = None


class GenerateRequest(BaseModel):
    genre: Optional[str] = None
    theme: Optional[str] = None
    setting: Optional[str] = None
    constraint: Optional[str] = None
    target_chapters: Optional[int] = None
    skip_images: bool = False
    skip_translation: bool = False


class BatchRequest(BaseModel):
    count: int = 5
    genre: Optional[str] = None
    target_chapters: Optional[int] = None
    skip_images: bool = False
    skip_translation: bool = False


def _slugify(title: str) -> str:
    slug = title.lower().strip()
    slug = re.sub(r"[^\w\s-]", "", slug)
    slug = re.sub(r"[\s_]+", "-", slug)
    slug = re.sub(r"-+", "-", slug).strip("-")
    return slug[:60]


async def _generate_story(job_id: str, request: GenerateRequest):
    """Background task: full story generation pipeline."""
    t0 = time.time()
    try:
        llm = get_llm()
        _emit(job_id, f"Starting pipeline (provider={settings.llm_provider}, model={settings.openai_model})")
        jobs[job_id]["status"] = "generating_seed"

        # Step 1: Generate seed
        _emit(job_id, "Generating story seed...")
        seed = generate_seed(
            genre=request.genre,
            theme=request.theme,
            setting=request.setting,
            constraint=request.constraint,
            target_chapters=request.target_chapters,
        )
        jobs[job_id]["seed"] = seed.model_dump()
        _emit(job_id, f"Seed: genre={seed.genre}, theme={seed.theme[:50]}..., chapters={seed.target_chapters}")
        jobs[job_id]["status"] = "generating_outline"

        # Step 2: Generate outline
        _emit(job_id, "Calling LLM for story outline...")
        t1 = time.time()
        outline = await generate_outline(seed, llm)
        _emit(job_id, f"Outline ready in {time.time()-t1:.1f}s: \"{outline.title}\" ({len(outline.chapters)} chapters)")
        slug = _slugify(outline.title)
        jobs[job_id]["slug"] = slug
        jobs[job_id]["title"] = outline.title
        jobs[job_id]["status"] = "writing_chapters"
        jobs[job_id]["total_chapters"] = len(outline.chapters)
        for ch in outline.chapters:
            _emit(job_id, f"  Ch.{ch.number} {ch.emoji} {ch.title}")

        # Step 3: Write chapters
        _emit(job_id, f"Writing {len(outline.chapters)} chapters...")
        t1 = time.time()
        chapters = await write_chapters(outline, llm)
        _emit(job_id, f"All chapters written in {time.time()-t1:.1f}s")
        for ch in chapters:
            wc = sum(len(p.split()) for p in ch.paragraphs)
            _emit(job_id, f"  Ch.{ch.number} \"{ch.title}\": {len(ch.paragraphs)} paragraphs, ~{wc} words")
        jobs[job_id]["status"] = "writing_ending"

        # Step 4: Write ending
        _emit(job_id, "Writing reflections/ending...")
        t1 = time.time()
        end_text, end_quote = await write_ending(outline, chapters, llm)
        _emit(job_id, f"Ending written in {time.time()-t1:.1f}s")
        jobs[job_id]["status"] = "translating"

        # Step 5: Translate (optional)
        translation = None
        if not request.skip_translation:
            _emit(job_id, f"Translating to Chinese ({len(chapters)} chapters + metadata)...")
            t1 = time.time()
            translation = await translate_story(outline, chapters, end_text, end_quote, llm)
            _emit(job_id, f"Translation complete in {time.time()-t1:.1f}s")
        else:
            _emit(job_id, "Skipping translation (user opted out)")
        jobs[job_id]["status"] = "generating_images"

        # Step 6: Generate image prompts
        _emit(job_id, "Generating image prompts for each chapter...")
        t1 = time.time()
        cover_prompt, chapter_prompts, end_prompt = await generate_image_prompts(
            outline, chapters, llm
        )
        _emit(job_id, f"Image prompts ready in {time.time()-t1:.1f}s ({len(chapter_prompts)+2} prompts)")

        # Step 7: Generate images (optional)
        image_filenames: dict[str, str] = {}
        if not request.skip_images:
            image_client = ImageClient()
            total_images = len(chapter_prompts) + 2
            _emit(job_id, f"Generating {total_images} images via local-imager (model={settings.imager_model})...")

            try:
                # Generate cover
                t1 = time.time()
                _emit(job_id, f"  [1/{total_images}] Generating cover image...")
                cover_file = f"{slug}_cover.png"
                out_dir = settings.output_dir / "images"
                out_dir.mkdir(parents=True, exist_ok=True)
                await image_client.generate_image(cover_prompt, out_dir / cover_file)
                image_filenames["cover"] = cover_file
                _emit(job_id, f"  Cover done in {time.time()-t1:.1f}s")

                # Generate chapter images
                for idx, (ch_num, prompt) in enumerate(sorted(chapter_prompts.items()), start=2):
                    t1 = time.time()
                    _emit(job_id, f"  [{idx}/{total_images}] Generating Ch.{ch_num} image...")
                    ch_file = f"{slug}_ch{ch_num}.png"
                    await image_client.generate_image(prompt, out_dir / ch_file)
                    image_filenames[f"ch{ch_num}"] = ch_file
                    _emit(job_id, f"  Ch.{ch_num} done in {time.time()-t1:.1f}s")

                # Generate end image
                t1 = time.time()
                _emit(job_id, f"  [{total_images}/{total_images}] Generating end image...")
                end_file = f"{slug}_end.png"
                await image_client.generate_image(end_prompt, out_dir / end_file)
                image_filenames["end"] = end_file
                _emit(job_id, f"  End image done in {time.time()-t1:.1f}s")

                _emit(job_id, f"All {total_images} images generated")
            except Exception as e:
                _emit(job_id, f"Image generation error: {e}", "error")
                jobs[job_id]["image_error"] = str(e)
        else:
            _emit(job_id, "Skipping image generation (user opted out)")
        jobs[job_id]["status"] = "rendering"

        # Step 8: Assemble and render
        _emit(job_id, "Rendering final HTML...")
        for ch in chapters:
            ch.image_prompt = chapter_prompts.get(ch.number, "")

        story = FullStory(
            slug=slug,
            outline=outline,
            chapters=chapters,
            translation=translation,
            cover_image_prompt=cover_prompt,
            end_image_prompt=end_prompt,
            end_text=end_text,
            end_quote=end_quote,
            image_filenames=image_filenames,
        )

        # Save HTML
        output_path = save_story_html(story, settings.output_dir / "stories")

        # Save story data as JSON for future reference
        story_json_path = settings.output_dir / "stories" / f"{slug}.json"
        story_json_path.write_text(story.model_dump_json(indent=2), encoding="utf-8")

        elapsed = time.time() - t0
        jobs[job_id]["status"] = "complete"
        jobs[job_id]["story_url"] = f"/stories/{slug}.html"
        jobs[job_id]["story_slug"] = slug
        jobs[job_id]["elapsed"] = round(elapsed, 1)
        _emit(job_id, f"COMPLETE: \"{outline.title}\" saved to {output_path.name} ({elapsed:.1f}s total)")

    except Exception as e:
        elapsed = time.time() - t0
        jobs[job_id]["status"] = "failed"
        jobs[job_id]["error"] = str(e)
        jobs[job_id]["elapsed"] = round(elapsed, 1)
        _emit(job_id, f"FAILED after {elapsed:.1f}s: {e}", "error")


async def _queue_worker():
    """Process stories one at a time from the queue."""
    log.info("Queue worker started — waiting for jobs")
    while True:
        job_id, request = await _queue.get()
        _emit(job_id, f"Dequeued (queue remaining: {_queue.qsize()})")
        try:
            await _generate_story(job_id, request)
        except Exception as e:
            _emit(job_id, f"Unhandled error: {e}", "error")
        finally:
            _queue.task_done()


@app.on_event("startup")
async def startup():
    global _queue, _worker_task
    _queue = asyncio.Queue()
    _worker_task = asyncio.create_task(_queue_worker())
    log.info("Story Generator started")
    log.info(f"  LLM: {settings.llm_provider} / {settings.openai_model}")
    log.info(f"  Imager: {settings.imager_base_url} / {settings.imager_model}")
    log.info(f"  Output: {settings.output_dir}")


@app.get("/", response_class=HTMLResponse)
async def index():
    """Serve the generator web UI."""
    ui_path = Path(__file__).parent / "static" / "index.html"
    return HTMLResponse(ui_path.read_text(encoding="utf-8"))


@app.post("/api/generate")
async def start_generation(request: GenerateRequest):
    """Queue a single story generation. Returns a job ID for polling."""
    job_id = str(uuid.uuid4())[:8]
    jobs[job_id] = {"id": job_id, "status": "queued", "queue_position": _queue.qsize() + 1}
    await _queue.put((job_id, request))
    _emit(job_id, f"Queued (position {_queue.qsize()})")
    return {"id": job_id, "status": "queued", "queue_position": _queue.qsize()}


@app.post("/api/batch")
async def start_batch(request: BatchRequest):
    """Queue multiple random stories. Returns list of job IDs."""
    count = max(1, min(request.count, 50))
    batch_id = str(uuid.uuid4())[:8]
    job_ids = []
    log.info(f"Batch {batch_id}: queuing {count} stories")
    for i in range(count):
        job_id = f"{batch_id}-{i+1}"
        jobs[job_id] = {
            "id": job_id,
            "status": "queued",
            "batch_id": batch_id,
            "batch_index": i + 1,
            "batch_total": count,
            "queue_position": _queue.qsize() + 1,
        }
        gen_req = GenerateRequest(
            genre=request.genre,
            target_chapters=request.target_chapters,
            skip_images=request.skip_images,
            skip_translation=request.skip_translation,
        )
        await _queue.put((job_id, gen_req))
        job_ids.append(job_id)
    _emit(batch_id, f"Batch queued: {count} stories, queue size now {_queue.qsize()}")
    return {
        "batch_id": batch_id,
        "job_ids": job_ids,
        "count": count,
        "queue_size": _queue.qsize(),
    }


@app.get("/api/queue")
async def get_queue_status():
    """Get overall queue status."""
    active = [j for j in jobs.values() if j["status"] not in ("complete", "failed", "queued")]
    queued = [j for j in jobs.values() if j["status"] == "queued"]
    completed = [j for j in jobs.values() if j["status"] == "complete"]
    failed = [j for j in jobs.values() if j["status"] == "failed"]
    return {
        "queue_size": _queue.qsize() if _queue else 0,
        "active": len(active),
        "queued": len(queued),
        "completed": len(completed),
        "failed": len(failed),
        "jobs": list(jobs.values()),
    }


@app.get("/api/logs")
async def get_logs(since: float = 0, limit: int = 100):
    """Get recent log entries. Pass since=timestamp to get only new logs."""
    entries = [e for e in _log_buffer if e["t"] > since]
    return {"logs": entries[-limit:]}


@app.get("/api/logs/stream")
async def stream_logs():
    """SSE endpoint — streams log entries in realtime."""
    async def event_gen():
        idx = len(_log_buffer)
        yield "data: {\"connected\": true}\n\n"
        while True:
            if idx < len(_log_buffer):
                for entry in _log_buffer[idx:]:
                    yield f"data: {json.dumps(entry)}\n\n"
                idx = len(_log_buffer)
            await asyncio.sleep(0.5)

    return StreamingResponse(event_gen(), media_type="text/event-stream")


@app.get("/api/status/{job_id}")
async def get_status(job_id: str):
    """Poll generation progress."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    return jobs[job_id]


@app.get("/api/stories")
async def list_stories():
    """List all generated stories."""
    stories_dir = settings.output_dir / "stories"
    stories = []
    for f in sorted(stories_dir.glob("*.json")):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            stories.append({
                "slug": data.get("slug", f.stem),
                "title": data.get("outline", {}).get("title", f.stem),
                "subtitle": data.get("outline", {}).get("subtitle", ""),
                "url": f"/stories/{f.stem}.html",
            })
        except (json.JSONDecodeError, KeyError):
            continue
    return {"stories": stories}


@app.get("/stories/{slug}.html", response_class=HTMLResponse)
async def serve_story(slug: str):
    """Serve a generated story HTML file."""
    path = settings.output_dir / "stories" / f"{slug}.html"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Story not found")
    return HTMLResponse(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
