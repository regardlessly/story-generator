"""HTTP client for the local-imager image generation API."""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

import httpx

from config import settings


class ImageClient:
    """Async client for the local-imager service (port 9100)."""

    def __init__(self):
        self.base_url = settings.imager_base_url
        self.model = settings.imager_model
        self.poll_interval = settings.imager_poll_interval
        self.timeout = settings.imager_timeout

    async def generate_image(
        self,
        prompt: str,
        output_path: Path,
        width: int = 1024,
        height: int = 1024,
    ) -> Path:
        """Submit image generation, poll until complete, download result.

        Returns the local path to the saved image.
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            # Submit job
            resp = await client.post(
                f"{self.base_url}/api/v1/generate",
                json={
                    "prompt": prompt,
                    "model": self.model,
                    "width": width,
                    "height": height,
                },
            )
            resp.raise_for_status()
            job = resp.json()
            job_id = job["id"]

            # Poll for completion
            elapsed = 0.0
            while elapsed < self.timeout:
                await asyncio.sleep(self.poll_interval)
                elapsed += self.poll_interval

                status_resp = await client.get(
                    f"{self.base_url}/api/v1/status/{job_id}"
                )
                status_resp.raise_for_status()
                status = status_resp.json()

                if status["status"] == "complete":
                    # Download the image
                    image_url = status["image_url"]
                    if not image_url.startswith("http"):
                        image_url = f"{self.base_url}{image_url}"
                    img_resp = await client.get(image_url)
                    img_resp.raise_for_status()
                    output_path.write_bytes(img_resp.content)
                    return output_path

                if status["status"] == "failed":
                    raise RuntimeError(
                        f"Image generation failed for job {job_id}: {status.get('error')}"
                    )

            raise TimeoutError(f"Image generation timed out after {self.timeout}s for job {job_id}")

    async def generate_story_images(
        self,
        slug: str,
        cover_prompt: str,
        chapter_prompts: dict[int, str],
        end_prompt: str,
        output_dir: Path | None = None,
    ) -> dict[str, str]:
        """Generate all images for a story. Returns {key: filename} mapping.

        Keys: "cover", "ch1", "ch2", ..., "end"
        """
        out = output_dir or (settings.output_dir / "images")
        out.mkdir(parents=True, exist_ok=True)

        filenames: dict[str, str] = {}

        # Cover
        cover_file = f"{slug}_cover.png"
        await self.generate_image(cover_prompt, out / cover_file)
        filenames["cover"] = cover_file

        # Chapters
        for ch_num, prompt in sorted(chapter_prompts.items()):
            ch_file = f"{slug}_ch{ch_num}.png"
            await self.generate_image(prompt, out / ch_file)
            filenames[f"ch{ch_num}"] = ch_file

        # End
        end_file = f"{slug}_end.png"
        await self.generate_image(end_prompt, out / end_file)
        filenames["end"] = end_file

        return filenames
