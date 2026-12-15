"""
Figure Captioning — GPT-4o Vision (async concurrent)
=====================================================
Each figure is sent to GPT-4o vision concurrently using asyncio + AsyncOpenAI.
For 10 figures this takes ~1-2s total instead of 10-20s sequentially.

detail level:
- ≥ 300×300 px → "high"  (dense charts/tables with data labels)
- < 300×300 px → "low"   (logos, icons, decorative photos — flat 85 tokens)
"""

import asyncio
import base64
import json
from pathlib import Path

from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv(override=True)

# Maximum concurrent vision API calls.
# Keeps us well inside OpenAI's default rate limits (3500 RPM for gpt-4o).
_MAX_CONCURRENT = 10


def _encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _image_media_type(image_path: str) -> str:
    suffix = Path(image_path).suffix.lower()
    return {
        ".jpg":  "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png":  "image/png",
        ".gif":  "image/gif",
        ".webp": "image/webp",
    }.get(suffix, "image/png")


def _choose_detail(image_path: str) -> str:
    """Use 'high' only for large images that likely contain data labels."""
    try:
        from PIL import Image as _PILImage
        with _PILImage.open(image_path) as img:
            w, h = img.size
        return "high" if w >= 300 and h >= 300 else "low"
    except Exception:
        return "low"


_CAPTION_SYSTEM = (
    "You are a document intelligence assistant analyzing pages from an insurance "
    "product brochure.  When shown a figure, chart, diagram, or photo, describe "
    "what it shows in 1-3 sentences focused on its relevance to insurance benefits, "
    "policy features, costs, or customer scenarios.  Be specific — name any numbers, "
    "labels, or data points visible in the image."
)


class ImageCaptioning:

    def __init__(self, model: str = "gpt-4o"):
        self.model  = model
        self.client = AsyncOpenAI(timeout=90, max_retries=1)
        print(f"ImageCaptioning using {model} (async concurrent vision)")

    # ------------------------------------------------------------------
    # Single caption (async)
    # ------------------------------------------------------------------

    async def _caption_one(self, figure: dict, semaphore: asyncio.Semaphore) -> dict:
        image_path = figure["image_path"]
        async with semaphore:
            try:
                b64    = _encode_image(image_path)
                mime   = _image_media_type(image_path)
                detail = _choose_detail(image_path)

                response = await self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": _CAPTION_SYSTEM},
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url":    f"data:{mime};base64,{b64}",
                                        "detail": detail,
                                    },
                                },
                                {
                                    "type": "text",
                                    "text": (
                                        "Describe this figure from the insurance brochure. "
                                        "Focus on any visible data, labels, or policy details."
                                    ),
                                },
                            ],
                        },
                    ],
                    max_tokens=200,
                    temperature=0,
                )
                caption = response.choices[0].message.content.strip()
            except Exception as exc:
                caption = f"Figure at {Path(image_path).name} — could not caption: {exc}"

        return {
            "figure_id":  figure["figure_id"],
            "page":       figure["page"],
            "image_path": image_path,
            "caption":    caption,
        }

    # ------------------------------------------------------------------
    # Process all figures concurrently
    # ------------------------------------------------------------------

    def process_figures(self, figures_json_path: str) -> list[dict]:

        with open(figures_json_path, "r", encoding="utf-8") as f:
            figures = json.load(f)

        if not figures:
            return []

        total = len(figures)
        print(f"  Captioning {total} figure(s) concurrently (max {_MAX_CONCURRENT} at once)...")

        semaphore = asyncio.Semaphore(_MAX_CONCURRENT)

        async def _run_all():
            tasks = [self._caption_one(fig, semaphore) for fig in figures]
            results = await asyncio.gather(*tasks)
            return list(results)

        # Works whether or not there is already a running event loop
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # Inside Jupyter / FastAPI — schedule as a task
                import nest_asyncio
                nest_asyncio.apply()
                results = loop.run_until_complete(_run_all())
            else:
                results = loop.run_until_complete(_run_all())
        except RuntimeError:
            results = asyncio.run(_run_all())

        for r in results:
            print(f"  [{r['figure_id']}] pg{r['page']} → {r['caption'][:80]}")

        return results

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------

    def save_results(self, results: list[dict], output_path: str) -> None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=4, ensure_ascii=False)
        print(f"  Saved {len(results)} captions → {output_path}")


if __name__ == "__main__":

    captioner = ImageCaptioning()
    captions  = captioner.process_figures("data/extracted_figures/figures.json")
    captioner.save_results(captions, "data/intermediate/image_captions.json")
