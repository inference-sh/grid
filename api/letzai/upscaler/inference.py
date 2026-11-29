"""
LetzAI Upscaler via the LetzAI public API (https://api.letz.ai).

LetzAI's tiled upscaler (mode "letzai") takes an image to 4K-36K. The app
uploads the source as a LetzAI user asset, creates an upscale job, polls it
until it is ready, and downloads the full-size result.
"""

import asyncio
import logging
import os
import tempfile
import time
from enum import Enum
from typing import Any, Dict, Optional

import httpx
from PIL import Image
from inferencesh import BaseApp, BaseAppInput, BaseAppOutput, File, ImageMeta, OutputMeta, RawMeta, function
from inferencesh.images import ImageLimits, fit_image
from pydantic import Field

API_BASE = "https://api.letz.ai"
MODE = "letzai"

# Results run to gigapixel sizes; Pillow would refuse them as decompression bombs.
Image.MAX_IMAGE_PIXELS = None


class ResolutionEnum(str, Enum):
    r4k = "4k"
    r8k = "8k"
    r12k = "12k"
    r16k = "16k"
    r24k = "24k"
    r32k = "32k"
    r36k = "36k"


# Output tier -> LetzAI `size` code (LetzAI worker SIZE_TO_TIER).
SIZE_CODE: Dict[str, int] = {"4k": 8, "8k": 12, "12k": 14, "16k": 16, "24k": 24, "32k": 32, "36k": 36}

# List price in LetzAI credits per tier, from GET https://api.letz.ai/catalog
# (upscale-letzai, capabilities.upscaling.pricing). Used when the quote call fails.
LIST_CREDITS: Dict[str, int] = {
    "4k": 315,
    "8k": 875,
    "12k": 2100,
    "16k": 3500,
    "24k": 6860,
    "32k": 10920,
    "36k": 13650,
}

# LetzAI's upload route takes jpg/jpeg/png/gif/webp; anything else is re-encoded.
LIMITS = ImageLimits(mime_types=("image/jpeg", "image/png", "image/webp"))
EXTENSION = {"image/jpeg": "jpg", "image/png": "png", "image/webp": "webp"}

POLL_INTERVAL_S = 5.0
# Tasks stop at 120 minutes; leave room for the download.
POLL_DEADLINE_S = 105 * 60


class AppInput(BaseAppInput):
    image: File = Field(description="Image to upscale (jpeg, png or webp; other formats are converted to png).")
    resolution: ResolutionEnum = Field(
        default=ResolutionEnum.r4k,
        description="Output resolution on the long edge: 4k (4096 px) up to 36k (36864 px).",
    )
    strength: int = Field(
        default=1,
        ge=1,
        le=3,
        description="Detail reconstruction. 1 stays closest to the source, 3 adds the most micro-detail.",
    )


class AppOutput(BaseAppOutput):
    image: File = Field(description="Upscaled image.")
    width: int = Field(description="Width of the upscaled image in pixels.")
    height: int = Field(description="Height of the upscaled image in pixels.")


class LetzAIError(RuntimeError):
    pass


def _error_text(resp: httpx.Response) -> str:
    try:
        body = resp.json()
        msg = body.get("message") if isinstance(body, dict) else None
        if isinstance(msg, list):
            msg = "; ".join(str(m) for m in msg)
        return str(msg or body)
    except Exception:
        return resp.text[:500]


class App(BaseApp):
    async def setup(self):
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        key = os.environ.get("LETZAI_API_KEY")
        if not key:
            raise RuntimeError("LETZAI_API_KEY is not set")
        self.client = httpx.AsyncClient(
            base_url=API_BASE,
            headers={"Authorization": f"Bearer {key}"},
            timeout=httpx.Timeout(60.0, connect=15.0),
        )
        # Bare client for pre-signed S3 uploads and result downloads: no auth header.
        self.bare = httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=15.0), follow_redirects=True)
        self.upscale_id: Optional[str] = None

    async def _request(self, method: str, path: str, *, retry_5xx: bool, **kwargs) -> httpx.Response:
        """Call the LetzAI API. 429 is always retried; 5xx only when the call is safe to repeat."""
        for attempt in range(5):
            resp = await self.client.request(method, path, **kwargs)
            retryable = resp.status_code == 429 or (retry_5xx and resp.status_code >= 500)
            if not retryable or attempt == 4:
                break
            wait = float(resp.headers.get("retry-after") or 2 ** (attempt + 1))
            self.logger.warning(f"LetzAI {method} {path}: {resp.status_code}, retrying in {wait:.0f}s")
            await asyncio.sleep(min(wait, 60.0))
        if resp.status_code == 401:
            raise LetzAIError(f"LetzAI refused the API key (401): {_error_text(resp)}")
        if resp.status_code == 402:
            raise LetzAIError(f"LetzAI account has too few credits for this upscale (402): {_error_text(resp)}")
        if resp.status_code >= 400:
            raise LetzAIError(f"LetzAI {method} {path} failed ({resp.status_code}): {_error_text(resp)}")
        return resp

    async def _quote(self, tier: str) -> Optional[float]:
        """LetzAI's own estimate for this upscale; None when the quote route fails."""
        try:
            resp = await self.client.post(
                "/generations/quote",
                json={"type": "upscale", "baseModel": MODE, "mode": tier, "size": SIZE_CODE[tier]},
            )
            if resp.status_code >= 400:
                self.logger.warning(f"LetzAI quote failed ({resp.status_code}): {_error_text(resp)}")
                return None
            credits = resp.json().get("credits")
            return float(credits) if isinstance(credits, (int, float)) else None
        except Exception as exc:
            self.logger.warning(f"LetzAI quote failed: {exc}")
            return None

    async def _upload(self, image: File) -> str:
        data, mime = fit_image(image.path, LIMITS)
        ext = EXTENSION.get(mime, "png")
        name = os.path.basename(image.filename or image.path or "image")
        resp = await self._request(
            "POST",
            "/user-assets",
            retry_5xx=False,
            json={"extension": ext, "originalFilename": name, "mimeType": mime, "fileSize": len(data)},
        )
        asset = resp.json()
        upload_url, image_url = asset.get("uploadUrl"), asset.get("imageUrl")
        if not upload_url or not image_url:
            raise LetzAIError(f"LetzAI /user-assets returned no uploadUrl/imageUrl: {asset}")
        put = await self.bare.put(upload_url, content=data, headers={"Content-Type": mime})
        if put.status_code >= 400:
            raise LetzAIError(f"Upload to LetzAI storage failed ({put.status_code}): {put.text[:300]}")
        self.logger.info(f"Uploaded source to LetzAI: asset={asset.get('id')} {len(data)} bytes {mime}")
        return image_url

    async def _poll(self, upscale_id: str) -> Dict[str, Any]:
        start = time.monotonic()
        last_progress = None
        while True:
            job = (await self._request("GET", f"/upscale/{upscale_id}", retry_5xx=True)).json()
            status = job.get("status")
            progress = job.get("progress")
            if progress != last_progress:
                self.logger.info(f"LetzAI upscale {upscale_id}: status={status} progress={progress}")
                last_progress = progress
            if status == "ready":
                return job
            if status == "failed":
                raise LetzAIError(f"LetzAI upscale failed: {job.get('statusDetail') or 'no detail given'}")
            if time.monotonic() - start > POLL_DEADLINE_S:
                raise LetzAIError(f"LetzAI upscale {upscale_id} not ready after {POLL_DEADLINE_S // 60} minutes")
            await asyncio.sleep(POLL_INTERVAL_S)

    async def _download(self, url: str) -> str:
        suffix = os.path.splitext(url.split("?", 1)[0])[1] or ".jpg"
        fd, path = tempfile.mkstemp(suffix=suffix)
        os.close(fd)
        t0 = time.monotonic()
        async with self.bare.stream("GET", url) as resp:
            if resp.status_code >= 400:
                raise LetzAIError(f"Downloading the LetzAI result failed ({resp.status_code})")
            with open(path, "wb") as f:
                async for chunk in resp.aiter_bytes(1 << 20):
                    f.write(chunk)
        size = os.path.getsize(path)
        self.logger.info(f"Downloaded result: {size / 1e6:.1f} MB in {time.monotonic() - t0:.1f}s")
        return path

    @function(
        annotations={
            "title": "Upscale image",
            "readOnlyHint": False,
            "destructiveHint": False,
            "idempotentHint": False,
            "openWorldHint": True,
        }
    )
    async def run(self, input_data: AppInput) -> AppOutput:
        """Upscale an image to 4K-36K with LetzAI's tiled upscaler."""
        tier = input_data.resolution.value
        t0 = time.monotonic()

        quoted = await self._quote(tier)
        credits = quoted if quoted is not None else float(LIST_CREDITS[tier])
        self.logger.info(f"tier={tier} strength={input_data.strength} credits={credits} (quote={quoted})")

        image_url = await self._upload(input_data.image)

        # Create is not idempotent: retry 429 only (no job was made), never 5xx.
        created = (
            await self._request(
                "POST",
                "/upscale",
                retry_5xx=False,
                json={
                    "imageUrl": image_url,
                    "type": "image",
                    "mode": MODE,
                    "generationSettings": {"mode": MODE, "strength": input_data.strength},
                    "size": SIZE_CODE[tier],
                    "strength": input_data.strength,
                },
            )
        ).json()
        self.upscale_id = created.get("id")
        if not self.upscale_id:
            raise LetzAIError(f"LetzAI /upscale returned no id: {created}")
        self.logger.info(f"Created LetzAI upscale {self.upscale_id}")

        job = await self._poll(self.upscale_id)
        versions = job.get("imageVersions") or {}
        url = versions.get("original") if isinstance(versions, dict) else None
        if not url:
            raise LetzAIError(f"LetzAI upscale {self.upscale_id} is ready but has no original image: {versions}")

        path = await self._download(url)
        with Image.open(path) as im:
            width, height = im.size
        self.logger.info(f"Done: {width}x{height} in {time.monotonic() - t0:.0f}s")

        return AppOutput(
            image=File(path=path),
            width=width,
            height=height,
            output_meta=OutputMeta(
                outputs=[
                    ImageMeta(width=width, height=height, resolution_mp=round(width * height / 1e6, 2), count=1),
                    RawMeta(extra={"credits": credits, "tier": tier, "strength": input_data.strength}),
                ]
            ),
        )

    async def on_cancel(self):
        # LetzAI documents no cancel route; DELETE /upscale/{id} only removes the record.
        if self.upscale_id:
            self.logger.info(f"Cancelled; LetzAI upscale {self.upscale_id} keeps running on their side")
        return True

    async def unload(self):
        await self.client.aclose()
        await self.bare.aclose()
