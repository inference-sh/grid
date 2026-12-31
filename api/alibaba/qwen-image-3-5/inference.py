"""
Qwen-Image 3.5 (Alibaba Model Studio / DashScope, International: Singapore).

DashScope synchronous multimodal-generation endpoint. Three functions:
text_to_image (default), edit_image (1-10 reference images), consistent_edit
(iterative editing of a single base image with consistent_edit=true).
Result URLs expire after 24 h, so every image is downloaded and returned as a file.
"""

import asyncio
import base64
import logging
import os
import re
import tempfile
import time
from typing import List, Literal, Optional

import httpx
from inferencesh import BaseApp, BaseAppInput, BaseAppOutput, File, ImageMeta, OutputMeta, function
from inferencesh.images import ImageLimits, fit_image
from pydantic import BaseModel, Field, field_validator, model_validator

MODEL = "qwen-image-3.5"
API_URL = "https://dashscope-intl.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
TWO_K_AREA = 2_250_000  # output area above this is billed as qima_output_2k
MIN_AREA, MAX_AREA = 512 * 512, 2048 * 2048
SIZE_PATTERN = r"^(auto|[1-9][0-9]{1,4}[x*][1-9][0-9]{1,4})$"
# Vendor: 1-8000 px per side, <= 10 MB, long:short <= 10:1. Sent inline as base64 data URIs.
INPUT_LIMITS = ImageLimits(
    max_long_edge=4096,
    max_bytes=7 * 1024 * 1024,
    mime_types=("image/png", "image/jpeg", "image/webp"),
)


def _parse_size(size: str) -> Optional[str]:
    """Validate 'WxH' / 'W*H' / 'auto'; return the DashScope form 'W*H' or None for auto."""
    if size == "auto":
        return None
    w, h = (int(v) for v in re.split(r"[x*]", size))
    if not (MIN_AREA <= w * h <= MAX_AREA):
        raise ValueError(f"size {w}x{h}: pixel area must be between 512x512 and 2048x2048")
    if max(w, h) > 8 * min(w, h):
        raise ValueError(f"size {w}x{h}: aspect ratio must be between 1:8 and 8:1")
    return f"{w}*{h}"


class CommonInput(BaseAppInput):
    prompt: str = Field(min_length=1, max_length=12000,
                        description="What to generate or how to edit. Refer to reference images as 'Image 1', 'Image 2', ... in input order.")
    n: int = Field(default=1, ge=1, le=6, description="Number of images to generate (1-6).")
    size: str = Field(
        default="auto", pattern=SIZE_PATTERN,
        description="Output size as WIDTHxHEIGHT (e.g. 1024x1024, 1536x1920) or 'auto'. Area 512x512 to 2048x2048, aspect 1:8 to 8:1. Area above 2,250,000 px is billed as 2K.",
    )
    seed: Optional[int] = Field(default=None, ge=0, le=2147483647, description="Random seed (0-2147483647). Random if empty.")
    prompt_extend: bool = Field(default=True, description="Let the model rewrite the prompt (recommended, especially for short prompts).")
    prompt_extend_mode: Literal["agent", "direct"] = Field(
        default="agent", description="Rewrite method when prompt_extend is on: 'agent' (agentic, default) or 'direct'.")
    enable_thinking: bool = Field(default=True, description="Think while rewriting the prompt (better quality, slower). Only with prompt_extend.")
    watermark: bool = Field(default=False, description="Add a visible watermark.")

    @field_validator("size")
    @classmethod
    def _check_size(cls, v: str) -> str:
        _parse_size(v)
        return v


class TextToImageInput(CommonInput):
    force_rgba: bool = Field(default=False, description="Force RGBA output with an alpha channel (transparent backgrounds).")


class EditImageInput(CommonInput):
    images: List[File] = Field(min_length=1, max_length=10,
                               description="Reference images (1-10). JPG, PNG, WEBP, BMP, TIFF or GIF; up to 8000 px per side.")
    force_rgba: bool = Field(default=False, description="Force RGBA output with an alpha channel (transparent backgrounds).")


class ConsistentEditInput(CommonInput):
    image: File = Field(description="The base image to edit. Areas outside the requested edit are preserved. Feed a previous result back in to keep editing.")


class Usage(BaseModel):
    input_image_count: int = Field(description="Input images billed by the vendor.")
    output_image_count: int = Field(description="Output images billed by the vendor.")
    output_image_type: str = Field(description="Vendor output tier: qima_output_1k (area <= 2,250,000 px) or qima_output_2k.")
    output_width: int = Field(description="Output width in pixels.")
    output_height: int = Field(description="Output height in pixels.")


class AppOutput(BaseAppOutput):
    images: List[File] = Field(description="Generated images (PNG).")
    usage: Usage = Field(description="Vendor usage of this call, as billed.")


class App(BaseApp):
    async def setup(self, config):
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        key = os.environ.get("DASHSCOPE_API_KEY")
        if not key:
            raise RuntimeError("DASHSCOPE_API_KEY is required (dashscope credential).")
        self.client = httpx.AsyncClient(
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            timeout=httpx.Timeout(900.0, connect=30.0),
        )
        self.bare = httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=30.0), follow_redirects=True)

    async def unload(self):
        await self.client.aclose()
        await self.bare.aclose()

    # ---- helpers ----
    def _image_part(self, f: File) -> dict:
        data, mime = fit_image(f.path, INPUT_LIMITS)
        return {"image": "data:%s;base64,%s" % (mime, base64.b64encode(data).decode())}

    def _parameters(self, inp: CommonInput, **extra) -> dict:
        p = {"n": inp.n, "watermark": inp.watermark, "prompt_extend": inp.prompt_extend}
        if inp.prompt_extend:
            p["prompt_extend_mode"] = inp.prompt_extend_mode
            p["enable_thinking"] = inp.enable_thinking
        size = _parse_size(inp.size)
        if size:
            p["size"] = size
        if inp.seed is not None:
            p["seed"] = inp.seed
        p.update({k: v for k, v in extra.items() if v})
        return p

    async def _post(self, body: dict) -> dict:
        for attempt in range(4):
            t0 = time.time()
            r = await self.client.post(API_URL, json=body)
            self.logger.info("dashscope status=%s in %.1fs request_id=%s", r.status_code, time.time() - t0,
                             r.headers.get("x-request-id") or "")
            if r.status_code == 429 and attempt < 3:  # no task created on 429
                await asyncio.sleep(float(r.headers.get("Retry-After") or 5 * (attempt + 1)))
                continue
            try:
                data = r.json()
            except Exception:
                raise RuntimeError("DashScope HTTP %s: %s" % (r.status_code, r.text[:500]))
            if r.status_code != 200 or data.get("code"):
                raise RuntimeError("DashScope error %s (%s): %s" % (r.status_code, data.get("code"), data.get("message")))
            return data
        raise RuntimeError("DashScope rate limited (429) after retries")

    async def _download(self, url: str) -> str:
        fd, path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        async with self.bare.stream("GET", url) as r:
            r.raise_for_status()
            with open(path, "wb") as fh:
                async for chunk in r.aiter_bytes(1 << 16):
                    fh.write(chunk)
        return path

    async def _generate(self, fn: str, inp: CommonInput, images: List[File], **extra) -> AppOutput:
        content = [self._image_part(f) for f in images] + [{"text": inp.prompt}]
        body = {"model": MODEL, "input": {"messages": [{"role": "user", "content": content}]},
                "parameters": self._parameters(inp, **extra)}
        self.logger.info("%s: %d input image(s), params=%s", fn, len(images), body["parameters"])
        data = await self._post(body)

        urls = []
        for choice in (data.get("output") or {}).get("choices") or []:
            for item in (choice.get("message") or {}).get("content") or []:
                if isinstance(item, dict) and item.get("image"):
                    urls.append(item["image"])
        if not urls:
            raise RuntimeError("DashScope returned no images: %s" % str(data)[:500])
        paths = [await self._download(u) for u in urls]

        u = data.get("usage") or {}
        w = int(u.get("output_width") or u.get("width") or 0)
        h = int(u.get("output_height") or u.get("height") or 0)
        if not (w and h):
            from PIL import Image
            with Image.open(paths[0]) as im:
                w, h = im.size
        out_type = u.get("output_image_type") or ("qima_output_2k" if w * h > TWO_K_AREA else "qima_output_1k")
        usage = Usage(
            input_image_count=int(u.get("input_image_count", len(images))),
            output_image_count=int(u.get("output_image_count", len(paths))),
            output_image_type=out_type,
            output_width=w, output_height=h,
        )
        self.logger.info("usage: function=%s input_image_count=%d output_image_count=%d output_image_type=%s size=%dx%d files=%d",
                         fn, usage.input_image_count, usage.output_image_count, usage.output_image_type, w, h, len(paths))
        inputs = [ImageMeta(count=usage.input_image_count, extra={"input_image_type": u.get("input_image_type", "")})] \
            if usage.input_image_count else []
        meta = OutputMeta(
            inputs=inputs,
            outputs=[ImageMeta(width=w, height=h, count=usage.output_image_count,
                               extra={"output_image_type": out_type, "function": fn})],
        )
        return AppOutput(images=[File(path=p) for p in paths], usage=usage, output_meta=meta)

    # ---- functions ----
    @function(annotations={"title": "Text to image", "readOnlyHint": False, "destructiveHint": False,
                           "idempotentHint": False, "openWorldHint": True})
    async def text_to_image(self, input_data: TextToImageInput) -> AppOutput:
        """Generate images from a text prompt with Qwen-Image 3.5."""
        return await self._generate("text_to_image", input_data, [], force_rgba=input_data.force_rgba)

    @function(annotations={"title": "Edit image", "readOnlyHint": False, "destructiveHint": False,
                           "idempotentHint": False, "openWorldHint": True})
    async def edit_image(self, input_data: EditImageInput) -> AppOutput:
        """Edit or combine 1-10 reference images following the prompt."""
        return await self._generate("edit_image", input_data, input_data.images, force_rgba=input_data.force_rgba)

    @function(annotations={"title": "Consistent edit", "readOnlyHint": False, "destructiveHint": False,
                           "idempotentHint": False, "openWorldHint": True})
    async def consistent_edit(self, input_data: ConsistentEditInput) -> AppOutput:
        """Iteratively edit one base image, preserving everything outside the requested change (consistent_edit=true)."""
        return await self._generate("consistent_edit", input_data, [input_data.image], consistent_edit=True)
