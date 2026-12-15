import os
import asyncio
import base64
import logging
import time
from enum import Enum
from typing import List, Optional

from inferencesh import BaseApp, BaseAppInput, BaseAppOutput, File, function
from inferencesh import OutputMeta, ImageMeta, RawMeta
from inferencesh.images import ImageLimits, fit_image
from pydantic import BaseModel, Field, model_validator

from .bfl_helper import BFLClient, BFLAPIError, download_file

ENDPOINT = "/v1/flux-3.1-image"

# BFL takes 20 MB per image; base64 adds a third, so fit the raw bytes well under that.
IMAGE_LIMITS = ImageLimits(
    max_long_edge=4096,
    max_bytes=14 * 1024 * 1024,
    mime_types=("image/png", "image/jpeg", "image/webp"),
)


class AspectRatio(str, Enum):
    auto = "auto"
    match_first_image = "match_first_image"
    r21_9 = "21:9"
    r2_1 = "2:1"
    r16_9 = "16:9"
    r3_2 = "3:2"
    r7_5 = "7:5"
    r4_3 = "4:3"
    r5_4 = "5:4"
    r1_1 = "1:1"
    r4_5 = "4:5"
    r3_4 = "3:4"
    r5_7 = "5:7"
    r2_3 = "2:3"
    r9_16 = "9:16"
    r1_2 = "1:2"
    r9_21 = "9:21"


class Resolution(str, Enum):
    auto = "auto"
    match_first_image = "match_first_image"
    mp1 = "1MP"
    mp2 = "2MP"
    mp4 = "4MP"
    mp8 = "8MP"
    mp12 = "12MP"
    mp16 = "16MP"
    k1 = "1k"
    k2 = "2k"
    k4 = "4k"
    hd = "hd"
    fhd = "fhd"
    qhd = "qhd"
    uhd = "uhd"


class Mode(str, Enum):
    fast = "fast"
    quality = "quality"


class OutputFormat(str, Enum):
    jpeg = "jpeg"
    png = "png"


class Grounding(str, Enum):
    off = "off"
    auto = "auto"
    force = "force"


class BoundingBox(BaseModel):
    id: Optional[str] = Field(default=None, max_length=64, description="Name of the object. Default obj_N.")
    desc: Optional[str] = Field(default=None, max_length=1000, description="Description of the object.")
    bbox: Optional[List[float]] = Field(
        default=None, min_length=4, max_length=4,
        description="Box in the output as [y_min, x_min, y_max, x_max], 0-1 from the top-left corner.",
    )
    from_: Optional[str] = Field(
        default=None, alias="from",
        description="Edits only. ref_image_N for an object from input image N, or target for a new object.",
    )
    src_bbox: Optional[List[float]] = Field(default=None, min_length=4, max_length=4, description="Edits only. Box of the object in its input image.")
    tgt_bbox: Optional[List[float]] = Field(default=None, min_length=4, max_length=4, description="Edits only. Box of the object in the output.")

    model_config = {"populate_by_name": True}


class AppInput(BaseAppInput):
    prompt: str = Field(min_length=1, description="Prompt describing the image to generate, or the edit to make.")
    images: List[File] = Field(
        default_factory=list, max_length=10,
        description="Reference or input images for editing, up to 10 (9 when a mask is given). Image 1 is the edit target.",
    )
    mask: Optional[File] = Field(
        default=None,
        description="Black-and-white mask for a local edit of image 1. White may change, black is kept. Same aspect ratio as image 1.",
    )
    mode: Mode = Field(default=Mode.quality, description="fast is cheaper and quicker; quality is better for text, fine detail and multi-reference work.")
    aspect_ratio: AspectRatio = Field(default=AspectRatio.auto, description="Output aspect ratio. Ignored when width and height are set.")
    resolution: Resolution = Field(default=Resolution.auto, description="Output size (megapixels, 1k/2k/4k squares, or hd/fhd/qhd/uhd). Ignored when width and height are set.")
    width: Optional[int] = Field(default=None, ge=177, le=16384, description="Exact output width in pixels; set together with height. 0.25 to 16.8 MP total, aspect within 8:1.")
    height: Optional[int] = Field(default=None, ge=177, le=16384, description="Exact output height in pixels; set together with width.")
    grounding: Grounding = Field(default=Grounding.off, description="Web lookups for real-world references. off, auto (model decides) or force.")
    bounding_boxes: List[BoundingBox] = Field(default_factory=list, max_length=32, description="Where objects go in the output, up to 32 boxes.")
    output_format: OutputFormat = Field(default=OutputFormat.jpeg, description="Output image format.")
    safety_tolerance: int = Field(default=2, ge=0, le=4, description="Moderation tolerance, 0 strictest to 4.")

    @model_validator(mode="after")
    def _check(self):
        if (self.width is None) != (self.height is None):
            raise ValueError("width and height must be set together")
        if self.width is not None:
            px = self.width * self.height
            if px < 250000 or px > 16822272:
                raise ValueError("width x height must be between 250000 and 16822272 pixels")
            if max(self.width, self.height) > 8 * min(self.width, self.height):
                raise ValueError("aspect ratio must be within 8:1")
        if self.mask is not None:
            if not self.images:
                raise ValueError("mask needs at least one image (image 1 is the edit target)")
            if len(self.images) > 9:
                raise ValueError("with a mask, at most 9 images are allowed")
        if not self.images and "match_first_image" in (self.aspect_ratio.value, self.resolution.value):
            raise ValueError("match_first_image needs at least one image")
        return self


class AppOutput(BaseAppOutput):
    image: File = Field(description="Generated or edited image.")


def _b64(file: File) -> str:
    data, _mime = fit_image(file.path, IMAGE_LIMITS)
    return base64.b64encode(data).decode("ascii")


class App(BaseApp):
    async def setup(self, metadata):
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        api_key = os.environ.get("BFL_KEY")
        if not api_key:
            raise RuntimeError("BFL_KEY must be set")
        self.client = BFLClient(api_key=api_key, logger=self.logger)

    def _build_payload(self, d: AppInput) -> dict:
        payload = {
            "prompt": d.prompt,
            "mode": d.mode.value,
            "output_format": d.output_format.value,
            "safety_tolerance": d.safety_tolerance,
            "grounding": d.grounding.value,
        }
        if d.width is not None:
            payload["width"] = d.width
            payload["height"] = d.height
        else:
            payload["aspect_ratio"] = d.aspect_ratio.value
            payload["resolution"] = d.resolution.value
        if d.images:
            payload["images"] = [_b64(f) for f in d.images]
        if d.mask is not None:
            payload["mask"] = _b64(d.mask)
        if d.bounding_boxes:
            payload["bounding_boxes"] = [b.model_dump(by_alias=True, exclude_none=True) for b in d.bounding_boxes]
        return payload

    @function(annotations={
        "title": "Generate or edit image",
        "readOnlyHint": False, "destructiveHint": False,
        "idempotentHint": False, "openWorldHint": True,
    })
    async def run(self, input_data: AppInput) -> AppOutput:
        """Generate an image from a prompt, or edit input images, with FLUX 3.1 Image."""
        d = input_data
        payload = self._build_payload(d)
        task = "edit" if d.images else "t2i"
        self.logger.info("FLUX 3.1 %s: mode=%s ar=%s res=%s size=%sx%s images=%d mask=%s boxes=%d",
                         task, d.mode.value, d.aspect_ratio.value, d.resolution.value,
                         d.width, d.height, len(d.images), d.mask is not None, len(d.bounding_boxes))

        t0 = time.time()
        resp = await self.client.client.post(ENDPOINT, json=payload)
        if resp.status_code not in (200, 201):
            raise BFLAPIError(resp.status_code, resp.text[:1000])
        sub = resp.json()
        polling_url = sub.get("polling_url")
        if not polling_url:
            raise BFLAPIError(-1, "No polling_url in response: %s" % str(sub)[:500])
        cost = sub.get("cost")
        self.logger.info("Submitted id=%s cost=%s credits input_mp=%s output_mp=%s",
                         sub.get("id"), cost, sub.get("input_mp"), sub.get("output_mp"))

        deadline = t0 + 105 * 60
        last = None
        while True:
            await asyncio.sleep(1.0)
            result = await self.client.poll(polling_url)
            if result.status == "Ready":
                break
            if result.status in ("Error", "Failed", "Request Moderated", "Content Moderated", "Task not found"):
                raise RuntimeError("FLUX 3.1 task failed: %s" % result.status)
            if result.status != last:
                self.logger.info("Status: %s (%.0fs)", result.status, time.time() - t0)
                last = result.status
            if time.time() > deadline:
                raise RuntimeError("FLUX 3.1 task timed out after 105 minutes")
        if not result.sample_url:
            raise RuntimeError("No image URL in completed result")
        self.logger.info("Ready in %.1fs", time.time() - t0)

        suffix = ".png" if d.output_format == OutputFormat.png else ".jpg"
        path = await download_file(result.sample_url, suffix=suffix, logger=self.logger)

        from PIL import Image
        with Image.open(path) as im:
            w, h = im.size
        self.logger.info("Output %dx%d (%.2f MP)", w, h, w * h / 1e6)

        extra = {
            "model": "flux-3.1-image",
            "mode": d.mode.value,
            "task": task,
            "output_mp": sub.get("output_mp"),
        }
        if cost is not None:
            extra["credits"] = float(cost)
        return AppOutput(
            image=File(path=path),
            output_meta=OutputMeta(
                inputs=[ImageMeta(count=1) for _ in d.images],
                outputs=[
                    ImageMeta(width=w, height=h, count=1, extra={"mode": d.mode.value}),
                    RawMeta(extra=extra),
                ],
            ),
        )

    async def on_cancel(self):
        return True

    async def unload(self):
        await self.client.close()
