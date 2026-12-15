"""
Kling Image V4 (Kling Image 4.0)

Text-to-image and image-to-image on the Kling 4.0 image model, through the V2
endpoint POST /image-generation/kling-4.0. The mode follows the inputs: a prompt
alone generates from text, reference images (up to 10) make it image-to-image.
Single mode returns n independent images; series mode returns a set of related
images that share a group_id. Output at 2K, 4K or 8K.
"""

import base64
import io
import os
import logging
from typing import List, Literal, Optional

from inferencesh import BaseApp, BaseAppInput, BaseAppOutput, File, OutputMeta, ImageMeta
from inferencesh.images import ImageLimits, fit_image
from pydantic import Field

from .kling_helper import KlingClient, poll_task_v2
from .download_helper import download_file

MODEL = "kling-4.0"
MAX_REFERENCES = 10

# Kling takes jpg/png up to 30 MB, at least 300 px per side, aspect 2:5 to 5:2.
# Images are sent inline as base64 (no data: prefix), so keep them well under
# the byte limit; fit_image only ever downsizes.
REFERENCE_LIMITS = ImageLimits(
    max_long_edge=4096,
    max_bytes=10 * 1024 * 1024,
    mime_types=("image/png", "image/jpeg"),
)
MIN_SIDE = 300
MIN_RATIO = 2 / 5
MAX_RATIO = 5 / 2


class AppInput(BaseAppInput):
    """Kling Image 4.0 generation.

    Modes follow the inputs:
    - Text-to-image: prompt only
    - Image-to-image: prompt + 1-10 reference images (refer to them as @image_1, @image_2, ...)
    """

    prompt: str = Field(
        min_length=1,
        max_length=50000,
        description="What to generate. Reference images can be named in the prompt as @image_1, @image_2, ... in the order given. Up to 50,000 English characters (21,000 for other languages).",
        examples=["A cozy reading nook by a rainy window, warm lamp light, film photography"],
    )
    images: List[File] = Field(
        default_factory=list,
        max_length=MAX_REFERENCES,
        description="Optional reference images (up to 10) for image-to-image. jpg or png, at least 300 px per side, aspect ratio between 2:5 and 5:2. Each one is billed as an input.",
    )
    result_type: Literal["single", "series"] = Field(
        default="single",
        description="single: n independent images. series: a set of related images (storyboard, character sheet, product set) sized by series_amount.",
    )
    n: int = Field(
        default=1,
        ge=1,
        le=9,
        description="Number of independent images in single mode (1-9). Ignored in series mode.",
    )
    series_amount: Optional[int] = Field(
        default=4,
        ge=2,
        le=10,
        description="Number of images in series mode (2-10). Leave empty to let the model choose 2-10. Ignored in single mode.",
    )
    resolution: Literal["2k", "4k", "8k"] = Field(
        default="2k",
        description="Output resolution. Every output image is billed at this resolution.",
    )
    aspect_ratio: Literal["auto", "16:9", "9:16", "1:1", "4:3", "3:4", "3:2", "2:3", "21:9"] = Field(
        default="auto",
        description="Aspect ratio of the output images (width:height). auto picks one from the prompt and references.",
    )


class AppOutput(BaseAppOutput):
    images: List[File] = Field(description="The generated images, in the order Kling returns them (series order in series mode).")


def _suffix_for(path: str) -> str:
    with open(path, "rb") as f:
        head = f.read(12)
    if head.startswith(b"\x89PNG"):
        return ".png"
    if head.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return ".webp"
    return ".png"


def _image_size(data: bytes):
    from PIL import Image

    with Image.open(io.BytesIO(data)) as img:
        return img.width, img.height


class App(BaseApp):

    async def setup(self, metadata):
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        logging.getLogger("httpx").setLevel(logging.WARNING)

        api_key = os.environ.get("KLING_KEY")
        access_key = os.environ.get("KLING_ACCESS_KEY")
        secret_key = os.environ.get("KLING_SECRET_KEY")
        if api_key:
            self.client = KlingClient(api_key=api_key)
        elif access_key and secret_key:
            self.client = KlingClient(access_key=access_key, secret_key=secret_key)
        else:
            raise RuntimeError("Set KLING_KEY (V2) or KLING_ACCESS_KEY + KLING_SECRET_KEY (V1)")
        self.logger.info("Kling Image V4 initialized")

    async def on_cancel(self):
        return True

    def _reference(self, index: int, image: File) -> dict:
        """One refer_image entry: fitted (downsize only), checked, base64 without prefix."""
        ref_id = "image_%d" % index
        if not image.path or not os.path.exists(image.path):
            raise ValueError("%s: the image could not be read" % ref_id)
        data, mime = fit_image(image.path, REFERENCE_LIMITS)
        if mime not in REFERENCE_LIMITS.mime_types:
            raise ValueError("%s: unsupported image format %s; use jpg or png" % (ref_id, mime))
        try:
            width, height = _image_size(data)
        except Exception as exc:
            raise ValueError("%s: not a readable image (%s)" % (ref_id, exc))
        if min(width, height) < MIN_SIDE:
            raise ValueError(
                "%s is %dx%d; Kling needs at least %d px on each side" % (ref_id, width, height, MIN_SIDE)
            )
        ratio = width / height
        if ratio < MIN_RATIO or ratio > MAX_RATIO:
            raise ValueError(
                "%s is %dx%d; Kling needs an aspect ratio between 2:5 and 5:2" % (ref_id, width, height)
            )
        self.logger.info("%s: %dx%d %s, %d bytes" % (ref_id, width, height, mime, len(data)))
        return {"type": "refer_image", "url": base64.b64encode(data).decode(), "id": ref_id}

    async def run(self, input_data: AppInput) -> AppOutput:
        refs = input_data.images or []
        mode = "image-to-image" if refs else "text-to-image"

        contents = [{"type": "prompt", "text": input_data.prompt}]
        for i, image in enumerate(refs, start=1):
            contents.append(self._reference(i, image))

        settings = {
            "result_type": input_data.result_type,
            "resolution": input_data.resolution,
            "aspect_ratio": input_data.aspect_ratio,
        }
        if input_data.result_type == "single":
            settings["n"] = input_data.n
        else:
            settings["series_amount"] = input_data.series_amount if input_data.series_amount is not None else "auto"

        self.logger.info(
            "Mode: %s, refs: %d, settings: %s" % (mode, len(refs), settings)
        )
        task = await self.client.v2.image_generation(
            model=MODEL,
            contents=contents,
            settings=settings,
            options={"watermark_info": {"enabled": False}},
        )
        self.logger.info("Task created: %s" % task.id)
        result = await poll_task_v2(self.client, task.id, interval=3.0)

        image_outs = [o for o in (result.outputs or []) if o.type == "image" and o.url]
        if not image_outs:
            raise RuntimeError("No image URL in the result: %s" % (result.message or "no outputs"))
        self.logger.info(
            "Outputs: %d, usage: %s, billing: %s" % (len(image_outs), result.usage, result.billing)
        )

        files = []
        width = height = 0
        for o in image_outs:
            path = download_file(o.url, suffix=".img", logger=self.logger)
            final = path[: -len(".img")] + _suffix_for(path)
            os.replace(path, final)
            if not width:
                try:
                    with open(final, "rb") as f:
                        width, height = _image_size(f.read())
                except Exception:
                    pass
            files.append(File(path=final))

        output_meta = OutputMeta(
            inputs=[ImageMeta(count=len(refs))] if refs else [],
            outputs=[
                ImageMeta(
                    count=len(files),
                    width=width,
                    height=height,
                    extra={
                        "model": MODEL,
                        "mode": mode,
                        "resolution": input_data.resolution,
                        "result_type": input_data.result_type,
                        "billing": result.billing or [],
                    },
                )
            ],
        )
        return AppOutput(images=files, output_meta=output_meta)

    async def unload(self):
        await self.client.close()
