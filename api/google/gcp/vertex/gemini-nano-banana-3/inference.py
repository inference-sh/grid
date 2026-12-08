"""
Gemini Nano Banana 3 via Vertex AI.

Image generation and editing with transparent backgrounds and mask-based editing.
The request fields come from google-genai 3.8.0 (ImageConfig.background,
Part.image_metadata.reference_type).
"""

import mimetypes
from enum import Enum
from google.genai import types
from inferencesh import BaseApp, BaseAppInput, BaseAppOutput, File, OutputMeta, ImageMeta, TextMeta, function
from pydantic import Field, model_validator
from typing import Optional, List

from .vertex_helper import (
    wrap_app_error,
    create_vertex_client,
    get_mime_type,
    OutputFormatEnum,
    SafetyToleranceEnum,
    calculate_dimensions,
    resize_image_to_max_pixels,
    build_image_generation_config,
    setup_logger,
    resolve_aspect_ratio,
    retry_on_resource_exhausted,
    RetryConfig,
    process_image_response,
    raise_no_images_error,
    build_image_output_meta,
)

MODEL_ID = "gemini-nano-banana-3"


class AspectRatioEnum(str, Enum):
    """Aspect ratios supported by Nano Banana 3."""
    auto = "auto"
    ratio_21_9 = "21:9"
    ratio_16_9 = "16:9"
    ratio_8_1 = "8:1"
    ratio_4_1 = "4:1"
    ratio_3_2 = "3:2"
    ratio_4_3 = "4:3"
    ratio_5_4 = "5:4"
    ratio_1_1 = "1:1"
    ratio_4_5 = "4:5"
    ratio_3_4 = "3:4"
    ratio_2_3 = "2:3"
    ratio_1_4 = "1:4"
    ratio_1_8 = "1:8"
    ratio_9_16 = "9:16"


class ResolutionEnum(str, Enum):
    """Resolutions supported by Nano Banana 3."""
    res_1k = "1K"
    res_2k = "2K"
    res_4k = "4K"


class BackgroundEnum(str, Enum):
    """Background transparency of the generated image."""
    auto = "auto"
    transparent = "transparent"
    opaque = "opaque"


class AppInput(BaseAppInput):
    prompt: str = Field(
        description="The prompt for image generation or editing. Describe what you want to create or change."
    )
    images: Optional[List[File]] = Field(
        None,
        max_length=14,
        description="Optional input images for editing (up to 14). When provided, the model edits them based on the prompt. Supported formats: JPEG, PNG, WebP, HEIC, HEIF"
    )
    mask: Optional[File] = Field(
        None,
        description="Optional mask for the first input image. White pixels mark the area to edit. Must have the same dimensions as the first image. Requires at least one input image."
    )
    context_files: Optional[List[File]] = Field(
        None,
        description="Optional video or PDF files passed as extra context (up to 10 videos). Supported formats: MP4, MOV, WebM, MPEG, PDF"
    )
    num_images: int = Field(1, ge=1, le=4, description="Number of images to generate.")
    aspect_ratio: AspectRatioEnum = Field(
        default=AspectRatioEnum.ratio_1_1,
        description="Aspect ratio. Supports extreme ratios like 1:4, 4:1, 1:8, 8:1. Use 'auto' to match the first input image."
    )
    resolution: ResolutionEnum = Field(
        default=ResolutionEnum.res_1k,
        description="Output resolution: 1K, 2K, 4K."
    )
    background: BackgroundEnum = Field(
        default=BackgroundEnum.auto,
        description="Background of the output. 'transparent' returns a PNG with an alpha channel and requires output_format png. 'auto' lets the model decide from the prompt."
    )
    output_format: OutputFormatEnum = Field(
        default=OutputFormatEnum.png,
        description="Output format for the generated images."
    )
    enable_google_search: bool = Field(
        default=False,
        description="Enable Google Search grounding (web and image search) for real-world subjects."
    )
    safety_tolerance: SafetyToleranceEnum = Field(
        default=SafetyToleranceEnum.block_none,
        description="Safety filter threshold."
    )
    retry_count: int = Field(
        default=2,
        ge=0,
        le=5,
        description="Number of automatic retries on 429 rate limit errors."
    )

    @model_validator(mode="after")
    def _check_combinations(self):
        if self.mask is not None and not [img for img in (self.images or []) if img is not None]:
            raise ValueError("mask requires at least one input image; it applies to the first one")
        if self.background == BackgroundEnum.transparent and self.output_format != OutputFormatEnum.png:
            raise ValueError("background 'transparent' requires output_format 'png'")
        return self


class AppOutput(BaseAppOutput):
    images: List[File] = Field(description="The generated or edited images")
    description: str = Field(default="", description="Text description from the model")


def _image_part(path: str, reference_type: Optional[str], logger) -> types.Part:
    """Image part downsized to 1MP, tagged BASE_IMAGE or MASK for a masked edit."""
    part = types.Part.from_bytes(
        data=resize_image_to_max_pixels(path, 1_000_000, logger),
        mime_type=get_mime_type(path, default="image/png"),
    )
    if reference_type:
        part.image_metadata = types.ImageMetadata(reference_type=reference_type)
    return part


class App(BaseApp):
    async def setup(self):
        self.logger = setup_logger(__name__)
        self.model_id = MODEL_ID
        self.client = create_vertex_client()
        self.logger.info("Gemini Nano Banana 3 (Vertex AI) initialized")

    def _build_contents(self, input_data: AppInput) -> list:
        images = [img for img in (input_data.images or []) if img is not None]
        masked = input_data.mask is not None

        contents = [input_data.prompt]
        for i, image in enumerate(images):
            if not image.exists():
                raise RuntimeError(f"Input image {i+1} does not exist: {image.path}")
            role = "BASE_IMAGE" if masked and i == 0 else None
            contents.append(_image_part(image.path, role, self.logger))
        if masked:
            if not input_data.mask.exists():
                raise RuntimeError(f"Mask does not exist: {input_data.mask.path}")
            contents.append(_image_part(input_data.mask.path, "MASK", self.logger))

        for f in input_data.context_files or []:
            if f is None:
                continue
            if not f.exists():
                raise RuntimeError(f"Context file does not exist: {f.path}")
            mime_type = get_mime_type(f.path, default=mimetypes.guess_type(f.path)[0] or f.content_type or "")
            if not (mime_type.startswith("video/") or mime_type == "application/pdf"):
                raise RuntimeError(f"Unsupported context file type {mime_type}: use video or PDF")
            self.logger.info(f"Adding context file ({mime_type})")
            with open(f.path, "rb") as fh:
                contents.append(types.Part.from_bytes(data=fh.read(), mime_type=mime_type))
        return contents

    def _build_config(self, input_data: AppInput, aspect_ratio: str) -> types.GenerateContentConfig:
        # Sampling parameters are omitted, as on Nano Banana 2.1, which rejects them.
        config = build_image_generation_config(
            aspect_ratio=aspect_ratio,
            resolution=input_data.resolution.value,
            output_format=input_data.output_format.value,
            temperature=None,
            top_p=None,
            top_k=None,
            safety_tolerance=input_data.safety_tolerance.value,
            enable_google_search=input_data.enable_google_search,
        )
        if input_data.background != BackgroundEnum.auto:
            config.image_config.background = input_data.background.value.upper()
        return config

    @function(annotations={
        "title": "Generate or edit images",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": True,
    })
    async def run(self, input_data: AppInput) -> AppOutput:
        """Generate images from a prompt, or edit input images, optionally inside a mask."""
        try:
            images = [img for img in (input_data.images or []) if img is not None]
            masked = input_data.mask is not None

            aspect_ratio_value = resolve_aspect_ratio(
                input_data.aspect_ratio.value,
                images or None,
                self.logger
            )
            self.logger.info(
                f"model={self.model_id} images={len(images)} masked={masked} "
                f"resolution={input_data.resolution.value} aspect={aspect_ratio_value} "
                f"background={input_data.background.value} format={input_data.output_format.value} "
                f"search={input_data.enable_google_search} prompt={input_data.prompt[:100]!r}"
            )

            contents = self._build_contents(input_data)
            config = self._build_config(input_data, aspect_ratio_value)

            results = []
            retry_config = RetryConfig(max_attempts=input_data.retry_count + 1)

            for i in range(input_data.num_images):
                self.logger.info(f"Generating image {i+1}/{input_data.num_images}...")

                async def _generate():
                    return self.client.models.generate_content(
                        model=self.model_id,
                        contents=contents,
                        config=config,
                    )

                response = await retry_on_resource_exhausted(_generate, config=retry_config, logger=self.logger)
                results.append(process_image_response(response, input_data.output_format.value, self.logger))

            output_images = [File(path=p) for r in results for p in r.image_paths]
            descriptions = [d for r in results for d in r.descriptions if d]

            if not output_images:
                raise_no_images_error(results)

            self.logger.info(f"Generated {len(output_images)} image(s)")

            width, height = calculate_dimensions(aspect_ratio_value, input_data.resolution.value)
            meta = build_image_output_meta(results, width, height)

            return AppOutput(
                images=output_images,
                description="\n".join(descriptions) if descriptions else "",
                output_meta=OutputMeta(
                    inputs=[TextMeta(**m) for m in meta["inputs"]],
                    outputs=[
                        TextMeta(**m) if m["type"] == "text" else ImageMeta(**{k: v for k, v in m.items() if k != "type"})
                        for m in meta["outputs"]
                    ],
                    extra={
                        "web_search": input_data.enable_google_search,
                        "background": input_data.background.value,
                        "masked": masked,
                    },
                )
            )

        except Exception as e:
            self.logger.error(f"Error: {e}")
            raise wrap_app_error(e, "Image generation failed") from e
