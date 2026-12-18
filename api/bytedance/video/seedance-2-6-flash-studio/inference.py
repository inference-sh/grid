"""
Seedance 2.6 Flash Studio - BytePlus Video Generation with Asset Library

ByteDance's Seedance 2.6 Flash (BytePlus ModelArk model dreamina-seedance-2-6-flash-261215)
through the /contents/generations task API. 720p and 1080p, 4-30 s at 24 fps.

Studio variant: every reference (images, videos, audios, the frames and the video to
edit or extend) is uploaded to the BytePlus private virtual portrait library
(asset group per safety_identifier) and sent as an asset:// URI. Needs BYTEPLUS_AK/SK.

Functions:
    generate_video      text-to-video, first-frame and first+last-frame image-to-video (default)
    reference_to_video  multimodal references: up to 10 images, 5 videos, 5 audios
    edit_video          edit an input video by instruction (optional reference images)
    extend_video        continue an input video

Every function reports billing usage in output_meta: output resolution and seconds,
input video seconds, whether a video input was present, the tokens BytePlus returned,
and the token estimate width*height*24*(input+output seconds)/1024.
"""

from enum import Enum
from types import SimpleNamespace
from typing import Any, ClassVar, List, Optional

from inferencesh import BaseAppInput, BaseAppOutput, File, OutputMeta, function
from pydantic import Field

from .byteplus_helper import probe_video
from .seedance_base import SeedanceApp, SeedanceStudioApp

FPS = 24
GEN_ANNOTATIONS = {
    "readOnlyHint": False,
    "destructiveHint": False,
    "idempotentHint": False,
    "openWorldHint": True,
}


class ResolutionEnum(str, Enum):
    p720 = "720p"
    p1080 = "1080p"


class RatioEnum(str, Enum):
    adaptive = "adaptive"
    r21_9 = "21:9"
    r16_9 = "16:9"
    r4_3 = "4:3"
    r1_1 = "1:1"
    r3_4 = "3:4"
    r9_16 = "9:16"


class OutputFormatEnum(str, Enum):
    mp4 = "mp4"
    mov = "mov"


PROMPT_DESC = (
    "Text prompt describing the video. Refer to inputs in order as @Image1, @Video1, @Audio1 "
    "(e.g. '@Image1 is the character, @Video1 provides the motion')."
)


class CommonInput(BaseAppInput):
    resolution: ResolutionEnum = Field(default=ResolutionEnum.p720, description="Output resolution: 720p or 1080p.")
    generate_audio: bool = Field(default=True, description="Generate synchronized audio with the video.")
    output_format: OutputFormatEnum = Field(default=OutputFormatEnum.mp4, description="Output container. MOV keeps higher color precision.")
    seed: int = Field(default=-1, ge=-1, le=4294967295, description="Seed for reproducibility (-1 for random).")
    watermark: bool = Field(default=False, description="Add a watermark to the output video.")
    safety_identifier: Optional[str] = Field(default=None, max_length=64, description="Stable, unique end-user id (e.g. a hash of the user id) for the provider's safety policy. Also names the private asset group the references are uploaded to.")


class GenerateVideoInput(CommonInput):
    """Text-to-video, or image-to-video from a first frame (and optional last frame)."""
    prompt: str = Field(default="", description=PROMPT_DESC + " Required when no image is given.",
                        examples=["A paper boat drifts down a rainy city gutter, macro shot, soft light."])
    image: Optional[File] = Field(default=None, description="First-frame image. With it, the ratio follows the image.")
    end_image: Optional[File] = Field(default=None, description="Last-frame image. Requires image.")
    ratio: RatioEnum = Field(default=RatioEnum.adaptive, description="Aspect ratio for text-to-video. Image-to-video always uses adaptive.")
    duration: int = Field(default=5, ge=4, le=30, description="Duration in seconds (4-30).")


class ReferenceToVideoInput(CommonInput):
    """Video from multimodal references."""
    prompt: str = Field(description=PROMPT_DESC, min_length=1,
                        examples=["@Image1 is the character. She walks through a neon market at night."])
    reference_images: List[File] = Field(default_factory=list, max_length=10, description="Reference images (up to 10).")
    reference_videos: List[File] = Field(default_factory=list, max_length=5, description="Reference videos (up to 5; each 2-30s, total at most 30s; mp4/mov).")
    reference_audios: List[File] = Field(default_factory=list, max_length=5, description="Reference audios (up to 5; each 2-30s, total at most 30s; wav/mp3).")
    ratio: RatioEnum = Field(default=RatioEnum.adaptive, description="Aspect ratio. Forced to adaptive when a reference video is given.")
    duration: int = Field(default=5, ge=4, le=30, description="Duration in seconds (4-30).")


class EditVideoInput(CommonInput):
    """Edit a video by instruction."""
    prompt: str = Field(description="Editing instruction, e.g. 'Edit @Video1: replace the sky with a sunset.'", min_length=1)
    video: File = Field(description="Video to edit (2-30s, mp4/mov). The output keeps its length and ratio.")
    reference_images: List[File] = Field(default_factory=list, max_length=10, description="Optional reference images for the edit (up to 10), as @Image1...")


class ExtendVideoInput(CommonInput):
    """Continue a video."""
    prompt: str = Field(default="", description="What happens next, e.g. 'Extend @Video1: the camera pulls back to reveal the city.'")
    video: File = Field(description="Video to extend (2-30s, mp4/mov).")
    duration: int = Field(default=5, ge=4, le=30, description="Duration of the generated video in seconds (4-30).")


class AppOutput(BaseAppOutput):
    video: File = Field(description="The generated video file.")


def _request(inp, *, prompt, image=None, end_image=None, reference_images=None, reference_videos=None,
             reference_audios=None, ratio="adaptive", duration=5, task_type="auto"):
    """The request object seedance_base reads (attribute access, enums with .value)."""
    return SimpleNamespace(
        prompt=prompt or "",
        image=image,
        end_image=end_image,
        reference_images=list(reference_images or []),
        reference_videos=list(reference_videos or []),
        reference_audios=list(reference_audios or []),
        resolution=inp.resolution,
        ratio=RatioEnum(ratio),
        duration=duration,
        generate_audio=inp.generate_audio,
        seed=inp.seed,
        watermark=inp.watermark,
        safety_identifier=inp.safety_identifier,
        output_format=inp.output_format.value,
        task_type=SimpleNamespace(value=task_type),
        draft=False,
    )


class App(SeedanceStudioApp):
    display_name: ClassVar[str] = "Seedance 2.6 Flash Studio"
    model_id: ClassVar[str] = "dreamina-seedance-2-6-flash-261215"
    supports_audio_only: ClassVar[bool] = True
    force_adaptive_ratio: ClassVar[bool] = True
    OutputType: ClassVar[Any] = AppOutput

    def _build_output_meta(self, input_data, result, mode, video_path) -> OutputMeta:
        meta = super()._build_output_meta(input_data, result, mode, video_path)
        out = meta.outputs[0]
        input_video_seconds = 0.0
        for v in input_data.reference_videos:
            if v and v.exists():
                input_video_seconds += float(probe_video(v.path).get("seconds", 0.0) or 0.0)
        has_video_input = bool(input_data.reference_videos)
        output_seconds = float(out.seconds or 0.0)
        width, height = out.width or 0, out.height or 0
        estimated_tokens = int(width * height * FPS * (input_video_seconds + output_seconds) / 1024)
        out.extra.update({
            "resolution": input_data.resolution.value,
            "output_seconds": round(output_seconds, 3),
            "input_video_seconds": round(input_video_seconds, 3),
            "has_video_input": has_video_input,
            "estimated_tokens": estimated_tokens,
        })
        self.logger.info(
            "usage: resolution=%s size=%dx%d output_seconds=%.3f input_video_seconds=%.3f "
            "has_video_input=%s total_tokens=%s estimated_tokens=%d generate_audio=%s mode=%s"
            % (input_data.resolution.value, width, height, output_seconds, input_video_seconds,
               has_video_input, out.extra.get("total_tokens"), estimated_tokens,
               input_data.generate_audio, mode)
        )
        return meta

    async def _go(self, req) -> AppOutput:
        return await SeedanceApp.run(self, req, None)

    @function(annotations={"title": "Generate video (text or image to video)", **GEN_ANNOTATIONS})
    async def generate_video(self, input_data: GenerateVideoInput) -> AppOutput:
        """Generate a video from a text prompt, a first-frame image, or first and last frames."""
        if input_data.end_image and not input_data.image:
            raise ValueError("end_image requires image (the first frame).")
        if not input_data.image and not input_data.prompt.strip():
            raise ValueError("A prompt is required for text-to-video.")
        return await self._go(_request(
            input_data, prompt=input_data.prompt, image=input_data.image, end_image=input_data.end_image,
            ratio=input_data.ratio.value, duration=input_data.duration))

    @function(annotations={"title": "Reference to video", **GEN_ANNOTATIONS})
    async def reference_to_video(self, input_data: ReferenceToVideoInput) -> AppOutput:
        """Generate a video guided by up to 10 reference images, 5 videos and 5 audios."""
        if not (input_data.reference_images or input_data.reference_videos or input_data.reference_audios):
            raise ValueError("Give at least one reference image, video or audio.")
        return await self._go(_request(
            input_data, prompt=input_data.prompt, reference_images=input_data.reference_images,
            reference_videos=input_data.reference_videos, reference_audios=input_data.reference_audios,
            ratio=input_data.ratio.value, duration=input_data.duration,
            task_type="video_reference"))

    @function(annotations={"title": "Edit video", **GEN_ANNOTATIONS})
    async def edit_video(self, input_data: EditVideoInput) -> AppOutput:
        """Edit an input video by instruction; output keeps the input's length."""
        return await self._go(_request(
            input_data, prompt=input_data.prompt, reference_images=input_data.reference_images,
            reference_videos=[input_data.video], duration=-1, task_type="video_editing"))

    @function(annotations={"title": "Extend video", **GEN_ANNOTATIONS})
    async def extend_video(self, input_data: ExtendVideoInput) -> AppOutput:
        """Continue an input video with newly generated footage."""
        return await self._go(_request(
            input_data, prompt=input_data.prompt, reference_videos=[input_data.video],
            duration=input_data.duration, task_type="video_extension"))
