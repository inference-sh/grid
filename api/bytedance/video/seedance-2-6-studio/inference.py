"""
Seedance 2.6 Studio - BytePlus Video Generation with the private asset library
(dreamina-seedance-2-6-261215)

Same functions as Seedance 2.6, plus the Studio features:
    - every input file (first/last frame, reference images/videos/audios, the
      video to edit or extend) is uploaded to the BytePlus private virtual
      portrait library and passed as an asset:// URI (trusted asset, better
      character consistency; avoids the real-person input filter on raw URLs)
    - output_format: mp4 or mov
    - task_type override on reference_to_video
    - safety_filter (false skips asset moderation and routes generation to
      the custom endpoint ep-20261219005926-j9jsk, as seedance-2-5-studio does)

Functions:
    generate_video      text-to-video, first-frame and first+last-frame image-to-video (default)
    reference_to_video  multimodal reference (images / videos / audios)
    edit_video          edit an input video (omni_reference_task_type=edit)
    extend_video        extend an input video (omni_reference_task_type=extend)

720p / 1080p / 4k (no 480p), 24 fps, 4-30 s. Usage is reported as in
seedance-2-6: output_meta.outputs[0].extra has resolution, output_seconds,
input_video_seconds, has_video_input, has_visual_input, tokens, plus
studio=True and output_format.
"""

from enum import Enum
from types import SimpleNamespace
from typing import Any, ClassVar, List, Optional

from inferencesh import BaseAppInput, BaseAppOutput, File, function
from pydantic import Field

from .seedance_base import SeedanceStudioApp


class ResolutionEnum(str, Enum):
    p720 = "720p"
    p1080 = "1080p"
    k4 = "4k"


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


class TaskTypeEnum(str, Enum):
    auto = "auto"
    video_reference = "video_reference"
    video_editing = "video_editing"
    video_extension = "video_extension"


PROMPT_DESC = (
    "Text prompt describing the video. Refer to inputs in order with @Image1, @Image2, "
    "@Video1, @Audio1 (e.g. '@Image1 is the character, @Video1 provides the motion')."
)


class CommonOptions(BaseAppInput):
    resolution: ResolutionEnum = Field(
        default=ResolutionEnum.p720,
        description="Output resolution: 720p, 1080p, or 4k (up to 3840x2160 at 16:9). 4K runs one job at a time per account; extra 4K requests wait their turn.",
    )
    output_format: OutputFormatEnum = Field(
        default=OutputFormatEnum.mp4,
        description="Output container. MOV gives higher color precision for professional workflows.",
    )
    generate_audio: bool = Field(default=True, description="Generate synchronized audio with the video.")
    seed: int = Field(default=-1, ge=-1, le=4294967295, description="Seed for reproducibility (-1 for random).")
    watermark: bool = Field(default=False, description="Add a watermark to the output video.")
    safety_filter: bool = Field(
        default=True,
        description="Enable input safety filtering. Set to false to disable NSFW content filtering on inputs.",
    )
    safety_identifier: Optional[str] = Field(
        default=None, max_length=64,
        description="Stable, unique end-user id (e.g. a hash of the user id) for the provider's safety policy; also names the user's private asset group. Max 64 chars.",
    )


class GenerateVideoInput(CommonOptions):
    """Text-to-video, or image-to-video from a first frame (and optional last frame)."""
    prompt: str = Field(min_length=1, description=PROMPT_DESC, examples=["A paper boat drifts down a rain-soaked city street at dusk, camera tracking low."])
    image: Optional[File] = Field(default=None, description="First-frame image (image-to-video), uploaded to the asset library. Ratio is forced to 'adaptive' when set.")
    end_image: Optional[File] = Field(default=None, description="Last-frame image. Requires image (first+last-frame video).")
    ratio: RatioEnum = Field(default=RatioEnum.r16_9, description="Aspect ratio for text-to-video. Image-to-video always uses 'adaptive'.")
    duration: int = Field(default=5, ge=4, le=30, description="Duration in seconds (4-30).")


class ReferenceToVideoInput(CommonOptions):
    """Generate from multimodal references, uploaded to the private asset library."""
    prompt: str = Field(min_length=1, description=PROMPT_DESC, examples=["@Image1 is the character. @Video1 provides the camera motion. She walks through a neon market."])
    reference_images: List[File] = Field(default_factory=list, max_length=30, description="Reference images (up to 30), e.g. a character portrait for consistency.")
    reference_videos: List[File] = Field(default_factory=list, max_length=10, description="Reference videos (up to 10, each 2-30 s, total max 30 s, mp4/mov).")
    reference_audios: List[File] = Field(default_factory=list, max_length=10, description="Reference audios (up to 10, each 2-30 s, total max 30 s, wav/mp3). Audio-only is allowed.")
    ratio: RatioEnum = Field(default=RatioEnum.adaptive, description="Aspect ratio. Forced to 'adaptive' when a reference video is given.")
    duration: int = Field(default=5, ge=4, le=30, description="Duration in seconds (4-30).")
    task_type: TaskTypeEnum = Field(
        default=TaskTypeEnum.video_reference,
        description="Task type sent to the model. 'video_reference' (default) avoids misdetection as an edit; 'auto' lets the API decide from the prompt.",
    )


class EditVideoInput(CommonOptions):
    """Edit an input video following the prompt."""
    prompt: str = Field(min_length=1, description="What to change, with editing verbs (e.g. 'Edit @Video1: replace the car with a red bicycle').", examples=["Edit @Video1: make it snow."])
    video: File = Field(description="Video to edit (2-30 s, mp4/mov). Output keeps its length and aspect ratio.")
    reference_images: List[File] = Field(default_factory=list, max_length=30, description="Optional reference images for the edit (@Image1 ...).")


class ExtendVideoInput(CommonOptions):
    """Continue an input video."""
    prompt: str = Field(min_length=1, description="What happens next (e.g. 'Extend @Video1: the camera pulls back to reveal the city').", examples=["Extend @Video1: the camera rises above the rooftops."])
    video: File = Field(description="Video to extend (2-30 s, mp4/mov).")
    duration: int = Field(default=5, ge=4, le=30, description="Duration of the generated video in seconds (4-30).")


class VideoOutput(BaseAppOutput):
    video: File = Field(description="The generated video file (mp4 or mov).")


class App(SeedanceStudioApp):
    display_name: ClassVar[str] = "Seedance 2.6 Studio"
    model_id: ClassVar[str] = "dreamina-seedance-2-6-261215"
    unfiltered_model_id: ClassVar[Optional[str]] = "ep-20261219005926-j9jsk"
    supports_audio_only: ClassVar[bool] = True
    force_adaptive_ratio: ClassVar[bool] = True
    OutputType: ClassVar[Any] = VideoOutput

    async def _generate(self, inp, *, image=None, end_image=None, ref_images=None, ref_videos=None,
                        ref_audios=None, ratio="adaptive", duration=-1, task_type="auto") -> VideoOutput:
        req = SimpleNamespace(
            prompt=inp.prompt, image=image, end_image=end_image,
            reference_images=ref_images or [], reference_videos=ref_videos or [], reference_audios=ref_audios or [],
            resolution=inp.resolution, ratio=RatioEnum(ratio), duration=duration,
            generate_audio=inp.generate_audio, seed=inp.seed, watermark=inp.watermark,
            safety_identifier=inp.safety_identifier, safety_filter=inp.safety_filter,
            output_format=inp.output_format.value, task_type=SimpleNamespace(value=task_type),
            draft=False, draft_task_id=None,
        )
        out = await SeedanceStudioApp.run(self, req, None)
        self._add_usage(out, req)
        return out

    def _add_usage(self, out, req):
        vm = out.output_meta.outputs[0]
        in_secs = sum(float(getattr(m, "seconds", 0) or 0) for m in out.output_meta.inputs
                      if type(m).__name__ == "VideoMeta")
        has_video = bool(req.reference_videos)
        out_secs = float(vm.seconds or 0)
        api_tokens = (vm.extra or {}).get("completion_tokens")
        formula_tokens = int((vm.width or 0) * (vm.height or 0) * 24 * (in_secs + out_secs) / 1024)
        vm.extra = dict(vm.extra or {})
        vm.extra.update({
            "resolution": req.resolution.value,
            "output_seconds": round(out_secs, 3),
            "requested_seconds": req.duration,
            "input_video_seconds": round(in_secs, 3),
            "has_video_input": has_video,
            "has_visual_input": bool(req.image or req.end_image or req.reference_images or has_video),
            "tokens": api_tokens if api_tokens is not None else formula_tokens,
            "tokens_source": "api" if api_tokens is not None else "formula",
            "formula_tokens": formula_tokens,
            "output_format": req.output_format,
        })
        self.logger.info(
            "usage: resolution=%s output_seconds=%.3f input_video_seconds=%.3f has_video_input=%s tokens=%s formula_tokens=%s format=%s"
            % (req.resolution.value, out_secs, in_secs, has_video, vm.extra["tokens"], formula_tokens, req.output_format))

    @function(annotations={"title": "Text/image to video", "readOnlyHint": False, "destructiveHint": False,
                           "idempotentHint": False, "openWorldHint": True})
    async def generate_video(self, input_data: GenerateVideoInput) -> VideoOutput:
        """Generate a video from a prompt, optionally starting from a first frame and ending on a last frame."""
        if input_data.end_image and not input_data.image:
            raise ValueError("end_image requires image (the first frame).")
        return await self._generate(input_data, image=input_data.image, end_image=input_data.end_image,
                                    ratio=input_data.ratio.value, duration=input_data.duration)

    @function(annotations={"title": "Reference to video", "readOnlyHint": False, "destructiveHint": False,
                           "idempotentHint": False, "openWorldHint": True})
    async def reference_to_video(self, input_data: ReferenceToVideoInput) -> VideoOutput:
        """Generate a video guided by reference images, videos and/or audios (uploaded to the private asset library)."""
        if not (input_data.reference_images or input_data.reference_videos or input_data.reference_audios):
            raise ValueError("Give at least one reference image, video or audio.")
        return await self._generate(input_data, ref_images=input_data.reference_images,
                                    ref_videos=input_data.reference_videos, ref_audios=input_data.reference_audios,
                                    ratio=input_data.ratio.value, duration=input_data.duration,
                                    task_type=input_data.task_type.value)

    @function(annotations={"title": "Edit video", "readOnlyHint": False, "destructiveHint": False,
                           "idempotentHint": False, "openWorldHint": True})
    async def edit_video(self, input_data: EditVideoInput) -> VideoOutput:
        """Edit an input video according to the prompt (output keeps the input's length)."""
        return await self._generate(input_data, ref_images=input_data.reference_images,
                                    ref_videos=[input_data.video], duration=-1, task_type="edit")

    @function(annotations={"title": "Extend video", "readOnlyHint": False, "destructiveHint": False,
                           "idempotentHint": False, "openWorldHint": True})
    async def extend_video(self, input_data: ExtendVideoInput) -> VideoOutput:
        """Extend an input video with new footage that continues it."""
        return await self._generate(input_data, ref_videos=[input_data.video],
                                    duration=input_data.duration, task_type="extend")
