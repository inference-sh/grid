"""
HappyWan - Alibaba Cloud all-in-one video model (DashScope).

One run covers text-to-video, first/last-frame image-to-video, reference-to-video
(images, videos, audio), video editing and video extension. The upstream task
type is picked from the inputs; `video_task` only disambiguates what to do with
reference videos (reference, edit or extend).
"""

import base64
import logging
import mimetypes
import os
from typing import List, Literal, Optional

from inferencesh import BaseApp, BaseAppInput, BaseAppOutput, File, OutputMeta, VideoMeta, VideoResolution, function
from pydantic import Field, model_validator

from .wan_video_helper import generate_video, extract_video_url, extract_usage, download_video

MODEL = "happywan"


class AppInput(BaseAppInput):
    """Input schema for HappyWan."""

    prompt: Optional[str] = Field(
        default=None,
        max_length=25000,
        description="What the video should show. In reference mode, refer to assets as 'Image 1', 'Video 1', 'Audio 1' (numbered per type, in list order). Required unless media is given.",
    )
    first_frame: Optional[File] = Field(
        default=None,
        description="Image used as the first frame. Cannot be combined with reference images, videos or audio.",
    )
    last_frame: Optional[File] = Field(
        default=None,
        description="Image used as the last frame. Cannot be combined with reference images, videos or audio.",
    )
    reference_images: List[File] = Field(
        default_factory=list,
        max_length=50,
        description="Reference images (characters, objects, scenes), up to 50. JPEG/PNG/WEBP/BMP/HEIC/TIFF/GIF, 240-8000 px per side, up to 30 MB.",
    )
    reference_videos: List[File] = Field(
        default_factory=list,
        max_length=10,
        description="Reference videos, up to 10. MP4/MOV (H.264/H.265), 2-45 s each, 45 s total, 24-60 fps, up to 200 MB. Also the source for edit and extend.",
    )
    reference_audios: List[File] = Field(
        default_factory=list,
        max_length=10,
        description="Reference audio clips, up to 10. WAV/MP3, 2-45 s each, 45 s total, up to 15 MB.",
    )
    video_task: Literal["auto", "reference", "edit", "extend"] = Field(
        default="auto",
        description="What to do with reference media: auto (model decides), reference (new video from references), edit (edit the reference video), extend (extend the reference video). Must be auto for text and frame inputs.",
    )
    resolution: Literal["480P", "720P", "1080P"] = Field(
        default="1080P",
        description="Output resolution. Input and output seconds are billed at this resolution's rate.",
    )
    ratio: Literal["adaptive", "21:9", "16:9", "4:3", "1:1", "3:4", "9:16"] = Field(
        default="adaptive",
        description="Aspect ratio. adaptive follows the input media; edit and extend require adaptive.",
    )
    duration: Optional[int] = Field(
        default=None,
        ge=2,
        le=45,
        description="Duration in seconds (2-45). Leave empty to let the model choose. Ignored for edit.",
    )
    audio: bool = Field(default=True, description="Generate sound (dialogue, music, effects). Same price either way.")
    return_last_frame: bool = Field(default=False, description="Also return the last frame as a JPEG image.")
    watermark: bool = Field(default=False, description="Add a watermark.")

    @model_validator(mode="after")
    def _check_combination(self):
        frames = self.first_frame is not None or self.last_frame is not None
        refs = bool(self.reference_images or self.reference_videos or self.reference_audios)
        if frames and refs:
            raise ValueError("first_frame/last_frame cannot be combined with reference images, videos or audio")
        if not (self.prompt and self.prompt.strip()) and not (frames or refs):
            raise ValueError("give a prompt or at least one media input")
        if self.video_task != "auto" and not refs:
            raise ValueError("video_task %s needs reference media; use auto for text or frame inputs" % self.video_task)
        if self.video_task in ("edit", "extend"):
            if not self.reference_videos:
                raise ValueError("video_task %s needs a reference video" % self.video_task)
            if self.ratio != "adaptive":
                raise ValueError("video_task %s requires ratio adaptive" % self.video_task)
        if self.video_task == "extend" and (self.reference_images or self.reference_audios):
            raise ValueError("video_task extend takes only reference videos")
        return self


class AppOutput(BaseAppOutput):
    """Output schema for HappyWan."""

    video: File = Field(description="Generated video.")
    last_frame: Optional[File] = Field(default=None, description="Last frame of the video (JPEG), when return_last_frame is set.")


RES_MAP = {
    480: VideoResolution.VIDEO_RES480_P,
    720: VideoResolution.VIDEO_RES720_P,
    1080: VideoResolution.VIDEO_RES1080_P,
}


def _media_url(f: File, kind: str) -> str:
    """Public URL when the input came from one; otherwise a data URL (images and audio only)."""
    uri = getattr(f, "uri", None) or ""
    if uri.startswith("http://") or uri.startswith("https://"):
        return uri
    if kind == "video":
        raise ValueError("reference videos must be given as a public URL")
    mime = f.content_type if f.content_type and f.content_type != "application/octet-stream" else None
    if not mime:
        mime = mimetypes.guess_type(f.filename or f.path or "")[0] or ("image/png" if kind == "image" else "audio/mpeg")
    with open(f.path, "rb") as fh:
        return "data:%s;base64,%s" % (mime, base64.b64encode(fh.read()).decode())


class App(BaseApp):
    """HappyWan video generation."""

    async def setup(self, metadata):
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        self.model = MODEL

    def _build(self, inp: AppInput):
        media = []
        if inp.first_frame is not None:
            media.append({"type": "first_frame", "url": _media_url(inp.first_frame, "image")})
        if inp.last_frame is not None:
            media.append({"type": "last_frame", "url": _media_url(inp.last_frame, "image")})
        for f in inp.reference_images:
            media.append({"type": "reference_image", "url": _media_url(f, "image")})
        for f in inp.reference_videos:
            media.append({"type": "reference_video", "url": _media_url(f, "video")})
        for f in inp.reference_audios:
            media.append({"type": "reference_audio", "url": _media_url(f, "audio")})

        payload = {}
        if inp.prompt:
            payload["prompt"] = inp.prompt
        if media:
            payload["media"] = media

        duration = -1 if (inp.duration is None or inp.video_task == "edit") else inp.duration
        params = {
            "reference_task_type": inp.video_task,
            "resolution": inp.resolution,
            "ratio": inp.ratio,
            "duration": duration,
            "audio": inp.audio,
            "return_last_frame": inp.return_last_frame,
            "watermark": inp.watermark,
        }
        return payload, params

    @function(annotations={
        "title": "Generate video",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": True,
    })
    async def run(self, input_data: AppInput, metadata) -> AppOutput:
        """Generate, edit or extend a video with HappyWan."""
        payload, params = self._build(input_data)
        self.logger.info(
            "HappyWan: task=%s images=%d videos=%d audios=%d frames=%s res=%s ratio=%s duration=%s",
            params["reference_task_type"], len(input_data.reference_images), len(input_data.reference_videos),
            len(input_data.reference_audios),
            "first" if input_data.first_frame else ("" if not input_data.last_frame else "last"),
            params["resolution"], params["ratio"], params["duration"],
        )

        result = await generate_video(model=self.model, input_data=payload, parameters=params, logger=self.logger)
        video_path = await download_video(extract_video_url(result), logger=self.logger)

        last_frame = None
        lf_url = result.get("output", {}).get("last_frame_url")
        if input_data.return_last_frame and lf_url:
            tmp = await download_video(lf_url, logger=self.logger)
            jpg = tmp[: -len(".mp4")] + ".jpg"
            os.replace(tmp, jpg)
            last_frame = File(path=jpg)

        usage = extract_usage(result)
        self.logger.info("usage: %s", usage)
        sr = int(usage.get("SR") or int(input_data.resolution.rstrip("P")))
        billed = float(usage.get("duration") or usage.get("output_video_duration") or 0)

        return AppOutput(
            video=File(path=video_path),
            last_frame=last_frame,
            output_meta=OutputMeta(outputs=[
                VideoMeta(
                    resolution=RES_MAP.get(sr, VideoResolution.VIDEO_RES1080_P),
                    seconds=billed,
                    extra={
                        "model": self.model,
                        "ratio": usage.get("ratio", input_data.ratio),
                        "input_video_duration": usage.get("input_video_duration", 0),
                        "output_video_duration": usage.get("output_video_duration", 0),
                    },
                )
            ]),
        )
