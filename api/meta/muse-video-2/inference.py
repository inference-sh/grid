"""Meta Muse Video 2 (muse-video-2.0) on the Meta Model API.

POST https://api.meta.ai/v1/videos with a JSON body, poll GET /v1/videos/{id},
download GET /v1/videos/{id}/content (MP4, H.264 24 fps + AAC).

Three functions:
- generate_video: prompt + optional reference images / audios (default)
- continue_video: previous_video is continued from its final frame
- edit_video: reference_videos are edited / restyled

Input media is sent inline or through the Files API, never as a platform URL
(Meta's fetcher honours robots.txt). Input video is normalized with ffmpeg to
the exact output size for the chosen ratio at 24 fps, with no rotation tag.
"""

import asyncio
import base64
import json
import logging
import mimetypes
import os
import subprocess
import tempfile
import time
from typing import List, Literal, Optional

import httpx
from pydantic import Field

from inferencesh import (AudioMeta, BaseApp, BaseAppInput, BaseAppOutput, File, ImageMeta, OutputMeta,
                         TextMeta, VideoMeta, function)
from inferencesh.images import ImageLimits, fit_image

BASE_URL = "https://api.meta.ai/v1"
MODEL = "muse-video-2.0"

SIZES = {
    "16:9": (1280, 720),
    "9:16": (720, 1280),
    "4:3": (960, 720),
    "3:4": (720, 960),
    "1:1": (720, 720),
    "21:9": (1680, 720),
}
Ratio = Literal["16:9", "9:16", "4:3", "3:4", "1:1", "21:9"]

IMAGE_LIMITS = ImageLimits(max_long_edge=4096, max_bytes=10 * 1024 * 1024,
                           mime_types=("image/png", "image/jpeg", "image/webp"))
MAX_INPUT_VIDEO_SECONDS = 30.0
MIN_INPUT_VIDEO_SECONDS = 4.0
POLL_SECONDS = 15
POLL_DEADLINE_SECONDS = 100 * 60
FILE_TTL_SECONDS = 3600


class VideoInputBase(BaseAppInput):
    prompt: str = Field(
        min_length=1,
        description=(
            "What happens in the clip, written like a shot: who, where, what happens, the camera. "
            "Put dialogue in quotes with the speaker. Name references as @Image1, @Audio1 (and @Video1 "
            "when editing), counted from 1 in list order."
        ),
    )
    reference_images: List[File] = Field(
        default_factory=list, max_length=20,
        description="Up to 20 images (characters, products, places, a style or the first frame), named @Image1, @Image2... in the prompt.",
    )
    reference_audios: List[File] = Field(
        default_factory=list, max_length=5,
        description="Up to 5 voice or music clips (WAV or MP3 best), named @Audio1, @Audio2... in the prompt.",
    )
    duration: int = Field(default=10, ge=4, le=30, description="Clip length in whole seconds, 4 to 30.")
    ratio: Ratio = Field(default="16:9", description="Aspect ratio. 720p output: 16:9=1280x720, 9:16=720x1280, 4:3=960x720, 3:4=720x960, 1:1=720x720, 21:9=1680x720.")
    safety_identifier: Optional[str] = Field(
        default=None, max_length=64,
        description="Optional stable, privacy-preserving ID of the end user behind the request (e.g. a hash), up to 64 characters.",
    )


class GenerateVideoInput(VideoInputBase):
    pass


class ContinueVideoInput(VideoInputBase):
    previous_video: File = Field(
        description="Clip to continue from its final frame (MP4/MOV, at least 4 s). It is resized to the ratio's size at 24 fps; only its last 30 s are sent. Call it \"the previous video\" in the prompt.",
    )


class EditVideoInput(VideoInputBase):
    reference_videos: List[File] = Field(
        min_length=1, max_length=5,
        description="1 to 5 videos to edit or restyle (MP4/MOV, each at least 4 s, at most 30 s in total), named @Video1, @Video2... in the prompt. Resized to the ratio's size at 24 fps.",
    )


class VideoOutput(BaseAppOutput):
    video: File = Field(description="Generated MP4 (H.264 24 fps, AAC audio).")
    video_id: str = Field(description="Meta video id of the generated clip.")
    seconds: float = Field(description="Length of the generated clip in seconds.")
    width: int = Field(description="Width in pixels.")
    height: int = Field(description="Height in pixels.")


class MetaVideoError(RuntimeError):
    pass


def _probe(path: str) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration:stream=codec_type,width,height",
         "-of", "json", path],
        capture_output=True, text=True,
    )
    if out.returncode != 0:
        raise ValueError("could not read media file %s: %s" % (os.path.basename(path), out.stderr.strip()[:300]))
    info = json.loads(out.stdout or "{}")
    dur = float((info.get("format") or {}).get("duration") or 0.0)
    w = h = 0
    for s in info.get("streams") or []:
        if s.get("codec_type") == "video":
            w, h = int(s.get("width") or 0), int(s.get("height") or 0)
            break
    return {"duration": dur, "width": w, "height": h}


def _normalize_video(src: str, ratio: str, keep_last: Optional[float], label: str) -> tuple:
    """Resize/crop to the ratio's exact size at 24 fps, no rotation tag. Returns (path, seconds)."""
    w, h = SIZES[ratio]
    info = _probe(src)
    if info["width"] == 0:
        raise ValueError("%s has no video stream" % label)
    if info["duration"] < MIN_INPUT_VIDEO_SECONDS - 0.05:
        raise ValueError("%s is %.2f s long; Muse Video 2 needs input clips of at least 4 s" % (label, info["duration"]))
    out = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    cmd = ["ffmpeg", "-y", "-v", "error"]
    if keep_last and info["duration"] > keep_last:
        cmd += ["-sseof", "-%.3f" % keep_last]
    vf = "scale=%d:%d:force_original_aspect_ratio=increase,crop=%d:%d,setsar=1,fps=24" % (w, h, w, h)
    cmd += ["-i", src, "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-metadata:s:v:0", "rotate=0",
            "-movflags", "+faststart", out]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise ValueError("could not convert %s: %s" % (label, r.stderr.strip()[:300]))
    seconds = _probe(out)["duration"]
    return out, seconds


def _guess_mime(f: File, default: str) -> str:
    mime = f.content_type if getattr(f, "content_type", None) not in (None, "", "application/octet-stream") else None
    if not mime:
        for name in (getattr(f, "filename", None), f.path, getattr(f, "uri", None)):
            if name:
                mime = mimetypes.guess_type(str(name).split("?")[0])[0]
                if mime:
                    break
    return mime or default


def _audio_data_url(f: File) -> str:
    mime = _guess_mime(f, "audio/mpeg")
    path = f.path
    if mime not in ("audio/mpeg", "audio/mp3", "audio/wav", "audio/x-wav", "audio/wave"):
        # convert anything else (m4a, ogg, flac, a video's track...) to WAV
        out = tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name
        r = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", f.path, "-vn", "-ac", "2", "-ar", "48000", out],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise ValueError("could not read reference audio %s: %s" % (os.path.basename(f.path), r.stderr.strip()[:300]))
        path, mime = out, "audio/wav"
    if mime in ("audio/mp3",):
        mime = "audio/mpeg"
    if mime in ("audio/x-wav", "audio/wave"):
        mime = "audio/wav"
    with open(path, "rb") as fh:
        return "data:%s;base64,%s" % (mime, base64.b64encode(fh.read()).decode())


def _image_data_url(f: File) -> str:
    data, mime = fit_image(f.path, IMAGE_LIMITS)
    return "data:%s;base64,%s" % (mime, base64.b64encode(data).decode())


class App(BaseApp):
    async def setup(self, config):
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        key = os.environ.get("META_AI_KEY")
        if not key:
            raise RuntimeError("META_AI_KEY is not set (meta-ai credential)")
        self.client = httpx.AsyncClient(
            base_url=BASE_URL,
            headers={"Authorization": "Bearer %s" % key},
            timeout=httpx.Timeout(300.0, connect=30.0),
        )
        self.current_job = None

    # ---- HTTP ----------------------------------------------------------
    async def _request(self, method: str, url: str, retry_5xx: bool, **kw) -> httpx.Response:
        delay = 5.0
        for attempt in range(6):
            try:
                resp = await self.client.request(method, url, **kw)
            except httpx.TransportError as e:
                if not retry_5xx or attempt == 5:
                    raise
                self.logger.warning("%s %s transport error %s, retrying", method, url, e)
                await asyncio.sleep(delay)
                delay = min(delay * 2, 60)
                continue
            retryable = resp.status_code == 429 or (retry_5xx and resp.status_code >= 500)
            if retryable and attempt < 5:
                wait = float(resp.headers.get("retry-after") or delay)
                self.logger.warning("%s %s -> %d, retrying in %.0fs", method, url, resp.status_code, wait)
                await asyncio.sleep(wait)
                delay = min(delay * 2, 60)
                continue
            if resp.status_code >= 400:
                raise MetaVideoError(self._error_text(resp))
            return resp
        raise MetaVideoError("%s %s failed after retries" % (method, url))

    @staticmethod
    def _error_text(resp: httpx.Response) -> str:
        try:
            body = resp.json()
            err = body.get("error", body) if isinstance(body, dict) else body
            if isinstance(err, dict):
                parts = [str(err.get("code") or err.get("type") or ""), str(err.get("message") or "")]
                if err.get("param"):
                    parts.append("(param: %s)" % err["param"])
                return "Meta API %d: %s" % (resp.status_code, " ".join(p for p in parts if p))
        except Exception:
            pass
        return "Meta API %d: %s" % (resp.status_code, resp.text[:500])

    async def _upload_video(self, path: str, name: str) -> str:
        with open(path, "rb") as fh:
            data = fh.read()
        t0 = time.time()
        files = [
            ("purpose", (None, "user_data")),
            ("expires_after[anchor]", (None, "created_at")),
            ("expires_after[seconds]", (None, str(FILE_TTL_SECONDS))),
            ("file", (name, data, "video/mp4")),
        ]
        resp = await self._request("POST", "/files", retry_5xx=False, files=files)
        fid = resp.json()["id"]
        self.logger.info("uploaded %s (%d bytes) as %s in %.1fs", name, len(data), fid, time.time() - t0)
        return fid

    async def _delete_file(self, fid: str):
        try:
            await self.client.delete("/files/%s" % fid)
        except Exception as e:  # best effort; files expire after an hour anyway
            self.logger.warning("could not delete %s: %s", fid, e)

    # ---- core -----------------------------------------------------------
    async def _render(self, inp: VideoInputBase, previous: Optional[File], ref_videos: List[File],
                      function_name: str) -> VideoOutput:
        w, h = SIZES[inp.ratio]
        body = {"model": MODEL, "prompt": inp.prompt, "duration": inp.duration, "ratio": inp.ratio,
                "resolution": "720p"}
        if inp.safety_identifier:
            body["safety_identifier"] = inp.safety_identifier
        input_metas = [TextMeta(text=inp.prompt)]

        if inp.reference_images:
            body["reference_images"] = [{"image_url": _image_data_url(f)} for f in inp.reference_images]
            input_metas += [ImageMeta(count=1) for _ in inp.reference_images]
        if inp.reference_audios:
            body["reference_audios"] = [{"audio_url": _audio_data_url(f)} for f in inp.reference_audios]
            input_metas += [AudioMeta(seconds=_probe(f.path)["duration"]) for f in inp.reference_audios]

        uploaded: List[str] = []
        input_video_seconds = 0.0
        try:
            if previous is not None:
                path, secs = await asyncio.to_thread(
                    _normalize_video, previous.path, inp.ratio, MAX_INPUT_VIDEO_SECONDS, "previous_video")
                fid = await self._upload_video(path, "previous.mp4")
                uploaded.append(fid)
                body["previous_video"] = {"file_id": fid}
                input_video_seconds += secs
                input_metas.append(VideoMeta(width=w, height=h, seconds=secs, fps=24, resolution="720p",
                                             extra={"role": "previous_video"}))
            if ref_videos:
                norm = []
                for i, f in enumerate(ref_videos, 1):
                    path, secs = await asyncio.to_thread(_normalize_video, f.path, inp.ratio, None,
                                                         "reference_videos[%d]" % i)
                    norm.append((path, secs))
                total = sum(s for _, s in norm)
                if total > MAX_INPUT_VIDEO_SECONDS + 0.1:
                    raise ValueError("reference_videos add up to %.1f s; Muse Video 2 takes at most 30 s of input video in total" % total)
                refs = []
                for i, (path, secs) in enumerate(norm, 1):
                    fid = await self._upload_video(path, "video%d.mp4" % i)
                    uploaded.append(fid)
                    refs.append({"file_id": fid})
                    input_video_seconds += secs
                    input_metas.append(VideoMeta(width=w, height=h, seconds=secs, fps=24, resolution="720p",
                                                 extra={"role": "reference_video"}))
                body["reference_videos"] = refs

            self.logger.info("create: function=%s duration=%d ratio=%s images=%d audios=%d input_video_s=%.2f",
                             function_name, inp.duration, inp.ratio, len(inp.reference_images),
                             len(inp.reference_audios), input_video_seconds)
            t0 = time.time()
            job = (await self._request("POST", "/videos", retry_5xx=False, json=body)).json()
            vid = job["id"]
            self.current_job = vid
            self.logger.info("job %s status=%s", vid, job.get("status"))

            status = job.get("status")
            while status in ("queued", "in_progress"):
                if time.time() - t0 > POLL_DEADLINE_SECONDS:
                    raise MetaVideoError("job %s still %s after %d min" % (vid, status, POLL_DEADLINE_SECONDS // 60))
                await asyncio.sleep(POLL_SECONDS)
                job = (await self._request("GET", "/videos/%s" % vid, retry_5xx=True)).json()
                if job.get("status") != status:
                    self.logger.info("job %s status=%s after %.0fs", vid, job.get("status"), time.time() - t0)
                status = job.get("status")

            if status != "completed":
                err = job.get("error") or {}
                msg = "Muse Video 2 job %s %s: %s %s (retryable=%s)" % (
                    vid, status, err.get("code", ""), err.get("message", ""), err.get("retryable"))
                if err.get("block_reasons"):
                    msg += " block_reasons=%s" % json.dumps(err["block_reasons"])
                raise MetaVideoError(msg)

            out_path = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
            t1 = time.time()
            async with self.client.stream("GET", "/videos/%s/content" % vid) as resp:
                if resp.status_code >= 400:
                    await resp.aread()
                    raise MetaVideoError(self._error_text(resp))
                with open(out_path, "wb") as fh:
                    async for chunk in resp.aiter_bytes():
                        fh.write(chunk)
            size = os.path.getsize(out_path)
            self.logger.info("downloaded %s: %d bytes in %.1fs (render %.0fs)", vid, size, time.time() - t1, t1 - t0)
        finally:
            self.current_job = None
            for fid in uploaded:
                await self._delete_file(fid)

        info = _probe(out_path)
        out_w, out_h = info["width"] or w, info["height"] or h
        try:
            billed_seconds = float(job.get("seconds") or inp.duration)
        except (TypeError, ValueError):
            billed_seconds = float(inp.duration)
        self.logger.info("usage: function=%s output_seconds=%.2f input_video_seconds=%.2f size=%dx%d measured=%.2f",
                         function_name, billed_seconds, input_video_seconds, out_w, out_h, info["duration"])
        return VideoOutput(
            video=File(path=out_path),
            video_id=vid,
            seconds=round(info["duration"] or billed_seconds, 3),
            width=out_w,
            height=out_h,
            output_meta=OutputMeta(
                inputs=input_metas,
                outputs=[VideoMeta(width=out_w, height=out_h, seconds=billed_seconds, fps=24, resolution="720p",
                                   extra={"function": function_name,
                                          "input_video_seconds": round(input_video_seconds, 3)})],
            ),
        )

    # ---- functions --------------------------------------------------------
    @function(annotations={"title": "Generate video", "readOnlyHint": False, "destructiveHint": False,
                           "idempotentHint": False, "openWorldHint": True})
    async def generate_video(self, input_data: GenerateVideoInput) -> VideoOutput:
        """Generate a 4-30 s 720p clip with sound from a prompt, guided by optional reference images (@Image1...) and voice or music clips (@Audio1...)."""
        return await self._render(input_data, None, [], "generate_video")

    @function(annotations={"title": "Continue video", "readOnlyHint": False, "destructiveHint": False,
                           "idempotentHint": False, "openWorldHint": True})
    async def continue_video(self, input_data: ContinueVideoInput) -> VideoOutput:
        """Continue a clip from its final frame into the next shot. Returns only the new clip; describe what happens next and call the input "the previous video"."""
        return await self._render(input_data, input_data.previous_video, [], "continue_video")

    @function(annotations={"title": "Edit video", "readOnlyHint": False, "destructiveHint": False,
                           "idempotentHint": False, "openWorldHint": True})
    async def edit_video(self, input_data: EditVideoInput) -> VideoOutput:
        """Edit or restyle videos (@Video1...): change the style, add, remove or replace objects, effects or the camera move. Output length and shape come from duration and ratio."""
        return await self._render(input_data, None, input_data.reference_videos, "edit_video")

    async def on_cancel(self):
        if self.current_job:
            self.logger.info("cancel requested; Meta has no cancel route, job %s keeps rendering", self.current_job)
        return True

    async def unload(self):
        await self.client.aclose()
