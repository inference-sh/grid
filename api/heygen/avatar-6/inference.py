"""
HeyGen Avatar 6 (Model API) - animate a photo and/or reference video with speech audio.

POST /v3/models/avatars -> 202 {data: {video_id, status}}
GET  /v3/models/videos/{video_id} until completed | failed | cancelled.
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
import uuid
from typing import Literal, Optional

import httpx
from inferencesh import BaseApp, BaseAppInput, BaseAppOutput, File, OutputMeta, VideoMeta, function
from pydantic import ConfigDict, Field, model_validator

from .heygen_helper import BASE_URL, get_api_key

CREATE_PATH = "/v3/models/avatars"
POLL_PATH = "/v3/models/videos/{video_id}"
POLL_INTERVAL = 5.0
POLL_DEADLINE = 105 * 60  # tasks stop at 120 min
MAX_IMAGE_BYTES = 32 * 1024 * 1024
MAX_VIDEO_BYTES = 50 * 1024 * 1024
MIN_VIDEO_SECONDS = 2.0

FAILURE_HINTS = {
    "generation_failed": "The render did not complete. Retry the request.",
    "generation_cancelled": "The job was cancelled.",
    "moderation_rejected": "The speech or reference media does not meet HeyGen's content policy. Send different input.",
}


class HeyGenError(RuntimeError):
    pass


class AppInput(BaseAppInput):
    model_config = ConfigDict(
        json_schema_extra={"anyOf": [{"required": ["image"]}, {"required": ["reference_video"]}]}
    )

    audio: File = Field(
        description="Speech audio the avatar performs. The output video runs the length of the audio.",
    )
    image: Optional[File] = Field(
        default=None,
        description="Photo of the person to animate (up to 32 MB). Provide an image, a reference video, or both.",
    )
    reference_video: Optional[File] = Field(
        default=None,
        description="Reference video of the person, at least 2 seconds, up to 50 MB. Realistic humans need HeyGen enterprise video-reference access; animated characters work for everyone.",
    )
    model: Literal["heygen-avatar-6", "heygen-avatar-6-turbo"] = Field(
        default="heygen-avatar-6",
        description="Avatar 6 (quality) or Avatar 6 Turbo.",
    )
    resolution: Literal["1080p", "2k"] = Field(
        default="1080p",
        description="Output resolution: 1080p (short edge 1080 px) or 2k (short edge 1620 px). The aspect ratio follows the reference.",
    )
    service_tier: Literal["default", "fast"] = Field(
        default="default",
        description="fast renders up to 2.5x faster and is billed at 2x the default rate.",
    )
    motion_prompt: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=1200,
        description="Optional direction for gestures, expression, posture and camera. Overrides motion_expressiveness where they overlap.",
    )
    motion_expressiveness: Literal["default", "less"] = Field(
        default="default",
        description="less gives fewer, smaller gestures and calmer expressions. Does not disable motion.",
    )

    @model_validator(mode="after")
    def _need_reference(self):
        if self.image is None and self.reference_video is None:
            raise ValueError("Provide an image, a reference_video, or both.")
        return self


class AppOutput(BaseAppOutput):
    video: File = Field(description="The generated talking-head video (mp4).")
    duration: float = Field(description="Output video duration in seconds, as reported by HeyGen.")
    width: int = Field(default=0, description="Output width in pixels.")
    height: int = Field(default=0, description="Output height in pixels.")
    resolution: str = Field(description="Requested resolution (1080p or 2k).")
    model: str = Field(description="Model used.")
    service_tier: str = Field(description="Service tier used (default or fast).")
    video_id: str = Field(description="HeyGen video id.")


def _media_type(f: File, fallback: str) -> str:
    ct = getattr(f, "content_type", None)
    if ct and ct != "application/octet-stream":
        return ct
    for name in (getattr(f, "filename", None), f.path, f.uri):
        if name:
            guess = mimetypes.guess_type(name.split("?")[0])[0]
            if guess:
                return guess
    return fallback


def _asset(f: File, kind: str, fallback_mime: str, max_bytes: Optional[int] = None) -> dict:
    """URL when the input has a public one, inline base64 otherwise."""
    if f.path and max_bytes and os.path.exists(f.path):
        size = os.path.getsize(f.path)
        if size > max_bytes:
            raise HeyGenError(f"{kind} is {size / 1e6:.1f} MB; HeyGen accepts at most {max_bytes // (1024 * 1024)} MB.")
    if f.uri and f.uri.startswith("https://"):
        return {"type": "url", "url": f.uri}
    if not f.path:
        raise HeyGenError(f"{kind} has neither a public https URL nor a local file.")
    with open(f.path, "rb") as fh:
        data = base64.b64encode(fh.read()).decode("ascii")
    return {"type": "base64", "media_type": _media_type(f, fallback_mime), "data": data}


def _probe_seconds(path: str) -> Optional[float]:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
            capture_output=True, text=True, timeout=60,
        )
        return float(out.stdout.strip())
    except Exception:
        return None


def _error_text(resp: httpx.Response) -> str:
    try:
        err = resp.json().get("error", {}) or {}
    except ValueError:
        return f"HeyGen API error ({resp.status_code}): {resp.text[:500]}"
    code = err.get("code", "")
    msg = err.get("message", resp.text[:500])
    param = err.get("param")
    if code == "realistic_human_reference_not_allowed":
        return (
            "HeyGen refused the reference video (422 realistic_human_reference_not_allowed): videos of realistic "
            "humans need HeyGen identity verification / enterprise video-reference access. Use a photo (image) "
            "instead, or a video of an animated character. HeyGen said: " + msg
        )
    where = f" [param: {param}]" if param else ""
    return f"HeyGen API error ({resp.status_code} {code}){where}: {msg}"


class App(BaseApp):
    async def setup(self, config=None):
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        self.client = httpx.AsyncClient(
            base_url=BASE_URL,
            timeout=httpx.Timeout(120, connect=30),
            headers={"x-api-key": get_api_key(), "Content-Type": "application/json"},
        )
        self.bare = httpx.AsyncClient(timeout=httpx.Timeout(600, connect=30), follow_redirects=True)
        self.video_id = None

    async def _create(self, payload: dict) -> dict:
        # Idempotency-Key makes retries of the create safe (HeyGen replays the first answer).
        headers = {"Idempotency-Key": str(uuid.uuid4())}
        for attempt in range(5):
            t0 = time.time()
            resp = await self.client.post(CREATE_PATH, json=payload, headers=headers)
            self.logger.info(f"POST {CREATE_PATH} -> {resp.status_code} in {time.time() - t0:.1f}s")
            if resp.status_code in (409, 429) or resp.status_code >= 500:
                if attempt < 4:
                    wait = float(resp.headers.get("Retry-After", 0) or 0) or 2 ** (attempt + 1)
                    self.logger.warning(f"retrying create in {wait:.0f}s: {resp.text[:300]}")
                    await asyncio.sleep(wait)
                    continue
            if resp.status_code >= 400:
                raise HeyGenError(_error_text(resp))
            body = resp.json()
            return body.get("data", body)
        raise HeyGenError("HeyGen create did not succeed after retries")

    async def _get(self, path: str) -> dict:
        for attempt in range(6):
            resp = await self.client.get(path)
            if resp.status_code == 429 or resp.status_code >= 500:
                wait = float(resp.headers.get("Retry-After", 0) or 0) or 2 ** (attempt + 1)
                self.logger.warning(f"GET {path} -> {resp.status_code}, retrying in {wait:.0f}s")
                await asyncio.sleep(wait)
                continue
            if resp.status_code >= 400:
                raise HeyGenError(_error_text(resp))
            body = resp.json()
            return body.get("data", body)
        raise HeyGenError(f"GET {path} kept failing")

    async def _poll(self, video_id: str) -> dict:
        path = POLL_PATH.format(video_id=video_id)
        start = time.time()
        last = None
        while True:
            data = await self._get(path)
            status = data.get("status", "")
            if status != last:
                self.logger.info(f"video {video_id} status: {status} ({time.time() - start:.0f}s)")
                last = status
            if status == "completed":
                return data
            if status in ("failed", "cancelled"):
                code = data.get("failure_code") or status
                msg = data.get("failure_message") or FAILURE_HINTS.get(code, "no message")
                hint = FAILURE_HINTS.get(code, "")
                extra = f" ({hint})" if hint and hint not in msg else ""
                raise HeyGenError(f"HeyGen Avatar 6 job {status} [{code}]: {msg}{extra}")
            if time.time() - start > POLL_DEADLINE:
                raise HeyGenError(f"HeyGen video {video_id} still '{status}' after {POLL_DEADLINE // 60} minutes")
            await asyncio.sleep(POLL_INTERVAL)

    async def _download(self, url: str) -> str:
        t0 = time.time()
        fd, out = tempfile.mkstemp(suffix=".mp4")
        size = 0
        with os.fdopen(fd, "wb") as fh:
            async with self.bare.stream("GET", url) as resp:
                resp.raise_for_status()
                async for chunk in resp.aiter_bytes(1 << 20):
                    fh.write(chunk)
                    size += len(chunk)
        self.logger.info(f"downloaded {size} bytes in {time.time() - t0:.1f}s")
        if size == 0:
            raise HeyGenError("HeyGen returned an empty video file")
        return out

    def _build_payload(self, inp: AppInput) -> dict:
        payload = {
            "model": inp.model,
            "audio": _asset(inp.audio, "audio", "audio/mpeg"),
            "resolution": inp.resolution,
            "service_tier": inp.service_tier,
            "motion_expressiveness": inp.motion_expressiveness,
        }
        if inp.image is not None:
            payload["reference_images"] = [_asset(inp.image, "image", "image/jpeg", MAX_IMAGE_BYTES)]
        if inp.reference_video is not None:
            if inp.reference_video.path:
                secs = _probe_seconds(inp.reference_video.path)
                if secs is not None and secs < MIN_VIDEO_SECONDS:
                    raise HeyGenError(f"reference_video is {secs:.2f}s long; Avatar 6 needs at least 2 seconds.")
            payload["reference_videos"] = [_asset(inp.reference_video, "reference_video", "video/mp4", MAX_VIDEO_BYTES)]
        if inp.motion_prompt:
            payload["motion_prompt"] = inp.motion_prompt
        return payload

    @function(annotations={
        "title": "Generate Avatar 6 video",
        "readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True,
    })
    async def run(self, input_data: AppInput) -> AppOutput:
        """Animate a photo and/or reference video so the person speaks the given audio, with HeyGen Avatar 6."""
        payload = self._build_payload(input_data)
        summary = {k: (v if not isinstance(v, (dict, list)) else
                       [a.get("type") for a in v] if isinstance(v, list) else v.get("type"))
                   for k, v in payload.items()}
        self.logger.info(f"request: {json.dumps(summary)}")

        created = await self._create(payload)
        video_id = created.get("video_id")
        if not video_id:
            raise HeyGenError(f"HeyGen returned no video_id: {created}")
        self.video_id = video_id
        self.logger.info(f"video {video_id} submitted ({created.get('status')})")

        done = await self._poll(video_id)
        url = done.get("video_url")
        if not url:
            raise HeyGenError(f"HeyGen video {video_id} completed without a video_url")
        path = await self._download(url)

        duration = float(done.get("duration") or 0)
        width = int(done.get("width") or 0)
        height = int(done.get("height") or 0)
        self.logger.info(
            f"usage: seconds={duration} resolution={input_data.resolution} model={input_data.model} "
            f"service_tier={input_data.service_tier} width={width} height={height}"
        )
        return AppOutput(
            video=File(path=path),
            duration=duration,
            width=width,
            height=height,
            resolution=input_data.resolution,
            model=input_data.model,
            service_tier=input_data.service_tier,
            video_id=video_id,
            output_meta=OutputMeta(outputs=[VideoMeta(
                width=width,
                height=height,
                seconds=duration,
                resolution=input_data.resolution,
                extra={"model": input_data.model, "service_tier": input_data.service_tier},
            )]),
        )

    async def on_cancel(self):
        self.logger.info(f"cancel requested; HeyGen has no cancel route (video_id={self.video_id})")
        return True

    async def unload(self):
        await self.client.aclose()
        await self.bare.aclose()
