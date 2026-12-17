import asyncio
import json
import logging
import math
import mimetypes
import os
import subprocess
import tempfile
import time
import uuid
from typing import Literal, Optional, Tuple

import httpx
from inferencesh import (
    BaseApp, BaseAppInput, BaseAppOutput, File, function,
    OutputMeta, VideoMeta, ImageMeta, AudioMeta,
)
from pydantic import Field

API_BASE = "https://api.atmanity.us"
CLIPS_PATH = "/v1/generation/clips"
UPLOADS_PATH = "/v1/uploads"

# Total time we keep retrying one clip (cold renders take minutes). Tasks stop at 120 min.
CLIP_DEADLINE_S = 100 * 60
UPLOAD_POLL_DEADLINE_S = 120
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_VOICE_BYTES = 12 * 1024 * 1024
IMAGE_TYPES = {"image/jpeg", "image/png", "image/webp"}
MAX_PROMPT_CHARS = 5000
# With speech audio the renderer only moves the lips when the prompt asks for talking; a prompt
# that just describes the scene (or a face turned away) gives a subject that stares while the audio plays.
SPEECH_DIRECTIVE = (
    " The subject faces the camera and speaks the words of the audio,"
    " lips and jaw moving clearly in sync with the speech."
)

Resolution = Literal[
    "480x480", "640x480", "480x640", "832x468", "468x832",
    "720x720", "960x720", "720x960", "1280x720", "720x1280",
]

ASPECTS = {
    (480, 480): "1:1", (640, 480): "4:3", (480, 640): "3:4", (832, 468): "16:9", (468, 832): "9:16",
    (720, 720): "1:1", (960, 720): "4:3", (720, 960): "3:4", (1280, 720): "16:9", (720, 1280): "9:16",
}

# Vendor error codes -> what the user should know.
ERROR_MESSAGES = {
    "invalid_input": "Atmee refused the input",
    "moderation_flagged": "Atmee's moderation flagged the prompt or the image; nothing was charged. Change the prompt or the image",
    "insufficient_credits": "The Atmee account has too few credits for this clip. Add credits in Atmee Studio",
    "insufficient_v2_credits": "The Atmee account has too few credits for this clip. Add credits in Atmee Studio",
    "api_key_spend_cap_reached": "The Atmee API key reached its spend cap. Raise or remove the cap in Atmee Studio > API keys",
    "insufficient_scope": "The Atmee API key lacks the generation:write scope. Create a key with 'Generate video clips' in Atmee Studio > API",
    "video_generation_not_in_plan": "Video generation is turned off for this Atmee account; contact Atmee support",
    "v2_access_required": "Atmee answered v2_access_required (older billing setup); contact Atmee support",
    "generation_unavailable": "Atmee clip generation is unavailable right now; try again later",
    "upload_not_found": "Atmee could not find the uploaded file",
    "upload_kind_mismatch": "Atmee refused the uploaded file's kind",
    "invalid_upload": "Atmee refused the uploaded file",
}
RETRY_CODES = {"request_in_progress", "rate_limited"}


class AtmeeError(RuntimeError):
    pass


class AppInput(BaseAppInput):
    image: File = Field(
        description="First frame of the clip: any picture (person, drawn character, animal, product or scene). For a talking clip use a clear, front-facing face. JPG, PNG or WebP up to 10 MB; other images are converted.",
    )
    prompt: str = Field(
        min_length=1,
        max_length=5000,
        description="The shot and the motion, e.g. 'she walks along the beach at sunset, the camera following'. The model reads about 5,000 characters of English (1,024 tokens).",
        examples=["he waves at the camera and laughs, the camera slowly pushing in"],
    )
    audio: Optional[File] = Field(
        default=None,
        description="Optional speech or sound (mp3, wav, m4a, ogg, webm...). Speech drives the lips and face; other sound plays as given. Without it the clip is silent.",
    )
    lip_sync: bool = Field(
        default=True,
        description="With audio: add a speaking direction to the prompt so the subject visibly talks in sync with the speech. Turn off when the audio is music or ambient sound.",
    )
    duration_seconds: Optional[int] = Field(
        default=None,
        ge=1,
        le=15,
        description="Clip length in whole seconds, 1 to 15. Default 8 for a silent clip; with audio, the audio's length rounded up (max 15). Longer audio is cut, shorter is padded with silence. Billed in tiers of up to 5, 10 and 15 s.",
    )
    resolution: Resolution = Field(
        default="480x480",
        description="Output size (width x height). 480p: 480x480, 640x480, 480x640, 832x468, 468x832. 720p: 720x720, 960x720, 720x960, 1280x720, 720x1280. 16:9 and 9:16 cost more.",
    )
    seed: int = Field(default=0, ge=0, description="Render seed; another seed gives other motion from the same inputs.")


class AppOutput(BaseAppOutput):
    video: File = Field(description="The generated mp4 (25 fps).")
    duration_seconds: int = Field(description="Clip length in seconds.")
    width: int = Field(description="Video width in pixels.")
    height: int = Field(description="Video height in pixels.")
    credits_charged: float = Field(description="Atmee credits this clip cost (microcreditsCharged / 100).")


def duration_tier(seconds: int) -> int:
    """Atmee bills a clip at the next length tier up: 5, 10 or 15 seconds."""
    if seconds <= 5:
        return 5
    if seconds <= 10:
        return 10
    return 15


def parse_retry_after(value: Optional[str], default: float = 10.0) -> float:
    try:
        return min(max(float(value), 1.0), 120.0)
    except (TypeError, ValueError):
        return default


def error_from_response(resp: httpx.Response) -> Tuple[str, str]:
    """(code, message) from a vendor error. A bad key answers 401 as plain text or no body."""
    text = resp.text or ""
    try:
        body = json.loads(text) if text else {}
    except ValueError:
        body = {"message": text}
    if not isinstance(body, dict):
        body = {"message": str(body)}
    code = body.get("error") if isinstance(body.get("error"), str) else "http_%d" % resp.status_code
    message = body.get("message") or body.get("detail") or ""
    return code, str(message)[:600]


def raise_vendor_error(resp: httpx.Response, what: str):
    code, message = error_from_response(resp)
    if resp.status_code == 401:
        hint = "The Atmee API key is missing, mistyped or revoked. Check the Atmee login on inference.sh"
    else:
        hint = ERROR_MESSAGES.get(code, "Atmee %s failed" % what)
    raise AtmeeError("%s (%d %s)%s" % (hint, resp.status_code, code, (": " + message) if message else ""))


def probe_seconds(path: str) -> Optional[float]:
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", path],
            capture_output=True, text=True, timeout=60,
        )
        return float(out.stdout.strip())
    except Exception:
        return None


def guess_type(file: File, default: str) -> str:
    ct = (getattr(file, "content_type", None) or "").split(";")[0].strip().lower()
    if ct and ct != "application/octet-stream":
        return ct
    for name in (getattr(file, "filename", None), file.path, file.uri):
        if name:
            guessed, _ = mimetypes.guess_type(str(name).split("?")[0])
            if guessed:
                return guessed
    return default


def public_https(file: File) -> Optional[str]:
    uri = getattr(file, "uri", None) or ""
    return uri if uri.startswith("https://") else None


class App(BaseApp):
    async def setup(self, config):
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        key = os.environ.get("ATMEE_API_KEY")
        if not key:
            raise AtmeeError("ATMEE_API_KEY is not set; connect the Atmee login on inference.sh")
        # The key goes only to api.atmanity.us; uploads and downloads use the bare client.
        self.client = httpx.AsyncClient(
            base_url=API_BASE,
            headers={"X-Api-Key": key},
            timeout=httpx.Timeout(180.0, connect=30.0),
        )
        self.bare = httpx.AsyncClient(timeout=httpx.Timeout(300.0, connect=30.0), follow_redirects=True)
        self.request_id: Optional[str] = None
        self.logger.info("Atmee V2 video initialized")

    # ---- inputs -------------------------------------------------------------

    async def _upload(self, path: str, kind: str, content_type: str, filename: str) -> str:
        resp = await self.client.post(UPLOADS_PATH, json={"kind": kind, "fileName": filename[:255], "contentType": content_type})
        if resp.status_code >= 400:
            raise_vendor_error(resp, "upload")
        up = resp.json()
        upload_id = up["uploadId"]
        headers = dict(up.get("uploadHeaders") or {})
        headers.setdefault("Content-Type", content_type)
        size = os.path.getsize(path)
        if up.get("maxBytes") and size > int(up["maxBytes"]):
            raise AtmeeError("%s file is %d bytes; Atmee takes at most %s" % (kind, size, up["maxBytes"]))
        with open(path, "rb") as fh:
            data = fh.read()
        put = await self.bare.put(up["uploadUrl"], content=data, headers=headers)
        if put.status_code >= 400:
            raise AtmeeError("Upload of the %s file failed (%d): %s" % (kind, put.status_code, put.text[:300]))
        deadline = time.monotonic() + UPLOAD_POLL_DEADLINE_S
        while True:
            st = await self.client.get("%s/%s" % (UPLOADS_PATH, upload_id))
            if st.status_code >= 400 and st.status_code not in (429, 500, 502, 503, 504):
                raise_vendor_error(st, "upload status")
            status = st.json().get("status") if st.status_code < 400 else None
            if status in ("uploaded", "consumed"):
                break
            if status == "expired":
                raise AtmeeError("Atmee upload %s expired before the file arrived" % upload_id)
            if time.monotonic() > deadline:
                raise AtmeeError("Atmee upload %s still not ready after %ds" % (upload_id, UPLOAD_POLL_DEADLINE_S))
            await asyncio.sleep(1.5)
        self.logger.info("uploaded %s (%s, %d bytes) as upload:%s", kind, content_type, size, upload_id)
        return "upload:%s" % upload_id

    async def _image_ref(self, image: File) -> str:
        ct = guess_type(image, "image/png")
        size = os.path.getsize(image.path) if image.path and os.path.exists(image.path) else 0
        url = public_https(image)
        if url and ct in IMAGE_TYPES and size <= MAX_IMAGE_BYTES:
            self.logger.info("image passed by URL (%s, %d bytes)", ct, size)
            return url
        path = image.path
        if ct not in IMAGE_TYPES or size > MAX_IMAGE_BYTES:
            from inferencesh.images import ImageLimits, fit_image
            data, ct = fit_image(image.path, ImageLimits(max_bytes=MAX_IMAGE_BYTES, mime_types=("image/png", "image/jpeg", "image/webp")))
            ext = mimetypes.guess_extension(ct) or ".png"
            fd, path = tempfile.mkstemp(suffix=ext)
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
        return await self._upload(path, "portrait", ct, os.path.basename(path))

    async def _audio_ref(self, audio: File) -> str:
        url = public_https(audio)
        if url:
            self.logger.info("audio passed by URL")
            return url
        ct = guess_type(audio, "audio/mpeg")
        size = os.path.getsize(audio.path)
        if size > MAX_VOICE_BYTES:
            raise AtmeeError("Audio file is %d bytes; Atmee voice uploads take at most 12 MB" % size)
        return await self._upload(audio.path, "voice", ct, os.path.basename(audio.path))

    # ---- clip ---------------------------------------------------------------

    async def _generate(self, body: dict) -> dict:
        """POST the clip with one Idempotency-Key, retrying the same request until it comes back."""
        key = str(uuid.uuid4())
        self.request_id = key
        start = time.monotonic()
        transient = 0
        attempt = 0
        while True:
            attempt += 1
            try:
                resp = await self.client.post(CLIPS_PATH, json=body, headers={"Idempotency-Key": key})
            except (httpx.TimeoutException, httpx.TransportError) as e:
                # Same key: a retry never charges twice.
                transient += 1
                if transient > 8:
                    raise AtmeeError("Atmee did not answer after %d tries: %s" % (transient, e))
                self.logger.warning("clip request %s: network error (%s), retrying", key, type(e).__name__)
                await asyncio.sleep(10)
                continue
            elapsed = time.monotonic() - start
            if resp.status_code == 200:
                data = resp.json()
                self.logger.info("clip %s ready after %.1fs (%d attempts)", key, elapsed, attempt)
                return data
            code, message = error_from_response(resp)
            if code in RETRY_CODES or resp.status_code in (409, 429):
                wait = parse_retry_after(resp.headers.get("Retry-After"))
                if attempt == 1 or attempt % 5 == 0:
                    self.logger.info("clip %s: %d %s, waiting %.0fs (%.0fs elapsed)", key, resp.status_code, code, wait, elapsed)
            elif resp.status_code in (500, 502, 503, 504) and code != "generation_unavailable":
                transient += 1
                if transient > 8:
                    raise_vendor_error(resp, "clip generation")
                wait = parse_retry_after(resp.headers.get("Retry-After"), 15.0)
                self.logger.warning("clip %s: %d %s, retrying in %.0fs", key, resp.status_code, code, wait)
            else:
                raise_vendor_error(resp, "clip generation")
            if elapsed + wait > CLIP_DEADLINE_S:
                raise AtmeeError("Atmee clip %s still rendering after %d minutes; giving up" % (key, int(elapsed // 60)))
            await asyncio.sleep(wait)

    async def _fresh_clip(self, key: str) -> dict:
        resp = await self.client.get("%s/%s" % (CLIPS_PATH, key))
        if resp.status_code >= 400:
            raise_vendor_error(resp, "clip read")
        return resp.json()

    async def _download(self, url: str, dest: str) -> int:
        t0 = time.monotonic()
        async with self.bare.stream("GET", url) as r:
            if r.status_code >= 400:
                raise AtmeeError("clip download failed (%d)" % r.status_code)
            with open(dest, "wb") as fh:
                async for chunk in r.aiter_bytes(1 << 20):
                    fh.write(chunk)
        size = os.path.getsize(dest)
        self.logger.info("downloaded clip: %d bytes in %.1fs", size, time.monotonic() - t0)
        return size

    @function(annotations={
        "title": "Generate video clip",
        "readOnlyHint": False,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": True,
    })
    async def run(self, input_data: AppInput) -> AppOutput:
        """Animate an image into a 1-15 s mp4 from a prompt, optionally lip-synced to audio."""
        width, height = (int(v) for v in input_data.resolution.split("x"))

        duration = input_data.duration_seconds
        if input_data.audio is not None and duration is None:
            secs = probe_seconds(input_data.audio.path)
            if not secs:
                raise AtmeeError("Could not read the audio's length; set duration_seconds (1-15)")
            # mp3 encoders pad a few tens of ms; don't let that push the clip a second (or a tier) longer.
            duration = min(15, max(1, math.ceil(secs - 0.05)))
            self.logger.info("audio is %.2fs -> durationSeconds %d", secs, duration)
        if duration is None:
            duration = 8

        prompt = input_data.prompt.strip()
        directed = False
        if input_data.audio is not None and input_data.lip_sync:
            if len(prompt) + len(SPEECH_DIRECTIVE) <= MAX_PROMPT_CHARS:
                prompt = prompt.rstrip(" .") + "." + SPEECH_DIRECTIVE
                directed = True
            else:
                self.logger.warning("prompt too long to add the speech direction; sent as given")

        image_ref = await self._image_ref(input_data.image)
        body = {
            "image": image_ref,
            "prompt": prompt,
            "durationSeconds": duration,
            "resolution": {"width": width, "height": height},
            "seed": input_data.seed,
        }
        if input_data.audio is not None:
            body["audio"] = await self._audio_ref(input_data.audio)

        self.logger.info("request: %dx%d %ds seed=%d audio=%s speech_direction=%s prompt_chars=%d",
                         width, height, duration, input_data.seed, input_data.audio is not None, directed, len(prompt))
        data = await self._generate(body)
        key = self.request_id
        clip = data.get("clip") or {}
        if clip.get("unavailable") or not clip.get("url"):
            self.logger.info("clip has no url in the answer; reading it again")
            clip = (await self._fresh_clip(key)).get("clip") or clip
        if not clip.get("url"):
            raise AtmeeError("Atmee returned no clip url (request %s): %s" % (key, json.dumps(data)[:300]))

        out_dir = tempfile.mkdtemp(prefix="atmee-")
        dest = os.path.join(out_dir, "clip.mp4")
        try:
            await self._download(clip["url"], dest)
        except AtmeeError:
            clip = (await self._fresh_clip(key)).get("clip") or {}
            if not clip.get("url"):
                raise
            await self._download(clip["url"], dest)

        out_w = int(clip.get("width") or width)
        out_h = int(clip.get("height") or height)
        out_secs = int(clip.get("durationSeconds") or duration)
        micro = int(data.get("microcreditsCharged") or 0)
        credits = micro / 100.0
        tier = duration_tier(out_secs)
        res_class = "720p" if min(out_w, out_h) >= 720 else "480p"
        size = "%dx%d" % (out_w, out_h)
        aspect = ASPECTS.get((out_w, out_h), "custom")
        self.logger.info(
            "usage: size=%s resolution=%s aspect=%s seconds=%d tier=%ds microcredits=%d credits=%.2f replayed=%s request=%s",
            size, res_class, aspect, out_secs, tier, micro, credits, data.get("replayed"), key,
        )
        self.request_id = None

        inputs = [ImageMeta(count=1)]
        if input_data.audio is not None:
            inputs.append(AudioMeta(seconds=float(duration)))
        output_meta = OutputMeta(
            inputs=inputs,
            outputs=[VideoMeta(
                width=out_w,
                height=out_h,
                resolution=res_class,
                seconds=float(out_secs),
                fps=25,
                extra={
                    "size": size,
                    "aspect": aspect,
                    "duration_tier": tier,
                    "with_audio": input_data.audio is not None,
                    "microcredits": micro,
                    "credits": credits,
                    "replayed": bool(data.get("replayed")),
                    "request_id": key,
                },
            )],
        )
        return AppOutput(
            video=File(path=dest),
            duration_seconds=out_secs,
            width=out_w,
            height=out_h,
            credits_charged=credits,
            output_meta=output_meta,
        )

    async def on_cancel(self):
        # Atmee has no cancel route; the render finishes (and charges) on its side.
        if self.request_id:
            self.logger.info("cancel requested; Atmee clip %s cannot be cancelled upstream", self.request_id)
        return True

    async def unload(self):
        await self.client.aclose()
        await self.bare.aclose()
