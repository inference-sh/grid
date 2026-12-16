"""
Seed Audio 1.5 - BytePlus ModelArk audio generation (dola-seed-audio-1-5-261128).

One Ark route, POST /contents/generations, does four mutually exclusive tasks,
chosen by the roles of the content items. Each billing task is its own function
so pricing can branch on task_function:

  video_to_audio       video (+ prompt, + reference voices) -> audio   $0.90/min
  text_to_audio        prompt -> audio                                 $0.15/min
  reference_to_audio   prompt + reference audio or image -> audio      $0.15/min
  dub_video            video -> translated, dubbed audio               $0.60/min
  separate_tracks      audio + prompt -> up to 6 stems                 $0.05/min (summed over tracks)

The route is synchronous: the response carries the result URLs and
usage.duration_ms (the billed output length; for separation the sum over tracks).
The Ark Go/Python SDKs have no type for it, so this uses raw HTTP.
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
from enum import Enum
from typing import List, Literal, Optional

import httpx
from inferencesh import BaseApp, BaseAppInput, BaseAppOutput, File, function
from inferencesh.models.output_meta import AudioMeta, OutputMeta
from pydantic import BaseModel, Field, model_validator

BASE_URL = "https://ark.ap-southeast.bytepluses.com/api/v3"
MODEL_ID = "dola-seed-audio-1-5-261128"

DEFAULT_SFX_PROMPT = (
    "Generate synchronized sound effects, ambience and background music that match "
    "the actions, scene and rhythm of the video. No dialogue."
)

# Generation annotations shared by every function: each call is a paid vendor job.
GEN = {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True}


class OutputFormat(str, Enum):
    wav = "wav"
    mp3 = "mp3"
    ogg_opus = "ogg_opus"


SampleRate = Literal[8000, 16000, 24000, 32000, 44100, 48000]

DubLanguage = Literal[
    "zh", "en", "ja", "ko", "de", "fr", "pt-BR", "th", "id", "vi", "ms", "fil", "it", "ru", "nl",
    "pl", "tr", "sv", "es-ES", "es-MX", "ar", "pt-PT", "fi", "da", "no", "cs", "hu", "el", "ro", "hi",
]


# ---------------------------------------------------------------- inputs

class OutputOptions(BaseAppInput):
    output_format: OutputFormat = Field(default=OutputFormat.wav, description="Output audio format. ogg_opus is always 48000 Hz.")
    sample_rate: SampleRate = Field(default=44100, description="Output sample rate in Hz (ignored for ogg_opus, which is 48000).")
    watermark: bool = Field(default=False, description="Append the vendor's audible audio watermark at the end.")


class VoiceControls(BaseAppInput):
    speech_rate: int = Field(default=0, ge=-50, le=100, description="Speech rate: -50 is about 0.5x, 100 about 2x.")
    loudness_rate: int = Field(default=0, ge=-50, le=100, description="Volume: -50 is about 0.5x, 100 about 2x.")
    pitch_rate: int = Field(default=0, ge=-12, le=12, description="Pitch shift in semitones.")
    include_subtitles: bool = Field(default=False, description="Also return SRT subtitles of the generated speech.")


class VideoToAudioInput(OutputOptions, VoiceControls):
    video: File = Field(description="Video to score (mp4 or mov, 4-360 s, 360p-1080p, 12-60 fps). The output audio matches its length.")
    prompt: str = Field(default=DEFAULT_SFX_PROMPT, min_length=1, max_length=10000, description="What the audio should contain: sound effects, ambience, music, and any exact dialogue lines. The model reads the video frames itself.")
    reference_audios: List[File] = Field(default_factory=list, max_length=6, description="Optional voices to clone for dialogue (wav or mp3, 2-30 s each, at most 6, 180 s in total). Refer to them in the prompt as @Audio 1, @Audio 2...")
    include_video: bool = Field(default=True, description="Also return the input video with the generated audio track.")


class TextToAudioInput(OutputOptions, VoiceControls):
    prompt: str = Field(min_length=1, max_length=10000, description="Describe the audio: speakers, exact dialogue lines, emotion, music, sound effects and timing (up to 6 minutes).", examples=["Heavy rain on a tin roof, distant thunder rolling in at 3s, a cat meows twice near the end. 10 seconds."])


class ReferenceToAudioInput(OutputOptions, VoiceControls):
    prompt: str = Field(min_length=1, max_length=10000, description="Describe the audio; refer to reference voices as @Audio 1, @Audio 2...")
    reference_audios: List[File] = Field(default_factory=list, max_length=6, description="Reference voices to clone (wav or mp3, 2-30 s each, at most 6, 180 s in total).")
    image: Optional[File] = Field(default=None, description="Character image to derive a voice from (300-6000 px). Cannot be combined with reference audio.")

    @model_validator(mode="after")
    def _one_kind(self):
        if self.image is not None and self.reference_audios:
            raise ValueError("image cannot be combined with reference_audios; send one or the other")
        if self.image is None and not self.reference_audios:
            raise ValueError("give reference_audios or an image (for text only use text_to_audio)")
        return self


class Glossary(BaseModel):
    source: str = Field(min_length=1, max_length=50, description="Term or hot word in the source language.")
    target: Optional[str] = Field(default=None, max_length=50, description="Translation to force; omit for a hot word.")


class DubVideoInput(OutputOptions):
    video: File = Field(description="Video with Chinese or English speech (mp4 or mov, 4-360 s). Output audio matches its length.")
    target_language: DubLanguage = Field(default="en", description="Language to dub into.")
    dialogue_enhancement: Literal["off", "low", "medium", "high"] = Field(default="off", description="Lower the background under the dubbed voices (free).")
    glossaries: List[Glossary] = Field(default_factory=list, max_length=20, description="Up to 20 terms or hot words. Not with custom_subtitle.")
    custom_subtitle: Optional[File] = Field(default=None, description="Target-language SRT to dub from instead of translating (UTF-8, entries at most 15 s).")
    include_video: bool = Field(default=True, description="Also return the dubbed video.")
    include_subtitles: bool = Field(default=True, description="Also return target and source SRT subtitles (not available with custom_subtitle).")

    @model_validator(mode="after")
    def _exclusive(self):
        if self.custom_subtitle is not None and self.glossaries:
            raise ValueError("custom_subtitle and glossaries cannot be used together")
        return self


class SeparateTracksInput(OutputOptions):
    audio: File = Field(description="Mixed audio to split (wav or mp3, 2-360 s, at most 90 MB).")
    prompt: str = Field(default="Split this audio into three tracks: all speech in one track, background music in one track, and all sound effects in one track.", min_length=1, max_length=10000, description="How to split it (up to 6 tracks). Ask for merges explicitly, e.g. 'voice in one track, music and effects in another'.")


# ---------------------------------------------------------------- outputs

class Track(BaseModel):
    audio: File = Field(description="The separated track.")
    type: Optional[str] = Field(default=None, description="speaker, sfx, bgm or composite.")
    description: Optional[str] = Field(default=None, description="The model's description of the track.")


class AudioOutput(BaseAppOutput):
    audio: File = Field(description="The generated audio (for separation, the first track).")
    tracks: List[Track] = Field(default_factory=list, description="Separated tracks (separate_tracks only).")
    video: Optional[File] = Field(default=None, description="The input video with the new audio track, when requested.")
    subtitles: Optional[File] = Field(default=None, description="SRT subtitles of the generated speech, when requested.")
    source_subtitles: Optional[File] = Field(default=None, description="SRT subtitles of the original speech (dub_video only).")
    duration_ms: int = Field(default=0, description="Billed output duration in milliseconds (vendor usage.duration_ms; summed over tracks for separation).")


# ---------------------------------------------------------------- helpers

def _probe_seconds(path: str) -> Optional[float]:
    try:
        r = subprocess.run(["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", path],
                           capture_output=True, text=True, timeout=30)
        return float(json.loads(r.stdout)["format"]["duration"])
    except Exception:
        return None


def _ext(f: File) -> str:
    for name in (getattr(f, "filename", None), f.path, f.uri):
        if name:
            e = os.path.splitext(name.split("?")[0])[1].lower().lstrip(".")
            if e:
                return e
    return ""


def _public_url(f: File, what: str) -> str:
    """Ark takes videos and SRT files only by URL; the platform keeps the input URL in File.uri."""
    if f.uri and f.uri.startswith(("http://", "https://")):
        return f.uri
    raise ValueError("%s must be given as a public http(s) URL; the vendor does not accept uploaded bytes for it" % what)


def _audio_data_url(f: File, max_mb: int) -> str:
    ext = _ext(f)
    if ext not in ("wav", "mp3"):
        raise ValueError("audio must be wav or mp3, got %r" % (ext or "unknown"))
    size = os.path.getsize(f.path)
    if size > max_mb * 1024 * 1024:
        raise ValueError("audio is %.1f MB, the limit is %d MB" % (size / 1048576, max_mb))
    with open(f.path, "rb") as fh:
        b64 = base64.b64encode(fh.read()).decode()
    return "data:audio/%s;base64,%s" % ("mpeg" if ext == "mp3" else "wav", b64)


def _check_video(f: File):
    ext = _ext(f)
    if ext and ext not in ("mp4", "mov"):
        raise ValueError("video must be mp4 or mov, got %s" % ext)
    if f.path and os.path.exists(f.path):
        secs = _probe_seconds(f.path)
        if secs is not None and not (4 <= secs <= 360):
            raise ValueError("video is %.1f s long; the model takes 4-360 s" % secs)


class App(BaseApp):
    async def setup(self):
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        key = os.environ.get("ARK_API_KEY")
        if not key:
            raise RuntimeError("ARK_API_KEY environment variable is required")
        # Dubbing takes ~10 minutes upstream and the call is synchronous.
        timeout = httpx.Timeout(connect=30, read=1800, write=300, pool=30)
        self.client = httpx.AsyncClient(base_url=BASE_URL, timeout=timeout,
                                        headers={"Authorization": "Bearer " + key})
        self.bare = httpx.AsyncClient(timeout=httpx.Timeout(300, connect=30), follow_redirects=True)
        self.logger.info("Seed Audio 1.5 ready, model %s", MODEL_ID)

    async def unload(self):
        await self.client.aclose()
        await self.bare.aclose()

    # ------------------------------------------------------------ plumbing

    def _base_body(self, inp: OutputOptions, voice: Optional[VoiceControls]) -> dict:
        cfg = {"sample_rate": 48000 if inp.output_format == OutputFormat.ogg_opus else inp.sample_rate}
        if voice is not None:
            cfg.update(speech_rate=voice.speech_rate, loudness_rate=voice.loudness_rate, pitch_rate=voice.pitch_rate)
        return {"model": MODEL_ID, "output_format": inp.output_format.value,
                "audio_config": cfg, "watermark": inp.watermark}

    async def _generate(self, body: dict) -> dict:
        roles = [c.get("role", c["type"]) for c in body["content"]]
        self.logger.info("request: roles=%s include=%s format=%s", roles, body.get("include"), body.get("output_format"))
        t0 = time.time()
        for attempt in range(5):
            r = await self.client.post("/contents/generations", json=body)
            if r.status_code == 429 and attempt < 4:   # no job was made; the only safe retry
                wait = float(r.headers.get("retry-after") or 5 * (attempt + 1))
                self.logger.warning("429 from Ark, retrying in %.0fs", wait)
                await asyncio.sleep(wait)
                continue
            break
        self.logger.info("response %s in %.1fs", r.status_code, time.time() - t0)
        try:
            data = r.json()
        except Exception:
            data = {}
        err = data.get("error") if isinstance(data, dict) else None
        if r.status_code >= 400 or err:
            msg = (err or {}).get("message") or r.text[:500]
            code = (err or {}).get("code") or r.status_code
            raise RuntimeError("Seed Audio request failed (%s): %s" % (code, msg))
        self.logger.info("request id %s", data.get("id"))
        return data

    async def _download(self, url: str, suffix: str) -> str:
        t0 = time.time()
        fd, path = tempfile.mkstemp(suffix=suffix)
        os.close(fd)
        for attempt in range(3):
            try:
                async with self.bare.stream("GET", url) as r:
                    r.raise_for_status()
                    with open(path, "wb") as fh:
                        async for chunk in r.aiter_bytes(1 << 16):
                            fh.write(chunk)
                break
            except (httpx.TransportError, httpx.HTTPStatusError) as e:
                if attempt == 2:
                    raise RuntimeError("download failed: %s" % e)
                await asyncio.sleep(2 ** attempt)
        self.logger.info("downloaded %s (%d bytes, %.1fs)", os.path.basename(path), os.path.getsize(path), time.time() - t0)
        return path

    async def _finish(self, data: dict, task: str, video_suffix: str = ".mp4") -> AudioOutput:
        content = data.get("content") or {}
        audios = [a for a in (content.get("audios") or []) if a.get("url")]
        if not audios:
            raise RuntimeError("Seed Audio returned no audio: %s" % json.dumps(data)[:500])
        fmt = data.get("output_format") or "wav"
        suffix = "." + ("ogg" if fmt == "ogg_opus" else fmt)
        tracks = []
        for a in audios:
            p = await self._download(a["url"], suffix)
            tracks.append(Track(audio=File(path=p), type=a.get("type"), description=a.get("description")))

        def first_srt(items):
            for s in items or []:
                if s.get("format") == "srt" and s.get("url"):
                    return s["url"]
            return None

        video = None
        if content.get("video_url"):
            video = File(path=await self._download(content["video_url"], video_suffix))
        subs = first_srt(content.get("subtitles"))
        src_subs = first_srt(content.get("subtitles_source"))
        subtitles = File(path=await self._download(subs, ".srt")) if subs else None
        source_subtitles = File(path=await self._download(src_subs, ".srt")) if src_subs else None

        usage = data.get("usage") or {}
        duration_ms = int(usage.get("duration_ms") or 0)
        sr = int((data.get("audio_config") or {}).get("sample_rate") or 0)
        n = len(tracks) if task == "separate_tracks" else 1
        self.logger.info("usage: task=%s duration_ms=%d final_duration_ms=%s tracks=%d", task, duration_ms, usage.get("final_duration_ms"), n)
        meta = OutputMeta(outputs=[AudioMeta(
            seconds=duration_ms / 1000.0, sample_rate=sr,
            extra={"task": task, "duration_ms": duration_ms, "tracks": n,
                   "final_duration_ms": int(usage.get("final_duration_ms") or 0)},
        )])
        return AudioOutput(
            audio=tracks[0].audio,
            tracks=tracks if task == "separate_tracks" else [],
            video=video, subtitles=subtitles, source_subtitles=source_subtitles,
            duration_ms=duration_ms, output_meta=meta,
        )

    def _ref_audio_items(self, files: List[File]) -> list:
        items, total = [], 0.0
        for i, f in enumerate(files, 1):
            secs = _probe_seconds(f.path) if f.path else None
            if secs is not None:
                if not (2 <= secs <= 30):
                    raise ValueError("reference audio %d is %.1f s; each must be 2-30 s" % (i, secs))
                total += secs
            items.append({"type": "audio_url", "audio_url": {"url": _audio_data_url(f, 15)}, "role": "reference_audio"})
        if total > 180:
            raise ValueError("reference audio totals %.0f s; the limit is 180 s" % total)
        return items

    # ------------------------------------------------------------ functions

    @function(annotations={"title": "Video to audio / SFX", **GEN})
    async def video_to_audio(self, input_data: VideoToAudioInput) -> AudioOutput:
        """Generate sound effects, ambience, music and optional dialogue for a video (TV2A/TAV2A). Output length equals the video's. Billed per output minute at the video-reference rate."""
        _check_video(input_data.video)
        content = [{"type": "text", "text": input_data.prompt},
                   {"type": "video_url", "video_url": {"url": _public_url(input_data.video, "video")}, "role": "reference_video"}]
        content += self._ref_audio_items(input_data.reference_audios)
        body = self._base_body(input_data, input_data)
        if input_data.include_video and input_data.speech_rate != 0:
            raise ValueError("speech_rate must be 0 when include_video is set (the video would go out of sync)")
        include = (["video_url"] if input_data.include_video else []) + (["subtitles.srt"] if input_data.include_subtitles else [])
        body.update(content=content, **({"include": include} if include else {}))
        suffix = "." + (_ext(input_data.video) or "mp4")
        return await self._finish(await self._generate(body), "video_to_audio", suffix)

    @function(annotations={"title": "Text to audio", **GEN})
    async def text_to_audio(self, input_data: TextToAudioInput) -> AudioOutput:
        """Generate speech, music, ambience and sound effects from a text prompt (up to 6 minutes). Billed per output minute."""
        body = self._base_body(input_data, input_data)
        body["content"] = [{"type": "text", "text": input_data.prompt}]
        if input_data.include_subtitles:
            body["include"] = ["subtitles.srt"]
        return await self._finish(await self._generate(body), "text_to_audio")

    @function(annotations={"title": "Reference voices or image to audio", **GEN})
    async def reference_to_audio(self, input_data: ReferenceToAudioInput) -> AudioOutput:
        """Generate audio from a prompt plus up to 6 reference voices (cloned) or one character image (no video). Billed per output minute at the no-video reference rate."""
        content = [{"type": "text", "text": input_data.prompt}]
        if input_data.image is not None:
            from inferencesh.images import ImageLimits, fit_image
            data, mime = fit_image(input_data.image.path, ImageLimits(max_long_edge=6000, max_bytes=10 * 1024 * 1024,
                                                                      mime_types=("image/png", "image/jpeg", "image/webp")))
            content.append({"type": "image_url", "role": "reference_image",
                            "image_url": {"url": "data:%s;base64,%s" % (mime, base64.b64encode(data).decode())}})
        else:
            content += self._ref_audio_items(input_data.reference_audios)
        body = self._base_body(input_data, input_data)
        body["content"] = content
        if input_data.include_subtitles:
            body["include"] = ["subtitles.srt"]
        return await self._finish(await self._generate(body), "reference_to_audio")

    @function(annotations={"title": "Translate and dub video", **GEN})
    async def dub_video(self, input_data: DubVideoInput) -> AudioOutput:
        """Translate the Chinese or English speech in a video into one of 30 languages and dub it in the original voices (takes about 10 minutes). Output length equals the video's. Billed per output minute."""
        _check_video(input_data.video)
        cfg = {"target_language": input_data.target_language, "dialogue_enhancement": input_data.dialogue_enhancement}
        if input_data.custom_subtitle is not None:
            cfg["custom_subtitle"] = {"format": "srt", "url": _public_url(input_data.custom_subtitle, "custom_subtitle")}
        if input_data.glossaries:
            cfg["glossaries"] = [g.model_dump(exclude_none=True) for g in input_data.glossaries]
        body = self._base_body(input_data, None)
        include = (["video_url"] if input_data.include_video else [])
        if input_data.include_subtitles and input_data.custom_subtitle is None:
            include += ["subtitles.srt", "subtitles_source.srt"]
        body.update(content=[{"type": "video_url", "video_url": {"url": _public_url(input_data.video, "video")}, "role": "dubbing_video"}],
                    dubbing_config=cfg)
        if include:
            body["include"] = include
        suffix = "." + (_ext(input_data.video) or "mp4")
        return await self._finish(await self._generate(body), "dub_video", suffix)

    @function(annotations={"title": "Separate audio tracks", **GEN})
    async def separate_tracks(self, input_data: SeparateTracksInput) -> AudioOutput:
        """Split mixed audio into up to 6 stems (speech, sound effects, music, or merged composites) as the prompt asks. Billed per minute of every output track."""
        secs = _probe_seconds(input_data.audio.path) if input_data.audio.path else None
        if secs is not None and not (2 <= secs <= 360):
            raise ValueError("audio is %.1f s; separation takes 2-360 s" % secs)
        body = self._base_body(input_data, None)
        body["content"] = [{"type": "text", "text": input_data.prompt},
                           {"type": "audio_url", "audio_url": {"url": _audio_data_url(input_data.audio, 90)}, "role": "separate_audio"}]
        return await self._finish(await self._generate(body), "separate_tracks")
