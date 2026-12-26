"""
Video Breakdown: turn a video into documents someone could use to recreate it.

breakdown_video (default) runs the whole pipeline:
  1. PySceneDetect (ContentDetector) splits the video into scenes; ffmpeg pulls
     keyframes from each scene.
  2. The audio track is extracted with ffmpeg and transcribed by ElevenLabs
     Scribe (billed per minute of audio sent).
  3. Gemini on Vertex AI describes every scene from its keyframes and the
     dialogue spoken in it, then writes an overall production brief.
  4. The app writes recreation_guide.md, shot_list.json and transcript.srt.

detect_scenes and transcribe_video run steps 1 and 2 on their own.
"""

import asyncio
import json
import logging
import os
import random
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional

from inferencesh import (
    AudioMeta,
    BaseApp,
    BaseAppInput,
    BaseAppOutput,
    File,
    ImageMeta,
    OutputMeta,
    TextMeta,
    VideoMeta,
    function,
)
from pydantic import BaseModel, Field

from .elevenlabs_helper import speech_to_text
from .gemini_chat_helper import create_vertex_client

GEMINI_MODEL = "gemini-3.7-flash"
SCRIBE_MODEL = "scribe_v2"
MAX_VIDEO_SECONDS = 30 * 60
FRAME_LONG_EDGE = 1024
LLM_CONCURRENCY = 4

ANNOTATIONS = {"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": True}


# ---------------------------------------------------------------- schemas

class SceneOptions(BaseAppInput):
    video: File = Field(description="The video to break down (MP4, MOV, WebM, MKV). Up to 30 minutes.")
    threshold: float = Field(default=27.0, ge=5, le=100, description="Scene cut sensitivity (PySceneDetect ContentDetector). Lower finds more cuts.")
    min_scene_seconds: float = Field(default=1.0, ge=0.2, le=30, description="Shortest scene allowed, in seconds.")
    max_scenes: int = Field(default=30, ge=1, le=60, description="Most scenes to keep; the shortest are merged into a neighbour beyond this.")
    frames_per_scene: int = Field(default=2, ge=1, le=3, description="Keyframes taken from each scene.")


class BreakdownInput(SceneOptions):
    transcribe: bool = Field(default=True, description="Transcribe the audio with ElevenLabs Scribe.")
    language_code: Optional[str] = Field(default=None, pattern=r"^[a-z]{2,3}$", description="Spoken language (ISO 639 code like 'en' or 'eng'). Empty: detect.")
    diarize: bool = Field(default=False, description="Label who is speaking in the transcript.")
    document_language: str = Field(default="English", max_length=40, description="Language the documents are written in.")
    notes: Optional[str] = Field(default=None, max_length=2000, description="Extra instructions for the describer (what to focus on).")


class TranscribeInput(BaseAppInput):
    video: File = Field(description="The video (or audio file) to transcribe. Up to 30 minutes.")
    language_code: Optional[str] = Field(default=None, pattern=r"^[a-z]{2,3}$", description="Spoken language (ISO 639 code like 'en' or 'eng'). Empty: detect.")
    diarize: bool = Field(default=False, description="Label who is speaking.")


class Scene(BaseModel):
    index: int = Field(description="Scene number, from 1")
    start: float = Field(description="Start, seconds")
    end: float = Field(description="End, seconds")
    duration: float = Field(description="Length, seconds")
    keyframe_times: List[float] = Field(default_factory=list, description="Times of the keyframes taken")
    dialogue: str = Field(default="", description="What is said during the scene")
    description: Optional[Dict[str, Any]] = Field(default=None, description="The vision model's breakdown of the scene")


class DetectScenesOutput(BaseAppOutput):
    scenes: List[Scene] = Field(description="Scenes in order")
    keyframes: List[File] = Field(description="Keyframes, frames_per_scene per scene, in order")
    shot_list: File = Field(description="shot_list.json: scenes with timings and keyframe names")


class TranscribeOutput(BaseAppOutput):
    text: str = Field(description="Full transcript")
    language_code: Optional[str] = Field(default=None, description="Detected language")
    subtitles: Optional[File] = Field(default=None, description="transcript.srt")
    audio_seconds: float = Field(description="Seconds of audio sent to ElevenLabs")


class BreakdownOutput(BaseAppOutput):
    recreation_guide: File = Field(description="recreation_guide.md: production brief plus a scene-by-scene shot breakdown")
    shot_list: File = Field(description="shot_list.json: every scene with timings, dialogue and its structured description")
    subtitles: Optional[File] = Field(default=None, description="transcript.srt (when the video has speech)")
    keyframes: List[File] = Field(description="Keyframes referenced by the guide")
    overview: str = Field(description="The production brief (markdown)")
    transcript: str = Field(default="", description="Full transcript")
    scenes: List[Scene] = Field(description="Scenes with their descriptions")


# ---------------------------------------------------------------- media helpers

def _run(cmd: List[str]) -> str:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError("%s failed: %s" % (cmd[0], proc.stderr.strip()[-800:]))
    return proc.stdout


def probe(path: str) -> Dict[str, Any]:
    data = json.loads(_run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path]))
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    duration = float(data.get("format", {}).get("duration") or (video or {}).get("duration") or 0)
    fps = 0.0
    if video and video.get("avg_frame_rate") and video["avg_frame_rate"] != "0/0":
        n, d = video["avg_frame_rate"].split("/")
        fps = float(n) / float(d) if float(d) else 0.0
    return {
        "duration": duration,
        "width": int(video["width"]) if video else 0,
        "height": int(video["height"]) if video else 0,
        "fps": round(fps, 3),
        "has_video": video is not None,
        "has_audio": audio is not None,
    }


def detect_cuts(path: str, threshold: float, min_seconds: float, fps: float, duration: float) -> List[List[float]]:
    from scenedetect import ContentDetector, detect

    min_frames = max(1, int(round(min_seconds * (fps or 25))))
    found = detect(path, ContentDetector(threshold=threshold, min_scene_len=min_frames))
    spans = [[s.get_seconds(), e.get_seconds()] for s, e in found]
    if not spans:
        spans = [[0.0, duration]]
    return spans


def merge_to(spans: List[List[float]], limit: int) -> List[List[float]]:
    spans = [list(s) for s in spans]
    while len(spans) > limit:
        i = min(range(len(spans)), key=lambda k: spans[k][1] - spans[k][0])
        if i == 0:
            j = 1
        elif i == len(spans) - 1:
            j = i - 1
        else:
            j = i - 1 if (spans[i - 1][1] - spans[i - 1][0]) <= (spans[i + 1][1] - spans[i + 1][0]) else i + 1
        a, b = sorted((i, j))
        spans[a] = [spans[a][0], spans[b][1]]
        del spans[b]
    return spans


def frame_times(start: float, end: float, count: int) -> List[float]:
    length = max(end - start, 0.01)
    return [round(start + length * (k + 1) / (count + 1), 3) for k in range(count)]


def grab_frame(path: str, t: float, out: str) -> None:
    scale = "scale='if(gt(iw,ih),min(%d,iw),-2)':'if(gt(iw,ih),-2,min(%d,ih))'" % (FRAME_LONG_EDGE, FRAME_LONG_EDGE)
    _run(["ffmpeg", "-v", "error", "-y", "-ss", "%.3f" % t, "-i", path, "-frames:v", "1", "-vf", scale, "-q:v", "3", out])


def extract_audio(path: str, out: str) -> None:
    _run(["ffmpeg", "-v", "error", "-y", "-i", path, "-vn", "-ac", "1", "-ar", "16000", "-b:a", "64k", out])


def _ts(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return "%02d:%02d:%02d,%03d" % (h, m, s, ms)


def _tc(seconds: float) -> str:
    m, s = divmod(seconds, 60)
    return "%02d:%05.2f" % (int(m), s)


def words_to_cues(words: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    cues: List[Dict[str, Any]] = []
    cur: Optional[Dict[str, Any]] = None
    for w in words:
        if w.get("type") == "spacing":
            if cur is not None:
                cur["text"] += " "
            continue
        text = (w.get("text") or "").strip()
        if not text:
            continue
        start, end = float(w.get("start") or 0), float(w.get("end") or 0)
        speaker = w.get("speaker_id")
        if cur is not None and (start - cur["end"] > 0.8 or end - cur["start"] > 7 or speaker != cur["speaker"]
                                or (cur["text"].rstrip()[-1:] in ".?!" and len(cur["text"]) > 30)):
            cues.append(cur)
            cur = None
        if cur is None:
            cur = {"start": start, "end": end, "text": "", "speaker": speaker}
        cur["text"] += text
        cur["end"] = end
    if cur is not None:
        cues.append(cur)
    for c in cues:
        c["text"] = " ".join(c["text"].split())
    return cues


def write_srt(cues: List[Dict[str, Any]], out: str, diarize: bool) -> None:
    with open(out, "w") as f:
        for i, c in enumerate(cues, 1):
            text = c["text"]
            if diarize and c.get("speaker"):
                text = "[%s] %s" % (c["speaker"], text)
            f.write("%d\n%s --> %s\n%s\n\n" % (i, _ts(c["start"]), _ts(c["end"]), text))


def dialogue_between(cues: List[Dict[str, Any]], start: float, end: float) -> str:
    parts = []
    for c in cues:
        mid = (c["start"] + c["end"]) / 2
        if start <= mid < end:
            parts.append(("%s: " % c["speaker"] if c.get("speaker") else "") + c["text"])
    return " ".join(parts)


SCENE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "title": {"type": "STRING", "description": "A short name for the scene"},
        "summary": {"type": "STRING", "description": "What happens, in 1-3 sentences"},
        "shot_type": {"type": "STRING", "description": "e.g. wide, medium, close-up, overhead, POV"},
        "camera": {"type": "STRING", "description": "Camera angle, lens feel and movement (static, pan, dolly, handheld...)"},
        "subjects": {"type": "STRING", "description": "People, animals and objects on screen, with wardrobe and look"},
        "action": {"type": "STRING", "description": "Blocking: what moves, where and how"},
        "setting": {"type": "STRING", "description": "Location, set dressing, time of day"},
        "lighting": {"type": "STRING", "description": "Key light, mood, contrast, practicals"},
        "color_and_style": {"type": "STRING", "description": "Palette, grade, visual style, film/digital look"},
        "on_screen_text": {"type": "STRING", "description": "Titles, captions, logos, graphics visible; empty if none"},
        "audio": {"type": "STRING", "description": "Dialogue, voice-over, music and sound effects as far as can be told"},
        "transition": {"type": "STRING", "description": "How the scene likely cuts in/out (hard cut, dissolve, ...)"},
        "props_and_equipment": {"type": "STRING", "description": "Props, and gear likely needed to shoot it"},
        "generation_prompt": {"type": "STRING", "description": "A self-contained prompt to generate this shot with a text-to-video model"},
    },
    "required": ["title", "summary", "shot_type", "camera", "subjects", "action", "setting", "lighting",
                 "color_and_style", "on_screen_text", "audio", "transition", "props_and_equipment", "generation_prompt"],
}


class _Usage:
    def __init__(self) -> None:
        self.prompt_tokens = 0
        self.output_tokens = 0
        self.thinking_tokens = 0
        self.calls = 0
        self.images = 0

    def add(self, response: Any) -> None:
        u = getattr(response, "usage_metadata", None)
        self.calls += 1
        if u is None:
            return
        self.prompt_tokens += getattr(u, "prompt_token_count", 0) or 0
        self.output_tokens += getattr(u, "candidates_token_count", 0) or 0
        self.thinking_tokens += getattr(u, "thoughts_token_count", 0) or 0


# ---------------------------------------------------------------- app

class App(BaseApp):
    async def setup(self):
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        self._genai = None
        self.logger.info("video-breakdown ready")

    def _client(self):
        if self._genai is None:
            self._genai = create_vertex_client()
        return self._genai

    # ---------- steps shared by the functions

    def _check(self, info: Dict[str, Any], need_video: bool) -> None:
        if need_video and not info["has_video"]:
            raise ValueError("The file has no video stream.")
        if info["duration"] <= 0:
            raise ValueError("Could not read the file's duration.")
        if info["duration"] > MAX_VIDEO_SECONDS:
            raise ValueError("The video is %.0f s long; the limit is %d s (30 minutes)." % (info["duration"], MAX_VIDEO_SECONDS))

    async def _scenes(self, path: str, opts: SceneOptions, info: Dict[str, Any], workdir: str):
        t0 = time.monotonic()
        spans = await asyncio.to_thread(detect_cuts, path, opts.threshold, opts.min_scene_seconds, info["fps"], info["duration"])
        detected = len(spans)
        spans = merge_to(spans, opts.max_scenes)
        scenes: List[Scene] = []
        frames: List[str] = []
        for i, (start, end) in enumerate(spans, 1):
            times = frame_times(start, end, opts.frames_per_scene)
            for k, t in enumerate(times, 1):
                out = os.path.join(workdir, "scene%03d_frame%d.jpg" % (i, k))
                await asyncio.to_thread(grab_frame, path, t, out)
                frames.append(out)
            scenes.append(Scene(index=i, start=round(start, 3), end=round(end, 3), duration=round(end - start, 3), keyframe_times=times))
        self.logger.info("scenes: detected=%d kept=%d frames=%d in %.1fs", detected, len(scenes), len(frames), time.monotonic() - t0)
        return scenes, frames

    async def _transcribe(self, path: str, language_code: Optional[str], diarize: bool, workdir: str):
        audio = os.path.join(workdir, "audio.mp3")
        await asyncio.to_thread(extract_audio, path, audio)
        seconds = probe(audio)["duration"]
        t0 = time.monotonic()
        result = await asyncio.to_thread(
            speech_to_text, audio, SCRIBE_MODEL, language_code, diarize, False, self.logger,
        )
        words = result.get("words") or []
        cues = words_to_cues(words)
        srt = None
        if cues:
            srt = os.path.join(workdir, "transcript.srt")
            write_srt(cues, srt, diarize)
        self.logger.info("transcribed %.2fs of audio in %.1fs: %d words, %d cues, language=%s",
                         seconds, time.monotonic() - t0, len(words), len(cues), result.get("language_code"))
        return {"text": (result.get("text") or "").strip(), "language_code": result.get("language_code"),
                "cues": cues, "srt": srt, "seconds": seconds}

    async def _generate(self, contents: List[Any], config: Any, usage: _Usage) -> Any:
        from google.genai import errors

        delay = 2.0
        for attempt in range(5):
            try:
                resp = await self._client().aio.models.generate_content(model=GEMINI_MODEL, contents=contents, config=config)
                usage.add(resp)
                return resp
            except errors.APIError as err:
                code = getattr(err, "code", 0) or 0
                if code in (429, 500, 502, 503, 504) and attempt < 4:
                    self.logger.warning("Gemini %s, retrying in %.0fs: %s", code, delay, str(err)[:200])
                    await asyncio.sleep(delay + random.random())
                    delay *= 2
                    continue
                raise

    async def _describe_scene(self, scene: Scene, frame_paths: List[str], info: Dict[str, Any],
                              inp: BreakdownInput, usage: _Usage, sem: asyncio.Semaphore) -> Dict[str, Any]:
        from google.genai import types

        prompt = (
            "You are a director's assistant writing a shot breakdown so a crew can recreate this video exactly.\n"
            "Scene %d of the video, from %s to %s (%.1f s). The video is %dx%d at %.2f fps.\n"
            "The images are keyframes from this scene, in order, at %s s.\n"
            "Dialogue spoken during the scene: %s\n"
            "%s"
            "Describe only what you can see or hear evidence of; say 'unclear' rather than guessing. "
            "Write every field in %s."
        ) % (
            scene.index, _tc(scene.start), _tc(scene.end), scene.duration, info["width"], info["height"], info["fps"],
            ", ".join("%.2f" % t for t in scene.keyframe_times),
            json.dumps(scene.dialogue) if scene.dialogue else "(none transcribed)",
            ("Extra instructions: %s\n" % inp.notes) if inp.notes else "",
            inp.document_language,
        )
        parts: List[Any] = [types.Part.from_text(text=prompt)]
        for p in frame_paths:
            with open(p, "rb") as f:
                parts.append(types.Part.from_bytes(data=f.read(), mime_type="image/jpeg"))
        config = types.GenerateContentConfig(response_mime_type="application/json", response_schema=SCENE_SCHEMA, temperature=0.4)
        async with sem:
            resp = await self._generate([types.Content(role="user", parts=parts)], config, usage)
        usage.images += len(frame_paths)
        try:
            return json.loads(resp.text or "{}")
        except json.JSONDecodeError:
            return {"summary": resp.text or ""}

    async def _overview(self, scenes: List[Scene], transcript: str, info: Dict[str, Any], inp: BreakdownInput, usage: _Usage) -> str:
        from google.genai import types

        shot_list = [{"scene": s.index, "start": s.start, "end": s.end, "dialogue": s.dialogue, **(s.description or {})} for s in scenes]
        prompt = (
            "You are a producer. From the scene-by-scene breakdown and transcript of a video below, write a production "
            "brief in markdown so a team could recreate the video. Sections, as '## ' headings: Logline; Format and specs "
            "(duration %.1f s, %dx%d, %.2f fps, number of scenes, pacing and average shot length); Story and structure; "
            "Visual style guide (camera, lighting, palette, grade, typography); Cast and wardrobe; Locations and sets; "
            "Props and equipment; Sound, music and voice-over; Editing and transitions; Production checklist. Be "
            "concrete and practical; do not repeat the per-scene detail. Write in %s. No preamble.\n%s\n"
            "SCENES (JSON):\n%s\n\nTRANSCRIPT:\n%s"
        ) % (
            info["duration"], info["width"], info["height"], info["fps"], inp.document_language,
            ("Extra instructions: %s" % inp.notes) if inp.notes else "",
            json.dumps(shot_list, ensure_ascii=False), transcript or "(no speech)",
        )
        config = types.GenerateContentConfig(temperature=0.5)
        resp = await self._generate([types.Content(role="user", parts=[types.Part.from_text(text=prompt)])], config, usage)
        return (resp.text or "").strip()

    # ---------- functions

    @function(annotations={"title": "Break down a video", **ANNOTATIONS})
    async def breakdown_video(self, input_data: BreakdownInput) -> BreakdownOutput:
        """Split a video into scenes, transcribe it, describe every scene with Gemini and return recreation documents."""
        path = input_data.video.path
        info = probe(path)
        self._check(info, need_video=True)
        self.logger.info("video: %.2fs %dx%d %.2ffps audio=%s", info["duration"], info["width"], info["height"], info["fps"], info["has_audio"])
        workdir = tempfile.mkdtemp(prefix="breakdown_")

        scene_task = asyncio.create_task(self._scenes(path, input_data, info, workdir))
        tx = None
        if input_data.transcribe and info["has_audio"]:
            tx = await self._transcribe(path, input_data.language_code, input_data.diarize, workdir)
        scenes, frames = await scene_task
        cues = tx["cues"] if tx else []
        for s in scenes:
            s.dialogue = dialogue_between(cues, s.start, s.end)

        usage = _Usage()
        sem = asyncio.Semaphore(LLM_CONCURRENCY)
        n = input_data.frames_per_scene
        t0 = time.monotonic()
        descriptions = await asyncio.gather(*[
            self._describe_scene(s, frames[(s.index - 1) * n:s.index * n], info, input_data, usage, sem) for s in scenes
        ])
        for s, d in zip(scenes, descriptions):
            s.description = d
        overview = await self._overview(scenes, tx["text"] if tx else "", info, input_data, usage)
        self.logger.info("gemini: %d calls in %.1fs", usage.calls, time.monotonic() - t0)

        # documents
        guide_path = os.path.join(workdir, "recreation_guide.md")
        lines = ["# Recreation guide", "", overview, "", "## Scene-by-scene breakdown", ""]
        for s, d in zip(scenes, descriptions):
            d = d or {}
            lines.append("### Scene %d: %s (%s - %s, %.1f s)" % (s.index, d.get("title", ""), _tc(s.start), _tc(s.end), s.duration))
            lines.append("")
            lines.append("Keyframes: " + ", ".join("scene%03d_frame%d.jpg" % (s.index, k) for k in range(1, n + 1)))
            lines.append("")
            for key, label in (("summary", "Summary"), ("shot_type", "Shot"), ("camera", "Camera"), ("subjects", "Subjects"),
                               ("action", "Action"), ("setting", "Setting"), ("lighting", "Lighting"),
                               ("color_and_style", "Color and style"), ("on_screen_text", "On-screen text"),
                               ("audio", "Audio"), ("transition", "Transition"), ("props_and_equipment", "Props and equipment")):
                if d.get(key):
                    lines.append("- **%s:** %s" % (label, d[key]))
            if s.dialogue:
                lines.append("- **Dialogue:** %s" % s.dialogue)
            if d.get("generation_prompt"):
                lines.append("")
                lines.append("Generation prompt:")
                lines.append("")
                lines.append("> " + d["generation_prompt"])
            lines.append("")
        if tx and tx["text"]:
            lines += ["## Full transcript", "", tx["text"], ""]
        with open(guide_path, "w") as f:
            f.write("\n".join(lines))

        shot_path = os.path.join(workdir, "shot_list.json")
        with open(shot_path, "w") as f:
            json.dump({"video": info, "scenes": [s.model_dump() for s in scenes]}, f, ensure_ascii=False, indent=2)

        audio_seconds = tx["seconds"] if tx else 0.0
        self.logger.info(
            "usage: audio_seconds=%.2f prompt_tokens=%d output_tokens=%d thinking_tokens=%d llm_calls=%d scenes=%d frames=%d",
            audio_seconds, usage.prompt_tokens, usage.output_tokens, usage.thinking_tokens, usage.calls, len(scenes), len(frames),
        )
        meta = OutputMeta(
            inputs=[
                VideoMeta(width=info["width"], height=info["height"], seconds=info["duration"], fps=info["fps"],
                          extra={"scenes": len(scenes), "frames": len(frames)}),
                AudioMeta(seconds=round(audio_seconds, 3), extra={"model": SCRIBE_MODEL, "provider": "elevenlabs"}),
                TextMeta(tokens=usage.prompt_tokens, extra={"model": GEMINI_MODEL, "images": usage.images, "calls": usage.calls}),
            ],
            outputs=[
                TextMeta(tokens=usage.output_tokens + usage.thinking_tokens,
                         extra={"model": GEMINI_MODEL, "thinking_tokens": usage.thinking_tokens}),
            ],
        )
        return BreakdownOutput(
            recreation_guide=File(path=guide_path),
            shot_list=File(path=shot_path),
            subtitles=File(path=tx["srt"]) if tx and tx["srt"] else None,
            keyframes=[File(path=p) for p in frames],
            overview=overview,
            transcript=tx["text"] if tx else "",
            scenes=scenes,
            output_meta=meta,
        )

    @function(annotations={"title": "Detect scenes", "readOnlyHint": True, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False})
    async def detect_scenes(self, input_data: SceneOptions) -> DetectScenesOutput:
        """Split a video into scenes with PySceneDetect and return their timings and keyframes (no vendor calls)."""
        path = input_data.video.path
        info = probe(path)
        self._check(info, need_video=True)
        workdir = tempfile.mkdtemp(prefix="scenes_")
        scenes, frames = await self._scenes(path, input_data, info, workdir)
        shot_path = os.path.join(workdir, "shot_list.json")
        with open(shot_path, "w") as f:
            json.dump({"video": info, "scenes": [s.model_dump(exclude={"description", "dialogue"}) for s in scenes]}, f, indent=2)
        self.logger.info("usage: scenes=%d frames=%d video_seconds=%.2f", len(scenes), len(frames), info["duration"])
        return DetectScenesOutput(
            scenes=scenes,
            keyframes=[File(path=p) for p in frames],
            shot_list=File(path=shot_path),
            output_meta=OutputMeta(
                inputs=[VideoMeta(width=info["width"], height=info["height"], seconds=info["duration"], fps=info["fps"])],
                outputs=[ImageMeta(count=len(frames), extra={"scenes": len(scenes)})],
            ),
        )

    @function(annotations={"title": "Transcribe a video", **ANNOTATIONS})
    async def transcribe_video(self, input_data: TranscribeInput) -> TranscribeOutput:
        """Transcribe a video's audio track with ElevenLabs Scribe and return the text and SRT subtitles."""
        path = input_data.video.path
        info = probe(path)
        self._check(info, need_video=False)
        if not info["has_audio"]:
            raise ValueError("The file has no audio track to transcribe.")
        workdir = tempfile.mkdtemp(prefix="transcribe_")
        tx = await self._transcribe(path, input_data.language_code, input_data.diarize, workdir)
        self.logger.info("usage: audio_seconds=%.2f", tx["seconds"])
        return TranscribeOutput(
            text=tx["text"],
            language_code=tx["language_code"],
            subtitles=File(path=tx["srt"]) if tx["srt"] else None,
            audio_seconds=round(tx["seconds"], 3),
            output_meta=OutputMeta(
                inputs=[AudioMeta(seconds=round(tx["seconds"], 3), extra={"model": SCRIBE_MODEL, "provider": "elevenlabs"})],
                outputs=[],
            ),
        )

    async def unload(self):
        pass
