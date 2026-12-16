"""
Seed TTS 3.0 - ByteDance text-to-speech on BytePlus Voice (Seed Speech), model dola-seed-tts-3.0.

POST https://voice.ap-southeast-1.bytepluses.com/api/v3/text-to-speech/{voice_id}/streaming
with an X-Api-Key header. The response is JSONL: ready, audio (base64 chunks in order),
alignment (word timings, when enable_subtitle), final, or error.

Billing (BytePlus TTS 3.0 pay-as-you-go, $20 per million characters): a Chinese character
counts 2, every other character (letters, digits, punctuation, spaces, SSML and audio tags) 1.
The app computes that count from the text it sends and reports it in output_meta.
"""

import base64
import io
import json
import logging
import os
import re
import subprocess
import tempfile
import uuid
import wave
from typing import List, Literal, Optional
from urllib.parse import quote

import httpx
from inferencesh import BaseApp, BaseAppInput, BaseAppOutput, File, function
from inferencesh.models.output_meta import AudioMeta, OutputMeta, TextMeta
from pydantic import Field

BASE_URL = "https://voice.ap-southeast-1.bytepluses.com"
MODEL_ID = "dola-seed-tts-3.0"
MAX_CHARS = 10000

# Han ideographs (CJK Unified, Ext A, Compatibility, Ext B-G): billed as 2 characters each.
_HAN = re.compile("[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0003134f]")


def billable_characters(text: str) -> int:
    """BytePlus TTS billing count: Chinese characters 2, everything else 1."""
    return len(text) + len(_HAN.findall(text))


class AppInput(BaseAppInput):
    text: str = Field(
        min_length=1, max_length=MAX_CHARS,
        description="Text to speak (up to 10,000 characters). Inline audio tags in square brackets steer delivery, e.g. [whispering], [laughs], [excited].",
        examples=["[cheerful] Welcome to inference.sh! [whispering] Here is a little secret... [laughs] it just works."],
    )
    voice: str = Field(
        default="multi_female_jenny_v3_uranus_bigtts", min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.\-]+$",
        description="BytePlus Seed TTS 3.0 voice_id, e.g. multi_female_jenny_v3_uranus_bigtts (Jenny, English), multi_male_alex_v3_uranus_bigtts (Alex, English), multi_female_vv_v3_uranus_bigtts (Vivi, Chinese). Every preset voice speaks every supported language.",
    )
    language_code: str = Field(
        default="auto", max_length=32, pattern=r"^[A-Za-z0-9\-]+$",
        description="Language or dialect code (auto, en, zh-CN, ja, es, zh-CN-x-sichuan...). Setting it explicitly is recommended.",
    )
    output_format: Literal["mp3", "wav", "ogg_opus"] = Field(default="mp3", description="Audio format. wav is 16-bit PCM in a WAV container; ogg_opus is always 48000 Hz.")
    sample_rate: Literal[8000, 16000, 22050, 24000, 32000, 44100, 48000] = Field(default=24000, description="Sample rate in Hz (ignored for ogg_opus).")
    bit_rate: Literal[64000, 160000] = Field(default=64000, description="Bit rate for mp3 and ogg_opus (mp3 at 8000 Hz supports only 64000).")
    speed: float = Field(default=1.0, ge=0.5, le=2.0, description="Speech rate multiplier.")
    volume: float = Field(default=1.0, ge=0.5, le=2.0, description="Volume multiplier.")
    pitch: int = Field(default=0, ge=-12, le=12, description="Pitch shift in semitones.")
    instructions: List[str] = Field(default_factory=list, max_length=10, description="Delivery instructions, e.g. [\"Warm and natural\"].")
    text_normalization: bool = Field(default=True, description="Normalize numbers, dates and similar before speaking.")
    enable_markdown_filter: bool = Field(default=False, description="Parse Markdown in the text instead of reading it out.")
    silence_duration: int = Field(default=0, ge=0, le=30000, description="Silence in ms appended after the last sentence.")
    include_timestamps: bool = Field(default=False, description="Also return word-level timestamps as JSON (supported languages only).")


class AppOutput(BaseAppOutput):
    audio: File = Field(description="The generated speech.")
    timestamps: Optional[File] = Field(default=None, description="Word-level timestamps (JSON), when requested.")
    characters: int = Field(description="Billable characters (Chinese characters count 2, everything else 1).")


class App(BaseApp):
    async def setup(self):
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        key = os.environ.get("ARK_API_KEY")
        if not key:
            raise RuntimeError("ARK_API_KEY environment variable is required")
        self.client = httpx.AsyncClient(
            base_url=BASE_URL,
            timeout=httpx.Timeout(connect=30, read=600, write=60, pool=30),
            headers={"X-Api-Key": key, "Content-Type": "application/json"},
        )
        self.logger.info("Seed TTS 3.0 ready, model %s", MODEL_ID)

    async def unload(self):
        await self.client.aclose()

    def _build_body(self, inp: AppInput) -> dict:
        fmt = "pcm" if inp.output_format == "wav" else inp.output_format
        out = {"format": fmt}
        if fmt != "ogg_opus":
            out["sample_rate"] = inp.sample_rate
        if fmt != "pcm":
            out["bit_rate"] = 64000 if (fmt == "mp3" and inp.sample_rate == 8000) else inp.bit_rate
        vs = {"speed": inp.speed, "volume": inp.volume, "pitch": inp.pitch}
        if inp.instructions:
            vs["instructions"] = inp.instructions
        body = {
            "text": inp.text,
            "model_id": MODEL_ID,
            "language_code": inp.language_code,
            "output_format": out,
            "voice_settings": vs,
            "enable_subtitle": inp.include_timestamps,
            "text_normalization": inp.text_normalization,
            "enable_markdown_filter": inp.enable_markdown_filter,
        }
        if inp.silence_duration:
            body["silence_duration"] = inp.silence_duration
        return body

    @staticmethod
    def _error_text(raw: bytes, status: int) -> str:
        try:
            err = json.loads(raw.decode("utf-8", "replace").strip().splitlines()[0]).get("error") or {}
            return "BytePlus Voice error %d %s: %s (param=%s, request_id=%s)" % (
                status, err.get("code"), err.get("message"), err.get("param"), err.get("request_id"))
        except Exception:
            return "BytePlus Voice error %d: %s" % (status, raw[:500].decode("utf-8", "replace"))

    @function(annotations={"title": "Generate speech", "readOnlyHint": False, "destructiveHint": False,
                           "idempotentHint": False, "openWorldHint": True})
    async def run(self, input_data: AppInput) -> AppOutput:
        """Turn text (with optional inline audio tags) into speech with a Seed TTS 3.0 voice."""
        chars = billable_characters(input_data.text)
        body = self._build_body(input_data)
        path = "/api/v3/text-to-speech/%s/streaming" % quote(input_data.voice, safe="")
        rid = str(uuid.uuid4())
        self.logger.info("request %s voice=%s lang=%s format=%s chars=%d", rid, input_data.voice,
                         input_data.language_code, input_data.output_format, chars)

        audio = bytearray()
        words: list = []
        segments: list = []
        final = False
        async with self.client.stream("POST", path, json=body, headers={"X-Request-Id": rid}) as resp:
            if resp.status_code != 200:
                raise RuntimeError(self._error_text(await resp.aread(), resp.status_code))
            buf = ""
            async for chunk in resp.aiter_text():
                buf += chunk
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    final = self._handle(line, audio, words, segments) or final
            if buf.strip():
                final = self._handle(buf, audio, words, segments) or final

        if not audio:
            raise RuntimeError("BytePlus Voice returned no audio (final=%s)" % final)
        if not final:
            self.logger.warning("stream ended without a final event; %d bytes received", len(audio))

        if input_data.output_format == "wav":
            bio = io.BytesIO()
            with wave.open(bio, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(input_data.sample_rate)
                w.writeframes(bytes(audio))
            data, ext = bio.getvalue(), ".wav"
            seconds = len(audio) / 2.0 / input_data.sample_rate
        else:
            data = bytes(audio)
            ext = ".mp3" if input_data.output_format == "mp3" else ".ogg"
            seconds = max((wd.get("endTime") or 0) for wd in words) if words else 0.0

        out_path = tempfile.mktemp(suffix=ext)
        with open(out_path, "wb") as f:
            f.write(data)
        if ext != ".wav":
            seconds = self._probe_seconds(out_path) or seconds
        ts = None
        if input_data.include_timestamps and segments:
            ts_path = tempfile.mktemp(suffix=".json")
            with open(ts_path, "w") as f:
                json.dump({"segments": segments}, f, ensure_ascii=False)
            ts = File(path=ts_path)

        sr = 48000 if input_data.output_format == "ogg_opus" else input_data.sample_rate
        self.logger.info("usage: characters=%d text_len=%d bytes=%d seconds=%.2f", chars, len(input_data.text), len(data), seconds)
        meta = OutputMeta(
            inputs=[TextMeta(tokens=chars, extra={"unit": "characters", "characters": chars, "model": MODEL_ID})],
            outputs=[AudioMeta(seconds=seconds, sample_rate=sr, extra={"characters": chars, "format": input_data.output_format})],
        )
        return AppOutput(audio=File(path=out_path), timestamps=ts, characters=chars, output_meta=meta)

    def _probe_seconds(self, path: str) -> float:
        try:
            r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                               capture_output=True, text=True, timeout=30)
            return float(r.stdout.strip())
        except Exception as e:
            self.logger.warning("ffprobe failed: %s", e)
            return 0.0

    def _handle(self, line: str, audio: bytearray, words: list, segments: list) -> bool:
        line = line.strip()
        if not line:
            return False
        ev = json.loads(line)
        kind = ev.get("event")
        if kind == "audio":
            audio.extend(base64.b64decode(ev.get("audio") or ""))
        elif kind == "alignment":
            segments.append({"text": ev.get("text"), "words": ev.get("words") or []})
            words.extend(ev.get("words") or [])
        elif kind == "error":
            err = ev.get("error") or {}
            raise RuntimeError("BytePlus Voice error %s: %s (request_id=%s)" % (err.get("code"), err.get("message"), err.get("request_id")))
        elif kind == "final":
            return True
        return False
