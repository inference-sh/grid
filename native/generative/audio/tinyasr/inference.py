"""TinyASR: Telegram's on-device speech recognition (INT4 Zipformer, 75 languages) on CPU.

Wraps the official Rust library (https://github.com/dkaraush/tinyasr, Apache-2.0) through its C API.
libtinyasr.bin (the shared library) is built from the pinned upstream commit by build_lib.sh and ships with the app.
Language packs (~30-38 MiB each) are downloaded from huggingface.co/TelegramMessenger/TinyASR on first
use of a language and cached; tinylid (language ID, ~4 MiB) and Silero VAD are fetched in setup().
"""
import ctypes
import gzip
import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import urllib.request
from collections import OrderedDict
from typing import List, Literal, Optional

import numpy as np
from inferencesh import AudioMeta, BaseApp, BaseAppInput, BaseAppOutput, File, OutputMeta, function
from pydantic import BaseModel, Field

HERE = os.path.dirname(os.path.abspath(__file__))
HF_BASE = "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/"
MODELS_JSON_URL = HF_BASE + "models.json"
SAMPLE_RATE = 16000
MAX_LOADED_PACKS = 3  # ~120 MiB RAM each
HELPERS = {"tinylid", "tinypar", "silero-vad"}

# Every code of models.json (version 10), default variant of each language first.
Language = Literal[
    "en", "ru", "uk", "es", "it", "pt", "fr", "de", "pl", "cs", "sk",
    "nl", "sv", "no-Bokmål", "no-Nynorsk", "da", "is", "af", "ro", "sq", "hu", "fi", "et", "el",
    "bg", "sr", "sr-Latn", "hr", "bs", "sl", "mk", "be", "lt", "lv",
    "hi", "hi-Deva", "mr", "mr-Deva", "ur", "bn", "gu", "pa", "si", "or", "as", "ta", "te", "kn", "ml",
    "zh-Hans", "zh-Hant", "ja", "ja-Hira", "ja-Kana", "yue", "ko",
    "ar", "ar-EG", "ar-Levantine", "ar-Gulf", "ar-IQ", "ar-MA", "ar-DZ", "ar-TN", "ar-LY", "ar-SD", "ar-YE", "ar-MR",
    "fa", "am", "ku-Kurmanji", "ku-Sorani", "he", "id", "ms", "vi", "th", "lo", "my", "km", "tr", "az",
    "uz-Latn", "uz-Latin-Russian", "uz-Cyrl", "kk", "ky", "tg", "tk", "mn", "tt", "ba", "ka", "hy",
]


def model_cache_dir(name):
    """A cache next to the Hugging Face cache (HF_HOME), which every process of the app shares."""
    hf_home = os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    return os.path.join(os.path.dirname(hf_home.rstrip("/")), name)


def norm(code):
    return code.replace("_", "-").lower()


def base_of(code):
    return norm(code).split("-")[0]


# ---------------------------------------------------------------- I/O models

class AudioInput(BaseAppInput):
    audio: File = Field(description="Speech audio file (any format ffmpeg reads: wav, mp3, flac, ogg, m4a, webm, video files)")


class TranscribeInput(AudioInput):
    language: Optional[Language] = Field(
        default=None,
        description="Language code to recognize in. Leave empty to detect it with tinylid first. "
                    "Pick a variant (e.g. 'uz-Cyrl', 'ar-EG', 'zh-Hant') when the script or dialect matters.",
    )
    beam: int = Field(default=4, ge=1, le=8, description="Beam width of the full-context pass (1 = greedy, fastest)")


class Word(BaseModel):
    text: str = Field(description="The word, with its punctuation")
    start: float = Field(description="Start time in seconds")
    end: float = Field(description="End time in seconds")


class Segment(BaseModel):
    text: str = Field(description="Sentence text")
    start: float = Field(description="Start time in seconds")
    end: float = Field(description="End time in seconds")
    words: List[Word] = Field(default_factory=list, description="Words of the sentence with timestamps")


class TranscribeOutput(BaseAppOutput):
    text: str = Field(description="Transcript, punctuated and capitalized")
    language: str = Field(description="Language code the audio was recognized in")
    language_detected: bool = Field(description="True when the language was detected with tinylid, not given")
    language_probability: Optional[float] = Field(default=None, description="tinylid's probability for the detected language")
    segments: List[Segment] = Field(default_factory=list, description="Sentences with word-level timestamps")
    duration: float = Field(description="Audio duration in seconds")


class DetectLanguageOutput(BaseAppOutput):
    language: Optional[str] = Field(default=None, description="Detected language code (as the transcribe function takes it); empty when no speech was heard")
    probability: Optional[float] = Field(default=None, description="tinylid's probability for the detected language, 0-1")
    speech_detected: bool = Field(description="Whether Silero VAD found speech in the audio")
    duration: float = Field(description="Audio duration in seconds")


# ---------------------------------------------------------------- library binding

def _bind(lib):
    c = ctypes
    P = c.c_void_p
    sig = {
        "tinyasr_version": (c.c_uint32, []),
        "tinyasr_load_file": (P, [c.c_char_p, c.c_char_p, c.c_char_p, c.c_size_t]),
        "tinyasr_free": (None, [P]),
        "tinyasr_set_threads": (None, [P, c.c_uint32]),
        "tinyasr_lang_count": (c.c_uint32, [P]),
        "tinyasr_lang": (c.c_char_p, [P, c.c_uint32]),
        "tinyasr_file_new": (P, [P, c.c_char_p, c.c_uint32, c.c_char_p, c.c_size_t]),
        "tinyasr_file_push": (None, [P, c.POINTER(c.c_float), c.c_size_t]),
        "tinyasr_file_finish": (None, [P]),
        "tinyasr_file_next": (c.c_char_p, [P]),
        "tinyasr_file_lang": (c.c_char_p, [P]),
        "tinyasr_file_free": (None, [P]),
        "tinylid_load": (P, [c.c_char_p, c.c_size_t]),
        "tinylid_set_vad": (c.c_int32, [P, c.c_char_p, c.c_size_t]),
        "tinylid_set_threads": (None, [P, c.c_uint32]),
        "tinylid_speech": (c.c_int64, [P, c.POINTER(c.c_float), c.c_size_t, c.POINTER(c.c_float)]),
        "tinylid_detect": (c.c_int32, [P, c.POINTER(c.c_float), c.c_size_t, c.c_char_p, c.c_char_p, c.c_size_t,
                                       c.POINTER(c.c_float)]),
    }
    for name, (res, args) in sig.items():
        fn = getattr(lib, name)
        fn.restype = res
        fn.argtypes = args
    return lib


def resolve(entries, lib_version):
    """INTEGRATION.md's version rule: per code, the highest version <= the library's."""
    best = {}
    for e in entries:
        if e["version"] > lib_version:
            continue
        for code in e["languages"]:
            k = norm(code)
            if k not in best or e["version"] > best[k]["version"]:
                best[k] = e
    return best


def load_audio(path):
    """Decode any audio/video to mono 16 kHz float32 in [-1, 1] with ffmpeg."""
    proc = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"],
        capture_output=True,
    )
    if proc.returncode != 0:
        raise ValueError("Could not decode the audio: " + proc.stderr.decode(errors="replace").strip()[-500:])
    pcm = np.frombuffer(proc.stdout, dtype=np.float32)
    if pcm.size == 0:
        raise ValueError("The file has no audio.")
    return np.ascontiguousarray(np.clip(pcm, -1.0, 1.0))


def fptr(arr):
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def words_to_segments(words):
    """Join words (space unless join=true) and split into sentences at . ! ? 。 ？ ！ endings."""
    segments, cur, text = [], [], ""
    enders = (".", "!", "?", "。", "？", "！", "…")
    for w in words:
        t = w.get("text", "")
        if t.strip() == "":  # paragraph breaks
            continue
        sep = "" if (w.get("join") or not text) else " "
        text += sep + t
        cur.append(Word(text=t, start=round(float(w.get("start", 0)), 3), end=round(float(w.get("end", 0)), 3)))
        if t.rstrip().endswith(enders):
            segments.append(Segment(text=text.strip(), start=cur[0].start, end=cur[-1].end, words=cur))
            cur, text = [], ""
    if cur:
        segments.append(Segment(text=text.strip(), start=cur[0].start, end=cur[-1].end, words=cur))
    return segments


def join_words(words):
    out = ""
    for w in words:
        t = w.get("text", "")
        out += ("" if (w.get("join") or not out) else " ") + t
    return out.strip()


# ---------------------------------------------------------------- app

class App(BaseApp):
    async def setup(self, metadata):
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        self.cache = model_cache_dir("tinyasr")
        os.makedirs(self.cache, exist_ok=True)
        self.lock = threading.Lock()
        self.threads = max(1, min(4, os.cpu_count() or 1))

        self.lib = _bind(ctypes.CDLL(os.path.join(HERE, "libtinyasr.bin")))
        self.version = int(self.lib.tinyasr_version())

        entries = None
        try:
            with urllib.request.urlopen(MODELS_JSON_URL, timeout=30) as r:
                entries = json.loads(r.read())
        except Exception as e:  # fall back to the copy bundled with the app
            self.logger.warning("models.json fetch failed (%s); using the bundled copy", e)
        if entries is None:
            with open(os.path.join(HERE, "models.json")) as f:
                entries = json.load(f)
        self.best = resolve(entries, self.version)
        # user-facing code (as models.json writes it) per normalized code
        self.codes = {}
        for e in entries:
            for code in e["languages"]:
                if code not in HELPERS:
                    self.codes.setdefault(norm(code), code)
        # one candidate per base language (the default variant) for tinylid
        bases = OrderedDict()
        for k, code in self.codes.items():
            bases.setdefault(base_of(code) if base_of(code) != "ku" else "ku", code if base_of(code) != "ku" else "ku")
        self.lid_candidates = ",".join(bases.values()).encode()

        self.vad_path = self._fetch("silero-vad")
        lid_path = self._fetch("tinylid")
        with open(lid_path, "rb") as f:
            lid_bytes = f.read()
        with open(self.vad_path, "rb") as f:
            vad_bytes = f.read()
        self.lid = self.lib.tinylid_load(lid_bytes, len(lid_bytes))
        if not self.lid:
            raise RuntimeError("tinylid failed to load")
        if self.lib.tinylid_set_vad(self.lid, vad_bytes, len(vad_bytes)) != 0:
            raise RuntimeError("tinylid_set_vad failed")
        self.lib.tinylid_set_threads(self.lid, self.threads)
        self.packs = OrderedDict()  # model url -> tinyasr_models*
        self.logger.info("tinyasr library version %d, %d languages, %d threads", self.version, len(self.codes), self.threads)

    # ---- model files

    def _fetch(self, code):
        """Path of the unpacked model file for a code, downloading and unpacking it on first use."""
        entry = self.best.get(norm(code))
        if entry is None:
            raise ValueError("No TinyASR model for language '%s'." % code)
        url = entry["model"]
        name = "v%d-%s" % (entry["version"], os.path.basename(url)[:-3] if url.endswith(".gz") else os.path.basename(url))
        path = os.path.join(self.cache, name)
        if os.path.exists(path):
            return path
        self.logger.info("downloading %s", url)
        fd, tmp = tempfile.mkstemp(dir=self.cache, prefix=".dl-")
        try:
            with urllib.request.urlopen(url, timeout=300) as r, os.fdopen(fd, "wb") as out:
                src = gzip.GzipFile(fileobj=r) if url.endswith(".gz") else r
                shutil.copyfileobj(src, out, 1 << 20)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        self.logger.info("cached %s (%.1f MiB)", path, os.path.getsize(path) / 1048576)
        return path

    def _pack(self, code):
        url = self.best[norm(code)]["model"]
        with self.lock:
            if url in self.packs:
                self.packs.move_to_end(url)
                return self.packs[url]
            path = self._fetch(code)
            err = ctypes.create_string_buffer(512)
            m = self.lib.tinyasr_load_file(path.encode(), self.vad_path.encode(), err, len(err))
            if not m:
                os.remove(path)  # INTEGRATION.md: a file that fails to load is fetched again
                raise RuntimeError("tinyasr_load failed: " + err.value.decode(errors="replace"))
            self.lib.tinyasr_set_threads(m, self.threads)
            self.packs[url] = m
            while len(self.packs) > MAX_LOADED_PACKS:
                _, old = self.packs.popitem(last=False)
                self.lib.tinyasr_free(old)
            return m

    # ---- steps

    def _detect(self, pcm):
        speech = np.empty_like(pcm)
        n_speech = self.lib.tinylid_speech(self.lid, fptr(pcm), pcm.size, fptr(speech))
        out = ctypes.create_string_buffer(32)
        p = ctypes.c_float(0.0)
        rc = self.lib.tinylid_detect(self.lid, fptr(pcm), pcm.size, self.lid_candidates, out, len(out), ctypes.byref(p))
        if rc != 1:
            return None, None, False
        code = out.value.decode()
        code = self.codes.get(norm(code), code)
        self.logger.info("tinylid: %s p=%.3f (speech %.2f s)", code, p.value, max(n_speech, 0) / SAMPLE_RATE)
        return code, round(float(p.value), 4), True

    def _transcribe(self, pcm, code, beam):
        m = self._pack(code)
        err = ctypes.create_string_buffer(512)
        f = self.lib.tinyasr_file_new(m, code.encode(), beam, err, len(err))
        if not f:
            raise RuntimeError("tinyasr_file_new failed: " + err.value.decode(errors="replace"))
        words = []
        try:
            def drain():
                while True:
                    s = self.lib.tinyasr_file_next(f)
                    if not s:
                        break
                    words.extend(json.loads(s.decode()))
            step = SAMPLE_RATE * 10
            for i in range(0, pcm.size, step):
                chunk = np.ascontiguousarray(pcm[i:i + step])
                self.lib.tinyasr_file_push(f, fptr(chunk), chunk.size)
                drain()
            self.lib.tinyasr_file_finish(f)
            drain()
            used = (self.lib.tinyasr_file_lang(f) or code.encode()).decode()
        finally:
            self.lib.tinyasr_file_free(f)
        return words, used

    # ---- functions

    @function(annotations={"title": "Transcribe", "readOnlyHint": True, "destructiveHint": False,
                           "idempotentHint": True, "openWorldHint": False})
    async def transcribe(self, input_data: TranscribeInput) -> TranscribeOutput:
        """Transcribe speech to punctuated text with word timestamps; detects the language first when none is given."""
        pcm = load_audio(input_data.audio.path)
        duration = round(pcm.size / SAMPLE_RATE, 3)
        detected, prob = False, None
        code = input_data.language
        if code is None:
            code, prob, speech = self._detect(pcm)
            detected = True
            if code is None:
                self.logger.info("no speech heard; usage: audio_seconds=%.3f", duration)
                return TranscribeOutput(text="", language="", language_detected=True, language_probability=None,
                                        segments=[], duration=duration,
                                        output_meta=OutputMeta(inputs=[AudioMeta(seconds=duration, sample_rate=SAMPLE_RATE)], outputs=[]))
        words, used = self._transcribe(pcm, code, input_data.beam)
        text = join_words([w for w in words if w.get("text", "").strip() or w.get("text") == "\n\n"])
        segments = words_to_segments(words)
        self.logger.info("usage: audio_seconds=%.3f language=%s words=%d chars=%d", duration, code, len(words), len(text))
        return TranscribeOutput(
            text=text, language=self.codes.get(norm(used), code), language_detected=detected,
            language_probability=prob, segments=segments, duration=duration,
            output_meta=OutputMeta(inputs=[AudioMeta(seconds=duration, sample_rate=SAMPLE_RATE)], outputs=[]),
        )

    @function(annotations={"title": "Detect language", "readOnlyHint": True, "destructiveHint": False,
                           "idempotentHint": True, "openWorldHint": False})
    async def detect_language(self, input_data: AudioInput) -> DetectLanguageOutput:
        """Identify the spoken language with tinylid (hears only the speech Silero VAD finds, first 30 s)."""
        pcm = load_audio(input_data.audio.path)
        duration = round(pcm.size / SAMPLE_RATE, 3)
        code, prob, speech = self._detect(pcm)
        self.logger.info("usage: audio_seconds=%.3f language=%s", duration, code)
        return DetectLanguageOutput(
            language=code, probability=prob, speech_detected=speech, duration=duration,
            output_meta=OutputMeta(inputs=[AudioMeta(seconds=duration, sample_rate=SAMPLE_RATE)], outputs=[]),
        )

    async def unload(self):
        for m in self.packs.values():
            self.lib.tinyasr_free(m)
        self.packs.clear()
