import logging
import tempfile
from enum import Enum
from typing import List, Optional

import numpy as np
import torch
from pydantic import Field

from inferencesh import BaseApp, BaseAppInput, BaseAppOutput, BaseAppSetup, File, OutputMeta, AudioMeta

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# AudioSeal works on 16 kHz mono and carries a 16-bit message.
MODEL_RATE = 16000
NBITS = 16
# Seconds of 16 kHz audio given to the model at once, to bound memory on long files.
CHUNK_SECONDS = 60


class ModeEnum(str, Enum):
    embed = "embed"
    detect = "detect"


class FormatEnum(str, Enum):
    wav = "wav"
    flac = "flac"
    mp3 = "mp3"


class AppSetup(BaseAppSetup):
    """AudioSeal loads its generator and detector once; there is nothing to choose."""


class DetectionResult(BaseAppOutput):
    detected: bool = Field(description="Whether a watermark was detected")
    confidence: float = Field(description="Share of the audio the detector marks as watermarked (0-1)")
    message_bits: List[int] = Field(description="The 16 message bits read back (random when nothing is watermarked)")
    message: int = Field(description="The message bits as a number (0-65535)")


class AppInput(BaseAppInput):
    """Embed an inaudible AudioSeal watermark into audio, or detect one."""
    file: File = Field(description="Input audio file (wav, mp3, flac, ogg, m4a; a video file's audio track also works)")
    mode: ModeEnum = Field(default=ModeEnum.embed, description="'embed' to add a watermark, 'detect' to check for one")
    message: Optional[int] = Field(
        None, ge=0, le=2**NBITS - 1,
        description="16-bit message to embed, as a number 0-65535. Detect returns it in detection.message. Random when not given.",
    )
    strength: float = Field(
        default=1.0, ge=0.1, le=2.0,
        description="Watermark strength. Higher is more robust and more audible. Default 1.0",
    )
    output_format: FormatEnum = Field(default=FormatEnum.wav, description="Format of the watermarked file (embed mode)")


class AppOutput(BaseAppOutput):
    output_file: Optional[File] = Field(None, description="Watermarked audio (embed mode)")
    detection: Optional[DetectionResult] = Field(None, description="Detection result (detect mode)")
    mode: str = Field(description="Operation mode that was performed")
    message: Optional[int] = Field(None, description="The message embedded (embed mode)")


def _decode(path: str, rate: Optional[int] = None, layout: Optional[str] = None):
    """The file's first audio stream as float32 [channels, samples] and its sample rate.
    With rate and layout, resampled to them."""
    import av

    with av.open(path) as container:
        if not container.streams.audio:
            raise ValueError("file has no audio stream")
        stream = container.streams.audio[0]
        out_rate = rate or stream.rate
        # The standard layout for the channel count: a wav without a channel mask
        # decodes as "2 channels", which encoders such as libmp3lame refuse.
        out_layout = layout or {1: "mono", 2: "stereo"}.get(stream.channels, stream.layout.name)
        resampler = av.AudioResampler(format="fltp", layout=out_layout, rate=out_rate)
        chunks = []
        for frame in container.decode(stream):
            for f in resampler.resample(frame):
                chunks.append(f.to_ndarray())
        for f in resampler.resample(None):
            chunks.append(f.to_ndarray())
    if not chunks:
        raise ValueError("audio stream has no decodable samples")
    return np.concatenate(chunks, axis=1).astype(np.float32), out_rate, out_layout


def _encode(samples: np.ndarray, rate: int, layout: str, fmt: FormatEnum) -> str:
    """Write float32 [channels, samples] to a new file of fmt."""
    import av

    codec = {FormatEnum.wav: "pcm_s16le", FormatEnum.flac: "flac", FormatEnum.mp3: "libmp3lame"}[fmt]
    path = tempfile.NamedTemporaryFile(suffix=f".{fmt.value}", delete=False).name
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    with av.open(path, mode="w") as container:
        stream = container.add_stream(codec, rate=rate, layout=layout)
        if fmt == FormatEnum.mp3:
            # libmp3lame does not open on PyAV's default sample format for it
            stream.format = "s16p"
            stream.bit_rate = 320_000
        step = 4096
        for start in range(0, pcm.shape[1], step):
            block = np.ascontiguousarray(pcm[:, start:start + step])
            frame = av.AudioFrame.from_ndarray(block, format="s16p", layout=layout)
            frame.sample_rate = rate
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return path


class App(BaseApp):

    async def setup(self, setup_data: AppSetup, metadata):
        from audioseal import AudioSeal

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Loading AudioSeal on {self.device}")
        self.generator = AudioSeal.load_generator("audioseal_wm_16bits").to(self.device).eval()
        self.detector = AudioSeal.load_detector("audioseal_detector_16bits").to(self.device).eval()

    def _chunks(self, mono16k: np.ndarray):
        step = CHUNK_SECONDS * MODEL_RATE
        for start in range(0, mono16k.shape[-1], step):
            yield torch.from_numpy(mono16k[..., start:start + step]).reshape(1, 1, -1).to(self.device)

    async def run(self, input_data: AppInput, metadata) -> AppOutput:
        if not input_data.file.exists():
            raise RuntimeError(f"Input file does not exist at path: {input_data.file.path}")
        if input_data.mode == ModeEnum.embed:
            return self._embed(input_data)
        return self._detect(input_data)

    def _embed(self, input_data: AppInput) -> AppOutput:
        path = input_data.file.path
        original, rate, layout = _decode(path)
        mono16k, _, _ = _decode(path, rate=MODEL_RATE, layout="mono")
        seconds = original.shape[1] / rate
        logger.info(f"Embedding into {seconds:.2f}s, {rate} Hz, {layout}")

        message = input_data.message
        if message is None:
            message = int(torch.randint(0, 2**NBITS, (1,)).item())
        bits = [(message >> (NBITS - 1 - i)) & 1 for i in range(NBITS)]
        msg = torch.tensor([bits], dtype=torch.long, device=self.device)

        # The watermark is made at 16 kHz mono, then brought to the file's rate and
        # added to every channel, so the rest of the original signal stays as it was.
        parts = []
        with torch.no_grad():
            for chunk in self._chunks(mono16k):
                parts.append(self.generator.get_watermark(chunk, message=msg)[0, 0].cpu())
        wm = torch.cat(parts).reshape(1, 1, -1)
        if rate != MODEL_RATE:
            wm = torch.nn.functional.interpolate(wm, size=original.shape[1], mode="linear", align_corners=False)
        wm = wm[0, 0, :original.shape[1]].numpy()
        if wm.shape[0] < original.shape[1]:
            wm = np.pad(wm, (0, original.shape[1] - wm.shape[0]))
        watermarked = original + input_data.strength * wm[None, :]

        out = _encode(watermarked, rate, layout, input_data.output_format)
        meta = AudioMeta(seconds=seconds, sample_rate=rate)
        return AppOutput(
            output_file=File(path=out),
            mode="embed",
            message=message,
            output_meta=OutputMeta(inputs=[meta], outputs=[AudioMeta(seconds=seconds, sample_rate=rate, extra={"mode": "embed"})]),
        )

    def _detect(self, input_data: AppInput) -> AppOutput:
        mono16k, _, _ = _decode(input_data.file.path, rate=MODEL_RATE, layout="mono")
        seconds = mono16k.shape[1] / MODEL_RATE
        logger.info(f"Detecting in {seconds:.2f}s")

        # AudioSealDetector.forward per chunk, pooled over the whole file: the share of
        # frames detected as watermarked, and the message logits averaged over all frames
        # (decode_message averages one chunk's frames the same way).
        marked, total, msg_sum = 0, 0, torch.zeros(NBITS)
        with torch.no_grad():
            for chunk in self._chunks(mono16k):
                if self.detector.normalizer is not None:
                    chunk = self.detector.normalizer.loudness_normalization(chunk)
                out = self.detector.detector(chunk)  # 1 x (2 + nbits) x frames
                watermarked = torch.softmax(out[:, :2, :], dim=1)[0, 1]
                marked += int((watermarked > 0.5).sum().item())
                total += out.shape[-1]
                msg_sum += out[0, 2:, :].sum(dim=-1).cpu()
        confidence = marked / total if total else 0.0
        probs = torch.sigmoid(msg_sum / max(total, 1))
        bits = [int(b) for b in (probs > 0.5).int().tolist()]
        message = int("".join(map(str, bits)), 2)

        return AppOutput(
            detection=DetectionResult(
                detected=confidence > 0.5,
                confidence=confidence,
                message_bits=bits,
                message=message,
            ),
            mode="detect",
            output_meta=OutputMeta(inputs=[AudioMeta(seconds=seconds, sample_rate=MODEL_RATE, extra={"mode": "detect"})]),
        )
