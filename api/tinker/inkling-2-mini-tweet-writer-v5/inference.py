"""Inkling-2-Mini Tweet Writer v5 on Tinker, filtered by voice_gate_v5.

The checkpoint (poseljacob/Inkling-2-Mini-tweet-v5 on Hugging Face) is a LoRA sampler
checkpoint hosted on Tinker. It is sampled through Tinker's OpenAI-compatible
Chat Completions API with the system prompt it was trained on (WRITER_V5_SYSTEM in
train_writer_v5.py) and effort 0.0, as in the author's eval. Every draft is scored by
voice_gate_v5, vendored from the same Hugging Face repo with its v3/v4 deps
(only change: their cross-imports made relative).
"""
import asyncio
import logging
import os
import time
from typing import List, Optional

import httpx
from inferencesh import BaseApp, BaseAppInput, BaseAppOutput, OutputMeta, TextMeta, function
from pydantic import BaseModel, Field

from .voice_gate_v5 import voice_gate_v5

BASE_URL = "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1"
MODEL = "tinker://480f3ca7-0631-533b-9ae8-adc357c500ed:train:0/sampler_weights/unbiased_writer_v5-rest-final"

WRITER_V5_SYSTEM = (
    "Turn a short rough spark into a tweet that sounds completely like a real person typing on X. "
    "Keep it sharp, direct, and natural \u2014 never like a marketer, AI assistant, or LinkedIn post. "
    "Stay faithful to the actual point and facts in the spark without inventing numbers, models, URLs, or @handles. "
    "Hard rules: no 'not X, it's Y' antithesis, no 'The #1 reason...', 'What if you...', 'Why? Because...', "
    "'Here's how...', 'Fix:', em-dashes, or hashtags. Output only the tweet."
)


class WriteTweetInput(BaseAppInput):
    spark: str = Field(min_length=3, max_length=2000, description="Rough idea or note to turn into a tweet")
    num_candidates: int = Field(default=4, ge=1, le=8, description="Drafts to sample; the best one by voice_gate_v5 is returned")
    temperature: float = Field(default=0.72, ge=0.0, le=1.5, description="Sampling temperature (the author's eval used 0.72)")
    max_tokens: int = Field(default=240, ge=16, le=640, description="Maximum tokens per draft")
    seed: Optional[int] = Field(default=None, description="Optional sampling seed (candidate i uses seed + i)")


class Candidate(BaseModel):
    text: str = Field(description="Draft tweet")
    voice_score: float = Field(description="voice_gate_v5 score: 1.0 clean, 0.5 soft issues, 0.0 hard AI tell")
    violations: List[str] = Field(default_factory=list, description="voice_gate_v5 violations")


class WriteTweetOutput(BaseAppOutput):
    tweet: str = Field(description="Best draft by voice_gate_v5 score")
    voice_score: float = Field(description="voice_gate_v5 score of the returned tweet")
    passed: bool = Field(description="True when the returned tweet scored 1.0 (no violations)")
    violations: List[str] = Field(default_factory=list, description="Violations of the returned tweet")
    candidates: List[Candidate] = Field(default_factory=list, description="Every sampled draft with its gate result")


class CheckVoiceInput(BaseAppInput):
    text: str = Field(min_length=1, max_length=4000, description="Tweet draft to check")
    spark: str = Field(default="", max_length=2000, description="Optional source idea; used to flag invented numbers, URLs, models and @handles")


class CheckVoiceOutput(BaseAppOutput):
    voice_score: float = Field(description="1.0 clean, 0.5 soft issues only, 0.0 hard AI tell")
    passed: bool = Field(description="True when the score is 1.0")
    violations: List[str] = Field(default_factory=list, description="voice_gate_v5 violations")


class App(BaseApp):
    async def setup(self, config):
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)
        logging.getLogger("httpx").setLevel(logging.WARNING)
        key = os.environ.get("TINKER_API_KEY", "")
        self.client = httpx.AsyncClient(
            base_url=BASE_URL,
            headers={"Authorization": "Bearer " + key},
            timeout=httpx.Timeout(120.0, connect=15.0),
        )

    async def _sample(self, spark: str, inp: WriteTweetInput, idx: int) -> dict:
        body = {
            "model": MODEL,
            "messages": [
                {"role": "system", "content": WRITER_V5_SYSTEM},
                {"role": "user", "content": spark},
            ],
            "max_tokens": inp.max_tokens,
            "temperature": inp.temperature,
            "reasoning_effort": 0.0,
        }
        if inp.seed is not None:
            body["seed"] = inp.seed + idx
        for attempt in range(4):
            t0 = time.time()
            r = await self.client.post("/chat/completions", json=body)
            if r.status_code == 429 or r.status_code >= 500:
                wait = float(r.headers.get("retry-after", 2 ** attempt))
                self.logger.info("tinker %s on candidate %d, retry in %.1fs", r.status_code, idx, wait)
                await asyncio.sleep(min(wait, 30))
                continue
            if r.status_code >= 400:
                raise RuntimeError("Tinker error %s: %s" % (r.status_code, r.text[:500]))
            data = r.json()
            self.logger.info("candidate %d in %.1fs usage=%s", idx, time.time() - t0, data.get("usage"))
            return data
        raise RuntimeError("Tinker kept failing (last %s): %s" % (r.status_code, r.text[:500]))

    @function(annotations={"title": "Write tweet", "readOnlyHint": False, "destructiveHint": False,
                           "idempotentHint": False, "openWorldHint": True})
    async def write_tweet(self, input_data: WriteTweetInput) -> WriteTweetOutput:
        """Turn a rough spark into a human-sounding tweet with the Inkling-2-Mini v5 writer, keeping the draft that best passes voice_gate_v5."""
        spark = input_data.spark.strip()
        results = await asyncio.gather(*[self._sample(spark, input_data, i) for i in range(input_data.num_candidates)])
        prompt_tokens = completion_tokens = cached_tokens = 0
        cands: List[Candidate] = []
        for data in results:
            usage = data.get("usage") or {}
            prompt_tokens += int(usage.get("prompt_tokens") or 0)
            completion_tokens += int(usage.get("completion_tokens") or 0)
            cached_tokens += int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
            text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            text = text.strip()
            score, viols = voice_gate_v5(text, spark)
            cands.append(Candidate(text=text, voice_score=score, violations=viols))
        best = max(cands, key=lambda c: (c.voice_score, -len(c.violations), bool(c.text)))
        self.logger.info(
            "usage: input_tokens=%d cached_tokens=%d output_tokens=%d candidates=%d best_score=%.1f scores=%s",
            prompt_tokens, cached_tokens, completion_tokens, len(cands), best.voice_score, [c.voice_score for c in cands],
        )
        return WriteTweetOutput(
            tweet=best.text,
            voice_score=best.voice_score,
            passed=best.voice_score == 1.0,
            violations=best.violations,
            candidates=cands,
            output_meta=OutputMeta(
                inputs=[TextMeta(tokens=prompt_tokens, cached_tokens=cached_tokens)],
                outputs=[TextMeta(tokens=completion_tokens)],
            ),
        )

    @function(annotations={"title": "Check voice", "readOnlyHint": True, "destructiveHint": False,
                           "idempotentHint": True, "openWorldHint": False})
    async def check_voice(self, input_data: CheckVoiceInput) -> CheckVoiceOutput:
        """Score any tweet draft with the deterministic voice_gate_v5 anti-AI-slop filter. No model call."""
        score, viols = voice_gate_v5(input_data.text, input_data.spark)
        self.logger.info("usage: free check score=%.1f violations=%d", score, len(viols))
        return CheckVoiceOutput(voice_score=score, passed=score == 1.0, violations=viols,
                                output_meta=OutputMeta(inputs=[], outputs=[]))

    async def unload(self):
        await self.client.aclose()
