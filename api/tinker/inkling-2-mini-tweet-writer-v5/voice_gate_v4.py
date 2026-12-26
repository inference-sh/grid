#!/usr/bin/env python3
"""v4 Anti-Copywriter, Anti-Antithesis, Grounded Human-Speech Gate.

Upgrades voice_gate_v3 based on real human feedback ("The #1 reason... still doesn't sound human"):
  1. Adds explicit AI-copywriter / LinkedIn-bro template bans:
     - "The #1 reason ..." / "The biggest reason ..."
     - Rhetorical SaaS ad-copy opener "What if you could / What if you gave ..."
     - Listicle intros ("Here's how teams...", "Here's why...", "Here is the 4-step...")
     - "all have one thing in common:" / "The takeaway:" / "Think about that."
  2. Stops penalizing natural human casualness:
     - Allows casual lowercase X posts (like real @jacob_posel / @karpathy / @levelsio tweets!)
     - Lowers min length from 55 -> 35 chars so sharp human 1-liners pass!
  3. Retains ALL v3 hard guards: full 'not X, it's Y' antithesis family, word-salad chains,
     acronym typos ('lores', 'agnets', 'kernal'), invented numbers/multipliers/durations/URLs/models/@handles,
     em-dashes, hashtags (fixing #1), placeholders, and dangling colons.
"""
from __future__ import annotations

import re

from .voice_gate_v3 import (
    ANTITHESIS_PATTERNS,
    BANNED_SLOP_PATTERNS,
    factual_grounding_violations,
    has_antithesis,
)

COPYWRITER_PATTERNS: list[tuple[str, str]] = [
    ("num1_reason", r"(?:^|\n)\s*the\s+#?1\s+(?:reason|mistake|thing|way)\b"),
    ("heres_how_why", r"(?:^|\n)\s*here(?:'s|’s| is)\s+(?:how|why|what|the\s+\d+[- ]step)\b"),
    ("what_if_pitch", r"(?:^|\n)\s*what\s+if\s+you\s+(?:could|gave|had|stopped|built)\b"),
    ("one_thing_in_common", r"\ball\s+have\s+one\s+thing\s+in\s+common\b"),
    ("takeaway_label", r"(?:^|\n)\s*(?:the\s+)?takeaway(?:\s+changed|\s*:|\s+is)\b"),
    ("let_that_sink", r"\b(?:let\s+that\s+sink\s+in|read\s+that\s+again|think\s+about\s+that)\b"),
    ("the_secret_is", r"(?:^|\n)\s*the\s+(?:secret|truth|reality)\s+(?:is|isn't|wasn't)\b"),
]


def coherence_violations_v4(draft: str, prompt_text: str = "") -> list[str]:
    viols: list[str] = []
    t = draft.strip()
    low = t.lower()

    if len(re.findall(r"\bis the\b", low)) >= 3:
        viols.append("coherence:is_the_chain")
    if len(re.findall(r"\bare the\b", low)) >= 3:
        viols.append("coherence:are_the_chain")

    toks = re.findall(r"[a-z0-9']+", low)
    if len(toks) >= 12:
        trigrams: dict[tuple[str, str, str], int] = {}
        for i in range(len(toks) - 2):
            tg = (toks[i], toks[i + 1], toks[i + 2])
            trigrams[tg] = trigrams.get(tg, 0) + 1
            if trigrams[tg] >= 3:
                viols.append(f"coherence:repeat_3gram:{' '.join(tg)}")
                break

    m_dup = re.search(r"\b([a-z]{3,})\s+\1\b", low)
    if m_dup and m_dup.group(1) not in ("very", "really", "had", "that"):
        viols.append(f"coherence:dup_word:{m_dup.group(1)}")

    if t.endswith(":"):
        viols.append("coherence:dangling_colon")

    # NOTE: Intentionally do NOT ban casual lowercase X posts! Real human tweets use lowercase freely.
    if prompt_text:
        p_low = prompt_text.lower()
        if "lora" in p_low and re.search(r"\blores?\b", low):
            viols.append("coherence:typo_lores")
        if "agent" in p_low and re.search(r"\bagnets?\b", low):
            viols.append("coherence:typo_agnets")
        if "kernel" in p_low and re.search(r"\bkernal\b", low):
            viols.append("coherence:typo_kernal")

    return viols


def copywriter_violations(draft: str) -> list[str]:
    viols: list[str] = []
    for name, pat in COPYWRITER_PATTERNS:
        if re.search(pat, draft, flags=re.I | re.M):
            viols.append(f"copywriter:{name}")
    return viols


def voice_gate_v4(draft: str, prompt_text: str = "") -> tuple[float, list[str]]:
    """Return (score in {0.0, 0.5, 1.0}, violations)."""
    t = draft.strip()
    viols: list[str] = []
    if len(t) < 35:
        viols.append("too_short")
    if len(t) > 700:
        viols.append("too_long")
    if t.startswith('"') and t.endswith('"') and t.count('"') == 2:
        viols.append("wrapped_in_quotes")

    viols.extend(has_antithesis(t))
    viols.extend(copywriter_violations(t))
    for name, pat in BANNED_SLOP_PATTERNS:
        if re.search(pat, t, flags=re.I):
            viols.append(f"slop:{name}")
    viols.extend(coherence_violations_v4(t, prompt_text))
    viols.extend(factual_grounding_violations(prompt_text, t))

    if len(t) > 360 and "\n" not in t:
        viols.append("wall_of_text")

    if not viols:
        return 1.0, []
    hard = any(
        v.startswith(("antithesis:", "copywriter:", "slop:", "coherence:", "invented_"))
        or v in ("too_short", "wrapped_in_quotes")
        for v in viols
    )
    return (0.0 if hard else 0.5), viols


def _run_self_tests() -> None:
    # Must catch the exact v3_07 tweet Jacob flagged + v3 copywriter openers!
    bad = [
        (
            "The #1 reason multi-agent demos fail in production is that you built 12 specialized agents before you built a deterministic verifier.\n\n"
            "A single agent + clear unit tests, screenshots, or real outcomes beats a swarm of agents with no way to check its work.",
            "multi-agent demos fail because people build 12 agents before one basic test",
        ),
        (
            "What if you could get scoped permissions, injected secrets, and customer-owned cloud storage on day 1?",
            "give agents scoped permissions on day 1",
        ),
        (
            "Here's how teams are keeping their internal docs accurate so their AI agents actually stay useful:\n1. capture\n2. git",
            "how teams keep docs accurate for agents",
        ),
        (
            "The highest-bookmark launch posts all have one thing in common: real numbers.",
            "best launch posts show real numbers",
        ),
    ]
    for txt, pr in bad:
        sc, v = voice_gate_v4(txt, pr)
        assert sc == 0.0, f"FAILED to catch copywriter tweet: {txt!r} -> {sc}, {v}"

    # Must ALLOW natural human casual lowercase and punchy 1-liners!
    good = [
        (
            "half the multi-agent demos i see are 12 agents talking to each other with zero tests. one agent that can actually run a check beats all of them",
            "multi-agent demos fail because people build 12 agents before one basic test",
        ),
        (
            "people keep building 12-agent swarms before they even have a test that tells one agent if it messed up",
            "12-agent swarms without a basic test",
        ),
    ]
    for txt, pr in good:
        sc, v = voice_gate_v4(txt, pr)
        assert sc == 1.0, f"FALSE POSITIVE on human tweet: {txt!r} -> {sc}, {v}"
    print("[voice_gate_v4 self-tests OK] 4/4 copywriter caught (incl v3_07), 2/2 human casual passed")


if __name__ == "__main__":
    _run_self_tests()
