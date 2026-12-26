#!/usr/bin/env python3
"""v5 Deep Human-Speech Gate: catches subtle Opus & v4 AI-copywriter crutches while preserving authentic human X voice.

Upgrades voice_gate_v4 with every subtle AI tell uncovered in Arena v4 inspection:
  1. Rhetorical self-Q&A crutch: "Why? Because..."
  2. Tutorial/listicle colon openers: "...here's how to do it:", "Fix:", "Result:", "Verdict:"
  3. Formulaic AI closer cliches: "That's it. That's the...", "is still underrated.", "is a choice, not a",
     "is a config change, not a", "Anything else rots"
  4. Redundant "etc." list padding (2+ "etc" in a single tweet) and "swarm of multi-agents"
  5. Retains all v4/v3 hard guards (antithesis, #1 reason, What if you, em-dashes, hashtags, word-salad,
     typos, invented numbers/multipliers/durations/URLs/models/@handles) while allowing casual lowercase
     and punchy 35-char human tweets.
"""
from __future__ import annotations

import re

from .voice_gate_v3 import BANNED_SLOP_PATTERNS, factual_grounding_violations, has_antithesis
from .voice_gate_v4 import COPYWRITER_PATTERNS, coherence_violations_v4

V5_AI_CRUTCH_PATTERNS: list[tuple[str, str]] = [
    ("why_because_qa", r"(?:^|\n)\s*why\?\s+because\b"),
    ("heres_how_to_do_it", r"\bhere(?:'s|’s| is)\s+how\s+to\s+do\s+it\b"),
    ("label_colon_line", r"(?:^|\n)\s*(?:fix|result|verdict|moral|lesson|tl;?dr)\s*:\s"),
    ("thats_it_closer", r"\bthat(?:'s|’s)\s+it\.\s*that(?:'s|’s)\s+the\b"),
    ("still_underrated_closer", r"\bis\s+still\s+underrated\.?\s*$"),
    ("not_a_closer", r"\bis\s+a\s+[a-z -]{2,24},\s*not\s+a\s+[a-z -]{2,24}\.?\s*$"),
    ("swarm_of_multi_agents", r"\bswarm\s+of\s+multi[- ]agents?\b"),
    ("double_etc", r"\betc\.?\b.*\betc\.?\b"),
]


def v5_crutch_violations(draft: str) -> list[str]:
    viols: list[str] = []
    for name, pat in COPYWRITER_PATTERNS:
        if re.search(pat, draft, flags=re.I | re.M):
            viols.append(f"copywriter:{name}")
    for name, pat in V5_AI_CRUTCH_PATTERNS:
        if re.search(pat, draft, flags=re.I | re.M | re.S):
            viols.append(f"ai_crutch:{name}")
    return viols


def voice_gate_v5(draft: str, prompt_text: str = "") -> tuple[float, list[str]]:
    """Return (score in {0.0, 0.5, 1.0}, violations)."""
    t = draft.strip()
    viols: list[str] = []
    if len(t) < 35:
        viols.append("too_short")
    if len(t) > 650:
        viols.append("too_long")
    if t.startswith('"') and t.endswith('"') and t.count('"') == 2:
        viols.append("wrapped_in_quotes")

    viols.extend(has_antithesis(t))
    viols.extend(v5_crutch_violations(t))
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
        v.startswith(("antithesis:", "copywriter:", "ai_crutch:", "slop:", "coherence:", "invented_"))
        or v in ("too_short", "wrapped_in_quotes")
        for v in viols
    )
    return (0.0 if hard else 0.5), viols


def _run_self_tests() -> None:
    bad = [
        ("Why? Because every workflow dies in a tab. Put marketing, ops, etc. with shared files, etc.", "50 seats only 3 build workflows"),
        ("After shipping a system, here's how to do it:\n1. git\n2. rules", "keep internal docs fresh"),
        ("Fix: put marketing and ops in one harness.", "shared agent harness"),
        ("One agent that can verify its own work > a swarm of multi-agents.", "1 agent with test vs 12-agent swarm"),
        ("Small model + your own data is still underrated.", "3.4B model trained on 45 screenshots"),
        ("That's it. That's the whole playbook.", "technical launch posts"),
        ("Swapping models is a config change, not a migration.", "multi-model orchestration"),
    ]
    for txt, pr in bad:
        sc, v = voice_gate_v5(txt, pr)
        assert sc == 0.0, f"FAILED to catch v5 crutch: {txt!r} -> {sc}, {v}"

    good = [
        ("this is the most insane advice i've ever heard\n\ni can build a 50 question eval from my own real bugs in 10 minutes", "50 example eval in 10 min vs leaderboards"),
        ("half the multi-agent demos i see are 12 agents talking to each other with zero tests. one agent with a real check beats all of them", "12 agents vs 1 agent with a basic test"),
    ]
    for txt, pr in good:
        sc, v = voice_gate_v5(txt, pr)
        assert sc == 1.0, f"FALSE POSITIVE: {txt!r} -> {sc}, {v}"
    print("[voice_gate_v5 self-tests OK] 7/7 subtle AI crutches caught, 2/2 human tweets passed")


if __name__ == "__main__":
    _run_self_tests()
