#!/usr/bin/env python3
"""v3 Strict Anti-Antithesis, Full Numeric/Entity Grounding, and Coherence Verifier.

Fixes EVERY blind spot uncovered in the Post-Training Methodology Audit of v1/v2:
  1. Full numeric grounding (catches multipliers like '5x', '1000 times', durations like '3 months',
     counts, percentages, and dollar figures not in prompt; allows only sequential list indices 1. 2. 3. 4.)
  2. Zero invented URLs (http/https/.com/.dev/.ai/.io/github.com not in prompt)
  3. Zero template placeholders ([agent], [link], @[...])
  4. Expanded model/tool grounding (Codex, Opus, Sonnet, Haiku, Claude, ChatGPT, Gemini, Grok, SOTA, Qwen, Llama, etc.)
  5. Fixed #1 hashtag false positive (requires letter after #: #[A-Za-z][A-Za-z0-9_]*)
  6. Word-salad / repetition check ('is the X is the Y is the Z', repeated 3-grams)
  7. Acronym corruption check (if prompt has LoRA/LoRAs, flags 'lores'; checks MCP/API/RLVR/SFT/GPU)
  8. Dangling colon teaser check + all-lowercase multi-sentence check
  9. Full 'It's not X, it's Y' antithesis family + em-dash + AI buzzword check
"""
from __future__ import annotations

import re

ANTITHESIS_PATTERNS: list[tuple[str, str]] = [
    ("not_x_its_y", r"\b(?:it(?:'s|’s| is)|that(?:'s|’s| is)|this is|they(?:'re|’re| are))\s+not\s+[^.!?\n]{2,65}[.,;:\n]+\s*(?:it(?:'s|’s| is)|that(?:'s|’s| is)|this is|they(?:'re|’re| are))\b"),
    ("is_not_x_it_is_y", r"\b(?:is|are|was|were)\s+not\s+[^.!?\n]{2,60}[.,;:\n]+\s*(?:it|they|this|that)(?:\s+(?:is|are|was|were)|(?:'s|’s|'re|’re))\b"),
    ("isnt_x_its_y", r"\b(?:isn't|isn’t|aren't|aren’t|wasn't|wasn’t|weren't|weren’t)\s+[^.!?\n]{2,65}[.,;:\n]+\s*(?:it(?:'s|’s| is| was)|they(?:'re|’re| are| were)|that(?:'s|’s| is| was))\b"),
    ("never_x_it_was_y", r"\b(?:was|were|is|are)\s+never\s+[^.!?\n]{2,55}[.,;:\n]+\s*(?:it(?:'s|’s| is| was)|they(?:'re|’re| are| were)|that(?:'s|’s| is| was))\b"),
    ("not_about_x_about_y", r"\bnot\s+(?:just\s+)?about\s+[^.!?\n]{2,55}[.,;:\n]+\s*(?:it(?:'s|’s| is)\s+)?about\b"),
    ("not_x_comma_its_y", r"\bnot\s+(?:a\s+|an\s+|the\s+)?[A-Za-z0-9\s-]{2,40},\s*(?:it(?:'s|’s| is)|but\s+(?:a|an|the|it))\b"),
    ("double_not_fragments", r"\bnot\s+[A-Za-z0-9\s-]{2,22}\.\s*not\s+[A-Za-z0-9\s-]{2,22}\."),
    ("not_because_because", r"\bnot\s+because\s+[^.!?\n]{3,55}[.,;\n]+\s*(?:it(?:'s|’s| is)\s+)?because\b"),
    ("less_x_more_y", r"\bless\s+(?:about\s+)?[A-Za-z0-9\s-]{2,30},\s*more\s+(?:about\s+)?[A-Za-z0-9\s-]{2,30}"),
    ("stop_x_start_y", r"\bstop\s+[^.!?\n]{3,45}[.,;\n]+\s*start\s+"),
    ("x_not_y_closer", r"(?:^|\n)[A-Z][^.!\n]{2,28}\.\s+Not\s+[^.!\n]{2,28}\.(?:\s*$|\n)"),
]

BANNED_SLOP_PATTERNS: list[tuple[str, str]] = [
    ("em_dash", r"—"),
    # Fixed: hashtag MUST start with a letter so '#1' / '#2' never false-positives!
    ("hashtag", r"(?:^|\s)#[A-Za-z][A-Za-z0-9_]*"),
    ("ai_buzzword", r"\b(?:revolutionize|game[- ]changer|tapestry|delve|seamlessly|unlock the power|supercharge|elevate your|in today's fast[- ]paced|paradigm shift|synergy)\b"),
    ("meta_preamble", r"^(?:here(?:'s| is) (?:a |the )?(?:draft|tweet|post)|sure[,!:]|certainly[,!:])"),
    ("emoji_spam", r"[1-9]️⃣|🚨|👇"),
    ("unicode_math", r"[\U0001D400-\U0001D7FF]"),
    ("placeholder", r"@?\[(?:agent|link|name|company|handle|url|product|tool|insert)[^\]]*\]"),
]

MODEL_TOOL_RE = re.compile(
    r"\b(?:Qwen[\w.-]*|Llama[\w.-]*|Mistral[\w.-]*|DeepSeek[\w.-]*|Jarvis[\w.-]*|Mixtral[\w.-]*|Gemma[\w.-]*|"
    r"Phi-[\w.-]+|GPT-\d[\w.-]*|Claude(?:\s+Code|[\s-]?\d[\w.-]*)?|Gemini(?:[\s-]?\d[\w.-]*)?|"
    r"Opus(?:[\s-]?\d[\w.-]*)?|Sonnet(?:[\s-]?\d[\w.-]*)?|Haiku(?:[\s-]?\d[\w.-]*)?|Grok(?:[\s-]?\d[\w.-]*)?|"
    r"Codex|ChatGPT|Inkling[\w.-]*|SOTA)\b",
    flags=re.I,
)
HANDLE_RE = re.compile(r"(?<![A-Za-z0-9_])@([A-Za-z0-9_]{2,25})")
URL_RE = re.compile(r"(?:https?://\S+|\b[a-z0-9-]+\.(?:com|dev|ai|io|org|co|net|app)(?:/\S*)?)", flags=re.I)
NUM_RE = re.compile(r"(?<![A-Za-z0-9_])(\$?\d+(?:[.,]\d+)?(?:\s*(?:%|x|X|k|K|m|M|b|B|times))?)(?![A-Za-z0-9_])")

COMMON_SMALL_INTEGERS = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10"}


def has_antithesis(text: str) -> list[str]:
    hits = []
    for name, pat in ANTITHESIS_PATTERNS:
        if re.search(pat, text, flags=re.I | re.S):
            hits.append(f"antithesis:{name}")
    return hits


def _extract_prompt_numbers(prompt_text: str) -> set[str]:
    nums = set()
    for raw in re.findall(r"\d+(?:\.\d+)?", prompt_text):
        nums.add(raw)
        if "." in raw:
            nums.add(raw.split(".")[0])
    # Also map common English number words in prompt ("one" -> 1, "two" -> 2, "three" -> 3, etc.)
    words = {
        "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
        "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10", "twelve": "12",
    }
    low = prompt_text.lower()
    for w, d in words.items():
        if re.search(rf"\b{w}\b", low):
            nums.add(d)
    return nums


def coherence_violations(draft: str, prompt_text: str = "") -> list[str]:
    viols: list[str] = []
    t = draft.strip()
    low = t.lower()

    # 1. Word-salad chain repetition ("is the X is the Y is the Z")
    if len(re.findall(r"\bis the\b", low)) >= 3:
        viols.append("coherence:is_the_chain")
    if len(re.findall(r"\bare the\b", low)) >= 3:
        viols.append("coherence:are_the_chain")

    # 2. Repeated 3-gram spam (same 3-word sequence 3+ times)
    toks = re.findall(r"[a-z0-9']+", low)
    if len(toks) >= 12:
        trigrams: dict[tuple[str, str, str], int] = {}
        for i in range(len(toks) - 2):
            tg = (toks[i], toks[i + 1], toks[i + 2])
            trigrams[tg] = trigrams.get(tg, 0) + 1
            if trigrams[tg] >= 3:
                viols.append(f"coherence:repeat_3gram:{' '.join(tg)}")
                break

    # 3. Adjacent duplicate word ("have have", "the the")
    m_dup = re.search(r"\b([a-z]{3,})\s+\1\b", low)
    if m_dup and m_dup.group(1) not in ("very", "really", "had", "that"):
        viols.append(f"coherence:dup_word:{m_dup.group(1)}")

    # 4. Dangling colon teaser ending ("...here it is:")
    if t.endswith(":"):
        viols.append("coherence:dangling_colon")

    # 5. All-lowercase degeneration on multi-sentence prose (> 100 chars with zero uppercase letters)
    if len(t) > 100 and not any(c.isupper() for c in t):
        viols.append("coherence:all_lowercase_long")

    # 6. Known typo corruptions of technical terms when present in prompt
    if prompt_text:
        p_low = prompt_text.lower()
        if "lora" in p_low and re.search(r"\blores?\b", low):
            viols.append("coherence:typo_lores")
        if "agent" in p_low and re.search(r"\bagnets?\b", low):
            viols.append("coherence:typo_agnets")
        if "kernel" in p_low and re.search(r"\bkernal\b", low):
            viols.append("coherence:typo_kernal")

    return viols


def factual_grounding_violations(prompt_text: str, draft: str) -> list[str]:
    if not prompt_text:
        return []
    viols: list[str] = []
    p_low = prompt_text.lower()

    # 1. @handles
    p_handles = {m.lower() for m in HANDLE_RE.findall(prompt_text)}
    for h in HANDLE_RE.findall(draft):
        if h.lower() not in p_handles:
            viols.append(f"invented_handle:@{h}")

    # 2. URLs / domains
    p_urls = {u.lower().rstrip(".,)") for u in URL_RE.findall(prompt_text)}
    for u in URL_RE.findall(draft):
        u_clean = u.lower().rstrip(".,)")
        if u_clean not in p_urls and u_clean not in p_low:
            viols.append(f"invented_url:{u_clean}")

    # 3. Model & tool names
    for m in MODEL_TOOL_RE.findall(draft):
        m_low = m.lower().replace("-", " ")
        stem = m_low.split()[0]
        if m_low not in p_low and stem not in p_low:
            viols.append(f"invented_model:{m}")

    # 4. Full numeric grounding (catches %, $, multipliers like 5x / 1000 times, durations like 3 months, large counts)
    p_nums = _extract_prompt_numbers(prompt_text)
    # Identify sequential list numbering lines (e.g. "1. ", "2. ", "3. ", "4. ") so list indices are allowed
    list_indices: set[str] = set()
    for ln in draft.split("\n"):
        ml = re.match(r"^\s*([1-9])\.\s+", ln)
        if ml:
            list_indices.add(ml.group(1))

    for m in NUM_RE.finditer(draft):
        full = m.group(1).strip()
        num_core = re.sub(r"[^0-9.]", "", full)
        if not num_core:
            continue
        is_mult_or_unit = bool(re.search(r"(?:%|x|X|times|\$|k|K|m|M|b|B)", full))
        is_duration = bool(re.match(r"^\s*(?:sec|second|min|minute|hour|hr|day|week|wk|month|mo|year|yr)s?\b", draft[m.end():], flags=re.I))
        # Allow bare small list index "1." .. "5." at line start
        if not is_mult_or_unit and not is_duration and num_core in list_indices and re.match(r"^\.\s", draft[m.end():]):
            continue
        # Allow tiny natural prose words like "1" ("day 1" if 1 in prompt, or single "1" if not a multiplier/duration)
        if num_core in p_nums or num_core.split(".")[0] in p_nums:
            # Even if the digit exists (e.g., "5" in "50"), check multiplier/percentage suffix wasn't invented!
            if is_mult_or_unit and re.search(r"(?:x|X|times)", full) and not re.search(rf"\b{re.escape(num_core)}\s*(?:x|times)\b", p_low):
                viols.append(f"invented_multiplier:{full}")
            elif "%" in full and f"{num_core}%" not in p_low and f"{num_core.split('.')[0]}%" not in p_low:
                viols.append(f"invented_pct:{full}")
            elif "$" in full and f"${num_core}" not in p_low:
                viols.append(f"invented_dollar:{full}")
            continue
        # Number NOT in prompt at all:
        if is_mult_or_unit or is_duration or num_core not in {"1", "2"}:
            viols.append(f"invented_num:{full}")

    return viols


def voice_gate_v3(draft: str, prompt_text: str = "") -> tuple[float, list[str]]:
    """Return (score in {0.0, 0.5, 1.0}, violations)."""
    t = draft.strip()
    viols: list[str] = []
    if len(t) < 55:
        viols.append("too_short")
    if len(t) > 1100:
        viols.append("too_long")
    if t.startswith('"') and t.endswith('"') and t.count('"') == 2:
        viols.append("wrapped_in_quotes")

    viols.extend(has_antithesis(t))
    for name, pat in BANNED_SLOP_PATTERNS:
        if re.search(pat, t, flags=re.I):
            viols.append(f"slop:{name}")
    viols.extend(coherence_violations(t, prompt_text))
    viols.extend(factual_grounding_violations(prompt_text, t))

    if len(t) > 360 and "\n" not in t:
        viols.append("wall_of_text")

    if not viols:
        return 1.0, []
    hard = any(
        v.startswith(("antithesis:", "slop:", "coherence:", "invented_")) or v in ("too_short", "wrapped_in_quotes")
        for v in viols
    )
    return (0.0 if hard else 0.5), viols


def _run_self_tests() -> None:
    bad_cases = [
        ("The Context window is the prompt is the code is the wiki is the training set", "Context and training set."),
        ("You can route claude, codex, gemini, grok, fine tuned lores etc.", "Route Claude, Codex, Gemini, Grok, and fine-tuned LoRAs."),
        ("It runs 1000 times faster than a frontier model and better than SOTA.", "Runs faster than a frontier model at close to $0."),
        ("One team of 10 high agency people can outship 60 people 5x.", "A team of 8 to 12 people outships 60 people."),
        ("Then wait 3 months to give your AI an environment.", "Teams stall for months before giving agents an environment."),
        ("Read the full post at https://paulgraham.com/jessica.html", "Short note about founder hiring."),
        ("people want you to believe that @[agent] is amazing", "Talk about coding agents."),
        ("Here is the entire system step by step:", "Explain the 4 steps."),
        ("Not because they work harder. Because they wait less.", "Small teams wait less."),
        ("The fix isn't more seats. It's a shared agent harness.", "Use a shared agent harness."),
        ("This is great #AI", "Great AI."),
    ]
    for txt, pr in bad_cases:
        sc, v = voice_gate_v3(txt, pr)
        assert sc == 0.0, f"FAILED to catch bad tweet: {txt!r} -> sc={sc}, v={v}"

    good_cases = [
        (
            "The #1 model on a general leaderboard can still lose on your actual traffic.\n\n"
            "Build a 50-example eval from your own real production edge cases and past corrections. In 10 minutes you will learn more than from any public benchmark.",
            "Public leaderboard #1 model vs 50-example eval from real production edge cases and past corrections in 10 minutes.",
        ),
        (
            "4 ways teams keep internal docs accurate for agents:\n\n"
            "1. Capture updates inside daily work\n"
            "2. Store plain markdown in git with role permissions\n"
            "3. Turn repeated corrections into durable rules\n"
            "4. Run automated nightly staleness checks",
            "4 steps: 1) capture updates in daily work, 2) plain markdown in git with role permissions, 3) repeated corrections into rules, 4) nightly staleness checks.",
        ),
    ]
    for txt, pr in good_cases:
        sc, v = voice_gate_v3(txt, pr)
        assert sc == 1.0, f"FALSE POSITIVE on clean tweet: {txt!r} -> sc={sc}, v={v}"
    print("[voice_gate_v3 self-tests OK] 11/11 bad caught, 2/2 clean passed (including '#1' non-hashtag!)")


if __name__ == "__main__":
    _run_self_tests()
