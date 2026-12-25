"""LLM model catalog and the computed sections of LLM skill pages.

Catalog: .gen/catalog/models.json, one entry per llm-group app. Each field has a `source`:
  schema      the app's input schema (max_tokens limits, reasoning_effort enum, tools/images/files fields)
  metadata    version.metadata.capabilities / provider, app namespace and credentials
  pricing     the app pricing data
  description the app description text, extracted by an LLM and checked against the text
  title       the app title (tier keywords such as Haiku, Flash, Lite)

Description extraction is cached in .gen/catalog/extract/<ns>__<name>.json. Edit those files by hand to
correct a value; the catalog is rebuilt from them. A field that cannot be verified is left out.
"""
import json
import math
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

import gen

CAT = gen.DATA / "catalog"
EXTRACT = CAT / "extract"
ADVICE = CAT / "advice"


# ---------------------------------------------------------------- number parsing

def parse_tokens(tok):
    """'1M' -> 1000000, '262K' -> 262000, '128k' -> 128000, '1,048,576' -> 1048576."""
    if tok is None:
        return None
    t = str(tok).strip().replace(",", "")
    m = re.match(r"(\d+(?:\.\d+)?)\s*([kKmM]?)(?![a-zA-Z])", t)
    if not m:
        return None
    n = float(m.group(1)) * {"": 1, "k": 1e3, "m": 1e6}[m.group(2).lower()]
    return int(n)


def in_text(tok, text):
    if not tok:
        return False
    norm = lambda s: re.sub(r"[\s,]", "", s.lower())
    return norm(str(tok)) in norm(text)


def fmt_tokens(n):
    if n is None:
        return "-"
    if n >= 1_000_000 and n % 1_000_000 == 0:
        return f"{n // 1_000_000}M"
    if n >= 1000 and n % 1000 == 0:
        return f"{n // 1000}K"
    return f"{n:,}"


def money(x):
    if x is None:
        return "-"
    if x >= 100:
        return f"${x:,.0f}"
    if x >= 1:
        return f"${x:.2f}"
    if x >= 0.01:
        return f"${x:.3f}".rstrip("0").rstrip(".") if x < 0.1 else f"${x:.2f}"
    return f"${x:.4f}".rstrip("0")


# ---------------------------------------------------------------- extraction (LLM)

EXTRACT_PROMPT = """Extract facts about an AI model from an app listing. Use only the text below. If the text does not state a value, use null. Do not guess.

App id: {id}
Title: {title}
Description: {desc}

Return one JSON object:
- "provider": the company that made the model (for example "Anthropic", "Moonshot", "ZAI"), as written in the text, or null.
- "family": the model family name as written (for example "Claude", "GPT", "Gemini", "Kimi", "GLM", "DeepSeek", "Grok", "Qwen"), or null.
- "model": the model name with version exactly as written in the title or text (for example "Claude Opus 4.7"), or null.
- "version": the version label as written (for example "4.7", "0813", "V4.1"), or null.
- "tier": "flagship", "mid" or "fast" only if the text uses words such as most capable, largest, flagship (flagship), balanced, everyday (mid), fastest, smallest, cheap, lightweight (fast). Otherwise null.
- "tier_quote": the exact words from the text that support "tier", or null.
- "context_window": the context length exactly as written, for example "1M" or "262K", or null.
- "max_output": the output token limit exactly as written, for example "128k", or null.
- "parameters": the parameter count exactly as written, for example "744B" or "2.8T", or null.
- "input_modalities": list of inputs the text names, from: text, image, video, audio, pdf, file. Empty list if none.
- "byok": true only if the text says the app runs on the user's own key, plan or token.
Return only the JSON."""


def extract(app, use_llm, llm, rewrite, stats):
    a = app["app"]
    f = EXTRACT / f"{a['namespace']}__{a['name']}.json"
    if f.exists() and not rewrite:
        return json.loads(f.read_text())
    if not use_llm:
        return {}
    prompt = EXTRACT_PROMPT.format(id=f"{a['namespace']}/{a['name']}", title=a.get("title"), desc=a.get("description"))
    res, dt, cost = gen.llm_call(llm, prompt)
    raw = gen.parse_json(res)
    out = {"raw": raw, "llm": llm, "seconds": dt, "cost": cost}
    stats.append(out)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1))
    return out


def verified(app, ext):
    """Keep only extracted values that the text supports. Returns {field: value}, {field: 'description'}, notes."""
    a = app["app"]
    text = f"{a.get('title') or ''} {a.get('description') or ''}"
    raw = (ext or {}).get("raw") or {}
    vals, notes = {}, []
    for k in ("provider", "family", "model", "version", "parameters"):
        v = raw.get(k)
        if v and in_text(v, text):
            vals[k] = v
        elif v:
            notes.append(f"{k}={v!r} not in text")
    for k in ("context_window", "max_output"):
        v = raw.get(k)
        n = parse_tokens(v)
        if v and n and in_text(v, text):
            vals[k] = n
        elif v:
            notes.append(f"{k}={v!r} not verified")
    t, q = raw.get("tier"), raw.get("tier_quote")
    if t in ("flagship", "mid", "fast") and q and in_text(q, text):
        vals["tier"] = t
    mods = [m for m in (raw.get("input_modalities") or []) if m in ("text", "image", "video", "audio", "pdf", "file")
            and re.search(r"\b" + {"image": "(image|vision|multimodal)", "pdf": "pdf", "file": "(file|pdf|document)"}.get(m, m),
                          text, re.I)]
    if mods:
        vals["input_modalities"] = mods
    if raw.get("byok") and gen.BYOK_RX.search(text):
        vals["byok"] = True
    for k, v in ((ext or {}).get("override") or {}).items():  # hand edits win and skip the text check
        vals[k] = parse_tokens(v) if k in ("context_window", "max_output") and isinstance(v, str) else v
    return vals, notes


# ---------------------------------------------------------------- catalog entry

TIER_WORDS = [("fast", r"\b(haiku|flash|lite|mini|nano|edge|turbo|highspeed|small)\b"),
              ("flagship", r"\b(opus|pro|max|ultra|mythos)\b"), ("mid", r"\bsonnet\b")]
PRICE_KEYS = {
    "input": r"^(partner_|price_)?(input_per_million|per_million_input|input_rate_per_million|input_token_rate|input_text_per_million|per_million_tokens)$",
    "output": r"^(partner_|price_)?(output_per_million|per_million_output|output_rate_per_million|output_token_rate|text_output_per_million)$",
    "cached": r"^(partner_)?(cache_read_per_million|cached_input_per_million|cached_per_million|cache_read_price_per_million)$",
    "cache_write": r"^(partner_)?(cache_write_per_million|cache_write_price_per_million)$",
}


def entry(app_id, names, use_llm, llm, rewrite, stats):
    d = gen.get_app(app_id)
    a, v = d["app"], d["app"].get("version") or {}
    meta = v.get("metadata") or {}
    caps = meta.get("capabilities") or []
    pr = d.get("pricing") or {}
    prices = pr.get("prices") or {}
    funcs = gen.functions_of(v)
    rows = {r["name"]: r for r in gen.fields(funcs[0][2])}
    e = {"app": app_id, "skill": names.get(app_id), "title": a.get("title") or a["name"],
         "kind": "chat" if "text" in rows or "context" in rows else "decision" if "choices" in rows else "other"}
    src = {}

    def put(k, val, s):
        if val is None or val == [] or val == "":
            return
        e[k] = val
        src[k] = s

    ext = extract(d, use_llm, llm, rewrite, stats)
    vals, notes = verified(d, ext)
    if vals.get("provider"):
        put("provider", vals["provider"], "description")
    elif a["namespace"] not in gen.AGGREGATORS and a["namespace"] in gen.PROVIDER:
        put("provider", gen.PROVIDER[a["namespace"]], "metadata")
    put("family", vals.get("family"), "description")
    put("model", vals.get("model"), "description")
    put("version", vals.get("version"), "description")
    put("parameters", vals.get("parameters"), "description")
    # title keywords (Haiku, Sonnet, Opus, Flash, Lite ...) are more reliable than adjectives in the description
    for tier, rx in TIER_WORDS:
        if re.search(rx, e["title"], re.I):
            put("tier", tier, "title")
            break
    if "tier" not in e and "tier" in vals:
        put("tier", vals["tier"], "description")
    # context window: description first, then a schema maximum on context_size
    if vals.get("context_window"):
        put("context_window", vals["context_window"], "description")
    elif rows.get("context_size", {}).get("max"):
        put("context_window", int(rows["context_size"]["max"]), "schema")
    mt = rows.get("max_tokens", {})
    if mt.get("max"):
        put("max_output", int(mt["max"]), "schema")
    elif vals.get("max_output"):
        put("max_output", vals["max_output"], "description")
    # modalities
    ins = ["text"] if e["kind"] == "chat" or "state" in rows else []
    if "image" in caps or "images" in rows:
        ins.append("image")
    if "file" in caps or "files" in rows:
        ins.append("file")
    if "videos" in rows:
        ins.append("video")
    if "audio" in rows:
        ins.append("audio")
    msrc = "metadata+schema"
    for m in vals.get("input_modalities") or []:
        if m not in ins and m not in ("pdf",):
            ins.append(m)
            msrc = "metadata+schema+description"
    put("input_modalities", ins, msrc)
    out_m = ["text"] if e["kind"] == "chat" else (["probabilities"] if e["kind"] == "decision" else [])
    put("output_modalities", out_m, "schema")
    if rows.get("reasoning_effort", {}).get("enum"):
        put("reasoning_efforts", [x for x in rows["reasoning_effort"]["enum"] if x != "none"], "schema")
        put("effort_default", rows["reasoning_effort"]["raw"].get("default"), "schema")
    if "reasoning" in caps:
        put("reasoning", True, "metadata")
    if "tools" in rows:
        put("tool_use", True, "schema")
    if "image" in ins:
        put("vision", True, "metadata" if "image" in caps else "schema")
    if "file" in ins:
        put("file_input", True, "metadata" if "file" in caps else "schema")
    # prices per 1M tokens
    for k, rx in PRICE_KEYS.items():
        key = next((pk for pk in sorted(prices) if re.match(rx, pk)), None)
        if key is not None:
            put(f"price_{k}", prices[key] / gen.UNIT, "pricing")
    if "price_input" not in e and "input_token" in prices:  # per-token keys
        put("price_input", prices["input_token"] * 1e6 / gen.UNIT, "pricing")
        put("price_output", prices.get("output_token", 0) * 1e6 / gen.UNIT, "pricing")
    if "price_input" in e and "price_output" not in e and re.search(r"output free", pr.get("description_rendered") or "", re.I):
        put("price_output", 0.0, "pricing")
    if any("long" in k for k in prices):
        put("long_context_pricing", True, "pricing")
    if not prices and pr.get("description_rendered"):
        put("billing", pr["description_rendered"], "pricing")
    # route
    creds = v.get("required_credentials") or []
    byok = [c for c in creds if gen.credential_kind(c, a.get("description")) == "byok"]
    if byok:
        put("route", f"BYOK: {byok[0].get('display_name') or byok[0]['slug']}", "metadata")
    else:
        slugs = [c["slug"] for c in creds if c.get("secrets") and not c.get("optional")]
        if "openrouter" in slugs:
            put("route", "OpenRouter", "metadata")
        elif any(c["slug"] == "huggingface" for c in creds) or (a["namespace"] == "maku" and not slugs):
            put("route", "inference.sh GPU", "metadata")
        elif slugs:
            put("route", f"direct API ({slugs[0]})", "metadata")
        elif any((c.get("capabilities") or [""])[0].startswith("gcp.") for c in creds):
            put("route", "direct API (Vertex AI)", "metadata")
    e["source"] = src
    if notes:
        e["unverified"] = notes
    return e


def model_key(e):
    m = e.get("model") or re.sub(r"\(.*?\)", "", e["title"])
    m = re.sub(r"(?i)\b(claude code|via .*|daybreak)\b", "", m)
    return re.sub(r"[^a-z0-9]", "", m.lower())


def build_catalog(names, use_llm=True, llm=gen.DEFAULT_LLM, rewrite=False):
    meta = {f"{a['namespace']}/{a['name']}": a for a in gen.list_apps()}
    names = {k: v for k, v in names.items() if k in meta}
    ids = sorted(k for k in names if gen.group_of(meta[k]) == "llm")
    stats = []
    with ThreadPoolExecutor(8) as ex:
        entries = list(ex.map(lambda i: entry(i, names, use_llm, llm, rewrite, stats), ids))
    for e in entries:
        e["model_key"] = model_key(e)
    CAT.mkdir(parents=True, exist_ok=True)
    (CAT / "models.json").write_text(json.dumps(entries, indent=1))
    write_comparison(entries)
    return entries, stats


# ---------------------------------------------------------------- computed sections

def blended(e):
    """Price of 3 input tokens + 1 output token per 4, in USD per 1M. Used only for ranking."""
    if e.get("price_input") is None or e.get("price_output") is None:
        return None
    return (3 * e["price_input"] + e["price_output"]) / 4


def ordinal(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def position(e, cat):
    out = []
    me = e.get("model") or e["title"]
    priced = sorted([x for x in cat if blended(x) is not None], key=blended)
    if blended(e) is not None:
        r = 1 + sum(1 for x in priced if blended(x) < blended(e))
        ri = 1 + sum(1 for x in priced if x["price_input"] < e["price_input"])
        ro = 1 + sum(1 for x in priced if x["price_output"] < e["price_output"])
        out.append(f"{me} is the {ordinal(r)} cheapest of {len(priced)} priced LLM apps at {money(blended(e))} per 1M "
                   f"blended tokens (3 input : 1 output). By input price it ranks {ri}, by output price {ro}.")
    ctxs = [x for x in cat if x.get("context_window")]
    if e.get("context_window"):
        r = 1 + sum(1 for x in ctxs if x["context_window"] > e["context_window"])
        out.append(f"The {fmt_tokens(e['context_window'])} window of {me} ranks {ordinal(r)} of {len(ctxs)} apps with a known window.")
    fam = e.get("family")
    if fam:
        peers = [x for x in cat if (x.get("family") or "").lower() == fam.lower()]
        if len(peers) > 1:
            pp = sorted([x for x in peers if blended(x) is not None], key=blended)
            if blended(e) is not None and len(pp) > 1:
                r = 1 + sum(1 for x in pp if blended(x) < blended(e))
                if r == 1:
                    out.append(f"{me} is the cheapest of {len(pp)} priced {fam} apps.")
                elif r == len(pp):
                    out.append(f"{me} is the most expensive of {len(pp)} priced {fam} apps.")
                else:
                    out.append(f"{me} is the {ordinal(r)} cheapest of {len(pp)} priced {fam} apps.")
            pc = [x for x in peers if x.get("context_window")]
            if e.get("context_window") and len(pc) > 1:
                mx = max(x["context_window"] for x in pc)
                n_same = sum(1 for x in pc if x["context_window"] == e["context_window"])
                if e["context_window"] == mx:
                    out.append(f"{me} has the largest context in the {fam} family ({fmt_tokens(mx)})"
                               + (f", shared by {n_same} apps." if n_same > 1 else "."))
                else:
                    out.append(f"{me} has {fmt_tokens(e['context_window'])} of context; the {fam} maximum is {fmt_tokens(mx)}.")
            po = [x for x in peers if x.get("max_output")]
            if e.get("max_output") and len(po) > 1 and e["max_output"] == max(x["max_output"] for x in po):
                out.append(f"{me} shares the largest max output in the {fam} family ({fmt_tokens(e['max_output'])}).")
    return out


def other_routes(e, cat):
    return [x for x in cat if x is not e and x["model_key"] == e["model_key"] and x.get("skill")]


def nearest(e, cat, k=3):
    def vec(x):
        return {"in": x.get("price_input"), "out": x.get("price_output"), "ctx": x.get("context_window")}
    me = vec(e)
    cands = []
    for x in cat:
        if x is e or x["model_key"] == e["model_key"] or not x.get("skill") or x["kind"] != e["kind"]:
            continue
        o = vec(x)
        dims = [k_ for k_ in me if me[k_] and o[k_]]
        # attribute distance: used alone when no number is shared (unpriced apps), as a tie-breaker otherwise
        attr = sum(0.5 for k_ in ("route", "family", "tier") if e.get(k_) != x.get(k_)) + \
            (0.5 if bool(e.get("vision")) != bool(x.get("vision")) else 0)
        if not dims:
            if not (e.get("route") == x.get("route") or (e.get("family") and e.get("family") == x.get("family"))):
                continue
            dist = 3 + attr
        else:
            dist = sum(abs(math.log(me[k_] / o[k_])) for k_ in dims) / len(dims) + (3 - len(dims)) * 0.5 + attr * 0.1
        cands.append((dist, x["skill"], x))
    cands.sort(key=lambda t: (t[0], t[1]))
    return [x for _, _, x in cands[:k]]


def ratio_txt(a, b, what):
    if a is None or b is None or b == 0:
        return None
    if abs(a - b) < 1e-12:
        return f"same {what}"
    r = a / b
    return f"{r:.1f}x {what}" if r > 1 else f"{1 / r:.1f}x lower {what}"


def diff_text(e, x):
    parts = []
    me = e.get("model") or e["title"]
    for k, w in (("price_input", "input price"), ("price_output", "output price"), ("price_cached", "cached price")):
        t = ratio_txt(x.get(k), e.get(k), w)
        if t and not t.startswith("same"):
            parts.append(t.replace("x input", "x higher input").replace("x output", "x higher output")
                         if not t.split("x ", 1)[1].startswith("lower") else t)
    if x.get("context_window") and e.get("context_window") and x["context_window"] != e["context_window"]:
        parts.append(f"context {fmt_tokens(x['context_window'])} vs {fmt_tokens(e['context_window'])}")
    if x.get("max_output") and e.get("max_output") and x["max_output"] != e["max_output"]:
        parts.append(f"max output {fmt_tokens(x['max_output'])} vs {fmt_tokens(e['max_output'])}")
    if x.get("tier") and e.get("tier") and x["tier"] != e["tier"]:
        parts.append(f"{x['tier']} tier")
    for k, w in (("vision", "vision"), ("tool_use", "tools"), ("file_input", "file input")):
        if bool(x.get(k)) != bool(e.get(k)):
            parts.append(("has " if x.get(k) else "no ") + w)
    if x.get("route") != e.get("route") and x.get("route"):
        parts.append(f"route: {x['route']}")
    return ("vs " + me + ": " + "; ".join(parts)) if parts else f"same price and context as {me}"


def cost_examples(e):
    """Bullet sentences with the arithmetic shown."""
    pi, po, pc = e.get("price_input"), e.get("price_output"), e.get("price_cached")
    if pi is None or po is None:
        return []
    me = e.get("model") or e["title"]
    out = [f"A 100K-token prompt with a 10K-token reply on {me} costs {money(0.1 * pi + 0.01 * po)} "
           f"(0.1 x {money(pi)} + 0.01 x {money(po)})."]
    if pc is not None:
        out.append(f"With the 100K prompt read from cache: {money(0.1 * pc + 0.01 * po)} (0.1 x {money(pc)} + 0.01 x {money(po)}).")
    ctx = e.get("context_window")
    if ctx and ctx < 1_000_000:
        chunks = math.ceil(1_000_000 / ctx)
        out.append(f"A 1M-token document needs {chunks} chunks of up to {fmt_tokens(ctx)}; with a 2K reply per chunk "
                   f"it costs {money(pi + chunks * 0.002 * po)} (1 x {money(pi)} + {chunks} x 0.002 x {money(po)}).")
    else:
        where = "fits in one request" if ctx else "(context window not stated)"
        out.append(f"A 1M-token document {where}; with a 2K reply it costs {money(pi + 0.002 * po)} "
                   f"(1 x {money(pi)} + 0.002 x {money(po)}).")
    out.append(f"1,000 short calls of 2K in and 500 out total {money(2 * pi + 0.5 * po)} (2 x {money(pi)} + 0.5 x {money(po)}).")
    if e.get("long_context_pricing"):
        out.append("Long prompts use the long-context rates in the pricing table.")
    return out


def spec_rows(e):
    s = e["source"]
    rows = []
    def add(label, key, fmt=lambda v: str(v)):
        if key in e:
            rows.append([label, fmt(e[key])])
    add("Provider", "provider")
    add("Family", "family")
    add("Model", "model")
    add("Version", "version")
    add("Tier", "tier")
    add("Parameters", "parameters")
    add("Context", "context_window", fmt_tokens)
    add("Max output", "max_output", fmt_tokens)
    add("Input", "input_modalities", lambda v: ", ".join(v))
    add("Output", "output_modalities", lambda v: ", ".join(v))
    add("Effort", "reasoning_efforts", lambda v: "/".join(v) + (f" (default {e['effort_default']})" if e.get("effort_default") else ""))
    add("Tool calls", "tool_use", lambda v: "yes")
    add("Input / 1M", "price_input", money)
    add("Output / 1M", "price_output", money)
    add("Cached / 1M", "price_cached", money)
    add("Cache write / 1M", "price_cache_write", money)
    add("Billing", "billing")
    add("Route", "route")
    return rows


def facts_for_advice(e, near, routes):
    keep = ("skill", "title", "provider", "family", "tier", "parameters", "context_window", "max_output", "input_modalities",
            "reasoning_efforts", "tool_use", "vision", "file_input", "price_input", "price_output", "price_cached", "route", "billing")
    def fmt(k, v):
        if k in ("context_window", "max_output"):
            return fmt_tokens(v)
        if k.startswith("price_"):
            return money(v)
        return v
    pick = lambda x: {k: fmt(k, x[k]) for k in keep if k in x}
    return {"this": pick(e), "neighbours": [pick(x) for x in near], "other_routes": [pick(x) for x in routes]}


ADVICE_PROMPT = """You write two short lists for an AI agent that picks a model. Use only the facts in the JSON. Do not add facts, benchmarks or opinions about quality. Copy numbers exactly as written in the JSON (for example "1M", "$2.00"). Prices are USD per 1M tokens. Do not use superlatives (cheapest, largest, best, fastest, most, only) because the JSON does not compare all models.

{facts}

Return one JSON object with two arrays of strings:
- "choose_this": 2 or 3 sentence endings (max 18 words each) that complete "Choose this model when ...". Start with a lowercase word such as "you need", "the job", "cost". Base them on how "this" differs from the neighbours (price, context, inputs, reasoning, route).
- "choose_other": 2 or 3 full sentences (max 22 words each). Each names one neighbour or other route by its "skill" value in backticks and says when to pick it instead.
Return only the JSON."""


def advice(e, near, routes, use_llm, llm, rewrite, stats):
    f = ADVICE / f"{e['app'].replace('/', '__')}.json"
    facts = facts_for_advice(e, near, routes)
    fj = json.dumps(facts, sort_keys=True)
    if f.exists() and not rewrite:
        cached = json.loads(f.read_text())
        if cached.get("facts_hash") == hash_(fj) or cached.get("edited"):
            return cached
    if not use_llm:
        return {}
    res, dt, cost = gen.llm_call(llm, ADVICE_PROMPT.format(facts=json.dumps(facts, indent=1)))
    raw = gen.parse_json(res)
    allowed_nums = set(re.findall(r"\d+(?:\.\d+)?", fj))
    for x in [e] + near + routes:  # derived forms the text may use: 1M, 200K, $2.00
        for k in ("context_window", "max_output"):
            if x.get(k):
                allowed_nums.update(re.findall(r"\d+(?:\.\d+)?", fmt_tokens(x[k])))
        for k in ("price_input", "price_output", "price_cached"):
            if x.get(k) is not None:
                allowed_nums.update(re.findall(r"\d+(?:\.\d+)?", money(x[k])))
                allowed_nums.add(f"{x[k]:.2f}")
    skills = {x["skill"] for x in near + routes}
    kept, dropped = {}, []
    for key in ("choose_this", "choose_other"):
        kept[key] = []
        items = raw.get(key) or []
        if isinstance(items, str):
            items = [x for x in re.split(r"(?<=\.)\s+", items) if x.strip()]
        for sent in items:
            nums = re.findall(r"\d+(?:\.\d+)?", re.sub(r"`[^`]*`", "", sent))
            bad = [n for n in nums if n not in allowed_nums and n.rstrip("0").rstrip(".") not in allowed_nums]
            named = re.findall(r"`([^`]+)`", sent)
            if bad or gen.BANNED.search(sent) or SUPERLATIVE.search(sent) or (key == "choose_other" and (not named or any(n not in skills for n in named))):
                dropped.append(sent)
                continue
            sent = gen.clean(sent)
            if key == "choose_this":
                sent = re.sub(r"(?i)^choose (this model|it) (when|for) ", "", sent)
                sent = sent[:1].lower() + sent[1:]
            kept[key].append(sent)
    out = kept | {"dropped": dropped, "facts_hash": hash_(fj), "llm": llm, "seconds": dt, "cost": cost}
    stats.append(out)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1))
    return out


SUPERLATIVE = re.compile(r"\b(cheapest|largest|biggest|best|fastest|most|only|lowest|highest)\b", re.I)


def hash_(s):
    import hashlib
    return hashlib.sha1(s.encode()).hexdigest()[:12]


# ---------------------------------------------------------------- page

COMMON_CHAT = ["text", "images", "files", "attachments", "context", "role", "reasoning", "tool_call_id", "system_prompt",
               "context_size", "temperature", "top_p", "top_k", "min_p", "frequency_penalty", "presence_penalty",
               "repetition_penalty", "seed", "stop", "max_tokens", "reasoning_effort", "reasoning_max_tokens", "tools",
               "tool_choice", "response_format", "stream"]


def sources_line(e):
    by = defaultdict(list)
    label = {"provider": "provider", "family": "family", "model": "model", "version": "version", "tier": "tier",
             "parameters": "parameters", "context_window": "context", "max_output": "max output",
             "input_modalities": "input", "output_modalities": "output", "reasoning_efforts": "effort",
             "tool_use": "tools", "price_input": "prices", "route": "route", "billing": "billing"}
    for k, src in e["source"].items():
        if k in label:
            by[src].append(label[k])
    return "Sources: " + "; ".join(f"{s_} ({', '.join(v)})" for s_, v in sorted(by.items())) + "."


def render_llm_page(c, cat_by_app, cat, adv):
    e = cat_by_app[c["id"]]
    w, ex = c["w"], c["w"]["example"]
    T = gen.table
    me = e.get("model") or e["title"]
    near = nearest(e, cat)
    routes = other_routes(e, cat)
    parts = [gen.frontmatter(c), f"# {c['title']}", "", w["purpose"], ""]
    parts += ["## Spec", "", T(("Property", "Value"), spec_rows(e)), ""]
    resp = next((r["name"] for r in c["out"] if r["name"] in ("response", "answer", "text", "output")), None)
    parts += ["## Call", "", "```bash", gen.run_cmd(c, ex, c["fname"]), "```", "",
              (w.get("example_note") or "") + (f" Read the reply from `{resp}`." if resp else ""), ""]
    pos = position(e, cat)
    if pos:
        parts += ["## Position", ""] + [f"- {p}" for p in pos] + [""]
    if routes:
        parts += [f"## Other routes to {me}", "",
                  T(("Skill", "Route", "In/out $"),
                    [[f"`{x['skill']}`", x.get("route", "-"),
                      f"{money(x.get('price_input'))} / {money(x.get('price_output'))}" if x.get("price_input") is not None
                      else (x.get("billing") or "own plan or key")] for x in routes]), ""]
    if near:
        parts += [f"## {me} compared with", "",
                  T(("Skill", "In/out $", "Context", "Delta"),
                    [[f"`{x['skill']}`", f"{money(x.get('price_input'))} / {money(x.get('price_output'))}",
                      fmt_tokens(x.get("context_window")), diff_text(e, x)] for x in near]), ""]
    ce = cost_examples(e)
    if ce:
        parts += ["## Worked cost examples", ""] + [f"- {x}" for x in ce] + [""]
    if adv.get("choose_this") or adv.get("choose_other"):
        if adv.get("choose_this"):
            parts += [f"## Choose {me} when", ""] + [f"- {x}" for x in adv["choose_this"]] + [""]
        if adv.get("choose_other"):
            parts += ["## Choose another model when", ""] + [f"- {x}" for x in adv["choose_other"]] + [""]
    rows = c["rows"]
    names = [r["name"] for r in rows]
    parts += ["## Request fields", ""]
    if e["kind"] == "chat":
        extra = [r for r in rows if r["name"] not in COMMON_CHAT]
        spec = [[f"`{r['name']}`", r["default"] or "-", r["limits"].replace("`", "") or "-"] for r in rows
                if r["name"] in ("context_size", "max_tokens", "temperature", "top_p") and (r["default"] or r["limits"])]
        parts += [f"{c['id']} takes the standard chat fields ({len(names) - len(extra)}), for example `text`, `images`, "
                  f"`system_prompt`, `tools`. List them with `belt app get {c['id']} --json`.", ""]
        if spec:
            parts += [T(("Field", "Default", "Limits"), spec), ""]
        if extra:
            parts += [f"Fields only in {c['id']}:", "", gen.input_table(extra, "llm", 140), ""]
    else:
        lead = c.get("schema_lead")
        if lead and lead["cluster_lead"] != c["name"]:
            parts += [f"{c['id']} has the same request fields as `{lead['cluster_lead']}`: "
                      + ", ".join(f"`{n}`" for n in names) + ". See that skill for the field table.", ""]
        elif lead and lead["kind_lead"] != c["name"]:
            ks = lead["kind_schema"]
            kp = {k: gen.unwrap(ks, v)[0] for k, v in (ks.get("properties") or {}).items()}
            same = [r for r in rows if r["name"] in kp and json.dumps(kp[r["name"]], sort_keys=True) == json.dumps(r["raw"], sort_keys=True)]
            diff = [r for r in rows if r not in same]
            if same:
                shared = ", ".join("`" + r["name"] + "`" for r in same)
                parts += [f"{c['id']} shares {shared} with `{lead['kind_lead']}` "
                          "(see that skill).", ""]
            if diff:
                parts += [gen.input_table(diff, "llm", 140), ""]
        else:
            parts += [gen.input_table(rows, "llm", 140), ""]
    if len(c["funcs"]) > 1:
        parts += [f"Other functions of {c['id']}: " + ", ".join(f"`{f}`" for f, *_ in c["funcs"][1:])
                  + ". Select one with `--function <name>`.", ""]
    rows_p = gen.pricing_rows(c["pricing"])
    if rows_p:
        parts += ["## Pricing", "", T(("Charge", "USD"), [[r["label"], r["usd"]] for r in rows_p]), ""]
        up = gen.upstream_summary(c["pricing"], 2)
        if up:
            parts += [f"Upstream list price for {me}: " + " ".join(l.rstrip(".") + "." for l in up), ""]
    parts += [gen.requirements(c)]
    errs = [["Unknown-field warning", "Bad field name", f"Check `{c['name']}` fields"]]
    if c["creds"]:
        cr = c["creds"][0]
        errs.append([f"`{cr['slug']}` credential error", "Not connected", f"`belt credentials connect {cr['slug']}`"])
    if e.get("context_window"):
        errs.append(["Context length error", f"Over {fmt_tokens(e['context_window'])} tokens", "Split the input"])
    parts += ["## Errors", "", T(("Symptom", "Cause", "Action"), errs), ""]
    return "\n".join(parts)


def write_comparison(cat):
    rows = []
    for e in sorted(cat, key=lambda x: ((x.get("family") or "~").lower(), blended(x) if blended(x) is not None else 1e9, x["app"])):
        rows.append([f"`{e.get('skill')}`", f"`{e['app']}`", e.get("provider", "-"), e.get("family", "-"), e.get("tier", "-"),
                     fmt_tokens(e.get("context_window")), fmt_tokens(e.get("max_output")),
                     money(e.get("price_input")), money(e.get("price_output")), money(e.get("price_cached")),
                     "/".join(e.get("reasoning_efforts") or []) or "-",
                     "yes" if e.get("vision") else "-", "yes" if e.get("tool_use") else "-", e.get("route", "-")])
    md = ["# LLM comparison", "",
          f"{len(cat)} LLM apps on inference.sh. Prices are USD per 1M tokens. Source: `.gen/catalog/models.json` "
          "(schema, metadata, pricing and checked description facts). `-` means the data does not state it.", "",
          gen.table(("Skill", "App", "Provider", "Family", "Tier", "Context", "Max out", "In", "Out", "Cached",
                     "Reasoning", "Vision", "Tools", "Route"), rows), ""]
    (CAT / "llm-comparison.md").write_text("\n".join(md))


def coverage(cat):
    fields = ["provider", "family", "model", "version", "tier", "parameters", "context_window", "max_output",
              "input_modalities", "output_modalities", "reasoning_efforts", "reasoning", "tool_use", "vision", "file_input",
              "price_input", "price_output", "price_cached", "price_cache_write", "route"]
    return {f: round(100 * sum(1 for e in cat if f in e) / len(cat)) for f in fields}
