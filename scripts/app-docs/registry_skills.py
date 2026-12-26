#!/usr/bin/env python3
"""Turn each grid app.md into a registry skill (SKILL.md) for the maku namespace.

The skill is the app's extended description: the store links it per listing
(store_listings.skill_id) and shows its body on the app page. Agents load it
with `maku skill use maku/<name>`.

The body is the app.md body (checked by verify.py, no prices) with maku
commands and maku/ skill refs, plus a Run section. The description reuses the
written purpose, use cases and triggers from data/written.

  python3 registry_skills.py --out /tmp/maku-skills [ids...]
  python3 registry_skills.py --out /tmp/maku-skills --all

Writes <out>/<skill-name>/SKILL.md and <out>/index.json (skill name -> app id).
"""
import argparse, json, re, sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
WRITTEN = HERE / "data" / "written"
CACHE = HERE / ".cache" / "apps"
NS = "maku"
INSTALL = "curl -fsSL https://cli.maku.ai | sh"


def split(text):
    m = re.match(r"---\n(.*?)\n---\n(.*)", text, re.S)
    if not m:
        return None, text
    fm = yaml.safe_load(m.group(1))
    return fm, m.group(2).lstrip("\n")


def app_files():
    out = {}
    for p in ROOT.rglob("app.md"):
        if ".cache" in p.parts or "node_modules" in p.parts:
            continue
        fm, body = split(p.read_text())
        if fm and fm.get("app") and fm.get("skill"):
            out[fm["app"]] = (p, fm, body)
    return out


def clean(s, n=None):
    s = re.sub(r"\s+", " ", (s or "")).strip()
    return s[:n].rstrip() if n and len(s) > n else s


def description(fm, app):
    w = {}
    f = WRITTEN / (fm["app"].replace("/", "__") + ".json")
    if f.exists():
        w = json.loads(f.read_text())
    title = fm.get("title") or app.get("title") or fm["app"]
    prov = fm.get("provider") or fm["app"].split("/")[0]
    purpose = clean(w.get("purpose") or app.get("description") or title).rstrip(".") + "."
    head = f"{purpose} App {fm['app']} ({title}, {prov}) on Maku, run with the maku CLI."
    uses = "; ".join(w.get("use_cases") or []) or clean(app.get("description"), 120)
    trig = []
    for t in (w.get("triggers") or []) + [title.lower(), prov.lower()] + [t.replace("-", " ") for t in (fm.get("tags") or [])]:
        t = clean(t).strip(" .,").lower()
        if t and t not in trig:
            trig.append(t)
    base = f"{head} Use for: {uses}. Triggers: " if uses else f"{head} Triggers: "
    out = base
    for t in trig:
        nxt = out + (", " if out != base else "") + t
        if len(nxt) > 880:
            break
        out = nxt
    return out.rstrip(": ").rstrip()


def body_for(fm, body, skills):
    def ref(name):
        return f"{NS}/{name}" if name in skills else name

    b = body.replace("belt app run ", "maku app run ").replace("belt app get ", "maku app get ")
    # "(skill `x`)" in Related apps and "Pick `x`" in Choose another
    b = re.sub(r"\(skill `([\w.-]+)`\)", lambda m: f"(skill `{ref(m.group(1))}`)", b)
    b = re.sub(r"Pick `([\w.-]+)`", lambda m: f"Pick `{ref(m.group(1))}`", b)
    title = fm.get("title") or fm["app"]
    run = (f"## Run\n\n"
           f"1. Install the maku CLI: `{INSTALL}`, then `maku login`.\n"
           f"2. List the input fields: `maku app get {fm['app']} --json`.\n"
           f"3. Run: `maku app run {fm['app']} --input '<json>'`.\n")
    parts = b.split("\n## ", 1)
    lead, rest = parts[0].rstrip(), ("## " + parts[1]) if len(parts) > 1 else ""
    return f"# {title}\n\n{lead}\n\n{run}\n{rest}".rstrip() + "\n"


def load_app(app_id):
    f = CACHE / (app_id.replace("/", "__") + ".json")
    return json.loads(f.read_text())["app"] if f.exists() else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    files = app_files()
    ids = sorted(files) if args.all else args.ids
    if not ids:
        sys.exit("give app ids or --all")
    skills = {fm["skill"] for _, fm, _ in files.values()}
    out = Path(args.out)
    index, seen = {}, {}
    for app_id in ids:
        if app_id not in files:
            sys.exit(f"{app_id}: no app.md")
        _, fm, body = files[app_id]
        name = fm["skill"]
        if name in seen:
            sys.exit(f"skill name {name} used by {seen[name]} and {app_id}")
        seen[name] = app_id
        desc = description(fm, load_app(app_id))
        if len(desc) >= 1024:
            sys.exit(f"{app_id}: description {len(desc)} chars")
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        fmtext = yaml.safe_dump({"name": name, "description": desc}, sort_keys=False, allow_unicode=True, width=10_000)
        (d / "SKILL.md").write_text(f"---\n{fmtext}---\n\n{body_for(fm, body, skills)}")
        index[name] = app_id
    (out / "index.json").write_text(json.dumps(index, indent=1, sort_keys=True))
    print(f"wrote {len(index)} skills to {out}")


if __name__ == "__main__":
    main()
