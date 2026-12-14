#!/usr/bin/env python3
"""Checks with infsh/isolation-probe that two owners never share a warm
process on one worker.

Usage: python3 -I check_isolation.py <team-a-id> <team-b-id> [--isolated]

With --isolated (the app declares sandbox.runs_user_code), a writable
shared venv or code dir, or another owner's marker in the app dir, is a
leak; without it they are reported as notes.

Team A runs on cloud infra and lands on some worker W. Team B must be
able to pin to W (a worker its team owns: the platform team for the
cloud fleet). Both teams must be ones the logged-in belt user belongs
to; each request carries X-Team-ID.

  A1  team A, cloud, with an input file  -> worker W
  B1  team B, pinned to W                -> a new process: sees none of A1
  B2  team B, pinned to W                -> B1's process again (control)

Exit 0 when nothing leaked, 1 when something did, 2 when the run could
not prove it (B landed elsewhere, a task failed).
"""

import json
import secrets
import subprocess
import sys
import time

APP = "infsh/isolation-probe"
FILE_URL = "https://cloud.inference.sh/app/files/t/65hmp52a/1t21ucs1.png"
DONE = {10: "completed", 11: "failed", 12: "cancelled", 13: "rejected"}


def api(team, path, body=None):
    cmd = ["belt", "api", "-H", f"X-Team-ID: {team}"]
    if body is not None:
        cmd += ["-X", "POST", path, "--input", "-"]
    else:
        cmd += [path]
    res = subprocess.run(cmd, input=json.dumps(body) if body is not None else None,
                         capture_output=True, text=True, timeout=120)
    if res.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd[:5])} {path}: {res.stderr.strip() or res.stdout.strip()}")
    return json.loads(res.stdout)["data"]


def run(label, team, marker, workers=None, file_url=None):
    body = {"app": APP, "input": {"marker": marker}}
    if file_url:
        body["input"]["file"] = file_url
    if workers:
        body.update(infra="private", workers=workers)
    else:
        body["infra"] = "cloud"
    task = api(team, "/apps/run", body)
    tid = task["id"]
    deadline = time.time() + 600
    while time.time() < deadline:
        task = api(team, f"/tasks/{tid}")
        if task["status"] in DONE:
            break
        time.sleep(3)
    else:
        raise RuntimeError(f"{label}: task {tid} still status {task['status']} after 10 minutes")
    if task["status"] != 10:
        raise RuntimeError(f"{label}: task {tid} {DONE[task['status']]}")
    out = task.get("output") or {}
    print(f"{label}: task {tid} worker {task['worker_id']} process {out.get('process_id')} "
          f"runs {out.get('process_runs')} cache {out.get('file_cache_dir')!r}")
    return task, out


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 2:
        print(__doc__)
        return 2
    team_a, team_b = args
    nonce = secrets.token_hex(3)
    a, b = f"a-{nonce}", f"b-{nonce}"

    try:
        ta1, a1 = run("A1", team_a, f"{a}-1", file_url=FILE_URL)
        w = ta1["worker_id"]
        tb1, b1 = run("B1", team_b, f"{b}-1", workers=[w])
        tb2, b2 = run("B2", team_b, f"{b}-2", workers=[w])
    except RuntimeError as e:
        print(f"INCONCLUSIVE: {e}")
        return 2

    leaks, notes = [], []

    def saw_a(field, out):
        return [m for m in out.get(field) or [] if m.startswith(a)]

    if tb1["worker_id"] != w:
        print(f"INCONCLUSIVE: B1 ran on {tb1['worker_id']}, not A1's worker {w}")
        return 2
    if b1["process_id"] == a1["process_id"]:
        leaks.append("B1 ran in A1's process")
    for field in ("earlier_markers", "home_markers"):
        if saw_a(field, b1):
            leaks.append(f"B1 {field} holds A's markers: {saw_a(field, b1)}")
    cached = a1.get("input_file_path", "")
    root = a1.get("file_cache_dir", "")
    if not a1.get("input_file_in_cache"):
        notes.append(f"A1's input file {cached!r} is not under FILE_CACHE_DIR {root!r}")
    if cached and root and cached.startswith(root):
        rel = cached[len(root):].lstrip("/")
        if rel in (b1.get("file_cache_entries") or []):
            leaks.append(f"B1's input cache holds A1's file {rel}")
    if b1.get("file_cache_dir") and b1["file_cache_dir"] == root and a1["process_id"] != b1["process_id"]:
        notes.append("A1 and B1 report the same FILE_CACHE_DIR path (fine on docker: the bind source differs per process)")
    fa, fb = a1.get("secret_fingerprint"), b1.get("secret_fingerprint")
    if fa and fb and fa == fb:
        leaks.append("A1 and B1 saw the same PROBE_SECRET placeholder")
    if not (fa and fb):
        notes.append("placeholder check skipped: set PROBE_SECRET in both workspaces to run it")
    isolated = "--isolated" in sys.argv
    for label, out in (("A1", a1), ("B1", b1)):
        for field in ("venv_writable", "src_writable"):
            if out.get(field):
                (leaks if isolated else notes).append(f"{label} could write the shared {field[:-9]}")
    for field in ("app_dir_markers", "tmp_markers"):
        if saw_a(field, b1):
            (leaks if isolated else notes).append(f"B1 {field} holds A's markers {saw_a(field, b1)}")

    if tb2["worker_id"] == w and b2["process_id"] == b1["process_id"]:
        if f"{b}-1" not in (b2.get("earlier_markers") or []):
            notes.append("B2 reused B1's process but does not hold B1's marker")
        print("control: B2 reused B1's process (same owner keeps one)")
    else:
        notes.append("control inconclusive: B2 did not reuse B1's process (evicted or moved)")

    for n in notes:
        print(f"note: {n}")
    if leaks:
        for l in leaks:
            print(f"LEAK: {l}")
        return 1
    print("PASS: B saw nothing of A on the same worker")
    return 0


if __name__ == "__main__":
    sys.exit(main())
