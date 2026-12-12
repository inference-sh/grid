"""No-network tests: fal_helper and the apps built on it talk to fal with the
FAL_KEY of the call, never a key kept from an earlier task.

fal is a fake httpx transport; downloads are a fake requests.get.
"""

import asyncio
import importlib
import importlib.util
import logging
import re
import sys
from pathlib import Path

import httpx
import requests

HERE = Path(__file__).parent
API = HERE.parent

_spec = importlib.util.spec_from_file_location("fal_helper", HERE / "fal_helper.py")
fal_helper = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fal_helper)

QUEUE = "https://queue.fal.run/m/requests/r1"


def fake_fal(seen, result):
    """Answers fal's queue calls. Records each Authorization header."""

    def handle(self, request):
        seen.append(request.headers.get("Authorization", ""))
        path = request.url.path
        if path.endswith("/status"):
            body = {"status": "COMPLETED", "logs": []}
        elif request.method == "POST":
            body = {"request_id": "r1", "response_url": QUEUE, "status_url": QUEUE + "/status",
                    "cancel_url": QUEUE + "/cancel"}
        else:
            body = result
        return httpx.Response(200, json=body, request=request)

    return handle


def test_run_fal_model_uses_each_calls_key(monkeypatch):
    seen = []
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", fake_fal(seen, {"ok": 1}))
    log = logging.getLogger("t")

    for key in ("user-a", "user-b"):
        seen.clear()
        monkeypatch.setenv("FAL_KEY", key)
        assert fal_helper.run_fal_model("m", {}, log) == {"ok": 1}
        assert seen and set(seen) == {f"Key {key}"}, seen


def test_make_fal_client_is_new_per_call(monkeypatch):
    monkeypatch.setenv("FAL_KEY", "user-a")
    a = fal_helper.make_fal_client()
    monkeypatch.setenv("FAL_KEY", "user-b")
    b = fal_helper.make_fal_client()
    assert a is not b
    assert (a.key, b.key) == ("user-a", "user-b")


class FakeDownload:
    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        yield b"mp4"


def test_app_on_helper_uses_each_tasks_key(tmp_path, monkeypatch):
    # fabric-1-0 reaches fal_helper through its symlink, as deployed.
    app_dir = HERE / "fabric-1-0"
    spec = importlib.util.spec_from_file_location(
        "fabric_app", app_dir / "__init__.py", submodule_search_locations=[str(app_dir)])
    pkg = importlib.util.module_from_spec(spec)
    sys.modules["fabric_app"] = pkg
    spec.loader.exec_module(pkg)
    fabric = importlib.import_module("fabric_app.inference")

    seen = []
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request",
                        fake_fal(seen, {"video": {"url": "https://v3.fal.media/v.mp4"}}))
    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeDownload())
    media = tmp_path / "in.png"
    media.write_bytes(b"png")
    app = fabric.App()
    asyncio.run(app.setup(None))

    for key in ("user-a", "user-b"):
        seen.clear()
        monkeypatch.setenv("FAL_KEY", key)
        inp = fabric.AppInput(image=fabric.File(path=str(media)), audio=fabric.File(path=str(media)))
        out = asyncio.run(app.run(inp, None))
        assert Path(out.video.path).read_bytes() == b"mp4"
        assert seen and set(seen) == {f"Key {key}"}, seen


# fal-client's module-level client: these keep the first key for the process.
MODULE_LEVEL = re.compile(
    r"fal_client\.(api_key|run|subscribe|submit|status|result|cancel|stream|realtime|ws_connect"
    r"|upload\w*|\w+_async)\b")


def test_no_app_uses_the_module_level_client():
    hits = []
    for path in API.rglob("*.py"):
        if path.name.startswith("test_") or path.is_symlink():
            continue
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if MODULE_LEVEL.search(line):
                hits.append(f"{path.relative_to(API)}:{n}: {line.strip()}")
    assert not hits, "use fal_helper.make_fal_client / run_fal_model:\n" + "\n".join(hits)
