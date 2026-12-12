"""No-network tests for rodin-3d-generator: each task talks to fal with its own
FAL_KEY, for the upload's CDN token and for the model call.

fal is a fake httpx transport; the downloads are a fake requests.get.
"""

import asyncio
import importlib.util
import sys
from pathlib import Path

import httpx
import requests

_spec = importlib.util.spec_from_file_location("rodin", Path(__file__).with_name("rodin-3d-generator") / "inference.py")
rodin = importlib.util.module_from_spec(_spec)
sys.modules["rodin"] = rodin
_spec.loader.exec_module(rodin)

QUEUE = "https://queue.fal.run/fal-ai/hyper3d/requests/r1"


def fake_fal(seen):
    """Answers fal's token, upload and queue calls. Records (path, Authorization)."""

    def handle(self, request):
        auth = request.headers.get("Authorization", "")
        seen.append((request.url.path, auth))
        path = request.url.path
        if path.startswith("/storage/auth/token"):
            # The CDN token names the key that bought it.
            body = {"token": "cdn-" + auth.removeprefix("Key "), "token_type": "Bearer",
                    "base_url": "https://v3.fal.media", "expires_at": "2999-01-01T00:00:00+00:00"}
        elif path == "/files/upload":
            body = {"access_url": "https://v3.fal.media/files/img.png"}
        elif path.endswith("/status"):
            body = {"status": "COMPLETED", "logs": []}
        elif request.method == "POST":
            body = {"request_id": "r1", "response_url": QUEUE, "status_url": QUEUE + "/status",
                    "cancel_url": QUEUE + "/cancel"}
        else:
            body = {"model_mesh": {"url": "https://v3.fal.media/files/m.glb"}, "textures": [], "seed": 7}
        return httpx.Response(200, json=body, request=request)

    return handle


class FakeDownload:
    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        yield b"glb"


def run_as(app, key, image, monkeypatch):
    monkeypatch.setenv("FAL_KEY", key)
    inp = rodin.AppInput(input_images=[rodin.File(path=str(image))])
    return asyncio.run(app.run(inp, None))


def test_each_task_uploads_and_runs_with_its_own_key(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", fake_fal(seen))
    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeDownload())
    image = tmp_path / "in.png"
    image.write_bytes(b"png")
    app = rodin.App()
    asyncio.run(app.setup(None))

    for key in ("user-a", "user-b"):
        seen.clear()
        out = run_as(app, key, image, monkeypatch)
        assert out.seed == 7
        assert ("/files/upload", f"Bearer cdn-{key}") in seen
        assert all(a in (f"Key {key}", f"Bearer cdn-{key}") for _, a in seen), seen


def test_same_key_still_buys_a_fresh_token(tmp_path, monkeypatch):
    # Two tasks can carry the same FAL_KEY string for different users.
    seen = []
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", fake_fal(seen))
    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeDownload())
    image = tmp_path / "in.png"
    image.write_bytes(b"png")
    app = rodin.App()
    asyncio.run(app.setup(None))

    run_as(app, "same", image, monkeypatch)
    run_as(app, "same", image, monkeypatch)
    assert sum(p.startswith("/storage/auth/token") for p, _ in seen) == 2
