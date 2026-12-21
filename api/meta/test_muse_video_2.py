"""No-network test of meta/muse-video-2 with the Meta API mocked (httpx.MockTransport).

Run: venv/bin/python -m pytest api/meta/test_muse_video_2.py -q
Needs ffmpeg, and real samples at MUSE_SAMPLE_VIDEO / MUSE_SAMPLE_IMAGE / MUSE_SAMPLE_AUDIO.
"""
import asyncio
import email.parser
import importlib
import json
import os
import subprocess
import sys
import types

import httpx
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
pkg = types.ModuleType("muse_video_2")
pkg.__path__ = [os.path.join(HERE, "muse-video-2")]
sys.modules["muse_video_2"] = pkg
m = importlib.import_module("muse_video_2.inference")
from inferencesh import File  # noqa: E402

VIDEO = os.environ.get("MUSE_SAMPLE_VIDEO", "/work/sample.mp4")
IMAGE = os.environ.get("MUSE_SAMPLE_IMAGE", "/work/dog.jpg")
AUDIO = os.environ.get("MUSE_SAMPLE_AUDIO", "/work/voice.mp3")


def _fake_mp4(tmp="/tmp/fake_out.mp4"):
    if not os.path.exists(tmp):
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=1280x720:r=24:d=4",
                        "-f", "lavfi", "-i", "sine=f=440:d=4", "-shortest", "-c:v", "libx264", "-c:a", "aac", tmp],
                       check=True)
    return open(tmp, "rb").read()


class Vendor:
    def __init__(self, final="completed", create_status=200):
        self.calls = []
        self.bodies = []
        self.uploads = []
        self.polls = 0
        self.final = final
        self.create_status = create_status

    def __call__(self, req: httpx.Request):
        self.calls.append((req.method, req.url.path, req.headers.get("authorization")))
        p = req.url.path
        if p == "/v1/files" and req.method == "POST":
            raw = b"Content-Type: " + req.headers["content-type"].encode() + b"\r\n\r\n" + req.content
            msg = email.parser.BytesParser().parsebytes(raw)
            parts = {part.get_param("name", header="content-disposition"): part for part in msg.get_payload()}
            assert parts["purpose"].get_payload() == "user_data"
            assert parts["expires_after[seconds]"].get_payload() == "3600"
            data = parts["file"].get_payload(decode=True)
            path = "/tmp/upl_%d.mp4" % len(self.uploads)
            open(path, "wb").write(data)
            self.uploads.append(path)
            return httpx.Response(200, json={"id": "file-%d" % len(self.uploads), "object": "file"})
        if p.startswith("/v1/files/") and req.method == "DELETE":
            return httpx.Response(200, json={"deleted": True})
        if p == "/v1/videos" and req.method == "POST":
            self.bodies.append(json.loads(req.content))
            if self.create_status != 200:
                return httpx.Response(self.create_status, json={"error": {"code": "insufficient_quota", "message": "no credit"}})
            return httpx.Response(200, json={"id": "video_1", "status": "queued", "seconds": str(self.bodies[-1]["duration"])})
        if p == "/v1/videos/video_1":
            self.polls += 1
            if self.polls == 1:
                return httpx.Response(503, text="busy")
            if self.polls == 2:
                return httpx.Response(200, json={"id": "video_1", "status": "in_progress"})
            if self.final == "failed":
                return httpx.Response(200, json={"id": "video_1", "status": "failed", "error": {
                    "code": "content_policy_violation", "message": "blocked", "retryable": False}})
            return httpx.Response(200, json={"id": "video_1", "status": "completed", "seconds": str(self.bodies[-1]["duration"])})
        if p == "/v1/videos/video_1/content":
            return httpx.Response(200, content=_fake_mp4())
        return httpx.Response(404, json={"error": {"message": "unexpected %s" % p}})


def _app(vendor):
    os.environ["META_AI_KEY"] = "test-key"
    app = m.App()
    asyncio.run(app.setup(None))
    app.client = httpx.AsyncClient(base_url=m.BASE_URL, headers={"Authorization": "Bearer test-key"},
                                   transport=httpx.MockTransport(vendor))
    return app


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    real = asyncio.sleep
    monkeypatch.setattr(m.asyncio, "sleep", lambda s: real(0))


def _probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate:format=duration", "-of", "json", path],
                         capture_output=True, text=True).stdout
    return json.loads(out)


def test_generate_with_refs():
    v = Vendor()
    app = _app(v)
    out = asyncio.run(app.generate_video(m.GenerateVideoInput(
        prompt="The dog from @Image1 barks in the voice from @Audio1", reference_images=[File(path=IMAGE)],
        reference_audios=[File(path=AUDIO)], duration=6, ratio="16:9", safety_identifier="u123")))
    b = v.bodies[0]
    assert b["model"] == "muse-video-2.0" and b["duration"] == 6 and b["ratio"] == "16:9"
    assert b["safety_identifier"] == "u123"
    assert b["reference_images"][0]["image_url"].startswith("data:image/jpeg;base64,")
    assert b["reference_audios"][0]["audio_url"].startswith("data:audio/mpeg;base64,")
    assert "previous_video" not in b and "reference_videos" not in b
    assert all(a == "Bearer test-key" for _, _, a in v.calls)
    assert os.path.getsize(out.video.path) > 0 and out.width == 1280
    o = out.output_meta.outputs[0]
    assert o.seconds == 6.0 and o.extra["input_video_seconds"] == 0
    assert not [i for i in out.output_meta.inputs if i.type == "video"]


def test_continue_normalizes_and_uploads():
    v = Vendor()
    app = _app(v)
    out = asyncio.run(app.continue_video(m.ContinueVideoInput(
        prompt="Continue. The camera pulls back from the previous video.", previous_video=File(path=VIDEO),
        duration=4, ratio="9:16")))
    b = v.bodies[0]
    assert b["previous_video"] == {"file_id": "file-1"}
    info = _probe(v.uploads[0])
    s = info["streams"][0]
    assert (s["width"], s["height"], s["r_frame_rate"]) == (720, 1280, "24/1")
    vids = [i for i in out.output_meta.inputs if i.type == "video"]
    assert len(vids) == 1 and 4.5 < vids[0].seconds < 6
    assert ("DELETE", "/v1/files/file-1", "Bearer test-key") in v.calls


def test_edit_and_total_limit():
    v = Vendor()
    app = _app(v)
    out = asyncio.run(app.edit_video(m.EditVideoInput(
        prompt="Restyle @Video1 as watercolor", reference_videos=[File(path=VIDEO)], duration=5)))
    assert v.bodies[0]["reference_videos"] == [{"file_id": "file-1"}]
    assert out.output_meta.outputs[0].extra["function"] == "edit_video"
    long_clip = "/tmp/long7.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=640x360:r=30:d=7",
                    "-c:v", "libx264", long_clip], check=True)
    with pytest.raises(ValueError, match="at most 30 s"):
        asyncio.run(_app(Vendor()).edit_video(m.EditVideoInput(
            prompt="x @Video1", reference_videos=[File(path=long_clip)] * 5, duration=5)))


def test_failed_job_and_create_sent_once():
    with pytest.raises(m.MetaVideoError, match="content_policy_violation"):
        asyncio.run(_app(Vendor(final="failed")).generate_video(m.GenerateVideoInput(prompt="x")))
    v = Vendor(create_status=500)
    with pytest.raises(m.MetaVideoError, match="insufficient_quota"):
        asyncio.run(_app(v).generate_video(m.GenerateVideoInput(prompt="x")))
    assert sum(1 for c in v.calls if c[:2] == ("POST", "/v1/videos")) == 1


def test_schema_limits():
    with pytest.raises(Exception):
        m.GenerateVideoInput(prompt="x", duration=31)
    with pytest.raises(Exception):
        m.GenerateVideoInput(prompt="x", ratio="2:1")
    with pytest.raises(Exception):
        m.GenerateVideoInput(prompt="x", reference_images=[File(path=IMAGE)] * 21)
    with pytest.raises(Exception):
        m.EditVideoInput(prompt="x", reference_videos=[])
