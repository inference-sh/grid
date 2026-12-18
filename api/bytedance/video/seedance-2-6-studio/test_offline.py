"""Offline test for seedance-2-6-studio: BytePlus mocked, real sample files."""
import asyncio, importlib, shutil, sys, types, os
from types import SimpleNamespace as NS

APP = os.path.dirname(os.path.abspath(__file__))
pkg = types.ModuleType("s26s"); pkg.__path__ = [APP]; sys.modules["s26s"] = pkg
os.environ.setdefault("ARK_API_KEY", "dummy")
m = importlib.import_module("s26s.inference")
base = importlib.import_module("s26s.seedance_base")
from inferencesh import File

calls = []
def fake_create(client, logger=None, **kw):
    calls.append(kw); return "cgt-fake"
async def fake_poll(*a, **k):
    return NS(content=NS(video_url="https://x/v.mp4"), resolution="720p", ratio="16:9", seed=1,
              usage=NS(completion_tokens=123456, total_tokens=123456))
def fake_dl(url, logger):
    shutil.copy("/work/sample.mp4", "/tmp/out.mp4"); return "/tmp/out.mp4"
base.create_content_task = fake_create; base.poll_task_status = fake_poll; base.download_video = fake_dl
base.setup_byteplus_client = lambda: object()
base.setup_asset_client = lambda: object()
base.ensure_asset_group = lambda c, name, description, logger: "group-" + name
uploads = []
async def fake_upload(c, gid, uri, asset_type, skip_moderation, logger):
    uploads.append((gid, asset_type, skip_moderation)); return "asset://a-%d" % len(uploads)
base.upload_and_activate = fake_upload

async def main():
    app = m.App(); await app.setup(None)
    img, vid = File(path="/work/img.jpg"), File(path="/work/sample.mp4")
    cases = [
        ("generate_video t2v", app.generate_video(m.GenerateVideoInput(prompt="a boat", generate_audio=False))),
        ("generate_video i2v", app.generate_video(m.GenerateVideoInput(prompt="a dog", image=img, end_image=img, resolution="1080p"))),
        ("reference_to_video", app.reference_to_video(m.ReferenceToVideoInput(prompt="@Image1 @Video1", reference_images=[img], reference_videos=[vid]))),
        ("edit_video", app.edit_video(m.EditVideoInput(prompt="Edit @Video1: snow", video=vid))),
        ("extend_video", app.extend_video(m.ExtendVideoInput(prompt="Extend @Video1", video=vid, duration=4))),
    ]
    for name, coro in cases:
        out = await coro
        c = calls[-1]
        print(name, "| model", c["model"], "| res", c["resolution"], "ratio", c["ratio"], "dur", c["duration"],
              "audio", c["generate_audio"], "| extra_body", c.get("extra_body"), "| content", [x.get("role", x["type"]) for x in c["content"]])
        e = out.output_meta.outputs[0].extra
        print("   usage", {k: e[k] for k in ("resolution","output_seconds","input_video_seconds","has_video_input","tokens","formula_tokens")})
        assert os.path.getsize(out.video.path) > 0
        urls = [x.get("image_url", x.get("video_url", x.get("audio_url", {}))).get("url") for x in c["content"] if x["type"] != "text"]
        assert all(u.startswith("asset://") for u in urls), urls
        print("   asset uris", urls)
    out = await app.reference_to_video(m.ReferenceToVideoInput(prompt="@Image1", reference_images=[img], output_format="mov",
                                                               safety_filter=False, safety_identifier="u1", task_type="auto"))
    c = calls[-1]
    assert c["extra_body"] == {"output_format": "mov"}, c["extra_body"]
    assert uploads[-1] == ("group-seedance-studio-u1", "Image", True), uploads[-1]
    assert c["model"] == "dreamina-seedance-2-6-261215"
    assert out.output_meta.outputs[0].extra["studio"] is True
    print("mov/safety_filter=false/task_type=auto ok", c["extra_body"], uploads[-1])
    for bad in [dict(prompt="x", duration=3), dict(prompt="x", resolution="480p"), dict(prompt="x", duration=31)]:
        try: m.GenerateVideoInput(**bad); raise SystemExit("not refused: %s" % bad)
        except Exception as ex:
            if isinstance(ex, SystemExit): raise
            print("refused", bad)
asyncio.run(main())
