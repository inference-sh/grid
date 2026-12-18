"""Offline test for seedance-2-6: BytePlus mocked, real sample files."""
import asyncio, importlib, shutil, sys, types, os
from types import SimpleNamespace as NS

APP = os.path.dirname(os.path.abspath(__file__))
pkg = types.ModuleType("s26"); pkg.__path__ = [APP]; sys.modules["s26"] = pkg
os.environ.setdefault("ARK_API_KEY", "dummy")
m = importlib.import_module("s26.inference")
base = importlib.import_module("s26.seedance_base")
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
    for bad in [dict(prompt="x", duration=3), dict(prompt="x", resolution="480p"), dict(prompt="x", duration=31)]:
        try: m.GenerateVideoInput(**bad); raise SystemExit("not refused: %s" % bad)
        except Exception as ex:
            if isinstance(ex, SystemExit): raise
            print("refused", bad)
asyncio.run(main())
