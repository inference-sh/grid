"""Offline test: DashScope mocked with httpx.MockTransport, real sample image input."""
import asyncio, base64, io, json, os, sys, types, importlib
import httpx
from PIL import Image

here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qwen-image-3-5")
pkg = types.ModuleType("q35"); pkg.__path__ = [here]; sys.modules["q35"] = pkg
m = importlib.import_module("q35.inference")
from inferencesh import File

SAMPLE = sys.argv[1]
calls = []

def png(w, h):
    b = io.BytesIO(); Image.new("RGB", (w, h), (200, 50, 50)).save(b, "PNG"); return b.getvalue()

def handler(req: httpx.Request):
    calls.append(req)
    if req.url.host == "dashscope-intl.aliyuncs.com":
        body = json.loads(req.content)
        p = body["parameters"]; n = p["n"]
        w, h = (int(x) for x in p.get("size", "1024*1024").split("*"))
        imgs = [c for c in body["input"]["messages"][0]["content"] if "image" in c]
        return httpx.Response(200, json={
            "output": {"choices": [{"message": {"content": [{"image": "https://cdn.example.com/%d.png" % i} for i in range(n)]}}]},
            "usage": {"output_width": w, "output_height": h, "input_image_count": len(imgs),
                      "input_image_type": "qima_input_1k", "output_image_count": n,
                      "output_image_type": "qima_output_2k" if w * h > 2250000 else "qima_output_1k"}})
    assert "authorization" not in req.headers, "key sent to CDN"
    return httpx.Response(200, content=png(64, 64))

async def main():
    os.environ["DASHSCOPE_API_KEY"] = "dummy"
    app = m.App(); await app.setup(None)
    t = httpx.MockTransport(handler)
    app.client = httpx.AsyncClient(transport=t, headers=dict(app.client.headers))
    app.bare = httpx.AsyncClient(transport=t)

    o = await app.text_to_image(m.TextToImageInput(prompt="a red fox", n=2, size="1024x1024"))
    assert len(o.images) == 2 and o.usage.output_image_type == "qima_output_1k" and o.usage.input_image_count == 0
    print("t2i", o.usage)
    o = await app.edit_image(m.EditImageInput(prompt="make Image 1 night", images=[File(path=SAMPLE), File(path=SAMPLE)], size="1536x1920", force_rgba=True))
    b = json.loads(calls[-2].content)
    assert b["parameters"]["force_rgba"] is True and b["parameters"]["size"] == "1536*1920"
    assert b["input"]["messages"][0]["content"][0]["image"].startswith("data:image/")
    assert o.usage.output_image_type == "qima_output_2k" and o.usage.input_image_count == 2
    print("edit", o.usage)
    o = await app.consistent_edit(m.ConsistentEditInput(prompt="change sky to teal", image=File(path=SAMPLE), prompt_extend=False))
    b = json.loads(calls[-2].content)
    assert b["parameters"]["consistent_edit"] is True and "force_rgba" not in b["parameters"] and "prompt_extend_mode" not in b["parameters"]
    print("consistent", o.usage, os.path.getsize(o.images[0].path))
    for k in calls:
        print(k.url.host, "auth" if "authorization" in k.headers else "no-auth")

    for bad in [dict(prompt="x", n=7), dict(prompt="x", size="4000x4000"), dict(prompt="x", size="4096x256"), dict(prompt="x", size="big")]:
        try:
            m.TextToImageInput(**bad); print("NOT REFUSED", bad); sys.exit(1)
        except Exception as e:
            print("refused", bad, type(e).__name__)
    try:
        m.EditImageInput(prompt="x", images=[File(path=SAMPLE)] * 11); sys.exit(1)
    except Exception:
        print("refused 11 images")
    print("OK")

asyncio.run(main())
