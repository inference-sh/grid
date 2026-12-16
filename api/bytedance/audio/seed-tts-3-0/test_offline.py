"""Offline test: BytePlus Voice mocked with httpx.MockTransport, streaming real audio bytes from /work."""
import asyncio, base64, json, os, sys, types, importlib, wave
import httpx

HERE = os.path.dirname(os.path.abspath(__file__))
pkg = types.ModuleType("tts"); pkg.__path__ = [HERE]; sys.modules["tts"] = pkg
m = importlib.import_module("tts.inference")
from pydantic import ValidationError

MP3 = open("/work/sample.mp3", "rb").read()
seen = []


def api(req: httpx.Request):
    body = json.loads(req.content)
    seen.append((req.url.host, req.url.path, req.headers.get("x-api-key"), body))
    if "bad" in req.url.path:
        return httpx.Response(404, json={"event": "error", "error": {"type": "not_found", "code": "voice_not_found", "message": "voice not found", "param": "voice_id", "request_id": "r1"}})
    fmt = body["output_format"]["format"]
    raw = MP3 if fmt == "mp3" else b"\x00\x01" * 24000
    lines = [json.dumps({"event": "ready", "session_id": "s"})]
    for i in range(0, len(raw), 4000):
        lines.append(json.dumps({"event": "audio", "audio": base64.b64encode(raw[i:i + 4000]).decode()}))
    if body["enable_subtitle"]:
        lines.append(json.dumps({"event": "alignment", "text": "Hello", "words": [{"word": "Hello", "startTime": 0.1, "endTime": 0.6}]}))
    lines.append(json.dumps({"event": "final", "reason": "TTS_STREAM_FINAL_REASON_CLOSED", "is_final": True}))
    return httpx.Response(200, content=("\n".join(lines) + "\n").encode())


async def main():
    assert m.billable_characters("Hello, world") == 12
    assert m.billable_characters("你好world") == 9
    assert m.billable_characters("[laughs] 北京") == 13
    os.environ["ARK_API_KEY"] = "test"
    app = m.App(); await app.setup()
    app.client = httpx.AsyncClient(base_url=m.BASE_URL, transport=httpx.MockTransport(api), headers={"X-Api-Key": "test"})

    text = "[cheerful] Welcome to inference.sh! 你好。"
    o = await app.run(m.AppInput(text=text, include_timestamps=True))
    host, path, key, b = seen[-1]
    assert host == "voice.ap-southeast-1.bytepluses.com" and key == "test"
    assert path == "/api/v3/text-to-speech/multi_female_jenny_v3_uranus_bigtts/streaming"
    assert b["model_id"] == "dola-seed-tts-3.0" and b["output_format"] == {"format": "mp3", "sample_rate": 24000, "bit_rate": 64000}
    assert open(o.audio.path, "rb").read() == MP3
    assert o.characters == len(text) + 2 and o.output_meta.inputs[0].tokens == o.characters
    assert o.timestamps and json.load(open(o.timestamps.path))["segments"][0]["text"] == "Hello"
    print("mp3 ok", o.characters, os.path.getsize(o.audio.path), o.output_meta.outputs[0].seconds)

    o = await app.run(m.AppInput(text="hi", output_format="wav", sample_rate=24000, speed=1.5, instructions=["Warm"]))
    b = seen[-1][3]
    assert b["output_format"] == {"format": "pcm", "sample_rate": 24000} and b["voice_settings"]["instructions"] == ["Warm"]
    with wave.open(o.audio.path) as w:
        assert w.getframerate() == 24000 and w.getnframes() == 24000
    print("wav ok", o.output_meta.outputs[0].seconds)

    o = await app.run(m.AppInput(text="hi", output_format="ogg_opus"))
    assert seen[-1][3]["output_format"] == {"format": "ogg_opus", "bit_rate": 64000}

    try:
        await app.run(m.AppInput(text="hi", voice="bad_voice"))
        raise SystemExit("expected error")
    except RuntimeError as e:
        assert "voice_not_found" in str(e); print("error ok:", e)

    for bad in [dict(text=""), dict(text="x" * 10001), dict(text="a", speed=3), dict(text="a", voice="a/b"), dict(text="a", output_format="flac")]:
        try:
            m.AppInput(**bad); raise SystemExit("not refused: %s" % list(bad))
        except ValidationError:
            pass
    print("schema refusals ok")


asyncio.run(main())
