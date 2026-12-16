"""Offline test: Ark mocked with httpx.MockTransport, real sample media from /work."""
import asyncio, base64, json, os, sys, types, importlib
import httpx

HERE = os.path.dirname(os.path.abspath(__file__))
pkg = types.ModuleType("sa"); pkg.__path__ = [HERE]; sys.modules["sa"] = pkg
m = importlib.import_module("sa.inference")
from inferencesh import File
from pydantic import ValidationError

WAV = open("/work/sample.wav", "rb").read()
MP4 = open("/work/sample.mp4", "rb").read()
seen = []

def api(req: httpx.Request):
    body = json.loads(req.content)
    seen.append((req.url.host, req.headers.get("authorization"), body))
    roles = [c.get("role") for c in body["content"]]
    c = {"audios": [{"url": "https://cdn.example/a.wav"}]}
    dur = 5758
    if "separate_audio" in roles:
        c = {"audios": [{"url": "https://cdn.example/s1.wav", "type": "speaker", "description": "voice"},
                        {"url": "https://cdn.example/s2.wav", "type": "bgm", "description": "music"}]}
        dur = 10000
    if "video_url" in body.get("include", []):
        c["video_url"] = "https://cdn.example/v.mp4"
    if "subtitles.srt" in body.get("include", []):
        c["subtitles"] = [{"format": "srt", "url": "https://cdn.example/s.srt"}]
    if body.get("dubbing_config", {}).get("target_language") == "ja":
        return httpx.Response(400, json={"error": {"code": "InvalidParameter", "message": "bad video"}})
    return httpx.Response(200, json={"id": "cg-1", "content": c, "output_format": body["output_format"],
                                     "audio_config": {"sample_rate": 44100}, "usage": {"duration_ms": dur, "final_duration_ms": dur}})

def cdn(req):
    assert "authorization" not in req.headers, "key leaked to CDN"
    if req.url.path.endswith(".mp4"): return httpx.Response(200, content=MP4)
    if req.url.path.endswith(".srt"): return httpx.Response(200, content=b"1\n00:00:00,000 --> 00:00:01,000\nhi\n")
    return httpx.Response(200, content=WAV)

async def main():
    os.environ["ARK_API_KEY"] = "test"
    app = m.App(); await app.setup()
    app.client = httpx.AsyncClient(base_url=m.BASE_URL, transport=httpx.MockTransport(api), headers={"Authorization": "Bearer test"})
    app.bare = httpx.AsyncClient(transport=httpx.MockTransport(cdn))
    vid = File(path="/work/sample.mp4"); vid.uri = "https://download.samplelib.com/mp4/sample-5s.mp4"

    o = await app.video_to_audio(m.VideoToAudioInput(video=vid, reference_audios=[File(path="/work/sample.wav")]))
    b = seen[-1][2]
    assert [c.get("role") for c in b["content"]] == [None, "reference_video", "reference_audio"]
    assert b["content"][2]["audio_url"]["url"].startswith("data:audio/wav;base64,")
    assert o.video and os.path.getsize(o.video.path) > 0 and os.path.getsize(o.audio.path) > 0
    ex = o.output_meta.outputs[0].extra
    assert ex["task"] == "video_to_audio" and ex["duration_ms"] == 5758 and ex["tracks"] == 1
    print("run ok", o.duration_ms, os.path.getsize(o.audio.path), os.path.getsize(o.video.path))

    o = await app.text_to_audio(m.TextToAudioInput(prompt="rain", include_subtitles=True, output_format="mp3"))
    assert o.subtitles and seen[-1][2]["content"] == [{"type": "text", "text": "rain"}]
    print("text_to_audio ok", o.output_meta.outputs[0].extra)

    o = await app.reference_to_audio(m.ReferenceToAudioInput(prompt="@Audio 1 says hi", reference_audios=[File(path="/work/sample.wav")]))
    print("reference_to_audio ok", o.output_meta.outputs[0].extra)

    o = await app.dub_video(m.DubVideoInput(video=vid, target_language="fr"))
    b = seen[-1][2]
    assert "audio_config" in b and "speech_rate" not in b["audio_config"] and b["dubbing_config"]["target_language"] == "fr"
    assert [c["role"] for c in b["content"]] == ["dubbing_video"]
    print("dub_video ok", b["include"], o.output_meta.outputs[0].extra)

    o = await app.separate_tracks(m.SeparateTracksInput(audio=File(path="/work/sample.wav")))
    assert len(o.tracks) == 2 and o.output_meta.outputs[0].extra["tracks"] == 2
    print("separate_tracks ok", [t.type for t in o.tracks], o.output_meta.outputs[0].extra)

    try:
        await app.dub_video(m.DubVideoInput(video=vid, target_language="ja")); raise SystemExit("no error")
    except RuntimeError as e:
        assert "InvalidParameter" in str(e); print("vendor error surfaced:", e)

    assert all(h == "ark.ap-southeast.bytepluses.com" for h, _, _ in seen)
    for bad in [lambda: m.ReferenceToAudioInput(prompt="x"),
                lambda: m.TextToAudioInput(prompt="x", pitch_rate=20),
                lambda: m.VideoToAudioInput(video=vid, reference_audios=[File(path="/work/sample.wav")] * 7)]:
        try: bad(); raise SystemExit("not refused")
        except ValidationError as e: print("refused:", e.errors()[0]["msg"][:70])
    print("ALL OK")

asyncio.run(main())
