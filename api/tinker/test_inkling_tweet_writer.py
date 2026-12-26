"""No-network test of write_tweet with Tinker mocked. Run with the app venv's python."""
import asyncio, json, os, sys, types, importlib
import httpx

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.join(HERE, "inkling-2-mini-tweet-writer-v5")
pkg = types.ModuleType("app"); pkg.__path__ = [APP]; sys.modules["app"] = pkg
m = importlib.import_module("app.inference")

DRAFTS = ["Fix: put everything in one harness.",
          "one agent with a real test beats twelve agents chatting with zero checks, every time i try it"]
sent = []

def handler(req: httpx.Request):
    body = json.loads(req.content)
    sent.append((req.url.host, req.headers.get("authorization"), body))
    i = len(sent) - 1
    if i == 0:
        return httpx.Response(503, text="busy")
    text = DRAFTS[(i - 1) % 2]
    return httpx.Response(200, json={"choices": [{"message": {"content": text}}],
                                     "usage": {"prompt_tokens": 100, "completion_tokens": 20,
                                               "prompt_tokens_details": {"cached_tokens": 40}}})

async def main():
    os.environ["TINKER_API_KEY"] = "dummy"
    app = m.App(); await app.setup(None)
    app.client = httpx.AsyncClient(base_url=m.BASE_URL, headers=app.client.headers, transport=httpx.MockTransport(handler))
    real_sleep = asyncio.sleep
    m.asyncio.sleep = lambda *_a, **_k: real_sleep(0)
    out = await app.write_tweet(m.WriteTweetInput(spark="12 agents vs 1 agent with a basic test", num_candidates=2, seed=7))
    assert all(h == "tinker.thinkingmachines.dev" and a == "Bearer dummy" for h, a, _ in sent), sent
    b = sent[-1][2]
    assert b["model"].startswith("tinker://") and b["messages"][0]["role"] == "system" and b["reasoning_effort"] == 0.0
    assert out.passed and out.voice_score == 1.0 and out.tweet == DRAFTS[1], out
    assert len(out.candidates) == 2 and out.output_meta.inputs[0].tokens == 200 and out.output_meta.outputs[0].tokens == 40
    assert out.output_meta.inputs[0].cached_tokens == 80
    try:
        m.WriteTweetInput(spark="x", num_candidates=9); raise SystemExit("should refuse")
    except Exception as e:
        assert "num_candidates" in str(e) or "spark" in str(e)
    print("offline OK:", len(sent), "requests (1 retried 503);", out.tweet, out.output_meta.model_dump())

asyncio.run(main())
