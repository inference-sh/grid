"""Offline test: the three paid functions report raw vendor counts, no credit math (vendor mocked)."""
import asyncio, importlib, json, os, sys, types
import httpx

os.environ["INDEXMYSITE_API_KEY"] = "test-key-123"
ROOT = "/work/grid/api/indexmysite"
state = {"polls": 0, "engines": "ok"}


def handler(req):
    body = json.loads(req.content) if req.content else None
    p = req.url.path
    if p == "/api/indexing/jobs" and req.method == "POST":
        state["polls"] = 0
        return httpx.Response(201, json={"job": {"id": "job_1", "total": 3, "creditsPerUrl": 3, "options": {"fast": True, "bing": True},
                                                 "counts": {"checking_page": 3}, "urls": [], "guidance": {}}})
    if p == "/api/indexing/jobs/job_1":
        state["polls"] += 1
        if state["polls"] < 2:
            return httpx.Response(200, json={"job": {"id": "job_1", "total": 3, "creditsPerUrl": 3, "counts": {"queued": 2, "skipped": 1}, "urls": []}})
        return httpx.Response(200, json={"job": {"id": "job_1", "total": 3, "creditsPerUrl": 3, "bingCreditsReturned": 1,
                                                 "counts": {"submitted": 1, "funded": 1, "skipped": 1}, "urls": []}})
    if p == "/api/tools/index-check":
        st = {"a": "found", "b": "not_found", "x": "unsupported", "y": "unavailable"}
        r = [{"url": u, "status": st[u.rstrip("/").rsplit("/", 1)[-1]]} for u in body["urls"]]
        return httpx.Response(200, json={"mode": "credits", "results": r, "creditsUsed": 2, "balance": 9})
    if p == "/api/tools/ai-visibility":
        if state["engines"] == "ok":
            eng = [{"engine": "chatgpt", "status": "not_cited"}, {"engine": "ai_mode", "status": "unavailable"}, {"engine": "ai_overview", "status": "no_answer"}]
            used = 1
        else:
            eng = [{"engine": e, "status": "unavailable"} for e in ("chatgpt", "ai_mode", "ai_overview")]
            used = 0
        return httpx.Response(200, json={"mode": "credits", "site": body["site"], "engines": eng, "creditsUsed": used, "balance": 8})
    return httpx.Response(404, json={"error": "not_found"})


def load(name):
    key = name.replace("-", "_")
    pkg = types.ModuleType(key); pkg.__path__ = [f"{ROOT}/{name}"]; sys.modules[key] = pkg
    return importlib.import_module(f"{key}.inference")


async def mk(mod):
    app = mod.App(); await app.setup(None)
    await app.client.http.aclose()
    app.client.http = httpx.AsyncClient(base_url="https://indexmysite.app", transport=httpx.MockTransport(handler))
    return app


def extra(out):
    d = json.loads(out.model_dump_json())  # what the platform receives
    return d["output_meta"]["outputs"][0]["extra"]


async def main():
    orig = asyncio.sleep
    asyncio.sleep = lambda *_a, **_k: orig(0)
    ix, gi, av = load("indexing"), load("google-index-check"), load("ai-visibility-check")

    a = await mk(ix)
    ex = extra(await a.submit_urls(ix.SubmitUrlsInput(urls=["https://e.com/a", "https://e.com/b", "https://e.com/c"], fast=True, bing=True)))
    print("submit_urls 3 URLs fast+bing:", ex)
    assert ex == {"submitted": 1, "funded": 1, "skipped": 1, "credits_per_url": 3, "bing_credits_returned": 1, "pending_urls": 0}, ex
    # what the store's CEL would compute from these raw fields: (submitted+funded) x 3 - 1 = 5 credits
    print("  CEL check: (submitted+funded)*credits_per_url - bing_credits_returned =", (ex["submitted"] + ex["funded"]) * ex["credits_per_url"] - ex["bing_credits_returned"])

    g = await mk(gi)
    ex = extra(await g.check_google_index(gi.g.CheckGoogleIndexInput(urls=["https://e.com/a", "https://e.com/b", "https://e.com/x", "https://e.com/y"])))
    print("check_google_index found+not_found+unsupported+unavailable:", ex)
    assert ex == {"urls_searched": 2, "urls_unsupported": 1, "urls_unavailable": 1, "upstream_credits": 2}, ex

    v = await mk(av)
    ex = extra(await v.check_ai_visibility(av.g.CheckAiVisibilityInput(site="e.com", question="best indexing tool")))
    print("check_ai_visibility 2 of 3 engines answered:", ex)
    assert ex == {"questions_answered": 1, "engines_answered": 2, "upstream_credits": 1}, ex
    state["engines"] = "down"
    ex = extra(await v.check_ai_visibility(av.g.CheckAiVisibilityInput(site="e.com", question="best indexing tool")))
    print("check_ai_visibility every engine failed:", ex)
    assert ex == {"questions_answered": 0, "engines_answered": 0, "upstream_credits": 0}, ex

    for out_meta in (ix.FREE, gi.FREE, av.FREE):
        assert out_meta.outputs == []
    print("METER OK")

asyncio.run(main())
