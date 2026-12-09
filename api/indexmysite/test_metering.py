"""Offline test of output_meta credits for the three paid functions (vendor mocked)."""
import asyncio, importlib, json, os, sys, types
import httpx

os.environ["INDEXMYSITE_API_KEY"] = "test-key-123"
ROOT = "/work/grid/api/indexmysite"
polls = {"n": 0}


def handler(req):
    body = json.loads(req.content) if req.content else None
    p = req.url.path
    if p == "/api/indexing/jobs" and req.method == "POST":
        polls["n"] = 0
        return httpx.Response(201, json={"job": {"id": "job_1", "total": 3, "creditsPerUrl": 3, "options": {"fast": True, "bing": True},
                                                 "counts": {"checking_page": 3}, "urls": [], "guidance": {}}})
    if p == "/api/indexing/jobs/job_1":
        polls["n"] += 1
        if polls["n"] < 2:
            return httpx.Response(200, json={"job": {"id": "job_1", "total": 3, "creditsPerUrl": 3, "counts": {"queued": 2, "skipped": 1}, "urls": []}})
        return httpx.Response(200, json={"job": {"id": "job_1", "total": 3, "creditsPerUrl": 3, "bingCreditsReturned": 1,
                                                 "counts": {"submitted": 1, "funded": 1, "skipped": 1}, "urls": []}})
    if p == "/api/tools/index-check":
        r = [{"url": u, "status": "unsupported" if "x" in u else "found"} for u in body["urls"]]
        return httpx.Response(200, json={"mode": "credits", "results": r, "creditsUsed": sum(1 for x in r if x["status"] == "found"), "balance": 9})
    if p == "/api/tools/ai-visibility":
        return httpx.Response(200, json={"mode": "credits", "site": body["site"], "engines": [], "creditsUsed": 1, "balance": 8})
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


async def main():
    orig = asyncio.sleep
    asyncio.sleep = lambda *_a, **_k: orig(0)
    ix, gi, av = load("indexing"), load("google-index-check"), load("ai-visibility-check")
    a = await mk(ix)
    out = await a.submit_urls(ix.SubmitUrlsInput(urls=["https://e.com/a", "https://e.com/b", "https://e.com/c"], fast=True, bing=True))
    ex = out.output_meta.outputs[0].extra
    print("submit_urls meta:", ex, "polls:", polls["n"])
    assert ex["credits"] == 2 * 3 - 1 and ex["charged_urls"] == 2 and ex["pending_urls"] == 0
    assert out.raw["job"]["counts"]["submitted"] == 1  # output carries the settled job
    g = await mk(gi)
    out = await g.check_google_index(gi.g.CheckGoogleIndexInput(urls=["https://e.com/a", "https://x.com/b"]))
    print("check_google_index meta:", out.output_meta.outputs[0].extra); assert out.output_meta.outputs[0].extra["credits"] == 1
    v = await mk(av)
    out = await v.check_ai_visibility(av.g.CheckAiVisibilityInput(site="e.com", question="best indexing tool"))
    print("check_ai_visibility meta:", out.output_meta.outputs[0].extra); assert out.output_meta.outputs[0].extra["credits"] == 1
    for fn, inp in [(a.list_jobs, ix.g.ListJobsInput()), (g.get_index_check_allowance, gi.g.GetIndexCheckAllowanceInput())]:
        try:
            o = await fn(inp)
        except Exception:
            o = None
    assert ix.FREE.outputs == [] and gi.FREE.outputs == []
    dumped = json.loads(out.model_dump_json())
    assert dumped["output_meta"]["outputs"][0]["extra"]["credits"] == 1, dumped["output_meta"]
    print("METER OK")

asyncio.run(main())
