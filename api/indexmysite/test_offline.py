"""Offline test of the three indexmysite apps with the vendor mocked (httpx.MockTransport)."""
import asyncio, importlib, json, os, sys, types
import httpx
from pydantic import ValidationError

os.environ["INDEXMYSITE_API_KEY"] = "test-key-123"
ROOT = "/work/grid/api/indexmysite"
seen = []
lastpost = lambda: [s for s in seen if s[0] == "POST"][-1]


def handler(req: httpx.Request):
    body = json.loads(req.content) if req.content else None
    seen.append((req.method, req.url.path, req.headers.get("authorization"), req.headers.get("idempotency-key"), body))
    p = req.url.path
    if p == "/api/indexing/jobs" and req.method == "POST":
        if body["urls"][0].endswith("/nocredit"):
            return httpx.Response(402, json={"error": "insufficient_credits", "message": "no credits"})
        return httpx.Response(201, json={"job": {"id": "job_1", "name": body.get("name"), "total": len(body["urls"]), "counts": {"checking_page": len(body["urls"])},
                                                 "urls": [{"id": "u1", "url": body["urls"][0], "status": "checking_page"}], "guidance": {"phase": "checking_pages", "message": "Checking pages."}}})
    if p == "/api/indexing/jobs/job_1":
        return httpx.Response(200, json={"job": {"id": "job_1", "total": 1, "counts": {"submitted": 1}, "urls": [{"id": "u1", "status": "submitted"}]}})
    if p == "/api/credits":
        return httpx.Response(200, json={"balance": 42, "hasPurchased": True, "hasPaymentMethod": False, "autoReloadEnabled": False, "autoReloadAmountCents": None})
    if p == "/api/indexing/projects" and req.method == "GET":
        return httpx.Response(200, json={"projects": [{"id": "p1", "name": "Acme"}], "nextCursor": None})
    if p == "/api/tools/index-check" and req.method == "POST":
        return httpx.Response(200, json={"mode": "credits", "results": [{"url": u, "status": "found", "matchedUrl": u} for u in body["urls"]], "creditsUsed": len(body["urls"]), "balance": 40})
    return httpx.Response(404, json={"error": "not_found"})


def load(name):
    pkg = types.ModuleType(name); pkg.__path__ = [f"{ROOT}/{name}"]; sys.modules[name] = pkg
    return importlib.import_module(f"{name}.inference")


async def mk(mod):
    app = mod.App(); await app.setup(None)
    await app.client.http.aclose()
    app.client.http = httpx.AsyncClient(base_url="https://indexmysite.app", transport=httpx.MockTransport(handler))
    return app


async def main():
    ix, pj, tl = load("indexing"), load("projects"), load("google-index-check"); av = load("ai-visibility-check"); print("ai-visibility fns:", [m for m in dir(av.App) if m.endswith("visibility") or m.endswith("allowance")])
    a = await mk(ix)
    out = await a.submit_urls(ix.SubmitUrlsInput(urls=["https://example.com/post"], name="t"))
    print("submit_urls ->", out.job.id if hasattr(out.job, "id") else out.raw["job"]["id"], "key:", lastpost()[3])
    assert lastpost()[2] == "Bearer test-key-123" and lastpost()[3] and len(lastpost()[3]) >= 8
    assert "Idempotency-Key" not in lastpost()[4] and "idempotency_key" not in lastpost()[4], lastpost()[4]
    out = await a.submit_urls(ix.SubmitUrlsInput(**{"urls": ["https://example.com/post"], "Idempotency-Key": "my-key-0001"}))
    assert lastpost()[3] == "my-key-0001"
    n = len(seen)
    try:
        await a.submit_urls(ix.SubmitUrlsInput(urls=["https://example.com/nocredit"]))
        raise SystemExit("402 not raised")
    except Exception as e:
        print("402 ->", type(e).__name__, str(e)[:100]); assert sum(1 for s in seen[n:] if s[0] == "POST") == 1, "create retried"
    print("get_job ->", (await a.get_job(ix.g.GetJobInput(id="job_1"))).raw["job"]["counts"])
    p0 = await mk(pj); print("get_credits (projects) ->", (await p0.get_credits(pj.g.GetCreditsInput())).balance)
    p = await mk(pj); print("list_projects ->", (await p.list_projects(pj.g.ListProjectsInput())).raw)
    t = await mk(tl); print("check_google_index ->", (await t.check_google_index(tl.g.CheckGoogleIndexInput(urls=["https://example.com/a"]))).raw["results"])
    for bad in ({"urls": []}, {"urls": ["https://e.com"] * 2001}, {"urls": ["https://e.com"], "source": "Bad Source!"}):
        try:
            ix.SubmitUrlsInput(**bad); raise SystemExit("not refused: %s" % str(bad)[:60])
        except ValidationError as e:
            print("refused:", str(bad)[:40], "->", e.errors()[0]["type"])
    try:
        tl.g.CheckGoogleIndexInput(urls=["https://e.com"] * 11); print("index-check 11 urls NOT refused")
    except ValidationError:
        print("refused: index-check 11 urls")
    assert all(s[2] == "Bearer test-key-123" for s in seen)
    print("ALL OK", len(seen), "requests")

asyncio.run(main())
