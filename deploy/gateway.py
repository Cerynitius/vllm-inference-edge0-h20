"""Production gateway: :6006 (AutoDL custom-service port) -> vLLM 127.0.0.1:8125. Requires `Authorization: Bearer <key>`
(key in /root/autodl-tmp/gateway.key) on everything except GET /health. Streams responses (SSE) through unchanged.
Logs one line per request to gateway.log (method, path, status, seconds)."""
import asyncio, time, aiohttp
from aiohttp import web
UP = "http://127.0.0.1:8125"; KEY = open("/root/autodl-tmp/gateway.key").read().strip()
LOG = open("/root/autodl-tmp/gateway.log", "a", buffering=1)
HOP = {"host", "content-length", "transfer-encoding", "connection", "keep-alive", "authorization"}
# owner 11-22 "8并发8队列": vLLM runs at most 8 (max-num-seqs 8); the gateway admits at most 8 more waiting, i.e. 16
# generation requests in flight; the 17th gets 429 at once (client retries later). File gateway.max_inflight overrides.
GEN_PATHS = ("/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages")
INFLIGHT = {"n": 0}


def max_inflight() -> int:
    try:
        return int(open("/root/autodl-tmp/gateway.max_inflight").read().strip())
    except Exception:
        return 16


async def handle(req: web.Request):
    t0 = time.time()
    if req.path != "/health" and req.headers.get("Authorization", "") != f"Bearer {KEY}":
        LOG.write(f"{time.strftime('%F %T')} 401 {req.method} {req.path} {req.remote}\n")
        return web.json_response({"error": "unauthorized"}, status=401)
    gen = req.method == "POST" and req.path.startswith(GEN_PATHS)
    if gen:
        if INFLIGHT["n"] >= max_inflight():
            LOG.write(f"{time.strftime('%F %T')} 429 {req.method} {req.path} inflight={INFLIGHT['n']}\n")
            return web.json_response({"error": {"message": "server busy: 8 running + 8 queued, retry later",
                                                "type": "rate_limit", "code": 429}}, status=429,
                                     headers={"Retry-After": "10"})
        INFLIGHT["n"] += 1
    try:
        return await _forward(req, t0)
    finally:
        if gen:
            INFLIGHT["n"] -= 1


async def _forward(req, t0):
    body = await req.read()
    hdr = {k: v for k, v in req.headers.items() if k.lower() not in HOP}
    sess: aiohttp.ClientSession = req.app["s"]
    try:
        async with sess.request(req.method, UP + req.path_qs, data=body, headers=hdr) as r:
            out = web.StreamResponse(status=r.status, headers={k: v for k, v in r.headers.items() if k.lower() not in HOP})
            await out.prepare(req)
            async for chunk in r.content.iter_any():
                await out.write(chunk)
            await out.write_eof()
            LOG.write(f"{time.strftime('%F %T')} {r.status} {req.method} {req.path} {time.time() - t0:.1f}s\n")
            return out
    except (aiohttp.ClientError, asyncio.TimeoutError) as e:
        LOG.write(f"{time.strftime('%F %T')} 502 {req.method} {req.path} {e!r}\n")
        return web.json_response({"error": "upstream unavailable"}, status=502)


async def stats(req):
    return web.json_response({"inflight": INFLIGHT["n"], "max_inflight": max_inflight()})


async def init():
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app["s"] = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_read=3600), auto_decompress=False)
    app.router.add_get("/gateway/stats", stats)
    app.router.add_route("*", "/{tail:.*}", handle)
    return app

web.run_app(init(), host="0.0.0.0", port=6006, access_log=None)
