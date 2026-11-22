"""Read-only production panel on :6008 (AutoDL custom-service port). No login; publishes no keys, command lines or
paths. Collector polls vLLM /metrics (127.0.0.1:8125), nvidia-smi, sched.json and gateway.log every 2 s and keeps a
30-minute in-memory history. GET / -> index.html, GET /status.json -> current snapshot + history."""
import asyncio, collections, json, math, os, re, subprocess, time
import aiohttp
from aiohttp import web

ROOT = "/root/autodl-tmp"; UP = "http://127.0.0.1:8125"; PERIOD = 2.0; KEEP = 900
HERE = os.path.dirname(os.path.abspath(__file__))
hist = collections.deque(maxlen=KEEP)
state = {"snap": {}, "prev": None}
LINE = re.compile(r'^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([-+0-9.eEinfNa]+)')


def parse(txt):
    m, b = collections.defaultdict(float), collections.defaultdict(lambda: collections.defaultdict(float))
    for line in txt.splitlines():
        if not line or line[0] == "#":
            continue
        g = LINE.match(line)
        if not g:
            continue
        name, labels, val = g.group(1), g.group(2) or "", float(g.group(3))
        if name.endswith("_bucket"):
            le = re.search(r'le="([^"]+)"', labels)
            if le:
                b[name[:-7]][float(le.group(1))] += val
            continue
        m[name] += val
    return m, b


def hq(b_now, b_prev, q):
    """quantile from bucket deltas (upper bound of the bucket holding q)"""
    if not b_now:
        return None
    les = sorted(b_now)
    d = [b_now[l] - (b_prev.get(l, 0.0) if b_prev else 0.0) for l in les]
    tot = d[-1]
    if tot <= 0:
        return None
    for l, c in zip(les, d):
        if c >= q * tot:
            return l if math.isfinite(l) else les[-2]
    return None


def gpu():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        u, mu, mt, p, t = [float(x) for x in out.strip().split(",")[:5]]
        return dict(util=u, mem_used=mu, mem_total=mt, power=p, temp=t)
    except Exception:
        return {}


def sched():
    try:
        j = json.load(open(f"{ROOT}/sched.json"))
        if not j.get("ON"):
            return "关闭（原生调度）"
        return f"保底 {j.get('DEC_FLOOR', 0):g} tok/s · 窗口 {j.get('DEC_WINDOW', 0):g} s · 排队上限 {j.get('AGE_S', 0):g} s"
    except Exception:
        return "?"


def env_flags():
    try:
        e = dict(l.strip().split("=", 1) for l in open(f"{ROOT}/serve.env") if "=" in l and not l.startswith("#"))
        return dict(replay=e.get("EDGE0_GDN_REPLAY") == "1", util=e.get("GPU_UTIL"), batched=e.get("MAX_BATCHED"),
                    seqs=e.get("MAX_SEQS"), maxlen=e.get("MAX_MODEL_LEN"))
    except Exception:
        return {}


def kv_tokens():
    try:
        logs = sorted((f for f in os.listdir(ROOT) if f.startswith("serve-") and f.endswith(".log")),
                      key=lambda f: os.path.getmtime(f"{ROOT}/{f}"))
        txt = open(f"{ROOT}/{logs[-1]}", errors="ignore").read()
        g = re.findall(r"GPU KV cache size: ([0-9,]+) tokens.*?concurrency for ([0-9,]+) tokens per request: ([0-9.]+)x", txt)
        if g:
            return dict(tokens=int(g[-1][0].replace(",", "")), sessions=float(g[-1][2]))
    except Exception:
        pass
    return {}


def gateway(now):
    n = n401 = n5 = 0
    try:
        with open(f"{ROOT}/gateway.log", "rb") as f:
            f.seek(0, 2); f.seek(max(0, f.tell() - 200000))
            lines = f.read().decode(errors="ignore").splitlines()[-2000:]
        cut = time.strftime("%F %T", time.localtime(now - 300))
        for l in lines:
            if l[:19] < cut:
                continue
            parts = l.split()
            if len(parts) > 2:
                n += 1; n401 += parts[2] == "401"; n5 += parts[2].startswith("5")
    except Exception:
        pass
    return dict(req5m=n, unauth5m=n401, err5m=n5)


async def collect(app):
    sess = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5))
    while True:
        now = time.time(); snap = {"t": now}
        try:
            async with sess.get(UP + "/metrics") as r:
                m, b = parse(await r.text())
            snap["up"] = True
        except Exception:
            m, b = {}, {}
            snap["up"] = False
        prev = state["prev"]
        snap["running"] = m.get("vllm:num_requests_running")
        snap["waiting"] = m.get("vllm:num_requests_waiting")
        kv = m.get("vllm:kv_cache_usage_perc", m.get("vllm:gpu_cache_usage_perc"))
        snap["kv"] = None if kv is None else kv * 100
        if prev and m and prev["t"] < now:
            dt = now - prev["t"]; pm = prev["m"]
            d = lambda k: max(0.0, m.get(k, 0.0) - pm.get(k, 0.0))
            snap["prompt_tps"] = d("vllm:prompt_tokens_total") / dt
            snap["gen_tps"] = d("vllm:generation_tokens_total") / dt
            na, nd = d("vllm:spec_decode_num_accepted_tokens_total"), d("vllm:spec_decode_num_drafts_total")
            snap["accept"] = 1 + na / nd if nd else None
            snap["preempt"] = m.get("vllm:num_preemptions_total")
        state["prev"] = {"t": now, "m": m, "b": b}
        # 60 s window latency stats (bucket deltas against the sample ~60 s ago)
        old = next((h for h in hist if now - h["t"] <= 62), None)
        ob = old.get("_b") if old else None
        for key, name in (("ttft", "vllm:time_to_first_token_seconds"), ("itl", "vllm:inter_token_latency_seconds"),
                          ("e2e", "vllm:e2e_request_latency_seconds")):
            bn = b.get(name)
            bp = ob.get(name) if ob else None
            snap[key + "_p50"] = hq(bn, bp, .5) if bn else None
            snap[key + "_p90"] = hq(bn, bp, .9) if bn else None
            sm, cn = m.get(name + "_sum"), m.get(name + "_count")
            if old and sm is not None and old.get("_m"):
                ds, dc = sm - old["_m"].get(name + "_sum", 0), cn - old["_m"].get(name + "_count", 0)
                snap[key + "_mean"] = ds / dc if dc > 0 else None
        # per-request decode speed from mean inter-token latency (spec decode: tokens arrive in chunks)
        itl = snap.get("itl_mean")
        snap["dec_req_tps"] = 1.0 / itl if itl else None
        snap["gpu"] = gpu(); snap["sched"] = sched(); snap["env"] = env_flags(); snap["gw"] = gateway(now)
        if not state.get("kv_t") or now - state["kv_t"] > 30:
            state["kv_info"] = kv_tokens(); state["kv_t"] = now
        snap["kvinfo"] = state.get("kv_info", {})
        snap["_m"] = {k: v for k, v in m.items() if k.endswith(("_sum", "_count"))}
        snap["_b"] = {k: dict(v) for k, v in b.items()}
        hist.append(snap); state["snap"] = snap
        await asyncio.sleep(max(0.2, PERIOD - (time.time() - now)))


def public(s):
    return {k: v for k, v in s.items() if not k.startswith("_")}


async def status(req):
    h = [{k: s.get(k) for k in ("t", "prompt_tps", "gen_tps", "running", "waiting", "kv", "dec_req_tps", "ttft_p90")}
         for s in list(hist)[::2]]
    return web.json_response({"now": public(state["snap"]), "hist": h})


async def index(req):
    return web.FileResponse(os.path.join(HERE, "index.html"), headers={"Cache-Control": "no-store"})


async def start(app):
    app["task"] = asyncio.create_task(collect(app))

app = web.Application()
app.router.add_get("/", index); app.router.add_get("/status.json", status)
app.on_startup.append(start)
web.run_app(app, host="0.0.0.0", port=6008, access_log=None)
