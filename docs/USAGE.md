# Usage

The stack runs from one working directory, `ROOT` (the scripts use `/root/autodl-tmp`; edit the paths in
`deploy/*.sh`, `deploy/serve.env`, `deploy/gateway.py` and `deploy/panel/panel.py` if yours differs).

## Requirements

- 1 x NVIDIA H20 96 GB (sm_90), 150 GiB host RAM or more (64 GiB of it is the pinned PLE table, 40 GiB the KV offload tier)
- Python 3.12, `vllm==0.34.0` with its torch (CUDA 13 wheels, `nvidia/cu13` toolkit inside site-packages)
- Edge0-145B converted for vLLM (`edge0-vllm/convert/`) at `ROOT/Edge0-145B-vllm`
- DFlash2 drafter at `ROOT/Qwen3.8-Flash-Next-DFlash2`

## Install

```bash
ROOT=/root/autodl-tmp
pip install -e edge0-vllm/plugin

# vLLM patches
V=$(python -c 'import vllm, os; print(os.path.dirname(vllm.__file__))')
cp vllm-patches/qwen38_sched.py $V/v1/core/sched/qwen38_sched.py
patch $V/v1/core/sched/scheduler.py < vllm-patches/scheduler.py.diff
patch $V/v1/core/kv_cache_utils.py  < vllm-patches/kv_cache_utils.py.diff

# kernels and deployment files
cp -r kernels/dgi8 $ROOT/dgi8 && cp kernels/dgi8/i8gemm.py $ROOT/
mkdir -p $ROOT/dgnvcc && cp deploy/dgnvcc-nvcc $ROOT/dgnvcc/nvcc && chmod +x $ROOT/dgnvcc/nvcc
cp deploy/serve_h20.sh deploy/restart_serve.sh deploy/serve.env deploy/sched.json deploy/dropcache.py $ROOT/
cp deploy/gateway.py deploy/gateway_keep.sh deploy/panel_keep.sh $ROOT/ && cp -r deploy/panel $ROOT/
python -c "import secrets; print('sk-' + secrets.token_urlsafe(24))" > $ROOT/gateway.key && chmod 600 $ROOT/gateway.key
```

## Run

```bash
cd $ROOT
bash restart_serve.sh                                     # stops any running server, starts with serve.env (8-12 min to load)
nohup setsid bash gateway_keep.sh >/dev/null 2>&1 &       # :6006, API key required
nohup setsid bash panel_keep.sh   >/dev/null 2>&1 &       # :6008, read-only monitor
```

Endpoints (OpenAI-compatible, model `edge0_145b`): `POST /v1/chat/completions`, `POST /v1/completions` on `:6006`
with `Authorization: Bearer $(cat gateway.key)`. `GET /health` needs no key; `GET /gateway/stats` shows in-flight
requests. vLLM itself listens on `127.0.0.1:8125`.

The gateway admits 16 generation requests in flight (vLLM runs 8, 8 wait); the next one gets `429` with
`Retry-After: 10`. Override the cap by writing a number to `ROOT/gateway.max_inflight`.

## serve.env

| variable | value | meaning |
|---|---|---|
| `KV_DTYPE` | `fp8_e4m3` | KV cache dtype |
| `SPEC` | DFlash2, k=3 | speculative decoding config (JSON) |
| `MAX_MODEL_LEN` | 262144 | context length |
| `MAX_BATCHED` | 8192 | tokens per step |
| `MAX_SEQS` | 8 | running requests |
| `GPU_UTIL` | 0.97 | `--gpu-memory-utilization` |
| `ASYNC` | 1 | async scheduling |
| `NOPC` | unset | set to 1 to disable prefix caching |
| `KV_OFFLOAD_GB` | 40 | host-RAM KV offload tier (GiB); size it from the container memory limit, not `free` |
| `TOOLS` | 1 | `--tool-call-parser qwen3_coder --reasoning-parser qwen3` |
| `EDGE0_INT8_PREFILL` / `EDGE0_INT8_MIN_NK` | 1 / 8000000 | INT8 dense GEMMs for prefill rows, layers with N*K above the threshold |
| `EDGE0_QSA_CKEY_FILL` / `EDGE0_QSA_CKEY_MAXF` | 1 / 1 | compressed-key cache block sizing; MAXF=1 keeps every group at 3200-token blocks (prefix hits every 3200 tokens) |
| `VLLM_USE_FLASHINFER_SAMPLER` | 1 | FlashInfer top-k/top-p sampler |
| `DG_JIT_NVCC_COMPILER` | `ROOT/dgnvcc/nvcc` | nvcc wrapper for DeepGEMM JIT |
| `QWEN38_SCHED_CONF` | `ROOT/sched.json` | scheduler config, hot-reloaded |

## sched.json (hot reload, no restart)

```json
{"ON": true, "C_LIN_US": 141, "C_ATT_NS": 0.87, "T_SOLO_MS": 0, "T_ADD_MS": 1200, "DEC_TAU": 2.4,
 "DEC_FLOOR": 50, "DEC_WINDOW": 4.0, "AGE_S": 25, "AGE_LIFT": 0, "ALIGN": 3200}
```

| key | meaning |
|---|---|
| `ON` | `false` = stock vLLM scheduling |
| `DEC_FLOOR`, `DEC_WINDOW` | hold prefill chunks while decoding requests got less than `DEC_FLOOR` tok/s over the last `DEC_WINDOW` s |
| `DEC_TAU` | expected accepted tokens per decode step |
| `T_ADD_MS`, `C_LIN_US`, `C_ATT_NS` | prefill time budget per step and its cost model |
| `AGE_S` | prompts waiting longer than this are prefilled oldest first |
| `AGE_LIFT` | 1 = aged prompts also lift the decode floor (not recommended) |
| `ALIGN` | round cut-short prefill chunks to this many tokens (keep equal to the 3200-token block for prefix caching) |
