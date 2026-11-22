# vllm-inference-edge0-h20

Production serving stack for **Edge0-145B-NVFP4** (latent MoE, 48 layers = 36 Gated-DeltaNet + 12 QSA attention) on
**one NVIDIA H20 96 GB** (sm_90): vLLM 0.34 + a patched [edge0-vllm](https://github.com/andynoodles/edge0-vllm) plugin,
DFlash2 speculative decoding (k=3), FP8 KV cache, 256K context.

## Results

All numbers measured on one H20 with the configuration in `deploy/serve.env` and `deploy/sched.json`.

**Capacity**

| | value |
|---|---|
| KV pool | 1,149,754 tokens = **4.39 full 256K sessions** |
| 4 concurrent 247K-254K-token sessions | all complete, 0 preemptions, peak KV use 49% |
| Concurrency policy | 8 running + 8 queued, the 17th request gets HTTP 429 |

**Mixed load (8 closed-loop clients, ~46K-token prompts, ~1K-token replies)**

| scheduler | total tok/s | per-request decode p10 / p50 | max TTFT |
|---|---:|---:|---:|
| stock vLLM scheduling | 5712 | 15.2 / 18.2 | – |
| **this stack (decode floor 50 tok/s, aging 25 s)** | **4591** | **47.4 / 58.2** | 75 s |

The latency-aware scheduler keeps every running request near 50 tok/s while long prefills run; prompts older than
25 s are served oldest-first, so no prompt starves (the first version without aging left 51K-55K prompts waiting up to
447 s).

**Prefix caching (GPU + 40 GiB host-RAM tier, hits every 3200 tokens)**

| | cold | cached |
|---|---:|---:|
| 79K-token prompt + one more turn | 13.2 s | **0.68 s** |
| agent loop, 3 conversations x 5 turns (+2K tokens per turn) | 7.9-9.1 s | 0.44-2.2 s, every turn hits |
| 110K-token prompt after eviction from the GPU (served from host RAM) | ~17 s | 1.67 s |

Cached vs forced-cold (random `cache_salt`) over 10 turns: no NaN, first-token log-prob difference <= 0.008
(cold-vs-cold noise: 0.0003).

**Prefill / decode**

| | value |
|---|---|
| 56K-token prefill, INT8 dense GEMMs | 8.56 s (BF16: 10.36 s) |
| single-stream decode, greedy | 173-176 tok/s |
| decode at 254K context, single stream | 165-224 tok/s |

**Tool calling**: OpenAI-style `tool_calls` (Qwen3-Coder XML format, `qwen3_coder` parser) and separated reasoning
(`qwen3` parser) verified end to end.

## What's inside

Only what the production server runs.

| path | content |
|---|---|
| `edge0-vllm/` | the edge0-vllm plugin (MIT, Andy Chen) as deployed here, plus its checkpoint converter (`convert/`) |
| `vllm-patches/` | changes to the installed vLLM 0.34: `qwen38_sched.py` (latency-aware prefill scheduler, hot-reloaded `sched.json`), `scheduler.py.diff` (scheduler hooks), `kv_cache_utils.py.diff` (per-group KV logging) |
| `kernels/dgi8/` | INT8 GEMM for prefill (DeepGEMM sm90 1d2d with s8 WGMMA, per-32 promotion; exact Q8_0 shadows of the BF16 dense weights) and the Triton activation quantizer |
| `deploy/` | `serve_h20.sh`, `serve.env`, `restart_serve.sh`, `sched.json`, authenticated gateway (:6006, in-flight cap), read-only monitor panel (:6008) |

Plugin changes on top of edge0-vllm (`edge0-vllm/plugin/edge0_vllm/`): `int8_prefill.py` (INT8 prefill path with
bit-verified shadows), `qsa_ckey.py` (compressed-key cache block sizing), vLLM 0.34 port fixes, and a `memfd_create`
shim in `__init__.py` for vLLM's native CPU offload on Pythons built without it.

Usage: [docs/USAGE.md](docs/USAGE.md).

## License

`edge0-vllm/` keeps its MIT license (`edge0-vllm/LICENSE`). Everything else is Apache-2.0 (`LICENSE`).
