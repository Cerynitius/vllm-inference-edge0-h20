#!/bin/bash
# Edge0-145B-NVFP4 on one H20 (sm_90) via vLLM 0.33 + edge0-vllm plugin, native (no docker).
# All 512x48 experts resident in VRAM (no hot/cold tiers, no CPU experts); Q8_0 dense -> BF16 (b12x is sm_12x only).
cd /root/autodl-tmp
export CUDA_HOME=/root/miniconda3/lib/python3.12/site-packages/nvidia/cu13
export PATH=/root/miniconda3/bin:$CUDA_HOME/bin:$PATH
export HF_HUB_OFFLINE=1 VLLM_ENGINE_READY_TIMEOUT_S=7200 TORCH_DIST_USE_NCCL2=0 VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=512
export EDGE0_EXPERT_VRAM_GIB=${EDGE0_EXPERT_VRAM_GIB:-46} EDGE0_PLACEMENT=profile EDGE0_DENSE=bf16
export EDGE0_CPU_EXPERTS=0 EDGE0_EMBED_HOST=0 EDGE0_SPLIT=0 EDGE0_MOE_IMPL=marlin EDGE0_TRACE=0 EDGE0_PLE_IO=vllm
export EDGE0_COLD_ALLOC=host_register
export FLASHINFER_EXTRA_CUDAFLAGS="-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK" FLASHINFER_EXTRA_CFLAGS="-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK" FLASHINFER_EXTRA_LDFLAGS="-L/root/autodl-tmp/cudalib"   # pip nvcc 13.5 vs CUDA 13.0 headers; libcudart.so symlink
export VLLM_USE_FLASHINFER_SAMPLER=${VLLM_USE_FLASHINFER_SAMPLER:-0}   # FlashInfer JIT: pip nvcc vs bundled CCCL headers mismatch
MODEL=${MODEL:-/root/autodl-tmp/Edge0-145B-vllm}
ARGS=(--served-model-name edge0_145b --host 0.0.0.0 --port ${PORT:-8125}
  --quantization edge0 --dtype bfloat16
  --max-model-len ${MAX_MODEL_LEN:-65536} --max-num-seqs ${MAX_SEQS:-16} --max-num-batched-tokens ${MAX_BATCHED:-4096}
  --gpu-memory-utilization ${GPU_UTIL:-0.92} --mamba-ssm-cache-dtype ${SSM_DTYPE:-float32} --kv-cache-dtype ${KV_DTYPE:-auto}
  --engram-config '{"cpu_offload": true, "disk_offload": false}'
  --generation-config auto)
[ -n "${SPEC:-}" ] && ARGS+=(--speculative-config "$SPEC")
[ -n "${PROF:-}" ] && ARGS+=(--profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$PROF\"}")
[ "${EAGER:-0}" = 1 ] && ARGS+=(--enforce-eager)
[ "${ASYNC:-0}" = 1 ] && ARGS+=(--async-scheduling)
[ "${NOPC:-0}" = 1 ] && ARGS+=(--no-enable-prefix-caching)
[ "${TOOLS:-0}" = 1 ] && ARGS+=(--enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3)
[ -n "${PREFIX_UNIT:-}" ] && ARGS+=(--prefix-match-unit ${PREFIX_UNIT})
[ -n "${KV_OFFLOAD_GB:-}" ] && ARGS+=(--kv-offloading-size ${KV_OFFLOAD_GB} --kv-offloading-backend native)
exec vllm serve "$MODEL" "${ARGS[@]}" "$@"
