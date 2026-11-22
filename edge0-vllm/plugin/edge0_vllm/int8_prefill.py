"""INT8 prefill path for the Q8_0 dense linears (H20 / sm_90), behind ``EDGE0_INT8_PREFILL=1`` (default off).

Loading: besides the BF16 weight (decode path, unchanged), each Q8_0 linear keeps its exact Q8_0 content: ``edge0_wq``
int8 [N, K] and the fp16 block scales as fp32, transposed to ``edge0_swT`` [K/32, N] after loading. Both shadows are
filled by vLLM's own weight loader (same shard slicing as the BF16 weight), so fused linears stay consistent.

Forward: when a step carries at least ``EDGE0_INT8_MIN_M`` rows (default 1024; CUDA graphs only cover <= 128 rows),
the prefill rows go through per-token-per-32 int8 activation quantization + the DeepGEMM-derived INT8 x INT8 GEMM
with per-32 K-group promotion (dgi8/i8g32). Rows of decode requests (they come first: vLLM reorders decodes ahead of
prefills, GDN reorder threshold = 1 + num_spec) and the <=3 tail rows the kernel cannot take (M % 4) stay on the BF16
weight, so decode tokens are computed exactly as before. Anything the kernel cannot run (K % 128, N % 64) stays BF16.
"""
from __future__ import annotations

import os
import sys

import torch

ENABLED = os.environ.get("EDGE0_INT8_PREFILL", "0") == "1"
MIN_M = int(os.environ.get("EDGE0_INT8_MIN_M", "1024"))
CFG = int(os.environ.get("EDGE0_INT8_CFG", "1"))
W8_DECODE = ENABLED and os.environ.get("EDGE0_W8_DECODE", "0") == "1"     # Marlin W8A16 on the exact Q8_0 for small M
ND_LOG = int(os.environ.get("EDGE0_INT8_ND_LOG", "20"))                   # log the decode-row split of the first N steps
MIN_NK = int(float(os.environ.get("EDGE0_INT8_MIN_NK", "0")))           # no shadow for linears with N*K below this
SHADOWS = {"layers": 0, "bytes": 0, "skipped_small": 0}
DGI8_DIR = os.environ.get("EDGE0_DGI8_DIR", "/root/autodl-tmp/dgi8")
I8GEMM_DIR = os.environ.get("EDGE0_I8GEMM_DIR", "/root/autodl-tmp")

_gemm = None
_quant = None
_warned = set()
CALLS = {"int8": 0, "bf16_rows": 0}
_nd_logged = 0


def _load():
    global _gemm, _quant
    if _gemm is None:
        for d in (DGI8_DIR, I8GEMM_DIR):
            if d not in sys.path:
                sys.path.insert(0, d)
        import i8g32  # noqa: E402  (DeepGEMM-derived kernel, build cached in DGI8_DIR/build)
        from i8gemm import quant_act  # noqa: E402  (Triton per-token per-32 int8 quantization -> xq, sxT [K/32, M])
        _gemm, _quant = i8g32.gemm, quant_act
    return _gemm, _quant


def _warn_once(key, msg):
    if key not in _warned:
        _warned.add(key)
        from vllm.logger import init_logger
        init_logger("vllm.edge0.int8").warning(msg)


def add_shadows(layer, weight: torch.nn.Parameter) -> None:
    """Called right after the stock create_weights: int8 + fp32-scale shadows with the weight's slicing attrs."""
    from vllm.model_executor.utils import set_weight_attrs
    n, k = weight.shape
    if k % 32:
        return
    if n * k < MIN_NK:                                   # small linears: little prefill time, INT8 gain shrinks
        SHADOWS["skipped_small"] += 1
        return
    SHADOWS["layers"] += 1; SHADOWS["bytes"] += n * k + n * (k // 32) * 4
    tq = torch.empty(n, k, dtype=torch.int8, device=weight.device)
    td = torch.empty(n, k // 32, dtype=torch.float32, device=weight.device)
    from vllm.model_executor.parameter import BasevLLMParameter, ModelWeightParameter
    if isinstance(weight, BasevLLMParameter):
        # vLLM's v2 loaders call param.load_merged_column_weight / load_qkv_weight / ...: same parameter class
        wq = ModelWeightParameter(data=tq, input_dim=weight.input_dim, output_dim=weight.output_dim,
                                  weight_loader=weight.weight_loader)
        wd = ModelWeightParameter(data=td, input_dim=weight.input_dim, output_dim=weight.output_dim,
                                  weight_loader=weight.weight_loader)
    else:
        wq = torch.nn.Parameter(tq, requires_grad=False); wd = torch.nn.Parameter(td, requires_grad=False)
        attrs = {a: getattr(weight, a) for a in ("input_dim", "output_dim") if hasattr(weight, a)}
        set_weight_attrs(wq, attrs); set_weight_attrs(wd, attrs)
    layer.register_parameter("edge0_wq", wq)
    layer.register_parameter("edge0_wd", wd)
    weight.edge0_shadow = (wq, wd)


def load_shadows(param, blocks: torch.Tensor, loader, shard_id, args, kwargs) -> None:
    """blocks uint8 [n, K/32, 34] -> the int8 / scale shadows through vLLM's own (unwrapped) loader."""
    wq, wd = param.edge0_shadow
    n, nb, _ = blocks.shape
    b = blocks.to(wq.device)
    q = b[..., 2:].contiguous().view(torch.int8).reshape(n, nb * 32)
    d = b[..., :2].contiguous().view(torch.float16).reshape(n, nb).float()
    if shard_id is not None:
        q.shard_id = shard_id; d.shard_id = shard_id
    loader(wq, q, *args, **kwargs)
    loader(wd, d, *args, **kwargs)


def finalize(layer) -> None:
    """After loading: swT = scales transposed [K/32, N] fp32; drop the [N, K/32] copy. Disable if shapes unsupported."""
    if not hasattr(layer, "edge0_wd"):
        return
    n, k = layer.edge0_wq.shape
    if k % 128 or n % 64:
        _warn_once(("shape", n, k), f"edge0 int8 prefill: unsupported linear shape N={n} K={k}, stays BF16")
        del layer.edge0_wq, layer.edge0_wd
        return
    # the shadows must reproduce the BF16 weight bit for bit (same fp32 q*d, RNE to bf16): catches shards that never
    # reached the shadow loader (torch.empty garbage) and wrong fused-shard offsets
    w = layer.weight.data
    if w.dtype == torch.bfloat16 and tuple(w.shape) == (n, k):
        bad = 0
        for r0 in range(0, n, 4096):
            r1 = min(n, r0 + 4096)
            ref = (layer.edge0_wq.data[r0:r1].float().view(r1 - r0, k // 32, 32)
                   * layer.edge0_wd.data[r0:r1, :, None]).view(r1 - r0, k).to(torch.bfloat16)
            bad += int((ref.view(torch.int16) != w[r0:r1].view(torch.int16)).sum())
        if bad:
            _warn_once(("verify", n, k), f"edge0 int8 prefill: shadow != BF16 weight in {bad} elements (N={n} K={k}); "
                                          "layer stays BF16")
            CALLS["verify_fail"] = CALLS.get("verify_fail", 0) + 1
            del layer.edge0_wq, layer.edge0_wd
            return
        CALLS["verified"] = CALLS.get("verified", 0) + 1
        if CALLS["verified"] in (1, 50, 100, 150, 200) or CALLS["verified"] == SHADOWS["layers"]:
            from vllm.logger import init_logger
            init_logger("vllm.edge0.int8").info(f"edge0 int8 prefill: {CALLS['verified']} linears verified bit-exact "
                                                f"(shadow == BF16 weight), failures {CALLS.get('verify_fail', 0)}; shadows {SHADOWS['layers']} layers "
                                                f"{SHADOWS['bytes'] / 2**30:.2f} GiB, skipped small {SHADOWS['skipped_small']}")
    layer.edge0_swT = layer.edge0_wd.data.t().contiguous()
    layer.edge0_wq.data = layer.edge0_wq.data.contiguous()
    if W8_DECODE:
        _build_marlin(layer)
    del layer.edge0_wd


def _build_marlin(layer) -> None:
    """Marlin W8A16 copy of the exact Q8_0 (uint8b128 = q + 128, group 32, bf16 scales); frees the BF16 weight."""
    import vllm._custom_ops as ops
    from vllm.model_executor.layers.quantization.utils.marlin_utils import (
        marlin_permute_scales, marlin_make_workspace_new, marlin_make_empty)
    n, k = layer.edge0_wq.shape
    u = (layer.edge0_wq.data.to(torch.int32) + 128).t().contiguous().view(k // 4, 4, n)
    packed = (u[:, 0] | (u[:, 1] << 8) | (u[:, 2] << 16) | (u[:, 3] << 24)).contiguous()
    del u
    layer.edge0_mq = ops.gptq_marlin_repack(b_q_weight=packed, size_k=k, size_n=n, num_bits=8)
    del packed
    layer.edge0_ms = marlin_permute_scales(layer.edge0_wd.data.t().contiguous().to(torch.bfloat16), k, n, 32)
    dev = layer.edge0_wq.device
    global _MARLIN_WS, _MARLIN_ZP
    if _MARLIN_WS is None:
        _MARLIN_WS = marlin_make_workspace_new(dev); _MARLIN_ZP = marlin_make_empty(dev)
    layer.weight.data = torch.empty(0, dtype=layer.weight.dtype, device=dev)       # BF16 copy no longer needed
    layer.edge0_n, layer.edge0_k = n, k
    torch.cuda.empty_cache()


_MARLIN_WS = None
_MARLIN_ZP = None


def _marlin_linear(layer, x):
    from vllm.scalar_type import scalar_types
    from vllm.model_executor.layers.quantization.utils.marlin_utils import apply_gptq_marlin_linear
    return apply_gptq_marlin_linear(x, layer.edge0_mq, layer.edge0_ms, _MARLIN_ZP, _MARLIN_WS, scalar_types.uint8b128,
                                    layer.edge0_n, layer.edge0_k)


def _num_decode_rows():
    """Decode-token rows at the head of this step's batch, or None when that cannot be established (-> the whole
    step stays BF16). From GDN metadata: num_decode_tokens + num_spec_decode_tokens, checked for consistency
    (counts add up to num_actual_tokens; every spec / non-spec decode token index lies inside [0, nd))."""
    try:
        from vllm.forward_context import get_forward_context
        ctx = get_forward_context()
    except Exception:
        return None
    if hasattr(ctx, "_edge0_nd"):
        return ctx._edge0_nd
    nd = None; why = "no GDN metadata"
    md = ctx.attn_metadata
    for m in (md if isinstance(md, list) else [md]):
        if not isinstance(m, dict):
            continue
        for v in m.values():
            if not (hasattr(v, "num_spec_decode_tokens") and hasattr(v, "num_decode_tokens")):
                continue
            n_dec, n_spec = int(v.num_decode_tokens), int(v.num_spec_decode_tokens)
            cand = n_dec + n_spec
            if n_dec + n_spec + int(v.num_prefill_tokens) != int(v.num_actual_tokens):
                why = "GDN token counts do not add up"; break
            ok = True
            si = getattr(v, "spec_token_indx", None)
            if n_spec and si is not None:
                s_cpu = si[:n_spec].to("cpu")
                ok &= bool(s_cpu.numel() == n_spec and int(s_cpu.min()) >= 0 and int(s_cpu.max()) < cand)
            ni = getattr(v, "non_spec_token_indx", None)
            if n_dec and ni is not None:
                n_cpu = ni[:n_dec].to("cpu")
                ok &= bool(int(n_cpu.min()) >= 0 and int(n_cpu.max()) < cand)
            if ok:
                nd = cand
            else:
                why = "decode tokens are not at the head of the batch"
            break
        break
    global _nd_logged
    if nd is None:
        if md is not None:
            _warn_once(("nd", why), f"edge0 int8 prefill: {why}; such steps stay BF16")
        CALLS["bf16_steps"] = CALLS.get("bf16_steps", 0) + 1
    elif nd > 0 and _nd_logged < ND_LOG:
        _nd_logged += 1
        from vllm.logger import init_logger
        init_logger("vllm.edge0.int8").info(f"edge0 int8 prefill: mixed step, decode rows = {nd} (head of batch, verified)")
    try:
        ctx._edge0_nd = nd
    except Exception:
        pass
    return nd


def apply(layer, x: torch.Tensor, bias, base_apply):
    """Linear forward with the int8 prefill path; falls back to base_apply (BF16) where not applicable."""
    if W8_DECODE and hasattr(layer, "edge0_mq"):
        orig = base_apply

        def base_apply(l, xx, b, _o=orig):                   # decode / small M / split rows: Marlin W8A16
            y = _marlin_linear(l, xx)
            return y if b is None else y + b
    if not (ENABLED and hasattr(layer, "edge0_swT") and x.dim() == 2 and x.shape[0] >= MIN_M and bias is None):
        return base_apply(layer, x, bias)
    if torch.cuda.is_current_stream_capturing():          # never bake a step-dependent split into a CUDA graph
        return base_apply(layer, x, bias)
    m = x.shape[0]
    nd = _num_decode_rows()
    if nd is None:
        return base_apply(layer, x, bias)
    nd = min(nd, m)
    p = (m - nd) // 4 * 4                                   # int8 rows [nd, nd + p)
    if p < MIN_M // 2:
        return base_apply(layer, x, bias)
    gemm, quant = _load()
    n = layer.edge0_wq.shape[0]
    if nd == 0 and p == m:                                  # pure prefill step: no copies
        xq, sxT = quant(x if x.is_contiguous() else x.contiguous())
        CALLS["int8"] += 1
        return gemm(xq, sxT, layer.edge0_wq, layer.edge0_swT, CFG)
    out = torch.empty(m, n, dtype=x.dtype, device=x.device)
    xp = x[nd:nd + p]
    if not xp.is_contiguous():
        xp = xp.contiguous()
    xq, sxT = quant(xp)
    out[nd:nd + p] = gemm(xq, sxT, layer.edge0_wq, layer.edge0_swT, CFG)
    CALLS["int8"] += 1
    if nd:
        out[:nd] = base_apply(layer, x[:nd], None)
    if nd + p < m:
        out[nd + p:] = base_apply(layer, x[nd + p:], None)
    if nd or nd + p < m:
        CALLS["bf16_rows"] += m - p
    return out
