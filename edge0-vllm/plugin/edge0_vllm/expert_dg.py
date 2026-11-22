"""Prefill routed experts through DeepGEMM grouped BF16 GEMMs, behind ``EDGE0_EXPERT_DG=1`` (default off).

Only for calls of >= EDGE0_EXPERT_DG_MIN_T tokens with every expert resident in the hot tier (no cold / staging /
CPU experts); everything else keeps the Marlin path. Equivalent to the Marlin W4A16 path: weights are decoded
exactly from the resident Marlin layout (E2M1 x E4M3 is exact in BF16; the per-expert fp32 global scale is applied
in fp32 after each GEMM), activations stay BF16, fp32 accumulation.

Per call: slots = hot_map[ids] -> vLLM moe_align_block_size(block 128, padded) gives the contiguous grouped layout
-> Triton permute (latent-group rows of xl into expert-sorted rows, inverse index) -> per slot chunk: decode the
chunk's w13 / w2 from the Marlin layout into a bounded scratch (or the fused decode-in-GEMM kernel when available),
grouped GEMM w13, SiLU*up x global scale, grouped GEMM w2 -> Triton combine into z [T, 8*1792] per latent group
(route weight x global scale, fp32). The first call of every layer is cross-checked against the Marlin path; a
layer whose relative difference exceeds EDGE0_EXPERT_DG_TOL stays on Marlin.
"""
from __future__ import annotations

import os
import sys

import torch
import triton
import triton.language as tl

ENABLED = os.environ.get("EDGE0_EXPERT_DG", "0") == "1"
MIN_T = int(os.environ.get("EDGE0_EXPERT_DG_MIN_T", "8192"))
CHUNKS = int(os.environ.get("EDGE0_EXPERT_DG_CHUNKS", "4"))
TOL = float(os.environ.get("EDGE0_EXPERT_DG_TOL", "2e-2"))
GLOBAL_TO_DG = 2.0 ** -126        # Marlin bf16 global scale = g * 2^119 / factor; DG decode is x 128 * factor
_state = {}                       # layer id -> "ok" | "off"
_deq = {}
_buf = {}


def _dequantizers(rows13, k13, rows2, k2, dev):
    key = (rows13, k13, rows2, k2)
    if key not in _deq:
        from . import marlin_nvfp4 as mn
        from .marlin_dq import MarlinDequant2
        _deq[key] = (MarlinDequant2(mn.repack_w13, rows13, k13, dev), MarlinDequant2(mn.repack_w2, rows2, k2, dev))
    return _deq[key]


@triton.jit
def _permute(xl_ptr, sid_ptr, ids_ptr, eg_ptr, a_ptr, inv_ptr, R, M, TOPK: tl.constexpr, G: tl.constexpr,
             L: tl.constexpr, BL: tl.constexpr, ROWS: tl.constexpr):
    for rr in tl.static_range(ROWS):
        i = tl.program_id(0) * ROWS + rr
        if i < M:
            r = tl.load(sid_ptr + i)
            if r < R:
                t = r // TOPK
                g = tl.load(eg_ptr + tl.load(ids_ptr + r))
                tl.store(inv_ptr + r, i)
                for c0 in tl.static_range(0, L, BL):
                    c = c0 + tl.arange(0, BL)
                    tl.store(a_ptr + i.to(tl.int64) * L + c, tl.load(xl_ptr + t.to(tl.int64) * (G * L) + g * L + c))


@triton.jit
def _act(h_ptr, mi_ptr, g_ptr, o_ptr, row0, N: tl.constexpr, BN: tl.constexpr):
    row = row0 + tl.program_id(0)
    s = tl.load(mi_ptr + row)
    if s >= 0:
        g = tl.load(g_ptr + s)
        for c0 in tl.static_range(0, N, BN):
            c = c0 + tl.arange(0, BN)
            gt = tl.load(h_ptr + row.to(tl.int64) * 2 * N + c).to(tl.float32) * g
            up = tl.load(h_ptr + row.to(tl.int64) * 2 * N + N + c).to(tl.float32) * g
            tl.store(o_ptr + row.to(tl.int64) * N + c, (gt / (1.0 + tl.exp(-gt)) * up).to(tl.bfloat16))


@triton.jit
def _combine(d2_ptr, inv_ptr, ids_ptr, slot_ptr, eg_ptr, w_ptr, g_ptr, z_ptr, TOPK: tl.constexpr, G: tl.constexpr,
             L: tl.constexpr, BL: tl.constexpr):
    t = tl.program_id(0)
    c = tl.program_id(1) * BL + tl.arange(0, BL)
    gi = tl.arange(0, G)
    acc = tl.zeros([G, BL], dtype=tl.float32)
    for j in tl.static_range(TOPK):
        r = t * TOPK + j
        i = tl.load(inv_ptr + r)
        grp = tl.load(eg_ptr + tl.load(ids_ptr + r))
        s = tl.load(w_ptr + r) * tl.load(g_ptr + tl.load(slot_ptr + r))
        v = s * tl.load(d2_ptr + i.to(tl.int64) * L + c).to(tl.float32)
        acc += tl.where(gi[:, None] == grp, v[None, :], 0.0)
    tl.store(z_ptr + t.to(tl.int64) * (G * L) + gi[:, None] * L + c[None, :], acc.to(tl.bfloat16))


def _get(name, shape, dtype, dev):
    b = _buf.get(name)
    n = 1
    for s in shape:
        n *= s
    if b is None or b.numel() < n or b.dtype != dtype:
        _buf[name] = b = torch.empty(n, dtype=dtype, device=dev)
    return b[:n].view(*shape)


def applies(pool, t: int, cpu) -> bool:
    return (ENABLED and t >= MIN_T and not torch.cuda.is_current_stream_capturing() and cpu is None and pool.n_cold == 0 and not getattr(pool, "n_stage", 0)
            and _state.get(id(pool)) != "off")


def forward(pool, expert_group, xl, ids, w, z_out, marlin_fn=None) -> bool:
    """Writes z_out [T, G*L]; returns False when the layer is disabled (caller then runs Marlin)."""
    import vllm.third_party.deep_gemm as dg
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
    tier = pool.hot
    dev = xl.device
    t, k = ids.shape
    R = t * k
    from .config import LATENT_DIM
    L = LATENT_DIM
    G = xl.shape[1] // L
    n_slots = pool.n_hot
    rows13, k13 = tier.w13.shape[2] // 2, tier.w13.shape[1] * 16       # Marlin w13 [S, K/16, 2N*2]
    rows2, k2 = tier.w2.shape[2] // 2, tier.w2.shape[1] * 16
    d13, d2q = _dequantizers(rows13, k13, rows2, k2, dev)
    ids_flat = ids.reshape(-1).contiguous()
    slots = pool.hot_map[ids_flat.long()].to(torch.int32).contiguous()
    w_flat = w.reshape(-1).float().contiguous()
    sid, eid, ntpp = moe_align_block_size(slots.view(-1, 1), 128, n_slots, None, pad_sorted_ids=True)
    nblk_all = eid.numel()
    eid_cpu = eid.to("cpu")
    M = int(ntpp.to("cpu").item())
    nblk = M // 128
    mi = torch.where(torch.arange(nblk_all, device=dev) < nblk, eid, -1).to(torch.int32).repeat_interleave(128)[:M]
    a = _get("a", (M, L), torch.bfloat16, dev)
    h1 = _get("h1", (M, rows13), torch.bfloat16, dev)
    h = _get("h", (M, rows13 // 2), torch.bfloat16, dev)
    inv = _get("inv", (R,), torch.int32, dev)
    _permute[(triton.cdiv(M, 8),)](xl, sid, ids_flat, expert_group, a, inv, R, M, TOPK=k, G=G, L=L, BL=256, ROWS=8)
    g13 = (tier.g13[:n_slots].float() * GLOBAL_TO_DG).contiguous()
    g2 = (tier.g2[:n_slots].float() * GLOBAL_TO_DG).contiguous()
    # slot chunks: rows are sorted by slot, so a chunk of slots is a contiguous row range (block granularity)
    blk_slot = eid_cpu[:nblk].tolist()
    per = (n_slots + CHUNKS - 1) // CHUNKS
    s13 = _get("s13", (per, rows13, k13), torch.bfloat16, dev)
    s2 = _get("s2", (per, rows2, k2), torch.bfloat16, dev)
    d2out = a                                                           # GEMM2 output reuses the input buffer
    b0 = 0
    for c in range(CHUNKS):
        lo, hi = c * per, min(n_slots, (c + 1) * per)
        b1 = b0
        while b1 < nblk and blk_slot[b1] < hi:
            b1 += 1
        if b1 > b0:
            d13(tier.w13[lo:hi], tier.s13[lo:hi], s13[:hi - lo])
            d2q(tier.w2[lo:hi], tier.s2[lo:hi], s2[:hi - lo])
            r0, r1 = b0 * 128, b1 * 128
            mic = (mi[r0:r1] - lo).contiguous()
            dg.m_grouped_bf16_gemm_nt_contiguous(a[r0:r1], s13[:hi - lo], h1[r0:r1], mic)
            _act[(r1 - r0,)](h1, mi, g13, h, r0, N=rows13 // 2, BN=128)
            dg.m_grouped_bf16_gemm_nt_contiguous(h[r0:r1], s2[:hi - lo], d2out[r0:r1], mic)
        b0 = b1
    _combine[(t, L // 256)](d2out, inv, ids_flat, slots, expert_group, w_flat, g2, z_out, TOPK=k, G=G, L=L, BL=256)
    key = id(pool)
    if key not in _state and marlin_fn is not None:
        ref = torch.empty_like(z_out)
        marlin_fn(ref)
        diff = ((z_out.float() - ref.float()).abs().max() / ref.float().abs().max().clamp_min(1e-30)).item()
        from vllm.logger import init_logger
        log = init_logger("vllm.edge0.expert_dg")
        if diff > TOL:
            _state[key] = "off"
            log.warning(f"edge0 expert DG: layer pool {key:x} differs from Marlin by {diff:.2e} > {TOL}; stays Marlin")
            z_out.copy_(ref)
        else:
            _state[key] = "ok"
            if sum(1 for v in _state.values() if v == "ok") in (1, 12, 24, 48):
                log.info(f"edge0 expert DG: {sum(1 for v in _state.values() if v == 'ok')} layers cross-checked vs "
                         f"Marlin, last max rel diff {diff:.2e}")
    return True
