"""Prefill (large-M) GEMM over raw Q8_0 weights with int8 activations on sm_90 (Triton, int8 tensor cores). v3.
x bf16 [M,K] -> per-32 int8 + fp32 scale (Q8_1-style). W = q int8 [N,K] * dw (per 32-K group).
Scales stored TRANSPOSED (dxT [G,M], dwT [G,N] fp32) so each group's scale vectors load contiguously.
BIAS: int32 accumulator pre-set to 0x4B400000 -> per-group result is exact as float by bitcast; the bias term
1.5*2^23 * sum_g sx*sw is subtracted once at the end."""
import torch, triton, triton.language as tl

@triton.jit
def _quant_act(x_ptr, xq_ptr, dxT_ptr, M, K, stride_xm, BM: tl.constexpr, GB: tl.constexpr):
    pid_m = tl.program_id(0); pid_g = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM); rg = pid_g * GB + tl.arange(0, GB); r32 = tl.arange(0, 32)
    G = K // 32
    msk = (rm[:, None, None] < M) & (rg[None, :, None] < G)
    offs = rm[:, None, None] * stride_xm + rg[None, :, None] * 32 + r32[None, None, :]
    x = tl.load(x_ptr + offs, mask=msk, other=0.0).to(tl.float32)
    d = tl.max(tl.abs(x), axis=2) / 127.0                                     # [BM, GB]
    inv = tl.where(d > 0, 1.0 / d, 0.0)
    q = tl.extra.cuda.libdevice.rint(x * inv[:, :, None])
    tl.store(xq_ptr + rm[:, None, None] * K + rg[None, :, None] * 32 + r32[None, None, :], q.to(tl.int8), mask=msk)
    tl.store(dxT_ptr + rg[None, :] * M + rm[:, None], d, mask=(rm[:, None] < M) & (rg[None, :] < G))

def quant_act(x, bm=32, gb=8):
    M, K = x.shape; G = K // 32
    xq = torch.empty((M, K), device=x.device, dtype=torch.int8)
    dxT = torch.empty((G, M), device=x.device, dtype=torch.float32)
    _quant_act[(triton.cdiv(M, bm), triton.cdiv(G, gb))](x, xq, dxT, M, K, x.stride(0), BM=bm, GB=gb)
    return xq, dxT

def prep_weight(q, dw):
    """q int8 [N,K], dw fp16/fp32 [N,K/32] -> (q, dwT fp32 [G,N])."""
    return q.contiguous(), dw.float().t().contiguous()

@triton.jit
def _i8gemm(xq_ptr, dxT_ptr, q_ptr, dwT_ptr, y_ptr, M, N, K,
            BM: tl.constexpr, BN: tl.constexpr, GPB: tl.constexpr, GM: tl.constexpr, BIAS: tl.constexpr):
    pid = tl.program_id(0)
    npm = tl.cdiv(M, BM); npn = tl.cdiv(N, BN)
    npg = GM * npn; gid = pid // npg; fm = gid * GM; gsz = min(npm - fm, GM)
    pid_m = fm + ((pid % npg) % gsz); pid_n = (pid % npg) // gsz
    rm = pid_m * BM + tl.arange(0, BM); rn = pid_n * BN + tl.arange(0, BN); r32 = tl.arange(0, 32)
    mm = rm < M; nm = rn < N
    G = K // 32
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    if BIAS:
        ssum = tl.zeros((BM, BN), dtype=tl.float32)
        bias = tl.full((BM, BN), 0x4B400000, dtype=tl.int32)
    for g0 in range(0, G, GPB):
        for j in tl.static_range(GPB):
            g = g0 + j
            a = tl.load(xq_ptr + rm[:, None] * K + (g * 32 + r32)[None, :], mask=mm[:, None], other=0)
            b = tl.load(q_ptr + rn[:, None] * K + (g * 32 + r32)[None, :], mask=nm[:, None], other=0)
            sx = tl.load(dxT_ptr + g * M + rm, mask=mm, other=0.0)
            sw = tl.load(dwT_ptr + g * N + rn, mask=nm, other=0.0)
            if BIAS:
                s = sx[:, None] * sw[None, :]
                part = tl.dot(a, tl.trans(b), acc=bias, out_dtype=tl.int32)
                acc = tl.fma(part.to(tl.float32, bitcast=True), s, acc)
                ssum += s
            else:
                part = tl.dot(a, tl.trans(b), out_dtype=tl.int32)
                acc = tl.fma(part.to(tl.float32), sx[:, None] * sw[None, :], acc)
    if BIAS:
        acc = acc - 12582912.0 * ssum
    tl.store(y_ptr + rm[:, None] * N + rn[None, :], acc.to(tl.bfloat16), mask=mm[:, None] & nm[None, :])

def i8gemm(xq, dxT, q, dwT, cfg):
    M, K = xq.shape; N = q.shape[0]
    y = torch.empty((M, N), device=xq.device, dtype=torch.bfloat16)
    grid = (triton.cdiv(M, cfg["BM"]) * triton.cdiv(N, cfg["BN"]),)
    _i8gemm[grid](xq, dxT, q, dwT, y, M, N, K, BM=cfg["BM"], BN=cfg["BN"], GPB=cfg["GPB"], GM=8, BIAS=cfg.get("BIAS", False),
                  num_warps=cfg["nw"], num_stages=cfg["ns"])
    return y
