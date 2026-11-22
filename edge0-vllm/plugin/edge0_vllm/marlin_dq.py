"""Dequantize NVFP4 experts straight from the Marlin layout (what the plugin keeps resident) to BF16 [E, rows, K].

out[e, n, k] = E2M1(code) * H(sbyte)  with H(b) = fp16 from bits (b << 7)  ==  e4m3_scale * 128 * factor  (exact),
so  true weight = out * (g_orig / (128 * factor)) = out * marlin_global_scale  (vLLM's nvfp4_marlin_process_global_scale
followed by /factor is exactly g_orig / 2^7 ... see note below; we take the per-expert fp32 multiplier from a calibration
against the raw-layout dequant so no assumption is baked in).

Position maps (per tensor shape, shared by all experts):
  weights: gptq_marlin_repack is a CUDA op -> recovered with 6 probe tensors whose nibble = 4-bit digit of the element
           index (22 bits needed for 1280*1792).
  scales : process_scales = transpose/reshape + marlin_permute_scales + view(-1,4)[:, [0,2,1,3]] + high byte of fp16 ->
           replayed on an index tensor (pure index ops)."""
import torch, triton, triton.language as tl
from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_permute_scales

G = 16


def weight_map(repack, rows, K, dev):
    """inv[n*K + k] = nibble index (word*8 + j) in the Marlin int32 buffer of the logical element (n, k)."""
    n_el = rows * K
    idx = torch.arange(n_el, device=dev, dtype=torch.int64)
    src = torch.zeros(n_el, device=dev, dtype=torch.int64)
    for p in range(6):
        d = ((idx >> (4 * p)) & 15).to(torch.uint8).view(rows, K)
        packed = (d[:, 0::2] | (d[:, 1::2] << 4)).contiguous()                       # ModelOpt: lo nibble = even k
        mw = repack(packed).contiguous().view(-1)                                     # int32 words
        nib = torch.stack([(mw >> (4 * j)) & 15 for j in range(8)], dim=-1).reshape(-1).to(torch.int64)
        src |= nib << (4 * p)
    inv = torch.empty(n_el, device=dev, dtype=torch.int64)
    inv[src] = torch.arange(n_el, device=dev, dtype=torch.int64)
    assert torch.equal(torch.sort(src).values, idx), "weight probe map is not a permutation"
    return inv.to(torch.int32)


def scale_map(rows, K, dev):
    """sinv[n*(K/16) + g] = byte index in the Marlin fp8 scale buffer [K/16, rows] of logical scale (n, g)."""
    kg = K // G
    idx = torch.arange(rows * kg, device=dev, dtype=torch.int64).view(1, rows, kg)    # [E=1, size_n, size_k/16]
    s = idx.transpose(1, 2).contiguous().reshape(kg, rows)
    s = marlin_permute_scales(s=s, size_k=K, size_n=rows, group_size=G)
    s = s.reshape(-1, 4)[:, [0, 2, 1, 3]].reshape(kg, rows).reshape(-1)              # output position -> logical
    sinv = torch.empty_like(s); sinv[s] = torch.arange(s.numel(), device=dev, dtype=torch.int64)
    return sinv.to(torch.int32)


@triton.jit
def _e2m1(q):
    mag = q & 7; e = mag >> 1; m = (mag & 1).to(tl.float32)
    v = tl.where(e == 0, m * 0.5, tl.exp2((e - 1).to(tl.float32)) * (1.0 + 0.5 * m))
    return tl.where((q & 8) != 0, -v, v)


@triton.jit
def _mdq_kernel(w_ptr, s_ptr, winv_ptr, sinv_ptr, o_ptr, WN, SN, RK, KG, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    e = tl.program_id(1)
    nb = K // BK
    n = (tl.program_id(0) // nb) * BN + tl.arange(0, BN)[:, None]
    k = (tl.program_id(0) % nb) * BK + tl.arange(0, BK)[None, :]
    i = n * K + k                                                   # logical element index
    q = tl.load(winv_ptr + i)
    word = tl.load(w_ptr + e.to(tl.int64) * WN + (q >> 3))
    code = (word >> ((q & 7) * 4)) & 15
    sp = tl.load(sinv_ptr + n * KG + k // 16)
    sb = tl.load(s_ptr + e.to(tl.int64) * SN + sp).to(tl.int32)
    h = (sb << 7).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
    tl.store(o_ptr + e.to(tl.int64) * RK + i, (_e2m1(code) * h).to(tl.bfloat16))


class MarlinDequant:
    def __init__(self, repack, rows, K, dev):
        self.rows, self.K = rows, K
        self.winv = weight_map(repack, rows, K, dev)
        self.sinv = scale_map(rows, K, dev)

    def __call__(self, wm, sm, out):
        """wm: Marlin int32 [E, ...]; sm: Marlin fp8 scales [E, K/16, rows]; out: bf16 [E, rows, K]."""
        E = wm.shape[0]; RK = self.rows * self.K
        BN, BK = 64, 64
        _mdq_kernel[((self.rows // BN) * (self.K // BK), E)](wm, sm.view(torch.uint8), self.winv, self.sinv, out,
                                    wm[0].numel(), sm[0].numel(), RK, self.K // G, K=self.K, BN=BN, BK=BK, num_warps=4)
        return out


# ---- v2: Marlin's permutation repeats per 16(k) x 64(n) tile -> one tile's local table (L1-resident) + tile offsets
@triton.jit
def _mdq2_kernel(w_ptr, s_ptr, lw_ptr, ls_ptr, o_ptr, WN, SN, RK, ROWS: tl.constexpr, K: tl.constexpr,
                 WTN, WTK, STN, STK):
    e = tl.program_id(1)
    nkb = K // 64
    nt = tl.program_id(0) // nkb
    kb = tl.program_id(0) % nkb
    nl = tl.arange(0, 64)[:, None]
    kk = tl.arange(0, 64)[None, :]
    kt = kb * 4 + kk // 16
    kl = kk % 16
    q = tl.load(lw_ptr + nl * 16 + kl) + nt * WTN + kt * WTK          # nibble index in the expert's Marlin buffer
    word = tl.load(w_ptr + e.to(tl.int64) * WN + (q >> 3))
    code = (word >> ((q & 7) * 4)) & 15
    sp = tl.load(ls_ptr + nl) + nt * STN + kt * STK                     # scale byte index (group 16 == k-tile)
    sb = tl.load(s_ptr + e.to(tl.int64) * SN + sp).to(tl.int32)
    h = (sb << 7).to(tl.int16).to(tl.float16, bitcast=True).to(tl.float32)
    n = nt * 64 + nl
    k = kb * 64 + kk
    tl.store(o_ptr + e.to(tl.int64) * RK + n * K + k, (_e2m1(code) * h).to(tl.bfloat16))


class MarlinDequant2(MarlinDequant):
    """Same output as MarlinDequant, from a 1-tile table: asserts the full maps are tile-periodic + linear."""
    def __init__(self, repack, rows, K, dev):
        super().__init__(repack, rows, K, dev)
        kg = K // G
        winv = self.winv.view(rows, K).long(); sinv = self.sinv.view(rows, kg).long()
        lw = winv[:64, :16]
        wtn = int(winv[64, 0] - winv[0, 0]); wtk = int(winv[0, 16] - winv[0, 0])
        ls = sinv[:64, 0]
        stn = int(sinv[64, 0] - sinv[0, 0]); stk = int(sinv[0, 1] - sinv[0, 0])
        nt = torch.arange(rows // 64, device=dev).view(-1, 1, 1, 1); ktt = torch.arange(K // 16, device=dev).view(1, -1, 1, 1)
        pred = lw.view(1, 1, 64, 16) + nt * wtn + ktt * wtk                  # [NT, KT, 64, 16]
        full = winv.view(rows // 64, 64, K // 16, 16).permute(0, 2, 1, 3)
        assert torch.equal(pred, full), "Marlin weight permutation is not tile-periodic"
        preds = ls.view(1, 1, 64) + nt.view(-1, 1, 1) * stn + ktt.view(1, -1, 1) * stk
        fulls = sinv.view(rows // 64, 64, kg).permute(0, 2, 1)
        assert torch.equal(preds, fulls), "Marlin scale permutation is not tile-periodic"
        self.lw = lw.to(torch.int32).contiguous(); self.ls = ls.to(torch.int32).contiguous()
        self.wtn, self.wtk, self.stn, self.stk = wtn, wtk, stn, stk

    def __call__(self, wm, sm, out):
        E = wm.shape[0]; RK = self.rows * self.K
        _mdq2_kernel[((self.rows // 64) * (self.K // 64), E)](wm, sm.view(torch.uint8), self.lw, self.ls, out,
                                                             wm[0].numel(), sm[0].numel(), RK, ROWS=self.rows, K=self.K,
                                                             WTN=self.wtn, WTK=self.wtk, STN=self.stn, STK=self.stk,
                                                             num_warps=8)
        return out
