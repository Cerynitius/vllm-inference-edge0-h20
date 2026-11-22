"""INT8 x INT8 GEMM with per-32 K-group scales (Q8_0 weights x per-token-per-32 int8 activations), SM90,
built from a DeepGEMM sm90 1d2d-derived kernel (i8g32_kernel.cuh). Build is cached in DGI8_BUILD."""
import os, sys
os.environ.setdefault("CUDA_HOME", "/root/miniconda3/lib/python3.12/site-packages/nvidia/cu13")
os.environ["PATH"] = "/root/miniconda3/bin:" + os.environ.get("PATH", "")
import torch
from torch.utils.cpp_extension import load

HERE = os.path.dirname(os.path.abspath(__file__))
DG_INC = "/root/miniconda3/lib/python3.12/site-packages/vllm/third_party/deep_gemm/include"
_ext = None


def ext():
    global _ext
    if _ext is None:
        bd = os.environ.get("DGI8_BUILD", os.path.join(HERE, "build"))
        os.makedirs(bd, exist_ok=True)
        nsm = int(os.environ.get("DGI8_NSM", 0)) or torch.cuda.get_device_properties(0).multi_processor_count
        _ext = load("i8g32_ext", [os.path.join(HERE, "i8g32_host.cu")],
                    extra_include_paths=[DG_INC, HERE],
                    extra_cuda_cflags=["-O3", "-std=c++20", "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
                                       "-gencode=arch=compute_90a,code=sm_90a", f"-DI8G32_NUM_SMS={nsm}",
                                       "--expt-relaxed-constexpr", "--expt-extended-lambda", "-Xptxas=-v",
                                       "-Wno-deprecated-declarations"],
                    extra_cflags=["-O3", "-std=c++20"],
                    extra_ldflags=["-L/root/autodl-tmp/cudalib", "-lcuda"],
                    build_directory=bd, verbose=bool(os.environ.get("DGI8_VERBOSE")))
    return _ext


def quant_act_ref(x):
    """per-token per-32 symmetric int8: x [M,K] -> xq int8 [M,K], sxT fp32 [K/32, M] (round-half-even like torch)."""
    M, K = x.shape
    xg = x.float().view(M, K // 32, 32)
    s = xg.abs().amax(-1).clamp_min(1e-30) / 127.0
    xq = torch.round(xg / s[..., None]).clamp_(-127, 127).to(torch.int8).view(M, K)
    return xq, s.t().contiguous()


def prep_weight(q, dw):
    """Q8_0: q int8 [N,K], dw fp16/fp32 [N,K/32] -> (q, swT fp32 [K/32, N])."""
    return q.contiguous(), dw.float().t().contiguous()


def gemm(xq, sxT, wq, swT, cfg=0):
    return ext().i8g32_gemm(xq, sxT, wq, swT, cfg)
