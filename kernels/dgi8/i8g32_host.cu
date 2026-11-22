// Host side for i8g32: TMA descriptors (cuTensorMapEncodeTiled via driver entry point) + persistent launch.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include "i8g32_kernel.cuh"

#ifndef I8G32_NUM_SMS
#define I8G32_NUM_SMS 78
#endif

static PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
    static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
    if (!fn) {
        cudaDriverEntryPointQueryResult q;
        void* p = nullptr;
        TORCH_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q) == cudaSuccess && p,
                    "cuTensorMapEncodeTiled not found");
        fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
    }
    return fn;
}

static CUtensorMap make_2d(void* ptr, CUtensorMapDataType dt, uint32_t elem_bytes, uint64_t inner, uint64_t outer,
                           uint32_t box_inner, uint32_t box_outer, CUtensorMapSwizzle swz) {
    CUtensorMap m;
    cuuint64_t dims[2] = {inner, outer};
    cuuint64_t strides[1] = {inner * elem_bytes};
    cuuint32_t box[2] = {box_inner, box_outer};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = get_encode()(&m, dt, 2, ptr, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE, swz,
                              CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", int(r));
    return m;
}

template <uint32_t BM, uint32_t BN, uint32_t ST, bool DUAL, bool MAGIC = false>
static void launch(const torch::Tensor& xq, const torch::Tensor& sxT, const torch::Tensor& wq, const torch::Tensor& swT,
                   torch::Tensor& out) {
    const uint32_t M = xq.size(0), K = xq.size(1), N = wq.size(0), G = K / 32;
    auto ta = make_2d(xq.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, K, M, 128, BM, CU_TENSOR_MAP_SWIZZLE_128B);
    auto tb = make_2d(wq.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, 1, K, N, 128, BN, CU_TENSOR_MAP_SWIZZLE_128B);
    auto td = make_2d(out.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, N, M, 64, BM, CU_TENSOR_MAP_SWIZZLE_128B);
    auto tsa = make_2d(sxT.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, M, G, BM, 4, CU_TENSOR_MAP_SWIZZLE_NONE);
    auto tsb = make_2d(swT.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 4, N, G, BN, 4, CU_TENSOR_MAP_SWIZZLE_NONE);
    constexpr uint32_t smem_d = ((BM * BN * 2 + 1023) / 1024) * 1024;
    constexpr uint32_t smem = smem_d + ST * (BM * 128 + BN * 128 + BM * 16 + BN * 16) + ST * 2 * 8;
    auto kern = i8g32::i8g32_gemm_impl<BM, BN, ST, I8G32_NUM_SMS, DUAL, MAGIC>;
    static bool attr = false;
    if (!attr) {
        TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess,
                    "smem attr ", smem);
        attr = true;
    }
    auto stream = at::cuda::getCurrentCUDAStream();
    kern<<<I8G32_NUM_SMS, 128 + BM * 2, smem, stream>>>(M, N, K, ta, tb, td, tsa, tsb);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// cfg: 0 = BM128 BN128 ST5 dual, 1 = BM128 BN128 ST5 single, 2 = BM64 BN128 ST6 dual, 3 = BM128 BN64 ST6 dual,
//      4 = BM64 BN256 ST4 single, 5 = BM128 BN192 ST3 single, 6/7/8 = cfg 0/1/2 with magic-number int->fp32
torch::Tensor i8g32_gemm(torch::Tensor xq, torch::Tensor sxT, torch::Tensor wq, torch::Tensor swT, int64_t cfg) {
    TORCH_CHECK(xq.is_cuda() && xq.dtype() == torch::kInt8 && wq.dtype() == torch::kInt8, "int8 inputs");
    TORCH_CHECK(sxT.dtype() == torch::kFloat32 && swT.dtype() == torch::kFloat32, "fp32 scales");
    TORCH_CHECK(xq.is_contiguous() && wq.is_contiguous() && sxT.is_contiguous() && swT.is_contiguous(), "contiguous");
    const int64_t M = xq.size(0), K = xq.size(1), N = wq.size(0);
    TORCH_CHECK(K % 128 == 0 && wq.size(1) == K, "K % 128");
    TORCH_CHECK(sxT.size(0) == K / 32 && sxT.size(1) == M && swT.size(0) == K / 32 && swT.size(1) == N, "scale shapes");
    TORCH_CHECK(M % 4 == 0 && N % 64 == 0, "M % 4, N % 64");
    auto out = torch::empty({M, N}, xq.options().dtype(torch::kBFloat16));
    switch (cfg) {
        case 0: launch<128, 128, 5, true>(xq, sxT, wq, swT, out); break;
        case 1: launch<128, 128, 5, false>(xq, sxT, wq, swT, out); break;
        case 2: launch<64, 128, 6, true>(xq, sxT, wq, swT, out); break;
        case 3: launch<128, 64, 6, true>(xq, sxT, wq, swT, out); break;
        case 4: launch<64, 256, 4, false>(xq, sxT, wq, swT, out); break;
        case 5: launch<128, 192, 3, false>(xq, sxT, wq, swT, out); break;
        case 6: launch<128, 128, 5, true, true>(xq, sxT, wq, swT, out); break;
        case 7: launch<128, 128, 5, false, true>(xq, sxT, wq, swT, out); break;
        case 8: launch<64, 128, 6, true, true>(xq, sxT, wq, swT, out); break;
        default: TORCH_CHECK(false, "bad cfg");
    }
    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("i8g32_gemm", &i8g32_gemm); }
