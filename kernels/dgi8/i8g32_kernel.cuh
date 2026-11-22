// INT8 x INT8 GEMM with per-32-K-group scales on both operands (Q8_0 weights x per-token-per-32 int8 activations), SM90.
// Derived from DeepGEMM sm90_fp8_gemm_1d2d (TMA producer warp-group + 1..2 WGMMA math warp-groups + STSM/TMA-store
// epilogue). Changes: e4m3 -> s8 WGMMA (m64nNk32, s32 accum); promotion after EVERY WGMMA (K=32) instead of per 128;
// scales sx [G, M] and sw [G, N] (fp32, group-major) are TMA'd per stage (4 groups per 128-K stage).
// kDual: two int32 accumulator sets; WGMMA of group j is issued before group j-1 is promoted (wait_group<1>), so the
// CUDA-core promotion overlaps the tensor-core work of the next group inside one warp-group.
//   y[m,n] = sum_g sx[g,m] * sw[g,n] * sum_{k in g} xq[m,k] * wq[n,k]
#pragma once
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunknown-attributes"

#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>
#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_desc.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/arch/mma_sm90_gmma.hpp>

#include <deep_gemm/common/math.cuh>
#include <deep_gemm/common/utils.cuh>
#include <deep_gemm/common/tma_copy.cuh>
#include <deep_gemm/common/types.cuh>
#include <deep_gemm/mma/sm90.cuh>
#include <deep_gemm/ptx/ld_st.cuh>
#include <deep_gemm/ptx/utils.cuh>
#include <deep_gemm/ptx/wgmma.cuh>
#include <deep_gemm/scheduler/gemm.cuh>

namespace i8g32 {
using namespace deep_gemm;

template <int N_, typename MMA>
struct I8MMA {
    template <size_t... Idx>
    CUTLASS_DEVICE static void call_fma_impl(uint64_t const& desc_a, uint64_t const& desc_b, uint32_t* d, bool scale_d,
                                             cute::index_sequence<Idx...>) {
        using namespace cute::SM90::GMMA;
        MMA::fma(desc_a, desc_b, d[Idx]..., (scale_d ? ScaleOut::One : ScaleOut::Zero));
    }
    CUTLASS_DEVICE static void wgmma(uint64_t const& desc_a, uint64_t const& desc_b, uint32_t* d, bool scale_d) {
        call_fma_impl(desc_a, desc_b, d, scale_d, cute::make_index_sequence<N_ / 2>{});
    }
    static constexpr int M = 64, N = N_, K = 32;
    static constexpr int kNumAccum = M * N / 128;
};

template <int N>
struct I8MMASelector {
    static constexpr auto select_mma() {
        using namespace cute::SM90::GMMA;
        if constexpr (N == 64) return MMA_64x64x32_S32S8S8_SS_TN();
        if constexpr (N == 96) return MMA_64x96x32_S32S8S8_SS_TN();
        if constexpr (N == 128) return MMA_64x128x32_S32S8S8_SS_TN();
        if constexpr (N == 192) return MMA_64x192x32_S32S8S8_SS_TN();
        if constexpr (N == 256) return MMA_64x256x32_S32S8S8_SS_TN();
    }
    using type = I8MMA<N, decltype(select_mma())>;
};

CUTLASS_DEVICE void fence_operand(uint32_t& reg) { asm volatile("" : "+r"(reg)::"memory"); }
CUTLASS_DEVICE void fence_operand(float& reg) { asm volatile("" : "+f"(reg)::"memory"); }

template <uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t kNumStages, uint32_t kNumSMs, bool kDual, bool kMagic = false>
CUTLASS_GLOBAL __launch_bounds__(128 + BLOCK_M * 2, 1) void
i8g32_gemm_impl(uint32_t shape_m, uint32_t shape_n, uint32_t shape_k,
                const __grid_constant__ cute::TmaDescriptor tensor_map_a,
                const __grid_constant__ cute::TmaDescriptor tensor_map_b,
                const __grid_constant__ cute::TmaDescriptor tensor_map_d,
                const __grid_constant__ cute::TmaDescriptor tensor_map_sfa,
                const __grid_constant__ cute::TmaDescriptor tensor_map_sfb) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 900))
    constexpr uint32_t BLOCK_K = 128, kGroupK = 32, kGroupsPerStage = BLOCK_K / kGroupK;
    constexpr uint32_t kNumTMAThreads = 128, kNumMathThreads = BLOCK_M * 2;   // one math warp-group per 64 rows
    constexpr uint32_t kSwizzleAB = 128, kSwizzleD = 128;
    using WGMMA = typename I8MMASelector<BLOCK_N>::type;
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    DG_STATIC_ASSERT(BLOCK_M == 64 or BLOCK_M == 128, "BLOCK_M must be 64 or 128");
    DG_STATIC_ASSERT(WGMMA::K == kGroupK, "one WGMMA per scale group");

    constexpr uint32_t SMEM_D_SIZE = math::constexpr_align(BLOCK_M * BLOCK_N * 2u, 1024u);
    constexpr uint32_t SMEM_A_SIZE_PER_STAGE = BLOCK_M * BLOCK_K;
    constexpr uint32_t SMEM_B_SIZE_PER_STAGE = BLOCK_N * BLOCK_K;
    constexpr uint32_t SMEM_SFA_SIZE_PER_STAGE = BLOCK_M * kGroupsPerStage * 4u;
    constexpr uint32_t SMEM_SFB_SIZE_PER_STAGE = BLOCK_N * kGroupsPerStage * 4u;
    DG_STATIC_ASSERT(SMEM_SFA_SIZE_PER_STAGE % 128 == 0 and SMEM_SFB_SIZE_PER_STAGE % 128 == 0, "TMA alignment");

    const uint32_t num_k_blocks = math::ceil_div(shape_k, BLOCK_K);
    const uint32_t warp_idx = __shfl_sync(0xffffffff, threadIdx.x / 32, 0);
    const uint32_t lane_idx = ptx::get_lane_idx();

    if (warp_idx == kNumMathThreads / 32 and cute::elect_one_sync()) {
        cute::prefetch_tma_descriptor(&tensor_map_a);
        cute::prefetch_tma_descriptor(&tensor_map_b);
        cute::prefetch_tma_descriptor(&tensor_map_sfa);
        cute::prefetch_tma_descriptor(&tensor_map_sfb);
        cute::prefetch_tma_descriptor(&tensor_map_d);
    }
    __syncwarp();

    extern __shared__ __align__(1024) uint8_t smem_buffer[];
    auto smem_d = reinterpret_cast<__nv_bfloat16*>(smem_buffer);
    auto smem_a = utils::PatternVisitor([&](const uint32_t& i) {
        return reinterpret_cast<int8_t*>(smem_buffer + SMEM_D_SIZE + i * SMEM_A_SIZE_PER_STAGE); });
    auto smem_b = utils::PatternVisitor([&](const uint32_t& i) {
        return reinterpret_cast<int8_t*>(smem_buffer + SMEM_D_SIZE + kNumStages * SMEM_A_SIZE_PER_STAGE + i * SMEM_B_SIZE_PER_STAGE); });
    constexpr uint32_t SMEM_SF_OFFSET = SMEM_D_SIZE + kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE);
    auto smem_sfa = utils::PatternVisitor([&](const uint32_t& i) {
        return reinterpret_cast<float*>(smem_buffer + SMEM_SF_OFFSET + i * SMEM_SFA_SIZE_PER_STAGE); });
    auto smem_sfb = utils::PatternVisitor([&](const uint32_t& i) {
        return reinterpret_cast<float*>(smem_buffer + SMEM_SF_OFFSET + kNumStages * SMEM_SFA_SIZE_PER_STAGE + i * SMEM_SFB_SIZE_PER_STAGE); });
    auto barrier_start_ptr = reinterpret_cast<Barrier*>(smem_buffer + SMEM_SF_OFFSET + kNumStages * (SMEM_SFA_SIZE_PER_STAGE + SMEM_SFB_SIZE_PER_STAGE));
    auto full_barriers  = utils::PatternVisitor([&](const uint32_t& i) { return barrier_start_ptr + i; });
    auto empty_barriers = utils::PatternVisitor([&](const uint32_t& i) { return barrier_start_ptr + kNumStages + i; });

    if (warp_idx == kNumMathThreads / 32 + 1 and cute::elect_one_sync()) {
        #pragma unroll
        for (uint32_t i = 0; i < kNumStages; ++ i) {
            full_barriers[i]->init(1);
            empty_barriers[i]->init(kNumMathThreads / 32);
        }
        cutlass::arch::fence_barrier_init();
    }
    __syncthreads();

    constexpr uint32_t kNumTMARegisters = 40;
    constexpr uint32_t kNumMathRegisters = kNumMathThreads == 128 ? 248 : 232;

    uint32_t m_block_idx, n_block_idx;
    auto scheduler = sched::Scheduler<GemmType::Normal, BLOCK_M, BLOCK_N, 1, 1, true, kNumSMs>(shape_m, shape_n, shape_k, nullptr);

    if (warp_idx >= kNumMathThreads / 32) {
        // ---------------- TMA producer ----------------
        cutlass::arch::warpgroup_reg_dealloc<kNumTMARegisters>();
        if (warp_idx == kNumMathThreads / 32 + 2 and cute::elect_one_sync()) {
            uint32_t stage_idx = 0, phase = 0;
            while (scheduler.get_next_block(m_block_idx, n_block_idx)) {
                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; ++ k_block_idx) {
                    empty_barriers[stage_idx]->wait(phase ^ 1);
                    auto& full_barrier = *full_barriers[stage_idx];
                    const uint32_t k_idx = k_block_idx * BLOCK_K, g_idx = k_block_idx * kGroupsPerStage;
                    tma::copy<BLOCK_K, BLOCK_M, kSwizzleAB, int8_t>(&tensor_map_a, &full_barrier, smem_a[stage_idx], k_idx, m_block_idx * BLOCK_M);
                    tma::copy<BLOCK_K, BLOCK_N, kSwizzleAB, int8_t>(&tensor_map_b, &full_barrier, smem_b[stage_idx], k_idx, n_block_idx * BLOCK_N);
                    tma::copy<BLOCK_M, kGroupsPerStage, 0, float>(&tensor_map_sfa, &full_barrier, smem_sfa[stage_idx], m_block_idx * BLOCK_M, g_idx);
                    tma::copy<BLOCK_N, kGroupsPerStage, 0, float>(&tensor_map_sfb, &full_barrier, smem_sfb[stage_idx], n_block_idx * BLOCK_N, g_idx);
                    full_barrier.arrive_and_expect_tx(SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE + SMEM_SFA_SIZE_PER_STAGE + SMEM_SFB_SIZE_PER_STAGE);
                    stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
                    phase ^= stage_idx == 0;
                }
            }
        }
    } else {
        // ---------------- math warp-groups ----------------
        cutlass::arch::warpgroup_reg_alloc<kNumMathRegisters>();
        const auto math_wg_idx = __shfl_sync(0xffffffff, threadIdx.x / 128, 0);
        const uint32_t r_0 = warp_idx * 16 + lane_idx / 4, r_1 = r_0 + 8;    // rows inside the BLOCK_M tile
        const uint32_t col_base = (lane_idx % 4) * 2;                        // + i * 8

        auto a_desc = mma::sm90::make_smem_desc(smem_a[0] + math_wg_idx * WGMMA::M * BLOCK_K, 1);
        auto b_desc = mma::sm90::make_smem_desc(smem_b[0], 1);
        const uint32_t a_desc_lo = __shfl_sync(0xffffffff, a_desc.reg32_[0], 0);
        const uint32_t b_desc_lo = __shfl_sync(0xffffffff, b_desc.reg32_[0], 0);

        uint32_t stage_idx = 0, phase = 0;
        while (scheduler.get_next_block(m_block_idx, n_block_idx)) {
            float final_accum[WGMMA::kNumAccum] = {0};
            uint32_t accum[kDual ? 2 : 1][WGMMA::kNumAccum];

            auto issue = [&](uint32_t* acc, uint32_t st, uint32_t j) {
                #pragma unroll
                for (uint32_t i = 0; i < WGMMA::kNumAccum; ++ i) fence_operand(acc[i]);
                ptx::warpgroup_arrive();
                a_desc.reg32_[0] = a_desc_lo + (st * SMEM_A_SIZE_PER_STAGE + j * WGMMA::K) / 16;
                b_desc.reg32_[0] = b_desc_lo + (st * SMEM_B_SIZE_PER_STAGE + j * WGMMA::K) / 16;
                WGMMA::wgmma(a_desc, b_desc, acc, false);
                ptx::warpgroup_commit_batch();
                #pragma unroll
                for (uint32_t i = 0; i < WGMMA::kNumAccum; ++ i) fence_operand(acc[i]);
            };
            auto promote = [&](uint32_t* acc, uint32_t st, uint32_t j) {
                const float* sfa = smem_sfa[st] + j * BLOCK_M;
                const float* sfb = smem_sfb[st] + j * BLOCK_N;
                const float sa0 = ptx::ld_shared(sfa + r_0), sa1 = ptx::ld_shared(sfa + r_1);
                // int32 -> fp32: I2F, or (kMagic) IADD + FADD with the 2^23+2^22 bias (exact for |v| < 2^22; a K=32
                // int8 partial is at most 32*127*127 = 516128)
                auto cvt = [](uint32_t v) -> float {
                    if constexpr (kMagic) return __int_as_float(static_cast<int32_t>(v) + 0x4B400000) - 12582912.0f;
                    else return static_cast<float>(static_cast<int32_t>(v));
                };
                #pragma unroll
                for (uint32_t i = 0; i < WGMMA::kNumAccum / 4; ++ i) {
                    const float2 sb = ptx::ld_shared(reinterpret_cast<const float2*>(sfb + i * 8 + col_base));
                    final_accum[i * 4 + 0] = fmaf(sa0 * sb.x, cvt(acc[i * 4 + 0]), final_accum[i * 4 + 0]);
                    final_accum[i * 4 + 1] = fmaf(sa0 * sb.y, cvt(acc[i * 4 + 1]), final_accum[i * 4 + 1]);
                    final_accum[i * 4 + 2] = fmaf(sa1 * sb.x, cvt(acc[i * 4 + 2]), final_accum[i * 4 + 2]);
                    final_accum[i * 4 + 3] = fmaf(sa1 * sb.y, cvt(acc[i * 4 + 3]), final_accum[i * 4 + 3]);
                }
            };
            auto release = [&](uint32_t st) { if (lane_idx == 0) empty_barriers[st]->arrive(); };

            if constexpr (kDual) {
                // accumulator set = j & 1 (compile-time; kGroupsPerStage is even), so the set read by the promotion is
                // never the one the in-flight WGMMA writes
                // the WGMMA pipeline is closed inside each 128-K stage (ptxas cannot follow wait_group counts across the
                // loop back-edge and serializes otherwise): groups 0..2 are promoted under the next group's WGMMA, group 3
                // after wait_group<0>.
                DG_STATIC_ASSERT(kGroupsPerStage % 2 == 0, "even groups per stage");
                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; ++ k_block_idx) {
                    full_barriers[stage_idx]->wait(phase);
                    #pragma unroll
                    for (uint32_t j = 0; j < kGroupsPerStage; ++ j) {
                        issue(accum[j & 1], stage_idx, j);
                        if (j > 0) {
                            ptx::warpgroup_wait<1>();
                            promote(accum[(j - 1) & 1], stage_idx, j - 1);
                        }
                    }
                    ptx::warpgroup_wait<0>();
                    promote(accum[(kGroupsPerStage - 1) & 1], stage_idx, kGroupsPerStage - 1);
                    release(stage_idx);
                    stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
                    phase ^= stage_idx == 0;
                }
            } else {
                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; ++ k_block_idx) {
                    full_barriers[stage_idx]->wait(phase);
                    #pragma unroll
                    for (uint32_t j = 0; j < kGroupsPerStage; ++ j) {
                        issue(accum[0], stage_idx, j);
                        ptx::warpgroup_wait<0>();
                        promote(accum[0], stage_idx, j);
                    }
                    release(stage_idx);
                    stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
                    phase ^= stage_idx == 0;
                }
            }

            // ---------------- epilogue (DeepGEMM 1d2d: STSM into 128B-swizzled smem, TMA store) ----------------
            constexpr uint32_t kNumElemBytes = 2;
            constexpr uint32_t TMA_D_BLOCK_N = kSwizzleD / kNumElemBytes;
            constexpr uint32_t WGMMA_M_PER_WARP = WGMMA::M / 4;
            DG_STATIC_ASSERT(BLOCK_N % TMA_D_BLOCK_N == 0, "Unaligned TMA store");
            if (threadIdx.x < BLOCK_N / TMA_D_BLOCK_N) cute::tma_store_wait<0>();
            cutlass::arch::NamedBarrier::sync(kNumMathThreads, 1);
            #pragma unroll
            for (uint32_t i = 0; i < WGMMA::kNumAccum / 4; ++ i) {
                constexpr uint32_t kNumBankGroupBytes = 16;
                auto atom_offset = i / (TMA_D_BLOCK_N / 8), in_atom_offset = i % (TMA_D_BLOCK_N / 8);
                auto row = in_atom_offset / 8 + lane_idx;
                auto col = in_atom_offset;
                col ^= row % (kSwizzleD / 16);
                uint8_t* smem_ptr = reinterpret_cast<uint8_t*>(smem_d) +
                    warp_idx * (WGMMA_M_PER_WARP * kSwizzleD) +
                    atom_offset * BLOCK_M * kSwizzleD +
                    row * (kNumBankGroupBytes * 8) + col * kNumBankGroupBytes;
                ptx::SM90_U32x2_STSM_N<nv_bfloat162>::copy(
                    __float22bfloat162_rn({final_accum[i * 4 + 0], final_accum[i * 4 + 1]}),
                    __float22bfloat162_rn({final_accum[i * 4 + 2], final_accum[i * 4 + 3]}),
                    smem_ptr);
            }
            cute::tma_store_fence();
            cutlass::arch::NamedBarrier::sync(kNumMathThreads, 1);
            if (threadIdx.x < BLOCK_N / TMA_D_BLOCK_N) {
                auto in_block_n_offset = threadIdx.x * TMA_D_BLOCK_N;
                cute::SM90_TMA_STORE_2D::copy(&tensor_map_d, smem_d + in_block_n_offset * BLOCK_M,
                                              n_block_idx * BLOCK_N + in_block_n_offset, m_block_idx * BLOCK_M);
                cute::tma_store_arrive();
            }
            __syncwarp();
        }
    }
#endif
}

}  // namespace i8g32
#pragma clang diagnostic pop
