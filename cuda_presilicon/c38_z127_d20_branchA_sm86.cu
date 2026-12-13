// c38_z127_d20_branchA_sm86.cu — Zero-Spill (REG<=48, STACK=0, 0 LDL/STL, 0 IDIV/UDIV) Branch A Kernel
// Pre-Silicon Wave 38 Track 2.2 Deliverable for Z127_w8_k56_5x3_{cand1, cand3} (EXACT d >= 20, W_search = 18).
// Hardened by Cobalt:
//   - NVRTC + nvcc portable stdint/runtime guards
//   - Carbon fix #3 applied: `q_charts <= 20u` & `s_base4[8][20]` (`5,696 B` static SMEM, supports 15 full or 20 Simplex charts!)
//   - Explicit ABI & SMEM bounds guards (`blockDim.x == 256u`, `q_charts <= 20u`, `n_act <= 784u`, `i0 < i1 < i2 < n_act`, `c5/c6/c7 < n_act`)
//   - Explicit 21-bit mask `ck5_idx = ck5 & 0x1FFFFFu` before indexing `d_r_off`
//   - `static_assert(sizeof(Hit8TupleA) == 18)` ABI size seal matching 9 x uint16_t host layout
#ifndef __CUDACC_RTC__
#include <cuda_runtime.h>
#include <stdint.h>
#endif

struct Hit8TupleA {
    uint16_t cols[8]; // i0..i4, c5..c7 (0xFFFF sentinel for unused slots)
    uint16_t wt_A;
};
static_assert(sizeof(Hit8TupleA) == 18, "Hit8TupleA ABI size mismatch (expected 18 bytes)");

__device__ __forceinline__ uint4 xor_u4(uint4 a, uint4 b) {
    return make_uint4(a.x ^ b.x, a.y ^ b.y, a.z ^ b.z, a.w ^ b.w);
}

__device__ __forceinline__ uint32_t popc_u4(uint4 v) {
    return __popc(v.x) + __popc(v.y) + __popc(v.z) + __popc(v.w);
}

extern "C" __global__ __launch_bounds__(256, 4)
void z127_d20_branchA_l5r3_sm86_kernel(
    const uint32_t  n_act,            // 784 (u_max = 111, phase-0 anchors 0..6), guarded <= 784
    const uint32_t  q_charts,         // 15..20 (<= 20; rem_budget <= 14 < q_charts -> exact t=0 guarantee!)
    const uint32_t  triple_offset,
    const uint32_t  n_triples_total,  // 2,126,684 anchored (i0 < i1 < i2 < 784) triples
    const uint32_t* __restrict__ d_i012_triples, // i0 | (i1 << 3) | (i2 << 13)
    const uint32_t* __restrict__ d_col_ck21,     // [n_act] 21-bit C_B * M_A[:, c]
    const uint32_t* __restrict__ d_r_off,        // [2^21 + 1] = 8.00 MiB
    const uint32_t* __restrict__ d_r_u32,        // [78,788,839] = 300.6 MiB (desc c5 in [5..783] per bucket)
    const uint4*    __restrict__ d_sh01_u4,      // [q_charts * n_act] (64b Sh0 + 64b Sh1)
    Hit8TupleA*     __restrict__ d_hitsA,
    uint32_t*       __restrict__ d_hitA_cnt,
    const uint32_t  max_hits
) {
    if (blockDim.x != 256u || q_charts > 20u || n_act > 784u) return;
    __shared__ uint32_t s_ck21[784];     // 3,136 B
    __shared__ uint4    s_base4[8][20];  // 2,560 B (total static smem = 5,696 B)

    for (uint32_t c = threadIdx.x; c < n_act; c += 256u) {
        s_ck21[c] = __ldg(&d_col_ck21[c]) & 0x1FFFFFu;
    }
    __syncthreads();

    const uint32_t tidx = triple_offset + blockIdx.x;
    if (tidx >= n_triples_total) return;

    const uint32_t t012 = __ldg(&d_i012_triples[tidx]);
    const uint32_t i0 = t012 & 7u;
    const uint32_t i1 = (t012 >> 3) & 0x3FFu;
    const uint32_t i2 = (t012 >> 13) & 0x3FFu;
    if (i0 >= i1 || i1 >= i2 || i2 >= n_act) return;
    const uint32_t ck012 = s_ck21[i0] ^ s_ck21[i1] ^ s_ck21[i2];

    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane_id = threadIdx.x & 31u;

    for (uint32_t i3 = i2 + 1u + warp_id; i3 < n_act; i3 += 8u) {
        const uint32_t ck0123 = ck012 ^ s_ck21[i3];

        // Warp-cooperatively hoist 4-column Sheet0+Sheet1 syndromes across all q_charts (<= 20 < 32):
        if (lane_id < q_charts) {
            const uint32_t row = lane_id * n_act;
            uint4 acc = xor_u4(__ldg(&d_sh01_u4[row + i0]), __ldg(&d_sh01_u4[row + i1]));
            acc = xor_u4(acc, __ldg(&d_sh01_u4[row + i2]));
            s_base4[warp_id][lane_id] = xor_u4(acc, __ldg(&d_sh01_u4[row + i3]));
        }
        __syncwarp();

        // Direct w_A == 4 check (rem_budget = 14 < q_charts):
        if (ck0123 == 0u && lane_id == 0u) {
            bool pass4 = false;
            for (uint32_t q = 0u; q < q_charts; ++q) {
                if (popc_u4(s_base4[warp_id][q]) <= 14u) { pass4 = true; break; }
            }
            if (pass4) {
                const uint32_t s = atomicAdd(d_hitA_cnt, 1u);
                if (s < max_hits) {
                    d_hitsA[s] = {{static_cast<uint16_t>(i0), static_cast<uint16_t>(i1),
                                   static_cast<uint16_t>(i2), static_cast<uint16_t>(i3),
                                   0xFFFFu, 0xFFFFu, 0xFFFFu, 0xFFFFu}, 4u};
                }
            }
        }

        for (uint32_t i4 = i3 + 1u + lane_id; i4 < n_act; i4 += 32u) {
            const uint32_t ck5 = (ck0123 ^ s_ck21[i4]) & 0x1FFFFFu;

            // Direct w_A == 5 check (rem_budget = 13 < q_charts):
            if (ck5 == 0u) {
                bool pass5 = false;
                for (uint32_t q = 0u; q < q_charts; ++q) {
                    if (popc_u4(xor_u4(s_base4[warp_id][q], __ldg(&d_sh01_u4[q * n_act + i4]))) <= 13u) {
                        pass5 = true; break;
                    }
                }
                if (pass5) {
                    const uint32_t s = atomicAdd(d_hitA_cnt, 1u);
                    if (s < max_hits) {
                        d_hitsA[s] = {{static_cast<uint16_t>(i0), static_cast<uint16_t>(i1),
                                       static_cast<uint16_t>(i2), static_cast<uint16_t>(i3),
                                       static_cast<uint16_t>(i4), 0xFFFFu, 0xFFFFu, 0xFFFFu}, 5u};
                    }
                }
            }

            // Probe R_{1..3} bucket (sorted descending by c5 -> break on c5 <= i4):
            uint32_t idx = __ldg(&d_r_off[ck5]);
            const uint32_t end = __ldg(&d_r_off[ck5 + 1u]);
            for (; idx < end; ++idx) {
                const uint32_t rv = __ldg(&d_r_u32[idx]);
                const uint32_t c5 = rv & 0x3FFu;
                if (c5 <= i4) break;
                const uint32_t wt_R = (rv >> 30) + 1u;
                const uint32_t c6 = (rv >> 10) & 0x3FFu;
                const uint32_t c7 = (rv >> 20) & 0x3FFu;
                if (wt_R > 3u || c5 >= n_act || (wt_R >= 2u && c6 >= n_act) || (wt_R == 3u && c7 >= n_act)) continue;
                const uint32_t rem = 13u - wt_R; // 18 - (5 + wt_R) in {12, 11, 10}

                bool pass = false;
                for (uint32_t q = 0u; q < q_charts; ++q) {
                    const uint32_t row = q * n_act;
                    uint4 v = xor_u4(s_base4[warp_id][q], __ldg(&d_sh01_u4[row + i4]));
                    v = xor_u4(v, __ldg(&d_sh01_u4[row + c5]));
                    if (wt_R >= 2u) v = xor_u4(v, __ldg(&d_sh01_u4[row + c6]));
                    if (wt_R == 3u) v = xor_u4(v, __ldg(&d_sh01_u4[row + c7]));
                    if (popc_u4(v) <= rem) { pass = true; break; }
                }
                if (pass) {
                    const uint32_t s = atomicAdd(d_hitA_cnt, 1u);
                    if (s < max_hits) {
                        d_hitsA[s] = {{static_cast<uint16_t>(i0), static_cast<uint16_t>(i1),
                                       static_cast<uint16_t>(i2), static_cast<uint16_t>(i3),
                                       static_cast<uint16_t>(i4), static_cast<uint16_t>(c5),
                                       (wt_R >= 2u) ? static_cast<uint16_t>(c6) : static_cast<uint16_t>(0xFFFFu),
                                       (wt_R == 3u) ? static_cast<uint16_t>(c7) : static_cast<uint16_t>(0xFFFFu)},
                                      static_cast<uint16_t>(5u + wt_R)};
                    }
                }
            }
        }
        __syncwarp();
    }
}
