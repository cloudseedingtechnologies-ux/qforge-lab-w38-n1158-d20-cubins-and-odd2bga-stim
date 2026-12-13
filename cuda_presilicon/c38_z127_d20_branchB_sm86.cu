// c38_z127_d20_branchB_sm86.cu — Zero-Spill (REG<=40, STACK=0, 0 LDL/STL, 0 IDIV/UDIV) Branch B R5 Kernel
// Pre-Silicon Wave 38 Track 2.2 Deliverable for Z127_w8_k56_5x3_{cand1, cand3} (EXACT d >= 20, W_search = 18).
// Hardened by Cobalt:
//   - NVRTC + nvcc portable stdint/runtime guards
//   - 64-bit CSR byte/word offset (`3ull * uint64_t(idx)`) preventing 32-bit overflow above 1.43B entries
//   - Explicit ABI guards (`blockDim.x == 256u`, `n_act <= 800u`, `j0 < n_act`, `j1 < n_act`)
//   - `static_assert(sizeof(Hit9Tuple) == 20)` ABI size seal matching 10 x uint16_t host layout
#ifndef __CUDACC_RTC__
#include <cuda_runtime.h>
#include <stdint.h>
#endif

struct Hit9Tuple {
    uint16_t cols[9]; // i0..i_{wt_L-1}, j0..j4 (0xFFFF sentinel for unused i slots)
    uint16_t wt_total;
};
static_assert(sizeof(Hit9Tuple) == 20, "Hit9Tuple ABI size mismatch (expected 20 bytes)");

__device__ __forceinline__ uint64_t mix64_bijective(uint64_t x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

__device__ __forceinline__ uint64_t mix34_bloom(uint64_t x) {
    x ^= x >> 31;
    x *= 0xD6E8FEB86659FD93ull;
    return (x ^ (x >> 29)) >> 30; // Independent 34-bit address in [0, 2^34 - 1]
}

extern "C" __global__ __launch_bounds__(256, 4)
void z127_d20_branchB_r5_sm86_kernel(
    const uint32_t  n_act,          // 791 (u_max = 112), guarded <= 800
    const uint32_t  pair_offset,    // Chunked grid offset into d_j01_pairs (309,291 total)
    const uint32_t  n_pairs_total,
    const uint32_t* __restrict__ d_j01_pairs, // [309291]: j0 | (j1 << 10)
    const uint64_t* __restrict__ d_col_ck64,  // [n_act]
    const uint32_t* __restrict__ d_bloom_u32, // [2^29] = 2.000 GiB (2^34 bits)
    const uint32_t* __restrict__ d_csr_off,   // [2^28 + 1] = 1.000 GiB
    const uint32_t* __restrict__ d_csr_u32,   // [3 * N_L] = 6.356 GiB (12B stride, ascending last_col)
    Hit9Tuple*      __restrict__ d_hits,      // [max_hits]
    uint32_t*       __restrict__ d_hit_cnt,
    const uint32_t  max_hits
) {
    if (blockDim.x != 256u || n_act > 800u) return; // Explicit ABI & SMEM bounds guard
    __shared__ uint64_t s_ck64[800]; // 6,400 B static shared memory

    for (uint32_t c = threadIdx.x; c < n_act; c += 256u) {
        s_ck64[c] = __ldg(&d_col_ck64[c]);
    }
    __syncthreads();

    const uint32_t pidx = pair_offset + blockIdx.x;
    if (pidx >= n_pairs_total) return;

    const uint32_t p01 = __ldg(&d_j01_pairs[pidx]);
    const uint32_t j0  = p01 & 0x3FFu;
    const uint32_t j1  = (p01 >> 10) & 0x3FFu;
    if (j0 >= j1 || j1 >= n_act) return;
    const uint64_t ck01 = s_ck64[j0] ^ s_ck64[j1];

    const uint32_t warp_id = threadIdx.x >> 5;   // 0..7
    const uint32_t lane_id = threadIdx.x & 31u;  // 0..31

    for (uint32_t j2 = j1 + 1u + warp_id; j2 + 2u < n_act; j2 += 8u) {
        const uint64_t ck012 = ck01 ^ s_ck64[j2];
        for (uint32_t j3 = j2 + 1u; j3 + 1u < n_act; ++j3) {
            const uint64_t ck0123 = ck012 ^ s_ck64[j3];

            for (uint32_t j4 = j3 + 1u + lane_id; j4 < n_act; j4 += 32u) {
                const uint64_t ck = ck0123 ^ s_ck64[j4];
                const uint64_t bbit = mix34_bloom(ck);
                const uint32_t bword = __ldg(&d_bloom_u32[bbit >> 5]);
                if (((bword >> (bbit & 31u)) & 1u) == 0u) continue;

                const uint64_t h = mix64_bijective(ck);
                const uint32_t bkt = static_cast<uint32_t>(h) & 0x0FFFFFFFu;
                const uint32_t suf_lo32 = static_cast<uint32_t>(h >> 28);
                const uint32_t suf_hi4  = static_cast<uint32_t>(h >> 60) & 0xFu;

                uint32_t idx = __ldg(&d_csr_off[bkt]);
                const uint32_t end = __ldg(&d_csr_off[bkt + 1u]);
                for (; idx < end; ++idx) {
                    const uint64_t base = 3ull * static_cast<uint64_t>(idx);
                    const uint32_t w1 = __ldg(&d_csr_u32[base + 1ull]);
                    const uint32_t last_c = (w1 >> 4) & 0x3FFu;
                    if (last_c >= j0) break; // Ascending last_col early exit!
                    if ((w1 & 0xFu) != suf_hi4) continue;
                    if (__ldg(&d_csr_u32[base]) != suf_lo32) continue;

                    // Rare (~1.34 total per 2.55T probes): unpack 12B entry & emit to host verifier
                    const uint32_t w2 = __ldg(&d_csr_u32[base + 2ull]);
                    const uint32_t wt_L = ((w1 >> 17) & 3u) + 1u;
                    const uint32_t slot = atomicAdd(d_hit_cnt, 1u);
                    if (slot < max_hits) {
                        Hit9Tuple out;
                        out.cols[0] = static_cast<uint16_t>((w1 >> 14) & 7u);
                        out.cols[1] = (wt_L == 2u) ? static_cast<uint16_t>(last_c)
                                    : ((wt_L >= 3u) ? static_cast<uint16_t>(w2 & 0x3FFu) : 0xFFFFu);
                        out.cols[2] = (wt_L == 3u) ? static_cast<uint16_t>(last_c)
                                    : ((wt_L == 4u) ? static_cast<uint16_t>((w2 >> 10) & 0x3FFu) : 0xFFFFu);
                        out.cols[3] = (wt_L == 4u) ? static_cast<uint16_t>(last_c) : 0xFFFFu;
                        out.cols[4] = static_cast<uint16_t>(j0);
                        out.cols[5] = static_cast<uint16_t>(j1);
                        out.cols[6] = static_cast<uint16_t>(j2);
                        out.cols[7] = static_cast<uint16_t>(j3);
                        out.cols[8] = static_cast<uint16_t>(j4);
                        out.wt_total = static_cast<uint16_t>(wt_L + 5u);
                        d_hits[slot] = out;
                    }
                }
            }
        }
    }
}
