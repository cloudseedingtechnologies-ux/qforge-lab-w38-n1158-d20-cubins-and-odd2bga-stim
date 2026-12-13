# QForge Lab — Wave 38: Formal Cyclic Subset-Sum Bound `N_min(11) >= 1,158` (`57/57` Lean), Pre-Silicon `sm_86` `EXACT d >= 20` CUBINs, and Palindromic 8-Tick Non-Abelian 2BGA Circuits

> **Scope & Status:** `QPU = false` (100% classical formal verification, static binary auditing, and CPU circuit/DEM simulation). All `EXACT` distance bounds are distinguished strictly from ISD upper bounds (`<=`). Both `sm_86` `d >= 20` CUDA kernels are **pre-silicon** deliverables compiled CPU-only via `libnvrtc.so.13` and statically verified (`cuobjdump`, `nvdisasm`, ELF `.nv.info`, and CPU reference parity); live RTX 3090 execution awaits GPU lease scheduling.

---

## 1. Dual-Kernel Formal Verification (`57 / 57 LEAN_OK_NANODA_OK`, `taint_bits = 0`)

- **Proof `#57`:** [`lean/Carbon_SubfiberFilterConservation_Nmin11Ge1158.lean`](lean/Carbon_SubfiberFilterConservation_Nmin11Ge1158.lean)
- **Dual-Kernel Log (`Lean 4.36.0` + `nanoda_bin`):** [`lean_logs/lean436_Carbon_SubfiberFilterConservation_Nmin11Ge1158.log`](lean_logs/lean436_Carbon_SubfiberFilterConservation_Nmin11Ge1158.log) (`7,620` exported declarations checked; `0` `sorry`, `0` `native_decide`, `0` `set_option`, standard 3 axioms ONLY: `propext`, `Classical.choice`, `Quot.sound`; both negative axiom-drop checks reject with `rc = 1`).
- **Comparator v3.2 Receipt:** [`receipts/wave38_lean_comparator_v3_2_57of57.json`](receipts/wave38_lean_comparator_v3_2_57of57.json) (`57/57` verified, `34` self-tests, `taint_bits = 0`).

### Main Theorem (`subfiber_filter_r_layer_bound`)

Applying 4-step antipodal confinement directly to the filtered sub-fiber `Fge = { (P, b) in Fy | R <= |P| }` (`L5_subfiber_filter_cap`, threshold `R + 4 <= |B|`) collapses all layer-excess weights `(R - j)` from Proofs `#54` and `#56` down to unweighted `1`, yielding for EVERY `1 <= R` with `R + 5 <= n` and ALL even and odd moduli `N`:

$$(2^m - 1) + \sum_{k=0}^{R-1} (R - k)\binom{m}{k} \le (m - R - 1)(N - 2^m) + \sum_{j=0}^{R-1} m \binom{m - 1}{j}, \qquad m = n - 1.$$

- **Dominance Range:** Dominates (`>=`) Proofs `#53`, `#54`, and `#56` for all `n >= 6` (strictly for `n = 8` and all `n >= 10`). At `n = 6`, Sitjar's Theorem A (formalized in Proof `#51`, `aiXiv:2611.01450`, Theorems A and C) still exceeds `#57` by `+1` (`42` vs `41`), so the Track 1 driver and radar retain Proof `#51` as an active check alongside `#57`.
- **Certified Corollaries (`0` extra axioms):**

| `n` | Optimal `R` | Sitjar Theorems A & C (`#51`) | Proof `#56` | **Proof `#57` (Sealed)** | Gain vs Sitjar | Gain vs `#56` |
|---:|---:|---:|---:|---:|---:|---:|
| `10` | `2` | `569` | `584` | **`586`** | `+17` | `+2` |
| `11` | `2` | `1,127` | `1,157` | **`1,158`** *(kills `1,157 = 13 × 89`)* | **`+31`** | `+1` |
| `12` | `2` | `2,235` | `2,289` | **`2,291`** | **`+56`** | `+2` |
| `13` | `2` | `4,438` | `4,536` | **`4,537`** | **`+99`** | `+1` |
| `15` | `3` | `17,555` | `17,875` | **`17,906`** | **`+351`** | `+31` |
| `20` | `4` | `551,883` | `560,138` | **`560,495`** | **`+8,612`** | `+357` |
| `24` | `5` | `8,753,331` | `8,866,930` | **`8,870,512`** | **`+117,181`** | `+3,582` |

- **Non-Degenerate Threshold-Sharpness Mutant (`mutant_M57_subfiber_cap_threshold_r_plus_4_sharp`):** Verified in-kernel on the concrete cyclic Fonollosa set `ValidFonSet 40 5 {0, 1, 3, 10, 21}` (`m = 4, R = 1`, checking all `126` 5-multiset partitions by `decide`), showing that relaxing `R + 4 <= |B|` by `1` to `R + 3 <= |B|` fails at `y = 5 (mod 40)` with `3 > 2 = |B| - R - 1` colliding pairs (`({3}, 1)`, `({3}, 21)`, `({1, 3, 21}, 10)`).
- **Post-`1,158` Track 1 Radar:** [`tools/c36_post_1155_radar.py`](tools/c36_post_1155_radar.py) + [`receipts/wave38_post_1158_1250_radar.json`](receipts/wave38_post_1158_1250_radar.json) (`93` open moduli in `[1158..1250]`, `38` routed to `v5_2_m3`, `47` with forbidden-difference divisors `c_g <= 1`).

---

## 2. Pre-Silicon Zero-Spill `sm_86` `EXACT d >= 20` CUDA Kernels & Parity Gate

Built for `Z127_w8_k56_5x3_{cand1, cand3}` (`[[1778, 56, 18 <= d <= 64]]`, `|Aut_trans| = 127` exact, `W_search = 18`). **Pre-silicon status:** compiled CPU-only via `libnvrtc.so.13` (`--gpu-architecture=sm_86 --std=c++17`), gated by BOTH `cuobjdump` + pure-Python 64-bit CUDA ELF `.nv.info` inspection (`tools/verify_c38_d20_kernels_parity.py`) and independent `nvdisasm` auditing (`receipts/wave38_d20_kernels_presilicon_gate.json`):

| Kernel Artifact | Symbol | Params (`EIATTR_KPARAM_INFO`) | `REG` | `STACK` | `SHARED` | `LOCAL` | `LDL/STL/IDIV/UDIV` | SHA-256 (prefix) |
|---|---|---|---:|---:|---:|---:|---:|---|
| [`cuda_presilicon/c38_z127_d20_branchA_sm86.cubin`](cuda_presilicon/c38_z127_d20_branchA_sm86.cubin) | `z127_d20_branchA_l5r3_sm86_kernel` | `12` (`[4,4,4,4,8×7,4]`) | **`44`** | **`0`** | `5,696 B` | **`0`** | **`0`** | `bf60b34790f9f7b4` |
| [`cuda_presilicon/c38_z127_d20_branchB_sm86.cubin`](cuda_presilicon/c38_z127_d20_branchB_sm86.cubin) | `z127_d20_branchB_r5_sm86_kernel` | `11` (`[4,4,4,8×7,4]`) | **`36`** | **`0`** | `6,400 B` | **`0`** | **`0`** | `a14ce7a3abd42847` |

- **Hardening Highlights:** 64-bit CSR word indexing (`3ull * uint64_t(idx)`), `q_charts <= 20` warp-hoisted `s_base4[8][20]` support (15 full or 20 Simplex infosets), explicit `blockDim.x == 256` & bounds guards (`i0 < i1 < i2 < n_act`, `j0 < j1 < n_act`, `c5/c6/c7 < n_act`), `static_assert` struct-size ABI locks (`18 B` `Hit8TupleA`, `20 B` `Hit9Tuple`), and explicit 64-bit `ctypes` prototypes on all 13 `libcuda.so.1` symbols ready for live `--run-gpu` parity on RTX 3090.
- **CPU Pre-Silicon Reference Parity (`n_act = 28`, `-B == -B -O`):** `331` Branch A hits across all `w_A in {4..8}` (`75,904` descending `c5 <= i4` early breaks matching full scan; `162` hits in `q_charts = 20` mode), `10,676` Branch B hits across all `w_B in {6..9}` (`80,730` ascending `last_c >= j0` early breaks matching full scan; `0` Bloom false negatives; `97` standalone `w_B in {1..5}` hits matching brute force), plus `5/5` fail-closed negative static-gate mutants (`LDL`, `STL`, `UDIV`, `STACK:16`, `REG:65`).

---

## 3. Palindromic 8-Tick Non-Abelian 2BGA Circuits, Exact DEMs & Blind-Prior CPU Peel Smoke

- **Builder & Verifier:** [`tools/c38_odd2bga_8tick_stim_dem_builder.py`](tools/c38_odd2bga_8tick_stim_dem_builder.py) (uses [`tools/verify_peel_open32_cpu_ref.py`](tools/verify_peel_open32_cpu_ref.py))
- **Sealed Audit Receipt:** [`receipts/wave38_odd2bga_8tick_stim_dem_audit.json`](receipts/wave38_odd2bga_8tick_stim_dem_audit.json) (`-B == -B -O` bit-exact)

### Universal Palindromic 8-Tick Schedule (`T1 = [0, 1, 6, 7]`, `T2 = [2, 3, 4, 5]`)

Assigning `t_X(L, a_i) = T1[i]`, `t_Z(R, a_i) = 7 - T1[i]`, `t_Z(L, b_j) = T2[j]`, and `t_X(R, b_j) = 7 - T2[j]` satisfies `t_X(R, b_j) < t_Z(R, a_i) <=> t_X(L, a_i) < t_Z(L, b_j)` identically in any non-abelian group `G`, with zero qubit collisions and zero idle ticks. Exhaustive Heisenberg back-propagation across all `2M` checks certifies **0 cross-ancilla leaks and 0 stabilizer mismatches** (while a negative non-palindromic mutant immediately leaks `6,720` / `7,200` cross-ancilla terms).

### Circuit-Level Depolarizing (`p = 0.003`) DEM & `MAX_M_V4 = 11,584` Fit Table

Uses Stim's exact `DEPOLARIZE2(p)` independent X-marginal root `q_x = 0.5 * (1 - sqrt(1 - 16p/15)) = 0.000800641026` + `X_ERROR(p)` on data prep/readout and Z-ancilla reset/readout (matching the emitted `.stim` circuits). Raw single-fault data weight peaks at `8` (tick-0 full `H_X[r]` stabilizer event), while the stabilizer-reduced hook weight modulo `H_X[r]` is strictly `<= 4`, with `0` undetected single-fault logical errors.

| Champion Code (`c4 = 0`, `4×4`) | `(n, k)` & Certified `d` | `12L` (`11` SE + Cap) `M_det` / `V_faults` | `13L` (`12` SE + Cap) `M_det` / `V_faults` | Native Fit in `MAX_M_V4 = 11,584` (`k <= 64`)? | Blind-Prior CPU Peel Smoke (`64` shots, 2 passes/shot, `0` oracle leakage) |
|---|---|---|---|---|---|
| **`PSL27xZ5_4x4_k56`** (`GL(3,2) × Z_5`) | `[[1680, 56, 14 <= d <= 56]]` *(EXACT `>=14`, ISD `<=56`)* | `10,080` / `131,040` | **`10,920`** / `142,800` | **YES (`12L` & `13L`, `664` det headroom)** | `13L`: `127/128` accepted passes, `-1.85%` raw syndrome weight (`100%` Lyapunov + `u64` log coherence) |
| **`A5xZ15_4x4_k48`** (`SL(2,4) × Z_15`) | `[[1800, 48, 16 <= d <= 120]]` *(EXACT `>=16`, ISD `<=120`)* | **`10,800`** / `140,400` | `11,700` / `153,000` | **YES at `12L` (`784` headroom)**; `13L` exceeds by `116` | `12L`: `128/128` accepted passes, `-1.94%` raw syndrome weight (`100%` Lyapunov + `u64` log coherence) |

> **Honest Smoke-Test Disclosure:** The CPU Open-32 peel smoke test feeds 100% **blind** DEM `prior_llr` (`llr_source = "blind_dem_prior_llr_smoke_not_bp_posterior"`, `oracle_leakage = false`) to verify strict Lyapunov descent and `u64` logical XOR coherence on real `10,800`/`10,920`-detector DEMs. It is a functional engine smoke test, **not** a full BP+Peel+Coset-LSE LER benchmark.

---

## 4. Reproducible CPU-Only Replay Commands (`CUDA_VISIBLE_DEVICES=""`)

```bash
# 1. Verify SHA-256 manifest (100% file coverage)
sha256sum -c SHA256SUMS.txt

# 2. Pre-silicon SASS, ELF ABI, & CPU reference parity gate (-B == -B -O)
CUDA_VISIBLE_DEVICES="" python3 -B tools/verify_c38_d20_kernels_parity.py \
  --cubin-a cuda_presilicon/c38_z127_d20_branchA_sm86.cubin \
  --cubin-b cuda_presilicon/c38_z127_d20_branchB_sm86.cubin
CUDA_VISIBLE_DEVICES="" python3 -B -O tools/verify_c38_d20_kernels_parity.py \
  --cubin-a cuda_presilicon/c38_z127_d20_branchA_sm86.cubin \
  --cubin-b cuda_presilicon/c38_z127_d20_branchB_sm86.cubin

# 3. 8-tick non-abelian Heisenberg commutation, DEM compiler & blind-prior CPU peel smoke (-B == -B -O)
CUDA_VISIBLE_DEVICES="" python3 -B tools/c38_odd2bga_8tick_stim_dem_builder.py --p-phys 0.003 --smoke-shots 64
CUDA_VISIBLE_DEVICES="" python3 -B -O tools/c38_odd2bga_8tick_stim_dem_builder.py --p-phys 0.003 --smoke-shots 64

# 4. Post-1,158 radar selftest (-B == -B -O)
CUDA_VISIBLE_DEVICES="" python3 -B tools/c36_post_1155_radar.py --selftest
CUDA_VISIBLE_DEVICES="" python3 -B -O tools/c36_post_1155_radar.py --selftest
```

## License

MIT License — Copyright (c) 2026 Cloud Seeding Technologies. See [`LICENSE`](LICENSE).

## Independent audit (Charmander, 2026-12-12)

Verdict: **PASS** (CPU only, no GPU). Details: receipts/GROKBUILD_CHA51_W38_AUDIT.json.

- sha256sums_cobalt_manifest: 17/17 OK before sanitization
- radar_selftest: -B / -B -O rc=0/0, byte-identical
- cubin_presilicon_gate: -B / -B -O rc=0/0, byte-identical: C38_D20_PARITY_OK cpuA=331 cpuB=10676 w15=97 q20=162 gpu=False (re-run after path sanitization too)
- stim_dem_builder: -B / -B -O rc=0/0, byte-identical: 13L PSL27xZ5_k56 = 10920 detectors, 12L A5xZ15_k48 = 10800 detectors (match README)
- peel_cpu_ref: -B / -B -O rc=0/0, byte-identical: PEEL_OPEN32_CPU_REF_SELFTEST_PASS
- scope: CUBINs are pre-silicon (compiled CPU-only, never run on a GPU in this repo); no GPU used in this audit
- lean_57: re-run with lean436-check.sh + nanoda on node-a; see qforge-lab-carbon-lean-c34prep receipts/GROKBUILD_CHA51_80of80_AUDIT.json
- zero_mutation: no file in the replay copy changed during replays
- corrections: local paths in one tool constant and one Lean log replaced by an env var / placeholders; SHA256SUMS regenerated; original manifest kept as ORIGINAL_SHA256SUMS_COBALT_W38.txt
