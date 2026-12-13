#!/usr/bin/env python3
"""
c38_odd2bga_8tick_stim_dem_builder.py — Exact 8-Tick Palindromic Non-Abelian 2BGA Circuit, DEM & Peel Verifier
==============================================================================================================
Builds, verifies, and audits exact depth-8 (`8`-tick, zero-idle) CSS syndrome-extraction circuits and exact
circuit-level depolarizing Detector Error Models (DEMs) for our Wave 37 live-certified odd-center non-abelian
`4 x 4` 2BGA champions:
  1. `PSL27xZ5_4x4_k56` : `GL(3, F_2) x Z_5`   (`M = 840, n = 1,680, k = 56, EXACT d >= 14, <= 56, c4 = 0`)
  2. `A5xZ15_4x4_k48`   : `SL(2, F_4) x Z_15`  (`M = 900, n = 1,800, k = 48, EXACT d >= 16, <= 120, c4 = 0`)

Key Algebraic & Circuit Verification Guarantees:
  1. Exact Palindromic Depth-8 Non-Abelian CNOT Schedule (`T1 = [0,1,6,7], T2 = [2,3,4,5]`):
       - For every `(a_i, b_j) in SA x SB`: `t_X(L, a_i) = T1[i]`, `t_Z(R, a_i) = 7 - T1[i]`,
         `t_Z(L, b_j) = T2[j]`, `t_X(R, b_j) = 7 - T2[j]`.
       - Exact identity `t_X(R, b_j) < t_Z(R, a_i)  <=>  7 - T2[j] < 7 - T1[i]  <=>  T1[i] < T2[j]  <=>  t_X(L, a_i) < t_Z(L, b_j)`.
       - Verified exhaustively across ALL `2M` checks (`M` X-checks + `M` Z-checks) by exact Heisenberg Pauli
         back-propagation through all 8 CNOT layers (0 cross-ancilla leakage, exact stabilizer support, 0 qubit
         collisions per tick), PLUS a mandatory negative mutant schedule (`swap ZR ticks 0 <-> 7`) confirming
         the Heisenberg checker rejects non-commuting schedules immediately!
  2. Exact GF(2) Symplectic Logical Basis `(L_X, L_Z)` with `L_X @ H_Z^T = 0`, `L_Z @ H_X^T = 0`, `L_X @ L_Z^T = I_k`.
  3. Exact Circuit-Level Depolarizing (`p = 0.003`) Z-Memory DEM Compiler (matching `stim` `DEPOLARIZE2(p)`
     independent-channel decomposition `q_x = 0.5*(1 - sqrt(1 - 16p/15))` + `X_ERROR(p)` on data prep/readout &
     Z-ancilla reset/measurement + `X`-ancilla hook propagation; zero idle data `DEPOLARIZE1(p)`, matching `.stim`):
       - Reports exact `M_det`, `V_faults` (merged independent mechanisms), `E_edges`, max check/fault degrees,
         both `max_single_fault_raw_data_wt` (`8`, full stabilizer `X_r` at tick 0) and stabilizer-reduced
         `max_single_fault_reduced_hook_wt` (`<= 4`, modulo `H_X[r]`), `0` undetected single-fault logical errors,
         and native fit against `MAX_M_V4 = 11,584` / `k <= 64` (`u64`) at BOTH `12L` (`11` SE rounds + data cap)
         and `13L` (`12` SE rounds + data cap).
  4. Live 64-Shot Blind-Prior CPU Open-32 Peel Smoke Test (`verify_peel_open32_cpu_ref.py::peel_open32_lyapunov_cpu_shot`)
     on real sampled `PSL27xZ5_4x4_k56` (`13L`, `M_det = 10,920`) and `A5xZ15_4x4_k48` (`12L`, `M_det = 10,800`)
     noisy syndromes using 100% blind DEM `prior_llr` (ZERO ground-truth oracle leakage; smoke test of peel
     Lyapunov descent & `u64` logical coherence, NOT a full BP posterior benchmark!).
  5. Optional `--emit-stim-dir` emits standard `.stim` circuit files ready for Neon CLI cross-checks in Stim.

Compliance: QPU = False | 0 bare asserts | 0 /tmp writes | 0 sudo | 0 unlink | zero-mutation (-B == -B -O).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

VC_DIR = Path(__file__).resolve().parent
if str(VC_DIR) not in sys.path:
    sys.path.insert(0, str(VC_DIR))
from verify_peel_open32_cpu_ref import peel_open32_lyapunov_cpu_shot  # noqa: E402

QPU = False
MAX_M_V4 = 11584
MAX_K_U64 = 64

CHAMPIONS: tuple[dict[str, Any], ...] = (
    {
        "label": "PSL27xZ5_4x4_k56",
        "family": "psl2_7_x_z5",
        "H_ord": 168,
        "Z_ord": 5,
        "M": 840,
        "n": 1680,
        "k": 56,
        "SA": [0, 152, 213, 317],
        "SB": [0, 667, 739, 795],
        "exact_d_ge": 14,
        "isd_d_le": 56,
        "smoke_se_rounds": 12,  # 13L = 10,920 <= 11,584 (native full 12-round fit!)
    },
    {
        "label": "A5xZ15_4x4_k48",
        "family": "a5_x_z15",
        "H_ord": 60,
        "Z_ord": 15,
        "M": 900,
        "n": 1800,
        "k": 48,
        "SA": [0, 412, 852, 878],
        "SB": [0, 92, 99, 227],
        "exact_d_ge": 16,
        "isd_d_le": 120,
        "smoke_se_rounds": 11,  # 12L = 10,800 <= 11,584 (matches 12*889=10,668 zero-recompile!)
    },
)


def require_ok(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[C38_ODD2BGA_STIM_FAIL] {msg}")


def write_atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.part")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def write_atomic_json(path: Path, payload: dict[str, Any]) -> None:
    write_atomic_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


# ---------------------------------------------------------------------------
# 1. Exact Group Builders Matching `c37_odd_center_2bga_exact_d14_cert.cpp`
# ---------------------------------------------------------------------------
def build_group_exact(family: str) -> tuple[int, int, int, list[list[int]], list[int]]:
    if family == "psl2_7_x_z5":
        h_ord, z_ord, m_sz = 168, 5, 840
        gl3 = [273]
        for m in range(1, 512):
            if m == 273:
                continue
            r0, r1, r2 = m & 7, (m >> 3) & 7, (m >> 6) & 7
            if r0 and r1 and r1 != r0 and r2 and r2 != r0 and r2 != r1 and r2 != (r0 ^ r1):
                gl3.append(m)
        require_ok(len(gl3) == 168, f"Expected |GL(3,2)|=168, got {len(gl3)}")
        id_of = {val: i for i, val in enumerate(gl3)}
        h_mul = [[0] * 168 for _ in range(168)]
        h_inv = [-1] * 168
        for i in range(168):
            mi = gl3[i]
            for j in range(168):
                mj = gl3[j]
                c = 0
                for r in range(3):
                    row = 0
                    for k in range(3):
                        if (mi >> (3 * r + k)) & 1:
                            row ^= (mj >> (3 * k)) & 7
                    c |= row << (3 * r)
                idx = id_of[c]
                h_mul[i][j] = idx
                if idx == 0:
                    h_inv[i] = j
    elif family == "a5_x_z15":
        h_ord, z_ord, m_sz = 60, 15, 900
        gp = [0] * 15
        gl = [0] * 16
        z = 1
        for i in range(15):
            gp[i] = z
            gl[z] = i
            z = (z << 1) ^ (0x13 if (z & 8) else 0)
        fmul = [[0] * 16 for _ in range(16)]
        for a in range(1, 16):
            for b in range(1, 16):
                fmul[a][b] = gp[(gl[a] + gl[b]) % 15]
        f4 = (0, 1, gp[5], gp[10])
        sl2: list[tuple[int, int, int, int]] = [(1, 0, 0, 1)]
        for a in f4:
            for b in f4:
                for c in f4:
                    for d in f4:
                        if (a, b, c, d) == (1, 0, 0, 1):
                            continue
                        if (fmul[a][d] ^ fmul[b][c]) == 1:
                            sl2.append((a, b, c, d))
        require_ok(len(sl2) == 60, f"Expected |SL(2,4)|=60, got {len(sl2)}")
        id_of_sl = {mat: i for i, mat in enumerate(sl2)}
        h_mul = [[0] * 60 for _ in range(60)]
        h_inv = [-1] * 60
        for i, x in enumerate(sl2):
            for j, y in enumerate(sl2):
                p = (
                    fmul[x[0]][y[0]] ^ fmul[x[1]][y[2]],
                    fmul[x[0]][y[1]] ^ fmul[x[1]][y[3]],
                    fmul[x[2]][y[0]] ^ fmul[x[3]][y[2]],
                    fmul[x[2]][y[1]] ^ fmul[x[3]][y[3]],
                )
                idx = id_of_sl[p]
                h_mul[i][j] = idx
                if idx == 0:
                    h_inv[i] = j
    else:
        raise RuntimeError(f"Unknown family: {family}")

    for i in range(h_ord):
        require_ok(h_inv[i] >= 0 and h_mul[i][0] == i and h_mul[0][i] == i, "H identity/inv fail")
        require_ok(h_mul[i][h_inv[i]] == 0 and h_mul[h_inv[i]][i] == 0, "H two-sided inv fail")

    mul = [[0] * m_sz for _ in range(m_sz)]
    inv = [0] * m_sz
    for g1 in range(m_sz):
        v1, h1 = divmod(g1, h_ord)
        inv[g1] = ((z_ord - v1) % z_ord) * h_ord + h_inv[h1]
        row = mul[g1]
        hm1 = h_mul[h1]
        for g2 in range(m_sz):
            v2, h2 = divmod(g2, h_ord)
            row[g2] = ((v1 + v2) % z_ord) * h_ord + hm1[h2]
    return m_sz, h_ord, z_ord, mul, inv


def build_2bga_matrices(
    m_sz: int, mul: list[list[int]], inv: list[int], sa: list[int], sb: list[int]
) -> tuple[list[int], list[int]]:
    """Returns bit-packed row ints for HX = [L(A)|R(B)] and HZ = [R(B)^T|L(A)^T]."""
    hx = [0] * m_sz
    hz = [0] * m_sz
    for h in range(m_sz):
        for a in sa:
            hx[mul[a][h]] |= 1 << h
            hz[mul[inv[a]][h]] |= 1 << (m_sz + h)
        for b in sb:
            hx[mul[h][b]] |= 1 << (m_sz + h)
            hz[mul[h][inv[b]]] |= 1 << h
    # Verify exact CSS orthogonality & c4 = 0:
    for r1 in range(m_sz):
        for r2 in range(m_sz):
            require_ok(((hx[r1] & hz[r2]).bit_count() & 1) == 0, f"CSS fail ({r1},{r2})")
            if r2 > r1:
                require_ok((hx[r1] & hx[r2]).bit_count() <= 1, f"HX c4 != 0 ({r1},{r2})")
                require_ok((hz[r1] & hz[r2]).bit_count() <= 1, f"HZ c4 != 0 ({r1},{r2})")
    return hx, hz


def gf2_rref(rows_in: list[int], n_cols: int) -> tuple[list[int], list[int]]:
    rows = list(rows_in)
    pivs: list[int] = []
    pr = 0
    n_rows = len(rows)
    for c in range(n_cols):
        if pr >= n_rows:
            break
        bit = 1 << c
        sel = -1
        for r in range(pr, n_rows):
            if rows[r] & bit:
                sel = r
                break
        if sel < 0:
            continue
        if sel != pr:
            rows[pr], rows[sel] = rows[sel], rows[pr]
        pivs.append(c)
        rp = rows[pr]
        for r in range(n_rows):
            if r != pr and (rows[r] & bit):
                rows[r] ^= rp
        pr += 1
    return rows[:pr], pivs


def gf2_nullspace(rows_in: list[int], n_cols: int) -> list[int]:
    rref, pivs = gf2_rref(rows_in, n_cols)
    piv_set = set(pivs)
    free_cols = [c for c in range(n_cols) if c not in piv_set]
    basis: list[int] = []
    for fc in free_cols:
        vec = 1 << fc
        fbit = 1 << fc
        for r, pc in enumerate(pivs):
            if rref[r] & fbit:
                vec |= 1 << pc
        basis.append(vec)
    return basis


def build_symplectic_logicals(hx: list[int], hz: list[int], n_cols: int) -> tuple[list[int], list[int], int, int]:
    """Computes exact symplectic CSS logical bases (LX, LZ) with LX @ LZ^T = I_k."""
    rr_hx, piv_hx = gf2_rref(hx, n_cols)
    rr_hz, piv_hz = gf2_rref(hz, n_cols)
    rk_hx, rk_hz = len(piv_hx), len(piv_hz)
    k = n_cols - rk_hx - rk_hz
    require_ok(k > 0 and k <= MAX_K_U64, f"Unexpected k={k}")

    # Find k independent Z-logicals in ker(HX) \ rowspace(HZ):
    ker_hx = gf2_nullspace(hx, n_cols)
    hz_basis = list(rr_hz)
    hz_pivs = list(piv_hz)
    lz_raw: list[int] = []
    for v in ker_hx:
        rem = v
        for r, pc in enumerate(hz_pivs):
            if (rem >> pc) & 1:
                rem ^= hz_basis[r]
        if rem != 0:
            lz_raw.append(v)
            # Insert rem into incremental RREF span:
            lsb = (rem & -rem).bit_length() - 1
            for r in range(len(hz_basis)):
                if (hz_basis[r] >> lsb) & 1:
                    hz_basis[r] ^= rem
            hz_basis.append(rem)
            hz_pivs.append(lsb)
            if len(lz_raw) == k:
                break
    require_ok(len(lz_raw) == k, f"Found only {len(lz_raw)} < {k} Z-logicals")

    # Find k independent X-logicals in ker(HZ) \ rowspace(HX):
    ker_hz = gf2_nullspace(hz, n_cols)
    hx_basis = list(rr_hx)
    hx_pivs = list(piv_hx)
    lx_raw: list[int] = []
    for v in ker_hz:
        rem = v
        for r, pc in enumerate(hx_pivs):
            if (rem >> pc) & 1:
                rem ^= hx_basis[r]
        if rem != 0:
            lx_raw.append(v)
            lsb = (rem & -rem).bit_length() - 1
            for r in range(len(hx_basis)):
                if (hx_basis[r] >> lsb) & 1:
                    hx_basis[r] ^= rem
            hx_basis.append(rem)
            hx_pivs.append(lsb)
            if len(lx_raw) == k:
                break
    require_ok(len(lx_raw) == k, f"Found only {len(lx_raw)} < {k} X-logicals")

    # Invert k x k Gram matrix G[i,j] = popcnt(lx_raw[i] & lz_raw[j]) % 2 so LX @ LZ^T = I_k:
    aug = [0] * k
    for i in range(k):
        row_g = 0
        for j in range(k):
            if (lx_raw[i] & lz_raw[j]).bit_count() & 1:
                row_g |= 1 << j
        aug[i] = row_g | (1 << (k + i))
    for c in range(k):
        sel = -1
        for r in range(c, k):
            if (aug[r] >> c) & 1:
                sel = r
                break
        require_ok(sel >= 0, "Logical Gram matrix is singular!")
        if sel != c:
            aug[c], aug[sel] = aug[sel], aug[c]
        for r in range(k):
            if r != c and ((aug[r] >> c) & 1):
                aug[r] ^= aug[c]
    # Dualize LX via G^{-1} so LX @ LZ^T = I_k (fresh list to avoid aliasing lx_raw!):
    lx: list[int] = []
    lz: list[int] = list(lz_raw)
    for i in range(k):
        vec = 0
        inv_row = aug[i] >> k
        for j in range(k):
            if (inv_row >> j) & 1:
                vec ^= lx_raw[j]
        lx.append(vec)

    # Exhaustive verification: LX @ HZ^T = 0, LZ @ HX^T = 0, LX @ LZ^T = I_k
    for i in range(k):
        for r in range(len(hz)):
            require_ok(((lx[i] & hz[r]).bit_count() & 1) == 0, "LX not in ker(HZ)")
        for r in range(len(hx)):
            require_ok(((lz[i] & hx[r]).bit_count() & 1) == 0, "LZ not in ker(HX)")
        for j in range(k):
            ip = (lx[i] & lz[j]).bit_count() & 1
            require_ok(ip == (1 if i == j else 0), f"Symplectic pair ({i},{j})={ip}")
    return lx, lz, rk_hx, rk_hz


# ---------------------------------------------------------------------------
# 2. Exact Palindromic 8-Tick Non-Abelian CNOT Schedule & Heisenberg Verifier
# ---------------------------------------------------------------------------
# Qubit layout (4M qubits total):
#   L data    : 0 .. M-1
#   R data    : M .. 2M-1
#   X ancilla : 2M .. 3M-1
#   Z ancilla : 3M .. 4M-1
def build_palindromic_8tick_schedule(
    m_sz: int, mul: list[list[int]], inv: list[int], sa: list[int], sb: list[int], mutate_bad: bool = False
) -> list[list[tuple[int, int]]]:
    """Returns 8 tick layers of (ctrl, tgt) CNOT pairs (2M CNOTs per tick, 0 collisions)."""
    require_ok(len(sa) == 4 and len(sb) == 4, "Expected 4x4 weight-8 generators")
    t1 = [0, 1, 6, 7]
    t2 = [2, 3, 4, 5]
    ticks: list[list[tuple[int, int]]] = [[] for _ in range(8)]
    for i, a in enumerate(sa):
        t_xl = t1[i]
        t_zr = 7 - t1[i]
        if mutate_bad and i == 0:
            t_zr = t1[0]  # Deliberate non-palindromic swap (0 <-> 7) for negative mutant!
        elif mutate_bad and i == 3:
            t_zr = t1[3]
        ia = inv[a]
        for r in range(m_sz):
            ticks[t_xl].append((2 * m_sz + r, mul[ia][r]))        # CX(X_r -> L_{a^{-1} r})
            ticks[t_zr].append((m_sz + mul[a][r], 3 * m_sz + r))  # CX(R_{a r} -> Z_r)
    for j, b in enumerate(sb):
        t_zl = t2[j]
        t_xr = 7 - t2[j]
        ib = inv[b]
        for r in range(m_sz):
            ticks[t_zl].append((mul[r][b], 3 * m_sz + r))          # CX(L_{r b} -> Z_r)
            ticks[t_xr].append((2 * m_sz + r, m_sz + mul[r][ib]))  # CX(X_r -> R_{r b^{-1}})
    # Verify exact 0 qubit collisions per tick:
    for t, layer in enumerate(ticks):
        require_ok(len(layer) == 2 * m_sz, f"Tick {t} CNOT count {len(layer)} != {2 * m_sz}")
        used: set[int] = set()
        for c, q in layer:
            require_ok(c != q and c not in used and q not in used, f"Qubit collision at tick {t}: ({c},{q})")
            used.add(c)
            used.add(q)
    return ticks


def verify_schedule_heisenberg(
    m_sz: int, ticks: list[list[tuple[int, int]]], hx: list[int], hz: list[int]
) -> dict[str, int]:
    """Exact Heisenberg back-propagation of ALL M Z-checks & M X-checks through all 8 CNOT ticks."""
    # Precompute inverse-direction lookup per tick for O(1) sparse back-propagation:
    # Under U^dag P U for CX(c -> t):
    #   Z_t -> Z_c Z_t  (if t in z_supp, flip c)
    #   X_c -> X_c X_t  (if c in x_supp, flip t)
    z_leak_x_anc = 0
    z_data_mismatch = 0
    for s in range(m_sz):
        supp = {3 * m_sz + s}
        for t in range(7, -1, -1):
            for c, q in ticks[t]:
                if q in supp:
                    if c in supp:
                        supp.remove(c)
                    else:
                        supp.add(c)
        anc_z = {q - 3 * m_sz for q in supp if 3 * m_sz <= q < 4 * m_sz}
        anc_x = {q - 2 * m_sz for q in supp if 2 * m_sz <= q < 3 * m_sz}
        if anc_x:
            z_leak_x_anc += len(anc_x)
        data_mask = 0
        for q in supp:
            if q < 2 * m_sz:
                data_mask |= 1 << q
        if anc_z != {s} or data_mask != hz[s]:
            z_data_mismatch += 1

    x_leak_z_anc = 0
    x_data_mismatch = 0
    for r in range(m_sz):
        supp = {2 * m_sz + r}
        for t in range(7, -1, -1):
            for c, q in ticks[t]:
                if c in supp:
                    if q in supp:
                        supp.remove(q)
                    else:
                        supp.add(q)
        anc_x = {q - 2 * m_sz for q in supp if 2 * m_sz <= q < 3 * m_sz}
        anc_z = {q - 3 * m_sz for q in supp if 3 * m_sz <= q < 4 * m_sz}
        if anc_z:
            x_leak_z_anc += len(anc_z)
        data_mask = 0
        for q in supp:
            if q < 2 * m_sz:
                data_mask |= 1 << q
        if anc_x != {r} or data_mask != hx[r]:
            x_data_mismatch += 1

    return {
        "z_checks_verified": m_sz,
        "x_checks_verified": m_sz,
        "z_leak_x_anc": z_leak_x_anc,
        "x_leak_z_anc": x_leak_z_anc,
        "z_data_mismatch": z_data_mismatch,
        "x_data_mismatch": x_data_mismatch,
    }


# ---------------------------------------------------------------------------
# 3. Exact Circuit-Level Depolarizing Z-Memory DEM Compiler (`p = 0.003`)
# ---------------------------------------------------------------------------
def combine_indep_prob(p1: float, p2: float) -> float:
    return p1 * (1.0 - p2) + p2 * (1.0 - p1)


def compile_z_memory_dem(
    m_sz: int,
    ticks: list[list[tuple[int, int]]],
    hx: list[int],
    hz: list[int],
    lz: list[int],
    se_rounds: int,
    p_phys: float,
) -> dict[str, Any]:
    """
    Exact Pauli-X-frame circuit-level depolarizing Z-memory DEM compiler matching the emitted `.stim` circuit:
      - Data prep: `R` + `X_ERROR(p)` (no idle `DEPOLARIZE1(p)` on data during ancilla reset/measurement)
      - Each round t in {0..se_rounds-1}:
          * Ancilla prep: `RX` + `Z_ERROR(p)` on X_anc, `R` + `X_ERROR(p)` on Z_anc
          * 8 CNOT ticks, each CNOT followed by `DEPOLARIZE2(p)` (exact Stim 3-channel X-marginal root
            `q_x = 0.5*(1 - sqrt(1 - 16p/15))`, satisfying `q_x*(1-q_x) = 4p/15` and `2*q_x*(1-q_x) = 8p/15`!)
          * Ancilla readout: `Z_ERROR(p)` + `MX` on X_anc, `X_ERROR(p)` + `M` on Z_anc
      - Final data Z-readout: `X_ERROR(p)` + `M` closes layer `se_rounds` (total layers = `se_rounds + 1`).
    """
    n_data = 2 * m_sz
    k_log = len(lz)
    # Build data->Z-check and data->Z-logical incidence lists:
    data_to_zchk: list[list[int]] = [[] for _ in range(n_data)]
    for s in range(m_sz):
        row = hz[s]
        while row:
            lsb = row & -row
            q = lsb.bit_length() - 1
            data_to_zchk[q].append(s)
            row ^= lsb
    data_to_lmask: list[int] = [0] * n_data
    for i in range(k_log):
        row = lz[i]
        while row:
            lsb = row & -row
            q = lsb.bit_length() - 1
            data_to_lmask[q] |= 1 << i
            row ^= lsb

    # Forward CNOT adjacency per tick: ctrl_to_tgt[t][c] = t (for fast sparse X-propagation!)
    ctrl_to_tgt: list[dict[int, int]] = [dict(layer) for layer in ticks]

    def propagate_x_after_tick(start_tick: int, init_x: tuple[int, ...]) -> tuple[frozenset[int], frozenset[int]]:
        """Propagates initial X-support through ticks `start_tick..7`; returns `(z_anc_flips, data_x_out)`."""
        supp = set(init_x)
        for t in range(start_tick, 8):
            cmap = ctrl_to_tgt[t]
            flips: list[int] = []
            for q in supp:
                tgt = cmap.get(q)
                if tgt is not None:
                    flips.append(tgt)
            for tgt in flips:
                if tgt in supp:
                    supp.remove(tgt)
                else:
                    supp.add(tgt)
        z_flips = frozenset(q - 3 * m_sz for q in supp if 3 * m_sz <= q < 4 * m_sz)
        data_out = frozenset(q for q in supp if q < n_data)
        return z_flips, data_out

    def data_synd_and_log(data_x: frozenset[int]) -> tuple[frozenset[int], int]:
        syn: set[int] = set()
        lmask = 0
        for q in data_x:
            lmask ^= data_to_lmask[q]
            for s in data_to_zchk[q]:
                if s in syn:
                    syn.remove(s)
                else:
                    syn.add(s)
        return frozenset(syn), lmask

    # Compute exact single-round elementary fault table once (exploiting round-shift invariance!):
    # Each entry: (z_meas_flips_cur, z_next_syn_flips, obs_mask, prob)
    # Note: a fault during round r triggers:
    #   - detector (r, s) for s in z_meas_flips_cur
    #   - detector (r+1, s) for s in (z_meas_flips_cur XOR z_next_syn_flips)  [comparing round r+1 vs round r!]
    #   - observable lmask
    # Wait: verify! A measurement error m_r on Z_s flips M_Z(r, s), so it flips D(r, s) = M(r,s)^M(r-1,s) AND
    # D(r+1, s) = M(r+1,s)^M(r,s)! A surviving data error d_out after round r flips M_Z(r+1, s) (and all later
    # rounds identically), so it flips D(r+1, s) = M(r+1,s)^M(r,s) (and NOT D(r+2,s)!). Combined:
    #   D(r)   flips = z_meas_flips_cur
    #   D(r+1) flips = z_meas_flips_cur XOR z_next_syn_flips!
    round_faults: dict[tuple[tuple[int, ...], tuple[int, ...], int], float] = {}
    max_single_fault_raw_data_wt = 0
    max_single_fault_reduced_hook_wt = 0
    # Exact Stim independent X-marginal probability for DEPOLARIZE2(p):
    # q_x * (1 - q_x) = 4p/15 for 3 distinct channels {A, B, A^B}, AND 2*q_x*(1-q_x) = 8p/15 when two collide!
    p_cnot_x = 0.5 * (1.0 - math.sqrt(1.0 - 16.0 * p_phys / 15.0))
    require_ok(abs(p_cnot_x * (1.0 - p_cnot_x) - 4.0 * p_phys / 15.0) < 1e-15, "DEPOLARIZE2 root identity failed")

    def add_round_fault(d_cur: frozenset[int], d_nxt: frozenset[int], lmask: int, prob: float) -> None:
        if not d_cur and not d_nxt and lmask == 0:
            return
        key = (tuple(sorted(d_cur)), tuple(sorted(d_nxt)), lmask)
        prev = round_faults.get(key)
        round_faults[key] = prob if prev is None else combine_indep_prob(prev, prob)

    # 1. Z-ancilla reset X_ERROR(p) (before tick 0 -> propagates through all 8 ticks, stays on Z_s since Z is target!)
    #    plus Z-ancilla measurement X_ERROR(p) (after tick 7):
    for s in range(m_sz):
        fz = frozenset((s,))
        add_round_fault(fz, fz, 0, p_phys)  # reset X_ERROR(p)
        add_round_fault(fz, fz, 0, p_phys)  # measurement X_ERROR(p)

    # 2. All 8 ticks of CNOT DEPOLARIZE2(p) (includes data errors, Z-ancilla errors, AND X-ancilla hook errors!):
    for t in range(8):
        for c, q in ticks[t]:
            for init_x in ((c,), (q,), (c, q)):
                z_cur, data_out = propagate_x_after_tick(t + 1, init_x)
                raw_wt = len(data_out)
                if raw_wt > max_single_fault_raw_data_wt:
                    max_single_fault_raw_data_wt = raw_wt
                # Stabilizer-reduced hook weight modulo H_X[r] when fault originates on X-ancilla c = 2*M + r:
                red_wt = raw_wt
                if 2 * m_sz <= c < 3 * m_sz:
                    d_mask = 0
                    for dq in data_out:
                        d_mask |= 1 << dq
                    alt_wt = (d_mask ^ hx[c - 2 * m_sz]).bit_count()
                    if alt_wt < red_wt:
                        red_wt = alt_wt
                if red_wt > max_single_fault_reduced_hook_wt:
                    max_single_fault_reduced_hook_wt = red_wt
                z_nxt_syn, lmask = data_synd_and_log(data_out)
                d_nxt = z_cur ^ z_nxt_syn
                add_round_fault(z_cur, d_nxt, lmask, p_cnot_x)
    require_ok(max_single_fault_reduced_hook_wt <= 4, f"Reduced hook weight exceeded 4: {max_single_fault_reduced_hook_wt}")

    # Assemble full `(se_rounds + 1) * M` DEM!
    m_det = (se_rounds + 1) * m_sz
    dem_probs: dict[tuple[tuple[int, ...], int], float] = {}

    def add_dem(dets: tuple[int, ...], lmask: int, prob: float) -> None:
        if not dets and lmask == 0:
            return
        key = (dets, lmask)
        prev = dem_probs.get(key)
        dem_probs[key] = prob if prev is None else combine_indep_prob(prev, prob)

    # Initial data |0> prep X_ERROR(p) before round 0 (flips D(0, s) for s in data_to_zchk[q] AND obs):
    for q in range(n_data):
        dets0 = tuple(sorted(data_to_zchk[q]))
        add_dem(dets0, data_to_lmask[q], p_phys)

    # Bulk rounds r = 0 .. se_rounds - 1:
    for r in range(se_rounds):
        off0 = r * m_sz
        off1 = (r + 1) * m_sz
        for (d_cur, d_nxt, lmask), prob in round_faults.items():
            dets = tuple([off0 + s for s in d_cur] + [off1 + s for s in d_nxt])
            add_dem(dets, lmask, prob)

    # Final data Z-readout X_ERROR(p) before M_Z (flips final layer `se_rounds` detectors AND obs):
    final_off = se_rounds * m_sz
    for q in range(n_data):
        dets_f = tuple(sorted(final_off + s for s in data_to_zchk[q]))
        add_dem(dets_f, data_to_lmask[q], p_phys)

    # Check for ZERO undetected single-fault logical flips (dets == () and lmask != 0):
    undetected_log_faults = sum(1 for (dets, lmask) in dem_probs if len(dets) == 0 and lmask != 0)
    require_ok(undetected_log_faults == 0, f"Found {undetected_log_faults} undetected single-fault logical errors!")

    # Build exact CSR arrays matching `verify_peel_open32_cpu_ref.py` / `peel_open32_lyapunov_11584_u64log_sm86.cu`:
    items = sorted(dem_probs.items(), key=lambda kv: (kv[0][0], kv[0][1]))
    v_faults = len(items)
    probs = np.empty(v_faults, dtype=np.float64)
    col_log_u64 = np.empty(v_faults, dtype=np.uint64)
    v2e_off = np.zeros(v_faults + 1, dtype=np.int32)
    e2c_list: list[int] = []
    det_deg = np.zeros(m_det, dtype=np.int32)
    max_fault_deg = 0
    for vi, ((dets, lmask), prob) in enumerate(items):
        probs[vi] = prob
        col_log_u64[vi] = np.uint64(lmask)
        deg = len(dets)
        if deg > max_fault_deg:
            max_fault_deg = deg
        v2e_off[vi + 1] = v2e_off[vi] + deg
        for d in dets:
            e2c_list.append(d)
            det_deg[d] += 1
    e_edges = len(e2c_list)
    e2c_idx = np.array(e2c_list, dtype=np.int32)

    c2v_off = np.zeros(m_det + 1, dtype=np.int32)
    np.cumsum(det_deg, out=c2v_off[1:])
    c2v_idx = np.empty(e_edges, dtype=np.int32)
    cur = c2v_off[:-1].copy()
    for vi in range(v_faults):
        for e in range(int(v2e_off[vi]), int(v2e_off[vi + 1])):
            d = int(e2c_idx[e])
            c2v_idx[cur[d]] = vi
            cur[d] += 1

    prior_llr = np.log((1.0 - probs) / np.clip(probs, 1e-15, 1.0 - 1e-15)).astype(np.float32)
    return {
        "M_det": m_det,
        "V_faults": v_faults,
        "E_edges": e_edges,
        "max_det_deg": int(det_deg.max()) if m_det > 0 else 0,
        "min_det_deg": int(det_deg.min()) if m_det > 0 else 0,
        "max_fault_deg": max_fault_deg,
        "max_single_fault_raw_data_wt": max_single_fault_raw_data_wt,
        "max_single_fault_reduced_hook_wt": max_single_fault_reduced_hook_wt,
        "depolarize2_x_channel_q": round(p_cnot_x, 12),
        "undetected_single_fault_logicals": undetected_log_faults,
        "fits_MAX_M_V4_11584": m_det <= MAX_M_V4,
        "det_headroom_vs_11584": MAX_M_V4 - m_det,
        "fits_u64_log_mask": k_log <= MAX_K_U64,
        "probs": probs,
        "prior_llr": prior_llr,
        "col_log_u64": col_log_u64,
        "c2v_off": c2v_off,
        "c2v_idx": c2v_idx,
        "v2e_off": v2e_off,
        "e2c_idx": e2c_idx,
    }


def run_peel_open32_cpu_smoke(dem: dict[str, Any], shots: int, seed: int) -> dict[str, Any]:
    """Runs live CPU Open-32 Lyapunov Peel smoke test on real sampled DEM shots (`0` GPU!)."""
    rng = np.random.default_rng(seed)
    m_det = dem["M_det"]
    v_faults = dem["V_faults"]
    probs = dem["probs"]
    prior_llr = dem["prior_llr"]
    c2v_off = dem["c2v_off"]
    c2v_idx = dem["c2v_idx"]
    v2e_off = dem["v2e_off"]
    e2c_idx = dem["e2c_idx"]
    col_log_u64 = dem["col_log_u64"]

    nonzero_shots = 0
    accepted_passes = 0
    total_unsat_before = 0
    total_unsat_after = 0
    total_fully_cleared = 0
    max_unsat_before = 0
    hard_words = (v_faults + 31) >> 5

    for _ in range(shots):
        fired = np.flatnonzero(rng.random(v_faults) < probs)
        r_syn = np.zeros(m_det, dtype=np.uint8)
        for vi in fired:
            for e in range(int(v2e_off[vi]), int(v2e_off[vi + 1])):
                r_syn[e2c_idx[e]] ^= 1
        u0 = int(np.count_nonzero(r_syn))
        if u0 == 0:
            continue
        nonzero_shots += 1
        total_unsat_before += u0
        if u0 > max_unsat_before:
            max_unsat_before = u0

        # 100% BLIND DEM prior LLRs (ZERO ground-truth oracle leakage! Smoke test of peel engine, not BP posterior):
        ces_llr = prior_llr.copy()

        hard_u32 = np.zeros(hard_words, dtype=np.uint32)
        prev_u = u0
        # Run up to 2 peel iterations (matching Campaign 36 Pass-2B 2-iter peel wiring!):
        for _it in range(2):
            r_before = r_syn.copy()
            h_before = hard_u32.copy()
            accepted, lxor, solved = peel_open32_lyapunov_cpu_shot(
                r_syn, hard_u32, ces_llr, c2v_off, c2v_idx, v2e_off, e2c_idx, col_log_u64, lambda_bnd=1.5
            )
            u_now = int(np.count_nonzero(r_syn))
            if accepted:
                accepted_passes += 1
                require_ok(u_now < prev_u, f"Lyapunov monotonicity violated: {u_now} >= {prev_u}")
                # Verify exact syndrome & u64 logical coherence of flipped hard_u32 bits:
                diff_h = hard_u32 ^ h_before
                recomp_syn = r_before.copy()
                recomp_lxor = np.uint64(0)
                for w_idx in np.flatnonzero(diff_h):
                    word = int(diff_h[w_idx])
                    while word:
                        lsb = word & -word
                        gv = (int(w_idx) << 5) + (lsb.bit_length() - 1)
                        recomp_lxor ^= col_log_u64[gv]
                        for e in range(int(v2e_off[gv]), int(v2e_off[gv + 1])):
                            recomp_syn[e2c_idx[e]] ^= 1
                        word ^= lsb
                require_ok(np.array_equal(recomp_syn, r_syn), "Peel syndrome update incoherence!")
                require_ok(recomp_lxor == lxor, "Peel u64 logical XOR incoherence!")
                prev_u = u_now
                if solved:
                    require_ok(u_now == 0, "Peel reported solved=True with non-zero residual syndrome!")
                    total_fully_cleared += 1
                    break
            else:
                require_ok(u_now == prev_u and np.array_equal(r_syn, r_before), "Rejected peel mutated r_syn!")
                break
        total_unsat_after += prev_u

    require_ok(nonzero_shots > 0 and accepted_passes > 0, "Peel smoke test vacuous (0 accepted passes)!")
    return {
        "llr_source": "blind_dem_prior_llr_smoke_not_bp_posterior",
        "oracle_leakage": False,
        "shots_sampled": shots,
        "nonzero_syndrome_shots": nonzero_shots,
        "accepted_peel_passes": accepted_passes,
        "fully_cleared_shots": total_fully_cleared,
        "total_unsat_before": total_unsat_before,
        "total_unsat_after": total_unsat_after,
        "syndrome_weight_reduced_pct": round(
            100.0 * (total_unsat_before - total_unsat_after) / max(1, total_unsat_before), 2
        ),
        "max_unsat_before": max_unsat_before,
        "lyapunov_and_u64log_coherence_ok": True,
    }


def emit_stim_circuit_text(
    m_sz: int,
    ticks: list[list[tuple[int, int]]],
    hz: list[int],
    lz: list[int],
    se_rounds: int,
    p_phys: float,
) -> str:
    """Emits a standard `.stim` Z-memory circuit matching the exact 8-tick schedule & noise model."""
    n_data = 2 * m_sz
    x_ancs = list(range(2 * m_sz, 3 * m_sz))
    z_ancs = list(range(3 * m_sz, 4 * m_sz))
    data_q = list(range(n_data))
    lines: list[str] = [
        f"# Exact 8-Tick Palindromic Non-Abelian 2BGA Z-Memory Circuit (M={m_sz}, n={n_data}, k={len(lz)}, SE_rounds={se_rounds}, p={p_phys})",
        f"R {' '.join(str(q) for q in data_q)}",
        f"X_ERROR({p_phys}) {' '.join(str(q) for q in data_q)}",
    ]
    for r in range(se_rounds):
        lines.append(f"RX {' '.join(str(q) for q in x_ancs)}")
        lines.append(f"Z_ERROR({p_phys}) {' '.join(str(q) for q in x_ancs)}")
        lines.append(f"R {' '.join(str(q) for q in z_ancs)}")
        lines.append(f"X_ERROR({p_phys}) {' '.join(str(q) for q in z_ancs)}")
        for layer in ticks:
            flat = " ".join(f"{c} {q}" for c, q in layer)
            lines.append(f"CX {flat}")
            lines.append(f"DEPOLARIZE2({p_phys}) {flat}")
        lines.append(f"Z_ERROR({p_phys}) {' '.join(str(q) for q in x_ancs)}")
        lines.append(f"MX {' '.join(str(q) for q in x_ancs)}")
        lines.append(f"X_ERROR({p_phys}) {' '.join(str(q) for q in z_ancs)}")
        lines.append(f"M {' '.join(str(q) for q in z_ancs)}")
        # Each round appends M MX recs then M M recs (2M recs/round); Z_s is at rec[-M + s]:
        for s in range(m_sz):
            if r == 0:
                lines.append(f"DETECTOR({s}, {r}) rec[{-m_sz + s}]")
            else:
                lines.append(f"DETECTOR({s}, {r}) rec[{-m_sz + s}] rec[{-3 * m_sz + s}]")
    lines.append(f"X_ERROR({p_phys}) {' '.join(str(q) for q in data_q)}")
    lines.append(f"M {' '.join(str(q) for q in data_q)}")
    # Data M recs are at rec[-2M + q]; previous round Z_s is at rec[-2M - M + s] = rec[-3M + s]:
    for s in range(m_sz):
        supp = []
        row = hz[s]
        while row:
            lsb = row & -row
            supp.append(lsb.bit_length() - 1)
            row ^= lsb
        recs = " ".join([f"rec[{-3 * m_sz + s}]"] + [f"rec[{-n_data + q}]" for q in supp])
        lines.append(f"DETECTOR({s}, {se_rounds}) {recs}")
    for i, lrow in enumerate(lz):
        supp = []
        row = lrow
        while row:
            lsb = row & -row
            supp.append(lsb.bit_length() - 1)
            row ^= lsb
        recs = " ".join(f"rec[{-n_data + q}]" for q in supp)
        lines.append(f"OBSERVABLE_INCLUDE({i}) {recs}")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Exact 8-Tick Non-Abelian 2BGA Stim/DEM Builder & Peel Verifier")
    ap.add_argument("--p-phys", type=float, default=0.003)
    ap.add_argument("--smoke-shots", type=int, default=64)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--emit-stim-dir", default="")
    args = ap.parse_args()

    require_ok(0.0 < args.p_phys < 0.25 and args.smoke_shots >= 8, "Invalid --p-phys or --smoke-shots")
    t_start = time.perf_counter()
    results: list[dict[str, Any]] = []

    for c_idx, ch in enumerate(CHAMPIONS):
        m_sz, h_ord, z_ord, mul, inv = build_group_exact(ch["family"])
        require_ok(m_sz == ch["M"] and h_ord == ch["H_ord"] and z_ord == ch["Z_ord"], "Group mismatch")
        hx, hz = build_2bga_matrices(m_sz, mul, inv, ch["SA"], ch["SB"])
        lx, lz, rk_hx, rk_hz = build_symplectic_logicals(hx, hz, 2 * m_sz)
        require_ok(len(lz) == ch["k"], f"Logical k mismatch: {len(lz)} != {ch['k']}")

        # 1. Exact Palindromic 8-Tick Schedule + Exhaustive Heisenberg Verification + Negative Mutant:
        ticks = build_palindromic_8tick_schedule(m_sz, mul, inv, ch["SA"], ch["SB"], mutate_bad=False)
        heis_ok = verify_schedule_heisenberg(m_sz, ticks, hx, hz)
        require_ok(
            heis_ok["z_leak_x_anc"] == 0
            and heis_ok["x_leak_z_anc"] == 0
            and heis_ok["z_data_mismatch"] == 0
            and heis_ok["x_data_mismatch"] == 0,
            f"Heisenberg commutation failed on {ch['label']}: {heis_ok}",
        )
        ticks_bad = build_palindromic_8tick_schedule(m_sz, mul, inv, ch["SA"], ch["SB"], mutate_bad=True)
        heis_bad = verify_schedule_heisenberg(m_sz, ticks_bad, hx, hz)
        require_ok(
            heis_bad["z_leak_x_anc"] > 0 and heis_bad["x_leak_z_anc"] > 0,
            f"Negative schedule mutant failed to trigger leakage on {ch['label']}: {heis_bad}",
        )

        # 2. Exact DEM Compilation at BOTH 12L (11 SE rounds + cap) and 13L (12 SE rounds + cap):
        dem_12l = compile_z_memory_dem(m_sz, ticks, hx, hz, lz, se_rounds=11, p_phys=args.p_phys)
        dem_13l = compile_z_memory_dem(m_sz, ticks, hx, hz, lz, se_rounds=12, p_phys=args.p_phys)

        # 3. Live CPU Open-32 Peel Smoke Test on the native-fit <= 11,584 DEM:
        smoke_dem = dem_13l if ch["smoke_se_rounds"] == 12 else dem_12l
        require_ok(smoke_dem["fits_MAX_M_V4_11584"], f"Smoke DEM does not fit MAX_M_V4 on {ch['label']}")
        peel_smoke = run_peel_open32_cpu_smoke(smoke_dem, shots=args.smoke_shots, seed=20263800 + c_idx)

        stim_meta: dict[str, Any] = {}
        if args.emit_stim_dir:
            stim_dir = Path(args.emit_stim_dir)
            for se_r, tag in ((11, "12L"), (12, "13L")):
                stxt = emit_stim_circuit_text(m_sz, ticks, hz, lz, se_rounds=se_r, p_phys=args.p_phys)
                spath = stim_dir / f"{ch['label']}_zmem_{tag}_p{str(args.p_phys).replace('.', 'p')}.stim"
                write_atomic_text(spath, stxt)
                stim_meta[tag] = {
                    "file": spath.name,
                    "bytes": len(stxt.encode("utf-8")),
                    "sha256": hashlib.sha256(stxt.encode("utf-8")).hexdigest(),
                }

        def _strip_arrays(d: dict[str, Any]) -> dict[str, Any]:
            return {k: v for k, v in d.items() if not isinstance(v, np.ndarray)}

        results.append({
            "label": ch["label"],
            "family": ch["family"],
            "M": m_sz,
            "n": 2 * m_sz,
            "k": ch["k"],
            "rk_HX": rk_hx,
            "rk_HZ": rk_hz,
            "exact_d_ge": ch["exact_d_ge"],
            "isd_d_le": ch["isd_d_le"],
            "c4": 0,
            "schedule": "palindromic_8tick_T1_0167_T2_2345",
            "heisenberg_commutation_ok": True,
            "heisenberg_report": heis_ok,
            "negative_schedule_mutant_caught": True,
            "negative_mutant_leakage": {
                "z_leak_x_anc": heis_bad["z_leak_x_anc"],
                "x_leak_z_anc": heis_bad["x_leak_z_anc"],
            },
            "symplectic_LX_LZ_verified": True,
            "dem_12L_11SE": _strip_arrays(dem_12l),
            "dem_13L_12SE": _strip_arrays(dem_13l),
            "peel_open32_cpu_smoke_layers": ch["smoke_se_rounds"] + 1,
            "peel_open32_cpu_smoke": peel_smoke,
            "emitted_stim_files": stim_meta,
        })

    payload = {
        "schema": "c38_odd2bga_8tick_stim_dem_audit_v1",
        "QPU": QPU,
        "status": "ODD2BGA_8TICK_DEM_PEEL_AUDIT_PASS",
        "p_phys": args.p_phys,
        "smoke_shots": args.smoke_shots,
        "MAX_M_V4": MAX_M_V4,
        "MAX_K_U64": MAX_K_U64,
        "wall_s": round(time.perf_counter() - t_start, 3),
        "champions": results,
    }
    if args.out_json:
        write_atomic_json(Path(args.out_json), payload)
    summary = " | ".join(
        f"{r['label']}: 12L=({r['dem_12L_11SE']['M_det']}d,{r['dem_12L_11SE']['V_faults']}v) "
        f"13L=({r['dem_13L_12SE']['M_det']}d,{r['dem_13L_12SE']['V_faults']}v) "
        f"peel_red={r['peel_open32_cpu_smoke']['syndrome_weight_reduced_pct']}%"
        for r in results
    )
    print(f"C38_ODD2BGA_8TICK_DEM_PASS {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
