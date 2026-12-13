#!/usr/bin/env python3
"""Bit-accurate CPU reference & multi-case self-test for peel_open32_lyapunov_11584_u64log_sm86_kernel (0 bare asserts)."""
from __future__ import annotations

import numpy as np

QPU = False
CLAY_PROOF = 0


def require_ok(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def peel_open32_lyapunov_cpu_shot(
    r_syn: np.ndarray,          # uint8 [M_det], updated in-place on accept
    hard_u32: np.ndarray,       # uint32 [(V_faults + 31) >> 5], updated in-place on accept
    ces_llr: np.ndarray,        # float32 [V_faults]
    c2v_off: np.ndarray,        # int32 [M_det + 1]
    c2v_idx: np.ndarray,        # int32 [E_edges]
    v2e_off: np.ndarray,        # int32 [V_faults + 1]
    e2c_idx: np.ndarray,        # int32 [E_edges]
    col_log_u64: np.ndarray,    # uint64 [V_faults]
    lambda_bnd: float = 1.5,
) -> tuple[bool, np.uint64, bool]:
    unsat = np.flatnonzero(r_syn & 1)
    if unsat.size == 0:
        return False, np.uint64(0), False
    tot_unsat_before = int(unsat.size)

    seed_c = int(unsat[0])
    in_sub = {seed_c: 0}
    sub_det = [seed_c]
    qh = 0
    while qh < len(sub_det) and len(sub_det) < 32:
        dc = sub_det[qh]
        for p in range(int(c2v_off[dc]), int(c2v_off[dc + 1])):
            if len(sub_det) >= 32:
                break
            gv = int(c2v_idx[p])
            raw_l = np.float32(ces_llr[gv])
            if (not np.isfinite(raw_l)) or float(abs(raw_l)) > 6.5:
                continue
            for e in range(int(v2e_off[gv]), int(v2e_off[gv + 1])):
                if len(sub_det) >= 32:
                    break
                nc = int(e2c_idx[e])
                if nc not in in_sub and (int(r_syn[nc]) & 1) != 0:
                    in_sub[nc] = len(sub_det)
                    sub_det.append(nc)
        if qh + 1 == len(sub_det) and len(sub_det) < 32:
            best_nc, best_l = -1, np.float32(np.finfo(np.float32).max)
            for p in range(int(c2v_off[dc]), int(c2v_off[dc + 1])):
                gv = int(c2v_idx[p])
                raw_l = np.float32(ces_llr[gv])
                al = np.float32(abs(raw_l)) if np.isfinite(raw_l) else np.float32(np.finfo(np.float32).max)
                if al < best_l:
                    for e in range(int(v2e_off[gv]), int(v2e_off[gv + 1])):
                        nc = int(e2c_idx[e])
                        if nc not in in_sub:
                            best_l, best_nc = al, nc
                            break
            if best_nc >= 0 and float(best_l) < 5.0:
                in_sub[best_nc] = len(sub_det)
                sub_det.append(best_nc)
        qh += 1

    # Exact insertion-sort tie-breaking matching GPU `pcost < s_cand_cost[pos - 1]` (`MAX_V_PEEL = 128`):
    seen_v: set[int] = set()
    cand_v: list[int] = []
    cand_cost: list[np.float32] = []
    cand_col32: list[int] = []
    lam32 = np.float32(lambda_bnd)
    for dc in sub_det:
        for p in range(int(c2v_off[dc]), int(c2v_off[dc + 1])):
            gv = int(c2v_idx[p])
            if gv in seen_v:
                continue
            seen_v.add(gv)
            col_m, out_deg = 0, 0
            for e in range(int(v2e_off[gv]), int(v2e_off[gv + 1])):
                lr = in_sub.get(int(e2c_idx[e]), 255)
                if lr < 32:
                    col_m ^= (1 << lr)
                else:
                    out_deg += 1
            raw_l = np.float32(ces_llr[gv])
            al = np.float32(abs(raw_l)) if np.isfinite(raw_l) else np.float32(1e6)
            pcost = np.float32(al + lam32 * np.float32(out_deg))
            if len(cand_v) < 128:
                pos = len(cand_v)
                cand_v.append(gv); cand_cost.append(pcost); cand_col32.append(col_m)
                while pos > 0 and pcost < cand_cost[pos - 1]:
                    cand_v[pos], cand_v[pos - 1] = cand_v[pos - 1], cand_v[pos]
                    cand_cost[pos], cand_cost[pos - 1] = cand_cost[pos - 1], cand_cost[pos]
                    cand_col32[pos], cand_col32[pos - 1] = cand_col32[pos - 1], cand_col32[pos]
                    pos -= 1
            elif pcost < cand_cost[127]:
                pos = 127
                cand_v[127], cand_cost[127], cand_col32[127] = gv, pcost, col_m
                while pos > 0 and pcost < cand_cost[pos - 1]:
                    cand_v[pos], cand_v[pos - 1] = cand_v[pos - 1], cand_v[pos]
                    cand_cost[pos], cand_cost[pos - 1] = cand_cost[pos - 1], cand_cost[pos]
                    cand_col32[pos], cand_col32[pos - 1] = cand_col32[pos - 1], cand_col32[pos]
                    pos -= 1

    m_loc, v_loc = len(sub_det), len(cand_v)
    rows = [sum(((cand_col32[c] >> r) & 1) << c for c in range(v_loc)) for r in range(m_loc)]
    rhs = [int(r_syn[sub_det[r]]) & 1 for r in range(m_loc)]
    piv_col, nonpiv, pr = [], [], 0
    for c in range(v_loc):
        sel = next((r for r in range(pr, m_loc) if (rows[r] >> c) & 1), -1)
        if sel < 0:
            nonpiv.append(c)
            continue
        rows[pr], rows[sel] = rows[sel], rows[pr]
        rhs[pr], rhs[sel] = rhs[sel], rhs[pr]
        piv_col.append(c)
        for r in range(m_loc):
            if r != pr and ((rows[r] >> c) & 1):
                rows[r] ^= rows[pr]
                rhs[r] ^= rhs[pr]
        pr += 1
    if pr <= 0 or any(rhs[r] != 0 for r in range(pr, m_loc)):
        return False, np.uint64(0), False

    K_np = min(len(nonpiv), 22)
    subsets = (
        [()]
        + [(nonpiv[i],) for i in range(K_np)]
        + [(nonpiv[ia], nonpiv[ib]) for ia in range(K_np) for ib in range(ia + 1, K_np)]
    )
    best_cost = np.float32(np.inf)
    best_mask = 0
    best_tid = 0x7FFFFFFF
    for tid_idx, sub_np in enumerate(subsets):
        emask = sum(1 << c for c in sub_np)
        for r in range(pr):
            bit = rhs[r]
            for c in sub_np:
                bit ^= (rows[r] >> c) & 1
            if bit:
                emask |= (1 << piv_col[r])
        csum = np.float32(0.0)
        for c in range(v_loc):
            if (emask >> c) & 1:
                csum = np.float32(csum + cand_cost[c])
        csum = csum if np.isfinite(csum) else np.float32(np.finfo(np.float32).max)
        if csum < best_cost or (csum == best_cost and tid_idx < best_tid):
            best_cost, best_mask, best_tid = csum, emask, tid_idx
    if best_tid >= len(subsets):
        return False, np.uint64(0), False

    old_unsat_sub = sum(int(r_syn[dc]) & 1 for dc in sub_det)
    sim_syn = (r_syn & 1).copy()
    bnd_delta = 0
    for c in range(v_loc):
        if not ((best_mask >> c) & 1):
            continue
        gv = cand_v[c]
        for e in range(int(v2e_off[gv]), int(v2e_off[gv + 1])):
            dc = int(e2c_idx[e])
            prev = int(sim_syn[dc])
            nxt = prev ^ 1
            sim_syn[dc] = nxt
            if dc not in in_sub:
                bnd_delta += (nxt - prev)

    if bnd_delta - old_unsat_sub >= 0:
        return False, np.uint64(0), False

    r_syn[:] = sim_syn
    lxor = np.uint64(0)
    for c in range(v_loc):
        if (best_mask >> c) & 1:
            gv = cand_v[c]
            hard_u32[gv >> 5] ^= np.uint32(1 << (gv & 31))
            lxor ^= col_log_u64[gv]
    new_tot_unsat = tot_unsat_before + (bnd_delta - old_unsat_sub)
    require_ok(new_tot_unsat == int(np.sum(r_syn & 1)),
               f"Fast-exit unsat delta mismatch: {new_tot_unsat} != {int(np.sum(r_syn & 1))}")
    return True, lxor, (new_tot_unsat == 0)


def _run_selftest() -> None:
    # 1. Positive Lyapunov peel on a percolated 160-det 1D chain (verifies bit-55 u64 logical mask + syndrome coherence):
    M, V = 160, 159
    v2e_off = np.arange(0, 2 * V + 1, 2, dtype=np.int32)
    e2c_idx = np.array([c for v in range(V) for c in (v, v + 1)], dtype=np.int32)
    c_lists: list[list[int]] = [[] for _ in range(M)]
    for v in range(V):
        c_lists[v].append(v); c_lists[v + 1].append(v)
    c2v_off = np.zeros(M + 1, dtype=np.int32)
    c2v_idx_l: list[int] = []
    for c in range(M):
        c2v_off[c] = len(c2v_idx_l); c2v_idx_l.extend(c_lists[c])
    c2v_off[M] = len(c2v_idx_l)
    c2v_idx = np.array(c2v_idx_l, dtype=np.int32)

    true_e = np.zeros(V, dtype=np.uint8)
    for v in range(10, 145, 4):
        true_e[v] = 1
    orig_syn = np.zeros(M, dtype=np.uint8)
    for v in np.flatnonzero(true_e):
        orig_syn[v] ^= 1; orig_syn[v + 1] ^= 1
    r_syn = orig_syn.copy()
    hard_u32 = np.zeros((V + 31) >> 5, dtype=np.uint32)
    ces_llr = np.where(true_e == 1, 0.25, 4.5).astype(np.float32)
    col_log = (np.uint64(1) << (np.arange(V, dtype=np.uint64) % np.uint64(56)))

    u0 = int(np.sum(r_syn))
    peels = 0
    tot_lxor = np.uint64(0)
    conv_triggered = False
    for _ in range(40):
        ok, lxor, fast_conv = peel_open32_lyapunov_cpu_shot(r_syn, hard_u32, ces_llr, c2v_off, c2v_idx, v2e_off, e2c_idx, col_log)
        if not ok:
            break
        peels += 1
        tot_lxor ^= lxor
        if fast_conv:
            conv_triggered = True
            break
    u1 = int(np.sum(r_syn))

    chk_syn = orig_syn.copy()
    chk_log = np.uint64(0)
    for v in range(V):
        if (int(hard_u32[v >> 5]) >> (v & 31)) & 1:
            chk_syn[v] ^= 1; chk_syn[v + 1] ^= 1
            chk_log ^= col_log[v]
    require_ok(peels >= 1 and u1 < u0, f"Lyapunov peel failed to strictly reduce unsat: {u0} -> {u1}")
    require_ok(conv_triggered == (u1 == 0), f"Fast-exit conv flag mismatch: conv={conv_triggered}, u1={u1}")
    require_ok(np.array_equal(r_syn, chk_syn), "Coherent residual syndrome invariant violated!")
    require_ok(tot_lxor == chk_log, f"64-bit logical mask mismatch: {tot_lxor} != {chk_log}")

    # 2. Negative Lyapunov rejection test: single isolated detector whose ONLY incident edge pushes syndrome outside C_sub (delta = 0 -> MUST REJECT!):
    r_neg = np.array([1, 0, 0], dtype=np.uint8)
    h_neg = np.zeros(1, dtype=np.uint32)
    c2v_o2 = np.array([0, 1, 2, 2], dtype=np.int32)
    c2v_i2 = np.array([0, 0], dtype=np.int32)
    v2e_o2 = np.array([0, 2], dtype=np.int32)
    e2c_i2 = np.array([0, 1], dtype=np.int32)
    llr_neg = np.array([9.0], dtype=np.float32)  # > 6.5 and > 5.0 so C_sub = {0} only!
    ok_neg, lxor_neg, conv_neg = peel_open32_lyapunov_cpu_shot(
        r_neg, h_neg, llr_neg, c2v_o2, c2v_i2, v2e_o2, e2c_i2, np.array([np.uint64(1) << np.uint64(55)], dtype=np.uint64)
    )
    require_ok((not ok_neg) and (not conv_neg) and int(np.sum(r_neg)) == 1 and int(h_neg[0]) == 0 and lxor_neg == np.uint64(0),
               "Lyapunov gate failed to reject delta=0 boundary push!")

    # 3. Wave 36 blind-audit MED-1 & MED-2 regressions: multi-edge GF(2) XOR cancel + NaN LLR parity with CUDA!
    r_me = np.array([1, 0], dtype=np.uint8)
    h_me = np.zeros(1, dtype=np.uint32)
    # Variable 0 hits detector 0 TWICE (GF(2) parity = 0!), so local system is unsolvable (pr = 0) -> must reject cleanly!
    ok_me, _, conv_me = peel_open32_lyapunov_cpu_shot(
        r_me, h_me, np.array([0.5], dtype=np.float32),
        np.array([0, 2, 2], dtype=np.int32), np.array([0, 0], dtype=np.int32),
        np.array([0, 2], dtype=np.int32), np.array([0, 0], dtype=np.int32),
        np.array([np.uint64(1)], dtype=np.uint64),
    )
    require_ok((not ok_me) and (not conv_me) and int(r_me[0]) == 1, "Multi-edge GF(2) XOR parity failed!")

    r_nan = np.array([1, 1], dtype=np.uint8)
    h_nan = np.zeros(1, dtype=np.uint32)
    ok_nan, _, conv_nan = peel_open32_lyapunov_cpu_shot(
        r_nan, h_nan, np.array([np.float32(np.nan)], dtype=np.float32),
        np.array([0, 1, 2], dtype=np.int32), np.array([0, 0], dtype=np.int32),
        np.array([0, 2], dtype=np.int32), np.array([0, 1], dtype=np.int32),
        np.array([np.uint64(1)], dtype=np.uint64),
    )
    require_ok(ok_nan and (not conv_nan) and int(np.sum(r_nan)) == 0 or (ok_nan and conv_nan and int(np.sum(r_nan)) == 0),
               f"NaN LLR clamped-cost parity failed: ok={ok_nan} conv={conv_nan} syn={r_nan}")

    print(
        f"PEEL_OPEN32_CPU_REF_SELFTEST_PASS unsat_before={u0} unsat_after={u1} "
        f"peels={peels} fast_exit_conv={conv_triggered} coherent=True log64_match=True "
        f"neg_lyapunov_reject=True multiedge_xor_ok=True nan_llr_ok=True"
    )


if __name__ == "__main__":
    _run_selftest()
