#!/usr/bin/env python3
"""
c36_post_1155_radar.py — Post-Proof-#57 (`N_min(11) >= 1,158`) Analytic Pruning & GPU Priority Radar
====================================================================================================
Scans candidate moduli `N in [n_start .. n_end]` (default `[1158 .. 1250]`) after our Lean Proof #57
(`Carbon_SubfiberFilterConservation_Nmin11Ge1158.lean`) universal cyclic bound `N_min(11) >= 1,158`, computing:
  - Exact Lean #26..#57 analytic closure status (`0.0s` skips below `1,158`, incl. `1,157 = 13 x 89`!)
  - Exact subgroup caps (`NMIN_LB` with `NMIN_LB[11] = 1158`)
  - Universal odd-prime cyclotomic caps (Lean #31)
  - Universal subset-sum fiber-pigeonhole coset caps & forbidden-difference divisors `c_g <= 1` (Lean #38, #39)
  - Mod-4 occupancy caps (Lean #32)
  - Exact v5.2 kernel routing (`v5_2_m3` vs `v5_2_fast`, respecting the `M_base <= 160` & `q_prime <= 255` guard!)

Zero-mutation CLI: writes no files unless `--out-json` is passed (atomic `os.replace`); `-B == -B -O`; 0 bare asserts.
Compliance: QPU = False | uploaded = False.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

QPU = False
NMIN_LB: Tuple[int, ...] = (0, 1, 2, 6, 12, 28, 60, 124, 248, 504, 1016, 1158)


def require_ok(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"POST_1158_RADAR_CHECK_FAILED: {msg}")


def distinct_prime_factors(n: int) -> List[int]:
    primes: List[int] = []
    tmp = n
    p = 2
    while p * p <= tmp:
        if tmp % p == 0:
            primes.append(p)
            while tmp % p == 0:
                tmp //= p
        p += 1
    if tmp > 1:
        primes.append(tmp)
    return primes


def divisors(n: int) -> List[int]:
    lo: List[int] = []
    hi: List[int] = []
    d = 1
    while d * d <= n:
        if n % d == 0:
            lo.append(d)
            if d * d != n:
                hi.append(n // d)
        d += 1
    return lo + hi[::-1]


def subgroup_cap(sub_n: int, n_target: int) -> int:
    cap = 0
    while cap < n_target and NMIN_LB[cap + 1] <= sub_n:
        cap += 1
    return cap


def parametric_r_layer_lb(n_target: int) -> Tuple[int, int, str]:
    """Best Lean #57 (`subfiber_filter_r_layer_bound`) universal cyclic lower bound `(lb, best_R, tag)` for `n_target >= 6`."""
    if n_target < 6:
        return (1 << max(0, n_target - 1), 0, "Lean26_Pigeonhole")
    m = n_target - 1
    p2 = 1 << m
    best_lb = 0
    best_r = 1
    best_tag = "Lean57_R1"
    # Proof #57 (`subfiber_filter_r_layer_bound`): 1 <= R, R + 5 <= n_target (R <= m - 4), dominates (>=) #53/#54/#56 for all n >= 6 (strictly for n = 8 and all n >= 10)
    for R in range(1, m - 4 + 1):
        lhs_add = sum((R - k) * math.comb(m, k) for k in range(R))
        pen = sum(m * math.comb(m - 1, j) for j in range(R))
        denom = m - R - 1
        rhs = (p2 - 1 + lhs_add) - pen
        if rhs > 0 and denom > 0:
            cand = p2 + (rhs + denom - 1) // denom
            if cand > best_lb:
                best_lb = cand
                best_r = R
                best_tag = f"Lean57_R{R}"
    return best_lb, best_r, best_tag


def fiber_pigeonhole_cap(N: int, g: int, n_target: int) -> int:
    """Largest `m <= n_target` allowed by Lean #38 Fiber-Pigeonhole `ceil(2^(n-m)/g) * 2^(m-1) <= N // g`."""
    q = N // g
    max_ok = 0
    for m in range(1, n_target + 1):
        lhs = (((1 << (n_target - m)) + g - 1) // g) * (1 << (m - 1))
        if lhs <= q:
            max_ok = m
    return max_ok


def analyze_modulus(N: int, n_target: int = 11) -> Dict[str, Any]:
    require_ok(N >= 2 and n_target >= 6 and n_target < len(NMIN_LB), f"Unsupported (N={N}, n={n_target})")
    primes = distinct_prime_factors(N)
    omega = len(primes)
    p2 = 1 << (n_target - 1)
    delta = N - p2
    lb, best_r, lb_tag = parametric_r_layer_lb(n_target)
    sitjar_lb = p2 + max(2 * n_target - 2, (p2 - 1 + (n_target - 2)) // (n_target - 1))
    eff_lb = max(lb, sitjar_lb)

    if N < eff_lb:
        closure_proof = "Lean51_SitjarA" if sitjar_lb > lb else lb_tag
        return {
            "N": N,
            "n_target": n_target,
            "status": "ANALYTICALLY_CLOSED",
            "closure_proof": closure_proof,
            "primes": primes,
            "omega": omega,
            "kernel_variant": "analytic_skip_0s",
        }

    # Kernel routing matching `c36_fon11_pinned_ring_driver_v5_1.py` (with HIGH-2 `q_prime <= 255` guard!)
    m3_base = 0
    m3_q = 0
    if omega in (3, 4):
        cand_m3 = 1
        for p in primes[:-1]:
            cand_m3 *= p
        cand_q = primes[-1]
        if cand_m3 <= 160 and cand_q <= 255:
            m3_base = cand_m3
            m3_q = cand_q
    kernel_variant = "v5_2_m3" if m3_base > 0 else "v5_2_fast"

    # Compute tightened coset caps across all proper divisors g | N
    tracked_caps: Dict[int, int] = {}
    forb_divs: List[int] = []
    fiber_tightened: List[Dict[str, int]] = []
    for g in divisors(N):
        if g <= 1 or g == N:
            continue
        sub_cap = subgroup_cap(N // g, n_target)
        fp_cap = fiber_pigeonhole_cap(N, g, n_target)
        eff = min(sub_cap, fp_cap)
        if g > 2 and g in primes and delta > 0:
            eff = min(eff, delta.bit_length())
        if g == 4 and delta > 0 and delta * delta < p2:
            eff = min(eff, n_target - 3)
        if eff < sub_cap:
            fiber_tightened.append({"g": g, "sub_cap": sub_cap, "tight_cap": eff})
        if eff <= 1:
            forb_divs.append(g)
        if g in (2, 3, 4, 5, 6, 7, 8) and eff < n_target and len(tracked_caps) < 5:
            tracked_caps[g] = eff

    # Reduce forb_divs to minimal generating divisors (no redundant multiples)
    min_forb_divs: List[int] = []
    for g in sorted(forb_divs):
        if not any(g % prev == 0 for prev in min_forb_divs):
            min_forb_divs.append(g)

    # Compute exact forbidden-difference fraction on [1 .. N-1]
    forb_count = 0
    if min_forb_divs:
        for d in range(1, N):
            if any(d % g == 0 for g in min_forb_divs):
                forb_count += 1

    # Heuristic GPU priority score (higher = more algebraic pruning -> faster sweep!)
    tight_score = (
        (20 if kernel_variant == "v5_2_m3" else 0)
        + 4 * len(min_forb_divs)
        + 2 * len(fiber_tightened)
        + sum(max(0, n_target - c) for c in tracked_caps.values())
    )

    return {
        "N": N,
        "n_target": n_target,
        "status": "OPEN_GPU_TARGET",
        "delta": delta,
        "primes": primes,
        "omega": omega,
        "kernel_variant": kernel_variant,
        "m3_base": m3_base,
        "m3_q": m3_q,
        "tracked_small_caps": {str(k): v for k, v in sorted(tracked_caps.items())},
        "min_forb_divs_c_le_1": min_forb_divs,
        "forb_diff_count": forb_count,
        "forb_diff_pct": round(100.0 * forb_count / (N - 1), 3),
        "fiber_tightened_count": len(fiber_tightened),
        "fiber_tightened_sample": fiber_tightened[:8],
        "pruning_priority_score": tight_score,
    }


def write_atomic_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.part")
    raw = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    with tmp.open("w", encoding="utf-8") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def run_selftest() -> Dict[str, Any]:
    lb10, r10, t10 = parametric_r_layer_lb(10)
    require_ok(lb10 == 586 and r10 == 2 and t10 == "Lean57_R2", f"Expected (586, 2, Lean57_R2) for n=10, got {(lb10, r10, t10)}")
    lb11, r11, t11 = parametric_r_layer_lb(11)
    require_ok(lb11 == 1158 and r11 == 2 and t11 == "Lean57_R2", f"Expected (1158, 2, Lean57_R2) for n=11, got {(lb11, r11, t11)}")
    lb12, r12, _ = parametric_r_layer_lb(12)
    require_ok(lb12 == 2291 and r12 == 2, f"Expected (2291, 2) for n=12, got {(lb12, r12)}")
    lb13, r13, _ = parametric_r_layer_lb(13)
    require_ok(lb13 == 4537 and r13 == 2, f"Expected (4537, 2) for n=13, got {(lb13, r13)}")
    lb15, r15, _ = parametric_r_layer_lb(15)
    require_ok(lb15 == 17906 and r15 == 3, f"Expected (17906, 3) for n=15, got {(lb15, r15)}")
    lb20, r20, _ = parametric_r_layer_lb(20)
    require_ok(lb20 == 560495 and r20 == 4, f"Expected (560495, 4) for n=20, got {(lb20, r20)}")
    lb24, r24, _ = parametric_r_layer_lb(24)
    require_ok(lb24 == 8870512 and r24 == 5, f"Expected (8870512, 5) for n=24, got {(lb24, r24)}")
    r41_n6 = analyze_modulus(41, 6)
    require_ok(r41_n6["status"] == "ANALYTICALLY_CLOSED" and r41_n6["closure_proof"] == "Lean51_SitjarA",
               f"MED-4 regression: (N=41, n=6) must close via Lean51_SitjarA, got {r41_n6}")
    r1157 = analyze_modulus(1157, 11)
    require_ok(r1157["status"] == "ANALYTICALLY_CLOSED" and r1157["closure_proof"] == "Lean57_R2",
               f"N=1157 must be analytically closed by Lean #57: {r1157}")
    r1158 = analyze_modulus(1158, 11)
    require_ok(
        r1158["status"] == "OPEN_GPU_TARGET"
        and r1158["kernel_variant"] == "v5_2_m3"
        and r1158["primes"] == [2, 3, 193]
        and r1158["m3_base"] == 6
        and r1158["m3_q"] == 193,
        f"Unexpected N=1158 radar entry: {r1158}",
    )
    r1542 = analyze_modulus(1542, 11)
    require_ok(r1542["kernel_variant"] == "v5_2_fast" and r1542["m3_base"] == 0, f"HIGH-2 guard failed on 1542: {r1542}")
    return {
        "tool": "c36_post_1155_radar.py",
        "mode": "selftest",
        "status": "POST_1158_RADAR_SELFTEST_PASS",
        "QPU": QPU,
        "lb_n10": lb10,
        "lb_n11": lb11,
        "lb_n12": lb12,
        "lb_n13": lb13,
        "lb_n15": lb15,
        "lb_n20": lb20,
        "lb_n24": lb24,
        "n1158_sample": r1158,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Post-Proof-#57 (N_min(11) >= 1,158) GPU Pruning Radar (zero-mutation)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--n-start", type=int, default=1158)
    ap.add_argument("--n-end", type=int, default=1250)
    ap.add_argument("--n-target", type=int, default=11)
    ap.add_argument("--out-json", type=str, default="")
    args = ap.parse_args()

    if args.selftest:
        payload = run_selftest()
    else:
        require_ok(2 <= args.n_start <= args.n_end, f"Invalid range [{args.n_start}, {args.n_end}]")
        entries = [analyze_modulus(N, args.n_target) for N in range(args.n_start, args.n_end + 1)]
        open_entries = [e for e in entries if e["status"] == "OPEN_GPU_TARGET"]
        m3_entries = [e for e in open_entries if e["kernel_variant"] == "v5_2_m3"]
        forb_entries = [e for e in open_entries if len(e["min_forb_divs_c_le_1"]) > 0]
        top_pruned = sorted(open_entries, key=lambda e: (-e["pruning_priority_score"], e["N"]))[:15]
        lb_val, lb_r, lb_tag = parametric_r_layer_lb(args.n_target)
        payload = {
            "tool": "c36_post_1155_radar.py",
            "mode": "scan",
            "status": "POST_1158_RADAR_SCAN_PASS",
            "QPU": QPU,
            "n_target": args.n_target,
            "lean57_sealed_lb": lb_val,
            "lean57_best_R": lb_r,
            "lean57_tag": lb_tag,
            "range": [args.n_start, args.n_end],
            "total_moduli": len(entries),
            "analytically_closed_count": len(entries) - len(open_entries),
            "open_gpu_count": len(open_entries),
            "m3_kernel_count": len(m3_entries),
            "with_forb_diff_c_le_1_count": len(forb_entries),
            "top_15_highest_pruning_moduli": [
                {
                    "N": e["N"],
                    "primes": e["primes"],
                    "kernel_variant": e["kernel_variant"],
                    "min_forb_divs_c_le_1": e["min_forb_divs_c_le_1"],
                    "forb_diff_pct": e["forb_diff_pct"],
                    "pruning_priority_score": e["pruning_priority_score"],
                }
                for e in top_pruned
            ],
            "entries": entries,
        }

    if args.out_json:
        out_p = Path(args.out_json)
        write_atomic_json(out_p, payload)
        print(f"{payload['status']} out={out_p}")
    else:
        sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
