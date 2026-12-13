#!/usr/bin/env python3
"""
verify_c38_d20_kernels_parity.py — Zero-Mutation Wave 38 Pre-Silicon SASS, ELF ABI & Bit-Exact Parity Gate
===========================================================================================================
Audits the Wave 38 pre-silicon `EXACT d >= 20` (`W_search = 18`) `sm_86` kernels for `Z127_w8_k56_5x3_{cand1, cand3}`:
  - `z127_d20_branchA_l5r3_sm86_kernel` (`c38_z127_d20_branchA_sm86.cubin`, 12 params, `q_charts <= 20`, `4B` CSR)
  - `z127_d20_branchB_r5_sm86_kernel`   (`c38_z127_d20_branchB_sm86.cubin`, 11 params, `12B` CSR + `2^34`-bit Bloom)

Modes:
  1. CPU-Only Pre-Silicon Static + Reference Gate (default, `CUDA_VISIBLE_DEVICES=""`):
     - `cuobjdump --dump-resource-usage` + `--dump-sass`: enforces `sm_86`, `REG <= 64`, `STACK = 0`, `LOCAL = 0`,
       and `0` `LDL`/`STL`/`IDIV`/`UDIV` instructions + fail-closed negative parser mutants.
     - Pure-Python 64-bit CUDA ELF `.nv.info` parser: enforces `EIATTR_FRAME_SIZE == 0`,
       `EIATTR_MIN_STACK_SIZE == 0`, and exact `EIATTR_KPARAM_INFO` parameter count & byte sizes
       (Branch A: 12 params `[4,4,4,4,8,8,8,8,8,8,8,4]`; Branch B: 11 params `[4,4,4,8,8,8,8,8,8,8,4]`).
     - Bit-exact CPU reference suite (`n_act = 28`, `q_charts = 15` + `q_charts = 20` check):
       * Exact 12B CSR (`w0, w1, w2`) & 4B CSR (`rv`) kernel-unpack round-trip parity
       * Exact ascending `last_c >= j0` (Branch B) & descending `c5 <= i4` (Branch A) early-break parity vs full scan
       * 0% Bloom (`mix34_np`) false-negative verification
       * Non-vacuity across EVERY weight path (`w_A in {4,5,6,7,8}` and `w_B in {6,7,8,9}`)
       * Standalone from-scratch `w_B in {1..5}` completeness check (`L_{1..4}` zero-ck + `L4 + R1` vs brute force)
  2. Live GPU Parity Mode (`--run-gpu`, for Neon CLI on RTX 3090 with GPU lease):
     - Explicit 64-bit `ctypes` `.argtypes`/`.restype` on every `libcuda.so.1` symbol (zero pointer truncation)
     - Full `2.00 GiB` `2^34`-bit Bloom + `1.00 GiB` `2^28`-bucket CSR allocation + `gpu_hits == cpu_hits` bit-exact check.

Compliance: QPU = False | 0 bare asserts | 0 /tmp writes | 0 sudo | 0 unlink | zero-mutation (-B == -B -O).
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import itertools
import json
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

QPU = False
TRITON_NV_BIN = Path(
    __import__("os").environ.get("QFORGE_CUOBJDUMP_DIR", "")
)
EIATTR_FRAME_SIZE = 0x11
EIATTR_MIN_STACK_SIZE = 0x12
EIATTR_KPARAM_INFO = 0x17
SHT_SYMTAB = 2

EXPECTED_PARAMS_BRANCH_A = [4, 4, 4, 4, 8, 8, 8, 8, 8, 8, 8, 4]  # 12 params
EXPECTED_PARAMS_BRANCH_B = [4, 4, 4, 8, 8, 8, 8, 8, 8, 8, 4]     # 11 params


def require_ok(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[C38_D20_PARITY_FAIL] {msg}")


def resolve_cuobjdump() -> str:
    found = shutil.which("cuobjdump")
    if found:
        return found
    cand = TRITON_NV_BIN / "cuobjdump"
    require_ok(cand.is_file(), f"cuobjdump not found in PATH or {TRITON_NV_BIN}")
    return str(cand)


def write_atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.part")
    raw = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    with tmp.open("w", encoding="utf-8") as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def mix64_np(x: np.ndarray) -> np.ndarray:
    v = x.astype(np.uint64, copy=True)
    v ^= v >> np.uint64(30)
    v *= np.uint64(0xBF58476D1CE4E5B9)
    v ^= v >> np.uint64(27)
    v *= np.uint64(0x94D049BB133111EB)
    v ^= v >> np.uint64(31)
    return v


def mix34_np(x: np.ndarray) -> np.ndarray:
    v = x.astype(np.uint64, copy=True)
    v ^= v >> np.uint64(31)
    v *= np.uint64(0xD6E8FEB86659FD93)
    return (v ^ (v >> np.uint64(29))) >> np.uint64(30)


def _read_cstr(blob: bytes, off: int) -> str:
    if off < 0 or off >= len(blob):
        return ""
    end = blob.find(b"\x00", off)
    if end < 0:
        end = len(blob)
    return blob[off:end].decode("utf-8", errors="replace")


def parse_cubin_elf_nvinfo(cubin_path: Path, expected_sym: str, expected_param_sizes: list[int]) -> dict[str, Any]:
    raw = cubin_path.read_bytes()
    require_ok(len(raw) >= 64 and raw[:4] == b"\x7fELF", f"{cubin_path.name}: not an ELF file")
    require_ok(raw[4] == 2 and raw[5] == 1, f"{cubin_path.name}: expected 64-bit little-endian ELF")
    (e_shoff,) = struct.unpack_from("<Q", raw, 40)
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", raw, 58)
    require_ok(
        e_shoff > 0 and e_shentsize >= 64 and e_shnum > 0 and e_shstrndx < e_shnum,
        f"{cubin_path.name}: invalid ELF section table",
    )
    sections: list[dict[str, Any]] = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link, sh_info, sh_addralign, sh_entsize = (
            struct.unpack_from("<IIQQQQIIQQ", raw, off)
        )
        sections.append({
            "name_off": sh_name, "type": sh_type, "offset": sh_offset,
            "size": sh_size, "link": sh_link, "entsize": sh_entsize,
        })
    shstr = sections[e_shstrndx]
    shstr_bytes = raw[shstr["offset"]: shstr["offset"] + shstr["size"]]
    for s in sections:
        s["name"] = _read_cstr(shstr_bytes, s["name_off"])

    sym_names: dict[int, str] = {}
    for s in sections:
        if s["type"] == SHT_SYMTAB and s["entsize"] >= 24 and s["link"] < len(sections):
            str_sec = sections[s["link"]]
            str_bytes = raw[str_sec["offset"]: str_sec["offset"] + str_sec["size"]]
            cnt = s["size"] // s["entsize"]
            for idx in range(cnt):
                st_name = struct.unpack_from("<I", raw, s["offset"] + idx * s["entsize"])[0]
                sym_names[idx] = _read_cstr(str_bytes, st_name)

    frame_by_sym: dict[str, int] = {}
    min_stack_by_sym: dict[str, int] = {}
    kparams: list[tuple[int, int, int]] = []

    def walk_nvinfo(blob: bytes, target_sym: str | None) -> None:
        pos = 0
        while pos + 4 <= len(blob):
            fmt, attr, val_or_sz = struct.unpack_from("<BBH", blob, pos)
            pos += 4
            if fmt == 0x04:
                payload = blob[pos: pos + val_or_sz]
                pos += val_or_sz
                if attr == EIATTR_FRAME_SIZE and len(payload) >= 8:
                    sym_idx, fsz = struct.unpack_from("<II", payload, 0)
                    nm = target_sym if target_sym is not None else sym_names.get(sym_idx, f"sym#{sym_idx}")
                    frame_by_sym[nm] = fsz
                elif attr == EIATTR_MIN_STACK_SIZE and len(payload) >= 8:
                    sym_idx, msz = struct.unpack_from("<II", payload, 0)
                    nm = target_sym if target_sym is not None else sym_names.get(sym_idx, f"sym#{sym_idx}")
                    min_stack_by_sym[nm] = msz
                elif attr == EIATTR_KPARAM_INFO and target_sym == expected_sym and len(payload) >= 12:
                    _idx, ordinal, offset, word = struct.unpack_from("<IHHI", payload, 0)
                    sz_bytes = (word >> 18) & 0x3FFF
                    kparams.append((ordinal, offset, sz_bytes))
            elif fmt in (0x01, 0x02, 0x03):
                continue
            else:
                break

    found_kernel_nvinfo = False
    for s in sections:
        if s["name"] == ".nv.info":
            walk_nvinfo(raw[s["offset"]: s["offset"] + s["size"]], None)
        elif s["name"] == f".nv.info.{expected_sym}":
            found_kernel_nvinfo = True
            walk_nvinfo(raw[s["offset"]: s["offset"] + s["size"]], expected_sym)

    require_ok(found_kernel_nvinfo, f"{cubin_path.name}: missing .nv.info.{expected_sym}")
    require_ok(expected_sym in frame_by_sym, f"{cubin_path.name}: missing EIATTR_FRAME_SIZE for {expected_sym}")
    require_ok(expected_sym in min_stack_by_sym, f"{cubin_path.name}: missing EIATTR_MIN_STACK_SIZE for {expected_sym}")
    for nm, fsz in frame_by_sym.items():
        require_ok(fsz == 0, f"{cubin_path.name}: EIATTR_FRAME_SIZE({nm})={fsz} != 0")
    for nm, msz in min_stack_by_sym.items():
        require_ok(msz == 0, f"{cubin_path.name}: EIATTR_MIN_STACK_SIZE({nm})={msz} != 0")

    kparams.sort(key=lambda t: t[0])
    got_sizes = [sz for _ord, _off, sz in kparams]
    require_ok(
        got_sizes == expected_param_sizes,
        f"{cubin_path.name}: kparam sizes {got_sizes} != expected {expected_param_sizes}",
    )
    return {
        "elf_frame_size": frame_by_sym[expected_sym],
        "elf_min_stack_size": min_stack_by_sym[expected_sym],
        "kparam_count": len(kparams),
        "kparam_sizes": got_sizes,
        "kparam_offsets": [off for _ord, off, _sz in kparams],
    }


def validate_sass_and_res_text(res_txt: str, sass_txt: str, expected_sym: str, label: str) -> dict[str, Any]:
    require_ok(expected_sym in res_txt, f"Symbol {expected_sym} missing in {label}")
    m = re.search(
        rf"Function\s+{re.escape(expected_sym)}\s*:\s*REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)",
        res_txt,
    )
    require_ok(m is not None, f"Could not parse resource usage for {expected_sym} in {label}")
    reg, stack, shared, local = (int(m.group(i)) for i in range(1, 5))
    require_ok(reg <= 64 and stack == 0 and local == 0, f"Resource gate failed on {label}: REG={reg} STACK={stack} LOCAL={local}")
    require_ok("sm_86" in sass_txt, f"{label}: SASS does not report target arch sm_86")
    banned = re.findall(r"\b(LDL|STL|IDIV|UDIV)(?:\.[A-Z0-9_]+)?\b", sass_txt)
    require_ok(len(banned) == 0, f"Banned SASS opcodes in {label}: {banned[:8]}")
    return {"REG": reg, "STACK": stack, "SHARED": shared, "LOCAL": local, "banned_opcodes": 0}


def audit_cubin_static(cubin_path: Path, expected_sym: str, expected_param_sizes: list[int]) -> dict[str, Any]:
    require_ok(cubin_path.is_file(), f"Missing cubin: {cubin_path}")
    cuobj = resolve_cuobjdump()
    sha = hashlib.sha256(cubin_path.read_bytes()).hexdigest()
    res_txt = subprocess.check_output([cuobj, "--dump-resource-usage", str(cubin_path)], text=True)
    sass_txt = subprocess.check_output([cuobj, "--dump-sass", str(cubin_path)], text=True)
    metrics = validate_sass_and_res_text(res_txt, sass_txt, expected_sym, cubin_path.name)
    elf_info = parse_cubin_elf_nvinfo(cubin_path, expected_sym, expected_param_sizes)
    return {
        "cubin": cubin_path.name,
        "symbol": expected_sym,
        "sha256": sha,
        "bytes": cubin_path.stat().st_size,
        **metrics,
        **elf_info,
    }


def run_static_gate_negative_mutants() -> dict[str, bool]:
    good_res = "Function test_k:\n REG:40 STACK:0 SHARED:5696 LOCAL:0 CONSTANT[0]:428\n"
    good_sass = "code for sm_86\n Function : test_k\n /*0000*/ IMAD R1, R2, R3, RZ ;\n"
    _ = validate_sass_and_res_text(good_res, good_sass, "test_k", "mutant_good")
    mutants = [
        ("reject_ldl", good_res, good_sass + " /*0010*/ LDL.E R4, [R1] ;\n"),
        ("reject_stl", good_res, good_sass + " /*0010*/ STL.E [R1], R4 ;\n"),
        ("reject_udiv", good_res, good_sass + " /*0010*/ UDIV R4, R1, R2 ;\n"),
        ("reject_stack16", good_res.replace("STACK:0", "STACK:16"), good_sass),
        ("reject_reg65", good_res.replace("REG:40", "REG:65"), good_sass),
    ]
    results: dict[str, bool] = {}
    for name, rtxt, stxt in mutants:
        rejected = False
        try:
            validate_sass_and_res_text(rtxt, stxt, "test_k", name)
        except RuntimeError:
            rejected = True
        require_ok(rejected, f"Static gate failed to reject negative mutant {name}")
        results[name] = True
    return results


def build_synthetic_fixture(n_act: int, q_charts: int) -> dict[str, Any]:
    rng = np.random.default_rng(20263820)
    # 10-bit planted linear subspace inside 64b / 21b forces dense multi-entry bucket collisions:
    basis64 = rng.integers(1, (1 << 63) - 1, size=10, dtype=np.uint64)
    coords = rng.integers(0, 1 << 10, size=n_act, dtype=np.uint32)
    col_ck64 = np.zeros(n_act, dtype=np.uint64)
    for b in range(10):
        col_ck64 ^= np.where(((coords >> b) & 1) != 0, basis64[b], np.uint64(0))
    col_ck21 = (coords & np.uint32(0x3FF)).astype(np.uint32)
    # Sparse Sheet-0/1 words (~3 bits/col) so popc_u4 <= rem_budget triggers selectively:
    sh01 = np.zeros((q_charts, n_act, 4), dtype=np.uint32)
    for q in range(q_charts):
        for c in range(n_act):
            for _ in range(3):
                bit = int(rng.integers(0, 128))
                sh01[q, c, bit >> 5] |= np.uint32(1 << (bit & 31))
    return {"col_ck64": col_ck64, "col_ck21": col_ck21, "sh01": sh01}


def cpu_ref_and_tables_branchB(n_act: int, col_ck64: np.ndarray) -> dict[str, Any]:
    n_anc = min(7, n_act)
    l_tuples: list[tuple[int, int, int, int, int]] = []  # (wt, i0, a1, a2, last_c)
    for i0 in range(n_anc):
        l_tuples.append((1, i0, 0x3FF, 0x3FF, i0))
        for i1 in range(i0 + 1, n_act):
            l_tuples.append((2, i0, 0x3FF, 0x3FF, i1))
            for i2 in range(i1 + 1, n_act):
                l_tuples.append((3, i0, i1, 0x3FF, i2))
                for i3 in range(i2 + 1, n_act):
                    l_tuples.append((4, i0, i1, i2, i3))

    n_l = len(l_tuples)
    cks = np.empty(n_l, dtype=np.uint64)
    last_cs = np.empty(n_l, dtype=np.uint32)
    w1_raw = np.empty(n_l, dtype=np.uint32)
    w2_raw = np.empty(n_l, dtype=np.uint32)
    by_ck: dict[int, list[tuple[int, tuple[int, int, int, int]]]] = {}

    for idx, (wt, i0, a1, a2, lc) in enumerate(l_tuples):
        cols = (
            (i0, 0xFFFF, 0xFFFF, 0xFFFF) if wt == 1 else
            (i0, lc, 0xFFFF, 0xFFFF) if wt == 2 else
            (i0, a1, lc, 0xFFFF) if wt == 3 else
            (i0, a1, a2, lc)
        )
        ck = int(col_ck64[i0])
        if wt == 2:
            ck ^= int(col_ck64[lc])
        elif wt == 3:
            ck ^= int(col_ck64[a1]) ^ int(col_ck64[lc])
        elif wt == 4:
            ck ^= int(col_ck64[a1]) ^ int(col_ck64[a2]) ^ int(col_ck64[lc])
        cks[idx] = np.uint64(ck)
        last_cs[idx] = np.uint32(lc)
        w1_raw[idx] = np.uint32((lc << 4) | (i0 << 14) | ((wt - 1) << 17))
        w2_raw[idx] = np.uint32(a1 | (a2 << 10))
        by_ck.setdefault(ck, []).append((lc, cols))

    for lst in by_ck.values():
        lst.sort(key=lambda x: x[0])

    h = mix64_np(cks)
    bkts = (h & np.uint64(0x0FFFFFFF)).astype(np.uint32)
    suf_lo32 = ((h >> np.uint64(28)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    suf_hi4 = ((h >> np.uint64(60)) & np.uint64(0xF)).astype(np.uint32)
    order = np.lexsort((last_cs, bkts))
    bkts_s = bkts[order]
    csr_u32 = np.empty(3 * n_l, dtype=np.uint32)
    csr_u32[0::3] = suf_lo32[order]
    csr_u32[1::3] = w1_raw[order] | suf_hi4[order]
    csr_u32[2::3] = w2_raw[order]

    # Exact 12B kernel unpack round-trip verification across ALL L_{1..4} entries:
    for pos_s in range(n_l):
        orig_idx = int(order[pos_s])
        wt_e, i0_e, a1_e, a2_e, lc_e = l_tuples[orig_idx]
        w1 = int(csr_u32[3 * pos_s + 1])
        w2 = int(csr_u32[3 * pos_s + 2])
        last_c = (w1 >> 4) & 0x3FF
        wt_l = ((w1 >> 17) & 3) + 1
        c0 = (w1 >> 14) & 7
        c1 = last_c if wt_l == 2 else ((w2 & 0x3FF) if wt_l >= 3 else 0xFFFF)
        c2 = last_c if wt_l == 3 else (((w2 >> 10) & 0x3FF) if wt_l == 4 else 0xFFFF)
        c3 = last_c if wt_l == 4 else 0xFFFF
        exp_cols = (
            (i0_e, 0xFFFF, 0xFFFF, 0xFFFF) if wt_e == 1 else
            (i0_e, lc_e, 0xFFFF, 0xFFFF) if wt_e == 2 else
            (i0_e, a1_e, lc_e, 0xFFFF) if wt_e == 3 else
            (i0_e, a1_e, a2_e, lc_e)
        )
        require_ok(
            wt_l == wt_e and last_c == lc_e and (c0, c1, c2, c3) == exp_cols,
            f"Branch B 12B CSR unpack mismatch at pos={pos_s}",
        )

    j01_pairs = np.array(
        [j0 | (j1 << 10) for j0 in range(1, n_act - 4) for j1 in range(j0 + 1, n_act - 3)],
        dtype=np.uint32,
    )

    # Exact Bloom set (sparse Python set of 34-bit indices — 0 GiB host RAM in CPU mode, bit-identical to 2^34 bitset):
    bloom_bits_set = set(int(x) for x in mix34_np(cks))
    early_breaks = 0
    cpu_hits: list[tuple[int, ...]] = []
    cpu_hits_no_break: list[tuple[int, ...]] = []
    ck_py = [int(x) for x in col_ck64]
    wt_hist: dict[int, int] = {6: 0, 7: 0, 8: 0, 9: 0}

    for j0, j1, j2, j3, j4 in itertools.combinations(range(1, n_act), 5):
        ck_r = ck_py[j0] ^ ck_py[j1] ^ ck_py[j2] ^ ck_py[j3] ^ ck_py[j4]
        entries = by_ck.get(ck_r)
        if not entries:
            continue
        bbit = int(mix34_np(np.array([ck_r], dtype=np.uint64))[0])
        require_ok(bbit in bloom_bits_set, "Bloom filter false negative detected!")
        for lc, cols4 in entries:
            if lc >= j0:
                early_breaks += 1
                break
            wt_l = sum(1 for c in cols4 if c != 0xFFFF)
            tup = (*cols4, j0, j1, j2, j3, j4, wt_l + 5)
            cpu_hits.append(tup)
            wt_hist[wt_l + 5] += 1
        for lc, cols4 in entries:
            if lc < j0:
                wt_l = sum(1 for c in cols4 if c != 0xFFFF)
                cpu_hits_no_break.append((*cols4, j0, j1, j2, j3, j4, wt_l + 5))

    cpu_hits.sort()
    cpu_hits_no_break.sort()
    require_ok(cpu_hits == cpu_hits_no_break, "Branch B ascending last_c early-break mismatch!")
    require_ok(early_breaks > 0, "Branch B ascending last_c early-break never fired!")
    require_ok(all(wt_hist[w] > 0 for w in (6, 7, 8, 9)), f"Branch B missing weight paths: {wt_hist}")

    # Standalone from-scratch w_B in {1..5} host completeness check (Carbon Fix #2):
    # Matches L_{1..4} zero-ck hits + L4 + R1 (wt_L=4, j0 > last_c) against brute force over anchored w_B in {1..5}:
    host_w15: list[tuple[int, ...]] = []
    for lc, cols4 in by_ck.get(0, ()):
        host_w15.append(tuple(c for c in cols4 if c != 0xFFFF))
    for j0 in range(1, n_act):
        for lc, cols4 in by_ck.get(ck_py[j0], ()):
            if lc >= j0:
                break
            if cols4[3] != 0xFFFF:
                host_w15.append((*cols4, j0))
    host_w15.sort()
    brute_w15: list[tuple[int, ...]] = []
    for w in range(1, 6):
        for comb in itertools.combinations(range(n_act), w):
            if comb[0] >= n_anc:
                break
            acc = 0
            for c in comb:
                acc ^= ck_py[c]
            if acc == 0:
                brute_w15.append(comb)
    brute_w15.sort()
    require_ok(host_w15 == brute_w15, f"Standalone w_B in 1..5 completeness mismatch: {len(host_w15)} vs {len(brute_w15)}")

    return {
        "cks": cks,
        "bkts_s": bkts_s,
        "csr_u32": csr_u32,
        "j01_pairs": j01_pairs,
        "cpu_hits": cpu_hits,
        "wt_hist": wt_hist,
        "early_breaks": early_breaks,
        "standalone_w1_to_5_hits": len(host_w15),
    }


def cpu_ref_and_tables_branchA(
    n_act: int, q_charts: int, col_ck21: np.ndarray, sh01: np.ndarray
) -> dict[str, Any]:
    r_entries: list[tuple[int, int, int, tuple[int, int, int, int]]] = []
    by_ck: dict[int, list[tuple[int, int, int, int]]] = {}
    ck_py = [int(x) & 0x1FFFFF for x in col_ck21]
    for c5 in range(n_act):
        r_entries.append((ck_py[c5], c5, c5 | (0x3FF << 10) | (0x3FF << 20), (c5, 0xFFFF, 0xFFFF, 1)))
        by_ck.setdefault(ck_py[c5], []).append((c5, 0xFFFF, 0xFFFF, 1))
        for c6 in range(c5 + 1, n_act):
            ck2 = ck_py[c5] ^ ck_py[c6]
            r_entries.append((ck2, c5, c5 | (c6 << 10) | (0x3FF << 20) | (1 << 30), (c5, c6, 0xFFFF, 2)))
            by_ck.setdefault(ck2, []).append((c5, c6, 0xFFFF, 2))
            for c7 in range(c6 + 1, n_act):
                ck3 = ck2 ^ ck_py[c7]
                r_entries.append((ck3, c5, c5 | (c6 << 10) | (c7 << 20) | (2 << 30), (c5, c6, c7, 3)))
                by_ck.setdefault(ck3, []).append((c5, c6, c7, 3))

    r_entries.sort(key=lambda t: (t[0], -t[1]))  # Descending c5 per bucket!
    for lst in by_ck.values():
        lst.sort(key=lambda t: -t[0])

    # Exact 4B kernel unpack round-trip verification across ALL R_{1..3} entries:
    for _ck, _c5, rv, (ec5, ec6, ec7, ewtr) in r_entries:
        c5 = rv & 0x3FF
        wt_r = (rv >> 30) + 1
        c6 = ((rv >> 10) & 0x3FF) if wt_r >= 2 else 0xFFFF
        c7 = ((rv >> 20) & 0x3FF) if wt_r == 3 else 0xFFFF
        require_ok((c5, c6, c7, wt_r) == (ec5, ec6, ec7, ewtr), f"Branch A 4B CSR unpack mismatch: rv={hex(rv)}")

    r_off = np.zeros((1 << 21) + 1, dtype=np.uint32)
    r_u32 = np.array([t[2] for t in r_entries], dtype=np.uint32)
    if r_entries:
        np.add.at(r_off, np.array([t[0] + 1 for t in r_entries], dtype=np.uint32), 1)
        np.cumsum(r_off, out=r_off, dtype=np.uint32)

    sh_masks = [
        [sum(int(sh01[q, c, w]) << (32 * w) for w in range(4)) for c in range(n_act)]
        for q in range(q_charts)
    ]
    triples = np.array(
        [
            i0 | (i1 << 3) | (i2 << 13)
            for i0 in range(min(7, n_act))
            for i1 in range(i0 + 1, n_act)
            for i2 in range(i1 + 1, n_act)
        ],
        dtype=np.uint32,
    )

    def pass_sh(cols: tuple[int, ...], rem: int) -> bool:
        for q in range(q_charts):
            acc = 0
            for c in cols:
                acc ^= sh_masks[q][c]
            if acc.bit_count() <= rem:
                return True
        return False

    early_breaks = 0
    wt_hist: dict[int, int] = {4: 0, 5: 0, 6: 0, 7: 0, 8: 0}
    cpu_hits: list[tuple[int, ...]] = []
    cpu_hits_no_break: list[tuple[int, ...]] = []

    for i0 in range(min(7, n_act)):
        for i1 in range(i0 + 1, n_act):
            for i2 in range(i1 + 1, n_act):
                ck012 = ck_py[i0] ^ ck_py[i1] ^ ck_py[i2]
                for i3 in range(i2 + 1, n_act):
                    ck4 = ck012 ^ ck_py[i3]
                    if ck4 == 0 and pass_sh((i0, i1, i2, i3), 14):
                        tup4 = (i0, i1, i2, i3, 0xFFFF, 0xFFFF, 0xFFFF, 0xFFFF, 4)
                        cpu_hits.append(tup4)
                        cpu_hits_no_break.append(tup4)
                        wt_hist[4] += 1
                    for i4 in range(i3 + 1, n_act):
                        ck5 = ck4 ^ ck_py[i4]
                        if ck5 == 0 and pass_sh((i0, i1, i2, i3, i4), 13):
                            tup5 = (i0, i1, i2, i3, i4, 0xFFFF, 0xFFFF, 0xFFFF, 5)
                            cpu_hits.append(tup5)
                            cpu_hits_no_break.append(tup5)
                            wt_hist[5] += 1
                        entries = by_ck.get(ck5, ())
                        for c5, c6, c7, wtr in entries:
                            if c5 <= i4:
                                early_breaks += 1
                                break
                            active = (
                                (i0, i1, i2, i3, i4, c5) if wtr == 1 else
                                (i0, i1, i2, i3, i4, c5, c6) if wtr == 2 else
                                (i0, i1, i2, i3, i4, c5, c6, c7)
                            )
                            if pass_sh(active, 13 - wtr):
                                cpu_hits.append((i0, i1, i2, i3, i4, c5, c6, c7, 5 + wtr))
                                wt_hist[5 + wtr] += 1
                        for c5, c6, c7, wtr in entries:
                            if c5 > i4:
                                active = (
                                    (i0, i1, i2, i3, i4, c5) if wtr == 1 else
                                    (i0, i1, i2, i3, i4, c5, c6) if wtr == 2 else
                                    (i0, i1, i2, i3, i4, c5, c6, c7)
                                )
                                if pass_sh(active, 13 - wtr):
                                    cpu_hits_no_break.append((i0, i1, i2, i3, i4, c5, c6, c7, 5 + wtr))

    cpu_hits.sort()
    cpu_hits_no_break.sort()
    require_ok(cpu_hits == cpu_hits_no_break, "Branch A descending c5 early-break mismatch!")
    require_ok(early_breaks > 0, "Branch A descending c5 early-break never fired!")
    require_ok(all(wt_hist[w] > 0 for w in (4, 5, 6, 7, 8)), f"Branch A missing weight paths: {wt_hist}")

    return {
        "triples": triples,
        "r_off": r_off,
        "r_u32": r_u32,
        "cpu_hits": cpu_hits,
        "wt_hist": wt_hist,
        "early_breaks": early_breaks,
    }


def _bind_cuda_driver() -> ctypes.CDLL:
    """Binds libcuda.so.1 with explicit 64-bit ctypes prototypes (zero x86_64 pointer truncation)."""
    cu = ctypes.CDLL("libcuda.so.1")
    c_int = ctypes.c_int
    c_u32 = ctypes.c_uint32
    c_u64 = ctypes.c_uint64
    c_sz = ctypes.c_size_t
    c_vp = ctypes.c_void_p
    c_cp = ctypes.c_char_p

    cu.cuInit.argtypes = [c_u32]
    cu.cuInit.restype = c_int
    cu.cuDeviceGet.argtypes = [ctypes.POINTER(c_int), c_int]
    cu.cuDeviceGet.restype = c_int
    cu.cuCtxCreate_v2.argtypes = [ctypes.POINTER(c_vp), c_u32, c_int]
    cu.cuCtxCreate_v2.restype = c_int
    cu.cuCtxDestroy_v2.argtypes = [c_vp]
    cu.cuCtxDestroy_v2.restype = c_int
    cu.cuCtxSynchronize.argtypes = []
    cu.cuCtxSynchronize.restype = c_int
    cu.cuModuleLoad.argtypes = [ctypes.POINTER(c_vp), c_cp]
    cu.cuModuleLoad.restype = c_int
    cu.cuModuleUnload.argtypes = [c_vp]
    cu.cuModuleUnload.restype = c_int
    cu.cuModuleGetFunction.argtypes = [ctypes.POINTER(c_vp), c_vp, c_cp]
    cu.cuModuleGetFunction.restype = c_int
    cu.cuMemAlloc_v2.argtypes = [ctypes.POINTER(c_u64), c_sz]
    cu.cuMemAlloc_v2.restype = c_int
    cu.cuMemFree_v2.argtypes = [c_u64]
    cu.cuMemFree_v2.restype = c_int
    cu.cuMemcpyHtoD_v2.argtypes = [c_u64, c_vp, c_sz]
    cu.cuMemcpyHtoD_v2.restype = c_int
    cu.cuMemcpyDtoH_v2.argtypes = [c_vp, c_u64, c_sz]
    cu.cuMemcpyDtoH_v2.restype = c_int
    cu.cuLaunchKernel.argtypes = [
        c_vp, c_u32, c_u32, c_u32, c_u32, c_u32, c_u32,
        c_u32, c_vp, ctypes.POINTER(c_vp), ctypes.POINTER(c_vp),
    ]
    cu.cuLaunchKernel.restype = c_int
    return cu


def run_gpu_parity(
    cubin_a: Path, cubin_b: Path, n_act: int, q_charts: int,
    fix: dict[str, Any], refA: dict[str, Any], refB: dict[str, Any]
) -> dict[str, int]:
    cu = _bind_cuda_driver()
    require_ok(cu.cuInit(0) == 0, "cuInit failed")
    dev = ctypes.c_int()
    ctx = ctypes.c_void_p()
    require_ok(cu.cuDeviceGet(ctypes.byref(dev), 0) == 0, "cuDeviceGet failed")
    require_ok(cu.cuCtxCreate_v2(ctypes.byref(ctx), 0, dev) == 0, "cuCtxCreate_v2 failed")
    allocs: list[ctypes.c_uint64] = []
    mods: list[ctypes.c_void_p] = []

    def to_dev(arr: np.ndarray) -> ctypes.c_uint64:
        c = np.ascontiguousarray(arr)
        ptr = ctypes.c_uint64()
        require_ok(cu.cuMemAlloc_v2(ctypes.byref(ptr), max(16, int(c.nbytes))) == 0, "cuMemAlloc_v2 failed")
        allocs.append(ptr)
        require_ok(cu.cuMemcpyHtoD_v2(ptr, c.ctypes.data_as(ctypes.c_void_p), int(c.nbytes)) == 0, "cuMemcpyHtoD_v2 failed")
        return ptr

    try:
        max_hits = max(65536, len(refA["cpu_hits"]) + 1024, len(refB["cpu_hits"]) + 1024)
        # --- 1. Branch A Live GPU Launch ---
        modA, fnA = ctypes.c_void_p(), ctypes.c_void_p()
        require_ok(cu.cuModuleLoad(ctypes.byref(modA), str(cubin_a).encode("utf-8")) == 0, "Load cubin_a failed")
        mods.append(modA)
        require_ok(
            cu.cuModuleGetFunction(ctypes.byref(fnA), modA, b"z127_d20_branchA_l5r3_sm86_kernel") == 0,
            "cuModuleGetFunction Branch A failed",
        )
        d_tr, d_ck21 = to_dev(refA["triples"]), to_dev(fix["col_ck21"])
        d_roff, d_ru32, d_sh = to_dev(refA["r_off"]), to_dev(refA["r_u32"]), to_dev(fix["sh01"])
        h_hitsA = np.zeros((max_hits, 9), dtype=np.uint16)
        h_cntA = np.zeros(1, dtype=np.uint32)
        d_hitsA, d_cntA = to_dev(h_hitsA), to_dev(h_cntA)
        n_tr = int(refA["triples"].size)
        argsA = [
            ctypes.c_uint32(n_act), ctypes.c_uint32(q_charts), ctypes.c_uint32(0), ctypes.c_uint32(n_tr),
            d_tr, d_ck21, d_roff, d_ru32, d_sh, d_hitsA, d_cntA, ctypes.c_uint32(max_hits),
        ]
        ptrsA = (ctypes.c_void_p * len(argsA))(*(ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in argsA))
        require_ok(cu.cuLaunchKernel(fnA, n_tr, 1, 1, 256, 1, 1, 0, None, ptrsA, None) == 0, "Launch A failed")
        require_ok(cu.cuCtxSynchronize() == 0, "Sync A failed")
        require_ok(cu.cuMemcpyDtoH_v2(h_cntA.ctypes.data_as(ctypes.c_void_p), d_cntA, 4) == 0, "DtoH cntA failed")
        cntA = int(h_cntA[0])
        require_ok(cntA < max_hits, f"Branch A hit buffer overflow: {cntA}")
        require_ok(
            cu.cuMemcpyDtoH_v2(h_hitsA.ctypes.data_as(ctypes.c_void_p), d_hitsA, int(h_hitsA.nbytes)) == 0,
            "DtoH hitsA failed",
        )
        gpu_hitsA = sorted(tuple(int(x) for x in row) for row in h_hitsA[:cntA])
        require_ok(gpu_hitsA == refA["cpu_hits"], f"Branch A mismatch: gpu={len(gpu_hitsA)} cpu={len(refA['cpu_hits'])}")

        # --- 2. Branch B Live GPU Launch (Full 2 GiB 2^34-bit Bloom + 1 GiB 2^28 CSR) ---
        modB, fnB = ctypes.c_void_p(), ctypes.c_void_p()
        require_ok(cu.cuModuleLoad(ctypes.byref(modB), str(cubin_b).encode("utf-8")) == 0, "Load cubin_b failed")
        mods.append(modB)
        require_ok(
            cu.cuModuleGetFunction(ctypes.byref(fnB), modB, b"z127_d20_branchB_r5_sm86_kernel") == 0,
            "cuModuleGetFunction Branch B failed",
        )
        bloom = np.zeros(1 << 29, dtype=np.uint32)
        bbits = mix34_np(refB["cks"])
        np.bitwise_or.at(
            bloom,
            (bbits >> np.uint64(5)).astype(np.int64),
            (np.uint32(1) << (bbits & np.uint64(31)).astype(np.uint32)),
        )
        csr_off = np.zeros((1 << 28) + 1, dtype=np.uint32)
        np.add.at(csr_off, refB["bkts_s"].astype(np.int64) + 1, 1)
        np.cumsum(csr_off, out=csr_off, dtype=np.uint32)
        d_pairs, d_ck64 = to_dev(refB["j01_pairs"]), to_dev(fix["col_ck64"])
        d_bloom, d_boff, d_bu32 = to_dev(bloom), to_dev(csr_off), to_dev(refB["csr_u32"])
        h_hitsB = np.zeros((max_hits, 10), dtype=np.uint16)
        h_cntB = np.zeros(1, dtype=np.uint32)
        d_hitsB, d_cntB = to_dev(h_hitsB), to_dev(h_cntB)
        n_pr = int(refB["j01_pairs"].size)
        argsB = [
            ctypes.c_uint32(n_act), ctypes.c_uint32(0), ctypes.c_uint32(n_pr),
            d_pairs, d_ck64, d_bloom, d_boff, d_bu32, d_hitsB, d_cntB, ctypes.c_uint32(max_hits),
        ]
        ptrsB = (ctypes.c_void_p * len(argsB))(*(ctypes.cast(ctypes.byref(a), ctypes.c_void_p) for a in argsB))
        require_ok(cu.cuLaunchKernel(fnB, n_pr, 1, 1, 256, 1, 1, 0, None, ptrsB, None) == 0, "Launch B failed")
        require_ok(cu.cuCtxSynchronize() == 0, "Sync B failed")
        require_ok(cu.cuMemcpyDtoH_v2(h_cntB.ctypes.data_as(ctypes.c_void_p), d_cntB, 4) == 0, "DtoH cntB failed")
        cntB = int(h_cntB[0])
        require_ok(cntB < max_hits, f"Branch B hit buffer overflow: {cntB}")
        require_ok(
            cu.cuMemcpyDtoH_v2(h_hitsB.ctypes.data_as(ctypes.c_void_p), d_hitsB, int(h_hitsB.nbytes)) == 0,
            "DtoH hitsB failed",
        )
        gpu_hitsB = sorted(tuple(int(x) for x in row) for row in h_hitsB[:cntB])
        require_ok(gpu_hitsB == refB["cpu_hits"], f"Branch B mismatch: gpu={len(gpu_hitsB)} cpu={len(refB['cpu_hits'])}")
        return {"gpu_hits_branchA": cntA, "gpu_hits_branchB": cntB}
    finally:
        for p in allocs:
            cu.cuMemFree_v2(p)
        for m in mods:
            cu.cuModuleUnload(m)
        cu.cuCtxDestroy_v2(ctx)


def main() -> int:
    ap = argparse.ArgumentParser(description="Zero-Mutation Wave 38 d>=20 SASS, ELF ABI & Parity Gate")
    ap.add_argument("--cubin-a", default="", help="Read-only Branch A sm_86 .cubin")
    ap.add_argument("--cubin-b", default="", help="Read-only Branch B sm_86 .cubin")
    ap.add_argument("--run-gpu", action="store_true", help="Execute live GPU vs CPU set-equality gate")
    ap.add_argument("--n-act", type=int, default=28)
    ap.add_argument("--q-charts", type=int, default=15)
    ap.add_argument("--out-json", default="")
    ap.add_argument("--allow-overwrite-scratch", action="store_true")
    args = ap.parse_args()

    require_ok(12 <= args.n_act <= 63 and 1 <= args.q_charts <= 20, "Invalid --n-act / --q-charts")
    if args.out_json:
        out_p = Path(args.out_json)
        require_ok(
            not out_p.exists() or args.allow_overwrite_scratch,
            f"Refusing to overwrite {out_p} without --allow-overwrite-scratch",
        )

    # Verify Hit8TupleA (18 B) & Hit9Tuple (20 B) numpy row-stride ABI match:
    require_ok(np.zeros((1, 9), dtype=np.uint16).nbytes == 18, "Hit8TupleA 18B stride mismatch")
    require_ok(np.zeros((1, 10), dtype=np.uint16).nbytes == 20, "Hit9Tuple 20B stride mismatch")

    neg_mutants = run_static_gate_negative_mutants()
    fix = build_synthetic_fixture(args.n_act, args.q_charts)
    refA = cpu_ref_and_tables_branchA(args.n_act, args.q_charts, fix["col_ck21"], fix["sh01"])
    refB = cpu_ref_and_tables_branchB(args.n_act, fix["col_ck64"])
    require_ok(len(refA["cpu_hits"]) > 0 and len(refB["cpu_hits"]) > 0, "Non-vacuity check failed")

    # Also verify Carbon Fix #3 (`q_charts = 20` Simplex mode) on CPU reference:
    fix20 = build_synthetic_fixture(min(args.n_act, 24), 20)
    refA20 = cpu_ref_and_tables_branchA(min(args.n_act, 24), 20, fix20["col_ck21"], fix20["sh01"])
    require_ok(len(refA20["cpu_hits"]) > 0, "q_charts=20 CPU reference non-vacuity failed")

    report: dict[str, Any] = {
        "schema": "c38_d20_kernels_parity_v1",
        "QPU": QPU,
        "status": "PRE_SILICON_GATE_PASS" if not args.run_gpu else "LIVE_GPU_PARITY_PASS",
        "n_act": args.n_act,
        "q_charts": args.q_charts,
        "cpu_hits_branchA": len(refA["cpu_hits"]),
        "cpu_wt_hist_branchA": {str(k): v for k, v in sorted(refA["wt_hist"].items())},
        "cpu_early_breaks_branchA": refA["early_breaks"],
        "cpu_q20_hits_branchA": len(refA20["cpu_hits"]),
        "cpu_hits_branchB": len(refB["cpu_hits"]),
        "cpu_wt_hist_branchB": {str(k): v for k, v in sorted(refB["wt_hist"].items())},
        "cpu_early_breaks_branchB": refB["early_breaks"],
        "cpu_standalone_w1_to_5_branchB": refB["standalone_w1_to_5_hits"],
        "static_gate_negative_mutants": neg_mutants,
        "static_audit": {},
        "gpu_parity": None,
    }
    if args.cubin_a:
        report["static_audit"]["branchA"] = audit_cubin_static(
            Path(args.cubin_a), "z127_d20_branchA_l5r3_sm86_kernel", EXPECTED_PARAMS_BRANCH_A
        )
    if args.cubin_b:
        report["static_audit"]["branchB"] = audit_cubin_static(
            Path(args.cubin_b), "z127_d20_branchB_r5_sm86_kernel", EXPECTED_PARAMS_BRANCH_B
        )
    if args.run_gpu:
        require_ok(bool(args.cubin_a and args.cubin_b), "--run-gpu requires --cubin-a and --cubin-b")
        report["gpu_parity"] = run_gpu_parity(
            Path(args.cubin_a), Path(args.cubin_b), args.n_act, args.q_charts, fix, refA, refB
        )
    if args.out_json:
        write_atomic_json(Path(args.out_json), report)

    print(
        f"C38_D20_PARITY_OK cpuA={len(refA['cpu_hits'])} cpuB={len(refB['cpu_hits'])} "
        f"w15={refB['standalone_w1_to_5_hits']} q20={len(refA20['cpu_hits'])} gpu={bool(args.run_gpu)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
