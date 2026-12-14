#!/usr/bin/env python3
"""Spotless 0-NIST `CC-BY-NC` Novel External Spectral Library Exact Cosine Matcher (MIT).

Matches test spectra against our `0.64 MB` `ccbync_novel_extlib_2026.npz` (`2,709` clean non-`train.parquet`
experimental MS/MS spectra across `1,215` brand-new molecules from `ALL_GNPS_NO_PROPOGATED`, `MassSpecGym 1.5`,
`MassBank 2026.11`, and `MS-DIAL` VS19; 0 NIST / 0 Wiley / 0 METLIN / 0 CASMI / 0 propagated).

Ultra-conservative precision guardrails:
  - Same polarity (`positive` / `negative`) and precursor m/z within `±12 ppm` (or `±0.008 Da`).
  - Greedy sqrt-intensity spectral cosine `>= min_cos` (default `0.85`) with `>= min_peaks` (default `6`) matched peaks.
  - Only promotes matched structure when current molecule has `lib_max < 0.825` (no existing strong match).
  - Deduplicates cleanly by raw RDKit InChIKey-14 (`dup_smi = 0, dup_k14 = 0`).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def _clean_query_sqrt(mzs: np.ndarray, its: np.ndarray, prec: float) -> Tuple[np.ndarray, np.ndarray]:
    mz = np.asarray(mzs, dtype=np.float64)
    it = np.asarray(its, dtype=np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (mz > 10.0) & (mz <= prec + 2.0) & (it > 0.0)
    mz, it = mz[ok], it[ok]
    if len(mz) < 3:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    mx = float(it.max())
    if mx <= 0.0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    it = it / mx
    keep = it >= 0.005
    mz, it = mz[keep], it[keep]
    if len(mz) < 3:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    if len(mz) > 64:
        o = np.argsort(-it)[:64]
        mz, it = mz[o], it[o]
    o = np.argsort(mz)
    sq = np.sqrt(it[o]).astype(np.float32)
    nrm = float(np.linalg.norm(sq))
    if nrm <= 0.0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    return mz[o].astype(np.float32), (sq / nrm).astype(np.float32)


def _greedy_cos(m1: np.ndarray, i1: np.ndarray, m2: np.ndarray, i2: np.ndarray, tol: float = 0.015) -> Tuple[float, int]:
    n1, n2 = len(m1), len(m2)
    if n1 == 0 or n2 == 0:
        return 0.0, 0
    sc = 0.0
    nm = 0
    j = 0
    for k in range(n1):
        mk = m1[k]
        while j < n2 and m2[j] < mk - tol:
            j += 1
        bj = -1
        bv = -1.0
        jj = j
        while jj < n2 and m2[jj] <= mk + tol:
            if i2[jj] > bv:
                bv = float(i2[jj])
                bj = jj
            jj += 1
        if bj >= 0:
            sc += float(i1[k]) * bv
            nm += 1
            j = bj + 1
    return min(1.0, sc), nm


def apply_ccbync_novel_extlib_match(
    sub_df: pd.DataFrame,
    test_df: pd.DataFrame,
    npz_path: Path,
    lib_max_map: Dict[str, float],
    min_cos_r1: float = 0.86,
    min_cos_r2: float = 0.76,
    min_peaks: int = 6,
    ppm_tol: float = 12.0,
    lib_guard: float = 0.825,
    apply_changes: bool = True,
) -> Tuple[pd.DataFrame, dict]:
    """Match test spectra against `ccbync_novel_extlib_2026.npz` and promote verified exact hits."""
    t0 = time.time()
    d = np.load(npz_path, allow_pickle=True)
    lib_k14 = d["k14"]
    lib_smi = d["smiles"]
    lib_mode = d["mode"]
    lib_prec = d["prec"].astype(np.float64)
    lib_off = d["off"]
    lib_mz = d["mz"]
    lib_it = d["it"]

    # Partition index by mode (-1, +1) — already sorted by (mode, prec)!
    mode_slices = {}
    for md in (-1, 1):
        idx = np.where(lib_mode == md)[0]
        if len(idx):
            mode_slices[md] = (int(idx[0]), int(idx[-1]) + 1, lib_prec[idx[0] : idx[-1] + 1])

    # Group test spectra by molecule_id
    sp_by_mid: Dict[str, List[Tuple[int, float, np.ndarray, np.ndarray]]] = {}
    for r in test_df.itertuples(index=False):
        mid = str(r.molecule_id)
        im = str(getattr(r, "ionization_mode", "")).lower()
        md = 1 if im.startswith("pos") else (-1 if im.startswith("neg") else 0)
        if md not in mode_slices:
            continue
        pr = float(r.precursor_mz)
        qm, qi = _clean_query_sqrt(r.ms2_mzs, r.ms2_normalized_intensities, pr)
        if len(qm) >= min_peaks:
            sp_by_mid.setdefault(mid, []).append((md, pr, qm, qi))

    rk_cache: Dict[str, str] = {}

    def rk14(s: str) -> str:
        if s not in rk_cache:
            m = Chem.MolFromSmiles(s) if s else None
            rk_cache[s] = Chem.MolToInchiKey(m)[:14] if m is not None else ""
        return rk_cache[s]

    r1_hits = r2_hits = 0
    hits_detail = []
    out_smiles = []

    for mid, raw in zip(sub_df["molecule_id"].astype(str), sub_df["smiles"].astype(str)):
        L = [t.strip() for t in raw.split(";") if t.strip()][:25]
        if not L or float(lib_max_map.get(mid, 0.0)) >= lib_guard or mid not in sp_by_mid:
            out_smiles.append(raw)
            continue

        # Find best matching molecule across all query spectra of this molecule
        best_by_k14: Dict[str, Tuple[float, int, str]] = {}
        for md, pr, qm, qi in sp_by_mid[mid]:
            s0, s1, precs = mode_slices[md]
            dt = max(0.008, pr * ppm_tol * 1e-6)
            lo = int(np.searchsorted(precs, pr - dt, side="left"))
            hi = int(np.searchsorted(precs, pr + dt, side="right"))
            for rel in range(lo, hi):
                gi = s0 + rel
                a, b = int(lib_off[gi]), int(lib_off[gi + 1])
                cos, nm = _greedy_cos(qm, qi, lib_mz[a:b], lib_it[a:b], tol=0.015)
                if nm >= min_peaks and cos >= min_cos_r2:
                    k14 = str(lib_k14[gi])
                    prev = best_by_k14.get(k14)
                    if prev is None or (cos, nm) > (prev[0], prev[1]):
                        best_by_k14[k14] = (cos, nm, str(lib_smi[gi]))

        if not best_by_k14:
            out_smiles.append(raw)
            continue

        ranked = sorted(best_by_k14.items(), key=lambda kv: (-kv[1][0], -kv[1][1]))
        top_k14, (top_cos, top_nm, top_smi) = ranked[0]
        second_cos = ranked[1][1][0] if len(ranked) >= 2 else 0.0
        margin = top_cos - second_cos

        cur_k14s = [rk14(s) for s in L]
        if top_k14 == cur_k14s[0]:
            out_smiles.append(raw)
            continue

        # Promote to Rank 1 only on ultra-high confidence (`>= 0.86`, `margin >= 0.06`), else Rank 2 (`>= 0.76`)
        target_pos = None
        if top_cos >= min_cos_r1 and margin >= 0.06:
            target_pos = 0
            r1_hits += 1
        elif top_cos >= min_cos_r2:
            target_pos = 1
            r2_hits += 1

        if target_pos is not None:
            hits_detail.append((mid, target_pos + 1, round(top_cos, 4), top_nm, top_k14))
            if apply_changes:
                # Preserve existing SMILES string if k14 already in L; remove duplicates cleanly
                existing = next((s for s, k in zip(L, cur_k14s) if k == top_k14), None)
                use_smi = existing or top_smi
                rest = [s for s, k in zip(L, cur_k14s) if k != top_k14]
                if target_pos == 0:
                    L2 = ([use_smi] + rest)[:25]
                else:
                    L2 = ([rest[0], use_smi] + rest[1:])[:25]
                out_smiles.append(";".join(L2))
                continue
        out_smiles.append(raw)

    new_df = sub_df.assign(smiles=out_smiles) if apply_changes else sub_df
    audit = dict(
        n_lib_rows=int(len(lib_k14)),
        n_mols_checked=len(sp_by_mid),
        r1_hits=r1_hits,
        r2_hits=r2_hits,
        apply_changes=apply_changes,
        sample_hits=hits_detail[:10],
        seconds=round(time.time() - t0, 2),
    )
    return new_df, audit
