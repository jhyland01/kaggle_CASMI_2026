#!/usr/bin/env python3
"""MIT-Licensed Option-A `FPNet10k-OptA-v2` Trainer (Fixed Raw-z Contrastive Loss + Dual Zero-Leakage Gate + Exact gap_sd Parity).

Fixes the Phase-2 `z_n` scale-collapse bug completely by using the EXACT native `06_train_fpnet.py`
loss (`lb + 1.0 * lc + 0.1 * le` with RAW `z`, ZERO premature variance normalization during training!)
and strictly gates Fold-0 on BOTH:
  1. `valNP150` (`150` Enveda `timsTOF` natural products — exact hidden-test instrument domain!)
  2. `HOLDOUT-500` (`500` strictly `train.parquet`-disjoint external pool molecules, ~220 NPs!)
measuring `MRR`, `CASMI`, `Hit@1`, and exact `gap_sd` ratio (`sd_new / sd_base`).

Only if Fold-0 STRICTLY improves BOTH `valNP150` and `HOLDOUT-500` does it train all three
100%-data Option-A spotless production checkpoints (`0.00s` extra Kaggle runtime!):
  1. `fpnet_full1_optA_v2.pt` (Engine 1 `v4b` primary retrieval bank)
  2. `fpnet_0_optA_v2.pt`     (Engine 1 `v4b` `fe_A.pt` + PubChem 105.9M `fpnet_0.pt`)
  3. `fpnet_1_optA_v2.pt`     (Engine 1 `v4b` `fe_B.pt` + PubChem 105.9M `fpnet_1.pt`)

100% Option-A Spotless Compliance (Enveda CASMI 2026 Host Rules 745072, 745841, 750330):
  - ZERO `nakhun/casmi26-extlib2`, ZERO `ishankarnick/casmi26-vtlp`, ZERO `catalogue-experiment-saner`.
  - ZERO `NIST`, `CASMI` prior years, `METLIN`, `Wiley`, `mzCloud`, `HMDB`, `Metabolon`, `SCIEX`, `DEREPLICATOR`.
  - License: MIT.
"""
from __future__ import annotations

import argparse
import gc
import gzip
import json
import math
import os
import pickle
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from route2.v83_pool_fusion import FPNET_ADDUCT_IX, FPNet10k, _collate_fpnet, _fpnet_prep_peaks, _merge_peaks

STRICT_BAN_RE = re.compile(
    r"(?:\bnist\b|nist14|nist17|nist20|nist23|casmi|metlin|wiley|mzcloud|hmdb|metabolon|sciex|dereplicator|massfrontier)",
    re.I,
)
CE_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)")


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}] " + " ".join(str(x) for x in a), flush=True)


def parse_ce_num(val) -> float:
    if val is None:
        return float("nan")
    if isinstance(val, (list, tuple, np.ndarray)):
        vals = [float(x) for x in val if x is not None and np.isfinite(float(x)) and 0.0 < float(x) <= 250.0]
        return float(np.mean(vals)) if vals else float("nan")
    try:
        v = float(val)
        return v if (np.isfinite(v) and 0.0 < v <= 250.0) else float("nan")
    except Exception:
        nums = [float(x) for x in CE_NUM_RE.findall(str(val)) if 0.0 < float(x) <= 250.0]
        return float(np.mean(nums)) if nums else float("nan")


def parse_ce_pair(ce_ev):
    if ce_ev is not None:
        if isinstance(ce_ev, (list, tuple, np.ndarray)):
            vals = [float(x) for x in ce_ev if x is not None and np.isfinite(float(x)) and float(x) > 0]
            if vals:
                return float(np.mean(vals)), min(len(vals), 8)
        else:
            try:
                v = float(ce_ev)
                if np.isfinite(v) and v > 0:
                    return v, 1
            except Exception:
                pass
    return float("nan"), 1


def parse_formula_vec(f: str) -> np.ndarray:
    ELS = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I")
    v = np.zeros(len(ELS), dtype=np.float32)
    if not f:
        return v
    mp = {e: i for i, e in enumerate(ELS)}
    for el, cnt in re.findall(r"([A-Z][a-z]?)(\d*)", str(f)):
        if el in mp:
            v[mp[el]] += float(cnt) if cnt else 1.0
    return np.log1p(v)


def casmi_weight(rank1: int) -> float:
    if rank1 == 1:
        return 1.0
    if rank1 <= 5:
        return 0.5
    if rank1 <= 25:
        return 0.25
    return 0.0


def build_formula_idx(pforms: np.ndarray, cache_dir: Path):
    p = cache_dir / "pool_formula_idx.npz"
    if p.exists():
        return np.load(p)
    t0 = time.time()
    n = len(pforms)
    f_order = np.argsort(pforms, kind="mergesort").astype(np.int32)
    sf = pforms[f_order]
    pid_fstart = np.zeros(n, dtype=np.int32)
    pid_fend = np.zeros(n, dtype=np.int32)
    i = 0
    while i < n:
        j = i + 1
        fi = sf[i]
        while j < n and sf[j] == fi:
            j += 1
        idxs = f_order[i:j]
        pid_fstart[idxs] = i
        pid_fend[idxs] = j
        i = j
    np.savez(p, f_order=f_order, pid_fstart=pid_fstart, pid_fend=pid_fend)
    log(f"[CACHE] Built pool_formula_idx.npz ({n:,}) in {time.time()-t0:.1f}s")
    return np.load(p)


def build_streaming_train_cache(train_pq: Path, k2p: dict[str, int], cache_dir: Path):
    """Low-RAM streaming cache of competition train.parquet -> raw flat binary files (~1.4 GB on disk, < 3 GB RAM!)."""
    if (cache_dir / "tr_meta.npz").exists():
        log("[CACHE] Reusing streaming tr_meta.npz")
        return
    t0 = time.time()
    pf = pq.ParquetFile(train_pq)
    cols = [
        "ingest_lib", "inchikey14", "ionization_mode", "instrument_type", "adduct",
        "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev",
    ]
    unk_ad = FPNET_ADDUCT_IX["<unk>"]
    mz_bin = cache_dir / "tr_mz.f32"
    it_bin = cache_dir / "tr_it.f32"
    lens_l, pid_l, ad_l, mode_l, prec_l, ce_l, cen_l, tims_l, testmz_l, npex_l = [], [], [], [], [], [], [], [], [], []
    with open(mz_bin, "wb") as f_mz, open(it_bin, "wb") as f_it:
        for rg in range(pf.num_row_groups):
            df = pf.read_row_group(rg, columns=cols).to_pandas()
            ik14s = df["inchikey14"].astype(str).str[:14].to_numpy()
            libs = df["ingest_lib"].fillna("").astype(str).to_numpy()
            insts = df["instrument_type"].fillna("").astype(str).str.lower().to_numpy()
            modes = df["ionization_mode"].fillna("positive").astype(str).str.lower().to_numpy()
            adds = df["adduct"].fillna("").astype(str).to_numpy()
            precs = df["precursor_mz"].to_numpy(dtype=np.float64)
            ce_evs = df["collision_energy_ev"].to_numpy()
            mzs_col = df["ms2_mzs"].to_numpy()
            its_col = df["ms2_normalized_intensities"].to_numpy()
            rg_mzs, rg_its = [], []
            for i in range(len(df)):
                pid = k2p.get(ik14s[i], -1)
                if pid < 0:
                    continue
                prec = float(precs[i])
                if not np.isfinite(prec) or prec < 40.0 or prec > 2000.0:
                    continue
                mzr, itr = mzs_col[i], its_col[i]
                if mzr is None or itr is None or len(mzr) < 3:
                    continue
                mz = np.asarray(mzr, dtype=np.float32)
                it = np.asarray(itr, dtype=np.float32)
                keep = (mz > 0.0) & (mz <= prec + 2.0) & (it > 0.0)
                if int(keep.sum()) < 3:
                    continue
                mz, it = mz[keep], it[keep]
                mx = float(it.max())
                if mx <= 0.0:
                    continue
                it = it / mx
                keep2 = it >= 1e-3
                mz, it = mz[keep2], it[keep2]
                if len(mz) < 3:
                    continue
                if len(mz) > 128:
                    sel = np.argpartition(-it, 127)[:128]
                    mz, it = mz[sel], it[sel]
                o = np.argsort(mz)
                rg_mzs.append(mz[o])
                rg_its.append(it[o])
                lens_l.append(len(o))
                pid_l.append(pid)
                ad_l.append(FPNET_ADDUCT_IX.get(adds[i], unk_ad))
                mode_l.append(1 if ("pos" in modes[i] or modes[i] == "1") else -1)
                prec_l.append(prec)
                cev, cen = parse_ce_pair(ce_evs[i])
                ce_l.append(cev)
                cen_l.append(cen)
                tims_l.append(1 if ("tims" in insts[i] or "qtof" in insts[i] or "tof" in insts[i]) else 0)
                testmz_l.append(1 if (120.0 <= prec <= 950.0) else 0)
                npex_l.append(1 if libs[i] == "enveda-np-examples" else 0)
            if rg_mzs:
                np.concatenate(rg_mzs).astype(np.float32).tofile(f_mz)
                np.concatenate(rg_its).astype(np.float32).tofile(f_it)
            del df, rg_mzs, rg_its
    off = np.zeros(len(lens_l) + 1, dtype=np.int64)
    np.cumsum(lens_l, out=off[1:])
    np.save(cache_dir / "tr_off.npy", off)
    np.savez(
        cache_dir / "tr_meta.npz",
        pid=np.asarray(pid_l, np.int32), adduct_ix=np.asarray(ad_l, np.int16),
        mode=np.asarray(mode_l, np.int8), prec=np.asarray(prec_l, np.float32),
        ce=np.asarray(ce_l, np.float32), ce_n=np.asarray(cen_l, np.int16),
        is_timstof=np.asarray(tims_l, np.int8), in_test_mz=np.asarray(testmz_l, np.int8),
        is_npex=np.asarray(npex_l, np.int8),
    )
    gc.collect()
    log(f"[CACHE] Built streaming tr_meta.npz: {len(lens_l):,} spectra (npex={sum(npex_l):,}) in {time.time()-t0:.1f}s")


def build_streaming_ext_cache(scratch: Path, k2p: dict[str, int], npk_keys: set[str], tr_pids: set[int], cache_dir: Path):
    """Low-RAM streaming cache of ALL 3 spotless Option-A external MS2 sources (MassBank + open_ms2_clean + extlib-gnps-full)."""
    if (cache_dir / "ext_meta.npz").exists():
        log("[CACHE] Reusing streaming ext_meta.npz")
        return
    t0 = time.time()
    unk_ad = FPNET_ADDUCT_IX["<unk>"]
    mz_bin = cache_dir / "ext_mz.f32"
    it_bin = cache_dir / "ext_it.f32"
    offs = [0]
    pids, adds, modes, precs, ces, srcs, is_np_arr = [], [], [], [], [], [], []
    mz_buf, it_buf = [], []

    def flush(f_mz, f_it):
        if mz_buf:
            np.concatenate(mz_buf).astype(np.float32).tofile(f_mz)
            np.concatenate(it_buf).astype(np.float32).tofile(f_it)
            mz_buf.clear()
            it_buf.clear()

    def add_spec(f_mz, f_it, pid: int, ik14: str, mz: np.ndarray, it: np.ndarray, prec: float, mode: int, add_s: str, ce_v: float, src_id: int) -> bool:
        if not np.isfinite(prec) or prec < 50.0 or prec > 1200.0:
            return False
        ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0.0) & (it > 0.0) & (mz <= prec + 2.5)
        if int(ok.sum()) < 3:
            return False
        mz = mz[ok].astype(np.float32)
        it = it[ok].astype(np.float32)
        mx = float(it.max())
        if mx <= 0.0:
            return False
        it = it / mx
        if len(mz) > 128:
            sel = np.sort(np.argsort(-it)[:128])
            mz, it = mz[sel], it[sel]
        o = np.argsort(mz)
        mz_buf.append(mz[o])
        it_buf.append(it[o])
        offs.append(offs[-1] + len(o))
        pids.append(pid)
        adds.append(FPNET_ADDUCT_IX.get(add_s, unk_ad))
        modes.append(mode)
        precs.append(prec)
        ces.append(ce_v)
        srcs.append(src_id)
        is_np_arr.append(1 if ik14 in npk_keys else 0)
        if len(mz_buf) >= 20000:
            flush(f_mz, f_it)
        return True

    with open(mz_bin, "wb") as f_mz, open(it_bin, "wb") as f_it:
        # 1) MassBank-Harmonized (MS2-only, schema_arrow, strict ban)
        mb_p = scratch / "public_datasets/massbank_harmonized/spectra.parquet"
        mba = set(pq.ParquetFile(mb_p).schema_arrow.names)
        mbc = [c for c in ("inchikey", "adduct", "ion_mode", "precursor_mz", "exact_mass", "collision_energy", "mzs", "intensities", "is_casmi_subset", "ms_type", "source", "source_institution", "license", "authors", "copyright", "spectrum_id") if c in mba]
        mb = pd.read_parquet(mb_p, columns=mbc)
        ok_mb = (~mb["is_casmi_subset"].fillna(False).astype(bool)) & (mb["ms_type"].astype(str).str.upper() == "MS2")
        for c in ("source", "source_institution", "license", "authors", "copyright", "spectrum_id"):
            if c in mb.columns:
                ok_mb &= ~mb[c].fillna("").astype(str).str.contains(STRICT_BAN_RE)
        n_mb = 0
        for r in mb[ok_mb].itertuples(index=False):
            ik = str(r.inchikey)[:14] if pd.notna(r.inchikey) else ""
            pid = k2p.get(ik, -1)
            if pid < 0 or ((ik not in npk_keys) and (pid in tr_pids)):
                continue
            mode = 1 if "pos" in str(r.ion_mode).lower() else -1
            add_s = str(r.adduct) if pd.notna(r.adduct) else ("[M+H]+" if mode > 0 else "[M-H]-")
            prec = float(r.precursor_mz) if pd.notna(r.precursor_mz) else 0.0
            ce_v = parse_ce_num(getattr(r, "collision_energy", None))
            if add_spec(f_mz, f_it, pid, ik, np.asarray(r.mzs, np.float64), np.asarray(r.intensities, np.float64), prec, mode, add_s, ce_v, 1):
                n_mb += 1
        flush(f_mz, f_it)
        del mb
        gc.collect()
        log(f"[Ext 1/3 MassBank] kept {n_mb:,}")

        # 2) OUR MIT open_ms2_clean
        om_dir = scratch / "optA_phase1/open_ms2_clean"
        om_df = pd.read_parquet(om_dir / "open_ms2_meta.parquet", columns=["inchikey14", "precursor_mz", "ionization_mode", "adduct", "source"])
        assert int(om_df["source"].astype(str).str.contains(STRICT_BAN_RE).sum()) == 0
        om_off = np.load(om_dir / "open_ms2_offsets.npy")
        om_mz = np.load(om_dir / "open_ms2_mz_flat.npy", mmap_mode="r")
        om_in = np.load(om_dir / "open_ms2_in_flat.npy", mmap_mode="r")
        iks_om = om_df["inchikey14"].fillna("").astype(str).str[:14].to_numpy()
        precs_om = om_df["precursor_mz"].to_numpy(dtype=np.float64)
        modes_om = om_df["ionization_mode"].fillna("positive").astype(str).to_numpy()
        adds_om = om_df["adduct"].fillna("").astype(str).to_numpy()
        n_om = 0
        for idx in range(len(om_df)):
            ik = iks_om[idx]
            pid = k2p.get(ik, -1)
            if pid < 0 or ((ik not in npk_keys) and (pid in tr_pids)):
                continue
            s0, s1 = int(om_off[idx]), int(om_off[idx + 1])
            if s1 - s0 < 3:
                continue
            mode = 1 if "pos" in modes_om[idx].lower() else -1
            add_s = adds_om[idx] or ("[M+H]+" if mode > 0 else "[M-H]-")
            if add_spec(f_mz, f_it, pid, ik, np.asarray(om_mz[s0:s1], np.float64), np.asarray(om_in[s0:s1], np.float64), float(precs_om[idx]), mode, add_s, float("nan"), 2):
                n_om += 1
        flush(f_mz, f_it)
        del om_df, om_off, om_mz, om_in
        gc.collect()
        log(f"[Ext 2/3 open_ms2_clean] kept {n_om:,}")

        # 3) extlib-gnps-full (strict ban + undo sqrt ext_in**2!)
        g_dir = scratch / "public_datasets/extlib_gnps_full"
        g_df = pd.read_parquet(g_dir / "ext_meta.parquet")
        g_mz = np.load(g_dir / "ext_mz.npy", mmap_mode="r")
        g_in = np.load(g_dir / "ext_in.npy", mmap_mode="r")
        ok_g = np.ones(len(g_df), dtype=bool)
        for c in ("source_library", "source_id", "licence"):
            if c in g_df.columns:
                ok_g &= ~g_df[c].fillna("").astype(str).str.contains(STRICT_BAN_RE).to_numpy()
        iks_g = g_df["inchikey14"].fillna("").astype(str).str[:14].to_numpy()
        precs_g = g_df["precursor_mz"].to_numpy(dtype=np.float64)
        modes_g = g_df["ionization_mode"].fillna("positive").astype(str).to_numpy()
        adds_g = g_df["adduct"].fillna("").astype(str).to_numpy()
        n_g = 0
        for idx in np.flatnonzero(ok_g):
            ik = iks_g[idx]
            pid = k2p.get(ik, -1)
            if pid < 0 or ((ik not in npk_keys) and (pid in tr_pids)):
                continue
            mode = 1 if "pos" in modes_g[idx].lower() else -1
            add_s = adds_g[idx] or ("[M+H]+" if mode > 0 else "[M-H]-")
            sq = np.asarray(g_in[idx], np.float64)
            if add_spec(f_mz, f_it, pid, ik, np.asarray(g_mz[idx], np.float64), sq * sq, float(precs_g[idx]), mode, add_s, float("nan"), 3):
                n_g += 1
        flush(f_mz, f_it)
        del g_df, g_mz, g_in
        gc.collect()
        log(f"[Ext 3/3 extlib-gnps-full] kept {n_g:,}")

    np.save(cache_dir / "ext_off.npy", np.asarray(offs, dtype=np.int64))
    np.savez(
        cache_dir / "ext_meta.npz",
        pid=np.asarray(pids, dtype=np.int64),
        adduct_ix=np.asarray(adds, dtype=np.int32),
        mode=np.asarray(modes, dtype=np.int8),
        prec=np.asarray(precs, dtype=np.float32),
        ce=np.asarray(ces, dtype=np.float32),
        src=np.asarray(srcs, dtype=np.int8),
        is_np=np.asarray(is_np_arr, dtype=np.int8),
    )
    log(f"[Ext DONE] {len(pids):,} spotless external pool spectra ({len(set(pids)):,} unique pool structs) in {time.time()-t0:.1f}s")


def build_val_benchmarks(
    scratch: Path,
    k2p: dict[str, int],
    pmass: np.ndarray,
    tr_pids: set[int],
    p_innpk: np.ndarray,
    e_pid: np.ndarray,
    e_off: np.ndarray,
    e_mz: np.memmap,
    e_it: np.memmap,
    e_add: np.ndarray,
    e_mode: np.ndarray,
    e_prec: np.ndarray,
    e_ce: np.ndarray,
):
    """Build BOTH strict zero-leakage benchmarks:
      1) valNP150 (150 Enveda timsTOF NPs — exact competition instrument!)
      2) HOLDOUT-500 (500 strictly train.parquet-disjoint external pool molecules, ~220 NPs!)
    """
    # 1) valNP150
    with gzip.open(scratch / "tj_eval_bundles_ds/valNP150_full_bench.pkl.gz", "rb") as f:
        vb = pickle.load(f)
    val150_k14 = {str(m["tkey"])[:14] for m in vb["meta"]}
    val150_pids = {k2p[k] for k in val150_k14 if k in k2p}

    # Pull exact Enveda timsTOF spectra for valNP150 from train.parquet
    tr_pq = scratch / "comp_data/train.parquet"
    df_v = pd.read_parquet(
        tr_pq,
        columns=["inchikey14", "ionization_mode", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev"],
        filters=[("inchikey14", "in", sorted(val150_k14))],
    )
    unk_ad = FPNET_ADDUCT_IX["<unk>"]
    v_views_by_k = defaultdict(list)
    for k14, sub in df_v.groupby("inchikey14", sort=False):
        by_am = defaultdict(list)
        for r in list(sub.itertuples(index=False))[:16]:
            pol = 1.0 if "pos" in str(r.ionization_mode).lower() else -1.0
            prec = float(r.precursor_mz)
            add = str(r.adduct)
            ad_ix = FPNET_ADDUCT_IX.get(add, unk_ad)
            cev, cen = parse_ce_pair(r.collision_energy_ev)
            mz = np.asarray(r.ms2_mzs, dtype=np.float64)
            it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
            pm_a, pi_a = _fpnet_prep_peaks(mz, it, prec)
            if len(pm_a) > 0:
                v_views_by_k[str(k14)[:14]].append(dict(
                    mz=pm_a, it=pi_a, prec=prec, adduct_ix=ad_ix,
                    ce=0.0 if not np.isfinite(cev) else cev, ce_known=1.0 if np.isfinite(cev) else 0.0,
                    n_merged=cen, mode=pol,
                ))
                by_am[(add, pol, ad_ix)].append((mz, it, prec, cev))
        for (add, pol, ad_ix), grp in by_am.items():
            if len(grp) >= 2:
                mmz, mit = _merge_peaks([(g[0], g[1]) for g in grp])
                prec_m = float(np.median([g[2] for g in grp]))
                ces = [g[3] for g in grp if np.isfinite(g[3]) and g[3] > 0]
                pm_a, pi_a = _fpnet_prep_peaks(mmz, mit, prec_m)
                if len(pm_a) > 0:
                    v_views_by_k[str(k14)[:14]].append(dict(
                        mz=pm_a, it=pi_a, prec=prec_m, adduct_ix=ad_ix,
                        ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0,
                        n_merged=min(len(grp), 8), mode=pol,
                    ))
    valNP150_cases = []
    for m in vb["meta"]:
        k14 = str(m["tkey"])[:14]
        tp = k2p.get(k14, -1)
        vs = v_views_by_k.get(k14, [])
        if tp < 0 or not vs:
            continue
        mass = float(pmass[tp])
        tol = mass * 15e-6
        lo = int(np.searchsorted(pmass, mass - tol, "left"))
        hi = int(np.searchsorted(pmass, mass + tol, "right"))
        cands = np.arange(lo, hi, dtype=np.int64)
        if tp not in cands or len(cands) < 2:
            continue
        t_ix = int(np.where(cands == tp)[0][0])
        valNP150_cases.append((k14, vs, cands, t_ix, True))

    # 2) HOLDOUT-500: 500 strictly train.parquet-disjoint external pool molecules (deterministic seed=2026)
    rng_h = np.random.default_rng(2026)
    ext_by_pid = defaultdict(list)
    for j in range(len(e_pid)):
        p = int(e_pid[j])
        if p in tr_pids or p in val150_pids:
            continue
        if len(ext_by_pid[p]) < 8:
            ext_by_pid[p].append(j)
    disjoint_pids = sorted(ext_by_pid.keys())
    np_disj = [p for p in disjoint_pids if p_innpk[p]]
    gen_disj = [p for p in disjoint_pids if not p_innpk[p]]
    pick_np = rng_h.choice(np_disj, size=min(250, len(np_disj)), replace=False).tolist()
    pick_gen = rng_h.choice(gen_disj, size=min(250, len(gen_disj)), replace=False).tolist()
    hold500_pids = set(pick_np + pick_gen)

    hold500_cases = []
    for p in pick_np + pick_gen:
        mass = float(pmass[p])
        tol = mass * 15e-6
        lo = int(np.searchsorted(pmass, mass - tol, "left"))
        hi = int(np.searchsorted(pmass, mass + tol, "right"))
        cands = np.arange(lo, hi, dtype=np.int64)
        if len(cands) < 5 or p not in cands:
            continue
        t_ix = int(np.where(cands == p)[0][0])
        vs = []
        for j in ext_by_pid[p][:6]:
            s0, s1 = int(e_off[j]), int(e_off[j + 1])
            mz = np.asarray(e_mz[s0:s1], np.float64)
            it = np.asarray(e_it[s0:s1], np.float64)
            pr = float(e_prec[j])
            pm_a, pi_a = _fpnet_prep_peaks(mz, it, pr)
            if len(pm_a) > 0:
                cev = float(e_ce[j])
                vs.append(dict(
                    mz=pm_a, it=pi_a, prec=pr, adduct_ix=int(e_add[j]),
                    ce=0.0 if not np.isfinite(cev) else cev, ce_known=1.0 if np.isfinite(cev) else 0.0,
                    n_merged=1, mode=float(e_mode[j]),
                ))
        if vs:
            hold500_cases.append((str(p), vs, cands, t_ix, bool(p_innpk[p])))

    log(f"[BENCH] valNP150={len(valNP150_cases)} mols | HOLDOUT-500={len(hold500_cases)} train-disjoint mols (NP={sum(x[4] for x in hold500_cases)})")
    return valNP150_cases, hold500_cases, val150_pids, hold500_pids


@torch.no_grad()
def eval_fpnet(model: FPNet10k, cases: list, pfp_gpu: torch.Tensor, bit_shifts: torch.Tensor, nbits: int, dev: torch.device) -> dict:
    model.eval()
    all_views, slices = [], []
    for _, vs, _, _, _ in cases:
        s0 = len(all_views)
        all_views.extend(vs)
        slices.append((s0, len(all_views)))
    zs = []
    for i in range(0, len(all_views), 128):
        cargs = _collate_fpnet(all_views[i:i + 128], dev)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
            z, _ = model(*cargs)
        zs.append(z.float().cpu().numpy())
    Z_all = np.concatenate(zs, axis=0)

    mrrs, casmis, h1s, z_sds, gap_sds = [], [], [], [], []
    np_mrrs, np_casmis = [], []
    for idx, (_, _, cands, t_ix, is_np) in enumerate(cases):
        s0, s1 = slices[idx]
        zm = Z_all[s0:s1].mean(axis=0)
        z_sds.append(float(zm.std()))
        z_t = torch.from_numpy(zm).to(dev, dtype=torch.float32)
        c_t = torch.from_numpy(cands).to(dev, dtype=torch.long)
        # Chunk unpack to keep VRAM tiny even for huge mass windows
        sc_parts = []
        for k in range(0, len(cands), 4096):
            pk = pfp_gpu[c_t[k:k + 4096]]
            fp = ((pk.unsqueeze(-1) >> bit_shifts) & 1).reshape(len(pk), -1)[:, :nbits].float()
            sc_parts.append((fp @ z_t).cpu().numpy())
        sc = np.concatenate(sc_parts, axis=0)
        if len(sc) >= 2:
            gap_sds.append(float(sc.std()))
        t_sc = sc[t_ix]
        rank1 = int((sc > t_sc).sum()) + 1
        mrrs.append(1.0 / rank1)
        casmis.append(casmi_weight(rank1))
        h1s.append(1.0 if rank1 == 1 else 0.0)
        if is_np:
            np_mrrs.append(1.0 / rank1)
            np_casmis.append(casmi_weight(rank1))
    return dict(
        n=len(cases),
        mrr=float(np.mean(mrrs)),
        casmi=float(np.mean(casmis)),
        h1=float(np.mean(h1s)),
        np_mrr=float(np.mean(np_mrrs)) if np_mrrs else 0.0,
        np_casmi=float(np.mean(np_casmis)) if np_casmis else 0.0,
        z_sd=float(np.mean(z_sds)),
        gap_sd=float(np.mean(gap_sds)),
    )


def scale_head_sd(sd: dict[str, torch.Tensor], scale: float) -> dict[str, torch.Tensor]:
    out = {k: v.clone() for k, v in sd.items()}
    if abs(scale - 1.0) > 1e-5:
        for k in ("head.3.weight", "head.3.bias", "head.2.weight", "head.2.bias"):
            if k in out:
                out[k] = out[k] * float(scale)
        # Only scale final linear layer of head
    return out


def scale_final_head_only(sd: dict[str, torch.Tensor], scale: float) -> dict[str, torch.Tensor]:
    """Pure-scale calibration (shift=0.0!) on the final linear layer of FPNet10k.head."""
    out = {k: v.clone() for k, v in sd.items()}
    if abs(scale - 1.0) <= 1e-5:
        return out
    head_w_keys = sorted([k for k in out if k.startswith("head.") and k.endswith(".weight")])
    assert head_w_keys, f"No head.*.weight found in {list(out.keys())[:20]}"
    w_key = head_w_keys[-1]
    b_key = w_key[:-7] + ".bias"
    out[w_key] = out[w_key] * float(scale)
    if b_key in out:
        out[b_key] = out[b_key] * float(scale)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", default="/content/scratch")
    ap.add_argument("--out", default="/content/scratch/optA_phase3")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--K", type=int, default=191)
    ap.add_argument("--skip-gate", action="store_true")
    ap.add_argument("--alpha", type=float, default=1.0)
    args = ap.parse_args()

    t0 = time.time()
    scratch = Path(args.scratch)
    out_dir = Path(args.out)
    cache_dir = out_dir / "_fpnet_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    amp_dt = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8) else torch.float16
    log(f"=== FPNet10k-OptA-v2 (RAW-z lam=1.0 + Dual Zero-Leakage Gate) on {dev} ({amp_dt}) ===")

    v2_pool = scratch / "public_datasets/casmi26_v2_pool"
    pool = pd.read_parquet(v2_pool / "pool_meta.parquet", columns=["key", "mass", "formula"])
    pkeys = pool["key"].astype(str).to_numpy()
    pmass = pool["mass"].to_numpy(dtype=np.float64)
    pforms = pool["formula"].fillna("").astype(str).to_numpy()
    k2p = dict(zip(pkeys, np.arange(len(pool), dtype=np.int32)))
    pfp = np.load(v2_pool / "pool_fp.npy", mmap_mode="r")
    pelem = np.stack([parse_formula_vec(f) for f in pforms], axis=0)
    n_pool = len(pmass)
    del pool
    gc.collect()

    fidx = build_formula_idx(pforms, cache_dir)
    f_order, pid_fstart, pid_fend = fidx["f_order"], fidx["pid_fstart"], fidx["pid_fend"]
    build_streaming_train_cache(scratch / "comp_data/train.parquet", k2p, cache_dir)

    off = np.load(cache_dir / "tr_off.npy")
    mz_arr = np.memmap(cache_dir / "tr_mz.f32", dtype=np.float32, mode="r")
    it_arr = np.memmap(cache_dir / "tr_it.f32", dtype=np.float32, mode="r")
    meta = np.load(cache_dir / "tr_meta.npz")
    pid = meta["pid"].astype(np.int64); adduct = meta["adduct_ix"].astype(np.int64)
    mode = meta["mode"].astype(np.int8); prec = meta["prec"].astype(np.float64)
    ce = meta["ce"].astype(np.float64); ce_n = meta["ce_n"].astype(np.int64)
    is_tims = meta["is_timstof"].astype(np.int8); in_tmz = meta["in_test_mz"].astype(np.int8); is_npex = meta["is_npex"].astype(np.int8)

    npk = pd.read_parquet(scratch / "public_datasets/np_knowledge/natural_products.parquet", columns=["ik14", "scorer_key"])
    npk_keys = set(npk["ik14"].dropna().astype(str).str[:14]) | set(npk["scorer_key"].dropna().astype(str).str[:14])
    p_innpk = pd.Series(pkeys).str[:14].isin(npk_keys).to_numpy()
    tr_pids = set(pid.tolist())
    del npk
    gc.collect()

    build_streaming_ext_cache(scratch, k2p, npk_keys, tr_pids, cache_dir)
    e_off = np.load(cache_dir / "ext_off.npy")
    e_mz = np.memmap(cache_dir / "ext_mz.f32", dtype=np.float32, mode="r")
    e_it = np.memmap(cache_dir / "ext_it.f32", dtype=np.float32, mode="r")
    em = np.load(cache_dir / "ext_meta.npz")
    e_pid = em["pid"].astype(np.int64); e_add = em["adduct_ix"].astype(np.int64)
    e_mode = em["mode"].astype(np.int8); e_prec = em["prec"].astype(np.float64); e_ce = em["ce"].astype(np.float64)

    valNP150_cases, hold500_cases, val150_pids, hold500_pids = build_val_benchmarks(
        scratch, k2p, pmass, tr_pids, p_innpk, e_pid, e_off, e_mz, e_it, e_add, e_mode, e_prec, e_ce
    )
    exclude_f0_pids = val150_pids | hold500_pids

    pfp_gpu = torch.from_numpy(np.ascontiguousarray(pfp)).to(dev)
    bit_shifts = torch.arange(7, -1, -1, dtype=torch.uint8, device=dev)

    # Pre-index train & ext groups (support both Fold-0 excluding valNP150+HOLDOUT500 and Full 100%)
    def build_samplers(excl_pids: set[int]):
        gkey = pid * 2 + (mode > 0).astype(np.int64)
        order = np.argsort(gkey, kind="mergesort"); ks = gkey[order]
        bounds = np.flatnonzero(np.diff(ks)) + 1
        gs = np.concatenate([[0], bounds]); ge = np.concatenate([bounds, [len(ks)]])
        rep = order[gs]
        keep_g = np.isin(pid[rep], list(excl_pids), invert=True) if excl_pids else np.ones(len(rep), dtype=bool)
        rep_np = keep_g & (p_innpk[pid[rep]] | (is_npex[rep] > 0))
        rep_tims = keep_g & (is_tims[rep] > 0) & (in_tmz[rep] > 0) & (~rep_np)
        rep_gen = keep_g & (~rep_np) & (~rep_tims)
        g_np = np.where(rep_np)[0]; g_tims = np.where(rep_tims)[0]; g_gen = np.where(rep_gen)[0]
        np_w = np.where(is_npex[rep[g_np]] > 0, 3.0, np.where(in_tmz[rep[g_np]] > 0, 1.8, 1.0))
        g_np_p = np_w / np_w.sum()

        ek = e_pid * 2 + (e_mode > 0).astype(np.int64)
        eo = np.argsort(ek, kind="mergesort"); eks = ek[eo]
        eb = np.flatnonzero(np.diff(eks)) + 1
        e_gs = np.concatenate([[0], eb]); e_ge = np.concatenate([eb, [len(eks)]])
        e_rep = eo[e_gs]
        keep_e = np.isin(e_pid[e_rep], list(excl_pids), invert=True) if excl_pids else np.ones(len(e_rep), dtype=bool)
        e_valid = np.where(keep_e)[0]
        w_e = np.where(np.isin(e_pid[e_rep[e_valid]], list(tr_pids), invert=True), 2.5, 1.0)
        e_grp_p = w_e / w_e.sum()
        key2g = dict(zip(ks[gs].tolist(), range(len(gs))))
        log(f"[SAMPLER excl={len(excl_pids)}] g_np={len(g_np):,} g_tims={len(g_tims):,} g_gen={len(g_gen):,} e_valid={len(e_valid):,}")
        return dict(order=order, gs=gs, ge=ge, key2g=key2g, g_np=g_np, g_np_p=g_np_p, g_tims=g_tims, g_gen=g_gen,
                    eo=eo, e_gs=e_gs, e_ge=e_ge, e_valid=e_valid, e_grp_p=e_grp_p)

    def sample_fp_item_tr(rng, S, i: int, merge_p: float = 0.50):
        g = S["key2g"][int(pid[i]) * 2 + (1 if mode[i] > 0 else 0)]
        members = S["order"][S["gs"][g]:S["ge"][g]]
        idxs = [i]
        if merge_p > 0.0 and len(members) > 1 and rng.random() < merge_p:
            n = int(rng.integers(2, min(4, len(members)) + 1))
            pick = rng.choice(members, size=n, replace=False)
            if i not in pick:
                pick[0] = i
            idxs = pick.tolist()
        if len(idxs) == 1:
            s0, s1 = int(off[i]), int(off[i + 1])
            mz = np.array(mz_arr[s0:s1], np.float64); it = np.array(it_arr[s0:s1], np.float64)
            cev = float(ce[i]); cek = 1.0 if np.isfinite(cev) else 0.0; nm_v = max(1, int(ce_n[i]))
        else:
            pairs = [(np.array(mz_arr[int(off[j]):int(off[j + 1])], np.float64),
                      np.array(it_arr[int(off[j]):int(off[j + 1])], np.float64)) for j in idxs]
            mz, it = _merge_peaks(pairs)
            ces = ce[idxs]; ces = ces[np.isfinite(ces)]
            cev = float(ces.mean()) if len(ces) else float("nan"); cek = 1.0 if len(ces) else 0.0
            nm_v = int(sum(max(1, int(ce_n[j])) for j in idxs))
        pr = float(prec[i])
        if len(mz) > 4:
            keep = rng.random(len(mz)) > rng.uniform(0.0, 0.25)
            if int(keep.sum()) >= 3:
                mz, it = mz[keep], it[keep]
        it = it * np.exp(rng.normal(0.0, 0.25, size=len(it)))
        mz = mz * (1.0 + rng.normal(0.0, 3e-6, size=len(mz)))
        if cek > 0.5 and rng.random() < 0.10:
            cek = 0.0
        pm, pi = _fpnet_prep_peaks(mz, it, pr)
        return dict(mz=pm, it=pi, prec=pr, adduct_ix=int(adduct[i]), ce=0.0 if not np.isfinite(cev) else cev,
                    ce_known=cek, n_merged=min(nm_v, 8), mode=float(mode[i]))

    def sample_fp_item_ext(rng, S, g: int):
        members = S["eo"][S["e_gs"][g]:S["e_ge"][g]]
        i = int(members[int(rng.integers(0, len(members)))])
        idxs = [i]
        if len(members) > 1 and rng.random() < 0.45:
            n = int(rng.integers(2, min(4, len(members)) + 1))
            pick = rng.choice(members, size=n, replace=False)
            if i not in pick:
                pick[0] = i
            idxs = pick.tolist()
        if len(idxs) == 1:
            s0, s1 = int(e_off[i]), int(e_off[i + 1])
            mz = np.array(e_mz[s0:s1], np.float64); it = np.array(e_it[s0:s1], np.float64)
            cev = float(e_ce[i]); cek = 1.0 if np.isfinite(cev) else 0.0; nm_v = 1
        else:
            pairs = [(np.array(e_mz[int(e_off[j]):int(e_off[j + 1])], np.float64),
                      np.array(e_it[int(e_off[j]):int(e_off[j + 1])], np.float64)) for j in idxs]
            mz, it = _merge_peaks(pairs)
            ces = e_ce[idxs]; ces = ces[np.isfinite(ces)]
            cev = float(ces.mean()) if len(ces) else float("nan"); cek = 1.0 if len(ces) else 0.0
            nm_v = len(idxs)
        pr = float(e_prec[i])
        if len(mz) > 4:
            keep = rng.random(len(mz)) > rng.uniform(0.0, 0.25)
            if int(keep.sum()) >= 3:
                mz, it = mz[keep], it[keep]
        it = it * np.exp(rng.normal(0.0, 0.25, size=len(it)))
        mz = mz * (1.0 + rng.normal(0.0, 3e-6, size=len(mz)))
        if cek > 0.5 and rng.random() < 0.10:
            cek = 0.0
        pm, pi = _fpnet_prep_peaks(mz, it, pr)
        return dict(mz=pm, it=pi, prec=pr, adduct_ix=int(e_add[i]), ce=0.0 if not np.isfinite(cev) else cev,
                    ce_known=cek, n_merged=min(nm_v, 8), mode=float(e_mode[i])), int(e_pid[i])

    def sample_negs(rng, pos: np.ndarray, K: int, sf_frac: float) -> np.ndarray:
        bs = len(pos)
        K_sf = max(1, int(round(K * sf_frac)))
        m = pmass[pos]; tol = m * 15.0 * 1e-6
        lo = np.searchsorted(pmass, m - tol, "left"); hi = np.searchsorted(pmass, m + tol, "right")
        negs = np.empty((bs, K), dtype=np.int64)
        for r in range(bs):
            p = int(pos[r]); fs, fe = int(pid_fstart[p]), int(pid_fend[p]); a, b = int(lo[r]), int(hi[r])
            cl = []
            if (fe - fs) >= 2:
                csf = f_order[rng.integers(fs, fe, K_sf)].astype(np.int64)
                csf = np.where(csf == p, f_order[fs if f_order[fs] != p else min(fe - 1, fs + 1)], csf)
                cl.append(csf)
            rem = K - sum(len(x) for x in cl)
            if (b - a) >= 2:
                cmw = rng.integers(a, b, rem)
                cmw = np.where(cmw == p, a if a != p else min(b - 1, a + 1), cmw)
            else:
                cmw = rng.integers(0, n_pool, rem)
            cl.append(cmw)
            negs[r] = np.concatenate(cl)[:K]
        return negs

    def train_one(ck_path: Path, S: dict, seed: int, sf_frac: float, steps: int, tag: str):
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        nbits = int(ck["nbits"])
        m_fp = FPNet10k(nbits, d=int(ck["d"]), layers=int(ck["layers"]), heads=int(ck.get("heads", 8))).to(dev)
        m_fp.load_state_dict(ck["model"])
        base_sd = {k: v.detach().cpu().float().clone() for k, v in m_fp.state_dict().items()}
        ema_sd = {k: v.clone() for k, v in base_sd.items()}
        rng = np.random.default_rng(seed); torch.manual_seed(seed)

        bs, K, ga = args.bs, args.K, max(1, args.grad_accum)
        warm = min(150, steps // 5); ema_decay = 0.992
        scale_c = math.sqrt(nbits)
        tgt_c = torch.zeros(bs, dtype=torch.long, device=dev)
        fp_bb, fp_hd = [], []
        for n, p in m_fp.named_parameters():
            (fp_hd if n.startswith(("head.", "elem_head.")) else fp_bb).append(p)
        opt = torch.optim.AdamW([
            {"params": fp_bb, "lr": 3.0e-5, "weight_decay": 0.01},
            {"params": fp_hd, "lr": 1.2e-4, "weight_decay": 0.05},
        ])
        scaler = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and amp_dt == torch.float16))
        t_tr = time.time()
        for step in range(1, steps + 1):
            m_fp.train()
            lr_mult = (step / warm) if step <= warm else 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, steps - warm)))
            opt.param_groups[0]["lr"] = 3.0e-5 * lr_mult
            opt.param_groups[1]["lr"] = 1.2e-4 * lr_mult
            opt.zero_grad(set_to_none=True)
            loss_acc, lb_acc, lc_acc, zsd_acc = 0.0, 0.0, 0.0, 0.0
            valid_micro = 0
            for _mi in range(ga):
                n_np = int(round(bs * 0.42)); n_ex = int(round(bs * 0.28)); n_ti = int(round(bs * 0.15)); n_ge = bs - n_np - n_ex - n_ti
                gs_tr = np.concatenate([
                    rng.choice(S["g_np"], size=n_np, replace=False, p=S["g_np_p"]),
                    rng.choice(S["g_tims"], size=n_ti, replace=False),
                    rng.choice(S["g_gen"], size=n_ge, replace=False),
                ])
                ids_tr = np.array([S["order"][int(rng.integers(S["gs"][g], S["ge"][g]))] for g in gs_tr], dtype=np.int64)
                items = [sample_fp_item_tr(rng, S, int(i), 0.50) for i in ids_tr]
                pos_list = pid[ids_tr].tolist()
                for g in rng.choice(S["e_valid"], size=n_ex, replace=False, p=S["e_grp_p"]):
                    it_d, pid_e = sample_fp_item_ext(rng, S, int(g))
                    items.append(it_d); pos_list.append(pid_e)
                pos = np.asarray(pos_list, dtype=np.int64)
                negs = sample_negs(rng, pos, K=K, sf_frac=sf_frac)
                cand_t = torch.from_numpy(np.concatenate([pos[:, None], negs], axis=1)).to(dev, non_blocking=True)
                packed = pfp_gpu[cand_t]
                FPc = ((packed.unsqueeze(-1) >> bit_shifts) & 1).reshape(bs, K + 1, -1)[:, :, :nbits].to(amp_dt)
                del packed
                y_fp = FPc[:, 0, :].float()
                y_el = torch.from_numpy(pelem[pos]).to(dev, non_blocking=True)
                cargs = _collate_fpnet(items, dev)
                with torch.amp.autocast("cuda", dtype=amp_dt):
                    z, el = m_fp(*cargs)
                z = z.float(); el = el.float()
                lb = F.binary_cross_entropy_with_logits(z, y_fp)
                # EXACT NATIVE RAW-z CONTRASTIVE LOSS (NO z_n scale collapse!)
                raw_fp = torch.bmm(FPc, z.to(amp_dt).unsqueeze(-1)).squeeze(-1).float()
                del FPc
                sc_c = (raw_fp - raw_fp.mean(1, keepdim=True)) / scale_c
                lc = F.cross_entropy(sc_c, tgt_c)
                le = F.mse_loss(el, y_el.float())
                loss = (lb + 1.00 * lc + 0.10 * le) / float(ga)
                if not torch.isfinite(loss):
                    continue
                scaler.scale(loss).backward()
                loss_acc += float(loss.item()) * ga
                lb_acc += float(lb.item())
                lc_acc += float(lc.item())
                zsd_acc += float(z.detach().std().item())
                valid_micro += 1
            if valid_micro == 0:
                continue
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m_fp.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            with torch.no_grad():
                csd = m_fp.state_dict()
                for k in ema_sd:
                    if csd[k].is_floating_point():
                        ema_sd[k].mul_(ema_decay).add_(csd[k].detach().cpu().float(), alpha=1.0 - ema_decay)
            if step % 100 == 0 or step == steps:
                log(f"  [{tag}] step {step:4d}/{steps} | loss={loss_acc/valid_micro:.4f} lb={lb_acc/valid_micro:.4f} lc={lc_acc/valid_micro:.4f} z_sd={zsd_acc/valid_micro:.2f} | {time.time()-t_tr:.0f}s")
        return m_fp, ck, base_sd, ema_sd

    v4g = scratch / "public_datasets/v4g_assets"
    full1_p = v4g / "casmi26-fpnet-full1/fpnet_full1.pt"
    fp0_p = v4g / "casmi26-v3-models/fpnet_0.pt"
    fp1_p = v4g / "casmi26-v3-models/fpnet_1.pt"

    # ── STEP 1: STRICT ZERO-LEAKAGE FOLD-0 GATE ON fpnet_0.pt (strictly unseen on BOTH valNP150 & HOLDOUT-500!) ──
    best_alpha = float(args.alpha)
    report = {"steps": args.steps, "bs": args.bs, "grad_accum": args.grad_accum, "K": args.K, "optA_spotless": True}
    if not args.skip_gate:
        S_f0 = build_samplers(exclude_f0_pids)
        ck0 = torch.load(fp0_p, map_location="cpu", weights_only=False)
        nbits = int(ck0["nbits"])
        m_eval = FPNet10k(nbits, d=int(ck0["d"]), layers=int(ck0["layers"]), heads=int(ck0.get("heads", 8))).to(dev)
        m_eval.load_state_dict(ck0["model"])
        b_v = eval_fpnet(m_eval, valNP150_cases, pfp_gpu, bit_shifts, nbits, dev)
        b_h = eval_fpnet(m_eval, hold500_cases, pfp_gpu, bit_shifts, nbits, dev)
        log(f"[BASE fpnet_0] valNP150: MRR={b_v['mrr']:.4f} CAS={b_v['casmi']:.4f} H1={b_v['h1']:.3f} z_sd={b_v['z_sd']:.2f} gap_sd={b_v['gap_sd']:.2f}")
        log(f"[BASE fpnet_0] HOLD500 : MRR={b_h['mrr']:.4f} CAS={b_h['casmi']:.4f} H1={b_h['h1']:.3f} NP_MRR={b_h['np_mrr']:.4f} z_sd={b_h['z_sd']:.2f} gap_sd={b_h['gap_sd']:.2f}")
        del m_eval; torch.cuda.empty_cache()

        m_f0, ck_f0, base_sd, ema_sd = train_one(fp0_p, S_f0, seed=101, sf_frac=0.30, steps=args.steps, tag="fpnet_0_f0")
        sweep = []
        best_score = -1e9
        best_a = 0.0
        for a in (0.0, 0.35, 0.60, 0.80, 1.00):
            sd_a = {k: ((1.0 - a) * base_sd[k] + a * ema_sd[k]) if base_sd[k].is_floating_point() else base_sd[k] for k in base_sd}
            m_f0.load_state_dict(sd_a)
            rv = eval_fpnet(m_f0, valNP150_cases, pfp_gpu, bit_shifts, nbits, dev)
            rh = eval_fpnet(m_f0, hold500_cases, pfp_gpu, bit_shifts, nbits, dev)
            dv = rv["mrr"] - b_v["mrr"]
            dh = rh["mrr"] - b_h["mrr"]
            sd_rat_v = rv["gap_sd"] / max(b_v["gap_sd"], 1e-6)
            sd_rat_h = rh["gap_sd"] / max(b_h["gap_sd"], 1e-6)
            log(f"  [WiSE a={a:.2f}] valNP150 MRR={rv['mrr']:.4f} ({dv:+.4f}) CAS={rv['casmi']:.4f} H1={rv['h1']:.3f} sd={sd_rat_v:.3f}x | HOLD500 MRR={rh['mrr']:.4f} ({dh:+.4f}) NP={rh['np_mrr']:.4f} sd={sd_rat_h:.3f}x")
            sweep.append(dict(alpha=a, valNP150=rv, hold500=rh, sd_rat_v=sd_rat_v, sd_rat_h=sd_rat_h))
            if a > 0.0 and dv > 0.0 and dh > 0.0:
                combo = 0.55 * dv + 0.45 * dh
                if combo > best_score:
                    best_score = combo
                    best_a = a
        report["gate_base_valNP150"] = b_v
        report["gate_base_hold500"] = b_h
        report["gate_sweep"] = sweep
        report["best_alpha"] = best_a
        (out_dir / "fpnet_optA_v2_report.json").write_text(json.dumps(report, indent=2))
        if best_a <= 0.0:
            log("!!! ZERO-LEAKAGE GATE FAILED (did not beat base on BOTH valNP150 & HOLDOUT-500) — STOPPING !!!")
            raise SystemExit(2)
        best_alpha = best_a
        log(f"\n=== DUAL ZERO-LEAKAGE GATE PASSED!! best_alpha={best_alpha:.2f} (score=+{best_score:.4f}) ===")
        del m_f0, base_sd, ema_sd, S_f0; gc.collect(); torch.cuda.empty_cache()

    # ── STEP 2: 100%-DATA PRODUCTION MODELS (full1, fpnet_0, fpnet_1) WITH EXACT gap_sd PARITY & fp16 ROUND-TRIP CHECK ──
    S_full = build_samplers(set())
    specs = [
        (full1_p, "fpnet_full1_optA_v2.pt", 77, 0.35),
        (fp0_p,   "fpnet_0_optA_v2.pt",     101, 0.30),
        (fp1_p,   "fpnet_1_optA_v2.pt",     202, 0.40),
    ]
    prod_info = {}
    for ck_p, out_name, seed, sf_frac in specs:
        out_p = out_dir / out_name
        if out_p.exists():
            ck_ex = torch.load(out_p, map_location="cpu", weights_only=False)
            if ck_ex.get("inv_fp32_verified", False):
                log(f"Skipping verified existing {out_name}")
                continue
        m_p, ck_p_d, base_sd, ema_sd = train_one(ck_p, S_full, seed=seed, sf_frac=sf_frac, steps=args.steps, tag=out_name)
        nbits = int(ck_p_d["nbits"])
        # Measure exact base gap_sd vs WiSE gap_sd on HOLDOUT-500 & valNP150 to ensure exact 1.000x Engine-1 / PubChem scale parity!
        m_p.load_state_dict(base_sd)
        b_h = eval_fpnet(m_p, hold500_cases, pfp_gpu, bit_shifts, nbits, dev)
        b_v = eval_fpnet(m_p, valNP150_cases, pfp_gpu, bit_shifts, nbits, dev)

        win_sd_f32 = {
            k: (((1.0 - best_alpha) * base_sd[k] + best_alpha * ema_sd[k]) if base_sd[k].is_floating_point() else base_sd[k])
            for k in base_sd
        }
        m_p.load_state_dict(win_sd_f32)
        w_h = eval_fpnet(m_p, hold500_cases, pfp_gpu, bit_shifts, nbits, dev)
        w_v = eval_fpnet(m_p, valNP150_cases, pfp_gpu, bit_shifts, nbits, dev)
        # Geomean pure-scale calibration (shift = 0.0!) if gap_sd drifted > 3%
        rat_h = b_h["gap_sd"] / max(w_h["gap_sd"], 1e-6)
        rat_v = b_v["gap_sd"] / max(w_v["gap_sd"], 1e-6)
        cal_scale = math.sqrt(rat_h * rat_v)
        if abs(cal_scale - 1.0) > 0.03:
            win_sd_f32 = scale_final_head_only(win_sd_f32, cal_scale)
            log(f"  [{out_name}] Applied pure-scale head calibration x{cal_scale:.4f} (shift=0.0) for exact Engine-1 gap_sd parity")
        else:
            cal_scale = 1.0

        # Save 2D weight matrices in fp16 (~99.5 MB) while keeping ALL 1D norms/biases & Fourier *.inv buffers in exact float32!
        # (Casting *.inv=628.3185 to fp16 -> 628.5 destroys high-res 0.01 Da Fourier phase by 50+ rad!)
        win_sd_f16 = {
            k: (v.half() if (v.is_floating_point() and v.ndim >= 2 and not k.endswith(".inv")) else (v.float() if v.is_floating_point() else v))
            for k, v in win_sd_f32.items()
        }
        assert sum(int((~torch.isfinite(v.float())).sum().item()) for v in win_sd_f16.values() if torch.is_tensor(v)) == 0
        torch.save(
            dict(nbits=nbits, d=int(ck_p_d["d"]), layers=int(ck_p_d["layers"]), heads=int(ck_p_d.get("heads", 8)),
                 alpha=best_alpha, cal_scale=cal_scale, step=args.steps, seed=seed, sf_frac=sf_frac,
                 base=ck_p.name, optA_spotless=True, inv_fp32_verified=True, model=win_sd_f16),
            out_p,
        )
        # Reload exact file & verify zero degradation from fp16!
        ck_rt = torch.load(out_p, map_location="cpu", weights_only=False)
        m_p.load_state_dict(ck_rt["model"])
        rt_h = eval_fpnet(m_p, hold500_cases, pfp_gpu, bit_shifts, nbits, dev)
        rt_v = eval_fpnet(m_p, valNP150_cases, pfp_gpu, bit_shifts, nbits, dev)
        assert abs(rt_h["mrr"] - w_h["mrr"]) < 0.002, f"fp16 round-trip drift: {rt_h['mrr']} vs {w_h['mrr']}"
        log(f"  SAVED & VERIFIED {out_p} ({out_p.stat().st_size/1e6:.1f} MB) | HOLD500 gap_sd={rt_h['gap_sd']:.2f} (base {b_h['gap_sd']:.2f}) | valNP150 gap_sd={rt_v['gap_sd']:.2f} (base {b_v['gap_sd']:.2f})")
        prod_info[out_name] = dict(bytes=out_p.stat().st_size, cal_scale=cal_scale, rt_gap_sd_h=rt_h["gap_sd"], base_gap_sd_h=b_h["gap_sd"], rt_gap_sd_v=rt_v["gap_sd"], base_gap_sd_v=b_v["gap_sd"])
        del m_p, base_sd, ema_sd, win_sd_f32, win_sd_f16; gc.collect(); torch.cuda.empty_cache()

    report["prod"] = prod_info
    report["wall_min"] = round((time.time() - t0) / 60.0, 2)
    (out_dir / "fpnet_optA_v2_report.json").write_text(json.dumps(report, indent=2))
    log(f"\n=== ALL 3 FPNet-OptA-v2 MODELS COMPLETE & VERIFIED in {report['wall_min']:.1f} min! ===")


if __name__ == "__main__":
    main()
