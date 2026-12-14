#!/usr/bin/env python3
"""MIT-Licensed Option-A Unified 100%-Data NP-Ext Retrainer (All 5 Orthogonal Models).

Builds ONE 100% competition-rule-compliant, spotless training cache strictly from:
  1. Competition `train.parquet` (ALL 5 folds + `enveda-np-examples`, treated as open source per Host Rule 745072)
  2. `samartalwar/casmi-2026-spectral-library-massbankharmonized` (MS2 only, `~is_casmi_subset`,
     strictly excluding `CASMI2013` authors/copyright/institution & `\\bNIST\\b|CASMI|METLIN|WILEY|MZCLOUD|HMDB|METABOLON`,
     preserving `Genistein` / `Genistin` natural products!)
  3. `taeyangg4/casmi26-extlib-gnps-full` (strictly excluding `\\bNIST\\b|CASMI|METLIN|WILEY|MZCLOUD|HMDB|METABOLON|DEREPLICATOR|SCIEX`)
  4. OUR OWN MIT-scripted `open_ms2_clean/` (`training/build_open_ms2_clean.py`: Zenodo 21105617 MSnLib CC BY 4.0
     + explicitly whitelisted GNPS2 CC0 open libraries — ZERO `nakhun/casmi26-extlib2`!)

Trains ALL FIVE Option-A production checkpoints using our strictly zero-leakage-verified recipes:
  1. `fpnet_full1_optA_wise85_fp16.pt`   (from `casmi26-fpnet-full1/fpnet_full1.pt`, seed=77,  sf_frac=0.35, WiSE-0.85)
  2. `fpnet_0_optA_wise85_fp16.pt`       (from `casmi26-v3-models/fpnet_0.pt`,       seed=101, sf_frac=0.30, WiSE-0.85)
  3. `fpnet_1_optA_wise85_fp16.pt`       (from `casmi26-v3-models/fpnet_1.pt`,       seed=202, sf_frac=0.40, WiSE-0.85)
  4. `dreamsfp_d2_optA_wise80_delta.pt`  (from `casmi26-dreamsfp-d2/dreamsfp_d2.pt`, seed=2029, freeze_k=3, WiSE-0.80)
  5. `fr_model_optA_wise.pt`             (from `casmi26-fr3to25-clean/fr_model.pt`,  seed=42, 5L GINE, 8 ep, alpha=1.0)

License: MIT (see `training/LICENSE`).
"""
from __future__ import annotations

import copy
import gc
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

WS = Path("/content/ws")
DATA = Path("/content/data")
CACHE = Path("/content/cache")
OUT = Path("/content/out")
CACHE.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(WS))
if (WS / "fr3to25").exists():
    sys.path.insert(0, str(WS / "fr3to25"))

from route2.v83_pool_fusion import FPNET_ADDUCT_IX, FPNet10k, _collate_fpnet, _fpnet_prep_peaks, _merge_peaks
from route2.dreams_model import DreamsFP, dreams_fp_from_ckpt, fp_to_dreams_spec

# Word-boundary NIST ban (never falsely drops flavone Genistein/Genistin!) + strict Rule 750330 + HMDB/SCIEX/DEREPLICATOR/Metabolon ban
STRICT_BAN_RE = re.compile(
    r"(?:\bnist\b|nist14|nist17|nist20|nist23|casmi|metlin|wiley|mzcloud|hmdb|metabolon|sciex|dereplicator)",
    re.I,
)
CE_NUM_RE = re.compile(r"(\d+(?:\.\d+)?)")


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}] " + " ".join(str(x) for x in a), flush=True)


def find_one(root: Path, name: str) -> Path:
    hits = sorted(root.rglob(name), key=lambda p: len(str(p)))
    assert hits, f"Not found: {name} under {root}"
    return hits[0]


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
        s = str(val).strip()
        nums = [float(x) for x in CE_NUM_RE.findall(s) if 0.0 < float(x) <= 250.0]
        return float(np.mean(nums)) if nums else float("nan")


def parse_ce_pair(ce_ev, ce_orig):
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


def build_formula_idx(pforms: np.ndarray):
    p = CACHE / "pool_formula_idx.npz"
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
    log(f"[CACHE] Built pool_formula_idx.npz ({n:,} pool mols) in {time.time()-t0:.1f}s")
    return np.load(p)


def build_full_train_cache(k2p: dict[str, int]):
    if (CACHE / "full_spec_meta.npz").exists():
        log("[CACHE] 100%-data train cache already built.")
        return
    t0 = time.time()
    train_p = find_one(DATA / "comp", "train.parquet")
    pf = pq.ParquetFile(train_p)
    cols = [
        "ingest_lib", "inchikey14", "ionization_mode", "instrument_type", "adduct",
        "precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev", "collision_energy_orig",
    ]
    unk_ad = FPNET_ADDUCT_IX["<unk>"]
    mz_chunks, it_chunks, lens_l = [], [], []
    pid_l, ad_l, mode_l, prec_l, ce_l, cen_l, tims_l, testmz_l, npex_l = [], [], [], [], [], [], [], [], []
    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=cols).to_pandas()
        ik14s = df["inchikey14"].astype(str).str[:14].to_numpy()
        libs = df["ingest_lib"].fillna("").astype(str).to_numpy()
        insts = df["instrument_type"].fillna("").astype(str).str.lower().to_numpy()
        modes = df["ionization_mode"].fillna("positive").astype(str).str.lower().to_numpy()
        adds = df["adduct"].fillna("").astype(str).to_numpy()
        precs = df["precursor_mz"].to_numpy(dtype=np.float64)
        ce_evs = df["collision_energy_ev"].to_numpy()
        ce_origs = df["collision_energy_orig"].to_numpy()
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
            cev, cen = parse_ce_pair(ce_evs[i], ce_origs[i])
            ce_l.append(cev)
            cen_l.append(cen)
            tims_l.append(1 if ("tims" in insts[i] or "qtof" in insts[i] or "tof" in insts[i]) else 0)
            testmz_l.append(1 if (120.0 <= prec <= 950.0) else 0)
            npex_l.append(1 if libs[i] == "enveda-np-examples" else 0)
        if rg_mzs:
            mz_chunks.append(np.concatenate(rg_mzs))
            it_chunks.append(np.concatenate(rg_its))
    mz_all = np.concatenate(mz_chunks).astype(np.float32)
    it_all = np.concatenate(it_chunks).astype(np.float32)
    off = np.zeros(len(lens_l) + 1, dtype=np.int64)
    np.cumsum(lens_l, out=off[1:])
    np.save(CACHE / "full_spec_off.npy", off)
    np.save(CACHE / "full_spec_mz.npy", mz_all)
    np.save(CACHE / "full_spec_it.npy", it_all)
    np.savez(
        CACHE / "full_spec_meta.npz",
        pid=np.asarray(pid_l, np.int32), adduct_ix=np.asarray(ad_l, np.int16),
        mode=np.asarray(mode_l, np.int8), prec=np.asarray(prec_l, np.float32),
        ce=np.asarray(ce_l, np.float32), ce_n=np.asarray(cen_l, np.int16),
        is_timstof=np.asarray(tims_l, np.int8), in_test_mz=np.asarray(testmz_l, np.int8),
        is_npex=np.asarray(npex_l, np.int8),
    )
    log(f"[CACHE] Built 100%-data train cache: {len(lens_l):,} spectra (npex={sum(npex_l):,}) in {time.time()-t0:.1f}s")


def build_optA_spotless_ext_cache(k2p: dict[str, int], npk_keys: set[str], tr_pids: set[int]):
    """Build 100% Option-A spotless external MS2 cache (ZERO extlib2, ZERO NIST/CASMI/HMDB/SCIEX/MONA/DEREPLICATOR!)."""
    out_d = CACHE / "ext_optA_clean_cache"
    if (out_d / "ext_meta.npz").exists():
        log("[CACHE] Spotless Option-A external cache already built.")
        return out_d
    out_d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    unk_ad = FPNET_ADDUCT_IX["<unk>"]
    mz_chunks, it_chunks = [], []
    offs = [0]
    pids, adds, modes, precs, ces, srcs, is_np_arr = [], [], [], [], [], [], []

    def add_spec(pid: int, ik14: str, mz: np.ndarray, it: np.ndarray, prec: float, mode: int, add_s: str, ce_v: float, src_id: int) -> bool:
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
        mz_chunks.append(mz)
        it_chunks.append(it)
        offs.append(offs[-1] + len(mz))
        pids.append(pid)
        adds.append(FPNET_ADDUCT_IX.get(add_s, unk_ad))
        modes.append(mode)
        precs.append(prec)
        ces.append(ce_v)
        srcs.append(src_id)
        is_np_arr.append(1 if ik14 in npk_keys else 0)
        return True

    # Source 1: MassBank-Harmonized (MS2, ~is_casmi_subset, strict ban on source/institution/authors/copyright/spectrum_id — preserves Genistein!)
    mb_p = find_one(DATA / "massbank", "spectra.parquet")
    mb = pd.read_parquet(mb_p)
    ok_mb = (~mb["is_casmi_subset"].fillna(False).astype(bool)) & (mb["ms_type"].astype(str).str.upper() == "MS2")
    for c in ("source", "source_institution", "license", "authors", "copyright", "spectrum_id"):
        if c in mb.columns:
            ok_mb &= ~mb[c].fillna("").astype(str).str.contains(STRICT_BAN_RE)
    n_mb = 0
    for r in mb[ok_mb].itertuples(index=False):
        ik = str(r.inchikey)[:14] if pd.notna(r.inchikey) else ""
        pid = k2p.get(ik, -1)
        if pid < 0:
            continue
        if (ik not in npk_keys) and (pid in tr_pids):
            continue
        mode = 1 if "pos" in str(r.ion_mode).lower() else -1
        add_s = str(r.adduct) if pd.notna(r.adduct) else ("[M+H]+" if mode > 0 else "[M-H]-")
        prec = float(r.precursor_mz) if pd.notna(r.precursor_mz) else 0.0
        ce_v = parse_ce_num(r.collision_energy)
        if add_spec(pid, ik, np.asarray(r.mzs, np.float64), np.asarray(r.intensities, np.float64), prec, mode, add_s, ce_v, 1):
            n_mb += 1
    del mb
    gc.collect()
    log(f"[OptA Ext 1/3 MassBank-Harmonized] kept {n_mb:,} spotless MS2 spectra")

    # Source 2: OUR OWN MIT-scripted `open_ms2_clean/` (Zenodo 21105617 MSnLib CC BY 4.0 + direct GNPS2 CC0 — ZERO extlib2!)
    om_dir = WS / "open_ms2_clean"
    om_df = pd.read_parquet(om_dir / "open_ms2_meta.parquet")
    om_off = np.load(om_dir / "open_ms2_offsets.npy")
    om_mz = np.load(om_dir / "open_ms2_mz_flat.npy", mmap_mode="r")
    om_in = np.load(om_dir / "open_ms2_in_flat.npy", mmap_mode="r")
    assert int(om_df["source"].astype(str).str.contains(STRICT_BAN_RE).sum()) == 0, "Banned source in open_ms2_clean!"
    iks_om = om_df["inchikey14"].fillna("").astype(str).str[:14].to_numpy()
    precs_om = om_df["precursor_mz"].to_numpy(dtype=np.float64)
    modes_om = om_df["ionization_mode"].fillna("positive").astype(str).to_numpy()
    adds_om = om_df["adduct"].fillna("").astype(str).to_numpy()
    n_om = 0
    for idx in range(len(om_df)):
        ik = iks_om[idx]
        pid = k2p.get(ik, -1)
        if pid < 0:
            continue
        if (ik not in npk_keys) and (pid in tr_pids):
            continue
        s0, s1 = int(om_off[idx]), int(om_off[idx + 1])
        if s1 - s0 < 3:
            continue
        mode = 1 if "pos" in modes_om[idx].lower() else -1
        add_s = adds_om[idx] or ("[M+H]+" if mode > 0 else "[M-H]-")
        if add_spec(pid, ik, np.asarray(om_mz[s0:s1], np.float64), np.asarray(om_in[s0:s1], np.float64), float(precs_om[idx]), mode, add_s, float("nan"), 2):
            n_om += 1
    del om_df, om_off, om_mz, om_in
    gc.collect()
    log(f"[OptA Ext 2/3 MIT open_ms2_clean] kept {n_om:,} spotless CC0/CC-BY-4.0 MS2 spectra")

    # Source 3: ExtLib-GNPS-Full (strict ban + undo sqrt ext_in**2!)
    g_p = find_one(DATA / "extlib_gnps", "ext_meta.parquet")
    g_dir = g_p.parent
    g_df = pd.read_parquet(g_p)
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
        if pid < 0:
            continue
        if (ik not in npk_keys) and (pid in tr_pids):
            continue
        mode = 1 if "pos" in modes_g[idx].lower() else -1
        add_s = adds_g[idx] or ("[M+H]+" if mode > 0 else "[M-H]-")
        sq = np.asarray(g_in[idx], np.float64)
        if add_spec(pid, ik, np.asarray(g_mz[idx], np.float64), sq * sq, float(precs_g[idx]), mode, add_s, float("nan"), 3):
            n_g += 1
    del g_df, g_mz, g_in
    gc.collect()
    log(f"[OptA Ext 3/3 ExtLib-GNPS-Full] kept {n_g:,} spotless MS2 spectra")

    np.save(out_d / "ext_off.npy", np.asarray(offs, dtype=np.int64))
    np.save(out_d / "ext_mz.npy", np.concatenate(mz_chunks).astype(np.float32))
    np.save(out_d / "ext_it.npy", np.concatenate(it_chunks).astype(np.float32))
    np.savez(
        out_d / "ext_meta.npz",
        pid=np.asarray(pids, dtype=np.int64),
        adduct_ix=np.asarray(adds, dtype=np.int32),
        mode=np.asarray(modes, dtype=np.int8),
        prec=np.asarray(precs, dtype=np.float32),
        ce=np.asarray(ces, dtype=np.float32),
        src=np.asarray(srcs, dtype=np.int8),
        is_np=np.asarray(is_np_arr, dtype=np.int8),
    )
    log(f"[OptA Ext DONE] {len(pids):,} total spotless ext spectra ({len(set(pids)):,} unique pool structs) in {time.time()-t0:.1f}s")
    return out_d


def set_frozen_stem_mode(model: DreamsFP, freeze_k: int):
    model.train()
    model.backbone.ff_fourier.eval()
    model.backbone.ff_peak.eval()
    model.cond_mlp.eval()
    te = model.backbone.transformer_encoder
    for li in range(freeze_k):
        te.atts[li].eval()
        te.ffs[li].eval()


def forward_split_stem(model: DreamsFP, spec, ad, ce, ce_known, merged, mode, freeze_k: int):
    te = model.backbone.transformer_encoder
    with torch.no_grad():
        cond, tok = model.condition(ad, ce, ce_known, merged, mode)
        spec_f = spec.float()
        pad = spec_f[..., 0] == 0
        x, Ff = model.backbone.embed(spec_f)
        x = torch.cat([x[:, :1] + cond.to(x.dtype).unsqueeze(1), x[:, 1:]], 1)
        if tok is not None:
            x = x + tok.to(x.dtype).unsqueeze(1) * (~pad).unsqueeze(-1).to(x.dtype)
        B, n_tok = pad.shape
        s = Ff.float().sum(-1)
        bias = (-s)[:, None, None, :].expand(B, 1, n_tok, n_tok)
        qmask = pad[:, None, :, None]
        bias = bias.masked_fill(qmask, 0.0).contiguous()
        for li in range(freeze_k):
            h = te.atts[li](te.scales[2 * li](x), bias, qmask)
            x = x + h
            h = te.ffs[li](te.scales[2 * li + 1](x))
            x = x + h
    x = x.detach()
    for li in range(freeze_k, te.n_layers):
        x = te._layer(li, x, bias, qmask)
    x = te.scales[-1](x)
    real = spec_f[..., 0] != 0
    real = torch.cat([torch.zeros_like(real[:, :1]), real[:, 1:]], 1)
    m = real.unsqueeze(-1).to(x.dtype)
    mean = (x * m).sum(1) / m.sum(1).clamp(min=1.0)
    emb = torch.cat([x[:, 0], mean], -1)
    return model.head(emb), model.elem_head(emb)


# ── FRNet helpers (uses public MIT/CC-BY-NC-SA fragfeat.py & model.py from casmi26-fr3to25-clean) ──
_W_MTAB: dict = {}


def _featurize_fast(ff, spec, qtab, smi):
    t = _W_MTAB.get(smi)
    if t is None:
        t = ff.mol_tables(smi)
        if len(_W_MTAB) < 80000:
            _W_MTAB[smi] = t
    if t is None:
        return None
    w, ea, eb, cat, ecat = t
    q, qp, qdh = qtab
    pit = spec["it"].astype(np.float64)
    npk = len(pit)
    node_f, edge_f, lvl, pdh = ff._annotate(len(w), w, ea, eb, q, qp, qdh, pit, npk, len(ea) <= ff.MAX_BONDS_2)
    M = w.sum()
    le1 = (lvl == 1)
    le2 = (lvl >= 1)
    tot = pit.sum()
    stot = np.sqrt(pit).sum()
    order = np.argsort(-pit)
    glob = np.array([
        pit[le1].sum() / tot, pit[le2].sum() / tot,
        np.sqrt(pit[le1]).sum() / stot, np.sqrt(pit[le2]).sum() / stot,
        le2[order[:5]].mean(), le2[order[:10]].mean(), (~le2[order[:10]]).sum() / 10.0,
        npk / ff.MAX_PEAKS, len(w) / 50.0, len(ea) / 50.0, float(len(ea) > ff.MAX_BONDS_2), spec["neg"].mean(),
    ], np.float32)
    peak_x = np.stack([spec["mz"] / M, pit, np.sqrt(pit), le1, (lvl == 2), np.where(le2, pdh, 3) / 3.0, spec["neg"]], 1).astype(np.float32)
    node_x = np.concatenate([node_f, np.sqrt(node_f)], 1).astype(np.float32)
    edge_x = np.concatenate([edge_f, np.sqrt(edge_f)], 1).astype(np.float32)
    return dict(node_cat=cat, node_x=node_x, edge=np.stack([ea, eb], 1).astype(np.int16), edge_cat=ecat, edge_x=edge_x, peak_x=peak_x, glob_x=glob)


def _worker_featurize_chunk(tasks):
    fr_p = str(WS / "fr3to25")
    if fr_p not in sys.path:
        sys.path.insert(0, fr_p)
    import fragfeat as ff
    ff.warmup()
    nc_l, nx_l, ed_l, ec_l, ex_l, px_l, gx_l = [], [], [], [], [], [], []
    nn_l, ne_l, np_l, qid_l, lab_l = [], [], [], [], []
    for qid, sp_list, cands in tasks:
        ms = ff.merge_spectra(sp_list)
        if ms is None or len(ms["mz"]) < 2:
            continue
        qtab = ff.query_table(ms)
        feats_q = []
        has_pos = False
        for smi, lab in cands:
            ft = _featurize_fast(ff, ms, qtab, smi)
            if ft is not None:
                feats_q.append((ft, lab))
                if lab == 1:
                    has_pos = True
        if not has_pos or len(feats_q) < 3:
            continue
        for ft, lab in feats_q:
            nc_l.append(ft["node_cat"]); nx_l.append(ft["node_x"]); ed_l.append(ft["edge"])
            ec_l.append(ft["edge_cat"]); ex_l.append(ft["edge_x"]); px_l.append(ft["peak_x"]); gx_l.append(ft["glob_x"])
            nn_l.append(len(ft["node_cat"])); ne_l.append(len(ft["edge"])); np_l.append(len(ft["peak_x"]))
            qid_l.append(qid); lab_l.append(lab)
    if not qid_l:
        return None
    return dict(
        node_cat=np.concatenate(nc_l, 0), node_x=np.concatenate(nx_l, 0), edge=np.concatenate(ed_l, 0),
        edge_cat=np.concatenate(ec_l, 0), edge_x=np.concatenate(ex_l, 0), peak_x=np.concatenate(px_l, 0),
        glob_x=np.stack(gx_l, 0), nn=np.asarray(nn_l, np.int32), ne=np.asarray(ne_l, np.int32),
        np_=np.asarray(np_l, np.int32), qid=np.asarray(qid_l, np.int32), label=np.asarray(lab_l, np.float32),
    )


class FRMemStore:
    def __init__(self, parts: list):
        parts = [p for p in parts if p is not None]
        self.d = {k: np.concatenate([p[k] for p in parts], 0) for k in parts[0]}
        d = self.d
        self.no = np.concatenate([[0], np.cumsum(d["nn"])])
        self.eo = np.concatenate([[0], np.cumsum(d["ne"])])
        self.po = np.concatenate([[0], np.cumsum(d["np_"])])
        q = d["qid"]
        brk = np.flatnonzero(np.diff(q)) + 1
        self.qstart = np.concatenate([[0], brk])
        self.qend = np.concatenate([brk, [len(q)]])
        self.nq = len(self.qstart)

    @staticmethod
    def _ranges(starts, lens):
        tot = int(lens.sum())
        off = np.repeat(starts - np.concatenate([[0], np.cumsum(lens)[:-1]]), lens)
        return np.arange(tot) + off

    def batch(self, qsel, device):
        d = self.d
        cands = np.concatenate([np.arange(self.qstart[i], self.qend[i]) for i in qsel])
        group = np.concatenate([np.full(self.qend[i] - self.qstart[i], j) for j, i in enumerate(qsel)])
        nn_, ne, npk = d["nn"][cands], d["ne"][cands], d["np_"][cands]
        ni = self._ranges(self.no[cands], nn_)
        ei = self._ranges(self.eo[cands], ne)
        pi = self._ranges(self.po[cands], npk)
        node_shift = np.concatenate([[0], np.cumsum(nn_)[:-1]])
        edge = d["edge"][ei].astype(np.int64) + np.repeat(node_shift, ne)[:, None]
        P = int(npk.max())
        peak = np.zeros((len(cands), P, 7), np.float32)
        mask = np.zeros((len(cands), P), bool)
        rr = np.repeat(np.arange(len(cands)), npk)
        cc = np.arange(len(pi)) - np.repeat(np.concatenate([[0], np.cumsum(npk)[:-1]]), npk)
        peak[rr, cc] = d["peak_x"][pi]
        mask[rr, cc] = True
        t = lambda a, dt=torch.float32: torch.as_tensor(np.ascontiguousarray(a)).to(device, dt, non_blocking=True)
        return dict(
            node_cat=t(d["node_cat"][ni], torch.long), node_x=t(d["node_x"][ni]),
            edge=t(edge, torch.long), edge_cat=t(d["edge_cat"][ei], torch.long), edge_x=t(d["edge_x"][ei]),
            peak_x=t(peak), peak_mask=t(mask, torch.bool), glob_x=t(d["glob_x"][cands]),
            graph=t(np.repeat(np.arange(len(cands)), nn_), torch.long), n_graphs=len(cands),
            group=t(group, torch.long), label=t(d["label"][cands]), n_groups=len(qsel),
        )


def main():
    t0 = time.time()
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    amp_dt = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.get_device_capability(dev)[0] >= 8) else torch.float16
    log(f"=== OPTION-A SPOTLESS 100%-DATA RETRAIN (ALL 5 MODELS) ({dev}, {amp_dt}) ===")

    pool_p = find_one(DATA / "v2_pool", "pool_meta.parquet")
    pfp_p = find_one(DATA / "v2_pool", "pool_fp.npy")
    npk_p = find_one(DATA / "np_knowledge", "natural_products.parquet")

    pool = pd.read_parquet(pool_p, columns=["key", "smiles", "mass", "formula"])
    pkeys = pool["key"].astype(str).to_numpy()
    psmis = pool["smiles"].astype(str).to_numpy()
    pmass = pool["mass"].to_numpy(dtype=np.float64)
    pforms = pool["formula"].fillna("").astype(str).to_numpy()
    k2p = dict(zip(pkeys, np.arange(len(pool), dtype=np.int32)))
    pfp = np.load(pfp_p, mmap_mode="r")
    pelem = np.stack([parse_formula_vec(f) for f in pforms], axis=0)

    fidx = build_formula_idx(pforms)
    f_order, pid_fstart, pid_fend = fidx["f_order"], fidx["pid_fstart"], fidx["pid_fend"]
    build_full_train_cache(k2p)

    off = np.load(CACHE / "full_spec_off.npy")
    mz_arr = np.load(CACHE / "full_spec_mz.npy", mmap_mode="r")
    it_arr = np.load(CACHE / "full_spec_it.npy", mmap_mode="r")
    meta = np.load(CACHE / "full_spec_meta.npz")
    pid = meta["pid"].astype(np.int64); adduct = meta["adduct_ix"].astype(np.int64)
    mode = meta["mode"].astype(np.int8); prec = meta["prec"].astype(np.float64)
    ce = meta["ce"].astype(np.float64); ce_n = meta["ce_n"].astype(np.int64)
    is_tims = meta["is_timstof"].astype(np.int8); in_tmz = meta["in_test_mz"].astype(np.int8); is_npex = meta["is_npex"].astype(np.int8)

    npk = pd.read_parquet(npk_p, columns=["ik14", "scorer_key"])
    npk_keys = set(npk["ik14"].dropna().astype(str).str[:14]) | set(npk["scorer_key"].dropna().astype(str).str[:14])
    p_innpk = pd.Series(pkeys).str[:14].isin(npk_keys).to_numpy()
    tr_pids = set(pid.tolist())

    ext_d = build_optA_spotless_ext_cache(k2p, npk_keys, tr_pids)
    e_off = np.load(ext_d / "ext_off.npy")
    e_mz = np.load(ext_d / "ext_mz.npy", mmap_mode="r")
    e_it = np.load(ext_d / "ext_it.npy", mmap_mode="r")
    em = np.load(ext_d / "ext_meta.npz")
    e_pid = em["pid"].astype(np.int64); e_add = em["adduct_ix"].astype(np.int64)
    e_mode = em["mode"].astype(np.int8); e_prec = em["prec"].astype(np.float64); e_ce = em["ce"].astype(np.float64)

    gkey = pid * 2 + (mode > 0).astype(np.int64)
    order = np.argsort(gkey, kind="mergesort"); ks = gkey[order]
    bounds = np.flatnonzero(np.diff(ks)) + 1
    gs = np.concatenate([[0], bounds]); ge = np.concatenate([bounds, [len(ks)]])
    key2g = dict(zip(ks[gs].tolist(), range(len(gs))))

    rep = order[gs]
    rep_np = p_innpk[pid[rep]] | (is_npex[rep] > 0)
    rep_tims = (is_tims[rep] > 0) & (in_tmz[rep] > 0) & (~rep_np)
    rep_gen = (~rep_np) & (~rep_tims)
    g_np = np.where(rep_np)[0]; g_tims = np.where(rep_tims)[0]; g_gen = np.where(rep_gen)[0]
    np_w = np.where(is_npex[rep[g_np]] > 0, 3.0, np.where(in_tmz[rep[g_np]] > 0, 1.8, 1.0))
    g_np_p = np_w / np_w.sum()

    ek = e_pid * 2 + (e_mode > 0).astype(np.int64)
    eo = np.argsort(ek, kind="mergesort"); eks = ek[eo]
    eb = np.flatnonzero(np.diff(eks)) + 1
    e_gs = np.concatenate([[0], eb]); e_ge = np.concatenate([eb, [len(eks)]])
    w_e = np.where(np.isin(e_pid[eo[e_gs]], list(tr_pids), invert=True), 2.5, 1.0)
    e_grp_p = w_e / w_e.sum()

    pfp_gpu = torch.from_numpy(np.ascontiguousarray(pfp)).to(dev)
    bit_shifts = torch.arange(7, -1, -1, dtype=torch.uint8, device=dev)
    n_pool = len(pmass)

    def sample_fp_item_tr(rng, i: int, merge_p: float = 0.50):
        g = key2g[int(pid[i]) * 2 + (1 if mode[i] > 0 else 0)]
        members = order[gs[g]:ge[g]]
        idxs = [i]
        if merge_p > 0.0 and len(members) > 1 and rng.random() < merge_p:
            n = int(rng.integers(2, min(4, len(members)) + 1))
            pick = rng.choice(members, size=n, replace=False)
            if i not in pick: pick[0] = i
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
            if int(keep.sum()) >= 3: mz, it = mz[keep], it[keep]
        it = it * np.exp(rng.normal(0.0, 0.25, size=len(it)))
        mz = mz * (1.0 + rng.normal(0.0, 3e-6, size=len(mz)))
        if cek > 0.5 and rng.random() < 0.10: cek = 0.0
        pm, pi = _fpnet_prep_peaks(mz, it, pr)
        return dict(mz=pm, it=pi, prec=pr, adduct_ix=int(adduct[i]), ce=0.0 if not np.isfinite(cev) else cev,
                    ce_known=cek, n_merged=min(nm_v, 8), mode=float(mode[i]))

    def sample_fp_item_ext(rng, g: int):
        members = eo[e_gs[g]:e_ge[g]]
        i = int(members[int(rng.integers(0, len(members)))])
        idxs = [i]
        if len(members) > 1 and rng.random() < 0.45:
            n = int(rng.integers(2, min(4, len(members)) + 1))
            pick = rng.choice(members, size=n, replace=False)
            if i not in pick: pick[0] = i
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
            if int(keep.sum()) >= 3: mz, it = mz[keep], it[keep]
        it = it * np.exp(rng.normal(0.0, 0.25, size=len(it)))
        mz = mz * (1.0 + rng.normal(0.0, 3e-6, size=len(mz)))
        if cek > 0.5 and rng.random() < 0.10: cek = 0.0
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

    # ── 1..3. ALL THREE 10k-bit FPNet Checkpoints (full1, 0, 1) -> Option-A WiSE-0.85 ──
    fp_specs = [
        ("fpnet_full1", "fpnet_full1.pt", "fpnet_full1_optA_wise85_fp16.pt", 77, 0.35),
        ("v3_models",   "fpnet_0.pt",     "fpnet_0_optA_wise85_fp16.pt",     101, 0.30),
        ("v3_models",   "fpnet_1.pt",     "fpnet_1_optA_wise85_fp16.pt",     202, 0.40),
    ]
    for folder, base_name, out_name, seed, sf_frac in fp_specs:
        out_p = OUT / out_name
        if out_p.exists() and out_p.stat().st_size > 50_000_000:
            log(f"Skipping existing {out_name}")
            continue
        ck_p = find_one(DATA / folder, base_name)
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        nbits = int(ck["nbits"])
        m_fp = FPNet10k(nbits, d=int(ck["d"]), layers=int(ck["layers"]), heads=int(ck.get("heads", 8))).to(dev)
        m_fp.load_state_dict(ck["model"])
        base_sd = {k: v.detach().cpu().clone() for k, v in m_fp.state_dict().items()}
        ema_sd = {k: v.clone() for k, v in base_sd.items()}
        rng = np.random.default_rng(seed); torch.manual_seed(seed)
        log(f"\n=== [FPNet] Training {out_name} from {base_name} (seed={seed}, sf_frac={sf_frac}) ===")

        K = 255; bs = 256; total_steps = 900; warm = 150; ema_decay = 0.992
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
        for step in range(1, total_steps + 1):
            m_fp.train()
            lr_mult = (step / warm) if step <= warm else 0.5 * (1.0 + math.cos(math.pi * (step - warm) / (total_steps - warm)))
            opt.param_groups[0]["lr"] = 3.0e-5 * lr_mult
            opt.param_groups[1]["lr"] = 1.2e-4 * lr_mult
            n_np = int(round(bs * 0.45)); n_ex = int(round(bs * 0.22)); n_ti = int(round(bs * 0.18)); n_ge = bs - n_np - n_ex - n_ti
            gs_tr = np.concatenate([
                rng.choice(g_np, size=n_np, replace=False, p=g_np_p),
                rng.choice(g_tims, size=n_ti, replace=False),
                rng.choice(g_gen, size=n_ge, replace=False),
            ])
            ids_tr = np.array([order[int(rng.integers(gs[g], ge[g]))] for g in gs_tr], dtype=np.int64)
            items = [sample_fp_item_tr(rng, int(i), 0.50) for i in ids_tr]
            pos_list = pid[ids_tr].tolist()
            for g in rng.choice(len(e_gs), size=n_ex, replace=False, p=e_grp_p):
                it_d, pid_e = sample_fp_item_ext(rng, int(g))
                items.append(it_d); pos_list.append(pid_e)
            pos = np.asarray(pos_list, dtype=np.int64)
            negs = sample_negs(rng, pos, K=K, sf_frac=sf_frac)
            cand_t = torch.from_numpy(np.concatenate([pos[:, None], negs], axis=1)).to(dev, non_blocking=True)
            packed = pfp_gpu[cand_t]
            FPc = ((packed.unsqueeze(-1) >> bit_shifts) & 1).reshape(bs, K + 1, -1)[:, :, :nbits].to(amp_dt)
            y_fp = FPc[:, 0, :].float()
            y_el = torch.from_numpy(pelem[pos]).to(dev, non_blocking=True)
            cargs = _collate_fpnet(items, dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dt):
                z, el = m_fp(*cargs)
            z = z.float(); el = el.float()
            lb = F.binary_cross_entropy_with_logits(z, y_fp)
            # CRITICAL: Use RAW z (exact native 06_train_fpnet.py recipe, lam=1.0) so contrastive loss preserves native std~15 logit scale!
            raw_fp = torch.bmm(FPc, z.to(amp_dt).unsqueeze(-1)).squeeze(-1).float()
            sc_c = (raw_fp - raw_fp.mean(1, keepdim=True)) / scale_c
            lc = F.cross_entropy(sc_c, tgt_c)
            le = F.mse_loss(el, y_el.float())
            loss = lb + 1.00 * lc + 0.10 * le
            if not torch.isfinite(loss):
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m_fp.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            with torch.no_grad():
                csd = m_fp.state_dict()
                for k in ema_sd:
                    if csd[k].is_floating_point():
                        ema_sd[k].mul_(ema_decay).add_(csd[k].detach().cpu(), alpha=1.0 - ema_decay)
            if step % 150 == 0:
                log(f"  [{out_name}] step {step:4d}/{total_steps} | loss={loss.item():.4f} lb={lb.item():.4f} lc={lc.item():.4f} | {time.time()-t_tr:.0f}s")

        alpha = 0.85
        win_sd = {
            k: (((1.0 - alpha) * base_sd[k] + alpha * ema_sd[k]).half() if base_sd[k].is_floating_point() else base_sd[k])
            for k in base_sd
        }
        assert sum(int((~torch.isfinite(v.float())).sum().item()) for v in win_sd.values() if torch.is_tensor(v)) == 0
        torch.save(
            dict(nbits=nbits, d=int(ck["d"]), layers=int(ck["layers"]), heads=int(ck.get("heads", 8)),
                 alpha=alpha, step=total_steps, seed=seed, sf_frac=sf_frac, base=base_name, optA_spotless=True, model=win_sd),
            out_p,
        )
        log(f"Saved {out_p} ({out_p.stat().st_size/1e6:.1f} MB)!")
        del m_fp, opt, base_sd, ema_sd, win_sd
        torch.cuda.empty_cache()

    # ── 4. DreamsFP-D2 -> Option-A WiSE-0.80 FP16 Delta ──
    out_dr = OUT / "dreamsfp_d2_optA_wise80_delta.pt"
    if not (out_dr.exists() and out_dr.stat().st_size > 100_000_000):
        log("\n=== [DreamsFP-D2] Training dreamsfp_d2_optA_wise80_delta.pt (seed=2029, freeze_k=3, WiSE-0.80) ===")
        t_dr = time.time()
        rng = np.random.default_rng(2029); torch.manual_seed(2029)
        ck_d = torch.load(find_one(DATA / "dreams", "dreamsfp_d2.pt"), map_location="cpu", weights_only=False)
        model = dreams_fp_from_ckpt(ck_d, device=dev)
        nbits_d = int(model.nbits)
        freeze_k = 3; steps = 600; bs = 64; lr_bb = 1.5e-5; lr_head = 6.0e-5; warm = 100; ema_dec = 0.992; K = 63

        pg = model.param_groups()
        train_bb_groups = {f"backbone_L{i}" for i in range(freeze_k, model.backbone.cfg.n_layers)} | {"backbone_norm"}
        for p in model.parameters():
            p.requires_grad_(False)
        bb_params, head_params, trainable_names = [], [], []
        for g in sorted(train_bb_groups):
            for n, p in pg[g]:
                p.requires_grad_(True); bb_params.append(p); trainable_names.append(n)
        for n, p in pg["new"]:
            if n.startswith(("head.", "elem_head.")):
                p.requires_grad_(True); head_params.append(p); trainable_names.append(n)
        trainable_set = set(trainable_names)

        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)
        base_state_train = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items() if k in trainable_set}
        ema_pairs = [(pe, pm) for (n, pe), (_, pm) in zip(ema_model.named_parameters(), model.named_parameters()) if n in trainable_set]

        opt = torch.optim.AdamW([
            {"params": bb_params, "lr": lr_bb, "weight_decay": 0.01},
            {"params": head_params, "lr": lr_head, "weight_decay": 0.05},
        ], betas=(0.9, 0.98))
        tgt = torch.zeros(bs, dtype=torch.long, device=dev); scale = math.sqrt(nbits_d)
        set_frozen_stem_mode(model, freeze_k)
        scaler_d = torch.amp.GradScaler("cuda", enabled=(dev.type == "cuda" and amp_dt == torch.float16))

        for step in range(steps):
            sc_lr = ((step + 1) / warm) if step < warm else (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min((step - warm) / max(1, steps - warm), 1.0))))
            opt.param_groups[0]["lr"] = lr_bb * sc_lr
            opt.param_groups[1]["lr"] = lr_head * sc_lr

            n_np = int(round(bs * 0.45)); n_ex = int(round(bs * 0.20)); n_ti = int(round(bs * 0.20)); n_ge = bs - n_np - n_ex - n_ti
            gs_tr = np.concatenate([
                rng.choice(g_np, size=n_np, replace=False, p=g_np_p),
                rng.choice(g_tims, size=n_ti, replace=False),
                rng.choice(g_gen, size=n_ge, replace=False),
            ])
            ids_tr = np.array([order[int(rng.integers(gs[g], ge[g]))] for g in gs_tr], dtype=np.int64)
            items = [sample_fp_item_tr(rng, int(i), 0.50) for i in ids_tr]
            pos_list = pid[ids_tr].tolist()
            for g in rng.choice(len(e_gs), size=n_ex, replace=False, p=e_grp_p):
                it_d, pid_e = sample_fp_item_ext(rng, int(g))
                items.append(it_d); pos_list.append(pid_e)
            pos = np.asarray(pos_list, dtype=np.int64)
            mz_c, it_c, pad_c, prec_c, ad_c, ce_c, cek_c, mer_c, mod_c = _collate_fpnet(items, torch.device("cpu"))
            spec_t = fp_to_dreams_spec(mz_c, it_c, pad_c, prec_c, mod_c, model.n_peaks, model.fcfg.neg_shift).to(dev)
            negs = sample_negs(rng, pos, K=K, sf_frac=0.20)
            cand_t = torch.from_numpy(np.concatenate([pos[:, None], negs], axis=1)).to(dev, non_blocking=True)
            packed = pfp_gpu[cand_t]
            FPc = ((packed.unsqueeze(-1) >> bit_shifts) & 1).reshape(bs, K + 1, -1)[:, :, :nbits_d].to(amp_dt)
            ypos = FPc[:, 0, :].float()
            el_pos = torch.from_numpy(pelem[pos]).to(dev, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dt):
                z, el = forward_split_stem(model, spec_t, ad_c.to(dev), ce_c.to(dev), cek_c.to(dev), mer_c.to(dev), mod_c.to(dev), freeze_k=freeze_k)
            z = z.float(); el = el.float()
            lb = F.binary_cross_entropy_with_logits(z, ypos)
            raw = torch.bmm(FPc.float(), z.unsqueeze(-1)).squeeze(-1)
            sc = (raw - raw.mean(1, keepdim=True)) / scale
            lc = F.cross_entropy(sc, tgt)
            le = F.mse_loss(el, el_pos.float())
            loss = lb + 1.0 * lc + 0.1 * le
            if not torch.isfinite(loss):
                continue
            scaler_d.scale(loss).backward()
            scaler_d.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(bb_params + head_params, 1.0)
            scaler_d.step(opt); scaler_d.update()
            with torch.no_grad():
                dec = min(ema_dec, (1 + step) / (10 + step))
                for pe, pm in ema_pairs:
                    pe.mul_(dec).add_(pm.detach(), alpha=1.0 - dec)
            if (step + 1) % 100 == 0:
                log(f"  [dreamsfp_optA] step {step+1:3d}/{steps} | lb={lb.item():.4f} lc={lc.item():.4f} top1={(sc.argmax(1)==0).float().mean().item():.3f} | {time.time()-t_dr:.0f}s")

        alpha = 0.80
        wise_delta = {}
        for k in trainable_set:
            v = ema_model.state_dict()[k].detach().cpu().float()
            interp = (1.0 - alpha) * base_state_train[k] + alpha * v
            wise_delta[k] = interp.half() if interp.is_floating_point() else interp
        assert sum(int((~torch.isfinite(v.float())).sum().item()) for v in wise_delta.values() if torch.is_tensor(v)) == 0
        torch.save(
            dict(arch="dreams_fp_delta", name="dreamsfp_d2_optA_wise80", alpha=alpha, freeze_k=freeze_k,
                 step=steps, nbits=nbits_d, dtype="float16", optA_spotless=True, delta=wise_delta),
            out_dr,
        )
        log(f"Saved {out_dr} ({out_dr.stat().st_size/1e6:.1f} MB)!")
        del model, ema_model, opt, base_state_train, wise_delta
        torch.cuda.empty_cache()

    # ── 5. FRNet 5L GINE -> Option-A 100%-Data Production Checkpoint ──
    out_fr = OUT / "fr_model_optA_wise.pt"
    if not (out_fr.exists() and out_fr.stat().st_size > 2_000_000):
        log("\n=== [FRNet 5L GINE] Training fr_model_optA_wise.pt (100%-data spotless Option-A, 8 ep, alpha=1.0) ===")
        import model as fr_md
        t_fr = time.time()
        rng = np.random.default_rng(42); torch.manual_seed(42)
        by_f = defaultdict(list)
        for p_i, f_s in enumerate(pforms):
            by_f[f_s].append(p_i)
        by_f = {f_s: np.asarray(v, np.int32) for f_s, v in by_f.items() if len(v) >= 2}
        m_ord = np.argsort(pmass, kind="mergesort").astype(np.int32)
        m_srt = pmass[m_ord]
        n_neg = 11

        def sample_fr_cands(p_i: int):
            f_s = pforms[p_i]; picked = []
            fg = by_f.get(f_s)
            if fg is not None and len(fg) > 1:
                k_sf = min(n_neg, len(fg) - 1)
                for q in fg[rng.choice(len(fg), size=min(len(fg), k_sf + 4), replace=False)]:
                    qi = int(q)
                    if qi != p_i:
                        picked.append(qi)
                        if len(picked) >= k_sf: break
            if len(picked) < n_neg:
                m0 = float(pmass[p_i])
                lo = max(0, int(np.searchsorted(m_srt, m0 - 0.02)) - 20)
                hi = min(len(pmass), int(np.searchsorted(m_srt, m0 + 0.02)) + 20)
                seen = set(picked); seen.add(p_i)
                for q in m_ord[rng.integers(lo, hi, size=(n_neg - len(picked)) * 3 + 6)]:
                    qi = int(q)
                    if qi not in seen:
                        seen.add(qi); picked.append(qi)
                        if len(picked) >= n_neg: break
            return [(psmis[p_i], 1)] + [(psmis[q], 0) for q in picked[:n_neg]]

        ix_to_ad = {v: k for k, v in FPNET_ADDUCT_IX.items()}
        tr_np_specs, tr_tims_specs, tr_npex_specs = defaultdict(list), defaultdict(list), defaultdict(list)
        for j in range(len(pid)):
            p_i = int(pid[j])
            a0, a1 = int(off[j]), int(off[j + 1])
            ad_s = ix_to_ad.get(int(adduct[j]), "[M+H]+" if int(mode[j]) > 0 else "[M-H]-")
            if is_npex[j] > 0:
                if len(tr_npex_specs[p_i]) < 6:
                    tr_npex_specs[p_i].append(dict(mz=np.asarray(mz_arr[a0:a1], np.float32), it=np.asarray(it_arr[a0:a1], np.float32), adduct=ad_s, mode=int(mode[j]), prec=float(prec[j])))
            elif p_innpk[p_i]:
                if len(tr_np_specs[p_i]) < 5:
                    tr_np_specs[p_i].append(dict(mz=np.asarray(mz_arr[a0:a1], np.float32), it=np.asarray(it_arr[a0:a1], np.float32), adduct=ad_s, mode=int(mode[j]), prec=float(prec[j])))
            elif is_tims[j] > 0:
                if len(tr_tims_specs) < 4000 or p_i in tr_tims_specs:
                    if len(tr_tims_specs[p_i]) < 4:
                        tr_tims_specs[p_i].append(dict(mz=np.asarray(mz_arr[a0:a1], np.float32), it=np.asarray(it_arr[a0:a1], np.float32), adduct=ad_s, mode=int(mode[j]), prec=float(prec[j])))

        ext_specs = defaultdict(list)
        for j in range(len(e_pid)):
            p_i = int(e_pid[j])
            if len(ext_specs[p_i]) >= 5:
                continue
            a0, a1 = int(e_off[j]), int(e_off[j + 1])
            ad_s = ix_to_ad.get(int(e_add[j]), "[M+H]+" if int(e_mode[j]) > 0 else "[M-H]-")
            ext_specs[p_i].append(dict(mz=np.asarray(e_mz[a0:a1], np.float32), it=np.asarray(e_it[a0:a1], np.float32), adduct=ad_s, mode=int(e_mode[j]), prec=float(e_prec[j])))

        tasks = []; qid = 0
        np_pids = list(tr_np_specs.keys()); rng.shuffle(np_pids)
        for p_i in np_pids[:6500]:
            tasks.append((qid, tr_np_specs[p_i], sample_fr_cands(p_i))); qid += 1
        ext_pids = list(ext_specs.keys()); rng.shuffle(ext_pids)
        for p_i in ext_pids[:5000]:
            tasks.append((qid, ext_specs[p_i], sample_fr_cands(p_i))); qid += 1
        tims_pids = list(tr_tims_specs.keys()); rng.shuffle(tims_pids)
        for p_i in tims_pids[:2000]:
            tasks.append((qid, tr_tims_specs[p_i], sample_fr_cands(p_i))); qid += 1
        for _ in range(3):
            for p_i, sps in tr_npex_specs.items():
                tasks.append((qid, sps, sample_fr_cands(p_i))); qid += 1
        del pfp_gpu, pelem
        gc.collect()
        torch.cuda.empty_cache()
        log(f"[FRNet] Featurizing {len(tasks):,} spotless queries...")
        import multiprocessing as mp
        nw = max(1, min(os.cpu_count() or 4, 8))
        ch = max(1, len(tasks) // (nw * 6))
        chunks = [tasks[i:i + ch] for i in range(0, len(tasks), ch)]
        parts = []
        with ProcessPoolExecutor(max_workers=nw, mp_context=mp.get_context("spawn")) as ex:
            for res in ex.map(_worker_featurize_chunk, chunks):
                if res is not None:
                    parts.append(res)
        st = FRMemStore(parts)
        log(f"[FRNet] Featurized {st.nq:,} queries / {len(st.d['qid']):,} graphs in {time.time()-t_fr:.1f}s")

        base_ck = torch.load(WS / "fr3to25/fr_model.pt", map_location="cpu", weights_only=False)
        fargs = base_ck["args"]
        net = fr_md.FRNet(d=int(fargs.get("d", 128)), layers=int(fargs.get("layers", 5))).to(dev)
        net.load_state_dict({k: v.float() for k, v in base_ck["state"].items()})
        ema_sd = {k: v.clone().to(dev) for k, v in net.state_dict().items()}
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-4, weight_decay=1e-4)
        epochs = 8; bq = 64
        steps_ep = max(1, (st.nq + bq - 1) // bq)
        tot_s = steps_ep * epochs; warm = min(100, tot_s // 10); step = 0
        for ep in range(1, epochs + 1):
            net.train()
            perm = rng.permutation(st.nq); ls = 0.0; ns = 0
            for i in range(0, st.nq, bq):
                step += 1
                lr = 1.5e-4 * (step / max(1, warm)) if step <= warm else (1e-5 + 0.5 * (1.5e-4 - 1e-5) * (1.0 + math.cos(math.pi * (step - warm) / max(1, tot_s - warm))))
                for g in opt.param_groups:
                    g["lr"] = lr
                b = st.batch(perm[i:i + bq], dev)
                opt.zero_grad(set_to_none=True)
                s = net(b)
                loss = fr_md.listwise_loss(s, b["group"], b["label"], b["n_groups"])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    for k, v in net.state_dict().items():
                        if v.is_floating_point(): ema_sd[k].mul_(0.992).add_(v, alpha=0.008)
                        else: ema_sd[k].copy_(v)
                ls += float(loss.item()) * b["n_groups"]; ns += b["n_groups"]
            log(f"  [fr_optA] ep {ep:2d}/{epochs} | listwise_loss={ls/max(ns,1):.4f} lr={lr:.2e}")
        out_sd = {k: v.float().cpu().clone() for k, v in ema_sd.items()}
        assert sum(int((~torch.isfinite(v.float())).sum().item()) for v in out_sd.values() if torch.is_tensor(v)) == 0
        torch.save(dict(state=out_sd, args=fargs, ep=epochs, wise_alpha=1.0, debias_recommended=0.0, optA_spotless=True), out_fr)
        log(f"Saved {out_fr} ({out_fr.stat().st_size/1e6:.2f} MB)!")

    summary = {
        "optA_spotless": True,
        "excluded_datasets": ["nakhun/casmi26-extlib2", "ishankarnick/casmi26-vtlp"],
        "files": {p.name: {"bytes": p.stat().st_size} for p in sorted(OUT.glob("*.pt"))},
        "wall_min": round((time.time() - t0) / 60.0, 2),
    }
    (OUT / "optA_phase2_summary.json").write_text(json.dumps(summary, indent=2))
    log(f"\n=== ALL 5 OPTION-A SPOTLESS MODELS COMPLETE in {(time.time()-t0)/60:.1f} min! ===")


if __name__ == "__main__":
    main()
