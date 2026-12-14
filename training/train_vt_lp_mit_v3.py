#!/usr/bin/env python3
"""Train 100% MIT Stage-2 Learned Route Prior (`vt_lp_mit_v3`) locally on Apple Silicon.

MIT License — Team Molecool bois (Johnathon Hyland & Thomas Jones).
Algorithmic design & feature specification credit: `ishankarnick/casmi26-vt-training-code` (MIT License).

Usage (split processes so LightGBM and PyTorch/MPS never share macOS libomp):
  .venv/bin/python training/train_vt_lp_mit_v3.py --stage pool
  .venv/bin/python training/train_vt_lp_mit_v3.py --stage positives
  .venv/bin/python training/train_vt_lp_mit_v3.py --stage sample_feats --n-neg 2500000
  .venv/bin/python training/train_vt_lp_mit_v3.py --stage smoke_feats
  .venv/bin/python training/train_vt_lp_mit_v3.py --stage train_lgb
  .venv/bin/python training/train_vt_lp_mit_v3.py --stage train_mlp --seeds 0 3 4
  .venv/bin/python training/train_vt_lp_mit_v3.py --stage validate
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import multiprocessing as mp
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
OUT = SCR / "optA_vt_lp_v3"
PUB = SCR / "public_datasets"

sys.path.insert(0, str(ROOT / "route2"))
import vt_lp_v3_scorer as V3

CID_LATE_THR = 160_000_000


# ---------------- Stage 1: Pool Descriptors & Parent Metadata ----------------

def _pool_worker(smiles_chunk):
    return V3.extract_batch(smiles_chunk, need_fp=False, need_noiso=True)


def stage_pool(procs: int) -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    pm = pd.read_parquet(PUB / "casmi26_v2_pool" / "pool_meta.parquet")
    pop = pd.read_csv(PUB / "pubchem_pop" / "pool_popularity.csv")
    assert len(pm) == len(pop) and (pm["key"].values == pop["inchikey14"].values).all(), "pool_meta vs pool_popularity mismatch"

    smiles = pm["smiles"].tolist()
    chunk_sz = 15_000
    chunks = [smiles[i:i + chunk_sz] for i in range(0, len(smiles), chunk_sz)]
    print(f"[pool] Extracting 52 RDKit+NP_Score descriptors + noiso SMILES for {len(smiles):,} pool rows on {procs} cores...", flush=True)

    ctx = mp.get_context("fork")
    descs = []
    noisos = []
    with ctx.Pool(procs) as pool:
        for k, (d, _, ns) in enumerate(pool.imap(_pool_worker, chunks)):
            descs.append(d)
            noisos.extend(ns)
            if (k + 1) % 10 == 0 or (k + 1) == len(chunks):
                print(f"  [pool] chunk {k+1}/{len(chunks)} ({time.time()-t0:.1f}s)", flush=True)

    pool_desc = np.concatenate(descs, axis=0).astype(np.float32)
    pool_desc_14_fp16 = pool_desc[:, V3.DI].astype(np.float16)

    cid = pop["pubchem_cid"].fillna(0).astype(np.int64).values
    par_src = pm["src"].astype(np.int8).values
    par_late = ((cid >= CID_LATE_THR) | (cid <= 0)).astype(np.bool_)
    early_rate = float((~par_late).mean())

    np.save(OUT / "pool_desc.npy", pool_desc)
    np.save(OUT / "pool_desc_14_fp16.npy", pool_desc_14_fp16)
    pd.DataFrame({"noiso_smi": noisos}).to_parquet(OUT / "pool_noiso_smi.parquet", index=False)
    np.savez(
        OUT / "pool_parent_meta.npz",
        cid=cid,
        par_src=par_src,
        par_late=par_late,
        early_rate=np.float32(early_rate),
        pop=pop["pop"].fillna(0.0).astype(np.float32).values,
        log1p_pubmed=pop["log1p_pubmed"].fillna(0.0).astype(np.float32).values,
        log1p_substances=pop["log1p_substances"].fillna(0.0).astype(np.float32).values,
        log1p_patents=pop["log1p_patents"].fillna(0.0).astype(np.float32).values,
        np_lotus=pop["np_lotus"].fillna(0).astype(np.int8).values,
        np_npatlas=pop["np_npatlas"].fillna(0).astype(np.int8).values,
        np_coconut=pop["np_coconut"].fillna(0).astype(np.int8).values,
        src_spectral_library=pop["src_spectral_library"].fillna(0).astype(np.int8).values,
        src_natural_product=pop["src_natural_product"].fillna(0).astype(np.int8).values,
        src_metabolite_pathway=pop["src_metabolite_pathway"].fillna(0).astype(np.int8).values,
        src_chebi=pop["src_chebi"].fillna(0).astype(np.int8).values,
        src_lipidmaps=pop["src_lipidmaps"].fillna(0).astype(np.int8).values,
        src_drug=pop["src_drug"].fillna(0).astype(np.int8).values,
        src_wikidata=pop["src_wikidata"].fillna(0).astype(np.int8).values,
    )
    # Also copy publicnp.model.gz into OUT for self-contained Kaggle shipping
    from rdkit.Chem import RDConfig
    src_np = Path(RDConfig.RDContribDir) / "NP_Score" / "publicnp.model.gz"
    shutil.copy2(src_np, OUT / "publicnp.model.gz")

    n_nan = int(np.isnan(pool_desc[:, 0]).sum())
    print(f"[pool] Done in {time.time()-t0:.1f}s | shape={pool_desc.shape} | nan={n_nan} | early_rate={early_rate:.4f} | pool_desc_14_fp16={(OUT/'pool_desc_14_fp16.npy').stat().st_size/1e6:.1f} MB", flush=True)


# ---------------- Stage 2: Fast Formula-Filtered Pool-LOO Positives ----------------

_POS_SHARED = {}
_FORMULA_RE = re.compile(r"([A-Z][a-z]?)(\d*)")


def _parse_formula(f: str):
    if not isinstance(f, str) or not f:
        return None
    d = {}
    for el, n in _FORMULA_RE.findall(f):
        d[el] = d.get(el, 0) + (int(n) if n else 1)
    return tuple(sorted(d.items()))


def _pos_worker(rows):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem

    RDLogger.DisableLog("rdApp.*")
    if "rxns" not in _POS_SHARED:
        _POS_SHARED["rxns"] = [AllChem.ReactionFromSmarts(s) for s in _POS_SHARED["smarts"]]

    rxns = _POS_SHARED["rxns"]
    deltas = _POS_SHARED["deltas"]
    f_set = _POS_SHARED["f_set"]
    smi_to_idx = _POS_SHARED["smi_to_idx"]

    # Local map: target_pool_idx -> [n_par, n_par_early, min_pid, tfmask]
    rec = {}
    for pid, smi, fp, is_early in rows:
        if fp is None:
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        fd = dict(fp)
        for ti, (rxn, d) in enumerate(zip(rxns, deltas)):
            nd = dict(fd)
            ok = True
            for el, dv in d.items():
                nv = nd.get(el, 0) + dv
                if nv < 0:
                    ok = False
                    break
                if nv == 0:
                    nd.pop(el, None)
                else:
                    nd[el] = nv
            if not ok or tuple(sorted(nd.items())) not in f_set:
                continue
            try:
                prods = rxn.RunReactants((mol,))
            except Exception:
                continue
            if not prods:
                continue
            seen = set()
            for p in prods:
                m = p[0]
                try:
                    Chem.SanitizeMol(m)
                    s = Chem.MolToSmiles(m, isomericSmiles=False)
                except Exception:
                    continue
                if s in seen:
                    continue
                seen.add(s)
                tidx = smi_to_idx.get(s)
                if tidx is not None and tidx != pid:
                    r = rec.get(tidx)
                    bit = 1 << ti
                    if r is None:
                        rec[tidx] = [1, is_early, pid, bit]
                    else:
                        r[0] += 1
                        r[1] += is_early
                        if pid < r[2]:
                            r[2] = pid
                        r[3] |= bit
                if len(seen) >= 64:
                    break
    return rec


def stage_positives(procs: int) -> None:
    t0 = time.time()
    pm = pd.read_parquet(PUB / "casmi26_v2_pool" / "pool_meta.parquet")
    noiso = pd.read_parquet(OUT / "pool_noiso_smi.parquet")["noiso_smi"].tolist()
    pmeta = np.load(OUT / "pool_parent_meta.npz")
    par_late = pmeta["par_late"]

    # Map canonical noiso SMILES -> first pool_row index (matches merge_tier keep='first')
    smi_to_idx = {}
    for i, s in enumerate(noiso):
        if s and s not in smi_to_idx:
            smi_to_idx[s] = i

    f_parsed = [_parse_formula(f) for f in pm["formula"].values]
    f_set = set(x for x in f_parsed if x is not None)

    sys.path.insert(0, str(PUB / "casmi26_training_code"))
    from casmi import derive

    vt_tf = json.load(open(PUB / "casmi26_vt0" / "vt_tf_names.json"))
    assert len(vt_tf) == 45
    smarts = [derive._TRANSFORMS[k][0] for k in vt_tf]
    deltas = [derive._TRANSFORMS[k][1] for k in vt_tf]

    _POS_SHARED.clear()
    _POS_SHARED["smarts"] = smarts
    _POS_SHARED["deltas"] = deltas
    _POS_SHARED["f_set"] = f_set
    _POS_SHARED["smi_to_idx"] = smi_to_idx

    mass = pm["mass"].values
    valid_mask = (mass >= 100.0) & (mass <= 1100.0)
    valid_idx = np.flatnonzero(valid_mask)
    all_rows = [
        (int(i), pm["smiles"].iat[i], f_parsed[i], 0 if bool(par_late[i]) else 1)
        for i in valid_idx
    ]
    chunk_sz = 2000
    jobs = [all_rows[i:i + chunk_sz] for i in range(0, len(all_rows), chunk_sz)]
    print(f"[positives] Scanning {len(all_rows):,} parents ({len(jobs)} chunks) across 45 transforms on {procs} cores...", flush=True)

    merged = {}
    ctx = mp.get_context("fork")
    with ctx.Pool(procs) as pool:
        for k, rec in enumerate(pool.imap_unordered(_pos_worker, jobs)):
            for tidx, v in rec.items():
                cur = merged.get(tidx)
                if cur is None:
                    merged[tidx] = v
                else:
                    cur[0] += v[0]
                    cur[1] += v[1]
                    if v[2] < cur[2]:
                        cur[2] = v[2]
                    cur[3] |= v[3]
            if (k + 1) % 25 == 0 or (k + 1) == len(jobs):
                print(f"  [positives] chunk {k+1}/{len(jobs)} | unique pool hits={len(merged):,} ({time.time()-t0:.1f}s)", flush=True)

    tidxs = np.array(sorted(merged.keys()), dtype=np.int32)
    n_par = np.array([merged[i][0] for i in tidxs], dtype=np.int32)
    n_par_early = np.array([merged[i][1] for i in tidxs], dtype=np.int32)
    pids = np.array([merged[i][2] for i in tidxs], dtype=np.int32)
    tfmasks = np.array([merged[i][3] for i in tidxs], dtype=np.uint64)

    pos_df = pd.DataFrame({
        "in_pool": tidxs,
        "key": pm["key"].values[tidxs],
        "smiles": [noiso[i] for i in tidxs],
        "mass": pm["mass"].values[tidxs].astype(np.float64),
        "n_par": n_par,
        "n_par_early": n_par_early,
        "pid": pids,
        "tfmask": tfmasks,
    })
    pos_df.to_parquet(OUT / "positives.parquet", index=False)

    # Exact parent kids / known counts combining vt_pid (in_pool < 0) + positives (in_pool >= 0)
    vt_pid = np.load(PUB / "casmi26_vtpid" / "vt_pid.npy", mmap_mode="r")
    n_pool = len(pm)
    vt_kids = np.bincount(np.asarray(vt_pid, dtype=np.int64), minlength=n_pool).astype(np.int32)
    known = np.bincount(pids.astype(np.int64), minlength=n_pool).astype(np.int32)
    kids = (vt_kids + known).astype(np.int32)

    np.savez(
        OUT / "pool_parent_stats.npz",
        par_src=pmeta["par_src"],
        par_late=pmeta["par_late"],
        cid=pmeta["cid"],
        kids=kids,
        known=known,
        early_rate=pmeta["early_rate"],
    )
    print(
        f"[positives] Done in {time.time()-t0:.1f}s | positives={len(pos_df):,} | "
        f"n_par>1={(n_par>1).mean():.3f} | parents with >=1 known kid={(known>0).sum():,} | "
        f"pool_parent_stats={(OUT/'pool_parent_stats.npz').stat().st_size/1e6:.1f} MB",
        flush=True,
    )


# ---------------- Stage 3: Zero-Leakage Train/Eval Split + Features ----------------

def _fp_only_worker(smiles_chunk):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator

    RDLogger.DisableLog("rdApp.*")
    fpg = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)
    F = np.zeros((len(smiles_chunk), 128), dtype=np.uint8)
    for i, s in enumerate(smiles_chunk):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        fp = np.zeros(1024, dtype=np.uint8)
        idx = list(fpg.GetFingerprint(m).GetOnBits())
        fp[idx] = 1
        F[i] = np.packbits(fp)
    return F


def _desc_fp_worker(smiles_chunk):
    return V3.extract_batch(smiles_chunk, need_fp=True, need_noiso=False, np_model_path=str(OUT / "publicnp.model.gz"))


def stage_sample_feats(n_neg: int, procs: int) -> None:
    t0 = time.time()
    pm = pd.read_parquet(PUB / "casmi26_v2_pool" / "pool_meta.parquet")
    pos_df = pd.read_parquet(OUT / "positives.parquet")
    pstats = np.load(OUT / "pool_parent_stats.npz")
    pool_desc = np.load(OUT / "pool_desc.npy")
    cid = pstats["cid"]
    src = pstats["par_src"]

    # Hold-out sets (100% zero leakage!)
    panel_keys = set(pd.read_parquet(PUB / "np_panel" / "panel.parquet")["molecule"].tolist())
    sb = pd.read_parquet(SCR / "tmp_vt_code" / "specbench_keys.parquet")
    ts = pd.read_parquet(PUB / "casmi26_v2_pool" / "train_structs.parquet")[["inchikey14", "rawkey"]]
    sbk = sb.merge(ts, on="inchikey14", how="inner")
    sb_all = set(sbk["rawkey"].tolist()) | set(sb["inchikey14"].tolist())
    sb_gnps = set(sbk[sbk["libs"].isin(["gnps", "spectraverse"])]["rawkey"].tolist()) | set(
        sb[sb["libs"].isin(["gnps", "spectraverse"])]["inchikey14"].tolist()
    )

    # Also hold out ALL enveda-np-examples / DM-200 / InP-100 ground-truth keys!
    extra_hold = set()
    ev_cache = SCR / "optA_mit_analog" / "queries_ev_cache.parquet"
    if ev_cache.is_file():
        qev = pd.read_parquet(ev_cache)
        for col in ("inchikey14", "key", "gt_key", "target_key"):
            if col in qev.columns:
                extra_hold.update(qev[col].dropna().astype(str).tolist())
    print(f"[sample_feats] Holdout key sets: panel={len(panel_keys)}, sb_all={len(sb_all)}, extra_ev={len(extra_hold)}", flush=True)

    prow = pos_df["in_pool"].values.astype(np.int64)
    pos_keys = pos_df["key"].values
    pos_mass = pos_df["mass"].values

    is_panel = np.array([k in panel_keys for k in pos_keys], dtype=bool)
    is_sb = np.array([k in sb_all for k in pos_keys], dtype=bool)
    is_sbg = np.array([k in sb_gnps for k in pos_keys], dtype=bool)
    is_extra = np.array([k in extra_hold for k in pos_keys], dtype=bool)

    rng = np.random.default_rng(0)
    okm = (pos_mass >= 250.0) & (pos_mass <= 1000.0)

    def _samp(mask, k):
        idx = np.flatnonzero(mask & okm & ~is_panel & ~is_sb & ~is_extra)
        return np.sort(rng.choice(idx, min(k, len(idx)), replace=False))

    ev = {
        "panel": np.flatnonzero(is_panel),
        "specbench_gnps": np.flatnonzero(is_sbg & okm),
        "specbench_other": np.flatnonzero(is_sb & ~is_sbg & okm),
        "np_late": _samp((src[prow] == 2) & (cid[prow] >= CID_LATE_THR), 3000),
        "np_nocid": _samp((src[prow] == 2) & (cid[prow] <= 0), 3000),
        "np_early": _samp((src[prow] == 2) & (cid[prow] > 0) & (cid[prow] < 50_000_000), 2000),
    }
    held = np.zeros(len(pos_df), dtype=bool)
    for k, v in ev.items():
        held[v] = True
        print(f"  ev_{k:16s}: {len(v):5d}", flush=True)
    held |= is_panel | is_sb | is_extra

    tr_pos_idx = np.flatnonzero((~held) & (pos_mass >= 150.0) & (pos_mass <= 1100.0))
    print(f"[sample_feats] Train positives: {len(tr_pos_idx):,} (held={int(held.sum()):,})", flush=True)

    # Sample negatives strictly from casmi26-vt0 in [150, 1100] Da
    vt_mass = np.load(PUB / "casmi26_vt0" / "vt_mass.npy", mmap_mode="r")
    vt_off = np.load(PUB / "casmi26_vt0" / "vt_off.npy", mmap_mode="r")
    vt_smi = np.load(PUB / "casmi26_vt0" / "vt_smiles.npy", mmap_mode="r")
    vt_npar = np.load(PUB / "casmi26_vt0" / "vt_npar.npy", mmap_mode="r")
    vt_tfm = np.load(PUB / "casmi26_vt0" / "vt_tfmask.npy", mmap_mode="r")
    vt_pid = np.load(PUB / "casmi26_vtpid" / "vt_pid.npy", mmap_mode="r")

    a_lo = int(np.searchsorted(vt_mass, 150.0, "left"))
    b_hi = int(np.searchsorted(vt_mass, 1100.0, "right"))
    tr_neg_vt_idx = np.sort(rng.choice(np.arange(a_lo, b_hi, dtype=np.int64), size=n_neg, replace=False))
    print(f"[sample_feats] Sampled {len(tr_neg_vt_idx):,} vt0 negatives in [{a_lo:,}, {b_hi:,}) ({time.time()-t0:.1f}s)", flush=True)

    # Positives already have pool_desc! Compute ONLY 1024-bit Morgan FP for train+eval positives (~3s)
    pos_smiles_all = pos_df["smiles"].tolist()
    ctx = mp.get_context("fork")
    p_chunks = [pos_smiles_all[i:i + 10_000] for i in range(0, len(pos_smiles_all), 10_000)]
    with ctx.Pool(procs) as pool:
        pos_fp_all = np.concatenate(pool.map(_fp_only_worker, p_chunks), axis=0)
    pos_desc_all = pool_desc[prow].astype(np.float32)
    print(f"[sample_feats] Computed Morgan FP for all {len(pos_df):,} positives ({time.time()-t0:.1f}s)", flush=True)

    # Decode negative SMILES and extract 52 descriptors + 1024-bit Morgan FP in chunks
    print(f"[sample_feats] Extracting 52 desc + 1024-bit FP for {len(tr_neg_vt_idx):,} negatives on {procs} cores...", flush=True)
    neg_desc = np.empty((len(tr_neg_vt_idx), len(V3.NAMES)), dtype=np.float32)
    neg_fp = np.empty((len(tr_neg_vt_idx), 128), dtype=np.uint8)

    batch_outer = 120_000
    chunk_inner = 5_000
    with ctx.Pool(procs) as pool:
        for s0 in range(0, len(tr_neg_vt_idx), batch_outer):
            s1 = min(len(tr_neg_vt_idx), s0 + batch_outer)
            sub_ix = tr_neg_vt_idx[s0:s1]
            # Fast ASCII slice decode
            sub_smis = [bytes(vt_smi[int(vt_off[i]):int(vt_off[i + 1])]).decode("ascii") for i in sub_ix]
            inner = [sub_smis[j:j + chunk_inner] for j in range(0, len(sub_smis), chunk_inner)]
            res = pool.map(_desc_fp_worker, inner)
            neg_desc[s0:s1] = np.concatenate([r[0] for r in res], axis=0)
            neg_fp[s0:s1] = np.concatenate([r[1] for r in res], axis=0)
            print(f"  [sample_feats] negs {s1:,}/{len(tr_neg_vt_idx):,} ({time.time()-t0:.1f}s)", flush=True)

    # Combine train positives + train negatives
    n_pos = len(tr_pos_idx)
    n_tot = n_pos + len(tr_neg_vt_idx)
    y = np.zeros(n_tot, dtype=np.int8)
    y[:n_pos] = 1

    mass_all = np.concatenate([pos_df["mass"].values[tr_pos_idx].astype(np.float32), np.asarray(vt_mass[tr_neg_vt_idx], dtype=np.float32)])
    npar_all = np.concatenate([pos_df["n_par"].values[tr_pos_idx].astype(np.int32), np.asarray(vt_npar[tr_neg_vt_idx], dtype=np.int32)])
    tfm_all = np.concatenate([pos_df["tfmask"].values[tr_pos_idx].astype(np.uint64), np.asarray(vt_tfm[tr_neg_vt_idx], dtype=np.uint64)])
    pid_all = np.concatenate([pos_df["pid"].values[tr_pos_idx].astype(np.int32), np.asarray(vt_pid[tr_neg_vt_idx], dtype=np.int32)])
    desc_all = np.concatenate([pos_desc_all[tr_pos_idx], neg_desc], axis=0)
    fp_all = np.concatenate([pos_fp_all[tr_pos_idx], neg_fp], axis=0)

    # Build exact 125-feature matrix (float32) with LOO on positives
    pool_desc_14 = np.load(OUT / "pool_desc_14_fp16.npy")
    X_125 = V3.build_features_125(
        mass=mass_all,
        n_par=npar_all,
        tfmask=tfm_all,
        pid=pid_all,
        prod_desc=desc_all,
        pool_desc_14=pool_desc_14,
        par_src=pstats["par_src"],
        par_late=pstats["par_late"],
        kids=pstats["kids"],
        known=pstats["known"],
        is_pos=y,
        early_rate=float(pstats["early_rate"]),
    )
    # Deterministic 5% validation split
    val_mask = np.random.default_rng(1).random(n_tot) < 0.05

    np.save(OUT / "train_X125.npy", X_125)
    np.save(OUT / "train_fp.npy", fp_all)
    np.save(OUT / "train_y.npy", y)
    np.save(OUT / "train_val_mask.npy", val_mask)
    np.save(OUT / "pos_fp_all.npy", pos_fp_all)
    np.savez(
        OUT / "split_meta.npz",
        tr_pos_idx=tr_pos_idx,
        tr_neg_vt_idx=tr_neg_vt_idx,
        n_pos=np.int64(n_pos),
        n_neg=np.int64(len(tr_neg_vt_idx)),
        **{"ev_" + k: v for k, v in ev.items()},
    )
    print(f"[sample_feats] Saved X125={X_125.shape} fp={fp_all.shape} pos={n_pos:,} neg={len(tr_neg_vt_idx):,} in {time.time()-t0:.1f}s", flush=True)


# ---------------- Stage 3B: Smoke 12 Full Windows Features (35,532 rows!) ----------------

def stage_smoke_feats(procs: int) -> None:
    """Extract exact desc + fp for ALL rows across the 12 exp389 smoke windows (~35.5k rows, ~3s!)."""
    t0 = time.time()
    v_exp = json.load(open(SCR / "pub_dec03" / "outputs" / "exp389" / "vt_lists.json"))
    vt_mass = np.load(PUB / "casmi26_vt0" / "vt_mass.npy", mmap_mode="r")
    vt_off = np.load(PUB / "casmi26_vt0" / "vt_off.npy", mmap_mode="r")
    vt_smi = np.load(PUB / "casmi26_vt0" / "vt_smiles.npy", mmap_mode="r")
    vt_npar = np.load(PUB / "casmi26_vt0" / "vt_npar.npy", mmap_mode="r")
    vt_tfm = np.load(PUB / "casmi26_vt0" / "vt_tfmask.npy", mmap_mode="r")
    vt_pid = np.load(PUB / "casmi26_vtpid" / "vt_pid.npy", mmap_mode="r")

    idx_list = []
    mol_spans = {}
    smis = []
    for mid, d in v_exp.items():
        t = float(d["target"])
        a = int(np.searchsorted(vt_mass, t / (1.0 + 4.6e-6), "left"))
        b = int(np.searchsorted(vt_mass, t / (1.0 - 3.0e-6), "right"))
        mol_spans[mid] = [len(idx_list), len(idx_list) + (b - a), a, b]
        for i in range(a, b):
            idx_list.append(i)
            smis.append(bytes(vt_smi[int(vt_off[i]):int(vt_off[i + 1])]).decode("ascii"))

    vt_idx = np.array(idx_list, dtype=np.int64)
    chunks = [smis[i:i + 2000] for i in range(0, len(smis), 2000)]
    ctx = mp.get_context("fork")
    with ctx.Pool(procs) as pool:
        res = pool.map(_desc_fp_worker, chunks)
    desc = np.concatenate([r[0] for r in res], axis=0)
    fp = np.concatenate([r[1] for r in res], axis=0)

    pstats = np.load(OUT / "pool_parent_stats.npz")
    pool_desc_14 = np.load(OUT / "pool_desc_14_fp16.npy")
    X_125 = V3.build_features_125(
        mass=np.asarray(vt_mass[vt_idx], dtype=np.float32),
        n_par=np.asarray(vt_npar[vt_idx], dtype=np.int32),
        tfmask=np.asarray(vt_tfm[vt_idx], dtype=np.uint64),
        pid=np.asarray(vt_pid[vt_idx], dtype=np.int32),
        prod_desc=desc,
        pool_desc_14=pool_desc_14,
        par_src=pstats["par_src"],
        par_late=pstats["par_late"],
        kids=pstats["kids"],
        known=pstats["known"],
        is_pos=None,
        early_rate=float(pstats["early_rate"]),
    )
    np.save(OUT / "smoke_X125.npy", X_125)
    np.save(OUT / "smoke_fp.npy", fp)
    np.save(OUT / "smoke_vt_idx.npy", vt_idx)
    json.dump({"spans": mol_spans, "smiles": smis}, open(OUT / "smoke_meta.json", "w"))
    print(f"[smoke_feats] Extracted {len(vt_idx):,} full-window smoke rows across 12 mols in {time.time()-t0:.1f}s", flush=True)


# ---------------- Stage 4: Train LightGBM (NO PyTorch imported!) ----------------

def stage_train_lgb(rounds: int, threads: int) -> None:
    import lightgbm as lgb

    t0 = time.time()
    X = np.load(OUT / "train_X125.npy", mmap_mode="r")
    y = np.load(OUT / "train_y.npy")
    va = np.load(OUT / "train_val_mask.npy")
    smeta = np.load(OUT / "split_meta.npz")
    n_neg = int(smeta["n_neg"])
    shift_lgb = -math.log(4_000_000.0 / float(n_neg))

    print(f"[train_lgb] Training LightGBM on X={X.shape}, pos={int(y.sum()):,}, neg={n_neg:,}, shift_lgb={shift_lgb:+.4f}", flush=True)
    dt = lgb.Dataset(np.asarray(X[~va]), label=y[~va], feature_name=V3.FEATS_125, free_raw_data=True)
    dv = lgb.Dataset(np.asarray(X[va]), label=y[va], reference=dt, free_raw_data=True)
    prm = dict(
        objective="binary",
        learning_rate=0.06,
        num_leaves=255,
        min_data_in_leaf=100,
        feature_fraction=0.6,
        bagging_fraction=0.7,
        bagging_freq=1,
        lambda_l2=5.0,
        max_bin=127,
        num_threads=threads,
        verbose=-1,
        metric=["auc", "binary_logloss"],
        seed=0,
    )
    m = lgb.train(
        prm,
        dt,
        num_boost_round=rounds,
        valid_sets=[dv],
        callbacks=[lgb.early_stopping(40), lgb.log_evaluation(100)],
    )
    m.save_model(str(OUT / "vt_lp_mit_v3_lgb.txt"))

    imp = m.feature_importance("gain")
    o = np.argsort(-imp)[:20]
    print("[train_lgb] Top 20 gain features:", [(V3.FEATS_125[i], round(float(imp[i] / imp.sum()), 3)) for i in o], flush=True)

    # Score full 12 smoke windows with LGB right now (zero torch conflict!)
    X_sm = np.load(OUT / "smoke_X125.npy")
    sc_sm = m.predict(X_sm, raw_score=True, num_threads=threads).astype(np.float32) + shift_lgb
    np.save(OUT / "smoke_score_lgb.npy", sc_sm)

    # Also score validation set & save
    sc_va = m.predict(np.asarray(X[va]), raw_score=True, num_threads=threads).astype(np.float32) + shift_lgb
    np.save(OUT / "val_score_lgb.npy", sc_va)

    print(f"[train_lgb] Done in {time.time()-t0:.1f}s | smoke_lgb mean={sc_sm.mean():.3f} std={sc_sm.std():.3f}", flush=True)


# ---------------- Stage 5: Train 3x MLP on MPS (NO LightGBM imported!) ----------------

def stage_train_mlp(seeds: list[int], epochs: int, width: int, bs: int, lr: float) -> None:
    import torch
    import torch.nn as nn
    from sklearn.metrics import roc_auc_score

    t0 = time.time()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    X_raw = np.load(OUT / "train_X125.npy")
    F = np.load(OUT / "train_fp.npy")
    y = np.load(OUT / "train_y.npy").astype(np.float32)
    va = np.load(OUT / "train_val_mask.npy")
    smeta = np.load(OUT / "split_meta.npz")
    n_neg = int(smeta["n_neg"])

    # Match exact lprior.py effective positive weight ratio (3.0 / 4.0M)
    posw = 3.0 * (float(n_neg) / 4_000_000.0)
    mu = np.nanmean(X_raw, axis=0).astype(np.float32)
    sd = np.nanstd(X_raw, axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X = np.clip(np.nan_to_num((X_raw - mu) / sd, nan=0.0), -6.0, 6.0).astype(np.float32)
    del X_raw

    X_sm_raw = np.load(OUT / "smoke_X125.npy")
    F_sm = np.load(OUT / "smoke_fp.npy")
    X_sm = np.clip(np.nan_to_num((X_sm_raw - mu) / sd, nan=0.0), -6.0, 6.0).astype(np.float32)

    tr_idx = np.flatnonzero(~va)
    vi_idx = np.flatnonzero(va)
    nin = X.shape[1] + 1024
    print(f"[train_mlp] dev={dev} nin={nin} tr={len(tr_idx):,} va={len(vi_idx):,} posw={posw:.3f} seeds={seeds}", flush=True)

    def _batch(idx, Xm, Fm):
        xb = torch.from_numpy(Xm[idx])
        fb = torch.from_numpy(np.unpackbits(Fm[idx], axis=1).astype(np.float32))
        return torch.cat([xb, fb], dim=1).to(dev)

    sm_preds_all = []
    va_preds_all = []

    for slot, seed in enumerate(seeds):
        ts = time.time()
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed + 101)
        net = nn.Sequential(
            nn.Linear(nin, width),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(width, width // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(width // 2, 1),
        ).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
        steps_per_ep = len(tr_idx) // bs
        sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * steps_per_ep, pct_start=0.05)
        lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(posw, device=dev))

        for ep in range(epochs):
            net.train()
            order = rng.permutation(tr_idx)
            tot = 0.0
            for j in range(steps_per_ep):
                bi = order[j * bs:(j + 1) * bs]
                opt.zero_grad(set_to_none=True)
                out = net(_batch(bi, X, F)).squeeze(1)
                loss = lossf(out, torch.from_numpy(y[bi]).to(dev))
                loss.backward()
                opt.step()
                sch.step()
                tot += float(loss.detach())
            net.eval()
            pv = []
            with torch.inference_mode():
                for j in range(0, len(vi_idx), 16384):
                    pv.append(net(_batch(vi_idx[j:j + 16384], X, F)).squeeze(1).float().cpu().numpy())
            pva = np.concatenate(pv)
            auc = roc_auc_score(y[vi_idx], pva)
            print(f"  [mlp seed={seed}] ep={ep} loss={tot/steps_per_ep:.4f} val_auc={auc:.5f} ({time.time()-ts:.1f}s)", flush=True)

        # Save compact fp16 weights (~3.4 MB per seed!)
        state_fp16 = {k: v.detach().cpu().half() for k, v in net.state_dict().items()}
        ck_path = OUT / f"vt_lp_mit_v3_mlp_{slot}.pt"
        torch.save(dict(state=state_fp16, mu=mu, sd=sd, width=width, nin=nin, seed=seed, posw=posw), ck_path)

        # Score smoke windows
        net.eval()
        ps = []
        with torch.inference_mode():
            for j in range(0, len(X_sm), 8192):
                ps.append(net(_batch(np.arange(j, min(len(X_sm), j + 8192)), X_sm, F_sm)).squeeze(1).float().cpu().numpy())
        sm_p = np.concatenate(ps).astype(np.float32)
        sm_preds_all.append(sm_p)
        va_preds_all.append(pva.astype(np.float32))
        print(f"  [mlp seed={seed}] saved {ck_path.name} ({ck_path.stat().st_size/1e6:.2f} MB) | smoke mean={sm_p.mean():.3f} std={sm_p.std():.3f}", flush=True)

    np.save(OUT / "smoke_score_mlp.npy", np.mean(sm_preds_all, axis=0).astype(np.float32))
    np.save(OUT / "val_score_mlp.npy", np.mean(va_preds_all, axis=0).astype(np.float32))

    # Write bundle meta JSON
    pstats = np.load(OUT / "pool_parent_stats.npz")
    shift_lgb = -math.log(4_000_000.0 / float(n_neg))
    meta = dict(
        version="vt_lp_mit_v3",
        license="MIT",
        n_pos=int(smeta["n_pos"]),
        n_neg=n_neg,
        shift_lgb=round(shift_lgb, 6),
        shift_mlp=0.0,
        w_lgb=0.5,
        early_rate=round(float(pstats["early_rate"]), 6),
        n_mlp=len(seeds),
    )
    json.dump(meta, open(OUT / "vt_lp_mit_v3_meta.json", "w"), indent=2)
    print(f"[train_mlp] All {len(seeds)} MLPs finished in {time.time()-t0:.1f}s", flush=True)


# ---------------- Stage 6: Full Validation vs exp389 + Stage-2 Top-M Recall ----------------

def stage_validate() -> None:
    from sklearn.metrics import roc_auc_score

    y_va = np.load(OUT / "train_y.npy")[np.load(OUT / "train_val_mask.npy")]
    va_g = np.load(OUT / "val_score_lgb.npy")
    va_m = np.load(OUT / "val_score_mlp.npy")
    va_e = 0.5 * (va_g + va_m)
    print(f"=== Held-out 5% Split AUC ===")
    print(f"  LGB AUC = {roc_auc_score(y_va, va_g):.5f} | MLP(3) AUC = {roc_auc_score(y_va, va_m):.5f} | Ens(0.5/0.5) AUC = {roc_auc_score(y_va, va_e):.5f}")

    # Compare against exp389's 600 smoke candidates (exact ground-truth vt_lp_e1!)
    sm_meta = json.load(open(OUT / "smoke_meta.json"))
    sm_g = np.load(OUT / "smoke_score_lgb.npy")
    sm_m = np.load(OUT / "smoke_score_mlp.npy")
    sm_e = np.clip(0.5 * (sm_g + sm_m), -30.0, 30.0)
    sm_vt_idx = np.load(OUT / "smoke_vt_idx.npy")
    sm_smis = sm_meta["smiles"]
    spans = sm_meta["spans"]

    v_exp = json.load(open(SCR / "pub_dec03" / "outputs" / "exp389" / "vt_lists.json"))
    v_110 = json.load(open(SCR / "tj_out_v110_v32" / "vt_lists.json"))
    v2_cal = np.load(SCR / "tj_vtlp_mit_v2" / "vt_lp_mit_v2_cal.npy", mmap_mode="r")

    e1_vals, v3_vals, v3g_vals, v3m_vals, v2_vals = [], [], [], [], []
    per_mol_rows = []
    for mid, d in v_exp.items():
        s0, s1, a, b = spans[mid]
        local_map = {sm_smis[j]: j for j in range(s0, s1)}
        for s, pr, ps in zip(d["smiles"], d["prior"], d["ps"]):
            j = local_map.get(s)
            if j is None:
                continue
            # exp389 prior = 0.25 * vt_lp_e1 + 1.0 * ps
            lp_e1 = (float(pr) - float(ps)) / 0.25
            e1_vals.append(lp_e1)
            v3_vals.append(float(sm_e[j]))
            v3g_vals.append(float(sm_g[j]))
            v3m_vals.append(float(sm_m[j]))
            v2_vals.append(float(v2_cal[int(sm_vt_idx[j])]))
        # Check chlorinated amide / top-1 comparisons on smoke molecules
        d110 = v_110[mid]
        # Rank exp389 top-50 by (fz - mu)/sd + 0.25 * v3 + ps
        mu, sd = float(d["fz_mean"]), float(d["fz_sd"]) or 1.0
        sc_e1 = np.array(d["s"])
        sc_v3 = []
        for s, fz, ps in zip(d["smiles"], d["fz"], d["ps"]):
            j = local_map.get(s)
            lp = float(sm_e[j]) if j is not None else -10.0
            sc_v3.append((float(fz) - mu) / sd + 0.25 * lp + float(ps))
        sc_v3 = np.array(sc_v3)
        per_mol_rows.append((mid, d["smiles"][0], d["smiles"][int(np.argmax(sc_v3))], d110["smiles"][0], float(np.corrcoef(sc_e1, sc_v3)[0, 1])))

    e1_a = np.array(e1_vals); v3_a = np.array(v3_vals); v3g_a = np.array(v3g_vals); v3m_a = np.array(v3m_vals); v2_a = np.array(v2_vals)
    print(f"\n=== Correlation vs exp389 exact vt_lp_e1 on {len(e1_a)} smoke Top-50 candidates ===")
    for name, arr in [("OLD vt_lp_mit_v2_cal", v2_a), ("NEW v3_LGB", v3g_a), ("NEW v3_MLP(3)", v3m_a), ("NEW v3_Ens(0.5/0.5)", v3_a)]:
        r = float(np.corrcoef(e1_a, arr)[0, 1])
        mae = float(np.mean(np.abs(e1_a - arr)))
        print(f"  {name:22s}: r={r:.4f} R^2={r*r:.4f} | mean={arr.mean():+.3f} (e1={e1_a.mean():+.3f}) std={arr.std():.3f} (e1={e1_a.std():.3f}) MAE={mae:.3f}")

    # Check chlorinated amide in m_02d188 explicitly!
    mid_cl = "m_02d188"
    s0, s1, a, b = spans[mid_cl]
    local_map = {sm_smis[j]: j for j in range(s0, s1)}
    bad_smi = v_110[mid_cl]["smiles"][0]
    good_smi = v_exp[mid_cl]["smiles"][0]
    j_bad = local_map.get(bad_smi); j_good = local_map.get(good_smi)
    print(f"\n=== m_02d188 Diagnostic (v110 false Cl-amide vs exp389 true NP) ===")
    if j_bad is not None:
        print(f"  v110 Cl-amide: {bad_smi} | v2_cal={float(v2_cal[int(sm_vt_idx[j_bad])]):+.2f} -> NEW v3={float(sm_e[j_bad]):+.2f} (LGB={float(sm_g[j_bad]):+.2f}, MLP={float(sm_m[j_bad]):+.2f})")
    if j_good is not None:
        print(f"  exp389 Top-1 : {good_smi} | v2_cal={float(v2_cal[int(sm_vt_idx[j_good])]):+.2f} -> NEW v3={float(sm_e[j_good]):+.2f} (LGB={float(sm_g[j_good]):+.2f}, MLP={float(sm_m[j_good]):+.2f})")

    print("\n=== Per-Molecule Top-1 Agreement (exp389 vs v3 on exp389 top-50) ===")
    n_agree = 0
    for mid, s_e1, s_v3, s_110, r_s in per_mol_rows:
        ag = (s_e1 == s_v3)
        n_agree += int(ag)
        print(f"  {mid}: agree_e1={ag!s:5s} corr(s)={r_s:.4f} | v110_same={s_110==s_e1!s:5s}")
    print(f"  Total Top-1 agreement with exp389: {n_agree}/12")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["pool", "positives", "sample_feats", "smoke_feats", "train_lgb", "train_mlp", "validate"])
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--n-neg", type=int, default=2_500_000)
    ap.add_argument("--rounds", type=int, default=1500)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 3, 4])
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--bs", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    if args.stage == "pool":
        stage_pool(args.procs)
    elif args.stage == "positives":
        stage_positives(args.procs)
    elif args.stage == "sample_feats":
        stage_sample_feats(args.n_neg, args.procs)
    elif args.stage == "smoke_feats":
        stage_smoke_feats(args.procs)
    elif args.stage == "train_lgb":
        stage_train_lgb(args.rounds, args.procs)
    elif args.stage == "train_mlp":
        stage_train_mlp(args.seeds, args.epochs, args.width, args.bs, args.lr)
    elif args.stage == "validate":
        stage_validate()


if __name__ == "__main__":
    main()
