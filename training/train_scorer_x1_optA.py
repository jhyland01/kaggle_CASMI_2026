#!/usr/bin/env python3
"""MIT-Licensed Option-A Spotless Scorer Trainer (`scorer_x1_optA.pt`).

Fine-tunes `SpectrumCandidateModel` from `ishankarnick/casmi-scorer-x1full` (210-ep
competition-only checkpoint) on competition `train.parquet` PLUS ALL 208,033 unique
spotless Option-A external MS2 molecules (`143,602` brand-new molecules never seen
by `x1full` or `v80`!) from:
  - OUR MIT `open_ms2_clean` (Zenodo 21105617 CC-BY-4.0 + GNPS2 CC0 MS2)
  - `MassBank-Harmonized` (MS2-only, `~is_casmi_subset`, Option-A ban regex)
  - `extlib-gnps-full` (strict Option-A ban regex, CC0 GNPS2/Multiplex)
ZERO `extlib2`, ZERO `vtlp`, ZERO NIST/CASMI/METLIN/Wiley/mzCloud/HMDB/Metabolon/SCIEX/DEREPLICATOR.

Strict Zero-Leakage Gate (`HOLDOUT_500`):
  Holds out 500 strictly `train.parquet`-disjoint pool molecules (`~219` Natural Products
  + `~281` non-NPs), completely excluded from Fold-0 training, evaluates the EXACT
  `neural_scores.py` formula `cos/temp + fp_w * (P @ F.T / 2048)` both solo and inside
  the Cell-14 ensemble with `v80` & `x1full`, and ONLY saves a 100%-data production
  checkpoint if the winning WiSE-FT alpha strictly beats `x1full` on BOTH ALL-500 and NPs!

License: MIT (see `training/LICENSE`).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing as mp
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

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from route2.v83_pool_fusion import SCORER_ADDUCTS, SpectrumCandidateModel

ADDUCT_TO_IX = {a: i + 1 for i, a in enumerate(SCORER_ADDUCTS)}
OPT_A_BAN = re.compile(
    r"(?i)(?:\bnist\b|nist14|nist17|nist20|nist23|casmi|metlin|wiley|mzcloud|hmdb|metabolon|sciex|dereplicator|massfrontier)"
)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_ce(val) -> float:
    if val is None:
        return 0.0
    if isinstance(val, (int, float, np.number)):
        v = float(val)
        return v if math.isfinite(v) and v > 0 else 0.0
    if isinstance(val, (list, tuple, np.ndarray)):
        vals = [float(x) for x in val if x is not None and math.isfinite(float(x)) and float(x) > 0]
        return float(np.mean(vals)) if vals else 0.0
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return 0.0
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", s)]
    return float(np.mean(nums)) if nums else 0.0


def _m2_worker(smis_chunk):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = np.zeros((len(smis_chunk), 256), dtype=np.uint8)
    ok = np.zeros(len(smis_chunk), dtype=np.uint8)
    for i, s in enumerate(smis_chunk):
        m = Chem.MolFromSmiles(s) if s else None
        if m is not None:
            out[i] = np.packbits(mgen.GetFingerprintAsNumPy(m).astype(np.uint8))
            ok[i] = 1
    return out, ok


def pack_m2_parallel(smis: list[str], cache_path: Path | None = None, tag: str = "m2") -> tuple[np.ndarray, np.ndarray]:
    if cache_path is not None and cache_path.exists():
        d = np.load(cache_path)
        if len(d["fp"]) == len(smis):
            log(f"[{tag}] Loaded cached packed Morgan-2 {d['fp'].shape}")
            return d["fp"], d["ok"].astype(bool)
    t0 = time.time()
    n = len(smis)
    nw = min(8, os.cpu_count() or 2)
    chunk_sz = max(512, (n + nw * 4 - 1) // (nw * 4))
    chunks = [smis[i : i + chunk_sz] for i in range(0, n, chunk_sz)]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=nw, mp_context=ctx) as ex:
        parts = list(ex.map(_m2_worker, chunks))
    fp = np.concatenate([p[0] for p in parts], axis=0)
    ok = np.concatenate([p[1] for p in parts], axis=0)
    if cache_path is not None:
        np.savez(cache_path, fp=fp, ok=ok)
    log(f"[{tag}] Computed packed Morgan-2 {fp.shape} (valid={int(ok.sum()):,}/{n:,}) in {time.time()-t0:.1f}s")
    return fp, ok.astype(bool)


def prep_spec(mz: np.ndarray, it: np.ndarray, prec: float, ad: str, pol: float, ce: float, max_peaks: int = 96):
    keep = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
    mz, it = mz[keep], it[keep]
    if len(mz) < 3:
        return None
    ix = np.argsort(-it, kind="stable")[:max_peaks]
    ix = ix[np.argsort(mz[ix], kind="stable")]
    mz, it = mz[ix], it[ix]
    mx = float(it.max())
    if mx <= 0:
        return None
    it = it / mx
    arr = np.zeros((max_peaks, 4), dtype=np.float16)
    arr[: len(mz), 0] = (mz / 1000.0).astype(np.float16)
    arr[: len(mz), 1] = np.sqrt(it).astype(np.float16)
    arr[: len(mz), 2] = (np.log1p(100.0 * it) / math.log(101.0)).astype(np.float16)
    arr[: len(mz), 3] = ((prec - mz) / 1000.0).astype(np.float16)
    meta = np.array([prec / 1000.0, np.clip(ce, 0.0, 500.0) / 100.0, 1.0 if ce > 0 else 0.0, pol], dtype=np.float32)
    return arr, len(mz), meta, ADDUCT_TO_IX.get(ad, 0)


def unpack_bits_cpu(packed: np.ndarray, idxs: np.ndarray) -> np.ndarray:
    return np.unpackbits(packed[idxs], axis=1).astype(np.float32)


def load_all_sources(scr: Path, cache_dir: Path):
    t0 = time.time()
    pool_dir = scr / "public_datasets/casmi26_v2_pool"
    pm = pd.read_parquet(pool_dir / "pool_meta.parquet", columns=["key", "smiles", "mass"])
    pkeys = pm["key"].astype(str).to_numpy()
    psmis = pm["smiles"].astype(str).to_numpy()
    pmass = pm["mass"].to_numpy(dtype=np.float64)
    key2pid = {k: i for i, k in enumerate(pkeys)}

    nat = pd.read_parquet(scr / "public_datasets/np_knowledge/natural_products.parquet", columns=["ik14"])
    np_k = set(nat["ik14"].dropna().astype(str).str[:14])
    tr_p = scr / "comp_data/train.parquet"
    tr_k = set(pd.read_parquet(tr_p, columns=["inchikey14"])["inchikey14"].dropna().astype(str).str[:14])

    pool_m2, _ = pack_m2_parallel(psmis.tolist(), cache_dir / "pool_m2_packed.npz", tag="pool_m2")

    # Gather ALL spotless external spectra (both in-pool AND brand-new non-pool molecules!)
    ext_records = []  # (k14, smi, nm, dom, (arr, L, meta, ad_ix))
    ext_smi_by_k = {}

    # Source 1: open_ms2_clean (CC0/CC-BY-4.0)
    om_dir = scr / "optA_phase1/open_ms2_clean"
    om = pd.read_parquet(om_dir / "open_ms2_meta.parquet", columns=["inchikey14", "normalized_smiles", "precursor_mz", "exact_mass", "adduct", "ionization_mode", "source"])
    om["row_id"] = np.arange(len(om), dtype=np.int64)
    om = om[~om["source"].fillna("").astype(str).str.contains(OPT_A_BAN) & om["normalized_smiles"].notna()]
    om_off = np.load(om_dir / "open_ms2_offsets.npy", mmap_mode="r")
    om_mz = np.load(om_dir / "open_ms2_mz_flat.npy", mmap_mode="r")
    om_in = np.load(om_dir / "open_ms2_in_flat.npy", mmap_mode="r")
    cnt_om = defaultdict(int)
    for r in om.itertuples(index=False):
        k = str(r.inchikey14)[:14]
        cap = 4 if (k in np_k or k not in tr_k) else 2
        if cnt_om[k] >= cap:
            continue
        s0, s1 = int(om_off[r.row_id]), int(om_off[r.row_id + 1])
        if s1 - s0 < 3:
            continue
        pol = 1.0 if "pos" in str(r.ionization_mode).lower() else -1.0
        ad = str(r.adduct or ("[M+H]+" if pol > 0 else "[M-H]-"))
        nm = float(r.exact_mass) if np.isfinite(r.exact_mass) and r.exact_mass > 20 else float(r.precursor_mz) - 1.007276 * pol
        prec = float(r.precursor_mz) if np.isfinite(r.precursor_mz) and r.precursor_mz > 20 else (nm + 1.007276 * pol)
        ps = prep_spec(np.asarray(om_mz[s0:s1], float), np.asarray(om_in[s0:s1], float), prec, ad, pol, 30.0)
        if ps is not None:
            cnt_om[k] += 1
            ext_smi_by_k.setdefault(k, str(r.normalized_smiles))
            dom = 2 if (k in np_k or k not in tr_k) else 3
            ext_records.append((k, nm, dom, ps))
    log(f"[EXT-1] open_ms2_clean kept {len(ext_records):,} spectra ({len(cnt_om):,} mols) in {time.time()-t0:.1f}s")

    # Source 2: MassBank-Harmonized (MS2-only, Option-A spotless)
    mb_p = scr / "public_datasets/massbank_harmonized/spectra.parquet"
    avail = set(pq.ParquetFile(mb_p).schema_arrow.names)
    mb_cols = [c for c in ("inchikey", "smiles", "exact_mass", "precursor_mz", "adduct", "ion_mode", "mzs", "intensities", "is_casmi_subset", "ms_type", "source", "source_institution", "license") if c in avail]
    mb = pd.read_parquet(mb_p, columns=mb_cols)
    ok = (~mb["is_casmi_subset"].fillna(False).astype(bool)) & mb["smiles"].notna()
    if "ms_type" in mb.columns:
        ok &= (mb["ms_type"].astype(str).str.upper() == "MS2")
    for bc in ("source", "source_institution", "license"):
        if bc in mb.columns:
            ok &= ~mb[bc].fillna("").astype(str).str.contains(OPT_A_BAN)
    mb = mb[ok]
    cnt_mb = defaultdict(int)
    n0 = len(ext_records)
    for r in mb.itertuples(index=False):
        k = str(getattr(r, "inchikey", ""))[:14]
        if len(k) < 14:
            continue
        cap = 4 if (k in np_k or k not in tr_k) else 2
        if cnt_mb[k] >= cap:
            continue
        pol = 1.0 if "pos" in str(r.ion_mode).lower() else -1.0
        ad = str(getattr(r, "adduct", "") or ("[M+H]+" if pol > 0 else "[M-H]-"))
        nm = float(getattr(r, "exact_mass", float("nan")))
        rp = float(getattr(r, "precursor_mz", float("nan")))
        prec = rp if (np.isfinite(rp) and rp > 20) else (nm + 1.007276 * pol)
        if not np.isfinite(nm) or nm <= 20:
            nm = prec - 1.007276 * pol
        ps = prep_spec(np.asarray(r.mzs, float), np.asarray(r.intensities, float), prec, ad, pol, 30.0)
        if ps is not None:
            cnt_mb[k] += 1
            ext_smi_by_k.setdefault(k, str(r.smiles))
            dom = 2 if (k in np_k or k not in tr_k) else 3
            ext_records.append((k, nm, dom, ps))
    log(f"[EXT-2] MassBank-Harmonized added {len(ext_records)-n0:,} spectra ({len(cnt_mb):,} mols)")

    # Source 3: extlib_gnps_full (strict Option-A spotless, 142k brand-new molecules!)
    eg_dir = scr / "public_datasets/extlib_gnps_full"
    eg = pd.read_parquet(eg_dir / "ext_meta.parquet")
    eg["row_id"] = np.arange(len(eg), dtype=np.int64)
    eg_ok = eg["normalized_smiles"].notna()
    for bc in ("source_library", "source_id", "licence"):
        if bc in eg.columns:
            eg_ok &= ~eg[bc].fillna("").astype(str).str.contains(OPT_A_BAN)
    eg = eg[eg_ok]
    eg_mz = np.load(eg_dir / "ext_mz.npy", mmap_mode="r")
    eg_in = np.load(eg_dir / "ext_in.npy", mmap_mode="r")
    cnt_eg = defaultdict(int)
    n0 = len(ext_records)
    for r in eg.itertuples(index=False):
        k = str(r.inchikey14)[:14]
        if len(k) < 14:
            continue
        is_new_np = (k in np_k) or (k not in tr_k and k in key2pid)
        cap = 4 if is_new_np else 1
        if cnt_eg[k] >= cap:
            continue
        pol = 1.0 if int(getattr(r, "ion_mode", 1)) > 0 else -1.0
        ad = str(getattr(r, "adduct", "") or ("[M+H]+" if pol > 0 else "[M-H]-"))
        prec = float(r.precursor_mz)
        nm = prec - 1.007276 * pol
        if not np.isfinite(prec) or prec <= 20:
            continue
        ps = prep_spec(np.asarray(eg_mz[r.row_id], float), np.asarray(eg_in[r.row_id], float), prec, ad, pol, 30.0)
        if ps is not None:
            cnt_eg[k] += 1
            ext_smi_by_k.setdefault(k, str(r.normalized_smiles))
            dom = 2 if is_new_np else 4
            ext_records.append((k, nm, dom, ps))
    log(f"[EXT-3] extlib_gnps_full added {len(ext_records)-n0:,} spectra ({len(cnt_eg):,} mols)")

    # Build unified FP table: [0..N_pool-1] = pool_m2, [N_pool..] = brand-new non-pool external mols!
    extra_ks = sorted(k for k in ext_smi_by_k if k not in key2pid)
    extra_smis = [ext_smi_by_k[k] for k in extra_ks]
    extra_m2, extra_ok = pack_m2_parallel(extra_smis, cache_dir / "extra_ext_m2_packed.npz", tag="extra_m2")
    n_pool = len(pkeys)
    key2uid = dict(key2pid)
    valid_extra_fp = []
    for k, fp_row, ok_b in zip(extra_ks, extra_m2, extra_ok):
        if ok_b:
            key2uid[k] = n_pool + len(valid_extra_fp)
            valid_extra_fp.append(fp_row)
    all_m2 = np.concatenate([pool_m2, np.stack(valid_extra_fp, 0)], axis=0) if valid_extra_fp else pool_m2
    log(f"[FP-TABLE] Unified Morgan-2 table: {all_m2.shape} (pool={n_pool:,} + brand-new non-pool={len(valid_extra_fp):,})")

    # Build HOLDOUT_500 strictly train.parquet-disjoint pool molecules (ALL NPs + random non-NPs = 500)!
    ext_by_k = defaultdict(list)
    for k, nm, dom, ps in ext_records:
        if k in key2pid and k not in tr_k:
            ext_by_k[k].append(ps)
    cand_np, cand_ot = [], []
    for k, sp_l in sorted(ext_by_k.items()):
        pid = key2pid[k]
        nm = float(pmass[pid])
        tol = max(0.005, nm * 10e-6)
        lo = int(np.searchsorted(pmass, nm - tol, "left"))
        hi = int(np.searchsorted(pmass, nm + tol, "right"))
        if hi - lo < 5 or hi - lo > 300:
            continue
        if k in np_k:
            cand_np.append((k, True, sp_l[:6], lo, hi))
        else:
            cand_ot.append((k, False, sp_l[:6], lo, hi))
    rng = np.random.default_rng(2026)
    rng.shuffle(cand_ot)
    holdout_items = cand_np + cand_ot[: max(0, 500 - len(cand_np))]
    holdout_keys = {x[0] for x in holdout_items}
    log(f"[HOLDOUT-500] Built {len(holdout_items)} strictly train-disjoint holdout mols (NPs={len(cand_np)}, other={len(holdout_items)-len(cand_np)})")

    # Load competition train.parquet subsample (NP + timsTOF upweighted, 20% general)
    pf = pq.ParquetFile(tr_p)
    tr_cols = ["inchikey14", "ingest_lib", "ionization_mode", "instrument_type", "adduct", "precursor_mz", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"]
    tr_records = []
    cnt_tr = defaultdict(int)
    rng_tr = np.random.default_rng(42)
    for bt in pf.iter_batches(batch_size=100_000, columns=tr_cols):
        df = bt.to_pandas()
        iks = df["inchikey14"].astype(str).str[:14].to_numpy()
        libs = df["ingest_lib"].astype(str).to_numpy()
        modes = df["ionization_mode"].astype(str).to_numpy()
        insts = df["instrument_type"].astype(str).to_numpy()
        adds = df["adduct"].astype(str).to_numpy()
        precs = df["precursor_mz"].to_numpy(dtype=np.float64)
        ces = df["collision_energy_ev"].to_numpy()
        mzs_l = df["ms2_mzs"].to_numpy()
        its_l = df["ms2_normalized_intensities"].to_numpy()
        for i in range(len(df)):
            k = iks[i]
            pid = key2pid.get(k)
            if pid is None:
                continue
            is_npex = (libs[i] == "enveda-np-examples")
            is_np = (k in np_k) or is_npex
            is_tims = ("timstof" in insts[i].lower())
            cap = 6 if is_npex else (3 if (is_np or is_tims) else 1)
            if cnt_tr[pid] >= cap:
                continue
            if (not is_np) and (not is_tims) and (rng_tr.random() > 0.25):
                continue
            pol = 1.0 if "pos" in modes[i].lower() else -1.0
            ps = prep_spec(np.asarray(mzs_l[i], float), np.asarray(its_l[i], float), float(precs[i]), str(adds[i]), pol, parse_ce(ces[i]))
            if ps is not None:
                cnt_tr[pid] += 1
                dom = 0 if (is_np or is_tims) else 1
                tr_records.append((k, float(pmass[pid]), dom, ps))
    log(f"[TRAIN] Loaded {len(tr_records):,} competition spectra ({len(cnt_tr):,} mols) in {time.time()-t0:.1f}s")
    return dict(
        pkeys=pkeys, pmass=pmass, key2uid=key2uid, all_m2=all_m2,
        holdout_items=holdout_items, holdout_keys=holdout_keys,
        tr_records=tr_records, ext_records=ext_records,
    )


def pack_store(tr_records, ext_records, key2uid, forbid_keys: set) -> dict:
    Xs, Ls, Ms, As, Uids, Masses, Doms = [], [], [], [], [], [], []
    for rec_list in (tr_records, ext_records):
        for k, nm, dom, (arr, L, meta, ad_ix) in rec_list:
            if k in forbid_keys:
                continue
            uid = key2uid.get(k)
            if uid is None:
                continue
            Xs.append(arr); Ls.append(L); Ms.append(meta); As.append(ad_ix)
            Uids.append(uid); Masses.append(nm); Doms.append(dom)
    return dict(
        x=np.stack(Xs, 0),
        length=np.asarray(Ls, dtype=np.int32),
        meta=np.stack(Ms, 0),
        adduct=np.asarray(As, dtype=np.int32),
        uid=np.asarray(Uids, dtype=np.int64),
        mass=np.asarray(Masses, dtype=np.float32),
        domain=np.asarray(Doms, dtype=np.int8),
    )


@torch.inference_mode()
def score_holdout(net: SpectrumCandidateModel, cfg: dict, holdout_items, all_m2: np.ndarray, dev: torch.device) -> list[np.ndarray]:
    net.eval()
    temp = float(cfg["temperature"])
    fp_w = float(cfg["fp_score_weight"])
    nbits = float(cfg["fp_bits"])
    outs = []
    for tk, is_np, specs, lo, hi in holdout_items:
        x = torch.as_tensor(np.stack([s[0].astype(np.float32) for s in specs], 0), device=dev)
        le = torch.as_tensor([s[1] for s in specs], device=dev, dtype=torch.long)
        me = torch.as_tensor(np.stack([s[2] for s in specs], 0), device=dev, dtype=torch.float32)
        ad = torch.as_tensor([s[3] for s in specs], device=dev, dtype=torch.long)
        fp_np = np.unpackbits(all_m2[lo:hi], axis=1).astype(np.float32)
        fp = torch.as_tensor(fp_np, device=dev)
        Z, P = net.encode_spectra(x, le, me, ad)
        M = net.encode_molecules(fp)
        comb = ((Z @ M.T) / temp + fp_w * ((P @ fp.T) / nbits)).mean(0).cpu().numpy()
        outs.append(comb)
    return outs


def eval_scores(score_list, holdout_items, pkeys):
    cas, mrr, h1, cas_np, mrr_np, h1_np = [], [], [], [], [], []
    for sc, (tk, is_np, specs, lo, hi) in zip(score_list, holdout_items):
        ord_i = np.argsort(-sc)[:25]
        iks = [pkeys[lo + j] for j in ord_i]
        pos = (iks.index(tk) + 1) if tk in iks else 999
        cv = 1.0 if pos == 1 else (0.5 if pos <= 5 else (0.25 if pos <= 25 else 0.0))
        mv = 1.0 / pos if pos <= 25 else 0.0
        hv = 1.0 if pos == 1 else 0.0
        cas.append(cv); mrr.append(mv); h1.append(hv)
        if is_np:
            cas_np.append(cv); mrr_np.append(mv); h1_np.append(hv)
    return (float(np.mean(cas)), float(np.mean(mrr)), float(np.mean(h1)),
            float(np.mean(cas_np)), float(np.mean(mrr_np)), float(np.mean(h1_np)))


def blend_score_lists(lists_and_ws):
    n = len(lists_and_ws[0][0])
    out = []
    for i in range(n):
        tot = np.zeros_like(lists_and_ws[0][0][i], dtype=np.float64)
        for lst, w in lists_and_ws:
            s = lst[i].astype(np.float64)
            sd = s.std()
            if sd > 1e-6:
                s = (s - s.mean()) / sd
            tot += w * s
        out.append(tot)
    return out


def train_scorer(
    base_pt: Path, cfg: dict, store: dict, all_m2: np.ndarray, pmass: np.ndarray,
    dev: torch.device, steps: int = 1600, bs: int = 96, n_hard: int = 16,
    lr_max: float = 1.0e-4, seed: int = 2026, tag: str = "x1_f0",
):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    b_obj = torch.load(base_pt, map_location="cpu", weights_only=False)
    base_sd = {k: v.float().clone() for k, v in b_obj["state_dict"].items()}
    net = SpectrumCandidateModel(cfg).to(dev)
    net.load_state_dict(base_sd, strict=True)
    net.train()
    ema_sd = {k: v.clone().to(dev) for k, v in net.state_dict().items()}

    opt = torch.optim.AdamW(net.parameters(), lr=lr_max, weight_decay=0.01)
    use_cuda_amp = (dev.type == "cuda")
    scaler = torch.amp.GradScaler("cuda") if use_cuda_amp else None
    temp = float(cfg["temperature"])
    aux_w = float(cfg["aux_weight"])

    # Domain sampling: 38% comp NP/timsTOF (0), 17% comp general (1), 27% open_ms2/MassBank NP+new (2), 8% open_ms2/MB overlap (3), 10% extlib_gnps brand-new (4)
    d_idx = {d: np.flatnonzero(store["domain"] == d) for d in range(5)}
    dom_probs = [(d, p) for d, p in [(0, 0.38), (1, 0.17), (2, 0.27), (3, 0.08), (4, 0.10)] if len(d_idx[d]) > 0]
    ps = np.array([p for _, p in dom_probs]); ps = ps / ps.sum()
    ds = [d for d, _ in dom_probs]
    log(f"[{tag}] Store size={len(store['uid']):,} | domain counts={[len(d_idx[d]) for d in range(5)]}")

    # Pos weight for 2048-bit Morgan-2 BCE
    u_uids = np.unique(store["uid"])
    samp_u = rng.choice(u_uids, min(30000, len(u_uids)), replace=False)
    cnt = unpack_bits_cpu(all_m2, samp_u).sum(0).astype(np.float64)
    pos_w = torch.tensor(np.clip((len(samp_u) - cnt) / (cnt + 1.0), 1.0, 20.0), device=dev, dtype=torch.float32)

    n_pool = len(pmass)
    t0 = time.time()
    losses = []

    for step in range(1, steps + 1):
        lr = lr_max * (step / 120.0) if step <= 120 else (
            1e-5 + 0.5 * (lr_max - 1e-5) * (1.0 + math.cos(math.pi * (step - 120) / max(1, steps - 120)))
        )
        for g in opt.param_groups:
            g["lr"] = lr

        chosen_rows, chosen_uids = [], set()
        for d, pr in zip(ds, ps):
            k_d = max(1, int(round(bs * pr)))
            cand = rng.choice(d_idx[d], size=k_d * 2, replace=True)
            got = 0
            for r in cand:
                u_i = int(store["uid"][r])
                if u_i not in chosen_uids:
                    chosen_uids.add(u_i); chosen_rows.append(int(r)); got += 1
                    if got >= k_d:
                        break
        rows = np.asarray(chosen_rows[:bs], dtype=np.int64)
        buids = store["uid"][rows]
        bmass = store["mass"][rows]
        B = len(rows)

        # Draw 16 tight mass-window hard negatives from the mass-sorted 710k pool!
        negs = np.empty((B, n_hard), dtype=np.int64)
        for bi in range(B):
            pm = float(bmass[bi])
            u_i = int(buids[bi])
            tol = max(0.015, pm * 20e-6)
            lo = int(np.searchsorted(pmass, pm - tol, "left"))
            hi = int(np.searchsorted(pmass, pm + tol, "right"))
            if hi - lo < n_hard + 8:
                lo = max(0, lo - 48); hi = min(n_pool, hi + 48)
            picked = []
            seen = {u_i}
            for q in rng.integers(lo, hi, size=n_hard * 3 + 8):
                qi = int(q)
                if qi not in seen:
                    seen.add(qi); picked.append(qi)
                    if len(picked) >= n_hard:
                        break
            while len(picked) < n_hard:
                picked.append(int(rng.integers(0, n_pool)))
            negs[bi] = picked[:n_hard]

        x = torch.as_tensor(store["x"][rows].astype(np.float32), device=dev)
        # Light multiplicative intensity jitter matching x1full
        it = (x[:, :, 1].square() * torch.exp(0.08 * torch.randn_like(x[:, :, 1]))).clamp_min(0.0)
        it = it / it.max(dim=1, keepdim=True).values.clamp_min(1e-8)
        x[:, :, 1] = it.sqrt()
        x[:, :, 2] = torch.log1p(100.0 * it) / math.log(101.0)
        lengths = torch.as_tensor(store["length"][rows], device=dev, dtype=torch.long)
        meta = torch.as_tensor(store["meta"][rows], device=dev, dtype=torch.float32)
        adduct = torch.as_tensor(store["adduct"][rows], device=dev, dtype=torch.long)

        fp_pos = torch.as_tensor(unpack_bits_cpu(all_m2, buids), device=dev)
        fp_neg = torch.as_tensor(unpack_bits_cpu(all_m2, negs.reshape(-1)), device=dev)

        opt.zero_grad(set_to_none=True)
        ctx = torch.amp.autocast("cuda", dtype=torch.float16) if use_cuda_amp else torch.enable_grad()
        with ctx:
            z, pred_fp = net.encode_spectra(x, lengths, meta, adduct)
            m_pos = net.encode_molecules(fp_pos)
            m_neg = net.encode_molecules(fp_neg).reshape(B, n_hard, -1)
            pos_logits = (z @ m_pos.T) / temp
            neg_logits = torch.einsum("bd,bkd->bk", z, m_neg) / temp
            dup = torch.as_tensor(np.isin(negs, buids), device=dev)
            neg_logits = neg_logits.masked_fill(dup, -1e4)
            loss_ctr = F.cross_entropy(torch.cat([pos_logits, neg_logits], dim=1), torch.arange(B, device=dev))
            loss_bce = F.binary_cross_entropy_with_logits(pred_fp, fp_pos, pos_weight=pos_w)
            loss = loss_ctr + aux_w * loss_bce

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt); scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

        with torch.no_grad():
            for k, v in net.state_dict().items():
                if v.is_floating_point():
                    ema_sd[k].mul_(0.992).add_(v, alpha=0.008)
                else:
                    ema_sd[k].copy_(v)
        losses.append(float(loss.item()))
        if step % 200 == 0 or step == steps:
            log(f"  [{tag}] step {step:4d}/{steps} | loss={np.mean(losses[-100:]):.4f} lr={lr:.2e} | {time.time()-t0:.1f}s")

    return base_sd, {k: v.float().cpu().clone() for k, v in ema_sd.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", choices=["x1full", "v80"], default="x1full")
    ap.add_argument("--out-name", default="")
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--n-hard", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    scr = Path(args.scratch)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache_dir = out / "_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_stem = args.out_name or (f"scorer_{'x1' if args.base == 'x1full' else 'v80'}_optA")

    dev = torch.device("cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    log(f"=== Option-A Spotless Scorer Trainer ({args.base} -> {out_stem}.pt, steps={args.steps}, n_hard={args.n_hard}) on {dev} ===")

    data = load_all_sources(scr, cache_dir)
    x1_pt = scr / "public_datasets/scorer_x1full/final_model.pt"
    x1_cfg = json.loads((scr / "public_datasets/scorer_x1full/config_used.json").read_text())
    v80_pt = scr / "public_datasets/scorer_v80/casmi_spectrum_model_ours_v80/final_model.pt"
    v80_cfg = json.loads((scr / "public_datasets/scorer_v80/casmi_spectrum_model_ours_v80/config_used.json").read_text())
    init_pt, init_cfg = (x1_pt, x1_cfg) if args.base == "x1full" else (v80_pt, v80_cfg)

    # Precompute v80 & x1full baseline scores on HOLDOUT_500
    net_v80 = SpectrumCandidateModel(v80_cfg).to(dev)
    net_v80.load_state_dict(torch.load(v80_pt, map_location="cpu", weights_only=False)["state_dict"])
    sc_v80 = score_holdout(net_v80, v80_cfg, data["holdout_items"], data["all_m2"], dev)
    del net_v80
    net_x1 = SpectrumCandidateModel(x1_cfg).to(dev)
    net_x1.load_state_dict(torch.load(x1_pt, map_location="cpu", weights_only=False)["state_dict"])
    sc_x1_ref = score_holdout(net_x1, x1_cfg, data["holdout_items"], data["all_m2"], dev)
    del net_x1

    # Fold-0 zero-leakage training (strictly excluding ALL HOLDOUT_500 InChIKey-14s!)
    store_f0 = pack_store(data["tr_records"], data["ext_records"], data["key2uid"], data["holdout_keys"])
    base_sd, ema_f0 = train_scorer(
        init_pt, init_cfg, store_f0, data["all_m2"], data["pmass"], dev,
        steps=args.steps, n_hard=args.n_hard, lr_max=args.lr, seed=args.seed, tag=f"{out_stem}_f0",
    )
    del store_f0; gc.collect()

    net_ev = SpectrumCandidateModel(init_cfg).to(dev)
    best_a, best_obj = 0.0, -1.0
    base_all_mrr, base_np_mrr = 0.0, 0.0
    sweep = []
    for a in (0.0, 0.35, 0.55, 0.75, 0.90, 1.00):
        sd_a = {k: ((1.0 - a) * base_sd[k] + a * ema_f0[k]) if base_sd[k].is_floating_point() else base_sd[k] for k in base_sd}
        net_ev.load_state_dict(sd_a)
        sc_a = score_holdout(net_ev, init_cfg, data["holdout_items"], data["all_m2"], dev)
        c, m, h1, cnp, mnp, h1np = eval_scores(sc_a, data["holdout_items"], data["pkeys"])
        ens_du = eval_scores(blend_score_lists([(sc_v80, 0.40), (sc_a, 0.60)]), data["holdout_items"], data["pkeys"])
        ens_tri = eval_scores(blend_score_lists([(sc_v80, 0.20), (sc_x1_ref, 0.30), (sc_a, 0.50)]), data["holdout_items"], data["pkeys"])
        if a == 0.0:
            base_all_mrr, base_np_mrr = m, mnp
        log(f"  [WiSE a={a:.2f}] SOLO: ALL MRR={m:.4f}(CAS={c:.4f},H1={h1:.3f}) NP MRR={mnp:.4f}(H1={h1np:.3f}) | "
            f"Dual(40/60): ALL={ens_du[1]:.4f} NP={ens_du[4]:.4f} | Tri(20/30/50): ALL={ens_tri[1]:.4f} NP={ens_tri[4]:.4f}")
        sweep.append(dict(a=a, solo_all_mrr=round(m, 4), solo_np_mrr=round(mnp, 4),
                          dual_all_mrr=round(ens_du[1], 4), dual_np_mrr=round(ens_du[4], 4),
                          tri_all_mrr=round(ens_tri[1], 4), tri_np_mrr=round(ens_tri[4], 4)))
        if a > 0.0 and m > base_all_mrr and mnp > base_np_mrr and (m + mnp) > best_obj:
            best_obj = m + mnp
            best_a = a

    report = dict(
        base=args.base, steps=args.steps, n_hard=args.n_hard, lr=args.lr, seed=args.seed,
        holdout_n=len(data["holdout_items"]),
        base_all_mrr=round(base_all_mrr, 4),
        base_np_mrr=round(base_np_mrr, 4),
        best_alpha=best_a,
        sweep=sweep,
        optA_spotless=True,
    )
    if best_a > 0.0:
        log(f"\n=== ZERO-LEAKAGE GATE PASSED! best_alpha={best_a:.2f} -> Training 100%-Data Production {out_stem}.pt ===")
        store_full = pack_store(data["tr_records"], data["ext_records"], data["key2uid"], set())
        base_sd2, ema_full = train_scorer(
            init_pt, init_cfg, store_full, data["all_m2"], data["pmass"], dev,
            steps=args.steps, n_hard=args.n_hard, lr_max=args.lr, seed=args.seed + 100, tag=f"{out_stem}_full",
        )
        win_sd = {k: ((1.0 - best_a) * base_sd2[k] + best_a * ema_full[k]) if base_sd2[k].is_floating_point() else base_sd2[k] for k in base_sd2}
        out_pt = out / f"{out_stem}.pt"
        torch.save(dict(state_dict=win_sd, epoch=210, stage="optA_wise", config=init_cfg, wise_alpha=best_a, optA_spotless=True), out_pt)
        (out / f"{out_stem}_config.json").write_text(json.dumps(init_cfg, indent=2))
        log(f"Saved production {out_pt} ({out_pt.stat().st_size/1e6:.2f} MB, alpha={best_a:.2f})!")
        report["saved"] = str(out_pt.name)
    else:
        log("Zero-leakage gate did not pass both ALL & NP strictly; saving report only.")

    (out / f"{out_stem}_report.json").write_text(json.dumps(report, indent=2))
    log("DONE!")


if __name__ == "__main__":
    main()
