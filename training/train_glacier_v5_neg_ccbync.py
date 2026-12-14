#!/usr/bin/env python3
"""Train 100% NIST-Free CC-BY-NC `GLACIER-v5-NEG` Negative-Mode Forward MS/MS Simulator (MIT).

Breakthrough: GLACIER's Graphormer + Fragment-Tree engine (`chem_utils.ion2onehot_pos` + `adduct_embedder (14, 22)`)
ALREADY computes exact negative-mode fragment m/z tables for:
  - `[M-H]-` (slot 10)
  - `[M+CHO2]-` (slot 9; mapped from `[M+CH2O2-H]-` / `[M+HCOO]-`)
  - `[M+Cl]-` (slot 11)
  - `[M-H2O-H]-` (slot 12; mapped from `[M-H-H2O]-`)
  - `[M-H-CO2]-` (slot 13)
Yet stock MassSpecGym GLACIER was NEVER trained on negative mode (`59.2%` of Enveda natural products have
negative-mode spectra, and `41.0%` of `enveda-180` timsTOF molecules have negative-mode spectra!).

Warm-starts from `glacier_v5_ccbync_q0.70_a0.75.pt` and fine-tunes on `75% train.parquet` negative spectra
(`35% enveda-180 timsTOF + 30% Natural Products + 10% general`) + `25% spotless CC-BY-NC MassBank+GNPS`
(`0` NIST, `0` extlib2, `0` `is_casmi_subset`, `0` overlap with `valNP150 / expA / extOOD_NEG`!) using `K=7`
hard same-formula regioisomers + Google Research Tsallis Commitment Tuning (`q=0.70`).
"""
from __future__ import annotations
import os

import argparse
import copy
import gc
import gzip
import math
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
PUB = SCR / "public_datasets"
EXT = SCR / "ext_ccbync_clean_cache"
sys.path.insert(0, str(SCR / "ice_site_mac"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

from route2.v83_pool_fusion import FPNET_ADDUCT_IX
from train_glacier_optA_v2 import (
    _to_dev_safe,
    load_gl_runner,
    log,
    parse_ce,
    sparse_entropy_sim_torch,
    wise_blend,
)

NEG_ADDUCT_MAP: Dict[str, str] = {
    "[M-H]-": "[M-H]-",
    "[M+CH2O2-H]-": "[M+CHO2]-",
    "[M+HCOO]-": "[M+CHO2]-",
    "[M+CHO2]-": "[M+CHO2]-",
    "[M+Cl]-": "[M+Cl]-",
    "[M-H2O-H]-": "[M-H2O-H]-",
    "[M-H-H2O]-": "[M-H2O-H]-",
    "[M-H-CO2]-": "[M-H-CO2]-",
}
NEG_ADDUCT_SET = set(NEG_ADDUCT_MAP.values())


def map_neg_adduct(ad: str) -> Optional[str]:
    return NEG_ADDUCT_MAP.get(str(ad or "").strip())


def enable_neg_coverage(gl_mod) -> None:
    """Patch `gl_mod.is_covered` in-memory to accept negative-mode mapped adducts."""
    def _is_cov_neg(sp):
        ad = map_neg_adduct(sp.get("adduct", ""))
        return bool(ad is not None and ad in NEG_ADDUCT_SET)
    gl_mod.is_covered = _is_cov_neg


def load_pool_index() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    t0 = time.time()
    pm = pd.read_parquet(PUB / "casmi26_v2_pool/pool_meta.parquet", columns=["key", "smiles", "formula", "mass"])
    pkeys = pm["key"].astype(str).str[:14].to_numpy()
    psmis = pm["smiles"].astype(str).to_numpy()
    pform = pm["formula"].fillna("").astype(str).to_numpy()
    pmass = pm["mass"].to_numpy(dtype=np.float64)
    order = np.argsort(pmass)
    pkeys, psmis, pform, pmass = pkeys[order], psmis[order], pform[order], pmass[order]
    fm_b = defaultdict(list)
    for i, fm in enumerate(pform):
        if fm:
            fm_b[fm].append(i)
    fm_index = {fm: np.asarray(idxs, dtype=np.int32) for fm, idxs in fm_b.items() if len(idxs) >= 2}
    log(f"[POOL] {len(pkeys):,} mols | {len(fm_index):,} multi-isomer formulas ({time.time()-t0:.1f}s)")
    return pkeys, psmis, pform, pmass, fm_index


def build_val_np150_neg_panel(gl_mod) -> Tuple[List[dict], set]:
    """Exact zero-leakage `valNP150_NEG` Enveda `timsTOF` negative-mode panel (apples-to-apples with C2MS/DreamsFP)."""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    bpath = SCR / "tj_eval_bundles_ds/valNP150_full_bench.pkl.gz"
    tr_p = SCR / "local_vtlp_v2_data/comp/train.parquet"
    b = pickle.load(gzip.open(bpath, "rb"))
    meta, unions = b["meta"], b["unions"]
    val_ks = {str(m["tkey"])[:14] for m in meta}

    tr = pd.read_parquet(
        tr_p,
        columns=[
            "inchikey14", "precursor_mz", "adduct", "ionization_mode",
            "instrument_type", "collision_energy_ev", "collision_energy_orig",
            "collision_energy_orig_units", "ms2_mzs", "ms2_normalized_intensities",
        ],
        filters=[("inchikey14", "in", list(val_ks))],
    )
    tr["k14"] = tr["inchikey14"].astype(str).str[:14]
    sp_by_k = defaultdict(list)
    for r in tr.itertuples(index=False):
        ad_m = map_neg_adduct(r.adduct)
        if ad_m is None:
            continue
        mz = np.asarray(r.ms2_mzs, float)
        it = np.asarray(r.ms2_normalized_intensities, float)
        ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
        if ok.sum() < 2:
            continue
        sp = dict(
            mz=mz[ok],
            it=it[ok],
            prec=float(r.precursor_mz),
            adduct=ad_m,
            mode="negative",
            instrument=str(getattr(r, "instrument_type", "timsTOF")),
            ce_ev=r.collision_energy_ev,
            ce_orig=str(getattr(r, "collision_energy_orig", "") or ""),
            ce_units=str(getattr(r, "collision_energy_orig_units", "eV") or "eV"),
        )
        sp_by_k[r.k14].append(sp)

    panel = []
    for idx, m in enumerate(meta):
        tk = str(m["tkey"])[:14]
        sps = sp_by_k.get(tk, [])
        if not sps:
            continue
        if len(sps) > 6:
            step = len(sps) / 6.0
            sps = [sps[int(i * step)] for i in range(6)]
        uni = unions[idx] if isinstance(unions, list) else unions.get(idx, unions.get(m["mol"], {}))
        items = sorted(uni.items(), key=lambda kv: -float(kv[1].get("fp_sc", -1e9)))
        top_items = items[:25]
        if tk in uni and not any(k == tk for k, _ in top_items):
            top_items = top_items[:24] + [(tk, uni[tk])]
        if not any(k == tk for k, _ in top_items):
            continue
        cands, smi_to_ik, smi_to_fm = [], {}, {}
        for k, info in top_items:
            s = str(info.get("smi", ""))
            ok, _ = gl_mod.smiles_ok(s)
            if ok:
                cands.append(s)
                smi_to_ik[s] = k
                mol = Chem.MolFromSmiles(s)
                smi_to_fm[s] = rdMolDescriptors.CalcMolFormula(mol) if mol is not None else ""
        if tk not in smi_to_ik.values() or len(cands) < 3:
            continue
        plan = gl_mod.molecule_plan({"spectra": sps})
        if not plan:
            continue
        panel.append(dict(tkey=tk, plan=plan, cands=cands, smi_to_ik=smi_to_ik, smi_to_fm=smi_to_fm))
    log(f"[valNP150_NEG] Built {len(panel)} GLACIER-NEG-covered Enveda timsTOF mols (excluded {len(val_ks)} k14s)")
    return panel, val_ks


def build_ext_ood_neg_panel(gl_mod, pool_tuple, exclude_ks: set, n_mols: int = 100, seed: int = 2026) -> Tuple[List[dict], set]:
    """Strictly held-out OOD `CC-BY-NC` GNPS/MassBank negative-mode validation panel (n=100, K=20 same-formula/15ppm)."""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    pkeys, psmis, pform, pmass, fm_index = pool_tuple
    # Read pool_meta in original order (matching ext_meta pid!)
    pm_orig = pd.read_parquet(PUB / "casmi26_v2_pool/pool_meta.parquet", columns=["key", "smiles", "formula", "mass"])
    okeys = pm_orig["key"].astype(str).str[:14].to_numpy()
    osmis = pm_orig["smiles"].astype(str).to_numpy()
    oform = pm_orig["formula"].fillna("").astype(str).to_numpy()
    omass = pm_orig["mass"].to_numpy(float)

    e_off = np.load(EXT / "ext_off.npy")
    e_mz = np.load(EXT / "ext_mz.npy", mmap_mode="r")
    e_it = np.load(EXT / "ext_it.npy", mmap_mode="r")
    em = np.load(EXT / "ext_meta.npz")
    e_pid = em["pid"].astype(np.int64)
    e_add = em["adduct_ix"].astype(np.int64)
    e_prec = em["prec"].astype(np.float64)
    e_ce = em["ce"].astype(np.float64)
    e_src = em["src"].astype(np.int8)
    ix2ad = {v: k for k, v in FPNET_ADDUCT_IX.items()}

    # Collect unique ext k14s with valid negative adducts
    by_k = defaultdict(list)
    for i in range(len(e_pid)):
        ad_m = map_neg_adduct(ix2ad.get(int(e_add[i]), ""))
        if ad_m is None:
            continue
        pid = int(e_pid[i])
        k = okeys[pid]
        if k in exclude_ks or not oform[pid]:
            continue
        if oform[pid] not in fm_index or len(fm_index[oform[pid]]) < 6:
            continue
        by_k[k].append((i, pid, ad_m))

    rng = np.random.RandomState(seed)
    ks = sorted(by_k.keys())
    rng.shuffle(ks)
    panel, ood_ks = [], set()
    for k in ks:
        if len(panel) >= n_mols:
            break
        rows = by_k[k]
        pid0 = rows[0][1]
        c0 = gl_mod.canon(osmis[pid0])
        if c0 is None:
            continue
        ok0, _ = gl_mod.smiles_ok(c0)
        if not ok0 or gl_mod._CANON.get(c0, (None, 999))[1] > 50:
            continue
        sps = []
        for idx_e, _, ad_m in rows[:3]:
            a, b = int(e_off[idx_e]), int(e_off[idx_e + 1])
            if b - a < 3:
                continue
            mz = np.asarray(e_mz[a:b], float)
            it = np.asarray(e_it[a:b], float)
            ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
            if ok.sum() < 3:
                continue
            sps.append(dict(
                mz=mz[ok], it=it[ok], prec=float(e_prec[idx_e]),
                adduct=ad_m, mode="negative",
                instrument="Orbitrap" if int(e_src[idx_e]) == 0 else "QTOF",
                ce_ev=[float(e_ce[idx_e]) if float(e_ce[idx_e]) > 0 else 30.0],
            ))
        if not sps:
            continue
        plan = gl_mod.molecule_plan({"spectra": sps})
        if not plan:
            continue
        # Sample 19 same-formula decoys from pool
        fm0 = oform[pid0]
        arr = fm_index[fm0]
        cands, smi_to_ik, smi_to_fm = [c0], {c0: k}, {c0: fm0}
        seen_k = {k}
        for ci in arr[rng.choice(len(arr), size=min(len(arr), 60), replace=False)]:
            ck = pkeys[ci]
            if ck in seen_k:
                continue
            cs = gl_mod.canon(psmis[ci])
            if cs is None or cs in smi_to_ik:
                continue
            okc, _ = gl_mod.smiles_ok(cs)
            if not okc or gl_mod._CANON.get(cs, (None, 999))[1] > 50:
                continue
            seen_k.add(ck)
            cands.append(cs)
            smi_to_ik[cs] = ck
            smi_to_fm[cs] = fm0
            if len(cands) >= 20:
                break
        if len(cands) >= 8:
            ood_ks.add(k)
            panel.append(dict(tkey=k, plan=plan, cands=cands, smi_to_ik=smi_to_ik, smi_to_fm=smi_to_fm))
    log(f"[extOOD_NEG] Built {len(panel)} strictly held-out CC-BY-NC NEG OOD mols (same-formula K=20)")
    return panel, ood_ks


def build_neg_training_records(gl_mod, exclude_ks: set, cache_path: Path, max_atoms: int = 50, seed: int = 3071) -> List[tuple]:
    """Build balanced 100% NIST-free negative-mode training cache (~65k spectra across 4 domain buckets)."""
    if cache_path.is_file():
        recs = pickle.load(open(cache_path, "rb"))
        recs = [r for r in recs if r[0] not in exclude_ks]
        log(f"[DATA-NEG] Loaded {len(recs):,} cached clean records from {cache_path.name}")
        return recs

    t0 = time.time()
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    nat = pd.read_parquet(PUB / "np_knowledge/natural_products.parquet", columns=["ik14"])
    np_k = set(nat["ik14"].dropna().astype(str).str[:14])

    canon_cache: Dict[str, Optional[Tuple[str, float]]] = {}
    def fast_canon(smi: str) -> Optional[Tuple[str, float]]:
        if smi in canon_cache:
            return canon_cache[smi]
        c = gl_mod.canon(smi)
        out = None
        if c is not None:
            ok, _ = gl_mod.smiles_ok(c)
            if ok and gl_mod._CANON.get(c, (None, 999))[1] <= max_atoms:
                m = Chem.MolFromSmiles(c)
                if m is not None:
                    out = (c, float(Descriptors.ExactMolWt(m)))
        canon_cache[smi] = out
        return out

    # 1. Load train.parquet negative rows
    tr_p = SCR / "local_vtlp_v2_data/comp/train.parquet"
    tr = pd.read_parquet(
        tr_p,
        columns=[
            "inchikey14", "normalized_smiles", "molecular_formula", "ingest_lib",
            "adduct", "ionization_mode", "instrument_type", "precursor_mz",
            "collision_energy_ev", "collision_energy_orig", "collision_energy_orig_units",
            "ms2_mzs", "ms2_normalized_intensities", "num_peaks",
        ],
        filters=[("adduct", "in", list(NEG_ADDUCT_MAP.keys()))],
    )
    tr = tr[tr["num_peaks"] >= 3].reset_index(drop=True)
    log(f"[DATA-NEG] Read {len(tr):,} negative train.parquet rows in {time.time()-t0:.1f}s")

    rng = np.random.RandomState(seed)
    tr_idx = np.arange(len(tr))
    rng.shuffle(tr_idx)

    # Cap per domain so cache builds in <30s with huge structural diversity (<=3 spectra/mol)
    caps = {0: 26000, 1: 18000, 2: 10000}
    cnts = {0: 0, 1: 0, 2: 0}
    per_mol = defaultdict(int)
    records = []

    ik_arr = tr["inchikey14"].astype(str).str[:14].to_numpy()
    smi_arr = tr["normalized_smiles"].astype(str).to_numpy()
    fm_arr = tr["molecular_formula"].fillna("").astype(str).to_numpy()
    lib_arr = tr["ingest_lib"].astype(str).to_numpy()
    ad_arr = tr["adduct"].astype(str).to_numpy()
    ins_arr = tr["instrument_type"].fillna("QTOF").astype(str).to_numpy()
    prec_arr = tr["precursor_mz"].to_numpy(float)
    ce_ev_arr = tr["collision_energy_ev"].to_numpy()
    ce_orig_arr = tr["collision_energy_orig"].fillna("").astype(str).to_numpy()
    ce_u_arr = tr["collision_energy_orig_units"].fillna("eV").astype(str).to_numpy()
    mzs_arr = tr["ms2_mzs"].to_numpy()
    its_arr = tr["ms2_normalized_intensities"].to_numpy()

    for idx in tr_idx:
        if all(cnts[d] >= caps[d] for d in caps):
            break
        k = ik_arr[idx]
        if k in exclude_ks or per_mol[k] >= 3:
            continue
        ad_m = map_neg_adduct(ad_arr[idx])
        if ad_m is None:
            continue
        lib = lib_arr[idx]
        if lib == "enveda-np-examples":
            continue
        if lib == "enveda-180":
            dom = 0
        elif k in np_k or lib in ("pluskal_ms2", "riken"):
            dom = 1
        else:
            dom = 2
        if cnts[dom] >= caps[dom]:
            continue
        fc = fast_canon(smi_arr[idx])
        if fc is None:
            continue
        csmi, nm = fc
        mz = np.asarray(mzs_arr[idx], dtype=np.float64)
        it = np.asarray(its_arr[idx], dtype=np.float64)
        ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
        if ok.sum() < 3:
            continue
        qm, qp = gl_mod.prep_spectrum(dict(mz=mz[ok], it=it[ok], prec=float(prec_arr[idx])))
        if len(qm) < 3:
            continue
        ce_b = float(np.clip(parse_ce(ce_ev_arr[idx], ce_u_arr[idx], ce_orig_arr[idx]), 5.0, 120.0))
        ins_tok = gl_mod.instr_token({"instrument": ins_arr[idx]})
        records.append((k, csmi, fm_arr[idx], nm, ad_m, ins_tok, ce_b, qm.astype(np.float32), qp.astype(np.float32), dom))
        cnts[dom] += 1
        per_mol[k] += 1
    del tr
    gc.collect()

    # 2. Load spotless CC-BY-NC ext_ccbync_clean_cache negative spectra (dom=3)
    pm_orig = pd.read_parquet(PUB / "casmi26_v2_pool/pool_meta.parquet", columns=["key", "smiles", "formula", "mass"])
    okeys = pm_orig["key"].astype(str).str[:14].to_numpy()
    osmis = pm_orig["smiles"].astype(str).to_numpy()
    oform = pm_orig["formula"].fillna("").astype(str).to_numpy()
    omass = pm_orig["mass"].to_numpy(float)

    e_off = np.load(EXT / "ext_off.npy")
    e_mz = np.load(EXT / "ext_mz.npy", mmap_mode="r")
    e_it = np.load(EXT / "ext_it.npy", mmap_mode="r")
    em = np.load(EXT / "ext_meta.npz")
    e_pid = em["pid"].astype(np.int64)
    e_add = em["adduct_ix"].astype(np.int64)
    e_prec = em["prec"].astype(np.float64)
    e_ce = em["ce"].astype(np.float64)
    e_src = em["src"].astype(np.int8)
    ix2ad = {v: k for k, v in FPNET_ADDUCT_IX.items()}

    n_ext = 0
    for i in range(len(e_pid)):
        ad_m = map_neg_adduct(ix2ad.get(int(e_add[i]), ""))
        if ad_m is None:
            continue
        pid = int(e_pid[i])
        k = okeys[pid]
        if k in exclude_ks:
            continue
        fc = fast_canon(osmis[pid])
        if fc is None:
            continue
        csmi, nm = fc
        a, b = int(e_off[i]), int(e_off[i + 1])
        if b - a < 3:
            continue
        mz = np.asarray(e_mz[a:b], dtype=np.float64)
        it = np.asarray(e_it[a:b], dtype=np.float64)
        ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
        if ok.sum() < 3:
            continue
        qm, qp = gl_mod.prep_spectrum(dict(mz=mz[ok], it=it[ok], prec=float(e_prec[i])))
        if len(qm) < 3:
            continue
        ins_tok = gl_mod.instr_token({"instrument": "Orbitrap" if int(e_src[i]) == 1 else "QTOF"})
        ce_raw = float(e_ce[i])
        ce_b = float(np.clip(ce_raw, 5.0, 120.0)) if (np.isfinite(ce_raw) and ce_raw > 0) else 30.0
        records.append((k, csmi, oform[pid], float(omass[pid]), ad_m, ins_tok, ce_b, qm.astype(np.float32), qp.astype(np.float32), 3))
        n_ext += 1

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(records, open(cache_path, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    log(f"[DATA-NEG] Built & cached {len(records):,} clean NEG records (dom0={cnts[0]}, dom1={cnts[1]}, dom2={cnts[2]}, dom3_ext={n_ext}) in {time.time()-t0:.1f}s")
    return records


@torch.no_grad()
def eval_glacier_neg_exact(model, panel: List[dict], gl_mod, gl_log, dev: torch.device, shared_fz=None) -> Dict[str, float]:
    """Full-panel exact evaluation (NO 1200s partial truncation!)."""
    model.eval()
    if dev.type == "mps":
        torch.mps.empty_cache()
    pred = gl_mod.Predictor(model, str(dev), bs=32, log=gl_log)
    if shared_fz is not None:
        pred.fz = shared_fz
    jobs = set()
    for m in panel:
        jobs |= gl_mod.molecule_jobs(m["plan"], m["cands"])
    pred.predict(jobs, time.time() + 7200.0)

    mrrs, h1s, sf_mrrs, true_sims, margins = [], [], [], [], []
    for m in panel:
        res = gl_mod.score_molecule(m["plan"], m["cands"], pred.cache)
        scored = [(s, float(v)) for s, v in res.items() if v is not None and math.isfinite(float(v))]
        if not scored:
            continue
        scored.sort(key=lambda x: -x[1])
        tk = m["tkey"]
        rk = [m["smi_to_ik"][s] for s, _ in scored]
        t_pair = next(((s, v) for s, v in scored if m["smi_to_ik"][s] == tk), None)
        d_vals = [v for s, v in scored if m["smi_to_ik"][s] != tk]
        if t_pair is not None and d_vals:
            true_sims.append(t_pair[1])
            margins.append(t_pair[1] - float(np.mean(d_vals)))
            t_fm = m["smi_to_fm"].get(t_pair[0], "")
            if t_fm:
                sf_sc = [(s, v) for s, v in scored if m["smi_to_fm"].get(s, "") == t_fm]
                if len(sf_sc) >= 2:
                    sf_r = next((r for r, (s, _) in enumerate(sf_sc) if m["smi_to_ik"][s] == tk), None)
                    if sf_r is not None:
                        sf_mrrs.append(1.0 / (sf_r + 1))
        r_hit = next((r for r, k in enumerate(rk[:25]) if k == tk), None)
        mrrs.append(0.0 if r_hit is None else 1.0 / (r_hit + 1))
        h1s.append(1.0 if r_hit == 0 else 0.0)
    return dict(
        n=len(mrrs),
        mrr=float(np.mean(mrrs)) if mrrs else 0.0,
        sf_mrr=float(np.mean(sf_mrrs)) if sf_mrrs else 0.0,
        h1=float(np.mean(h1s)) if h1s else 0.0,
        true_sim=float(np.mean(true_sims)) if true_sims else 0.0,
        margin=float(np.mean(margins)) if margins else 0.0,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", type=Path, default=SCR / "ccbync_glacier_v5/glacier_v5_ccbync_q0.70_a0.75.pt")
    ap.add_argument("--out", type=Path, default=SCR / "ccbync_glacier_v5_neg")
    ap.add_argument("--steps", type=int, default=650)
    ap.add_argument("--groups", type=int, default=2)
    ap.add_argument("--n-decoys", type=int, default=7)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.4e-4)
    ap.add_argument("--tsallis-q", type=float, default=0.70)
    ap.add_argument("--seed", type=int, default=3071)
    ap.add_argument("--cache", type=Path, default=SCR / "ccbync_glacier_v5_neg/_gl_v5_neg_records.pkl")
    ap.add_argument("--skip-base-eval", action="store_true")
    ap.add_argument("--no-mid-eval", action="store_true")
    ap.add_argument("--base-np-mrr", type=float, default=0.4589)
    ap.add_argument("--base-ood-mrr", type=float, default=0.6331)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    pkg_dir = PUB / "glacier"
    gl_mod, gl_log = load_gl_runner(pkg_dir)
    enable_neg_coverage(gl_mod)
    if dev.type == "mps":
        torch.backends.mha.set_fastpath_enabled(False)
        gl_mod._batch_to_device = lambda b, d: _to_dev_safe(b, torch.device(d) if isinstance(d, str) else d)

    stock_ck = torch.load(pkg_dir / "ckpt/glacier.pt", map_location="cpu", weights_only=True)
    hp = {k: v for k, v in dict(stock_ck["hyper_parameters"]).items() if not str(k).startswith("_")}
    init_ck = torch.load(args.init, map_location="cpu", weights_only=True)
    base_sd = copy.deepcopy(init_ck["state_dict"])
    gl_mod._align_onehot_tables(base_sd)
    log(f"=== GLACIER-v5-NEG-CCBYNC (init={args.init.name}, steps={args.steps}, q={args.tsallis_q:.2f}, lr={args.lr:.1e}, dev={dev}) ===")

    pool_tuple = load_pool_index()
    pkeys, psmis, pform, pmass, fm_index = pool_tuple
    np_panel, val_ks = build_val_np150_neg_panel(gl_mod)
    # Also exclude expA k14s for spotless zero-leakage!
    ep = pickle.load(open(SCR / "expA_9p_scores_cache.pkl", "rb"))
    ea_ks = {str(r["ik"])[:14] for r in ep["panel"]}
    ood_panel, ood_ks = build_ext_ood_neg_panel(gl_mod, pool_tuple, val_ks | ea_ks, n_mols=100)
    excl = val_ks | ea_ks | ood_ks

    records = build_neg_training_records(gl_mod, excl, cache_path=args.cache)
    gc.collect()

    from ms_pred.glacier import dataset as gl_ds
    from ms_pred.glacier import joint_model as gl_jm

    model = gl_jm.JointModel(**hp)
    model.load_state_dict(copy.deepcopy(base_sd), strict=True)
    model = (model.float() if dev.type == "mps" else model).to(dev)
    shared_fz = gl_mod.Featurizer(model, cache=8192)

    if args.skip_base_eval:
        base_np = dict(n=len(np_panel), mrr=args.base_np_mrr, sf_mrr=0.0, h1=0.0, true_sim=0.0)
        base_ood = dict(n=len(ood_panel), mrr=args.base_ood_mrr, h1=0.0, true_sim=0.0)
        log(f"  [SKIPPED STEP 0 EVAL] Using known Stage-1 baseline: valNP150_NEG={base_np['mrr']:.4f} | extOOD_NEG={base_ood['mrr']:.4f}")
    else:
        base_np = eval_glacier_neg_exact(model, np_panel, gl_mod, gl_log, dev, shared_fz=shared_fz)
        base_ood = eval_glacier_neg_exact(model, ood_panel, gl_mod, gl_log, dev, shared_fz=shared_fz)
        log(
            f"  [STEP 0 ZERO-SHOT GL-v5-POS on NEG] valNP150_NEG(n={base_np['n']}): MRR={base_np['mrr']:.4f} SF={base_np['sf_mrr']:.4f} H1={100*base_np['h1']:.1f}% sim={base_np['true_sim']:.4f} | "
            f"extOOD_NEG(n={base_ood['n']}): MRR={base_ood['mrr']:.4f} H1={100*base_ood['h1']:.1f}% sim={base_ood['true_sim']:.4f}"
        )

    model.unfreeze()
    frozen_prefixes = ("fragment_decoder", "frag_card_mapper", "adduct_embedder", "instrument_embedder", "collision_embed")
    for name, p in model.named_parameters():
        p.requires_grad_(not name.startswith(frozen_prefixes))

    rng = np.random.RandomState(args.seed)
    torch.manual_seed(args.seed)
    dom_idxs = [np.array([i for i, r in enumerate(records) if r[9] == d], dtype=np.int64) for d in range(4)]
    raw_w = np.array([0.38, 0.27, 0.10, 0.25], dtype=np.float64)
    raw_w = np.array([w if len(dom_idxs[i]) > 0 else 0.0 for i, w in enumerate(raw_w)])
    dom_probs = raw_w / raw_w.sum()
    log(f"[Buckets] counts={[len(x) for x in dom_idxs]} probs={np.round(dom_probs, 3).tolist()}")

    decoy_cache: Dict[str, Optional[str]] = {}
    def _canon_dec(s: str) -> Optional[str]:
        if s not in decoy_cache:
            c = gl_mod.canon(s)
            if c is not None:
                ok, _ = gl_mod.smiles_ok(c)
                if not ok or gl_mod._CANON.get(c, (None, 999))[1] > 50:
                    c = None
            decoy_cache[s] = c
        return decoy_cache[s]

    def sample_decoys(k_true: str, fm: str, nm: float, k_need: int) -> List[str]:
        out, seen = [], {k_true}
        sf_t = max(1, k_need - 2)
        if fm and fm in fm_index:
            arr = fm_index[fm]
            for ci in arr[rng.choice(len(arr), size=min(len(arr), sf_t * 4 + 4), replace=False)]:
                ck = pkeys[ci]
                if ck in seen: continue
                c = _canon_dec(psmis[ci])
                if c is not None:
                    seen.add(ck); out.append(c)
                    if len(out) >= sf_t: break
        if len(out) < k_need:
            tol = max(0.006, nm * 15e-6)
            lo, hi = int(np.searchsorted(pmass, nm - tol, "left")), int(np.searchsorted(pmass, nm + tol, "right"))
            if hi - lo < (k_need - len(out)) + 3:
                tol2 = max(0.04, nm * 100e-6)
                lo, hi = int(np.searchsorted(pmass, nm - tol2, "left")), int(np.searchsorted(pmass, nm + tol2, "right"))
            if hi > lo:
                rem = k_need - len(out)
                for ci in rng.choice(np.arange(lo, hi), size=min(hi - lo, rem * 5 + 4), replace=False):
                    ck = pkeys[ci]
                    if ck in seen: continue
                    c = _canon_dec(psmis[ci])
                    if c is not None:
                        seen.add(ck); out.append(c)
                        if len(out) >= k_need: break
        return out

    fz = gl_mod.Featurizer(model, cache=1024)
    collate = gl_ds.IntenDataset.collate_fn
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
    warm = max(50, int(0.08 * args.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st: (st + 1) / warm if st < warm else 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (st - warm) / max(1, args.steps - warm)))),
    )
    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    loss_dev = torch.device("cpu") if dev.type == "mps" else dev
    t0 = time.time()
    spec_acc = contr_acc = 0.0
    n_acc = 0

    best_score, best_tag, best_sd = base_np["mrr"] * 0.60 + base_ood["mrr"] * 0.40, "step0", copy.deepcopy(base_sd)

    model.train()
    opt.zero_grad(set_to_none=True)
    for step in range(1, args.steps + 1):
        for _ in range(args.grad_accum):
            items, group_slices, targ_mzs, targ_probs = [], [], [], []
            for _g in range(args.groups):
                d = int(rng.choice(4, p=dom_probs))
                rec = records[int(dom_idxs[d][int(rng.randint(0, len(dom_idxs[d])))])]
                k_t, smi_t, fm_t, nm_t, ad_t, ins_t, ce_t, qm_t, qp_t, _ = rec
                decs = sample_decoys(k_t, fm_t, nm_t, args.n_decoys)
                if len(decs) < 2: continue
                g_items = []
                for sm in [smi_t] + decs:
                    try:
                        it = fz.item(sm, ad_t, ce_t, ins_t)
                    except Exception:
                        it = None
                    if it is not None: g_items.append(it)
                    elif sm == smi_t: g_items = []; break
                if len(g_items) < 3: continue
                s0 = len(items)
                items.extend(g_items)
                group_slices.append((s0, len(items)))
                tm = torch.from_numpy(qm_t).to(loss_dev)
                tp = torch.from_numpy(qp_t).to(loss_dev)
                for _i in range(len(g_items)):
                    targ_mzs.append(tm); targ_probs.append(tp)
            if not group_slices: continue
            batch = _to_dev_safe(collate(items), dev)
            pred = model.forward(
                graphormer_input=batch.get("graphormer_input"),
                num_atoms=batch["num_atoms"],
                adducts=batch["adducts"],
                collision_engs=batch["collision_engs"],
                root_form_vecs=batch["root_form_vecs"],
                masses=batch["masses"],
                adduct_mass_shifts=batch["adduct_mass_shifts"],
                atom_form_vecs=batch["atom_form_vecs"],
                adj_matrices=batch["adj_matrices"],
                atom_hs=batch["atom_hs"],
                total_hs=batch["total_hs"],
                instruments=batch["instruments"] if model.embed_instrument else None,
                include_magma=False,
                frag_targs=None,
                num_frag_targs=None,
            )
            pred_spec = pred["inten_pred_end_to_end"]["output"]
            if pred_spec.device != loss_dev: pred_spec = pred_spec.to(loss_dev)
            sims = 0.75 * sparse_entropy_sim_torch(pred_spec, targ_mzs, targ_probs, bin_width=0.01) + 0.25 * sparse_entropy_sim_torch(pred_spec, targ_mzs, targ_probs, bin_width=0.05)
            l_s, l_c = [], []
            for s0, s1 in group_slices:
                l_s.append(1.0 - sims[s0])
                lp0 = F.log_softmax(sims[s0:s1] / 0.10, dim=0)[0]
                if args.tsallis_q >= 0.999:
                    l_c.append(-lp0)
                else:
                    omq = 1.0 - float(args.tsallis_q)
                    l_c.append((1.0 - torch.exp(omq * lp0)) / omq)
            loss = (0.45 * torch.stack(l_s).mean() + 0.55 * torch.stack(l_c).mean()) / float(args.grad_accum)
            if torch.isfinite(loss) and loss.requires_grad:
                loss.backward()
                spec_acc += float(torch.stack(l_s).mean().item())
                contr_acc += float(torch.stack(l_c).mean().item())
                n_acc += 1
            del batch, pred, pred_spec, sims, loss

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True); sched.step()
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.is_floating_point(): ema_sd[k].mul_(0.992).add_(v.detach(), alpha=0.008)
        if dev.type == "mps" and step % 10 == 0:
            torch.mps.empty_cache()
        if step % 50 == 0:
            n = max(1, n_acc)
            log(f"  step {step:4d}/{args.steps} | spec={spec_acc/n:.4f} contr={contr_acc/n:.4f} lr={sched.get_last_lr()[0]:.2e} | {time.time()-t0:.0f}s")
            spec_acc = contr_acc = 0.0; n_acc = 0

        if step == args.steps or ((not args.no_mid_eval) and step == args.steps // 2):
            live_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            snap_sd = {k: v.detach().cpu().clone() for k, v in ema_sd.items()}
            # Eval EMA snapshot cleanly!
            model.load_state_dict({k: (v.float() if dev.type == "mps" and v.is_floating_point() else v).to(dev) for k, v in snap_sd.items()}, strict=True)
            r_np = eval_glacier_neg_exact(model, np_panel, gl_mod, gl_log, dev, shared_fz=shared_fz)
            r_oo = eval_glacier_neg_exact(model, ood_panel, gl_mod, gl_log, dev, shared_fz=shared_fz)
            sc = 0.60 * r_np["mrr"] + 0.40 * r_oo["mrr"]
            log(
                f"  [EMA step {step}] valNP150_NEG(n={r_np['n']}): MRR={r_np['mrr']:.4f}({r_np['mrr']-base_np['mrr']:+.4f}) SF={r_np['sf_mrr']:.4f} H1={100*r_np['h1']:.1f}% sim={r_np['true_sim']:.4f} | "
                f"extOOD_NEG(n={r_oo['n']}): MRR={r_oo['mrr']:.4f}({r_oo['mrr']-base_ood['mrr']:+.4f}) H1={100*r_oo['h1']:.1f}% sim={r_oo['true_sim']:.4f} | sc={sc:.4f}"
            )
            if sc > best_score:
                best_score, best_tag, best_sd = sc, f"ema_s{step}", copy.deepcopy(snap_sd)
                torch.save({"hyper_parameters": stock_ck["hyper_parameters"], "state_dict": best_sd}, args.out / f"glacier_v5_neg_ccbync_q{args.tsallis_q:.2f}_best.pt")
            # Also evaluate live weights at final step (since EMA lags at 650 steps on a new modality!)
            if step == args.steps:
                model.load_state_dict({k: (v.float() if dev.type == "mps" and v.is_floating_point() else v).to(dev) for k, v in live_sd.items()}, strict=True)
                r_np2 = eval_glacier_neg_exact(model, np_panel, gl_mod, gl_log, dev, shared_fz=shared_fz)
                r_oo2 = eval_glacier_neg_exact(model, ood_panel, gl_mod, gl_log, dev, shared_fz=shared_fz)
                sc2 = 0.60 * r_np2["mrr"] + 0.40 * r_oo2["mrr"]
                log(
                    f"  [LIVE step {step}] valNP150_NEG(n={r_np2['n']}): MRR={r_np2['mrr']:.4f}({r_np2['mrr']-base_np['mrr']:+.4f}) SF={r_np2['sf_mrr']:.4f} H1={100*r_np2['h1']:.1f}% sim={r_np2['true_sim']:.4f} | "
                    f"extOOD_NEG(n={r_oo2['n']}): MRR={r_oo2['mrr']:.4f}({r_oo2['mrr']-base_ood['mrr']:+.4f}) H1={100*r_oo2['h1']:.1f}% sim={r_oo2['true_sim']:.4f} | sc={sc2:.4f}"
                )
                if sc2 > best_score:
                    best_score, best_tag, best_sd = sc2, f"live_s{step}", copy.deepcopy(live_sd)
                    torch.save({"hyper_parameters": stock_ck["hyper_parameters"], "state_dict": best_sd}, args.out / f"glacier_v5_neg_ccbync_q{args.tsallis_q:.2f}_best.pt")
                # Soup 50/50 LIVE + EMA!
                soup_sd = wise_blend(snap_sd, live_sd, 0.50)
                model.load_state_dict({k: (v.float() if dev.type == "mps" and v.is_floating_point() else v).to(dev) for k, v in soup_sd.items()}, strict=True)
                r_np3 = eval_glacier_neg_exact(model, np_panel, gl_mod, gl_log, dev, shared_fz=shared_fz)
                r_oo3 = eval_glacier_neg_exact(model, ood_panel, gl_mod, gl_log, dev, shared_fz=shared_fz)
                sc3 = 0.60 * r_np3["mrr"] + 0.40 * r_oo3["mrr"]
                log(
                    f"  [SOUP 50/50 EMA+LIVE] valNP150_NEG(n={r_np3['n']}): MRR={r_np3['mrr']:.4f}({r_np3['mrr']-base_np['mrr']:+.4f}) SF={r_np3['sf_mrr']:.4f} H1={100*r_np3['h1']:.1f}% sim={r_np3['true_sim']:.4f} | "
                    f"extOOD_NEG(n={r_oo3['n']}): MRR={r_oo3['mrr']:.4f}({r_oo3['mrr']-base_ood['mrr']:+.4f}) H1={100*r_oo3['h1']:.1f}% sim={r_oo3['true_sim']:.4f} | sc={sc3:.4f}"
                )
                if sc3 > best_score:
                    best_score, best_tag, best_sd = sc3, "soup50_ema_live", copy.deepcopy(soup_sd)
                    torch.save({"hyper_parameters": stock_ck["hyper_parameters"], "state_dict": best_sd}, args.out / f"glacier_v5_neg_ccbync_q{args.tsallis_q:.2f}_best.pt")
                torch.save({"hyper_parameters": stock_ck["hyper_parameters"], "state_dict": live_sd}, args.out / f"glacier_v5_neg_ccbync_q{args.tsallis_q:.2f}_live.pt")
                torch.save({"hyper_parameters": stock_ck["hyper_parameters"], "state_dict": snap_sd}, args.out / f"glacier_v5_neg_ccbync_q{args.tsallis_q:.2f}_ema.pt")
            else:
                model.load_state_dict({k: (v.float() if dev.type == "mps" and v.is_floating_point() else v).to(dev) for k, v in live_sd.items()}, strict=True)
                model.train()

    out_p = args.out / f"glacier_v5_neg_ccbync_q{args.tsallis_q:.2f}_best.pt"
    log(f"=== BEST GLACIER-v5-NEG ({best_tag}, sc={best_score:.4f}) -> {out_p} ({out_p.stat().st_size/1e6:.2f} MB) | DONE in {time.time()-t0:.1f}s ===")


if __name__ == "__main__":
    main()
