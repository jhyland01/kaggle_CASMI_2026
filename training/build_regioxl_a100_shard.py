#!/usr/bin/env python3
"""Build 100% NIST-Free, Murcko-Scaffold-Quarantined Dual-Polarity A100 Training Shard
for `AtomPeak-RegioXL` (Bidirectional Peak<->Atom Cross-Attention + Listwise Regioisomer Slate Transformer).

Sources (100% Enveda CASMI 2026 Compliant — ZERO NIST/Wiley/METLIN/mzCloud/CASMI-test):
  1. Official competition `train.parquet` (2.54M spectra, 275,810 molecules, POS + NEG, timsTOF + Orbitrap + QTOF).
  2. Spotless 0-NIST `CC-BY-NC` external MS2 (`b8_v4_train_shard.npz`, 117K+ brand-new molecules, POS + NEG).
  3. Public candidate structure pool `pool_meta.parquet` (710,701 train + COCONUT structures, SMILES only, for hard
     same-formula regioisomer mining).

Outputs in `SCR/regioxl_a100_data/`:
  - `regioxl_pool_mols.parquet`     : unified ~750K candidate structure table w/ formula, mass, cv_quarantined
  - `regioxl_pool_fp256.npy`        : uint64[N_pool, 4] (256-bit Morgan R2 FP for instant hard-isomer mining)
  - `regioxl_train_specs.npz`       : compact CSR dual-polarity multi-CE spectra (~650K spectra, top-64 peaks)
  - `eval_regioxl_zero_leak.pkl.gz` : ZL121_POS + ZL104_NEG + EXPA_GNPS150_POS zero-leakage eval bundles
  - `manifest.json`                 : full leakage & compliance audit

License: MIT (original code — Team Molecool bois).
"""
from __future__ import annotations

import gzip
import json
import math
import os
import pickle
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
OUT_DIR = SCR / "regioxl_a100_data"

sys.path.insert(0, str(ROOT))
from route2.v148_cont_s1_meta_fusion import _zn

ADDUCT_LIST = [
    "[M+H]+", "[M-H]-", "[M+Na]+", "[M+K]+", "[M+NH4]+",
    "[M+Cl]-", "[M+FA-H]-", "[M+CH2O2-H]-", "[M+HCOO]-",
    "[M+Hac-H]-", "[M+CH3COO]-", "[M+H-H2O]+", "[M-H2O+H]+",
    "[M-H2O-H]-", "[M-H-H2O]-", "[M+2H]2+", "[2M+H]+", "[2M-H]-",
    "OTHER",
]
ADDUCT_TO_ID = {a: i for i, a in enumerate(ADDUCT_LIST)}
ADDUCT_DELTA = {
    "[M+H]+": 1.007276467, "[M-H]-": -1.007276467, "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158, "[M+NH4]+": 18.033823, "[M+Cl]-": 34.969402,
    "[M+FA-H]-": 44.998201, "[M+CH2O2-H]-": 44.998201, "[M+HCOO]-": 44.998201,
    "[M+Hac-H]-": 59.013851, "[M+CH3COO]-": 59.013851,
    "[M+H-H2O]+": -17.003288, "[M-H2O+H]+": -17.003288,
    "[M-H2O-H]-": -19.017841, "[M-H-H2O]-": -19.017841,
}
NP_LIBS = {
    "riken", "gnps", "massbank", "mona", "msdial",
    "enveda-np-examples", "masaryk", "spectraverse", "pluskal_ms2",
}
BANNED_SUBSTR = ("nist", "metabolon", "sciex", "wiley", "metlin", "mzcloud", "massfrontier")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _adduct_id(adduct: object) -> int:
    s = str(adduct or "").strip()
    return ADDUCT_TO_ID.get(s, ADDUCT_TO_ID["OTHER"])


def _parse_ce(ce_val: object) -> float:
    if ce_val is None:
        return -1.0
    if isinstance(ce_val, (int, float, np.floating, np.integer)):
        v = float(ce_val)
        return v if (math.isfinite(v) and v >= 0.0) else -1.0
    try:
        arr = np.asarray(ce_val, dtype=np.float64).ravel()
        arr = arr[np.isfinite(arr) & (arr >= 0.0)]
        if arr.size == 0:
            return -1.0
        return float(arr.mean())
    except Exception:
        return -1.0


def _ce_bucket(ce: float) -> int:
    if ce < 0:
        return 0
    if ce < 18.0:
        return 1
    if ce < 35.0:
        return 2
    if ce < 55.0:
        return 3
    return 4


def _worker_fp_and_scaf(chunk: List[Tuple[int, str, bool]]) -> List[Tuple[int, np.ndarray, str, str, float, int]]:
    """Compute 256-bit Morgan R2 FP (uint64[4]), optional Murcko scaffold, formula, exact mass, n_heavy."""
    RDLogger.DisableLog("rdApp.*")
    mfp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=256)
    out = []
    for idx, smi, need_scaf in chunk:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            out.append((idx, np.zeros(4, dtype=np.uint64), "", "", 0.0, 0))
            continue
        fp = mfp.GetFingerprintAsNumPy(m).astype(np.uint8)
        packed = np.packbits(fp, bitorder="little").view(np.uint64)
        scaf = ""
        if need_scaf:
            try:
                scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False) or ""
            except Exception:
                scaf = ""
        form = rdMolDescriptors.CalcMolFormula(m)
        mass = float(Descriptors.ExactMolWt(m))
        nh = int(m.GetNumHeavyAtoms())
        out.append((idx, packed.copy(), scaf, form, mass, nh))
    return out


def _collect_quarantine_keys_and_scaffolds() -> Tuple[set, set, dict]:
    """Collect ALL zero-leakage held-out ik14 keys and their Murcko scaffolds."""
    q_keys = set()
    eval_ik14 = {}

    # 1. jnliang Murcko-scaffold-disjoint CV exclusions (TimNP-CV-500 + val1000 + scaffold neighbors)
    cv_ex = set(pd.read_csv(SCR / "inspect_public/meta/cv_excluded_train_inchikey14.csv").iloc[:, 0].astype(str))
    q_keys |= cv_ex
    eval_ik14["cv_excluded_jnliang"] = len(cv_ex)

    # 2. valNP150 POS
    dp = pickle.load(open(SCR / "valNP150_dreams_align_eval_pack.pkl", "rb"))
    vp_keys = {str(r["tk"]) for r in dp["panel"]}
    q_keys |= vp_keys
    eval_ik14["valNP150_POS"] = len(vp_keys)

    # 3. valNP150 NEG
    neg5 = pickle.load(open(SCR / "valNP150_neg_5arch_cache.pkl", "rb"))
    vn_keys = {str(r["tkey"]) for r in neg5["panel"]}
    q_keys |= vn_keys
    eval_ik14["valNP150_NEG"] = len(vn_keys)

    # 4. expA_9p GNPS POS
    expA = pickle.load(open(SCR / "expA_9p_scores_cache.pkl", "rb"))
    ea_keys = {str(r["ik"]) for r in expA["panel"]}
    q_keys |= ea_keys
    eval_ik14["expA_GNPS150"] = len(ea_keys)

    # 5. b8_v4 eval_zero_leak_bundle (UNSEEN_159 + DM-200)
    b8_eval = pickle.load(gzip.open(SCR / "b8_v4_ccbync_data/eval_zero_leak_bundle.pkl.gz", "rb"))
    b8_keys = set()
    for split_name in ("unseen159", "dm200_fails", "unseen", "dm200"):
        items = b8_eval.get(split_name, [])
        for it in items:
            if isinstance(it, dict):
                for kk in ("ik14", "tkey", "tk", "ik", "true_ik14"):
                    if kk in it and it[kk]:
                        b8_keys.add(str(it[kk]))
    q_keys |= b8_keys
    eval_ik14["b8_eval_unseen_dm"] = len(b8_keys)

    # Collect SMILES for eval molecules to quarantine their Murcko scaffolds too
    eval_smis = set()
    for r in dp["panel"]:
        tk = str(r["tk"])
        if tk in r["ks46"]:
            eval_smis.add(r["smis46"][r["ks46"].index(tk)])
    for r in neg5["panel"]:
        tk = str(r["tkey"])
        for s, ik in r["smi_to_ik"].items():
            if str(ik) == tk:
                eval_smis.add(s)
                break
    for r in expA["panel"]:
        ik = str(r["ik"])
        for s in r["all_cands"]:
            m = Chem.MolFromSmiles(s)
            if m is not None and Chem.MolToInchiKey(m)[:14] == ik:
                eval_smis.add(s)
                break

    q_scafs = set()
    for s in eval_smis:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            try:
                sc = MurckoScaffold.MurckoScaffoldSmiles(mol=m, includeChirality=False)
                if sc and len(sc) >= 5:
                    q_scafs.add(sc)
            except Exception:
                pass

    log(f"Quarantined keys: {len(q_keys):,} | eval Murcko scaffolds: {len(q_scafs):,} | breakdown: {eval_ik14}")
    return q_keys, q_scafs, eval_ik14


def _build_eval_bundles(cv_ex: set) -> dict:
    """Pack ZL121_POS, ZL104_NEG, EXPA_GNPS150_POS into a self-contained zero-leakage eval bundle."""
    t0 = time.time()
    # --- 1. ZL121_POS (Enveda timsTOF POS, 121 molecules strictly in cv_ex) ---
    dp = pickle.load(open(SCR / "valNP150_dreams_align_eval_pack.pkl", "rb"))
    smaps = pickle.load(open(SCR / "valNP150_smaps_cache.pkl", "rb"))
    vb = pickle.load(gzip.open(SCR / "colab_stage3_all/valNP150_full_bench.pkl.gz", "rb"))
    sc_jn = pickle.load(open(SCR / "valNP150_pos_zero_leak_v10v9v11_cache.pkl", "rb"))
    b8_pos_map = pickle.load(open(SCR / "valNP150_pos_b8garl_tf_cache.pkl", "rb"))
    pos_pq = pd.read_parquet(SCR / "_tmp_valnp150_pos_b8.parquet")
    mol_by_tk = {m["tkey"]: m["mol"] for m in vb["meta"]}

    pos_specs_by_ik = defaultdict(list)
    for r in pos_pq.itertuples(index=False):
        ik = str(r.inchikey14)
        mz = np.asarray(r.ms2_mzs, dtype=np.float32)
        it = np.asarray(r.ms2_normalized_intensities, dtype=np.float32)
        ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
        mz, it = mz[ok], it[ok]
        if mz.size < 2:
            continue
        if mz.size > 64:
            top = np.argpartition(-it, 64)[:64]
            top = top[np.argsort(mz[top])]
            mz, it = mz[top], it[top]
        mx = float(it.max())
        if mx > 0:
            it = it / mx
        pos_specs_by_ik[ik].append({
            "mz": mz.astype(np.float32),
            "it": it.astype(np.float32),
            "prec": float(r.precursor_mz),
            "adduct_id": _adduct_id(r.adduct),
            "mode": 1,
            "ce": _parse_ce(r.collision_energy_ev),
        })

    def _select_eval_specs(sp_list: List[dict], max_k: int = 4) -> List[dict]:
        if len(sp_list) <= max_k:
            return sp_list
        # Prefer [M+H]+/[M-H]- and diverse CE buckets with most peaks
        by_b = defaultdict(list)
        for sp in sp_list:
            b = _ce_bucket(sp["ce"])
            is_mono = 1 if sp["adduct_id"] in (0, 1) else 0
            by_b[b].append((is_mono, len(sp["mz"]), sp))
        chosen = []
        for b in sorted(by_b):
            by_b[b].sort(key=lambda x: (-x[0], -x[1]))
            chosen.append(by_b[b][0][2])
            if len(chosen) >= max_k:
                break
        if len(chosen) < max_k:
            chosen_ids = {id(x) for x in chosen}
            rest = sorted(sp_list, key=lambda x: (-(1 if x["adduct_id"] in (0, 1) else 0), -len(x["mz"])))
            for sp in rest:
                if id(sp) not in chosen_ids:
                    chosen.append(sp)
                    chosen_ids.add(id(sp))
                    if len(chosen) >= max_k:
                        break
        return chosen[:max_k]

    zl121_pos = []
    for i, row in enumerate(dp["panel"]):
        tk = str(row["tk"])
        if tk not in cv_ex:
            continue
        sps = _select_eval_specs(pos_specs_by_ik.get(tk, []), max_k=4)
        if not sps:
            continue
        mol = mol_by_tk.get(tk, tk)
        ks, smis = list(row["ks46"]), list(row["smis46"])
        gt = ks.index(tk) if tk in ks else -1
        fp = np.asarray(row["rm46"], dtype=np.float64)
        gl = np.array([float(row["gl"].get(s, np.nan)) if row["gl"].get(s) is not None else np.nan for s in smis])
        ice = np.array([float(row["ice"].get(s, np.nan)) if row["ice"].get(s) is not None else np.nan for s in smis])
        c2 = np.array([float(vb["c2"].get(mol, {}).get(k, np.nan)) for k in ks])
        v1 = np.array([float(smaps["v1"].get(tk, {}).get(s, np.nan)) for s in smis])
        v80 = np.array([float(smaps["v80_optA"].get(tk, {}).get(s, np.nan)) for s in smis])
        x1 = np.array([float(smaps["x1full"].get(tk, {}).get(s, np.nan)) for s in smis])
        pr = vb["priors"].get(mol, {})
        pop = np.array([float(pr.get(k, {}).get("pop", 0.0)) for k in ks])
        norg = np.array([np.log1p(float(pr.get(k, {}).get("n_org", 0.0))) for k in ks])
        npk = np.array([float(pr.get(k, {}).get("in_npk", 0.0)) for k in ks])
        v10 = np.asarray(sc_jn["v10_best"][i], dtype=np.float64)
        v9 = np.asarray(sc_jn["v9_best"][i], dtype=np.float64)
        b8d = b8_pos_map.get(tk, {})
        b8 = np.array([float(b8d.get(s, np.nan)) for s in smis])

        s_nn = 0.35 * _zn(v1) + 0.35 * _zn(v80) + 0.30 * _zn(x1)
        s_true = 1.00 * _zn(fp) + 0.45 * _zn(s_nn) + 0.25 * _zn(gl) + 0.22 * pop + 0.20 * norg
        ord46 = np.argsort(-s_true, kind="stable")
        o25 = ord46[:25]
        s1_obs = (
            0.45 * _zn(fp[o25]) + 0.25 * _zn(s_nn[o25]) + 0.15 * _zn(gl[o25])
            + 0.10 * _zn(norg[o25]) + 0.05 * _zn(npk[o25])
            + 0.20 * _zn(-np.log1p(np.arange(len(o25))))
        )
        gt25 = int(np.where(o25 == gt)[0][0]) if (gt >= 0 and gt in o25) else -1
        zl121_pos.append({
            "ik14": tk,
            "nm": float(row["nm"]),
            "mode": 1,
            "specs": sps,
            "cands": [smis[j] for j in o25],
            "gt_idx": gt25,
            "s1_obs": s1_obs.astype(np.float32),
            "s1_true": s_true[o25].astype(np.float32),
            "v10": v10[o25].astype(np.float32),
            "v9": v9[o25].astype(np.float32),
            "c2": c2[o25].astype(np.float32),
            "ice": ice[o25].astype(np.float32),
            "gl": gl[o25].astype(np.float32),
            "b8": b8[o25].astype(np.float32),
        })

    # --- 2. ZL104_NEG (Enveda timsTOF NEG, 104 molecules strictly in cv_ex) ---
    neg5 = pickle.load(open(SCR / "valNP150_neg_5arch_cache.pkl", "rb"))
    neg_v10 = pickle.load(open(SCR / "valNP150_neg_v10v2_v11v2_scores.pkl", "rb"))
    neg_v9 = pickle.load(open(SCR / "valNP150_neg_v9_cp_scores.pkl", "rb"))
    neg_b8 = pickle.load(open(SCR / "valNP150_neg_b8v4_tf_cache.pkl", "rb"))
    zl104_neg = []
    for i, row in enumerate(neg5["panel"]):
        tk = str(row["tkey"])
        if tk not in cv_ex:
            continue
        cands = list(row["cands"])[:25]
        smi_to_ik = row["smi_to_ik"]
        gt25 = -1
        for ci, s in enumerate(cands):
            if str(smi_to_ik.get(s, "")) == tk:
                gt25 = ci
                break
        # Approximate neutral mass from GT or candidate 0
        m0 = Chem.MolFromSmiles(cands[gt25 if gt25 >= 0 else 0])
        nm = float(Descriptors.ExactMolWt(m0)) if m0 is not None else 350.0
        sps = []
        for elem in row["plan"]:
            mz = np.asarray(elem[0], dtype=np.float32)
            it = np.asarray(elem[1], dtype=np.float32)
            ad = str(elem[2])
            ce = _parse_ce(elem[4])
            ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
            mz, it = mz[ok], it[ok]
            if mz.size < 2:
                continue
            if mz.size > 64:
                top = np.argpartition(-it, 64)[:64]
                top = top[np.argsort(mz[top])]
                mz, it = mz[top], it[top]
            mx = float(it.max())
            if mx > 0:
                it = it / mx
            prec = nm + ADDUCT_DELTA.get(ad, -1.007276467)
            sps.append({
                "mz": mz.astype(np.float32),
                "it": it.astype(np.float32),
                "prec": float(prec),
                "adduct_id": _adduct_id(ad),
                "mode": -1,
                "ce": ce,
            })
        sps = _select_eval_specs(sps, max_k=4)
        if not sps:
            continue
        n = len(cands)
        def _arr(d, idx):
            if d is None:
                return np.full(n, np.nan, dtype=np.float32)
            if isinstance(d, tuple):
                d = d[0]
            v = d[idx] if isinstance(d, list) else d.get(tk)
            if v is None:
                return np.full(n, np.nan, dtype=np.float32)
            if isinstance(v, dict):
                return np.array([float(v.get(s, np.nan)) for s in cands], dtype=np.float32)
            return np.asarray(v, dtype=np.float32)[:n]

        dr = _arr(neg5.get("dr"), i)
        gln = _arr(neg5.get("gln"), i)
        icen = _arr(neg5.get("icen"), i)
        c2 = _arr(neg5.get("c2"), i)
        v10s = _arr(neg_v10.get("v10_stk"), i)
        v9s = _arr(neg_v9.get("v9"), i)
        b8s = _arr(neg_b8.get("Arm4_B8v4_GARL"), i)
        s1_obs = (0.70 * _zn(dr) + 0.30 * _zn(-np.log1p(np.arange(n)))).astype(np.float32)
        zl104_neg.append({
            "ik14": tk,
            "nm": nm,
            "mode": -1,
            "specs": sps,
            "cands": cands,
            "gt_idx": gt25,
            "s1_obs": s1_obs,
            "v10": v10s,
            "v9": v9s,
            "c2": c2,
            "gln": gln,
            "icen": icen,
            "b8": b8s,
        })

    # --- 3. EXPA_GNPS150_POS (Non-Enveda GNPS POS, 150 molecules) ---
    expA = pickle.load(open(SCR / "expA_9p_scores_cache.pkl", "rb"))
    expa_pos = []
    for i, row in enumerate(expA["panel"]):
        ik = str(row["ik"])
        cands = list(row["all_cands"])[:25]
        sp = row["sp"]
        mz = np.asarray(sp["mz"], dtype=np.float32)
        it = np.asarray(sp["it"], dtype=np.float32)
        ok = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
        mz, it = mz[ok], it[ok]
        if mz.size < 2:
            continue
        if mz.size > 64:
            top = np.argpartition(-it, 64)[:64]
            top = top[np.argsort(mz[top])]
            mz, it = mz[top], it[top]
        mx = float(it.max())
        if mx > 0:
            it = it / mx
        gt25 = -1
        for ci, s in enumerate(cands):
            m = Chem.MolFromSmiles(s)
            if m is not None and Chem.MolToInchiKey(m)[:14] == ik:
                gt25 = ci
                break
        n = len(cands)
        def _ea(key):
            arr = expA.get(key)
            if arr is None:
                return np.full(n, np.nan, dtype=np.float32)
            v = arr[i]
            if isinstance(v, dict):
                return np.array([float(v.get(s, np.nan)) for s in cands], dtype=np.float32)
            return np.asarray(v, dtype=np.float32)[:n]

        dr = _ea("dreams")
        v10 = _ea("v10")
        v9 = _ea("v9")
        c2 = _ea("c2")
        ice = _ea("ice")
        gl = _ea("gl")
        # Sort EXPA candidates by realistic Stage-1 order (`dr` descending) so gt_idx is NOT trivially 0!
        dr_sort = np.where(np.isfinite(dr), dr, -1e9)
        o_ea = np.argsort(-dr_sort, kind="stable")
        cands = [cands[j] for j in o_ea]
        dr, v10, v9, c2, ice, gl = dr[o_ea], v10[o_ea], v9[o_ea], c2[o_ea], ice[o_ea], gl[o_ea]
        gt25 = int(np.where(o_ea == gt25)[0][0]) if gt25 >= 0 else -1
        s1_obs = (0.80 * _zn(dr) + 0.20 * _zn(-np.log1p(np.arange(n)))).astype(np.float32)
        expa_pos.append({
            "ik14": ik,
            "nm": float(row["nm"]),
            "mode": 1 if str(sp.get("mode", "positive")).lower().startswith("pos") else -1,
            "specs": [{
                "mz": mz.astype(np.float32),
                "it": it.astype(np.float32),
                "prec": float(sp["prec"]),
                "adduct_id": _adduct_id(sp.get("adduct", "[M+H]+")),
                "mode": 1 if str(sp.get("mode", "positive")).lower().startswith("pos") else -1,
                "ce": _parse_ce(sp.get("ce_ev")),
            }],
            "cands": cands,
            "gt_idx": gt25,
            "s1_obs": s1_obs,
            "dr": dr,
            "v10": v10,
            "v9": v9,
            "c2": c2,
            "ice": ice,
            "gl": gl,
        })

    log(
        f"Built zero-leakage eval bundles in {time.time()-t0:.1f}s: "
        f"ZL121_POS={len(zl121_pos)}, ZL104_NEG={len(zl104_neg)}, EXPA_GNPS150={len(expa_pos)}"
    )
    return {
        "ZL121_POS": zl121_pos,
        "ZL104_NEG": zl104_neg,
        "EXPA_GNPS150": expa_pos,
    }


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cv_ex = set(pd.read_csv(SCR / "inspect_public/meta/cv_excluded_train_inchikey14.csv").iloc[:, 0].astype(str))
    q_keys, q_scafs, eval_breakdown = _collect_quarantine_keys_and_scaffolds()

    # 1. Build eval bundle first
    eval_bundle = _build_eval_bundles(cv_ex)
    with gzip.open(OUT_DIR / "eval_regioxl_zero_leak.pkl.gz", "wb") as f:
        pickle.dump(eval_bundle, f, protocol=pickle.HIGHEST_PROTOCOL)

    # 2. Build unified candidate pool (pool_meta + train unique + b8_v4 external unique)
    log("Loading pool_meta.parquet (710K) + train.parquet unique molecules + b8_v4 external molecules...")
    pm = pd.read_parquet(SCR / "public_datasets/casmi26_v2_pool/pool_meta.parquet")
    pool_map: Dict[str, dict] = {}
    for r in pm.itertuples(index=False):
        ik = str(r.key)
        smi = str(r.smiles)
        nh = int(r.n_heavy)
        if not ik or not smi or nh < 3 or nh > 96:
            continue
        pool_map[ik] = {
            "ik14": ik,
            "smiles": smi,
            "formula": str(r.formula),
            "mass": float(r.mass),
            "n_heavy": nh,
            "is_np": 1 if int(r.src) >= 2 else 0,
            "in_train": 1 if int(r.train_sid) >= 0 else 0,
        }
    log(f"Loaded pool_meta: {len(pool_map):,} valid molecules")

    # Add any train.parquet molecules not in pool_meta (and mark in_train=1)
    tr_mols = pd.read_parquet(
        SCR / "comp_data/train.parquet",
        columns=["inchikey14", "normalized_smiles", "molecular_formula", "ingest_lib"],
    )
    # Compliance check: assert ZERO banned libraries in train.parquet
    libs_low = {str(x).lower() for x in tr_mols["ingest_lib"].dropna().unique()}
    for lb in libs_low:
        assert not any(b in lb for b in BANNED_SUBSTR), f"BANNED LIB IN train.parquet: {lb}"
    tr_dedup = tr_mols.drop_duplicates("inchikey14")
    added_tr = 0
    for r in tr_dedup.itertuples(index=False):
        ik = str(r.inchikey14)
        smi = str(r.normalized_smiles)
        if not ik or not smi or smi == "None":
            continue
        is_np = 1 if str(r.ingest_lib).lower() in NP_LIBS else 0
        if ik in pool_map:
            pool_map[ik]["in_train"] = 1
            if is_np:
                pool_map[ik]["is_np"] = 1
        else:
            pool_map[ik] = {
                "ik14": ik,
                "smiles": smi,
                "formula": str(r.molecular_formula or ""),
                "mass": 0.0,
                "n_heavy": 0,
                "is_np": is_np,
                "in_train": 1,
            }
            added_tr += 1
    del tr_mols, tr_dedup
    log(f"Added {added_tr:,} extra train.parquet molecules (total pool: {len(pool_map):,})")

    # Add spotless CC-BY-NC external molecules from b8_v4_train_smiles.parquet
    ext_df = pd.read_parquet(SCR / "b8_v4_ccbync_data/b8_v4_train_smiles.parquet")
    ext_only = ext_df[~ext_df["source"].isin(["train_tims", "train_other"])]
    ext_dedup = ext_only.drop_duplicates("ik14")
    added_ext = 0
    for r in ext_dedup.itertuples(index=False):
        ik = str(r.ik14)
        smi = str(r.smiles)
        if not ik or not smi or ik in pool_map:
            continue
        pool_map[ik] = {
            "ik14": ik,
            "smiles": smi,
            "formula": "",
            "mass": float(r.mw),
            "n_heavy": 0,
            "is_np": 1,
            "in_train": 0,
        }
        added_ext += 1
    log(f"Added {added_ext:,} brand-new CC-BY-NC external molecules (total pool: {len(pool_map):,})")

    # 3. Compute 256-bit Morgan R2 FP + fill missing formula/mass/n_heavy + Murcko scaffold for ALL spectrum-bearing mols
    pool_keys = sorted(pool_map.keys())
    ik_to_idx = {ik: i for i, ik in enumerate(pool_keys)}
    ext_ik_set = set(ext_dedup["ik14"].astype(str))
    n_pool = len(pool_keys)
    log(f"Computing 256-bit Morgan R2 FPs & Murcko scaffolds across {n_pool:,} pool molecules (multiprocessing)...")
    n_workers = max(1, min(10, (os.cpu_count() or 8) - 2))
    tasks = []
    for i, ik in enumerate(pool_keys):
        rec = pool_map[ik]
        need_scaf = bool(rec["in_train"] == 1 or ik in ext_ik_set)
        tasks.append((i, rec["smiles"], need_scaf))

    chunk_sz = 4000
    chunks = [tasks[j : j + chunk_sz] for j in range(0, len(tasks), chunk_sz)]
    fp256 = np.zeros((n_pool, 4), dtype=np.uint64)
    cv_quarantined = np.zeros(n_pool, dtype=np.uint8)
    valid_pool = np.ones(n_pool, dtype=bool)
    scaf_quar_hits = 0

    t_fp = time.time()
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for ci, res in enumerate(ex.map(_worker_fp_and_scaf, chunks)):
            for idx, packed, scaf, form, mass, nh in res:
                if nh < 3 or nh > 96 or not form:
                    valid_pool[idx] = False
                    continue
                fp256[idx] = packed
                ik = pool_keys[idx]
                rec = pool_map[ik]
                if not rec["formula"]:
                    rec["formula"] = form
                if rec["mass"] <= 0.0:
                    rec["mass"] = mass
                if rec["n_heavy"] <= 0:
                    rec["n_heavy"] = nh
                if ik in q_keys:
                    cv_quarantined[idx] = 1
                elif scaf and scaf in q_scafs:
                    cv_quarantined[idx] = 1
                    scaf_quar_hits += 1
            if (ci + 1) % 40 == 0 or (ci + 1) == len(chunks):
                log(f"  FP+Scaf chunk {ci+1}/{len(chunks)} ({time.time()-t_fp:.1f}s)")

    # Compact valid pool
    old_to_new = np.full(n_pool, -1, dtype=np.int32)
    keep_idx = np.where(valid_pool)[0]
    old_to_new[keep_idx] = np.arange(len(keep_idx), dtype=np.int32)
    fp256 = fp256[keep_idx]
    cv_quarantined = cv_quarantined[keep_idx]
    pool_rows = []
    new_ik_to_idx: Dict[str, int] = {}
    for new_i, old_i in enumerate(keep_idx):
        ik = pool_keys[old_i]
        rec = pool_map[ik]
        new_ik_to_idx[ik] = new_i
        pool_rows.append((
            new_i, ik, rec["smiles"], rec["formula"], float(rec["mass"]),
            int(rec["n_heavy"]), int(rec["is_np"]), int(rec["in_train"]), int(cv_quarantined[new_i]),
        ))
    pool_df = pd.DataFrame(
        pool_rows,
        columns=["mol_idx", "ik14", "smiles", "formula", "mass", "n_heavy", "is_np", "in_train", "cv_quarantined"],
    )
    pool_df.to_parquet(OUT_DIR / "regioxl_pool_mols.parquet", index=False)
    np.save(OUT_DIR / "regioxl_pool_fp256.npy", fp256)
    form_counts = pool_df["formula"].value_counts().to_dict()
    log(
        f"Saved pool_mols ({len(pool_df):,} rows, scaf_quar_extra={scaf_quar_hits:,}, "
        f"total_quar={int(cv_quarantined.sum()):,}) + fp256 ({fp256.nbytes/1e6:.1f} MB)"
    )

    # 4. Stream train.parquet row groups and select up to 4 maximally diverse spectra per (mol_idx, mode)
    #    Prioritize: timsTOF > enveda-np-examples > diverse CE buckets > monomer adduct > peak richness
    log("Streaming train.parquet row groups to select diverse dual-polarity multi-CE spectra...")
    pf = pq.ParquetFile(SCR / "comp_data/train.parquet")
    cols_read = [
        "ingest_lib", "inchikey14", "ionization_mode", "instrument_type",
        "adduct", "precursor_mz", "collision_energy_ev",
        "ms2_mzs", "ms2_normalized_intensities",
    ]
    # Map (mol_idx, mode) -> dict[ce_bucket -> (priority_tuple, spec_record)]
    best_by_key_bucket: Dict[Tuple[int, int], Dict[int, Tuple[tuple, tuple]]] = defaultdict(dict)
    n_rg = pf.num_row_groups
    t_tr = time.time()
    n_seen = 0
    for rg_i in range(n_rg):
        tbl = pf.read_row_group(rg_i, columns=cols_read)
        d = tbl.to_pydict()
        n_rows = len(d["inchikey14"])
        n_seen += n_rows
        for j in range(n_rows):
            ik = d["inchikey14"][j]
            if ik is None:
                continue
            midx = new_ik_to_idx.get(ik, -1)
            if midx < 0:
                continue
            prec = d["precursor_mz"][j]
            if prec is None or not math.isfinite(prec) or prec <= 40.0 or prec > 2000.0:
                continue
            mzs = d["ms2_mzs"][j]
            its = d["ms2_normalized_intensities"][j]
            if mzs is None or its is None or len(mzs) < 3:
                continue
            mode = 1 if d["ionization_mode"][j] == "positive" else -1
            ad_str = str(d["adduct"][j] or "")
            ad_id = _adduct_id(ad_str)
            # Skip dimer adducts unless nothing else exists (low priority)
            is_mono = 1 if ad_id in (0, 1) else (0 if ad_id in (16, 17) else 1)
            if ad_id in (16, 17):
                is_mono = 0
            inst = str(d["instrument_type"][j] or "")
            is_tims = 1 if "tims" in inst.lower() else 0
            lib = str(d["ingest_lib"][j] or "").lower()
            is_np = 1 if lib in NP_LIBS else 0
            is_enp = 1 if lib == "enveda-np-examples" else 0
            ce = _parse_ce(d["collision_energy_ev"][j])
            b = _ce_bucket(ce)
            n_pk = min(len(mzs), 64)
            prio = (is_enp, is_tims, is_mono, is_np, n_pk)
            key = (midx, mode)
            cur = best_by_key_bucket[key].get(b)
            if cur is not None and cur[0] >= prio:
                continue

            mz_arr = np.asarray(mzs, dtype=np.float32)
            it_arr = np.asarray(its, dtype=np.float32)
            ok = np.isfinite(mz_arr) & np.isfinite(it_arr) & (mz_arr > 0.0) & (it_arr > 0.0)
            mz_arr, it_arr = mz_arr[ok], it_arr[ok]
            if mz_arr.size < 3:
                continue
            if mz_arr.size > 64:
                top = np.argpartition(-it_arr, 64)[:64]
                top = top[np.argsort(mz_arr[top])]
                mz_arr, it_arr = mz_arr[top], it_arr[top]
            else:
                o = np.argsort(mz_arr)
                mz_arr, it_arr = mz_arr[o], it_arr[o]
            mx = float(it_arr.max())
            if mx <= 0.0:
                continue
            it_u16 = np.clip(np.round((it_arr / mx) * 65535.0), 1, 65535).astype(np.uint16)
            best_by_key_bucket[key][b] = (
                prio,
                (mz_arr, it_u16, midx, mode, ad_id, float(prec), float(ce), is_tims, is_np, 0),
            )
        if (rg_i + 1) % 10 == 0 or (rg_i + 1) == n_rg:
            log(f"  train.parquet RG {rg_i+1}/{n_rg} ({n_seen:,} rows, {len(best_by_key_bucket):,} mol-pol keys, {time.time()-t_tr:.1f}s)")

    # Keep up to 3 buckets per (mol_idx, mode) for formula_count >= 2 (up to 4 for timsTOF/NP/NEG), 1 for unique formulas
    all_specs = []
    pool_form_arr = pool_df["formula"].values
    for (midx, mode), bdict in best_by_key_bucket.items():
        fc = form_counts.get(pool_form_arr[midx], 1)
        items = sorted(bdict.values(), key=lambda x: x[0], reverse=True)
        # Keep up to 4 spectra for NEG or timsTOF/NP w/ isomers, 2 for standard POS w/ isomers, 1 for singleton formula
        if fc < 2:
            cap = 1
        elif mode == -1 or items[0][1][7] == 1 or items[0][1][8] == 1:
            cap = 3
        else:
            cap = 2
        for _, rec in items[:cap]:
            all_specs.append(rec)
    del best_by_key_bucket
    n_train_kept = len(all_specs)
    log(f"Selected {n_train_kept:,} diverse train.parquet spectra!")

    # 5. Add spotless CC-BY-NC external MS2 from b8_v4_train_shard.npz (non-train sources only!)
    log("Appending spotless CC-BY-NC external MS2 from b8_v4_train_shard.npz...")
    b8_npz = np.load(SCR / "b8_v4_ccbync_data/b8_v4_train_shard.npz", allow_pickle=False)
    b8_mz = b8_npz["mz"]
    b8_it = b8_npz["it"]
    b8_off = b8_npz["off"]
    b8_feat = b8_npz["feat"]
    ext_seen_mol_mode = defaultdict(int)
    n_ext_added = 0
    for idx in range(len(ext_df)):
        src = str(ext_df["source"].iat[idx])
        if src in ("train_tims", "train_other"):
            continue
        ik = str(ext_df["ik14"].iat[idx])
        midx = new_ik_to_idx.get(ik, -1)
        if midx < 0:
            continue
        mode = int(ext_df["mode"].iat[idx])
        mode = 1 if mode >= 0 else -1
        if ext_seen_mol_mode[(midx, mode)] >= 2:
            continue
        s0, s1 = int(b8_off[idx]), int(b8_off[idx + 1])
        if s1 - s0 < 3:
            continue
        mz_arr = b8_mz[s0:s1].astype(np.float32)
        it_arr = b8_it[s0:s1].astype(np.float32)
        ok = np.isfinite(mz_arr) & np.isfinite(it_arr) & (mz_arr > 0.0) & (it_arr > 0.0)
        mz_arr, it_arr = mz_arr[ok], it_arr[ok]
        if mz_arr.size < 3:
            continue
        if mz_arr.size > 64:
            top = np.argpartition(-it_arr, 64)[:64]
            top = top[np.argsort(mz_arr[top])]
            mz_arr, it_arr = mz_arr[top], it_arr[top]
        else:
            o = np.argsort(mz_arr)
            mz_arr, it_arr = mz_arr[o], it_arr[o]
        mx = float(it_arr.max())
        if mx <= 0.0:
            continue
        it_u16 = np.clip(np.round((it_arr / mx) * 65535.0), 1, 65535).astype(np.uint16)
        mw = float(ext_df["mw"].iat[idx])
        ad_id = 0 if mode == 1 else 1
        prec = mw + (1.007276467 if mode == 1 else -1.007276467)
        ce = -1.0
        all_specs.append((mz_arr, it_u16, midx, mode, ad_id, float(prec), float(ce), 0, 1, 1))
        ext_seen_mol_mode[(midx, mode)] += 1
        n_ext_added += 1

    log(f"Added {n_ext_added:,} CC-BY-NC external spectra (TOTAL spectra: {len(all_specs):,})")

    # 6. Pack CSR arrays & write regioxl_train_specs.npz
    N = len(all_specs)
    tot_peaks = sum(len(x[0]) for x in all_specs)
    mz_cat = np.empty(tot_peaks, dtype=np.float32)
    it_cat = np.empty(tot_peaks, dtype=np.uint16)
    off = np.empty(N + 1, dtype=np.int64)
    mol_idx_arr = np.empty(N, dtype=np.int32)
    mode_arr = np.empty(N, dtype=np.int8)
    adduct_arr = np.empty(N, dtype=np.uint8)
    prec_arr = np.empty(N, dtype=np.float32)
    ce_arr = np.empty(N, dtype=np.float32)
    tims_arr = np.empty(N, dtype=np.uint8)
    np_arr = np.empty(N, dtype=np.uint8)
    src_arr = np.empty(N, dtype=np.uint8)
    quar_arr = np.empty(N, dtype=np.uint8)

    pos = 0
    for i, (mza, ita, midx, mode, ad_id, prec, ce, is_tims, is_np, src_id) in enumerate(all_specs):
        L = len(mza)
        off[i] = pos
        mz_cat[pos : pos + L] = mza
        it_cat[pos : pos + L] = ita
        pos += L
        mol_idx_arr[i] = midx
        mode_arr[i] = mode
        adduct_arr[i] = ad_id
        prec_arr[i] = prec
        ce_arr[i] = ce
        tims_arr[i] = is_tims
        np_arr[i] = is_np
        src_arr[i] = src_id
        quar_arr[i] = cv_quarantined[midx]
    off[N] = pos

    # IRONCLAD ZERO-LEAKAGE ASSERTION!
    cv_train_mols = set(pool_df["ik14"].values[mol_idx_arr[quar_arr == 0]])
    zl121_iks = {r["ik14"] for r in eval_bundle["ZL121_POS"]}
    zl104_iks = {r["ik14"] for r in eval_bundle["ZL104_NEG"]}
    expa_iks = {r["ik14"] for r in eval_bundle["EXPA_GNPS150"]}
    ov_121 = len(cv_train_mols & zl121_iks)
    ov_104 = len(cv_train_mols & zl104_iks)
    ov_ea = len(cv_train_mols & expa_iks)
    ov_q = len(cv_train_mols & q_keys)
    assert ov_121 == 0 and ov_104 == 0 and ov_ea == 0 and ov_q == 0, (ov_121, ov_104, ov_ea, ov_q)

    np.savez(
        OUT_DIR / "regioxl_train_specs.npz",
        mz=mz_cat, it=it_cat, off=off,
        mol_idx=mol_idx_arr, mode=mode_arr, adduct_id=adduct_arr,
        prec_mz=prec_arr, ce_ev=ce_arr,
        is_tims=tims_arr, is_np=np_arr, src_id=src_arr, cv_quarantined=quar_arr,
    )

    manifest = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "pool_mols": int(len(pool_df)),
        "total_spectra": int(N),
        "train_parquet_spectra": int(n_train_kept),
        "ccbync_ext_spectra": int(n_ext_added),
        "pos_spectra": int((mode_arr == 1).sum()),
        "neg_spectra": int((mode_arr == -1).sum()),
        "timstof_spectra": int((tims_arr == 1).sum()),
        "np_spectra": int((np_arr == 1).sum()),
        "total_peaks": int(tot_peaks),
        "unique_spec_mols_full": int(len(np.unique(mol_idx_arr))),
        "unique_spec_mols_cv_clean": int(len(cv_train_mols)),
        "cv_quarantined_specs": int((quar_arr == 1).sum()),
        "zero_leakage_overlaps": {"ZL121_POS": ov_121, "ZL104_NEG": ov_104, "EXPA_GNPS150": ov_ea, "ALL_Q_KEYS": ov_q},
        "eval_sizes": {k: len(v) for k, v in eval_bundle.items()},
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    log(f"DONE! Manifest:\n{json.dumps(manifest, indent=2)}")


if __name__ == "__main__":
    main()
