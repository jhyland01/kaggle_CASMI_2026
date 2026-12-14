"""Constituent #1 (v82): 4-Source Physics-Fixed Streaming Spectral Entropy Library + 5-Rep 12L DCA Isomer Tie-Break.

Fixes 3 verified bugs in public 0.511 ExtLib while complying strictly with Host Rule 750330:
  1. Source A (`taeyangg4/casmi26-extlib-gnps-full`): drops 117 NIST rows & squares `ext_in ** 2` to undo BUILD.json sqrt pre-scaling.
  2. Source B (`samartalwar/casmi-2026-spectral-library-massbankharmonized`): drops 648 `is_casmi_subset` + ~20k non-MS2 rows,
     and uses REAL `precursor_mz` (115,115 rows) & `adduct` (112,556 rows).
  3. Source C (`nakhun/casmi26-extlib2`): drops 3,359 NIST + 4 CASMI rows, unlocking 487,477 MSnLib/GNPS2/BMDMS-NP/MassBank-2026.11 spectra.
  4. Source T (`train.parquet` via `casmi-2026-data-prep`): streams official training spectra with zero extra RAM (<200 MB peak).
"""
from __future__ import annotations

import gc
import glob
import math
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

ADDUCT_DELTA: Dict[str, float] = {
    "[M+H]+": 1.007276, "[M-H]-": -1.007276, "[M+Na]+": 22.989218, "[M+K]+": 38.963158,
    "[M+NH4]+": 18.033823, "[M+CH2O2-H]-": 44.998201, "[M+HCOO]-": 44.998201, "[M+CHO2]-": 44.998201,
    "[M+Cl]-": 34.969402, "[M+H-H2O]+": -17.003289, "[M-H2O+H]+": -17.003289, "[M+H-2H2O]+": -35.013854,
    "[M-2H2O+H]+": -35.013854, "[M+CH3COO]-": 59.013851, "[M+CH3COOH-H]-": 59.013851, "[M]+": -0.000549,
    "[M]-": 0.000549, "[M-H2O-H]-": -19.017841,
}
FORBIDDEN_SRC_RE = r"(?:\bnist\b|nist14|nist17|nist20|nist23|casmi|metlin|wiley|mzcloud|hmdb|metabolon|sciex|dereplicator)"

_TAUT_ENUM = rdMolStandardize.TautomerEnumerator()
_TAUT_ENUM.SetMaxTautomers(64)
_TAUT_ENUM.SetMaxTransforms(64)
_MOL_CACHE: Dict[str, Tuple[str, str, Optional[float]]] = {}


def parse_lib_smiles(smi: str, parse_candidate_fn: Optional[Callable] = None) -> Tuple[str, str, Optional[float]]:
    if not smi or smi in ("None", "nan"):
        return "", "", None
    cached = _MOL_CACHE.get(smi)
    if cached is not None:
        return cached
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            res = ("", "", None)
        else:
            c_smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
            if "." in c_smi:
                res = ("", "", None)
            else:
                mw = float(Descriptors.ExactMolWt(mol))
                if parse_candidate_fn is not None:
                    pc = parse_candidate_fn(c_smi)
                    k14 = pc[1] if (pc is not None and pc[1]) else ""
                    c_smi = pc[0] if (pc is not None and pc[0]) else c_smi
                else:
                    k14 = Chem.MolToInchiKey(_TAUT_ENUM.Canonicalize(mol))[:14]
                res = (c_smi, k14, mw)
    except Exception:
        res = ("", "", None)
    _MOL_CACHE[smi] = res
    return res


def clean_linear_peaks(
    mz: np.ndarray,
    it: np.ndarray,
    prec: float,
    remove_precursor: bool = True,
    prec_margin: float = 1.5,
    rel_floor: float = 0.005,
    max_peaks: int = 128,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mz = np.asarray(mz, dtype=np.float64)
    it = np.asarray(it, dtype=np.float64)
    if len(mz) == 0:
        e = np.empty(0, dtype=np.float64)
        return e, e, e
    hi = (prec - prec_margin) if (remove_precursor and prec > 0.0) else (prec + 0.5 if prec > 0.0 else 1e9)
    mask = (mz > 0.0) & (it > 0.0) & (mz <= hi)
    mz, it = mz[mask], it[mask]
    if len(mz) == 0:
        e = np.empty(0, dtype=np.float64)
        return e, e, e
    mx = float(it.max())
    if mx <= 0.0:
        e = np.empty(0, dtype=np.float64)
        return e, e, e
    keep = it >= (rel_floor * mx)
    mz, it = mz[keep], it[keep]
    if len(mz) > max_peaks:
        top = np.argpartition(it, -max_peaks)[-max_peaks:]
        mz, it = mz[top], it[top]
    o = np.argsort(mz)
    mz, it = mz[o], it[o]
    if len(mz) > 1 and float(np.min(np.diff(mz))) < 0.005:
        om, oi = [float(mz[0])], [float(it[0])]
        for k in range(1, len(mz)):
            if float(mz[k]) - om[-1] < 0.005:
                tot = oi[-1] + float(it[k])
                om[-1] = (om[-1] * oi[-1] + float(mz[k]) * float(it[k])) / tot
                oi[-1] = tot
            else:
                om.append(float(mz[k])); oi.append(float(it[k]))
        mz = np.asarray(om, dtype=np.float64); it = np.asarray(oi, dtype=np.float64)
    p = it / float(it.sum())
    s_ent = -float(np.sum(p * np.log(p + 1e-30)))
    if s_ent < 3.0:
        pw = np.power(p, 0.25 + 0.25 * s_ent)
        p = pw / float(pw.sum())
    sq = np.sqrt(it)
    sq = sq / (float(np.linalg.norm(sq)) + 1e-12)
    return mz, p, sq


def fast_pair_sims(
    qm: np.ndarray, qp: np.ndarray, qsq: np.ndarray,
    rm: np.ndarray, rp: np.ndarray, rsq: np.ndarray,
    tol: float = 0.015,
) -> Tuple[float, float, int]:
    nq, nr = len(qm), len(rm)
    if nq == 0 or nr == 0:
        return 0.0, 0.0, 0
    i = j = n_match = 0
    cos = 0.0; ent_gain = 0.0
    while i < nq and j < nr:
        diff = qm[i] - rm[j]
        if abs(diff) <= tol:
            if i + 1 < nq and abs(qm[i + 1] - rm[j]) < abs(diff):
                i += 1; continue
            if j + 1 < nr and abs(qm[i] - rm[j + 1]) < abs(diff):
                j += 1; continue
            cos += qsq[i] * rsq[j]
            pi = qp[i]; pj = rp[j]; s_ij = pi + pj
            ent_gain += s_ij * math.log(s_ij) - pi * math.log(pi) - pj * math.log(pj)
            n_match += 1; i += 1; j += 1
        elif diff < 0.0:
            i += 1
        else:
            j += 1
    if n_match == 0:
        return 0.0, 0.0, 0
    ent = max(0.0, min(1.0, ent_gain / math.log(4.0)))
    return float(ent), float(min(1.0, cos)), int(n_match)


def near_any_sorted(arr: np.ndarray, sorted_targets: np.ndarray, tol: float = 0.04) -> np.ndarray:
    if len(arr) == 0 or len(sorted_targets) == 0:
        return np.zeros(len(arr), dtype=bool)
    idx = np.searchsorted(sorted_targets, arr)
    lo = np.clip(idx - 1, 0, len(sorted_targets) - 1)
    hi = np.clip(idx, 0, len(sorted_targets) - 1)
    return (np.abs(arr - sorted_targets[lo]) <= tol) | (np.abs(arr - sorted_targets[hi]) <= tol)


def search_v82_spectral_libraries(
    active_mids: List[str],
    row_indices: np.ndarray,
    row_mol_ids: np.ndarray,
    q_mzs: np.ndarray,
    q_ints: np.ndarray,
    q_offsets: np.ndarray,
    q_lengths: np.ndarray,
    q_features: np.ndarray,
    neutral_by_mid: Dict[str, float],
    cfg_obj: Any = None,
    input_roots: Optional[List[str]] = None,
    train_pack: Optional[Dict[str, Any]] = None,
    exclude_train_rows: Optional[set] = None,
    parse_candidate_fn: Optional[Callable] = None,
) -> Tuple[Dict[str, List[dict]], Dict[str, Any]]:
    t0 = time.time()
    prec_ppm = float(getattr(cfg_obj, "v82_prec_ppm", 15.0)) if cfg_obj is not None else 15.0
    mass_ppm = float(getattr(cfg_obj, "v82_mass_ppm", 15.0)) if cfg_obj is not None else 15.0
    min_peaks = int(getattr(cfg_obj, "v82_min_peaks", 3)) if cfg_obj is not None else 3
    min_ent_store = max(0.45, float(getattr(cfg_obj, "v82_ent_tau3", 0.55)) - 0.05) if cfg_obj is not None else 0.50
    max_keep = max(8, int(getattr(cfg_obj, "v82_max_inject", 5)) + 3) if cfg_obj is not None else 8
    active_set = set(str(m) for m in active_mids)

    q_scans: List[Tuple[float, int, str, float, np.ndarray, np.ndarray, np.ndarray]] = []
    for r in row_indices:
        mid = str(row_mol_ids[r])
        if mid not in active_set:
            continue
        prec = float(q_features[r, 1])
        if not np.isfinite(prec) or prec <= 10.0:
            continue
        mode = 1 if float(q_features[r, 0]) > 0.5 else -1
        nm = float(neutral_by_mid.get(mid, q_features[r, 7]))
        a = int(q_offsets[r]); b = a + int(q_lengths[r])
        cmz, cp, csq = clean_linear_peaks(q_mzs[a:b], q_ints[a:b], prec, remove_precursor=True, prec_margin=1.5)
        if len(cmz) < min_peaks:
            continue
        q_scans.append((prec, mode, mid, nm, cmz, cp, csq))
    if not q_scans:
        return {str(m): [] for m in active_mids}, {"n_qscans": 0, "wall_sec": 0.0}
    q_scans.sort(key=lambda x: x[0])
    q_precs_sorted = np.array([x[0] for x in q_scans], dtype=np.float64)
    hits_by_mid: Dict[str, Dict[str, dict]] = {str(m): {} for m in active_mids}
    audit: Dict[str, Any] = {
        "n_mols": len(active_mids), "n_qscans": len(q_scans), "sources": {},
        "excluded_nist_A": 0, "excluded_casmi_B": 0, "excluded_ms1_B": 0, "excluded_nist_casmi_C": 0,
    }

    def _match_ref(ref_mode: int, ref_prec: float, ref_mz: np.ndarray, ref_it_lin: np.ndarray, raw_smi: str, src_tag: str) -> int:
        tol = ref_prec * (prec_ppm * 1e-6) + 0.002
        lo = int(np.searchsorted(q_precs_sorted, ref_prec - tol, "left"))
        hi = int(np.searchsorted(q_precs_sorted, ref_prec + tol, "right"))
        if lo >= hi:
            return 0
        if not any(q_scans[qi][1] == ref_mode for qi in range(lo, hi)):
            return 0
        rmz, rp, rsq = clean_linear_peaks(ref_mz, ref_it_lin, ref_prec, remove_precursor=True, prec_margin=1.5)
        if len(rmz) < min_peaks:
            return 0
        parsed_smi = None
        n_upd = 0
        for qi in range(lo, hi):
            q_prec, q_mode, mid, q_nm, qmz, qp, qsq = q_scans[qi]
            if q_mode != ref_mode:
                continue
            if abs(ref_prec - q_prec) > (q_prec * (prec_ppm * 1e-6) + 0.002):
                continue
            ent, cos, k = fast_pair_sims(qmz, qp, qsq, rmz, rp, rsq, tol=0.015)
            if k < min_peaks or ent < min_ent_store:
                continue
            if parsed_smi is None:
                parsed_smi = parse_lib_smiles(raw_smi, parse_candidate_fn=parse_candidate_fn)
            c_smi, k14, mw = parsed_smi
            if not c_smi or not k14 or mw is None:
                return n_upd
            if q_nm > 0.0 and abs(mw - q_nm) / q_nm > (mass_ppm * 1e-6):
                continue
            md = hits_by_mid[mid]
            rec = md.get(k14)
            if rec is None:
                md[k14] = {"ent": ent, "cos": cos, "k": k, "smi": c_smi, "k14": k14, "src": src_tag, "n_scans": 1}
                n_upd += 1
            else:
                rec["n_scans"] = int(rec["n_scans"]) + 1
                if (ent, cos, k) > (rec["ent"], rec["cos"], rec["k"]):
                    rec["ent"] = ent; rec["cos"] = cos; rec["k"] = k; rec["smi"] = c_smi; rec["src"] = src_tag
                    n_upd += 1
        return n_upd

    # Source T: competition train.parquet via casmi-2026-data-prep
    if (bool(getattr(cfg_obj, "v82_include_train_lib", True)) if cfg_obj is not None else True) and train_pack is not None:
        try:
            ts = time.time()
            tf, toff, tlen, tmz, tin, tdf = (train_pack.get(k) for k in ("features", "offsets", "lengths", "mzs", "ints", "targets"))
            if all(x is not None for x in (tf, toff, tlen, tmz, tin, tdf)) and len(tdf) == len(tf):
                t_precs = np.asarray(tf[:, 1], dtype=np.float64)
                t_modes = np.where(np.asarray(tf[:, 0], dtype=np.float32) > 0.5, 1, -1)
                t_idxs = np.flatnonzero(np.isfinite(t_precs) & (t_precs > 10.0) & near_any_sorted(t_precs, q_precs_sorted, 0.04))
                t_smis = tdf["normalized_smiles"].to_numpy()
                nu = 0
                for idx in t_idxs:
                    if exclude_train_rows is not None and int(idx) in exclude_train_rows:
                        continue
                    a = int(toff[idx]); b = a + int(tlen[idx])
                    if b - a >= min_peaks:
                        nu += _match_ref(int(t_modes[idx]), float(t_precs[idx]), tmz[a:b], tin[a:b], str(t_smis[idx]), "T")
                audit["sources"]["T_train"] = {"total": int(len(tf)), "scanned": int(len(t_idxs)), "updates": int(nu), "sec": round(time.time() - ts, 1)}
        except Exception as exc:
            audit["sources"]["T_train"] = {"error": repr(exc)}

    roots = input_roots if input_roots is not None else ["/kaggle/input"]

    def _find(pat: str) -> List[str]:
        out = []
        for rt in roots:
            for p in glob.glob(str(Path(rt) / "**" / pat), recursive=True):
                if "sample_submission" not in p.replace("\\", "/").split("/"):
                    out.append(p)
        return sorted(out, key=len)

    # Source A: ExtLib GNPS-Full (NIST-clean + ext_in**2 linear fix!)
    am, amz, ain = _find("ext_meta.parquet"), _find("ext_mz.npy"), _find("ext_in.npy")
    if am and amz and ain:
        try:
            ts = time.time()
            meta_a = pd.read_parquet(am[0]); mz_a = np.load(amz[0], mmap_mode="r"); in_a = np.load(ain[0], mmap_mode="r")
            bad_a = meta_a["source_library"].astype(str).str.contains(FORBIDDEN_SRC_RE, case=False, na=False).values if "source_library" in meta_a.columns else np.zeros(len(meta_a), dtype=bool)
            audit["excluded_nist_A"] = int(bad_a.sum())
            pa = meta_a["precursor_mz"].astype(np.float64).values
            ia = np.flatnonzero((~bad_a) & np.isfinite(pa) & (pa > 10.0) & near_any_sorted(pa, q_precs_sorted, 0.04))
            ma = np.where(meta_a["ionization_mode"].astype(str).str.lower().str.contains("pos").values, 1, -1)
            sa = meta_a["normalized_smiles"].astype(str).values
            nu = 0
            for idx in ia:
                sq = np.asarray(in_a[idx], dtype=np.float64)
                nu += _match_ref(int(ma[idx]), float(pa[idx]), np.asarray(mz_a[idx], dtype=np.float64), sq * sq, str(sa[idx]), "A")
            audit["sources"]["A_extlib_gnps"] = {"total": int(len(meta_a)), "scanned": int(len(ia)), "updates": int(nu), "sec": round(time.time() - ts, 1)}
            del meta_a, mz_a, in_a; gc.collect()
        except Exception as exc:
            audit["sources"]["A_extlib_gnps"] = {"error": repr(exc)}

    # Source B: MassBankHarmonized (non-CASMI incl. CASMI2013 authors + MS2-only + REAL precursor_mz & adduct!)
    bf = [p for p in _find("spectra.parquet") if "massbank" in p.lower()]
    if bf:
        try:
            ts = time.time()
            mb = pd.read_parquet(bf[0], columns=["smiles", "exact_mass", "precursor_mz", "adduct", "ion_mode", "ms_type", "mzs", "intensities", "is_casmi_subset", "authors", "copyright", "source_institution", "spectrum_id"])
            is_c = mb["is_casmi_subset"].fillna(False).astype(bool).values
            for _col_b in ("authors", "copyright", "source_institution", "spectrum_id"):
                if _col_b in mb.columns:
                    is_c |= mb[_col_b].fillna("").astype(str).str.contains(FORBIDDEN_SRC_RE, case=False, na=False).values
            is_m2 = (mb["ms_type"].astype(str) == "MS2").values
            audit["excluded_casmi_B"] = int(is_c.sum()); audit["excluded_ms1_B"] = int((~is_c & ~is_m2).sum())
            mb_m = np.where(mb["ion_mode"].astype(str).str.lower().str.contains("pos").values, 1, -1)
            rp = mb["precursor_mz"].astype(np.float64).values
            em = mb["exact_mass"].astype(np.float64).fillna(-1.0).values
            ab = mb["adduct"].astype(str).values
            fp = em + np.array([ADDUCT_DELTA.get(a, 1.007276 * int(m)) for a, m in zip(ab, mb_m)], dtype=np.float64)
            ep = np.where(np.isfinite(rp) & (rp > 10.0), rp, fp)
            ib = np.flatnonzero((~is_c) & is_m2 & mb["smiles"].notna().values & np.isfinite(ep) & (ep > 10.0) & near_any_sorted(ep, q_precs_sorted, 0.04))
            sb = mb["smiles"].values; mzb = mb["mzs"].values; inb = mb["intensities"].values
            nu = 0
            for idx in ib:
                nu += _match_ref(int(mb_m[idx]), float(ep[idx]), mzb[idx], inb[idx], str(sb[idx]), "B")
            audit["sources"]["B_massbank"] = {"total": int(len(mb)), "scanned": int(len(ib)), "updates": int(nu), "sec": round(time.time() - ts, 1)}
            del mb; gc.collect()
        except Exception as exc:
            audit["sources"]["B_massbank"] = {"error": repr(exc)}

    # Source C: Prefer OUR MIT-scripted primary open-access `open_ms2_clean` (MSnLib CC-BY-4.0 + direct GNPS2 CC0),
    # falling back to `extlib2` only if `open_ms2_clean` is absent (always applying strict FORBIDDEN_SRC_RE!).
    cm_om, coff_om, cmz_om, cin_om = _find("open_ms2_meta.parquet"), _find("open_ms2_offsets.npy"), _find("open_ms2_mz_flat.npy"), _find("open_ms2_in_flat.npy")
    if cm_om and coff_om and cmz_om and cin_om:
        cm, coff, cmz, cin, c_tag = cm_om, coff_om, cmz_om, cin_om, "C_open_ms2_clean"
    else:
        cm, coff, cmz, cin, c_tag = _find("ext2_meta.parquet"), _find("ext2_offsets.npy"), _find("ext2_mz_flat.npy"), _find("ext2_in_flat.npy"), "C_extlib2"
    if cm and coff and cmz and cin:
        try:
            ts = time.time()
            mc = pd.read_parquet(cm[0]); oc = np.load(coff[0]); mzc = np.load(cmz[0], mmap_mode="r"); inc = np.load(cin[0], mmap_mode="r")
            bad_c = mc["source"].astype(str).str.contains(FORBIDDEN_SRC_RE, case=False, na=False).values if "source" in mc.columns else np.zeros(len(mc), dtype=bool)
            audit["excluded_nist_casmi_C"] = int(bad_c.sum())
            pc = mc["precursor_mz"].astype(np.float64).values
            ic = np.flatnonzero((~bad_c) & np.isfinite(pc) & (pc > 10.0) & near_any_sorted(pc, q_precs_sorted, 0.04))
            mc_m = np.where(mc["ionization_mode"].astype(str).str.lower().str.contains("pos").values, 1, -1)
            sc_col = "normalized_smiles" if "normalized_smiles" in mc.columns else "smiles"
            sc = mc[sc_col].astype(str).values
            nu = 0; nf = len(mzc)
            for idx in ic:
                st = int(oc[idx]); en = int(oc[idx + 1]) if idx + 1 < len(oc) else nf
                if en - st >= min_peaks:
                    nu += _match_ref(int(mc_m[idx]), float(pc[idx]), mzc[st:en], inc[st:en], str(sc[idx]), "C")
            audit["sources"][c_tag] = {"total": int(len(mc)), "scanned": int(len(ic)), "updates": int(nu), "sec": round(time.time() - ts, 1)}
            del mc, oc, mzc, inc; gc.collect()
        except Exception as exc:
            audit["sources"][c_tag] = {"error": repr(exc)}

    out_hits: Dict[str, List[dict]] = {}
    t1 = t2 = t3 = 0
    tau1 = float(getattr(cfg_obj, "v82_ent_tau1", 0.78)) if cfg_obj is not None else 0.78
    tau2 = float(getattr(cfg_obj, "v82_ent_tau2", 0.65)) if cfg_obj is not None else 0.65
    tau3 = float(getattr(cfg_obj, "v82_ent_tau3", 0.55)) if cfg_obj is not None else 0.55
    for m in active_mids:
        ms = str(m)
        sh = sorted(hits_by_mid.get(ms, {}).values(), key=lambda d: (d["ent"], d["cos"], d["k"]), reverse=True)[:max_keep]
        out_hits[ms] = sh
        if sh:
            e0 = float(sh[0]["ent"])
            if e0 >= tau1: t1 += 1
            elif e0 >= tau2: t2 += 1
            elif e0 >= tau3: t3 += 1
    audit["tier1_mols"] = t1; audit["tier2_mols"] = t2; audit["tier3_mols"] = t3
    audit["wall_sec"] = round(time.time() - t0, 1)
    return out_hits, audit


def apply_v82_spectral_library_overlay(
    ranked_by_mol: Dict[str, List[Tuple[str, str, str]]],
    hits_by_mol: Dict[str, List[dict]],
    dca_z_by_mol: Optional[Dict[str, Dict[str, float]]] = None,
    c2ms_by_mol: Optional[Dict[str, Dict[str, float]]] = None,
    cfg_obj: Any = None,
) -> Tuple[Dict[str, List[Tuple[str, str, str]]], Dict[str, Any]]:
    tau1 = float(getattr(cfg_obj, "v82_ent_tau1", 0.78)) if cfg_obj is not None else 0.78
    tau2 = float(getattr(cfg_obj, "v82_ent_tau2", 0.65)) if cfg_obj is not None else 0.65
    tau3 = float(getattr(cfg_obj, "v82_ent_tau3", 0.55)) if cfg_obj is not None else 0.55
    min_peaks = int(getattr(cfg_obj, "v82_min_peaks", 3)) if cfg_obj is not None else 3
    max_inject = int(getattr(cfg_obj, "v82_max_inject", 5)) if cfg_obj is not None else 5
    tie_delta = float(getattr(cfg_obj, "v82_dca_tie_delta", 0.05)) if cfg_obj is not None else 0.05
    tie_w = float(getattr(cfg_obj, "v82_dca_tie_weight", 0.020)) if cfg_obj is not None else 0.020

    out: Dict[str, List[Tuple[str, str, str]]] = dict(ranked_by_mol)
    stats = {"t1_hits": 0, "t1_promoted": 0, "t2_hits": 0, "t3_hits": 0, "dca_tie_flips": 0, "empty_rescued": 0, "t1_mids": []}
    for m, hits in hits_by_mol.items():
        if not hits:
            continue
        elig = [h for h in hits if int(h.get("k", 0)) >= min_peaks and float(h.get("ent", 0.0)) >= tau3]
        if not elig:
            continue
        elig.sort(key=lambda d: (float(d["ent"]), float(d["cos"]), int(d["k"])), reverse=True)
        top_ent = float(elig[0]["ent"])
        z_map = dca_z_by_mol.get(m, {}) if dca_z_by_mol is not None else {}
        c2_map = c2ms_by_mol.get(m, {}) if c2ms_by_mol is not None else {}
        tied_group = [h for h in elig[:max_inject] if (top_ent - float(h["ent"])) <= tie_delta]
        if len(tied_group) >= 2 and (z_map or c2_map):
            z_vals = [float(z_map[h["k14"]]) for h in tied_group if h["k14"] in z_map and np.isfinite(z_map[h["k14"]])]
            z_mu = float(np.mean(z_vals)) if len(z_vals) >= 2 else 0.0
            c2_vals = [float(c2_map[h["k14"]]) for h in tied_group if h["k14"] in c2_map and np.isfinite(c2_map[h["k14"]])]
            c2_mu = float(np.mean(c2_vals)) if len(c2_vals) >= 2 else 0.0
            if len(z_vals) >= 2 or len(c2_vals) >= 2:
                old_top = tied_group[0]["k14"]
                def _tb_key(h):
                    bonus = 0.0
                    if len(z_vals) >= 2 and h["k14"] in z_map:
                        bonus += tie_w * float(np.clip(float(z_map[h["k14"]]) - z_mu, -2.0, 2.0))
                    if len(c2_vals) >= 2 and h["k14"] in c2_map:
                        bonus += 0.04 * float(np.clip(float(c2_map[h["k14"]]) - c2_mu, -0.5, 0.5))
                    return (float(h["ent"]) + bonus, float(h["cos"]))
                tied_group.sort(key=_tb_key, reverse=True)
                if tied_group[0]["k14"] != old_top:
                    stats["dca_tie_flips"] += 1
                t_iks = {h["k14"] for h in tied_group}
                elig = tied_group + [h for h in elig if h["k14"] not in t_iks]

        multi = [h for h in elig[:max_inject] if float(h["ent"]) >= max(tau3, top_ent - 0.12)] or [elig[0]]
        cur = list(out.get(m, [])[:25])
        if not cur:
            stats["empty_rescued"] += 1

        def _inject_at(pos: int, cands: List[dict], tag_prefix: str) -> List[Tuple[str, str, str]]:
            prefix = cur[:pos]
            seen_ik = {x[1] for x in prefix if x[1]}
            seen_smi = {x[0] for x in prefix}
            inserted = []
            for h in cands:
                k14 = h["k14"]; smi = h["smi"]
                if (k14 and k14 in seen_ik) or smi in seen_smi:
                    continue
                ex = next((x for x in cur if (k14 and x[1] == k14) or x[0] == smi), None)
                if ex is not None:
                    inserted.append(ex); seen_smi.add(ex[0])
                    if ex[1]: seen_ik.add(ex[1])
                else:
                    inserted.append((smi, k14, f"{tag_prefix}_{h.get('src', 'L')}"))
                    seen_smi.add(smi)
                    if k14: seen_ik.add(k14)
            tail = [x for x in cur[pos:] if not ((x[1] and x[1] in seen_ik) or x[0] in seen_smi)]
            return (prefix + inserted + tail)[:25]

        if top_ent >= tau1:
            stats["t1_hits"] += 1
            stats["t1_mids"].append(m)
            if not cur or cur[0][1] != multi[0]["k14"]:
                stats["t1_promoted"] += 1
            out[m] = _inject_at(0, multi, "v82_lib1")
        elif top_ent >= tau2:
            stats["t2_hits"] += 1
            out[m] = _inject_at(min(1, len(cur)), multi, "v82_lib2")
        else:
            stats["t3_hits"] += 1
            out[m] = _inject_at(min(2, len(cur)), multi[:3], "v82_lib3")
    return out, stats
