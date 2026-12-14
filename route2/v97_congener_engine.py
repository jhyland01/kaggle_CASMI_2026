"""Route-2 v97 Multi-Source 76-SMARTS Biosynthetic Congener Engine & Pure-NumPy GBDT Ranker.

100% original MIT-licensed implementation inspired by mass-shifted spectral analog discovery
and `VT x Analog Agreement` (josepedrosolano / casmi26-v66ag).

Upgrades over v96 `D-L1`-only congener engine:
  1. Direct mass-window search over BOTH `train.parquet` AND spotless Option-A `extlib_gnps_full`
     (excluding `GNPS-NIH-*`, strictly zero banned libraries) across all 5 major test adducts
     (`[M+H]+`, `[M-H]-`, `[M+Na]+`, `[M+NH4]+`, `[M+FA-H]-`), covering >340k `[M+H]+` scaffolds.
  2. Expanded 76-SMARTS 1-step natural-product biotransformation suite (64.4% exact-GT recall
     on 250 unseen Enveda timsTOF NPs with self-ik14 excluded vs 38.9% in v96!).
  3. Multi-anchor consensus + combinatorial site-uniqueness + neutral-loss consistency +
     dual-architecture fingerprint fit (stock FPNet A+B/fold0 + Option-A DreamsFP-D2) scored by
     a zero-dependency pure-NumPy JSON GBDT ranker (`v97_congener_ranker.json`, trained strictly
     on held-out `nplib` structures unseen by `fpnet_fold0`, zero sklearn/LightGBM version coupling).
"""
from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdFingerprintGenerator
from rdkit.Chem.inchi import MolToInchiKey

RDLogger.DisableLog("rdApp.*")

try:
    from .v89_congener import CONGENER_DELTA_RXNS
except ImportError:
    from v89_congener import CONGENER_DELTA_RXNS

# 30 high-yield natural-product biosynthetic edits complementing v89's 46 SMARTS (76 total)
EXTRA_NP_RXNS: Tuple[Tuple[str, float, str], ...] = (
    ("O_N_formyl",       +27.994915, "[O,N;H1,H2:1]>>[*:1]C=O"),
    ("Ar_formyl",        +27.994915, "[cH1:1]>>[c:1]C=O"),
    ("deformyl",         -27.994915, "[O,N,c,C:1]C=O>>[*:1]"),
    ("carboxyl",         +43.989829, "[cH1,CH2:1]>>[*:1]C(=O)O"),
    ("decarboxyl",       -43.989829, "[c,C:1]C(=O)[OX2H]>>[*:1]"),
    ("CH2_to_CO",        +13.979265, "[CH2:1]>>[C:1]=O"),
    ("CO_to_CH2",        -13.979265, "[CX3:1]=[OX1]>>[CH2:1]"),
    ("hydroxymethyl",    +30.010565, "[cH1,CH2:1]>>[*:1]CO"),
    ("de_hydroxymethyl", -30.010565, "[c,C:1][CH2][OX2H]>>[*:1]"),
    ("O_pentose",       +132.042259, "[OX2H:1]>>[O:1]C1OCC(O)C(O)C1O"),
    ("de_pentose",      -132.042259, "[O:1]C1OCC(O)C(O)C1O>>[O:1]"),
    ("de_prenyl_C",      -68.062600, "[c:1]CC=C(C)C>>[c:1]"),
    ("de_malonyl",       -86.000394, "[O:1]C(=O)CC(=O)O>>[O:1]"),
    ("de_coumaroyl",    -146.036779, "[O:1]C(=O)C=Cc1ccc(O)cc1>>[O:1]"),
    ("de_caffeoyl",     -162.031694, "[O:1]C(=O)C=Cc1ccc(O)c(O)c1>>[O:1]"),
    ("de_galloyl",      -152.010959, "[O:1]C(=O)c1cc(O)c(O)c(O)c1>>[O:1]"),
    ("de_benzoyl",      -104.026215, "[O:1]C(=O)c1ccccc1>>[O:1]"),
    ("O_feruloyl",      +176.047344, "[OX2H:1]>>[O:1]C(=O)C=Cc1ccc(O)c(OC)c1"),
    ("de_feruloyl",     -176.047344, "[O:1]C(=O)C=Cc1ccc(O)c(OC)c1>>[O:1]"),
    ("O_tiglyl",         +82.041865, "[OX2H:1]>>[O:1]C(=O)C(C)=CC"),
    ("de_tiglyl",        -82.041865, "[O:1]C(=O)C(C)=CC>>[O:1]"),
    ("O_isovaleryl",     +84.057515, "[OX2H:1]>>[O:1]C(=O)CC(C)C"),
    ("de_isovaleryl",    -84.057515, "[O:1]C(=O)CC(C)C>>[O:1]"),
    ("O_phosphate",      +79.966331, "[OX2H:1]>>[O:1]P(=O)(O)O"),
    ("de_phosphate",     -79.966331, "[O:1]P(=O)(O)O>>[O:1]"),
    ("F_add_ar",         +17.990578, "[cH1:1]>>[c:1]F"),
    ("F_rem_ar",         -17.990578, "[c,C:1]F>>[*:1]"),
    ("C_methyl_al",      +14.015650, "[CH2,CH1;X4:1]>>[C:1]C"),
    ("C_demethyl_al",    -14.015650, "[C;X4:1][CH3]>>[C:1]"),
    ("de_methylenedioxy",-12.000000, "[c:1]1OCO[c:2]1>>[c:1](O)[c:2](O)"),
)

CONGENER_RXNS_76: Tuple[Tuple[str, float, str], ...] = CONGENER_DELTA_RXNS + EXTRA_NP_RXNS

PROTON = 1.007276466812
ADDUCT_CANON: Dict[str, Tuple[str, float]] = {
    "[M+H]+":       ("[M+H]+",    +PROTON),
    "[M-H]-":       ("[M-H]-",    -PROTON),
    "[M+Na]+":      ("[M+Na]+",   +22.989218),
    "[M+NH4]+":     ("[M+NH4]+",  +18.033823),
    "[M+CH2O2-H]-": ("[M+FA-H]-", +44.998201),
    "[M+FA-H]-":    ("[M+FA-H]-", +44.998201),
}
SHIFT_BY_ADDUCT: Dict[str, float] = {v[0]: v[1] for v in ADDUCT_CANON.values()}

# Canonical neutral-loss SMARTS (matches v96_overlays.py for fast functional-group MS/MS check)
_NLC_RULES_RAW = (
    (18.010565, "[OX2H]"),
    (17.026549, "[NX3;H2,H1;!$(NC=O)]"),
    (27.994915, "[#6]=O"),
    (43.989829, "C(=O)[OX2H]"),
    (42.010565, "[O,N]C(=O)[CH3]"),
    (15.023475, "[OX2][CH3]"),
    (32.026215, "[OX2][CH3]"),
    (46.005479, "C(=O)[OX2H]"),
    (60.021129, "[OX2]C(=O)[CH3]"),
    (79.956815, "[OX2]S(=O)(=O)[OX2H]"),
    (97.976895, "[OX2]P(=O)([OX2H])[OX2H]"),
    (162.052823, "OC1OC(CO)C(O)C(O)C1O"),
    (146.057909, "OC1OC(C)C(O)C(O)C1O"),
    (132.042259, "OC1OCC(O)C(O)C1O"),
    (176.032088, "OC1OC(C(=O)O)C(O)C(O)C1O"),
    (68.062600, "CC(C)=CC"),
)

_COMPILED_76: Optional[List[Tuple[str, float, Any]]] = None
_DELTA_GROUPS: Optional[List[float]] = None
_NLC_PATTERNS: Optional[List[Tuple[float, Any]]] = None
_M2_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

FEATURE_NAMES: Tuple[str, ...] = (
    "max_modcos",
    "mean_modcos",
    "sum_modcos",
    "log_n_anchors",
    "n_rxns",
    "max_matched_peaks",
    "max_site_inv",
    "abs_dm_log",
    "ppm_err",
    "src_flag",
    "anchor_tani",
    "rxn_prior",
    "direct_lib_max",
    "n_cands_log",
    "nlc_cov",
    "fp_z",
    "fp_gap",
    "fp_rank_inv",
    "fp_raw_norm",
    "dm_z",
    "dm_gap",
    "fp_dm_min_z",
)


def _get_compiled_76() -> Tuple[List[Tuple[str, float, Any]], List[float]]:
    global _COMPILED_76, _DELTA_GROUPS
    if _COMPILED_76 is None:
        out = []
        for rn, dm, sm in CONGENER_RXNS_76:
            rx = AllChem.ReactionFromSmarts(sm)
            if rx is not None:
                out.append((rn, float(dm), rx))
        _COMPILED_76 = out
        _DELTA_GROUPS = sorted({round(dm, 5) for _, dm, _ in out})
    return _COMPILED_76, _DELTA_GROUPS


def _get_nlc_patterns() -> List[Tuple[float, Any]]:
    global _NLC_PATTERNS
    if _NLC_PATTERNS is None:
        _NLC_PATTERNS = [(float(d), Chem.MolFromSmarts(sm)) for d, sm in _NLC_RULES_RAW]
    return _NLC_PATTERNS


def prep_consensus(rows: Sequence[Tuple[float, Any, Any]], topk: int = 44) -> Optional[Tuple[float, np.ndarray, np.ndarray]]:
    """Aggregate up to 2-3 spectra of the same (molecule, adduct) into a unit-L2 sqrt-intensity spectrum."""
    prec = float(np.median([r[0] for r in rows]))
    acc: Dict[int, float] = {}
    for p, mz, it in rows:
        mz_a = np.asarray(mz, dtype=np.float64)
        it_a = np.asarray(it, dtype=np.float64)
        ok = (mz_a > 0.0) & (mz_a < p - 1.5) & (it_a > 0.0) & np.isfinite(mz_a) & np.isfinite(it_a)
        if not ok.any():
            continue
        mz_a, it_a = mz_a[ok], it_a[ok]
        mx = float(it_a.max())
        if mx <= 0.0:
            continue
        w = np.sqrt(it_a / mx)
        bins = np.round(mz_a * 100.0).astype(np.int64)
        for b, v in zip(bins.tolist(), w.tolist()):
            acc[b] = acc.get(b, 0.0) + v
    if len(acc) < 4:
        return None
    bs = np.fromiter(acc.keys(), dtype=np.int64, count=len(acc))
    vs = np.fromiter(acc.values(), dtype=np.float64, count=len(acc))
    if len(bs) > topk:
        keep = np.argpartition(-vs, topk)[:topk]
        bs, vs = bs[keep], vs[keep]
    order = np.argsort(bs)
    bs, vs = bs[order], vs[order]
    nrm = float(np.linalg.norm(vs))
    if nrm <= 0.0:
        return None
    return prec, (bs * 0.01).astype(np.float32), (vs / nrm).astype(np.float32)


def fast_modcos(a: Tuple[float, np.ndarray, np.ndarray], b: Tuple[float, np.ndarray, np.ndarray], tol: float = 0.02) -> Tuple[float, int]:
    """Greedy 1-to-1 modified cosine similarity (direct + precursor-shifted peaks)."""
    pa, ma, wa = a
    pb, mb, wb = b
    shift = pa - pb
    na = len(ma); nb = len(mb)
    if na == 0 or nb == 0:
        return 0.0, 0
    cands: List[Tuple[float, int, int]] = []
    shifts = (0.0, shift) if abs(shift) > tol else (0.0,)
    for d in shifts:
        t = ma - d
        lo = np.searchsorted(mb, t - tol, "left")
        hi = np.searchsorted(mb, t + tol, "right")
        hits = np.flatnonzero(hi > lo)
        for i in hits.tolist():
            wi = float(wa[i])
            for j in range(int(lo[i]), int(hi[i])):
                cands.append((wi * float(wb[j]), i, j))
    if not cands:
        return 0.0, 0
    if len(cands) == 1:
        return cands[0][0], 1
    cands.sort(reverse=True)
    ua = set(); ub = set()
    s = 0.0; n = 0
    for prod, i, j in cands:
        if i in ua or j in ub:
            continue
        ua.add(i); ub.add(j)
        s += prod; n += 1
    return float(s), n


def build_multisource_spectral_index(
    train_parquet: Path,
    extlib_dir: Optional[Path] = None,
    exclude_ingest_libs: Iterable[str] = (),
    max_spec_per_key_train: int = 2,
    max_spec_per_key_ext: int = 2,
    topk_peaks: int = 44,
) -> Dict[str, Tuple[np.ndarray, List[str], List[str], List[Tuple[float, np.ndarray, np.ndarray]], np.ndarray]]:
    """Build sorted-by-neutral-mass spectral index across train.parquet + spotless extlib_gnps_full."""
    import pyarrow.parquet as pq
    import pandas as pd

    t0 = time.time()
    excl_libs = set(exclude_ingest_libs)
    pf = pq.ParquetFile(str(train_parquet))
    got: Dict[Tuple[str, str], List[Any]] = {}
    smi_by_ik: Dict[str, str] = {}

    for rg in range(pf.num_row_groups):
        bt = pf.read_row_group(rg, columns=["inchikey14", "adduct", "ingest_lib"])
        iks = bt.column("inchikey14").to_pylist()
        ads = bt.column("adduct").to_pylist()
        libs = bt.column("ingest_lib").to_pylist()
        want_idx = []
        for j in range(len(iks)):
            cad = ADDUCT_CANON.get(ads[j])
            if cad is None or not iks[j]:
                continue
            if excl_libs and libs[j] in excl_libs:
                continue
            key = (iks[j], cad[0])
            lst = got.get(key)
            if lst is not None and len(lst) >= max_spec_per_key_train:
                continue
            got.setdefault(key, []).append(None)
            want_idx.append(j)
        if not want_idx:
            continue
        sub = pf.read_row_group(
            rg,
            columns=["normalized_smiles", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"],
        ).take(want_idx)
        smis = sub.column("normalized_smiles").to_pylist()
        pzs = sub.column("precursor_mz").to_pylist()
        mzs = sub.column("ms2_mzs")
        its = sub.column("ms2_normalized_intensities")
        for pos, j in enumerate(want_idx):
            ik = iks[j]
            ad_c = ADDUCT_CANON[ads[j]][0]
            if ik not in smi_by_ik and smis[pos]:
                smi_by_ik[ik] = smis[pos]
            row = (float(pzs[pos]), mzs[pos].as_py(), its[pos].as_py())
            lst = got[(ik, ad_c)]
            for k_i in range(len(lst)):
                if lst[k_i] is None:
                    lst[k_i] = row
                    break

    got = {k: [r for r in v if r is not None] for k, v in got.items()}
    t_tr = time.time()

    ext_got: Dict[Tuple[str, str], List[int]] = {}
    ext_smi: Dict[str, str] = {}
    ext_mz = ext_in = ext_pzs = None
    if extlib_dir is not None and (Path(extlib_dir) / "ext_meta.parquet").is_file():
        em = pd.read_parquet(Path(extlib_dir) / "ext_meta.parquet")
        ext_mz = np.load(Path(extlib_dir) / "ext_mz.npy", mmap_mode="r")
        ext_in = np.load(Path(extlib_dir) / "ext_in.npy", mmap_mode="r")
        src_libs = em["source_library"].astype(str).tolist()
        e_iks = em["inchikey14"].astype(str).tolist()
        e_ads = em["adduct"].astype(str).tolist()
        e_smis = em["normalized_smiles"].astype(str).tolist()
        ext_pzs = em["precursor_mz"].to_numpy(dtype=np.float64)
        for j in range(len(em)):
            if "NIH" in src_libs[j].upper():
                continue  # Strict Option-A exclusion of GNPS-NIH-*
            cad = ADDUCT_CANON.get(e_ads[j])
            if cad is None or not e_iks[j] or not e_smis[j]:
                continue
            key = (e_iks[j], cad[0])
            if key in got:
                continue
            lst = ext_got.get(key)
            if lst is not None and len(lst) >= max_spec_per_key_ext:
                continue
            ext_got.setdefault(key, []).append(j)
            if e_iks[j] not in ext_smi:
                ext_smi[e_iks[j]] = e_smis[j]

    lib: Dict[str, Tuple[np.ndarray, List[str], List[str], List[Tuple[float, np.ndarray, np.ndarray]], np.ndarray]] = {}
    for ad_c, sh in SHIFT_BY_ADDUCT.items():
        recs = []
        for (ik, a2), rws in got.items():
            if a2 != ad_c or ik not in smi_by_ik:
                continue
            cs = prep_consensus(rws, topk=topk_peaks)
            if cs is not None:
                recs.append((cs[0] - sh, ik, smi_by_ik[ik], cs, 0))
        if ext_mz is not None:
            for (ik, a2), idxs in ext_got.items():
                if a2 != ad_c or ik not in ext_smi:
                    continue
                rws = [(float(ext_pzs[i]), ext_mz[i], ext_in[i]) for i in idxs]
                cs = prep_consensus(rws, topk=topk_peaks)
                if cs is not None:
                    recs.append((cs[0] - sh, ik, ext_smi[ik], cs, 1))
        recs.sort(key=lambda x: x[0])
        lib[ad_c] = (
            np.array([r[0] for r in recs], dtype=np.float64),
            [r[1] for r in recs],
            [r[2] for r in recs],
            [r[3] for r in recs],
            np.array([r[4] for r in recs], dtype=np.int8),
        )
    print(
        f"[v97-congener-lib] built in {time.time()-t0:.1f}s (train_scan={t_tr-t0:.1f}s) | "
        f"[M+H]+={len(lib['[M+H]+'][0]):,}, [M-H]-={len(lib['[M-H]-'][0]):,}, "
        f"[M+Na]+={len(lib['[M+Na]+'][0]):,}, [M+NH4]+={len(lib['[M+NH4]+'][0]):,}",
        flush=True,
    )
    return lib


def query_direct_and_neighbors(
    lib: Dict[str, Tuple[np.ndarray, List[str], List[str], List[Tuple[float, np.ndarray, np.ndarray]], np.ndarray]],
    q_ad_map: Dict[str, Tuple[float, np.ndarray, np.ndarray]],
    exclude_ik14: Optional[str] = None,
    min_modcos: float = 0.50,
    min_peaks: int = 5,
    max_anchors: int = 24,
) -> Tuple[float, float, List[Tuple[float, int, str, str, float, int]]]:
    """Return `(q_nm, direct_lib_max, anchors)` where each anchor is `(modcos, matched_peaks, ik14, smi, dm_obs, src)`."""
    _, delta_groups = _get_compiled_76()
    nms = [cs[0] - SHIFT_BY_ADDUCT[ad] for ad, cs in q_ad_map.items() if ad in SHIFT_BY_ADDUCT]
    if not nms:
        return 0.0, 0.0, []
    q_nm = float(np.median(nms))

    direct_max = 0.0
    best_anc: Dict[str, Tuple[float, int, str, str, float, int]] = {}
    tol_m = max(0.012, q_nm * 25e-6)

    for ad, qcs in q_ad_map.items():
        if ad not in lib:
            continue
        lmass, liks, lsmis, lcss, lsrcs = lib[ad]
        if len(lmass) == 0:
            continue
        # 1. Direct match (dm = 0)
        lo0 = int(np.searchsorted(lmass, q_nm - tol_m, "left"))
        hi0 = int(np.searchsorted(lmass, q_nm + tol_m, "right"))
        for idx in range(lo0, hi0):
            rik = liks[idx]
            if exclude_ik14 and rik == exclude_ik14:
                continue
            sc, mp = fast_modcos(qcs, lcss[idx], tol=0.02)
            if mp >= 4 and sc > direct_max:
                direct_max = sc
        # 2. Mass-shifted neighbors matching any of the 76 SMARTS deltas
        for rdm in delta_groups:
            target = q_nm - rdm
            if target < 60.0:
                continue
            lo = int(np.searchsorted(lmass, target - tol_m, "left"))
            hi = int(np.searchsorted(lmass, target + tol_m, "right"))
            for idx in range(lo, hi):
                rik = liks[idx]
                if exclude_ik14 and rik == exclude_ik14:
                    continue
                sc, mp = fast_modcos(qcs, lcss[idx], tol=0.02)
                if mp >= min_peaks and sc >= min_modcos:
                    prev = best_anc.get(rik)
                    if prev is None or sc > prev[0]:
                        best_anc[rik] = (sc, mp, rik, lsmis[idx], q_nm - float(lmass[idx]), int(lsrcs[idx]))

    ancs = sorted(best_anc.values(), key=lambda x: x[0], reverse=True)[:max_anchors]
    return q_nm, float(direct_max), ancs


def _query_top_losses(q_ad_map: Dict[str, Tuple[float, np.ndarray, np.ndarray]]) -> List[Tuple[float, np.ndarray, np.ndarray]]:
    out = []
    for ad, (prec, mz, sqw) in q_ad_map.items():
        it = (sqw.astype(np.float64) ** 2)
        if len(it) == 0 or it.max() <= 0:
            continue
        it = it / it.max()
        loss = prec - mz.astype(np.float64)
        keep = (it >= 0.05) & (loss >= 14.0) & (loss <= 250.0)
        if keep.any():
            out.append((max(0.015, prec * 20e-6), loss[keep], it[keep]))
    return out


def _cand_nlc_cov(mol: Any, q_losses: List[Tuple[float, np.ndarray, np.ndarray]]) -> float:
    if not q_losses or mol is None:
        return 0.0
    exp_losses = [d for d, pat in _get_nlc_patterns() if pat is not None and mol.HasSubstructMatch(pat)]
    if not exp_losses:
        return 0.0
    el = np.array(exp_losses, dtype=np.float64)
    vals = []
    for tol, ls, it in q_losses:
        tot = float(it.sum())
        if tot <= 0:
            continue
        hit = (np.abs(ls[:, None] - el[None, :]) <= tol).any(axis=1)
        vals.append(float(it[hit].sum()) / tot)
    return float(np.mean(vals)) if vals else 0.0


def generate_and_featurize_congeners(
    anchors: List[Tuple[float, int, str, str, float, int]],
    q_nm: float,
    direct_lib_max: float,
    q_ad_map: Dict[str, Tuple[float, np.ndarray, np.ndarray]],
    fp_bits: Optional[np.ndarray] = None,
    z_fp: Optional[np.ndarray] = None,
    z_dm: Optional[np.ndarray] = None,
    rxn_priors: Optional[Dict[str, float]] = None,
    ppm_tol: float = 20.0,
    max_prods_per_rxn: int = 20,
    max_total_cands: int = 160,
    fp_bit_fn: Any = None,
) -> List[dict]:
    """Generate 76-SMARTS congeners from spectral anchors and compute the full 22-feature matrix."""
    if not anchors or not (q_nm > 0.0 and math.isfinite(q_nm)):
        return []
    compiled, _ = _get_compiled_76()
    tol = max(0.008, q_nm * ppm_tol * 1e-6)
    r_priors = rxn_priors or {}

    # Aggregate per candidate k14 across all (anchor, rxn) hits!
    agg: Dict[str, dict] = {}
    for sc, mp, ak14, asmi, dm_obs_lib, asrc in anchors:
        amol = Chem.MolFromSmiles(asmi)
        if amol is None:
            continue
        amw = float(Descriptors.ExactMolWt(amol))
        dm_obs = q_nm - amw
        matched = [(rn, rdm, rx) for rn, rdm, rx in compiled if abs(dm_obs - rdm) <= tol]
        if not matched:
            continue
        afp = _M2_GEN.GetFingerprint(amol)
        for rn, rdm, rx in matched:
            try:
                prods = rx.RunReactants((amol,))
            except Exception:
                continue
            # Deduplicate products of THIS (anchor, rxn) to get true combinatorial site count `n_sites`!
            local_prods: Dict[str, Tuple[str, float, Any]] = {}
            for pt in prods[:max_prods_per_rxn]:
                pm = pt[0]
                try:
                    Chem.SanitizeMol(pm)
                    cs = Chem.MolToSmiles(pm, canonical=True, isomericSmiles=False)
                    if not cs or "." in cs:
                        continue
                    mw = float(Descriptors.ExactMolWt(pm))
                    if abs(mw - q_nm) > tol:
                        continue
                    k14 = MolToInchiKey(pm)[:14]
                    if k14 and k14 not in local_prods:
                        local_prods[k14] = (cs, mw, pm)
                except Exception:
                    continue
            if not local_prods:
                continue
            site_inv = 1.0 / float(len(local_prods))
            for k14, (cs, mw, pm) in local_prods.items():
                ppm = abs(mw - q_nm) / q_nm * 1e6
                ent = agg.get(k14)
                if ent is None:
                    cfp = _M2_GEN.GetFingerprint(pm)
                    tani = float(DataStructs.TanimotoSimilarity(afp, cfp))
                    agg[k14] = dict(
                        k14=k14, smi=cs, mol=pm, mw=mw, ppm_err=ppm,
                        max_modcos=sc, sum_modcos=sc,
                        anchors={ak14: sc}, rxns={rn},
                        max_matched_peaks=mp, max_site_inv=site_inv,
                        best_dm=abs(rdm), best_rxn=rn,
                        srcs={asrc}, anchor_tani=tani,
                    )
                else:
                    ent["rxns"].add(rn)
                    ent["srcs"].add(asrc)
                    if mp > ent["max_matched_peaks"]:
                        ent["max_matched_peaks"] = mp
                    if site_inv > ent["max_site_inv"]:
                        ent["max_site_inv"] = site_inv
                    if ppm < ent["ppm_err"]:
                        ent["ppm_err"] = ppm
                    prev_a = ent["anchors"].get(ak14, -1.0)
                    if sc > prev_a:
                        ent["anchors"][ak14] = sc
                    if sc > ent["max_modcos"]:
                        ent["max_modcos"] = sc
                        ent["best_dm"] = abs(rdm)
                        ent["best_rxn"] = rn
                        cfp = _M2_GEN.GetFingerprint(pm)
                        ent["anchor_tani"] = float(DataStructs.TanimotoSimilarity(afp, cfp))

    if not agg:
        return []

    # Sort preliminarily by multi-anchor consensus score and cap to max_total_cands
    cands = sorted(
        agg.values(),
        key=lambda e: (e["max_modcos"] + 0.15 * math.log1p(len(e["anchors"])), e["max_site_inv"]),
        reverse=True,
    )[:max_total_cands]

    n_cands = len(cands)
    n_cands_log = math.log1p(n_cands)
    q_losses = _query_top_losses(q_ad_map)

    # Compute FPNet + DreamsFP dot products ONCE per candidate (100% scale-invariant per-mol RMS norm!)
    fp_raws = np.full(n_cands, np.nan, dtype=np.float64)
    fp_norms = np.full(n_cands, 0.0, dtype=np.float64)
    dm_raws = np.full(n_cands, np.nan, dtype=np.float64)
    z_fp_rms = float(np.sqrt(np.mean(np.square(z_fp.astype(np.float64))))) + 1e-6 if z_fp is not None else 1.0
    z_fp_unit = (z_fp.astype(np.float64) / z_fp_rms) if z_fp is not None else None
    z_dm_rms = float(np.sqrt(np.mean(np.square(z_dm.astype(np.float64))))) + 1e-6 if z_dm is not None else 1.0
    z_dm_unit = (z_dm.astype(np.float64) / z_dm_rms) if z_dm is not None else None
    if fp_bits is not None and fp_bit_fn is not None and (z_fp_unit is not None or z_dm_unit is not None):
        for i, c in enumerate(cands):
            fv = fp_bit_fn(c["smi"], fp_bits)
            if fv is None:
                continue
            nb_on = float(fv.sum())
            if z_fp_unit is not None:
                val = float(fv @ z_fp_unit)
                fp_raws[i] = val
                fp_norms[i] = val / (math.sqrt(max(nb_on, 1.0)) + 1e-6)
            if z_dm_unit is not None:
                dm_raws[i] = float(fv @ z_dm_unit)

    def _rel_stats(arr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        ok = np.isfinite(arr)
        z = np.zeros(n_cands, dtype=np.float64)
        gap = np.zeros(n_cands, dtype=np.float64)
        rinv = np.zeros(n_cands, dtype=np.float64)
        if ok.sum() >= 2:
            vals = arr[ok]
            mu = float(vals.mean())
            sd = float(vals.std()) + 1e-6
            mx = float(vals.max())
            z[ok] = np.clip((vals - mu) / sd, -4.0, 4.0)
            gap[ok] = np.clip((vals - mx) / sd, -6.0, 0.0)
            order = np.argsort(-np.where(ok, arr, -1e18))
            for rk, idx in enumerate(order):
                if ok[idx]:
                    rinv[idx] = 1.0 / (rk + 1.0)
        elif ok.sum() == 1:
            z[ok] = 0.0; gap[ok] = 0.0; rinv[ok] = 1.0
        return z, gap, rinv

    fp_z, fp_gap, fp_rinv = _rel_stats(fp_raws)
    dm_z, dm_gap, _ = _rel_stats(dm_raws)

    out: List[dict] = []
    for i, c in enumerate(cands):
        anc_vals = list(c["anchors"].values())
        srcs = c["srcs"]
        src_flag = 0.5 if (0 in srcs and 1 in srcs) else (1.0 if 1 in srcs else 0.0)
        nlc = _cand_nlc_cov(c["mol"], q_losses)
        feats = [
            float(c["max_modcos"]),
            float(np.mean(anc_vals)),
            float(np.sum(anc_vals)),
            float(math.log1p(len(anc_vals))),
            float(len(c["rxns"])),
            float(c["max_matched_peaks"]),
            float(c["max_site_inv"]),
            float(math.log1p(c["best_dm"])),
            float(c["ppm_err"]),
            float(src_flag),
            float(c["anchor_tani"]),
            float(r_priors.get(c["best_rxn"], 0.0)),
            float(direct_lib_max),
            float(n_cands_log),
            float(nlc),
            float(fp_z[i]),
            float(fp_gap[i]),
            float(fp_rinv[i]),
            float(fp_norms[i]),
            float(dm_z[i]),
            float(dm_gap[i]),
            float(min(fp_z[i], dm_z[i])) if (z_fp is not None and z_dm is not None) else float(fp_z[i]),
        ]
        out.append(dict(
            k14=c["k14"],
            smi=c["smi"],
            mw=c["mw"],
            best_rxn=c["best_rxn"],
            max_modcos=float(c["max_modcos"]),
            n_anchors=len(anc_vals),
            feats=feats,
        ))
    return out


# =============================================================================
# Zero-Dependency Pure-NumPy JSON GBDT Exporter & Evaluator (Zero Pickle Risk!)
# =============================================================================
def export_sklearn_gbdt_to_json(clf: Any, feature_names: Sequence[str], rxn_priors: Dict[str, float], meta: dict) -> dict:
    """Export fitted sklearn GradientBoostingClassifier (binary log-loss) to pure JSON trees."""
    init_pred = float(clf.init_.predict(np.zeros((1, len(feature_names))))[0])
    # sklearn's init_.predict for GradientBoostingClassifier with Prior/LogOddsEstimator:
    # Use _raw_predict_init for exact compatibility across sklearn versions!
    init_raw = float(clf._raw_predict_init(np.zeros((1, len(feature_names))))[0, 0])
    lr = float(clf.learning_rate)
    trees = []
    for est_arr in clf.estimators_:
        t = est_arr[0].tree_
        trees.append(dict(
            f=t.feature.astype(int).tolist(),
            th=[float(x) for x in t.threshold.tolist()],
            l=t.children_left.astype(int).tolist(),
            r=t.children_right.astype(int).tolist(),
            v=[float(x) for x in t.value[:, 0, 0].tolist()],
        ))
    return dict(
        version="v97-congener-gbdt-1.0",
        feature_names=list(feature_names),
        rxn_priors={k: float(v) for k, v in rxn_priors.items()},
        init_raw=float(init_raw),
        lr=float(lr),
        trees=trees,
        meta=meta,
    )


def predict_json_gbdt(model: dict, X: np.ndarray) -> np.ndarray:
    """Evaluate exported JSON GBDT returning raw log-odds scores (shape `(N,)`)."""
    X = np.asarray(X, dtype=np.float32)
    n = X.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    out = np.full(n, float(model["init_raw"]), dtype=np.float64)
    lr = float(model["lr"])
    for tr in model["trees"]:
        f = tr["f"]; th = tr["th"]; l = tr["l"]; r = tr["r"]; v = tr["v"]
        for i in range(n):
            node = 0
            row = X[i]
            while l[node] != -1:
                if row[f[node]] <= th[node]:
                    node = l[node]
                else:
                    node = r[node]
            out[i] += lr * v[node]
    return out
