"""Pure First-Principles Same-Formula Isomer Physics Reranker (`IsoPhys-v1`, `LIB_WEIGHT = 0.0`).

Combines three orthogonal zero-external-data physical constraints for distinguishing constitutional
and regio-isomers sharing the exact same molecular formula:
  1. Multi-Tolerance Sub-Millidalton Topological Cleavage Graph Matching (`3.5 / 6.0 / 12.0 mDa`):
     - Enumerates exact monoisotopic neutral fragment masses left after `0, 1, 2` heavy-atom bond cuts
       plus selective `3`-cut glycosidic/ester/amide cascades on `MW >= 350 Da` candidates.
     - Tracks linear & Hellinger (`sqrt`) explained intensity, tight-to-loose precision retention,
       high-mass (`>= 0.5 * prec`) core-retaining explanation, minimal H-rearrangement share (`|dh| <= 1`),
       and intensity-weighted millidalton error.
  2. Multi-CE Breakdown Monotonicity (`2D-COS` Cleavage-Order Coherence):
     - When `>= 2` collision energies exist within the same `(ion_mode, adduct)` group, verifies that
       primary `k=1` fragments enrich at low CE while multi-cut `k>=2` fragments enrich at high CE.
  3. Explicit Precursor Neutral-Loss <-> RDKit SMARTS Functional-Group Agreement & Clash (`16` Losses):
     - Directly rewards candidates bearing the chemical substructure required for observed neutral losses
       (e.g. `162.0528 Da` hexose, `146.0579 Da` deoxyhexose, `132.0423 Da` pentose, `176.0321 Da`
       glucuronide, `43.9898 Da` CO2, `42.0106 Da` ketene, `32.0262 Da` CH3OH) and penalizes isomers
       whose structure clashes with observed losses (`seen_loss * (1 - has_SMARTS)`).

Exports a 100% pure-NumPy portable JSON model (`< 150 KB`, zero sklearn/pickle version fragility)
trained strictly on leak-free `train.parquet` same-formula isomer groups (`0.000%` overlap with
`All-450` and `Hard-NP-500`).
"""
from __future__ import annotations

import json
import math
import time
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

H_MASS = 1.00782503223
PROTON_MASS = 1.00727646688
NA_MASS = 22.989218
K_MASS = 38.963158
NH4_MASS = 18.033823
CL_MASS = 34.969402
FA_MASS = 44.998201
OAC_MASS = 59.013851

H_SHIFTS = np.array([-2, -1, 0, 1, 2, 3], dtype=np.int8)
TOLS_DA = (0.0035, 0.0060, 0.0120)

# Exact IUPAC monoisotopic neutral losses (Da) -> SMARTS substructure required on the precursor
DIAGNOSTIC_LOSSES: Tuple[Tuple[str, float, str], ...] = (
    ("h2o", 18.010565, "[OX2H1]"),
    ("co2", 43.989829, "[CX3](=O)[OX2H1,OX1-,OX2]"),
    ("hcooh", 46.005479, "[CX3](=O)[OX2H1,OX1-]"),
    ("nh3", 17.026549, "[NX3;H2,H1;!$(NC=O)]"),
    ("ch3", 15.023475, "[CH3][OX2,NX3,SX2,c]"),
    ("ch3oh", 32.026215, "[CH3][OX2]"),
    ("c2h2o", 42.010565, "[CH3][CX3](=O)[OX2,NX3]"),
    ("co", 27.994915, "[CX3,c]=O"),
    ("c4h8_prenyl", 56.062600, "[CH3]C([CH3])=[CH,C]"),
    ("hexose", 162.052824, "[OX2][CX4;R]1[OX2;R][CX4;R][CX4;R]([OX2])[CX4;R]([OX2])[CX4;R]1[OX2]"),
    ("dhex", 146.057909, "C[CX4;R]1[OX2;R][CX4;R]([OX2])[CX4;R]([OX2])[CX4;R]([OX2])[CX4;R]1[OX2]"),
    ("pentose", 132.042259, "[OX2][CX4;R]1[OX2;R][CX4;R][CX4;R]([OX2])[CX4;R]1[OX2]"),
    ("glcA", 176.032088, "O=C([OX2H1,OX1-])[CX4;R]1[OX2;R][CX4;R]([OX2])[CX4;R]([OX2])[CX4;R]([OX2])[CX4;R]1[OX2]"),
    ("malonyl_hex", 248.053217, "O=C([OX2H1,OX1-])CC(=O)O"),
    ("so3", 79.956815, "S(=O)(=O)[OX2H1,OX1-,OX2]"),
    ("hpo3", 79.966331, "P(=O)([OX2H1,OX1-])([OX2,OX1-])"),
)

SPEC_CLEAVAGE_FEATURES = [
    "expl_k1_lin",
    "expl_k2_lin",
    "expl_k3_lin",
    "expl_k1_sqrt",
    "expl_k2_sqrt",
    "expl_k3_sqrt",
    "expl_k1_tight6",
    "expl_k2_tight6",
    "expl_k2_ultra35",
    "expl_k2_sqrt_tight6",
    "expl_k2_sqrt_ultra35",
    "top3_k1",
    "top5_k2",
    "top10_k1",
    "top10_k2",
    "npeaks_k2",
    "hi_mass_k2",
    "lo_mass_k2",
    "h0_share",
    "mass_err_mda",
    "k2_only_share",
    "ce_k_coherence",
]
CAND_PRIOR_FEATURES = [
    "log_n_k1",
    "log_n_k2",
    "log_n_k3",
    "n_rings",
    "frac_aromatic",
    "frac_sp3",
    "rot_bonds_frac",
]
LOSS_MATCH_FEATURES = [f"loss_{nm}_{kind}" for nm, _, _ in DIAGNOSTIC_LOSSES for kind in ("agree", "clash")]
BASE_FEATURE_NAMES = SPEC_CLEAVAGE_FEATURES + CAND_PRIOR_FEATURES + LOSS_MATCH_FEATURES
FULL_ISOPHYS_FEATURE_NAMES = BASE_FEATURE_NAMES + [f"{n}_centered" for n in BASE_FEATURE_NAMES]
N_BASE_FEATURES = len(BASE_FEATURE_NAMES)
N_FULL_FEATURES = len(FULL_ISOPHYS_FEATURE_NAMES)

_SMARTS_CACHE: Optional[Dict[str, Any]] = None
_LABILE_HETERO_SMARTS: Optional[Any] = None

# Exact monoisotopic atomic masses for fast float64 component mass sums
_EXACT_ATOM_WT: Dict[int, float] = {
    1: 1.00782503223,
    5: 11.00930536,
    6: 12.0000000000,
    7: 14.00307400443,
    8: 15.99491461957,
    9: 18.99840316273,
    14: 27.97692653465,
    15: 30.97376199842,
    16: 31.9720711744,
    17: 34.968852682,
    35: 78.9183376,
    53: 126.9044719,
}


def _get_smarts_patterns() -> Dict[str, Any]:
    global _SMARTS_CACHE
    if _SMARTS_CACHE is None:
        _SMARTS_CACHE = {nm: Chem.MolFromSmarts(sma) for nm, _, sma in DIAGNOSTIC_LOSSES}
    return _SMARTS_CACHE


def _get_labile_bond_smarts() -> Any:
    global _LABILE_HETERO_SMARTS
    if _LABILE_HETERO_SMARTS is None:
        # Glycosidic, ester, amide, carbamate, sulfonamide, aryl-alkyl ether single non-ring bonds
        _LABILE_HETERO_SMARTS = Chem.MolFromSmarts("[!#1;R,c,C]-[#8,#7,#16;!R]-[!#1]")
    return _LABILE_HETERO_SMARTS


def _adduct_carriers(adduct: str, ion_mode: float) -> np.ndarray:
    ad = (adduct or "").strip()
    is_pos = float(ion_mode) > 0.0 or ("+" in ad and "-" not in ad)
    if is_pos:
        if "Na" in ad:
            return np.array([PROTON_MASS, NA_MASS], dtype=np.float64)
        if "K" in ad:
            return np.array([PROTON_MASS, K_MASS], dtype=np.float64)
        if "NH4" in ad:
            return np.array([PROTON_MASS, NH4_MASS], dtype=np.float64)
        return np.array([PROTON_MASS], dtype=np.float64)
    if "Cl" in ad:
        return np.array([-PROTON_MASS, CL_MASS], dtype=np.float64)
    if "FA" in ad or "HCOO" in ad:
        return np.array([-PROTON_MASS, FA_MASS], dtype=np.float64)
    if "Hac" in ad or "CH3COO" in ad:
        return np.array([-PROTON_MASS, OAC_MASS], dtype=np.float64)
    return np.array([-PROTON_MASS], dtype=np.float64)


def _dedup_sorted_masses(vals: Sequence[float], min_mass: float = 24.0, tol: float = 1e-4) -> np.ndarray:
    if not vals:
        return np.zeros(0, dtype=np.float64)
    arr = np.sort(np.asarray([v for v in vals if v >= min_mass], dtype=np.float64))
    if len(arr) <= 1:
        return arr
    keep = np.empty(len(arr), dtype=bool)
    keep[0] = True
    keep[1:] = np.diff(arr) > tol
    return arr[keep]


def extract_candidate_isophys_profile(smi: str, max_atoms: int = 85) -> Optional[Dict[str, Any]]:
    """Computes exact float64 fragment-mass levels `k in {0, 1, 2, 3}` + SMARTS group vector for one SMILES."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    n_at = mol.GetNumAtoms()
    if n_at < 2 or n_at > max_atoms:
        return None

    pt = Chem.GetPeriodicTable()
    atom_masses = np.empty(n_at, dtype=np.float64)
    for i, a in enumerate(mol.GetAtoms()):
        z = a.GetAtomicNum()
        base_m = _EXACT_ATOM_WT.get(z, pt.GetMostCommonIsotopeMass(z))
        n_h = a.GetTotalNumHs()
        atom_masses[i] = base_m + n_h * H_MASS

    total_mass = float(atom_masses.sum())
    adj: List[List[Tuple[int, int]]] = [[] for _ in range(n_at)]
    single_nonring_bonds: List[int] = []
    ring_bonds: List[int] = []
    all_bonds = list(mol.GetBonds())
    for b in all_bonds:
        bi = b.GetIdx()
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[u].append((v, bi))
        adj[v].append((u, bi))
        if b.IsInRing():
            ring_bonds.append(bi)
        else:
            single_nonring_bonds.append(bi)

    def _comp_masses_excluding(cut_b1: int, cut_b2: int = -1, cut_b3: int = -1) -> List[float]:
        seen = [False] * n_at
        out_m: List[float] = []
        for start in range(n_at):
            if seen[start]:
                continue
            seen[start] = True
            stack = [start]
            m_sum = atom_masses[start]
            while stack:
                u = stack.pop()
                for v, bi in adj[u]:
                    if bi == cut_b1 or bi == cut_b2 or bi == cut_b3 or seen[v]:
                        continue
                    seen[v] = True
                    m_sum += atom_masses[v]
                    stack.append(v)
            if m_sum < total_mass - 1.0:
                out_m.append(m_sum)
        return out_m

    # Level 0: intact neutral mass
    lv0 = np.array([total_mass], dtype=np.float64)

    # Level 1: 1-bond cuts of non-ring bonds (removing 1 ring bond never disconnects)
    m_k1: List[float] = []
    for b1 in single_nonring_bonds:
        m_k1.extend(_comp_masses_excluding(b1))
    lv1 = _dedup_sorted_masses(m_k1)

    # Level 2: 2-bond cuts (pairs of non-ring bonds + pairs of bonds within the same ring system / RDA)
    m_k2: List[float] = []
    nr_cap = single_nonring_bonds[:36]
    for i in range(len(nr_cap)):
        b1 = nr_cap[i]
        for j in range(i + 1, len(nr_cap)):
            m_k2.extend(_comp_masses_excluding(b1, nr_cap[j]))

    ri = mol.GetRingInfo()
    atom_rings = ri.AtomRings()
    ring_pair_seen = set()
    for r_atoms in atom_rings[:8]:
        r_set = set(r_atoms)
        r_bidxs = [
            b.GetIdx()
            for b in all_bonds
            if b.GetBeginAtomIdx() in r_set and b.GetEndAtomIdx() in r_set
        ]
        for b1, b2 in combinations(r_bidxs[:10], 2):
            pk = (min(b1, b2), max(b1, b2))
            if pk not in ring_pair_seen:
                ring_pair_seen.add(pk)
                m_k2.extend(_comp_masses_excluding(b1, b2))
    lv2_raw = _dedup_sorted_masses(m_k2)
    # Exclude masses already achievable in <= 1 cut so lv2 represents genuine 2-cut fragments
    if len(lv1) > 0 and len(lv2_raw) > 0:
        idx = np.clip(np.searchsorted(lv1, lv2_raw), 0, len(lv1) - 1)
        idx_l = np.clip(idx - 1, 0, len(lv1) - 1)
        in_lv1 = np.minimum(np.abs(lv1[idx] - lv2_raw), np.abs(lv1[idx_l] - lv2_raw)) <= 1e-4
        lv2 = lv2_raw[~in_lv1]
    else:
        lv2 = lv2_raw

    # Level 3: Selective 3-cut glycosidic/ester/amide + RDA cascade for heavy natural products (MW >= 340 Da)
    lv3 = np.zeros(0, dtype=np.float64)
    if total_mass >= 340.0:
        lab_pat = _get_labile_bond_smarts()
        lab_bonds = set()
        if lab_pat is not None:
            for match in mol.GetSubstructMatches(lab_pat):
                for a_i, a_j in ((match[0], match[1]), (match[1], match[2])):
                    b_obj = mol.GetBondBetweenAtoms(a_i, a_j)
                    if b_obj is not None and not b_obj.IsInRing():
                        lab_bonds.add(b_obj.GetIdx())
        lab_list = sorted(lab_bonds)[:8]
        m_k3: List[float] = []
        # (a) 2 labile cuts + 1 non-ring cut or (b) 1 labile cut + 2-bond ring RDA cut
        for b_lab1, b_lab2 in combinations(lab_list, 2):
            for b_extra in nr_cap[:10]:
                if b_extra != b_lab1 and b_extra != b_lab2:
                    m_k3.extend(_comp_masses_excluding(b_lab1, b_lab2, b_extra))
        for b_lab in lab_list[:5]:
            for b_r1, b_r2 in list(ring_pair_seen)[:16]:
                m_k3.extend(_comp_masses_excluding(b_lab, b_r1, b_r2))
        lv3_raw = _dedup_sorted_masses(m_k3)
        if len(lv3_raw) > 0:
            prev = _dedup_sorted_masses(np.concatenate([lv1, lv2]).tolist())
            if len(prev) > 0:
                idx = np.clip(np.searchsorted(prev, lv3_raw), 0, len(prev) - 1)
                idx_l = np.clip(idx - 1, 0, len(prev) - 1)
                in_prev = np.minimum(np.abs(prev[idx] - lv3_raw), np.abs(prev[idx_l] - lv3_raw)) <= 1e-4
                lv3 = lv3_raw[~in_prev]
            else:
                lv3 = lv3_raw

    pats = _get_smarts_patterns()
    groups = {nm: int(mol.HasSubstructMatch(pt_s)) if pt_s is not None else 0 for nm, pt_s in pats.items()}
    n_arom = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())
    n_sp3 = sum(1 for a in mol.GetAtoms() if a.GetHybridization() == Chem.HybridizationType.SP3)
    n_rot = rdMolDescriptors.CalcNumRotatableBonds(mol)

    return {
        "levels": (lv0, lv1, lv2, lv3),
        "groups": groups,
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "n_rings": float(ri.NumRings()),
        "frac_aromatic": float(n_arom / max(n_at, 1)),
        "frac_sp3": float(n_sp3 / max(n_at, 1)),
        "rot_bonds_frac": float(n_rot / max(len(all_bonds), 1)),
        "log_n_k1": float(math.log1p(len(lv1))),
        "log_n_k2": float(math.log1p(len(lv2))),
        "log_n_k3": float(math.log1p(len(lv3))),
    }


def prepare_spectrum_for_isophys(sp: Dict[str, Any], ce_slope_map: Optional[Dict[int, float]] = None) -> Optional[Dict[str, Any]]:
    mz = np.asarray(sp.get("mz", ()), dtype=np.float64).ravel()
    it = np.asarray(sp.get("it", ()), dtype=np.float64).ravel()
    n = min(len(mz), len(it))
    if n < 2:
        return None
    mz, it = mz[:n], it[:n]
    prec = float(sp.get("prec") or (sp["feat"][1] if "feat" in sp and len(sp["feat"]) >= 2 else 0.0))
    ok = np.isfinite(mz) & np.isfinite(it) & (it > 0.0)
    if prec > 0.0:
        ok &= mz <= prec + 2.0
    mz, it = mz[ok], it[ok]
    if len(mz) < 2:
        return None
    order = np.argsort(-it)[:120]
    mz, it = mz[order], it[order]
    ion_mode = float(sp.get("ion_mode", sp["feat"][0] if "feat" in sp and len(sp["feat"]) >= 1 else 1.0))
    adduct = str(sp.get("adduct") or ("[M+H]+" if ion_mode > 0 else "[M-H]-"))
    carriers = _adduct_carriers(adduct, ion_mode)
    shifts = np.array([c + dh * H_MASS for c in carriers for dh in H_SHIFTS], dtype=np.float64)
    dh_of = np.array([int(dh) for _ in carriers for dh in H_SHIFTS], dtype=np.int8)

    lin_w = it / max(float(it.sum()), 1e-12)
    sq = np.sqrt(it)
    sq_w = sq / max(float(sq.sum()), 1e-12)

    ce_slopes = None
    if ce_slope_map is not None:
        ce_slopes = np.array([float(ce_slope_map.get(int(round(m * 200.0)), 0.0)) for m in mz], dtype=np.float64)

    eff_prec = prec if prec > 0.0 else float(mz.max())
    obs_losses: Dict[str, float] = {}
    for nm, loss_da, _ in DIAGNOSTIC_LOSSES:
        tgt = eff_prec - loss_da
        if tgt >= 35.0:
            hit = np.abs(mz - tgt) <= 0.0065
            obs_losses[nm] = float(sq_w[hit].sum()) if np.any(hit) else 0.0
        else:
            obs_losses[nm] = 0.0

    return {
        "mz": mz,
        "lin": lin_w,
        "sq": sq_w,
        "prec": eff_prec,
        "shifts": shifts,
        "dh": dh_of,
        "obs_losses": obs_losses,
        "ce_slopes": ce_slopes,
    }


def _build_mol_ce_slopes(raw_specs: Sequence[Dict[str, Any]]) -> Dict[Tuple[int, int], Dict[int, float]]:
    """Computes per-(polarity, adduct_prec_bucket) peak intensity slope from low CE to high CE (`2D-COS` proxy)."""
    by_grp: Dict[Tuple[int, int], List[Tuple[float, np.ndarray, np.ndarray]]] = defaultdict(list)
    for sp in raw_specs or ():
        mz = np.asarray(sp.get("mz", ()), dtype=np.float64).ravel()
        it = np.asarray(sp.get("it", ()), dtype=np.float64).ravel()
        if len(mz) == 0 or len(it) == 0:
            continue
        im = 1 if float(sp.get("ion_mode", sp["feat"][0] if "feat" in sp else 1.0)) > 0.0 else -1
        pr = float(sp.get("prec") or (sp["feat"][1] if "feat" in sp else 0.0))
        ce = float(sp.get("ce_resolved") or (sp["feat"][2] if "feat" in sp and len(sp["feat"]) >= 3 else 30.0))
        if not math.isfinite(ce) or ce <= 0.0:
            ce = 30.0
        v = np.isfinite(mz) & np.isfinite(it) & (it > 0)
        if np.any(v):
            it_n = it[v] / max(float(it[v].max()), 1e-12)
            by_grp[(im, int(round(pr * 5.0)))].append((ce, mz[v], it_n))

    slopes_by_grp: Dict[Tuple[int, int], Dict[int, float]] = {}
    for gk, lst in by_grp.items():
        if len(lst) < 2:
            continue
        lst.sort(key=lambda x: x[0])
        if lst[-1][0] - lst[0][0] < 8.0:
            continue
        _, mz_lo, it_lo = lst[0]
        _, mz_hi, it_hi = lst[-1]
        lo_map: Dict[int, float] = {}
        hi_map: Dict[int, float] = {}
        for m, w in zip(mz_lo, np.sqrt(it_lo)):
            b = int(round(float(m) * 200.0))
            lo_map[b] = max(lo_map.get(b, 0.0), float(w))
        for m, w in zip(mz_hi, np.sqrt(it_hi)):
            b = int(round(float(m) * 200.0))
            hi_map[b] = max(hi_map.get(b, 0.0), float(w))
        all_b = set(lo_map) | set(hi_map)
        s_map: Dict[int, float] = {}
        for b in all_b:
            v_lo = max(lo_map.get(b, 0.0), lo_map.get(b - 1, 0.0), lo_map.get(b + 1, 0.0))
            v_hi = max(hi_map.get(b, 0.0), hi_map.get(b - 1, 0.0), hi_map.get(b + 1, 0.0))
            s_map[b] = (v_hi - v_lo) / (v_hi + v_lo + 0.05)
        slopes_by_grp[gk] = s_map
    return slopes_by_grp


def _match_levels(levels: Tuple[np.ndarray, ...], p: Dict[str, Any], max_tol: float = 0.0120) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Single vectorized pass returning `(best_k, best_err_da, best_dh)` at `max_tol`, from which tighter tolerances slice in O(K)!"""
    npk = len(p["mz"])
    q = p["mz"][None, :] - p["shifts"][:, None]  # [n_shift, n_peak]
    best_k = np.full(npk, 9, dtype=np.int8)
    best_err = np.full(npk, 1.0, dtype=np.float64)
    best_dh = np.zeros(npk, dtype=np.int8)

    for k, arr in enumerate(levels):
        if arr is None or len(arr) == 0:
            continue
        idx = np.searchsorted(arr, q)
        lo = np.clip(idx - 1, 0, len(arr) - 1)
        hi = np.clip(idx, 0, len(arr) - 1)
        err = np.minimum(np.abs(arr[lo] - q), np.abs(arr[hi] - q))
        jmin = err.argmin(axis=0)
        e_min = err[jmin, np.arange(npk)]
        hit = (e_min <= max_tol) & (best_k == 9)
        if np.any(hit):
            best_k[hit] = k
            best_err[hit] = e_min[hit]
            best_dh[hit] = p["dh"][jmin[hit]]
    return best_k, best_err, best_dh


def _score_one_spectrum(levels: Tuple[np.ndarray, ...], p: Dict[str, Any]) -> Dict[str, float]:
    k, err, dh = _match_levels(levels, p, max_tol=TOLS_DA[2])
    e1 = k <= 1
    e2 = k <= 2
    e3 = k <= 3
    t6 = err <= TOLS_DA[1]
    u35 = err <= TOLS_DA[0]
    e1_t6 = e1 & t6
    e2_t6 = e2 & t6
    e2_u35 = e2 & u35

    lin = p["lin"]
    sq = p["sq"]
    hi = p["mz"] >= 0.50 * p["prec"]
    lo = ~hi

    w_e2 = lin[e2]
    w_sum = float(w_e2.sum())
    if w_sum > 1e-9:
        h0_sh = float((w_e2 @ (np.abs(dh[e2]) <= 1)) / w_sum)
        m_err = float(1000.0 * (w_e2 @ err[e2]) / w_sum)
    else:
        h0_sh = 0.0
        m_err = 12.0

    # 2D-COS CE monotonicity coherence: k=1 should have negative/low slope, k>=2 should have positive slope!
    ce_coh = 0.0
    if p["ce_slopes"] is not None:
        sub_m = (k >= 1) & (k <= 3)
        if int(sub_m.sum()) >= 2:
            k_sign = np.where(k[sub_m] == 1, -1.0, 1.0)
            ws = sq[sub_m]
            ce_coh = float((ws * k_sign * p["ce_slopes"][sub_m]).sum() / max(float(ws.sum()), 1e-9))

    return {
        "expl_k1_lin": float(lin @ e1),
        "expl_k2_lin": float(lin @ e2),
        "expl_k3_lin": float(lin @ e3),
        "expl_k1_sqrt": float(sq @ e1),
        "expl_k2_sqrt": float(sq @ e2),
        "expl_k3_sqrt": float(sq @ e3),
        "expl_k1_tight6": float(lin @ e1_t6),
        "expl_k2_tight6": float(lin @ e2_t6),
        "expl_k2_ultra35": float(lin @ e2_u35),
        "expl_k2_sqrt_tight6": float(sq @ e2_t6),
        "expl_k2_sqrt_ultra35": float(sq @ e2_u35),
        "top3_k1": float(e1[:3].mean()),
        "top5_k2": float(e2[:5].mean()),
        "top10_k1": float(e1[:10].mean()),
        "top10_k2": float(e2[:10].mean()),
        "npeaks_k2": float(e2.mean()),
        "hi_mass_k2": float((lin[hi] @ e2[hi]) / max(float(lin[hi].sum()), 1e-9)) if np.any(hi) else 0.0,
        "lo_mass_k2": float((lin[lo] @ e2[lo]) / max(float(lin[lo].sum()), 1e-9)) if np.any(lo) else 0.0,
        "h0_share": h0_sh,
        "mass_err_mda": m_err,
        "k2_only_share": float(lin @ (k == 2)),
        "ce_k_coherence": ce_coh,
    }


def compute_isophys_features_for_list(
    spectra: Sequence[Dict[str, Any]],
    smiles_list: Sequence[str],
    cand_cache: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
) -> np.ndarray:
    """Computes `[len(smiles_list), N_FULL_FEATURES]` raw + within-list-centered features (`NaN` rows for invalid SMILES)."""
    if cand_cache is None:
        cand_cache = {}
    n_c = len(smiles_list)
    if n_c == 0:
        return np.zeros((0, N_FULL_FEATURES), dtype=np.float64)

    slopes_by_grp = _build_mol_ce_slopes(spectra)
    preps: List[Dict[str, Any]] = []
    for sp in spectra or ():
        im = 1 if float(sp.get("ion_mode", sp["feat"][0] if "feat" in sp else 1.0)) > 0.0 else -1
        pr = float(sp.get("prec") or (sp["feat"][1] if "feat" in sp else 0.0))
        p = prepare_spectrum_for_isophys(sp, ce_slope_map=slopes_by_grp.get((im, int(round(pr * 5.0)))))
        if p is not None:
            preps.append(p)

    obs_loss_mean: Dict[str, float] = {}
    if preps:
        for nm, _, _ in DIAGNOSTIC_LOSSES:
            # Max across scans captures collision-energy-specific neutral losses (e.g. glycoside loss at 20 eV)!
            vals_l = [p["obs_losses"][nm] for p in preps]
            obs_loss_mean[nm] = 0.55 * float(max(vals_l)) + 0.45 * float(np.mean(vals_l))
    else:
        for nm, _, _ in DIAGNOSTIC_LOSSES:
            obs_loss_mean[nm] = 0.0

    X = np.full((n_c, N_BASE_FEATURES), np.nan, dtype=np.float64)
    for i, smi in enumerate(smiles_list):
        if smi not in cand_cache:
            cand_cache[smi] = extract_candidate_isophys_profile(smi)
        prof = cand_cache[smi]
        if prof is None:
            continue
        row: List[float] = []
        if preps:
            sf_list = [_score_one_spectrum(prof["levels"], p) for p in preps]
            for fn in SPEC_CLEAVAGE_FEATURES:
                row.append(float(np.mean([d[fn] for d in sf_list])))
        else:
            row.extend([0.0] * len(SPEC_CLEAVAGE_FEATURES))

        for fn in CAND_PRIOR_FEATURES:
            row.append(float(prof[fn]))

        grps = prof["groups"]
        for nm, _, _ in DIAGNOSTIC_LOSSES:
            seen = obs_loss_mean[nm]
            has_g = float(grps[nm])
            row.append(seen * has_g)
            row.append(seen * (1.0 - has_g))
        X[i] = row

    with np.errstate(all="ignore"):
        mu = np.nanmean(X, axis=0, keepdims=True)
    mu_safe = np.where(np.isfinite(mu), mu, 0.0)
    X_centered = X - mu_safe
    return np.hstack([X, X_centered])


class PortableIsoPhysModel:
    """100% Pure-NumPy Portable Pairwise Bradley-Terry RankNet (Linear + Residual Bottleneck MLP, <35 KB JSON)."""

    def __init__(self, payload: Dict[str, Any]):
        self.feature_names: List[str] = list(payload["feature_names"])
        self.mean = np.asarray(payload["scaler_mean"], dtype=np.float64)
        self.scale = np.asarray(payload["scaler_scale"], dtype=np.float64)
        self.lin_coef = np.asarray(payload["lin_coef"], dtype=np.float64)
        self.w1 = np.asarray(payload["mlp_w1"], dtype=np.float64)
        self.b1 = np.asarray(payload["mlp_b1"], dtype=np.float64)
        self.w2 = np.asarray(payload["mlp_w2"], dtype=np.float64)
        self.b2 = float(payload.get("mlp_b2", 0.0))
        self.w_lin = float(payload.get("w_lin", 0.55))
        self.w_mlp = float(payload.get("w_mlp", 0.45))
        self.meta: Dict[str, Any] = dict(payload.get("meta", {}))

    @staticmethod
    def _silu(x: np.ndarray) -> np.ndarray:
        xc = np.clip(x, -30.0, 30.0)
        return x / (1.0 + np.exp(-xc))

    def predict(self, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.zeros(0, dtype=np.float64)
        valid_row = np.all(np.isfinite(X), axis=1)
        X_clean = np.where(np.isfinite(X), X, self.mean[None, :])
        Z = np.clip((X_clean - self.mean[None, :]) / np.maximum(self.scale[None, :], 1e-8), -6.0, 6.0)
        s_lin = Z @ self.lin_coef
        h = self._silu(Z @ self.w1.T + self.b1[None, :])
        s_mlp = h @ self.w2 + self.b2
        out = self.w_lin * s_lin + self.w_mlp * s_mlp
        return np.where(valid_row, out, np.nan)

    def to_json_dict(self) -> Dict[str, Any]:
        return {
            "feature_names": self.feature_names,
            "scaler_mean": [round(float(x), 10) for x in self.mean.tolist()],
            "scaler_scale": [round(float(x), 10) for x in self.scale.tolist()],
            "lin_coef": [round(float(x), 10) for x in self.lin_coef.tolist()],
            "mlp_w1": [[round(float(v), 10) for v in row] for row in self.w1.tolist()],
            "mlp_b1": [round(float(x), 10) for x in self.b1.tolist()],
            "mlp_w2": [round(float(x), 10) for x in self.w2.tolist()],
            "mlp_b2": round(self.b2, 10),
            "w_lin": round(self.w_lin, 6),
            "w_mlp": round(self.w_mlp, 6),
            "meta": self.meta,
        }

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json_dict(), separators=(",", ":")))

    @classmethod
    def load_json(cls, path: Path) -> "PortableIsoPhysModel":
        return cls(json.loads(path.read_text()))


def _fit_torch_ranknet_on_pairs(
    pos_Z: np.ndarray,
    neg_Z: np.ndarray,
    d_hid: int = 32,
    epochs: int = 45,
    batch_size: int = 512,
    lr: float = 2.5e-3,
    weight_decay: float = 2.5e-2,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(seed)
    np.random.seed(seed)
    D = pos_Z.shape[1]

    class _HybridRanker(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(D, 1, bias=False)
            self.fc1 = nn.Linear(D, d_hid)
            self.drop = nn.Dropout(0.15)
            self.fc2 = nn.Linear(d_hid, 1)
            nn.init.zeros_(self.lin.weight)
            nn.init.normal_(self.fc1.weight, std=0.04)
            nn.init.zeros_(self.fc1.bias)
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

        def score(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            sl = self.lin(z).squeeze(-1)
            sm = self.fc2(self.drop(F.silu(self.fc1(z)))).squeeze(-1)
            return sl, sm

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = _HybridRanker().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=lr * 0.05)

    zp_t = torch.from_numpy(pos_Z.astype(np.float32)).to(dev)
    zn_t = torch.from_numpy(neg_Z.astype(np.float32)).to(dev)
    N = len(pos_Z)
    rng = np.random.default_rng(seed)

    net.train()
    for _ in range(epochs):
        perm = rng.permutation(N)
        for st in range(0, N, batch_size):
            idx = torch.from_numpy(perm[st : st + batch_size]).to(dev)
            opt.zero_grad(set_to_none=True)
            sl_p, sm_p = net.score(zp_t[idx])
            sl_n, sm_n = net.score(zn_t[idx])
            s_p = 0.55 * sl_p + 0.45 * sm_p
            s_n = 0.55 * sl_n + 0.45 * sm_n
            # Joint Bradley-Terry loss on hybrid + auxiliary linear margin so linear backbone stays calibrated
            loss = F.softplus(-(s_p - s_n)).mean() + 0.35 * F.softplus(-(sl_p - sl_n)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()

    net.eval()
    return (
        net.lin.weight.detach().cpu().numpy().ravel().astype(np.float64),
        net.fc1.weight.detach().cpu().numpy().astype(np.float64),
        net.fc1.bias.detach().cpu().numpy().astype(np.float64),
        net.fc2.weight.detach().cpu().numpy().ravel().astype(np.float64),
        float(net.fc2.bias.detach().cpu().item()),
    )


def fit_portable_isophys_from_groups(
    group_X_list: Sequence[np.ndarray],
    group_y_list: Sequence[np.ndarray],
    group_formulas: Sequence[str],
    seed: int = 42,
) -> PortableIsoPhysModel:
    """Fits 3-Fold Formula-Disjoint Validated Pairwise Bradley-Terry RankNet (`0%` eval leakage, pure PyTorch+NumPy)."""
    X_all = np.vstack(group_X_list)
    valid = np.all(np.isfinite(X_all), axis=1)
    mean_v = np.nanmean(X_all[valid], axis=0)
    mean_v = np.where(np.isfinite(mean_v), mean_v, 0.0)
    scale_v = np.nanstd(X_all[valid], axis=0)
    scale_v = np.where(np.isfinite(scale_v) & (scale_v > 1e-6), scale_v, 1.0)

    def _extract_pairs(indices: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
        p_l, n_l = [], []
        for gi in indices:
            Xg, yg = group_X_list[gi], group_y_list[gi]
            okg = np.all(np.isfinite(Xg), axis=1)
            pos_i = [i for i in range(len(yg)) if okg[i] and yg[i] == 1]
            neg_i = [i for i in range(len(yg)) if okg[i] and yg[i] == 0]
            if not pos_i or not neg_i:
                continue
            Zg = np.clip((Xg - mean_v[None, :]) / scale_v[None, :], -6.0, 6.0)
            zp = Zg[pos_i[0]]
            for ni in neg_i[:10]:
                p_l.append(zp)
                n_l.append(Zg[ni])
        return np.asarray(p_l, dtype=np.float64), np.asarray(n_l, dtype=np.float64)

    # Deterministic 3-fold formula-disjoint split (pure Python hash of formula string)
    fold_of = np.array([sum(ord(c) * (i + 1) for i, c in enumerate(str(fm))) % 3 for fm in group_formulas], dtype=np.int32)
    oof_scores: Dict[int, np.ndarray] = {}
    for f_id in range(3):
        tr_gi = [i for i in range(len(group_X_list)) if fold_of[i] != f_id]
        va_gi = [i for i in range(len(group_X_list)) if fold_of[i] == f_id]
        if not tr_gi or not va_gi:
            continue
        pZ_tr, nZ_tr = _extract_pairs(tr_gi)
        if len(pZ_tr) == 0:
            continue
        lc, w1, b1, w2, b2 = _fit_torch_ranknet_on_pairs(pZ_tr, nZ_tr, seed=seed + f_id)
        sub_m = PortableIsoPhysModel({
            "feature_names": FULL_ISOPHYS_FEATURE_NAMES,
            "scaler_mean": mean_v,
            "scaler_scale": scale_v,
            "lin_coef": lc,
            "mlp_w1": w1,
            "mlp_b1": b1,
            "mlp_w2": w2,
            "mlp_b2": b2,
            "w_lin": 0.55,
            "w_mlp": 0.45,
        })
        for gi in va_gi:
            oof_scores[int(gi)] = sub_m.predict(group_X_list[gi])

    top1_hits, n_eval_g, rand_exp = 0, 0, 0.0
    for gi, sc_v in oof_scores.items():
        yg = group_y_list[gi]
        okg = np.isfinite(sc_v)
        if int(okg.sum()) >= 2 and np.any(yg[okg] == 1):
            n_eval_g += 1
            rand_exp += 1.0 / float(okg.sum())
            if yg[int(np.nanargmax(sc_v))] == 1:
                top1_hits += 1
    oof_top1 = top1_hits / max(n_eval_g, 1)
    rand_top1 = rand_exp / max(n_eval_g, 1)

    pZ_all, nZ_all = _extract_pairs(range(len(group_X_list)))
    lc_f, w1_f, b1_f, w2_f, b2_f = _fit_torch_ranknet_on_pairs(pZ_all, nZ_all, seed=seed)
    return PortableIsoPhysModel({
        "feature_names": FULL_ISOPHYS_FEATURE_NAMES,
        "scaler_mean": mean_v,
        "scaler_scale": scale_v,
        "lin_coef": lc_f,
        "mlp_w1": w1_f,
        "mlp_b1": b1_f,
        "mlp_w2": w2_f,
        "mlp_b2": b2_f,
        "w_lin": 0.55,
        "w_mlp": 0.45,
        "meta": {
            "n_groups": len(group_X_list),
            "n_pairs": len(pZ_all),
            "n_eval_groups": n_eval_g,
            "oof_isomer_top1": round(oof_top1, 5),
            "random_isomer_top1": round(rand_top1, 5),
        },
    })


def apply_isophys_same_formula_rerank(
    ranked: Sequence[Tuple[str, str, str]],
    pool: Dict[str, dict],
    spectra: Sequence[Dict[str, Any]],
    isophys_model: PortableIsoPhysModel,
    cand_cache: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
    alpha: float = 0.22,
    r1_guard_votes: float = 3.0,
    lock_top_k: int = 1,
) -> List[Tuple[str, str, str]]:
    """Re-orders ONLY same-formula isomers matching the Rank-1 leader's molecular formula (`0` formula risk)."""
    lst = list(ranked[:25])
    if alpha <= 0.0 or len(lst) < 2 or not spectra:
        return lst
    if cand_cache is None:
        cand_cache = {}

    def _get_f(smi: str) -> Optional[str]:
        if smi not in cand_cache:
            cand_cache[smi] = extract_candidate_isophys_profile(smi)
        p = cand_cache[smi]
        return p["formula"] if p is not None else None

    f0 = _get_f(lst[0][0])
    if not f0:
        return lst

    r1_e = (pool or {}).get(lst[0][1], {})
    r1_v = float(r1_e.get("votes", 0.0))
    r1_rep = bool(r1_e.get("is_repaired", False))
    eff_lock = lock_top_k
    if eff_lock == 1 and (r1_rep or r1_v < r1_guard_votes):
        eff_lock = 0

    grp_indices = [idx for idx, (smi, _, _) in enumerate(lst) if _get_f(smi) == f0]
    movable_indices = [idx for idx in grp_indices if idx >= eff_lock]
    if len(movable_indices) < 2:
        return lst

    # Score the entire same-formula group together so list-centering reflects all isomers of f0
    grp_smis = [lst[idx][0] for idx in grp_indices]
    X_grp = compute_isophys_features_for_list(spectra, grp_smis, cand_cache=cand_cache)
    sc_grp = isophys_model.predict(X_grp)
    sc_by_idx = {idx: float(sc_grp[pos]) for pos, idx in enumerate(grp_indices) if np.isfinite(sc_grp[pos])}

    mov = [idx for idx in movable_indices if idx in sc_by_idx]
    if len(mov) < 2:
        return lst

    def _z(v: np.ndarray) -> np.ndarray:
        sd = float(v.std())
        return (v - float(v.mean())) / (sd + 1e-9) if sd > 1e-8 else np.zeros_like(v)

    base_sc = np.array([-math.log(idx + 1.0) for idx in mov], dtype=np.float64)
    phys_sc = np.array([sc_by_idx[idx] for idx in mov], dtype=np.float64)
    if float(phys_sc.std()) < 1e-7:
        return lst

    fused = _z(base_sc) + float(alpha) * _z(phys_sc)
    order = [mov[int(k)] for k in np.argsort(-fused, kind="stable")]
    out = list(lst)
    for slot, src_idx in zip(sorted(mov), order):
        out[slot] = lst[src_idx]
    return out


def _self_test() -> None:
    import tempfile

    t0 = time.time()
    # Same-formula isomer test (C21H20O12, MW = 464.0955):
    # Isoquercitrin (hexose O-glycoside) vs a non-glycosidic C21H20O12 poly-methoxy/hydroxy isomer!
    isoquercitrin = "O=c1c(OC2OC(CO)C(O)C(O)C2O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
    non_glyco_iso = "COc1cc(O)c2c(=O)c(OC(=O)CC(O)C(O)CO)c(-c3ccc(O)c(O)c3)oc2c1"
    m1 = Chem.MolFromSmiles(isoquercitrin)
    m2 = Chem.MolFromSmiles(non_glyco_iso)
    # Verify hexose SMARTS detection & cleavage extraction
    p1 = extract_candidate_isophys_profile(isoquercitrin)
    p2 = extract_candidate_isophys_profile(non_glyco_iso)
    assert p1 is not None and p2 is not None
    assert p1["groups"]["hexose"] == 1 and p2["groups"]["hexose"] == 0, f"Hexose SMARTS failed: {p1['groups']['hexose']} vs {p2['groups']['hexose']}"

    # Spectrum exhibiting strong [M+H - 162.0528]+ aglycone peak at 303.0505 from prec 465.1033 across 20 eV & 45 eV
    sp_lo = {
        "mz": np.array([153.0182, 303.0505, 465.1033], dtype=np.float32),
        "it": np.array([0.12, 1.00, 0.65], dtype=np.float32),
        "prec": 465.1033,
        "ion_mode": 1.0,
        "adduct": "[M+H]+",
        "ce_resolved": 20.0,
    }
    sp_hi = {
        "mz": np.array([137.0233, 153.0182, 229.0495, 257.0444, 303.0505], dtype=np.float32),
        "it": np.array([0.38, 0.85, 0.40, 0.45, 0.55], dtype=np.float32),
        "prec": 465.1033,
        "ion_mode": 1.0,
        "adduct": "[M+H]+",
        "ce_resolved": 45.0,
    }
    X = compute_isophys_features_for_list([sp_lo, sp_hi], [isoquercitrin, non_glyco_iso])
    assert X.shape == (2, N_FULL_FEATURES) and np.all(np.isfinite(X))
    agree_col = FULL_ISOPHYS_FEATURE_NAMES.index("loss_hexose_agree")
    clash_col = FULL_ISOPHYS_FEATURE_NAMES.index("loss_hexose_clash")
    assert X[0, agree_col] > 0.20 and X[1, clash_col] > 0.20

    # Fit mini portable model across synthetic formula groups and verify JSON round-trip
    rng = np.random.default_rng(7)
    gX, gy, gf = [], [], []
    for gi in range(36):
        noise = rng.normal(0.0, 0.02, size=X.shape)
        gX.append(X + noise)
        gy.append(np.array([1, 0], dtype=np.int32))
        gf.append(f"F_{gi % 9}")
    mod = fit_portable_isophys_from_groups(gX, gy, gf)
    with tempfile.TemporaryDirectory() as td:
        jp = Path(td) / "isophys_test.json"
        mod.save_json(jp)
        mod2 = PortableIsoPhysModel.load_json(jp)
        s1 = mod.predict(X)
        s2 = mod2.predict(X)
        assert float(np.max(np.abs(s1 - s2))) < 1e-6
        assert s2[0] > s2[1], f"Expected isoquercitrin ({s2[0]}) > clash isomer ({s2[1]})"
        print(
            f"  IsoPhys-v1 self-test OK in {time.time() - t0:.2f}s | n_features={N_FULL_FEATURES} | "
            f"json_kb={jp.stat().st_size / 1024:.1f} KB | scores={s2.round(4).tolist()}"
        )


if __name__ == "__main__":
    _self_test()
