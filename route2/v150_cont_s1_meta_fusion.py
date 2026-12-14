#!/usr/bin/env python3
"""MIT-Licensed `v150` Strict-Floor `CONT_S1` Meta-Fusion anchored 100% to Live `0.537` `v148a`!

HARD INVARIANTS (learned from Day-7 `v149` forensic post-mortem — NEVER violated!):
  1. `s1_gap = max(0.0, float(s1_z[0] - s1_z[j]))` ALWAYS FLOORED AT 0!
     Partial `s1_obs` can ONLY defend `V66AG`'s Rank-1 — NEVER actively demote/revert it!
  2. `agree_frac_min >= 0.75` and `fw_gap_min >= 0.65` ALWAYS enforced across balanced orthogonal families!
  3. ZERO raw un-centered `INVGEN` (`log p(SMILES|spec)`): ONLY zero-prior-bias Forward Physics (`FW`),
     `cosmorin NEON-8` (`CC0-1.0`, `train.parquet`-only, 4 orthogonal families), and (on `v150d` ONLY)
     Exact Bayesian `PMI`-debiased `Arm2/Arm4/B10` (`log p(s|MS2) - 0.70 * log p(s|null_MS2)`).
  4. `use_lotus_norg=False` by default to match live `0.537` `v148a` 100% identically (`lotus_keys=0`).
  5. 7 Ironclad Shields: `lib_max >= 0.80`, `c41_swapped`, `ExtLib R1`, `VT0 R1`, `c0 not in e1_cont`,
     `E180X tier_a`, + optional Shield #7 `Spectral Parallax top1_changed`.

Clean 1-Variable Isolation Modes:
  - `v150a`: `use_neon_stage_a=True,  use_neon_stage_b=False, use_pmi_invgen=False` (EXACT `v148a` R1 + 15-Arch R2-25!)
  - `v150b`: `use_neon_stage_a=True,  use_neon_stage_b=True,  use_pmi_invgen=False` (`v148a + NEON-8` in Stage A & B!)
  - `v150c`: `use_neon_stage_a=False, use_neon_stage_b=False, use_pmi_invgen=False` (EXACT `0.537` `v148a` for De Novo isolation!)
  - `v150d`: `use_neon_stage_a=True,  use_neon_stage_b=True,  use_pmi_invgen=True`  (3-Court `FW + NEON-8 + PMI-INV`!)

License: MIT (original code — Team Molecool bois).
"""
from __future__ import annotations

import collections
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

_BAD_SMIS = frozenset(("", "C", "CC", "CCC"))


def _zn(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(a)
    out = np.zeros_like(a)
    if int(ok.sum()) < 2:
        return out
    sd = float(a[ok].std())
    if sd > 1e-9:
        out[ok] = (a[ok] - float(a[ok].mean())) / sd
    return out


def _rrf_z(x: np.ndarray, k: float = 4.0) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(a)
    out = np.zeros_like(a)
    if int(ok.sum()) < 2:
        return out
    idx = np.where(ok)[0]
    order = idx[np.argsort(-a[idx], kind="stable")]
    for rk, pos in enumerate(order):
        out[pos] = 1.0 / (k + rk + 1.0)
    return _zn(out)


def _fv(d: Optional[dict], s: str) -> float:
    if not d:
        return math.nan
    v = d.get(s)
    if v is None:
        return math.nan
    try:
        f = float(v)
        return f if math.isfinite(f) else math.nan
    except Exception:
        return math.nan


def _make_chem_helpers():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    from rdkit.Chem.inchi import MolToInchiKey

    RDLogger.DisableLog("rdApp.*")
    f_cache: Dict[str, str] = {}
    ik_cache: Dict[str, str] = {}

    def formula_of(s: str) -> str:
        if s not in f_cache:
            try:
                m = Chem.MolFromSmiles(s)
                f_cache[s] = rdMolDescriptors.CalcMolFormula(m) if m is not None else ""
            except Exception:
                f_cache[s] = ""
        return f_cache[s]

    def raw_ik14_of(s: str) -> str:
        if s not in ik_cache:
            try:
                m = Chem.MolFromSmiles(s)
                ik_cache[s] = MolToInchiKey(m)[:14] if m is not None else ""
            except Exception:
                ik_cache[s] = ""
        return ik_cache[s]

    return formula_of, raw_ik14_of


def _load_priors_and_e180x(input_root: str = "/kaggle/input", comp_dir: Optional[str] = None, use_lotus_norg: bool = False):
    """Load `np_keys`, `tier_a` (E180X synthetic non-NPs), and optionally `lotus_norg` (`False` = exact v148a!)."""
    import pyarrow.parquet as pq

    lotus_norg: Dict[str, float] = {}
    np_keys: set = set()
    tier_a: set = set()

    def _find_one(fname: str) -> Optional[Path]:
        for root, _, files in os.walk(input_root):
            if fname in files:
                return Path(root) / fname
        return None

    if use_lotus_norg:
        lt = _find_one("candidates_lotus.parquet")
        if lt is not None:
            try:
                cols = pq.read_schema(lt).names
                want = [c for c in ("inchikey14", "n_organisms", "organisms") if c in cols]
                if "inchikey14" in want:
                    ldf = pq.read_table(lt, columns=want).to_pandas()
                    if "n_organisms" in ldf.columns:
                        for ik, cnt in zip(ldf["inchikey14"], ldf["n_organisms"]):
                            if pd.notna(ik) and pd.notna(cnt):
                                ik = str(ik)
                                v = math.log1p(max(0.0, float(cnt)))
                                if v > lotus_norg.get(ik, 0.0):
                                    lotus_norg[ik] = v
                    else:
                        vc = ldf["inchikey14"].dropna().astype(str).value_counts()
                        for ik, cnt in vc.items():
                            lotus_norg[str(ik)] = math.log1p(float(cnt))
                    np_keys.update(lotus_norg.keys())
            except Exception:
                pass

    npt = _find_one("natural_products.parquet")
    if npt is not None:
        try:
            cols = pq.read_schema(npt).names
            key_cols = [c for c in ("ik14", "scorer_key", "inchikey14") if c in cols]
            extra_cols = [c for c in ("n_organisms",) if (use_lotus_norg and c in cols)]
            if key_cols:
                df = pq.read_table(npt, columns=key_cols + extra_cols).to_pandas()
                for c in key_cols:
                    np_keys.update(df[c].dropna().astype(str))
                if use_lotus_norg and "n_organisms" in df.columns:
                    kcol = key_cols[0]
                    for ik, cnt in zip(df[kcol], df["n_organisms"]):
                        if pd.notna(ik) and pd.notna(cnt):
                            iks_v = str(ik)
                            v = math.log1p(max(0.0, float(cnt)))
                            if v > lotus_norg.get(iks_v, 0.0):
                                lotus_norg[iks_v] = v
        except Exception:
            pass

    pool_p = _find_one("pool_meta.parquet")
    if pool_p is not None:
        try:
            pm = pq.read_table(pool_p, columns=["key", "src"]).to_pandas()
            np_keys.update(pm.loc[pm["src"] >= 2, "key"].dropna().astype(str))
        except Exception:
            pass

    tr_p = (Path(comp_dir) / "train.parquet") if (comp_dir and (Path(comp_dir) / "train.parquet").is_file()) else _find_one("train.parquet")
    if tr_p is not None and np_keys:
        try:
            tbl = pq.read_table(tr_p, columns=["ingest_lib", "inchikey14"]).to_pandas().drop_duplicates()
            e180 = set(tbl.loc[tbl["ingest_lib"] == "enveda-180", "inchikey14"].dropna().astype(str))
            tier_a = e180 - np_keys
        except Exception:
            pass

    return lotus_norg, np_keys, tier_a


def _load_stage1_tables(work: str, g: dict):
    w = Path(work)
    e1_cont: Dict[str, Dict[str, float]] = {}
    p_e1 = w / "v148_e1_cont_scores.json"
    if p_e1.is_file():
        try:
            e1_cont = json.loads(p_e1.read_text(encoding="utf-8"))
        except Exception:
            e1_cont = {}

    neural_map: Dict[str, Dict[str, float]] = collections.defaultdict(dict)
    p_nn = w / "neural_candidate_features.parquet"
    if p_nn.is_file():
        try:
            df = pd.read_parquet(p_nn, columns=["molecule_id", "smiles", "neural_score"])
            for mid, smi, sc in df.itertuples(index=False):
                if pd.notna(sc) and math.isfinite(float(sc)):
                    neural_map[str(mid)][str(smi)] = float(sc)
        except Exception:
            pass

    gl_froz: Dict[str, Dict[str, float]] = collections.defaultdict(dict)
    lib_max: Dict[str, float] = {}
    p_ev = w / "frozen_candidate_evidence.parquet"
    if p_ev.is_file():
        try:
            import pyarrow.parquet as pq
            cols = set(pq.read_schema(p_ev).names)
            want = [c for c in ("molecule_id", "smiles", "library_max", "gl") if c in cols]
            ev = pd.read_parquet(p_ev, columns=want)
            for row in ev.itertuples(index=False):
                mid = str(row.molecule_id)
                if hasattr(row, "library_max") and pd.notna(row.library_max):
                    v = float(row.library_max)
                    if v > lib_max.get(mid, 0.0):
                        lib_max[mid] = v
                if hasattr(row, "gl") and pd.notna(row.gl) and math.isfinite(float(row.gl)):
                    gl_froz[mid][str(row.smiles)] = float(row.gl)
        except Exception:
            pass

    for lg in (g.get("LIB_MAX"), (g.get("_V136_CELL36_STATE") or {}).get("lib_max")):
        if isinstance(lg, dict):
            for k, v in lg.items():
                try:
                    fv = float(v)
                    if math.isfinite(fv) and fv > lib_max.get(str(k), 0.0):
                        lib_max[str(k)] = fv
                except Exception:
                    pass

    def _r1_map(fname: str) -> Dict[str, str]:
        p = w / fname
        if not p.is_file():
            return {}
        try:
            df = pd.read_csv(p, dtype=str, keep_default_na=False)
            return {str(m): str(s).split(";")[0].strip() for m, s in zip(df.iloc[:, 0], df.iloc[:, 1])}
        except Exception:
            return {}

    r1_pre_ext = _r1_map("submission_pre_apex_extlib.csv")
    r1_pre_uniq = _r1_map("submission_pre_uniq.csv")
    r1_before_vt = _r1_map("submission_before_vt.csv")
    r1_pre_ov = _r1_map("submission_pre_overlay.csv")

    parallax_r1: set = set()
    p_px = w / "spectral_parallax_audit.csv"
    if p_px.is_file():
        try:
            px = pd.read_csv(p_px)
            if "molecule_id" in px.columns and "top1_changed" in px.columns:
                tc = px["top1_changed"].astype(str).str.lower().isin(("true", "1"))
                parallax_r1.update(px.loc[tc, "molecule_id"].astype(str).tolist())
        except Exception:
            pass

    return e1_cont, neural_map, gl_froz, lib_max, r1_pre_ext, r1_pre_uniq, r1_before_vt, r1_pre_ov, parallax_r1


def _build_orthogonal_fw_matrix(
    mid: str,
    L: List[str],
    S: dict,
    b8_scores: Dict[str, Dict[str, float]],
    include_gl_pos: bool = False,
    include_dualpol_fwn: bool = False,
) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray], bool]:
    """Build pure orthogonal forward-physics signal (`v148a` exact when `include_dualpol_fwn=False`)."""
    ice_d = (S.get("_ice_out") or {}).get(mid) or {}
    gl_d = (S.get("_gl_out") or {}).get(mid) or {}
    gln_d = (S.get("_gln_out") or {}).get(mid) or {}
    icen_d = (S.get("_icen_out") or {}).get(mid) or {}
    v10_d = (S.get("_v10_out") or {}).get(mid) or {}
    v9_d = (S.get("_v9_out") or {}).get(mid) or {}
    cp_d = (S.get("_cp_out") or {}).get(mid) or {}
    v11_d = (S.get("_v11_out") or {}).get(mid) or {}
    c2_d = (S.get("_c2_out") or {}).get(mid) or {}
    b8_d = (b8_scores or {}).get(mid) or {}

    has_i = any(v is not None and math.isfinite(float(v)) for v in ice_d.values())
    has_g = any(v is not None and math.isfinite(float(v)) for v in gl_d.values())
    is_pos = bool(has_i or has_g)

    fwn_d: Dict[str, float] = {}
    for s in L:
        vg, vi = _fv(gln_d, s), _fv(icen_d, s)
        if math.isfinite(vg) and math.isfinite(vi):
            fwn_d[s] = 0.78 * vg + 0.22 * vi
        elif math.isfinite(vg):
            fwn_d[s] = vg
        elif math.isfinite(vi):
            fwn_d[s] = vi

    if is_pos:
        if include_gl_pos:
            specs = [
                (v10_d, 0.22), (gl_d, 0.20), (ice_d, 0.20), (c2_d, 0.14),
                (v9_d, 0.10), (cp_d, 0.08), (v11_d, 0.06),
            ]
        else:
            specs = [
                (v10_d, 0.28), (ice_d, 0.22), (c2_d, 0.20),
                (v9_d, 0.14), (cp_d, 0.10), (v11_d, 0.06),
            ]
        if include_dualpol_fwn and fwn_d:
            specs = list(specs) + [(fwn_d, 0.10)]
    else:
        specs = [
            (v10_d, 0.26), (c2_d, 0.20), (fwn_d, 0.18),
            (v9_d, 0.16), (b8_d, 0.14), (v11_d, 0.06),
        ]

    active = []
    for d, w in specs:
        arr = np.array([_fv(d, s) for s in L], dtype=np.float64)
        if int(np.isfinite(arr).sum()) >= 2:
            active.append((arr, w))

    if not active:
        z0 = np.zeros(len(L), dtype=np.float64)
        return z0, z0, [], is_pos

    wsum = sum(w for _, w in active)
    fw_lin = np.zeros(len(L), dtype=np.float64)
    fw_rrf = np.zeros(len(L), dtype=np.float64)
    for arr, w in active:
        wn = w / wsum
        fw_lin += wn * _zn(arr)
        fw_rrf += wn * _rrf_z(arr, k=4.0)
    fw_z = _zn(fw_lin)
    fw_hyb = _zn(0.75 * fw_z + 0.25 * _zn(fw_rrf))
    return fw_z, fw_hyb, [a for a, _ in active], is_pos


def _extract_neon_for_mol(
    mid: str,
    L: List[str],
    neon_fams: dict,
    is_pos: bool,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], List[np.ndarray]]:
    """Return `(neon_z, neon_hyb, 4_family_arrays)` for molecule `mid`."""
    if not neon_fams:
        return None, None, []
    comp_key = "neon_pos" if is_pos else "neon_neg"
    mg_key = "neon_mg_pos" if is_pos else "neon_mg_neg"
    d_comp = (neon_fams.get(comp_key) or {}).get(mid) or {}
    if not d_comp:
        return None, None, []
    c_arr = np.array([_fv(d_comp, s) for s in L], dtype=np.float64)
    if int(np.isfinite(c_arr).sum()) < 2:
        return None, None, []
    fam_arrs: List[np.ndarray] = []
    for fk in ("neon_fp", "neon_fd", mg_key, "neon_xa"):
        df = (neon_fams.get(fk) or {}).get(mid) or {}
        if df:
            fa = np.array([_fv(df, s) for s in L], dtype=np.float64)
            if int(np.isfinite(fa).sum()) >= 2:
                fam_arrs.append(fa)
    nz = _zn(c_arr)
    if fam_arrs:
        rrf_m = sum(_rrf_z(fa, k=4.0) for fa in fam_arrs) / len(fam_arrs)
        nh = _zn(0.75 * nz + 0.25 * _zn(rrf_m))
    else:
        nh = _zn(0.75 * nz + 0.25 * _rrf_z(c_arr, k=4.0))
    return nz, nh, fam_arrs


def run_v150_cont_s1_meta_fusion(
    work: str = "/kaggle/working",
    g: Optional[dict] = None,
    input_root: str = "/kaggle/input",
    w_log_r225: float = 0.31,
    lib_guard: float = 0.80,
    enable_open_r1: bool = True,
    # Clean 1-variable isolation switches (all False == EXACT live 0.537 v148a!)
    use_neon_stage_a: bool = False,
    use_neon_stage_b: bool = False,
    use_pmi_invgen: bool = False,
    include_dualpol_fwn: bool = False,
    shield_parallax: bool = False,
    use_lotus_norg: bool = False,
    # Blending weights when NEON / PMI active (zero-leakage calibrated!)
    w_neon_pos_a: float = 0.50,
    w_neon_neg_a: float = 0.55,
    w_neon_pos_b: float = 0.50,
    w_neon_neg_b: float = 0.55,
    w_pmi_pos: float = 0.20,
    w_pmi_neg: float = 0.30,
    # Proven v148a (0.537) Stage-B strict-floor CONT_S1 parameters
    w_fw_pos: float = 0.42,
    w_fw_neg: float = 0.65,
    fw_gap_min: float = 0.70,
    agree_frac_min: float = 0.75,
    net_min: float = 0.05,
    pos_r1_cap: int = 120,
    neg_r1_cap: int = 35,
    enable_cf_rescue: bool = True,
    cf_cap: int = 20,
    tag: str = "AUDIT-V150-CONTS1-META",
) -> dict:
    """Execute strict-floor `v150` Stages A (`R2-25`), B (`CONT_S1 OPEN R1`), and C (`CF3/CF5`)."""
    t0 = time.time()
    g = globals() if g is None else g
    is_rr = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(g.get("IS_RERUN", False))
    sub_p = os.path.join(work, "submission.csv")
    sub = pd.read_csv(sub_p, dtype=str, keep_default_na=False)

    S = g.get("_C2_E160_STATE") or {}
    b8_scores = g.get("_V147_B8_GARL_SCORES") or {}
    neon_fams = g.get("_V150_NEON8_4FAM") or {}
    pmi_scores = g.get("_V150_PMI_INVGEN_SCORES") or {}
    c41_swapped = set(g.get("_V147_C41_SWAPPED_MIDS") or ())

    formula_fn, raw_ik14_fn = _make_chem_helpers()
    comp_dir = str(g.get("COMP")) if g.get("COMP") is not None else None
    lotus_norg, np_keys, tier_a = _load_priors_and_e180x(
        input_root=input_root, comp_dir=comp_dir, use_lotus_norg=use_lotus_norg
    )
    (
        e1_cont, neural_map, gl_froz, lib_max,
        r1_pre_ext, r1_pre_uniq, r1_before_vt, r1_pre_ov, parallax_r1,
    ) = _load_stage1_tables(work, g)

    eff_lib_guard = float(lib_guard) if is_rr else 2.0
    st = collections.Counter()
    st["e1_cont_mols"] = len(e1_cont)
    st["neural_mols"] = len(neural_map)
    st["neon_pos_mols"] = len(neon_fams.get("neon_pos") or {})
    st["pmi_mols"] = len(pmi_scores)
    st["lotus_keys"] = len(lotus_norg)
    st["tier_a_keys"] = len(tier_a)
    st["parallax_r1_mols"] = len(parallax_r1)

    def _pmi_arr(mid: str, L: List[str]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if not use_pmi_invgen:
            return None, None
        d = pmi_scores.get(mid) or {}
        if not d:
            return None, None
        a = np.array([_fv(d, s) for s in L], dtype=np.float64)
        if int(np.isfinite(a).sum()) < 2:
            return None, None
        pz = _zn(a)
        ph = _zn(0.75 * pz + 0.25 * _rrf_z(a, k=4.0))
        return pz, ph

    # ------------------------------------------------------------------
    # STAGE A: Universal Guarded R2-R25 Hybrid Z-RRF KEEP1 (ALL mols, ALL formulas)
    # ------------------------------------------------------------------
    lists_after_a: Dict[str, List[str]] = {}
    for mid, raw in zip(sub["molecule_id"].astype(str), sub["smiles"]):
        L = [t.strip() for t in str(raw).split(";") if t.strip()][:25]
        if len(L) < 3 or L[0] in _BAD_SMIS:
            lists_after_a[mid] = L
            continue
        if lib_max.get(mid, 0.0) >= eff_lib_guard:
            st["a_lib_shielded"] += 1
            lists_after_a[mid] = L
            continue

        fw_b8 = {} if (use_pmi_invgen and pmi_scores.get(mid)) else b8_scores
        _, fw_hyb, act_arrs, is_pos = _build_orthogonal_fw_matrix(
            mid, L, S, fw_b8, include_gl_pos=True, include_dualpol_fwn=include_dualpol_fwn
        )
        _, neon_hyb, _ = _extract_neon_for_mol(mid, L, neon_fams, is_pos=is_pos) if use_neon_stage_a else (None, None, [])
        _, pmi_hyb = _pmi_arr(mid, L)

        parts = []
        if act_arrs:
            w_n = (w_neon_pos_a if is_pos else w_neon_neg_a) if (neon_hyb is not None) else 0.0
            w_p = (w_pmi_pos if is_pos else w_pmi_neg) if (pmi_hyb is not None) else 0.0
            # Keep balanced relative proportions when 2 or 3 courts active
            if neon_hyb is not None and pmi_hyb is not None:
                rem = max(0.10, 1.0 - w_p)
                parts.append((fw_hyb, rem * (1.0 - w_n)))
                parts.append((neon_hyb, rem * w_n))
                parts.append((pmi_hyb, w_p))
            elif neon_hyb is not None:
                parts.append((fw_hyb, 1.0 - w_n))
                parts.append((neon_hyb, w_n))
            elif pmi_hyb is not None:
                parts.append((fw_hyb, 1.0 - w_p))
                parts.append((pmi_hyb, w_p))
            else:
                parts.append((fw_hyb, 1.0))
        elif neon_hyb is not None:
            parts.append((neon_hyb, 1.0))
            if pmi_hyb is not None:
                parts.append((pmi_hyb, 0.30))
        elif pmi_hyb is not None:
            parts.append((pmi_hyb, 1.0))

        if not parts:
            lists_after_a[mid] = L
            continue
        if len(parts) == 1:
            comb_hyb = parts[0][0]
        else:
            wsum = sum(w for _, w in parts)
            comb_hyb = _zn(sum((w / wsum) * arr for arr, w in parts))

        tail_idx = list(range(1, len(L)))
        tail_idx.sort(key=lambda p: -(-math.log(1.0 + p) + w_log_r225 * float(comb_hyb[p])))
        L_new = [L[0]] + [L[p] for p in tail_idx]
        assert L_new[0] == L[0] and sorted(L_new) == sorted(L), f"Stage A KEEP1 violated on {mid}"
        if L_new != L:
            st["a_r225_changed"] += 1
        lists_after_a[mid] = L_new

    # ------------------------------------------------------------------
    # STAGE B: Strict-Floor (`s1_gap >= 0`) CONT_S1 Margin-Guarded OPEN R1 Promotion
    # ------------------------------------------------------------------
    pos_cands = []
    neg_cands = []
    if enable_open_r1 and e1_cont:
        for mid, L in lists_after_a.items():
            if len(L) < 2 or L[0] in _BAD_SMIS:
                continue
            if lib_max.get(mid, 0.0) >= eff_lib_guard:
                st["b_lib_shielded"] += 1
                continue
            if mid in c41_swapped:
                st["b_c41_shielded"] += 1
                continue
            if is_rr and mid in r1_pre_ext and mid in r1_pre_uniq and r1_pre_ext[mid] != r1_pre_uniq[mid]:
                st["b_extlib_shielded"] += 1
                continue
            if is_rr and mid in r1_before_vt and mid in r1_pre_ov and r1_before_vt[mid] != r1_pre_ov[mid]:
                st["b_vt_shielded"] += 1
                continue
            if shield_parallax and is_rr and mid in parallax_r1:
                st["b_parallax_shielded"] += 1
                continue
            e1_d = e1_cont.get(mid) or {}
            c0 = L[0]
            if c0 not in e1_d:
                st["b_c0_no_e1"] += 1
                continue

            e1_arr = np.array([_fv(e1_d, s) for s in L], dtype=np.float64)
            if int(np.isfinite(e1_arr).sum()) < 2:
                st["b_e1_lt2"] += 1
                continue
            nn_d = neural_map.get(mid) or {}
            nn_arr = np.array([_fv(nn_d, s) for s in L], dtype=np.float64)
            glf_d = gl_froz.get(mid) or {}
            glf_arr = np.array([_fv(glf_d, s) for s in L], dtype=np.float64)
            rk_arr = np.array([-math.log(1.0 + i) for i in range(len(L))], dtype=np.float64)
            iks = [raw_ik14_fn(s) for s in L]
            norg_arr = np.array([lotus_norg.get(k, 0.0) if k else 0.0 for k in iks], dtype=np.float64)
            npk_arr = np.array([1.0 if (k and k in np_keys) else 0.0 for k in iks], dtype=np.float64)

            s1_comp = [(e1_arr, 0.48), (rk_arr, 0.08)]
            if int(np.isfinite(nn_arr).sum()) >= 2:
                s1_comp.append((nn_arr, 0.18))
            if int(np.isfinite(glf_arr).sum()) >= 2:
                s1_comp.append((glf_arr, 0.10))
            if float(norg_arr.std()) > 1e-9:
                s1_comp.append((norg_arr, 0.09))
            if float(npk_arr.std()) > 1e-9:
                s1_comp.append((npk_arr, 0.07))
            ws1 = sum(w for _, w in s1_comp)
            s1_obs = np.zeros(len(L), dtype=np.float64)
            for arr, w in s1_comp:
                s1_obs += (w / ws1) * _zn(arr)
            s1_z = _zn(s1_obs)

            fw_b8 = {} if (use_pmi_invgen and pmi_scores.get(mid)) else b8_scores
            fw_z, _, act_arrs, is_pos = _build_orthogonal_fw_matrix(
                mid, L, S, fw_b8, include_gl_pos=False, include_dualpol_fwn=include_dualpol_fwn
            )
            neon_z, _, neon_fam_arrs = _extract_neon_for_mol(mid, L, neon_fams, is_pos=is_pos) if use_neon_stage_b else (None, None, [])
            pmi_z, _ = _pmi_arr(mid, L)

            voters: List[np.ndarray] = list(act_arrs)
            if neon_z is not None and neon_fam_arrs:
                voters.extend(neon_fam_arrs)
            if pmi_z is not None:
                voters.append(pmi_z)
            if len(voters) < 3:
                st["b_fw_lt3"] += 1
                continue

            if not act_arrs:
                if neon_z is None:
                    continue
                eff_sig = neon_z if pmi_z is None else _zn(0.75 * neon_z + 0.25 * pmi_z)
            else:
                w_n = (w_neon_pos_b if is_pos else w_neon_neg_b) if (neon_z is not None) else 0.0
                w_p = (w_pmi_pos if is_pos else w_pmi_neg) if (pmi_z is not None) else 0.0
                if neon_z is not None and pmi_z is not None:
                    rem = max(0.10, 1.0 - w_p)
                    eff_sig = _zn(rem * (1.0 - w_n) * fw_z + rem * w_n * neon_z + w_p * pmi_z)
                elif neon_z is not None:
                    eff_sig = _zn((1.0 - w_n) * fw_z + w_n * neon_z)
                elif pmi_z is not None:
                    eff_sig = _zn((1.0 - w_p) * fw_z + w_p * pmi_z)
                else:
                    eff_sig = fw_z

            st["b_checked"] += 1
            c0_tier_a = bool(iks[0] and iks[0] in tier_a)
            w_fw = float(w_fw_pos if is_pos else w_fw_neg)
            best_j, best_net, best_info = None, -1e9, None
            for j in range(1, min(10, len(L))):
                cj = L[j]
                if cj in _BAD_SMIS or cj not in e1_d:
                    continue
                if (not c0_tier_a) and iks[j] and (iks[j] in tier_a):
                    continue
                # HARD INVARIANT: `s1_gap` ALWAYS FLOORED AT 0.0 (NEVER reverts V66AG late stages!)
                s1_gap = max(0.0, float(s1_z[0] - s1_z[j]))
                fw_gap = float(eff_sig[j] - eff_sig[0])
                if fw_gap < fw_gap_min:
                    continue
                n_ok = sum(1 for a in voters if math.isfinite(a[j]) and math.isfinite(a[0]))
                n_ag = sum(1 for a in voters if math.isfinite(a[j]) and math.isfinite(a[0]) and a[j] > a[0])
                if n_ok < 3 or (n_ag / n_ok) < agree_frac_min:
                    continue
                net = w_fw * fw_gap - s1_gap
                if net > net_min and net > best_net:
                    best_net = net
                    best_j = j
                    best_info = (round(net, 3), round(fw_gap, 3), round(s1_gap, 3), f"{n_ag}/{n_ok}", j + 1)

            if best_j is not None:
                rec = (best_net, mid, L[best_j], best_info)
                if is_pos:
                    pos_cands.append(rec)
                else:
                    neg_cands.append(rec)

    pos_cands.sort(key=lambda t: (-t[0], t[1]))
    neg_cands.sort(key=lambda t: (-t[0], t[1]))
    b_picks = {t[1]: t[2] for t in pos_cands[:pos_r1_cap]}
    b_picks.update({t[1]: t[2] for t in neg_cands[:neg_r1_cap]})
    st["b_pos_qual"] = len(pos_cands)
    st["b_neg_qual"] = len(neg_cands)
    st["b_pos_sel"] = min(len(pos_cands), pos_r1_cap)
    st["b_neg_sel"] = min(len(neg_cands), neg_r1_cap)

    lists_after_b: Dict[str, List[str]] = {}
    for mid, L in lists_after_a.items():
        if mid in b_picks:
            cj = b_picks[mid]
            if cj in L and L[0] != cj:
                L = [cj] + [s for s in L if s != cj]
                st["b_r1_swapped"] += 1
        lists_after_b[mid] = L

    # ------------------------------------------------------------------
    # STAGE C: Exact `#1` v146d / v148a Cross-Formula Block Rescue (CF3 OR CF5, 0/134 AdvFP!)
    # ------------------------------------------------------------------
    cf_cands = []
    if enable_cf_rescue:
        c2_raw = S.get("_c2_raw_out") or {}
        v10_raw = S.get("_v10_v2_out") or {}
        v9_raw = S.get("_v9_out") or {}
        gl_raw = S.get("_gl_out") or {}
        ice_raw = S.get("_ice_out") or {}
        cf_lib_guard = 0.825 if is_rr else 2.0

        for mid, L in lists_after_b.items():
            if len(L) < 2 or L[0] in _BAD_SMIS:
                continue
            if lib_max.get(mid, 0.0) >= cf_lib_guard:
                st["c_lib_shielded"] += 1
                continue
            if is_rr and mid in r1_pre_ext and mid in r1_pre_uniq and r1_pre_ext[mid] != r1_pre_uniq[mid]:
                continue
            lead = L[0]
            fl = formula_fn(lead)
            if not fl:
                continue
            dc2, dv10, dv9 = c2_raw.get(mid) or {}, v10_raw.get(mid) or {}, v9_raw.get(mid) or {}
            dgl, dice = gl_raw.get(mid) or {}, ice_raw.get(mid) or {}
            r3 = (_fv(dc2, lead), _fv(dv10, lead), _fv(dv9, lead))
            if not all(math.isfinite(x) for x in r3):
                continue
            r5 = r3 + (_fv(dgl, lead), _fv(dice, lead))
            has_r5 = all(math.isfinite(x) for x in r5)
            cf3_ok = max(r3) <= 0.35
            cf5_ok = has_r5 and max(r5) <= 0.50
            if not (cf3_ok or cf5_ok):
                continue
            st["c_checked"] += 1
            best_fm, best_m, best_mn, best_br = None, -1e9, -1e9, ""
            for j in range(1, min(10, len(L))):
                s = L[j]
                if s in _BAD_SMIS:
                    continue
                fs = formula_fn(s)
                if not fs or fs == fl:
                    continue
                if cf3_ok:
                    c3 = (_fv(dc2, s), _fv(dv10, s), _fv(dv9, s))
                    if all(math.isfinite(x) for x in c3):
                        gs = [a - b for a, b in zip(c3, r3)]
                        mn = min(gs)
                        if mn >= 0.10:
                            av = sum(gs) / 3.0
                            if (mn, av) > (best_mn, best_m):
                                best_mn, best_m, best_fm, best_br = mn, av, fs, "CF3"
                if cf5_ok:
                    c5 = (_fv(dc2, s), _fv(dv10, s), _fv(dv9, s), _fv(dgl, s), _fv(dice, s))
                    if all(math.isfinite(x) for x in c5):
                        gs = [a - b for a, b in zip(c5, r5)]
                        mn = min(gs)
                        if mn >= 0.08:
                            av = sum(gs) / 5.0
                            if (mn, av) > (best_mn, best_m):
                                best_mn, best_m, best_fm, best_br = mn, av, fs, "CF5"
            if best_fm is not None:
                cf_cands.append((best_mn, best_m, mid, fl, best_fm, best_br))

    cf_cands.sort(key=lambda t: (-t[0], -t[1], t[2]))
    cf_picks = {t[2]: (t[3], t[4], t[5], round(t[0], 3)) for t in cf_cands[:cf_cap]}
    st["c_cf_qual"] = len(cf_cands)
    st["c_cf_sel"] = len(cf_picks)

    new_smiles = []
    tot_changed = 0
    tot_r1_changed = 0
    for mid, raw in zip(sub["molecule_id"].astype(str), sub["smiles"]):
        L_orig = [t.strip() for t in str(raw).split(";") if t.strip()][:25]
        L = list(lists_after_b.get(mid, L_orig))
        if mid in cf_picks:
            _, tgt_fm, _, _ = cf_picks[mid]
            blk = [s for s in L if formula_fn(s) == tgt_fm]
            rst = [s for s in L if formula_fn(s) != tgt_fm]
            if blk and blk[0] != L[0]:
                L = blk + rst
                st["c_cf_swapped"] += 1
        assert len(L) == len(L_orig) and sorted(L) == sorted(L_orig), f"Permutation broken on {mid}"
        if L != L_orig:
            tot_changed += 1
            if L and L_orig and L[0] != L_orig[0]:
                tot_r1_changed += 1
        new_smiles.append(";".join(L))

    if is_rr and tot_changed > 0:
        res = sub.copy()
        res["smiles"] = new_smiles
        tmp_p = sub_p + ".v150.tmp"
        res.to_csv(tmp_p, index=False)
        os.replace(tmp_p, sub_p)

    aud = {
        "tag": tag,
        "is_rerun": is_rr,
        "applied": bool(is_rr and tot_changed > 0),
        "flags": {
            "use_neon_stage_a": use_neon_stage_a,
            "use_neon_stage_b": use_neon_stage_b,
            "use_pmi_invgen": use_pmi_invgen,
            "include_dualpol_fwn": include_dualpol_fwn,
            "shield_parallax": shield_parallax,
            "use_lotus_norg": use_lotus_norg,
        },
        "total_changed": tot_changed,
        "total_r1_changed": tot_r1_changed,
        "stats": dict(st),
        "top_b_pos": [(t[1], t[3]) for t in pos_cands[:8]],
        "top_b_neg": [(t[1], t[3]) for t in neg_cands[:8]],
        "top_c_cf": [(t[2], t[3], t[4], t[5], round(t[0], 3)) for t in cf_cands[:6]],
        "seconds": round(time.time() - t0, 2),
    }
    print(f"[{tag}]", json.dumps(aud), flush=True)
    return aud
