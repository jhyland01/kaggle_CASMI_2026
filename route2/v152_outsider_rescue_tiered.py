#!/usr/bin/env python3
"""MIT-Licensed `v152` Stage-D: Full-Coverage 100% Pure Forward-Physics Tiered (`@R1/@R2/@R3`)
4-Judge Unanimous Outsider Rescue!

Upgrades over `v151_outsider_rescue_pure.py`:
  1. **4 On-Disk Exact-Mass Outsider Pools**:
       - `outsider_evidence.parquet` (`fusion_overflow`, `engine2`, `main_tail`, `pubchem`) + `outsider_neural_features.parquet`
       - `v148_e1_cont_scores.json`
       - **`analog_cands.json`** (NEW: +1,447 novel exact-mass spectral-analog outsiders across 308/400 smoke mols!)
       - **`eng_lists.json`** (NEW: Engine 2 full ranked candidate lists!)
  2. **8-Model (`v1 + v2_step`) Stepped-CE `GenFwdDAG-V12` + `NeuralRRKM-V1` + `C2MS-v6` + `2-Seed V10-v2`**:
       100% pure generative forward-physics (`mol -> MS2`), ZERO `NEON-8`, ZERO `PMI-INV`, ZERO raw `INVGEN`!
  3. **Full Coverage (`max_mols_rerun=450, max_outsiders_per_mol=20, max_rescues_cap=90`) + `nb_t0` Time Guard**.
  4. **Tiered `@R1 / @R2 / @R3` Insertion**:
       - **`@R1` (Extreme Unanimous Collapse ONLY)**: `allow_r1_extreme=True`, `lib_max < 0.65`,
         `top25_raw_mean < 0.45`, `4/4` unanimous, `mean_core(c2, v10) >= 0.22`, `min(all_4_gaps) >= 0.12`,
         capped at `max_r1_cap=15`! (Captures `m_01e922`-type `+0.422` PubChem gems directly at Rank 1!)
       - **`@R2`**: `4/4` unanimous, `mean_core >= 0.08`, `min_core >= 0.03`, `min_v12r >= 0.025` (or any qualified NEG).
       - **`@R3`**: `4/4` unanimous, `mean_core >= 0.05`, `min_core >= 0.02`, `min_v12r >= 0.015`.

License: MIT (original code — Team Molecool bois).
"""
from __future__ import annotations

import collections
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.inchi import MolToInchiKey

RDLogger.DisableLog("rdApp.*")

_BAD_SMIS = frozenset(("", "C", "CC", "CCC", "CCO"))

_ADDUCT_DELTA = {
    "[M+H]+": 1.007276467,
    "[M-H]-": -1.007276467,
    "[M+Na]+": 22.989218,
    "[M+NH4]+": 18.033823,
    "[M+K]+": 38.963158,
    "[M+H-H2O]+": -17.003288,
    "[M-H2O+H]+": -17.003288,
    "[M+H-2H2O]+": -35.013853,
    "[M+Cl]-": 34.969402,
    "[M+FA-H]-": 44.998201,
    "[M+CH2O2-H]-": 44.998201,
    "[M+HCOO]-": 44.998201,
    "[M+CH3COO]-": 59.013851,
    "[M+Hac-H]-": 59.013851,
    "[M+C2H4O2-H]-": 59.013851,
    "[M-H2O-H]-": -19.017841,
}


def _ensure_paths(paths: Sequence[str]) -> None:
    for p in paths:
        if p and os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)


def _canon_ik14_mass(smi: str) -> Optional[Tuple[str, str, float]]:
    if not smi or not isinstance(smi, str) or "." in smi or smi in _BAD_SMIS:
        return None
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        csmi = Chem.MolToSmiles(m, canonical=True)
        if "." in csmi:
            return None
        ik = MolToInchiKey(m)[:14]
        mm = float(rdMolDescriptors.CalcExactMolWt(m))
        if not ik or not math.isfinite(mm) or mm < 40.0:
            return None
        return csmi, ik, mm
    except Exception:
        return None


def _median_neutral_mass_by_mid(test_pq: str, mids: Set[str]) -> Tuple[Dict[str, float], Set[str]]:
    df = pd.read_parquet(
        str(test_pq),
        columns=["molecule_id", "precursor_mz", "adduct", "ionization_mode"],
    )
    sub = df[df["molecule_id"].astype(str).isin(mids)]
    nms_mono: Dict[str, List[float]] = collections.defaultdict(list)
    nms_all: Dict[str, List[float]] = collections.defaultdict(list)
    has_pos: Set[str] = set()
    for r in sub.itertuples(index=False):
        mid = str(r.molecule_id)
        ad = str(getattr(r, "adduct", "") or "").strip()
        pos = "pos" in str(getattr(r, "ionization_mode", "") or "").lower()
        if pos:
            has_pos.add(mid)
        if pd.isna(r.precursor_mz):
            continue
        prec = float(r.precursor_mz)
        if not math.isfinite(prec) or prec <= 40.0:
            continue
        if ad == "[2M+H]+":
            nm = (prec - 1.007276467) / 2.0
        elif ad == "[2M-H]-":
            nm = (prec + 1.007276467) / 2.0
        else:
            nm = prec - _ADDUCT_DELTA.get(ad, 1.007276467 if pos else -1.007276467)
        if nm > 40.0:
            if ad in ("[M+H]+", "[M-H]-"):
                nms_mono[mid].append(nm)
            nms_all[mid].append(nm)
    med: Dict[str, float] = {}
    for m in mids:
        arr = nms_mono.get(m) or nms_all.get(m)
        if arr:
            med[m] = float(np.median(arr))
    return med, has_pos


def _load_tier_a(input_root: str, comp_dir: Optional[str] = None) -> Set[str]:
    for mod_name in ("v152_cont_s1_meta_fusion", "route2.v152_cont_s1_meta_fusion", "v151_cont_s1_meta_fusion"):
        try:
            mod = __import__(mod_name, fromlist=["_load_priors_and_e180x"])
            _, _, tier_a = mod._load_priors_and_e180x(input_root=input_root, comp_dir=comp_dir)
            return tier_a
        except Exception:
            continue
    return set()


def _fv(d: Optional[dict], s: str) -> float:
    if not d or s not in d or d[s] is None:
        return math.nan
    try:
        v = float(d[s])
        return v if math.isfinite(v) else math.nan
    except Exception:
        return math.nan


def run_v152_outsider_rescue_tiered(
    work: str,
    test_pq: str,
    assets_dir: str,
    v10_kit_dir: str = "",
    g: Optional[dict] = None,
    input_root: str = "/kaggle/input",
    extra_v12_dirs: Sequence[str] = (),
    ckpt_v12_dirs: Sequence[str] = (),
    ckpt_mode: str = "8avg",
    lib_guard: float = 0.80,
    max_top25_raw_collapse: float = 0.58,
    raw_gap_min: float = 0.05,
    v12r_gap_min: float = 0.015,
    agree_frac_min: float = 1.00,
    allow_r1_extreme: bool = True,
    max_r1_cap: int = 15,
    max_outsiders_per_mol: int = 20,
    max_mols_rerun: int = 450,
    max_mols_smoke: int = 6,
    max_rescues_cap: int = 90,
    nb_t0: Optional[float] = None,
    tag: str = "AUDIT-V152-OUTSIDER-TIERED",
) -> dict:
    """Execute Stage-D Full-Coverage Tiered (`@R1/@R2/@R3`) Pure-Forward 4-Judge Outsider Rescue."""
    t0 = time.time()
    g = globals() if g is None else g
    is_rr = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(g.get("IS_RERUN", False))
    wdir = Path(work)
    sub_p = wdir / "submission.csv"

    aud: Dict[str, Any] = {
        "tag": tag,
        "status": "init",
        "is_rerun": bool(is_rr),
        "allow_r1_extreme": bool(allow_r1_extreme),
        "src_counts": {},
        "eligible_collapsed_mols": 0,
        "scored_mols": 0,
        "outsiders_scored": 0,
        "v12_rrkm_used": False,
        "v12_n_models": 0,
        "qual_r1": 0,
        "qual_r2": 0,
        "qual_r3": 0,
        "rescued_r1": 0,
        "rescued_r2": 0,
        "rescued_r3": 0,
        "rescued_r1_mids": [],
        "applied": False,
        "seconds": 0.0,
    }
    if not sub_p.is_file():
        aud["status"] = "missing_submission"
        return aud

    if is_rr and isinstance(nb_t0, (int, float)):
        left_s = 8.40 * 3600.0 - (time.time() - float(nb_t0)) - 420.0
        if left_s < 180.0:
            aud["status"] = "skipped_time_budget"
            aud["left_s"] = round(left_s, 1)
            return aud

    gdir = Path(assets_dir)
    _ensure_paths([str(gdir), str(v10_kit_dir), str(wdir)])

    sub = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    lists_by_mid: Dict[str, List[str]] = {}
    for mid, raw in zip(sub["molecule_id"].astype(str), sub["smiles"]):
        L = [t.strip() for t in str(raw).split(";") if t.strip()][:25]
        if len(L) >= 3 and L[0] not in _BAD_SMIS:
            lists_by_mid[mid] = L

    S = g.get("_C2_E160_STATE") or {}
    c2_raw_s37 = S.get("_c2_raw_out") or S.get("_c2_out") or {}
    v10_s37 = S.get("_v10_v2_out") or S.get("_v10_out") or {}
    v9_s37 = S.get("_v9_out") or {}
    ice_s37 = S.get("_ice_out") or {}
    gl_s37 = S.get("_gl_out") or {}
    v12r_s41 = (g.get("_V151_V12_RRKM_SCORES") or {}).get("v12_all4") or {}

    lib_max: Dict[str, float] = {}
    for lg in (g.get("LIB_MAX"), (g.get("_V136_CELL36_STATE") or {}).get("lib_max")):
        if isinstance(lg, dict):
            for k, v in lg.items():
                try:
                    fv = float(v)
                    if math.isfinite(fv) and fv > lib_max.get(str(k), 0.0):
                        lib_max[str(k)] = fv
                except Exception:
                    pass
    p_ev = wdir / "frozen_candidate_evidence.parquet"
    if p_ev.is_file():
        try:
            ev_df = pd.read_parquet(p_ev, columns=["molecule_id", "library_max"])
            for mid_v, lm_v in ev_df.itertuples(index=False):
                if pd.notna(lm_v):
                    fv = float(lm_v)
                    if fv > lib_max.get(str(mid_v), 0.0):
                        lib_max[str(mid_v)] = fv
        except Exception:
            pass

    # Load ALL 4 on-disk exact-mass outsider pools!
    raw_outsiders: Dict[str, List[Tuple[float, str, str]]] = collections.defaultdict(list)
    src_cnt = collections.Counter()

    nn_out_sc: Dict[Tuple[str, str], float] = {}
    p_onn = wdir / "outsider_neural_features.parquet"
    if p_onn.is_file():
        try:
            odf = pd.read_parquet(p_onn, columns=["molecule_id", "smiles", "neural_score"])
            for mid_v, smi_v, sc_v in odf.itertuples(index=False):
                if pd.notna(sc_v) and math.isfinite(float(sc_v)):
                    nn_out_sc[(str(mid_v), str(smi_v))] = float(sc_v)
        except Exception:
            pass

    p_oev = wdir / "outsider_evidence.parquet"
    src_prio = {"fusion_overflow": 1.00, "engine2": 0.85, "main_tail": 0.70, "pubchem": 0.55}
    if p_oev.is_file():
        try:
            oev = pd.read_parquet(p_oev, columns=["molecule_id", "smiles", "source", "source_rank"])
            for mid_v, smi_v, src_v, rk_v in oev.itertuples(index=False):
                mid_s, smi_s = str(mid_v), str(smi_v).strip()
                if not smi_s or smi_s in _BAD_SMIS:
                    continue
                nn_s = nn_out_sc.get((mid_s, smi_s), 0.0)
                prio = src_prio.get(str(src_v), 0.4) - 0.02 * float(rk_v or 1) + 0.35 * nn_s
                raw_outsiders[mid_s].append((prio, smi_s, str(src_v)))
                src_cnt[str(src_v)] += 1
        except Exception:
            pass

    p_e1 = wdir / "v148_e1_cont_scores.json"
    if p_e1.is_file():
        try:
            e1_d = json.loads(p_e1.read_text(encoding="utf-8"))
            for mid_s, d_m in e1_d.items():
                if not isinstance(d_m, dict):
                    continue
                for smi_s, sc_v in d_m.items():
                    if smi_s and smi_s not in _BAD_SMIS:
                        raw_outsiders[str(mid_s)].append((0.68 + 0.15 * float(sc_v), str(smi_s), "e1_cont"))
                        src_cnt["e1_cont"] += 1
        except Exception:
            pass

    # NEW POOL #3: `analog_cands.json` (+1,447 novel exact-mass spectral-analog outsiders on 400 mols!)
    p_an = wdir / "analog_cands.json"
    if p_an.is_file():
        try:
            an_d = json.loads(p_an.read_text(encoding="utf-8"))
            for mid_s, rec in an_d.items():
                if not isinstance(rec, dict):
                    continue
                c_logits = rec.get("cands") or {}
                s_map = rec.get("smiles") or {}
                for ik_k, smi_s in s_map.items():
                    smi_s = str(smi_s).strip()
                    if not smi_s or smi_s in _BAD_SMIS:
                        continue
                    lg = float(c_logits.get(ik_k, -2.5))
                    prio = 0.92 + 0.08 * max(-5.0, min(2.0, lg))
                    raw_outsiders[str(mid_s)].append((prio, smi_s, "analog_cands"))
                    src_cnt["analog_cands"] += 1
        except Exception:
            pass

    # NEW POOL #4: `eng_lists.json` (Engine 2 full ranked candidate lists)
    p_eng = wdir / "eng_lists.json"
    if p_eng.is_file():
        try:
            el_d = json.loads(p_eng.read_text(encoding="utf-8"))
            for mid_s, rec in el_d.items():
                smis = rec.get("smiles", []) if isinstance(rec, dict) else (rec if isinstance(rec, list) else [])
                for rk, smi_s in enumerate(smis[:40]):
                    smi_s = str(smi_s).strip()
                    if smi_s and smi_s not in _BAD_SMIS:
                        raw_outsiders[str(mid_s)].append((0.82 - 0.01 * rk, smi_s, "eng_lists"))
                        src_cnt["eng_lists"] += 1
        except Exception:
            pass

    aud["src_counts"] = dict(src_cnt)
    if not raw_outsiders:
        aud["status"] = "no_outsider_sources"
        aud["seconds"] = round(time.time() - t0, 2)
        return aud

    eff_lib_guard = float(lib_guard) if is_rr else 2.0
    comp_dir = str(g.get("COMP")) if g.get("COMP") is not None else None
    tier_a = _load_tier_a(input_root=input_root, comp_dir=comp_dir)
    med_nm, has_pos_set = _median_neutral_mass_by_mid(test_pq, set(lists_by_mid.keys()) & set(raw_outsiders.keys()))

    # Select collapsed molecules & mass-verified unique-ik14 outsiders
    sel_outsiders: Dict[str, List[Tuple[str, str, str]]] = {}
    top25_mean_by_mid: Dict[str, float] = {}
    scored_prio: List[Tuple[float, str]] = []
    for mid, L in lists_by_mid.items():
        if mid not in raw_outsiders or mid not in med_nm:
            continue
        if lib_max.get(mid, 0.0) >= eff_lib_guard:
            continue
        has_ice_gl = any(v is not None for v in (ice_s37.get(mid) or {}).values()) or any(
            v is not None for v in (gl_s37.get(mid) or {}).values()
        )
        is_pos = bool(has_ice_gl or (mid in has_pos_set))

        raw_maxs = []
        for dm in (c2_raw_s37.get(mid), v10_s37.get(mid), v9_s37.get(mid), v12r_s41.get(mid)):
            if dm:
                vs = [_fv(dm, s) for s in L]
                vs = [v for v in vs if math.isfinite(v) and 0.0 <= v <= 1.0]
                if vs:
                    raw_maxs.append(max(vs))
        top25_raw_mean = float(np.mean(raw_maxs)) if raw_maxs else 0.40
        top25_mean_by_mid[mid] = top25_raw_mean
        if is_rr and is_pos and top25_raw_mean >= max_top25_raw_collapse:
            continue
        if is_rr and (not is_pos) and top25_raw_mean >= max(max_top25_raw_collapse, 0.65):
            continue

        nm = med_nm[mid]
        tol_da = max(0.010, nm * 25.0 * 1e-6)
        seen_ik: Set[str] = set()
        for s in L:
            p = _canon_ik14_mass(s)
            if p is not None:
                seen_ik.add(p[1])

        cand_list: List[Tuple[str, str, str]] = []
        for _pr, smi_s, src_v in sorted(raw_outsiders[mid], key=lambda x: -x[0]):
            p = _canon_ik14_mass(smi_s)
            if p is None:
                continue
            _csmi, ik, mm = p
            if ik in seen_ik:
                continue
            if is_rr and tier_a and ik in tier_a:
                continue
            if abs(mm - nm) > tol_da:
                continue
            seen_ik.add(ik)
            cand_list.append((smi_s, ik, src_v))
            if len(cand_list) >= max_outsiders_per_mol:
                break
        if cand_list:
            sel_outsiders[mid] = cand_list
            prio_m = (0.25 if not is_pos else 0.0) + (1.0 - top25_raw_mean)
            scored_prio.append((prio_m, mid))

    scored_prio.sort(key=lambda x: -x[0])
    cap_m = int(max_mols_rerun if is_rr else max_mols_smoke)
    target_mids = [m for _, m in scored_prio[:cap_m]]
    aud["eligible_collapsed_mols"] = len(sel_outsiders)
    aud["scored_mols"] = len(target_mids)
    if not target_mids:
        aud["status"] = "no_collapsed_mols"
        aud["seconds"] = round(time.time() - t0, 2)
        return aud

    joint_map: Dict[str, List[str]] = {}
    for mid in target_mids:
        L = lists_by_mid[mid]
        outs = [x[0] for x in sel_outsiders[mid]]
        aud["outsiders_scored"] += len(outs)
        joint_map[mid] = list(L) + outs

    dev_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    c2_dev = torch.device(dev_str)

    import c2ms_cell47_helper_v5 as c2h
    try:
        from denovo_disagreement_court_v145 import _score_v10_for_court
    except Exception:
        from route2.denovo_disagreement_court_v145 import _score_v10_for_court

    c2p_pt = gdir / "c2ms_v6_ccbync_q0.75_s600_a0.65_fp16.pt"
    c2n_pt = gdir / "c2ms_v6_ccbync_q0.75_s600_a0.55_fp16.pt"
    c2p_sc, c2n_sc = {}, {}
    if c2p_pt.is_file():
        c2p_sc, c2n_sc, _ = c2h.score_dual_polarity_c2ms(
            Path(test_pq), joint_map, c2p_pt, c2ms_neg_ckpt=c2n_pt, device=c2_dev, batch_size=128
        )
        if c2_dev.type == "cuda":
            torch.cuda.empty_cache()

    v10_ckpts = [
        p for p in (gdir / "v10_ccbync_v2_s1_q0.70_best.pt", gdir / "v10_ccbync_v2_s2_q0.75_live.pt")
        if p.is_file()
    ]
    v10_sc = _score_v10_for_court(Path(test_pq), joint_map, v10_ckpts, Path(v10_kit_dir), device=str(c2_dev)) if v10_ckpts else {}

    v12_avg_sc: Dict[str, Dict[str, float]] = {}
    rrkm_sc: Dict[str, Dict[str, float]] = {}
    v12_all4_sc: Dict[str, Dict[str, float]] = {}
    try:
        try:
            from v152_gen_v12_rrkm_scorer import score_cand_map_v152
        except Exception:
            from route2.v152_gen_v12_rrkm_scorer import score_cand_map_v152
        dag_cache = g.setdefault("_V151_DAG_CACHE", {})
        sp_cache = g.setdefault("_V151_SPECS_CACHE", {})
        v12_out, v12_aud = score_cand_map_v152(
            test_pq=str(test_pq),
            cands_by_mid=joint_map,
            input_root=str(input_root),
            extra_dirs=extra_v12_dirs,
            ckpt_dirs=ckpt_v12_dirs,
            ckpt_mode=ckpt_mode,
            lib_max_map=None,
            lib_shield_tau=9.9,
            is_rerun=is_rr,
            dag_cache_inout=dag_cache,
            specs_cache_inout=sp_cache,
        )
        v12_avg_sc = v12_out.get("v12_avg") or {}
        rrkm_sc = v12_out.get("rrkm") or {}
        v12_all4_sc = v12_out.get("v12_all4") or {}
        aud["v12_rrkm_used"] = bool(v12_avg_sc or rrkm_sc)
        aud["v12_n_models"] = int(v12_aud.get("n_models", 0))
        aud["v12_sec"] = v12_aud.get("seconds", 0.0)
    except Exception as e_v12:
        aud["v12_err"] = repr(e_v12)[:160]

    def _c2_comb(mid: str, s: str) -> float:
        vp = _fv(c2p_sc.get(mid), s)
        vn = _fv(c2n_sc.get(mid), s)
        if math.isfinite(vp) and math.isfinite(vn):
            return 0.60 * vp + 0.40 * vn
        if math.isfinite(vp):
            return vp
        return vn

    # Tiered `@R1 / @R2 / @R3` Unanimous 4-Judge Rescue Gate
    rescues: List[Tuple[float, int, str, str, bool, str]] = []  # (all_gap, target_rank, mid, smi, is_pos, info)
    for mid in target_mids:
        L = lists_by_mid[mid]
        is_pos = mid in has_pos_set
        lm_v = lib_max.get(mid, 0.0)
        t25_m = top25_mean_by_mid.get(mid, 0.50)

        d_c2 = {s: _c2_comb(mid, s) for s in joint_map[mid]}
        d_v10 = v10_sc.get(mid) or {}
        d_v12 = v12_avg_sc.get(mid) or {}
        d_rrk = rrkm_sc.get(mid) or {}

        judges = []
        for jname, jdict, grp in (("c2", d_c2, "core"), ("v10", d_v10, "core"), ("v12", d_v12, "v12r"), ("rrkm", d_rrk, "v12r")):
            if not jdict:
                continue
            rvals = [_fv(jdict, s) for s in L]
            rvals = [v for v in rvals if math.isfinite(v)]
            if len(rvals) >= 2:
                judges.append((jname, jdict, max(rvals), grp))

        min_j = 4 if (v12_avg_sc and rrkm_sc) else (3 if (v12_avg_sc or rrkm_sc) else 2)
        if len(judges) < min_j:
            continue

        best_o: Optional[Tuple[float, int, str, str]] = None
        for smi_o, _ik, src_o in sel_outsiders[mid]:
            n_ok = n_ag = 0
            core_diffs: List[float] = []
            v12r_diffs: List[float] = []
            for _jn, jdict, top_mx, grp in judges:
                vo = _fv(jdict, smi_o)
                if not math.isfinite(vo):
                    continue
                n_ok += 1
                diff = vo - top_mx
                if diff > 0.0:
                    n_ag += 1
                if grp == "core":
                    core_diffs.append(diff)
                else:
                    v12r_diffs.append(diff)
            if n_ok < min_j or (n_ag / n_ok) < agree_frac_min:
                continue
            if len(core_diffs) < 2:
                continue
            mean_core = float(np.mean(core_diffs))
            min_core = float(min(core_diffs))
            min_v12r = float(min(v12r_diffs)) if v12r_diffs else min_core
            if mean_core < raw_gap_min or min_core < 0.02:
                continue
            if v12r_diffs and min_v12r < v12r_gap_min:
                continue
            all_diffs = core_diffs + v12r_diffs
            all_gap = float(np.mean(all_diffs))
            min_all = float(min(all_diffs))

            # Assign tiered target rank (`1`, `2`, or `3`):
            if (
                allow_r1_extreme
                and n_ok >= 4
                and (not is_rr or (lm_v < 0.65 and t25_m < 0.45))
                and mean_core >= 0.22
                and min_all >= 0.12
            ):
                trank = 1
            elif (not is_pos) or (mean_core >= 0.08 and min_core >= 0.03 and min_v12r >= 0.025):
                trank = 2
            else:
                trank = 3

            if best_o is None or all_gap > best_o[0]:
                best_o = (all_gap, trank, smi_o, f"R{trank}:{src_o}:{n_ag}/{n_ok}:c2v10=+{mean_core:.3f}:all=+{all_gap:.3f}")

        if best_o is not None:
            rescues.append((best_o[0], best_o[1], mid, best_o[2], is_pos, best_o[3]))
            aud[f"qual_r{best_o[1]}"] += 1

    rescues.sort(key=lambda x: -x[0])
    picks: Dict[str, Tuple[int, str, bool, str]] = {}
    r1_used = 0
    for _gap, trank, mid, smi_o, is_pos, info in rescues[:max_rescues_cap]:
        eff_r = trank
        if eff_r == 1:
            if r1_used < max_r1_cap:
                r1_used += 1
            else:
                eff_r = 2
        picks[mid] = (eff_r, smi_o, is_pos, info)
    aud["sample_picks"] = {m: picks[m][3] for m in list(picks.keys())[:8]}

    rescued_r1_mids: List[str] = []
    rescued_scores: Dict[str, Dict[str, Any]] = {}
    if is_rr and picks:
        new_col = []
        applied_picks: Dict[str, Tuple[int, str]] = {}
        for mid, raw in zip(sub["molecule_id"].astype(str), sub["smiles"]):
            if mid not in picks:
                new_col.append(raw)
                continue
            L = lists_by_mid[mid]
            eff_r, smi_o, _is_pos, _info = picks[mid]
            if smi_o in L:
                new_col.append(raw)
                continue
            ins_idx = max(0, min(eff_r - 1, len(L) - 1))
            if eff_r >= 2:
                assert ins_idx >= 1, f"Stage-D R1 lock violation on {mid}"
            out_L = L[:ins_idx] + [smi_o] + L[ins_idx:24]
            aud[f"rescued_r{eff_r}"] += 1
            applied_picks[mid] = (eff_r, smi_o)
            if ins_idx == 0:
                rescued_r1_mids.append(mid)
            new_col.append(";".join(out_L[:25]))
        if applied_picks:
            res = sub.assign(smiles=new_col)
            assert len(res) == len(sub) and (res["molecule_id"].values == sub["molecule_id"].values).all()
            tmp_p = sub_p.with_name(sub_p.name + ".staged_tmp")
            res.to_csv(tmp_p, index=False)
            assert pd.read_csv(tmp_p, dtype=str, keep_default_na=False).equals(res), "Stage-D atomic CSV round-trip mismatch!"
            os.replace(tmp_p, sub_p)
            aud["applied"] = True
            aud["status"] = "applied"
            aud["rescued_r1_mids"] = sorted(rescued_r1_mids)
            for mid, (eff_r, smi_o) in applied_picks.items():
                rec: Dict[str, Any] = {"smi": smi_o, "rank": int(eff_r)}
                vc2 = _c2_comb(mid, smi_o)
                if math.isfinite(vc2):
                    rec["c2"] = float(vc2)
                vv10 = _fv(v10_sc.get(mid), smi_o)
                if math.isfinite(vv10):
                    rec["v10"] = float(vv10)
                vv12 = _fv(v12_avg_sc.get(mid), smi_o)
                vrrk = _fv(rrkm_sc.get(mid), smi_o)
                vv12_all = _fv(v12_all4_sc.get(mid), smi_o)
                if math.isfinite(vv12):
                    rec["v12"] = float(vv12)
                if math.isfinite(vrrk):
                    rec["rrkm"] = float(vrrk)
                if math.isfinite(vv12_all):
                    rec["v12_all4"] = float(vv12_all)
                elif math.isfinite(vv12) or math.isfinite(vrrk):
                    va = [x for x in (vv12, vrrk) if math.isfinite(x)]
                    rec["v12_all4"] = float(sum(va) / len(va))
                rescued_scores[mid] = rec
        else:
            aud["status"] = "applied_zero_qualified"
    else:
        aud["status"] = "dryrun_smoke_ok" if not is_rr else "applied_zero_qualified"

    gc.collect()
    if c2_dev.type == "cuda":
        torch.cuda.empty_cache()

    aud["seconds"] = round(time.time() - t0, 2)
    print(f"[{tag}]", json.dumps({k: v for k, v in aud.items() if k != "rescued_scores" and not k.startswith("_")}), flush=True)
    aud["rescued_scores"] = rescued_scores
    return aud
