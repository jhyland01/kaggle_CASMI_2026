#!/usr/bin/env python3
"""MIT-Licensed `v151` Stage-D: 100% Pure Forward-Physics Collapsed-Top25 Unanimous Outsider Rescue!

Zero `NEON-8`, Zero `PMI-INV`, Zero raw `INVGEN`, Zero discriminative/FP scorers!
Every single judge is a 100% pure generative forward-physics (`mol -> MS2`) model:
  1. `C2MS-v6` (`c2p + c2n` dual-polarity continuous spectrum predictor, raw [0, 1])
  2. `2-Seed V10-v2` (`v10_s1 + v10_s2` forward fragmentation GNN, raw [0, 1])
  3. `GenFwdDAG-V12` (`v12 + v12b + v12c` 40-ch combinatorial DAG forward predictor, raw [0, 1])
  4. `NeuralRRKM-V1` (`rrkm` 40-ch physics-informed RRKM kinetic forward predictor, raw [0, 1])

Strict Unanimous 4-Judge Rescue Gate:
  - Only runs on `lib_max < 0.80` AND collapsed Top-25 (`mean(max25(c2), max25(v10), max25(v9), max25(v12r)) < 0.55`
    on POS, or `< 0.62` on ICE-blind NEG).
  - Deduplicated by `inchikey14` against Top-25, non-`E180X tier_a`, exact-mass verified (`<= max(0.010 Da, 25 ppm)`).
  - Outsider MUST strictly beat `max(Top-25)` on **100% of active pure-forward judges (`>= 4` when V12+RRKM loaded)**,
    with `mean_gap(c2, v10) >= 0.05`, `min_gap(c2, v10) >= 0.02`, AND `v12_gap >= 0.015`, `rrkm_gap >= 0.015`!
  - Rank-1 locked on NEG (`R2`), Rank-1 & Rank-2 locked on POS (`R3`), dropping only slot `#25`!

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
    if not smi or smi in _BAD_SMIS:
        return None
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        ik = MolToInchiKey(m)[:14]
        mm = float(rdMolDescriptors.CalcExactMolWt(m))
        if not ik or not math.isfinite(mm) or mm < 40.0:
            return None
        return Chem.MolToSmiles(m, canonical=True), ik, mm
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
    for mod_name in ("v151_cont_s1_meta_fusion", "route2.v151_cont_s1_meta_fusion", "v148_cont_s1_meta_fusion"):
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


def run_v151_outsider_rescue_pure(
    work: str,
    test_pq: str,
    assets_dir: str,
    v10_kit_dir: str = "",
    g: Optional[dict] = None,
    input_root: str = "/kaggle/input",
    extra_v12_dirs: Sequence[str] = (),
    ckpt_v12_dirs: Sequence[str] = (),
    use_wise_if_found: bool = True,
    lib_guard: float = 0.80,
    max_top25_raw_collapse: float = 0.55,
    raw_gap_min: float = 0.05,
    v12r_gap_min: float = 0.015,
    agree_frac_min: float = 1.00,
    max_outsiders_per_mol: int = 12,
    max_mols_rerun: int = 160,
    max_mols_smoke: int = 6,
    pos_insert_rank: int = 3,   # 1-based -> R3 (R1/R2 locked!)
    neg_insert_rank: int = 2,   # 1-based -> R2 (R1 locked!)
    max_rescues_cap: int = 25,
    tag: str = "AUDIT-V151-OUTSIDER-PUREFWD",
) -> dict:
    """Execute Stage-D 100% Pure Forward-Physics Unanimous Outsider Rescue (`C2MS-v6 + V10-v2 + V12 + NeuralRRKM`)."""
    t0 = time.time()
    g = globals() if g is None else g
    is_rr = bool(os.getenv("KAGGLE_IS_COMPETITION_RERUN")) or bool(g.get("IS_RERUN", False))
    wdir = Path(work)
    sub_p = wdir / "submission.csv"

    aud: Dict[str, Any] = {
        "tag": tag,
        "status": "init",
        "is_rerun": bool(is_rr),
        "eligible_collapsed_mols": 0,
        "scored_mols": 0,
        "outsiders_scored": 0,
        "v12_rrkm_used": False,
        "v12_ckpts": {},
        "qual_pos": 0,
        "qual_neg": 0,
        "rescued_pos": 0,
        "rescued_neg": 0,
        "applied": False,
        "seconds": 0.0,
    }
    if not sub_p.is_file():
        aud["status"] = "missing_submission"
        return aud

    gdir = Path(assets_dir)
    _ensure_paths([str(gdir), str(v10_kit_dir), str(wdir)])

    sub = pd.read_csv(sub_p, dtype=str, keep_default_na=False)
    lists_by_mid: Dict[str, List[str]] = {}
    for mid, raw in zip(sub["molecule_id"].astype(str), sub["smiles"]):
        L = [t.strip() for t in str(raw).split(";") if t.strip()][:25]
        if len(L) >= 3 and L[0] not in _BAD_SMIS:
            lists_by_mid[mid] = L

    # 1. Gather lib_max + existing Top-25 raw forward scores from Cell 37 & Cell 41 (`_V151_V12_RRKM_SCORES`)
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

    # 2. Load ALREADY-ON-DISK outsider pools (`outsider_evidence.parquet`, `outsider_neural_features.parquet`, `v148_e1_cont_scores.json`)
    raw_outsiders: Dict[str, List[Tuple[float, str, str]]] = collections.defaultdict(list)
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
    src_prio = {"fusion_overflow": 1.0, "engine2": 0.85, "main_tail": 0.70, "pubchem": 0.55}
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
                        raw_outsiders[str(mid_s)].append((0.65 + 0.15 * float(sc_v), str(smi_s), "e1_cont"))
        except Exception:
            pass

    if not raw_outsiders:
        aud["status"] = "no_outsider_sources"
        aud["seconds"] = round(time.time() - t0, 2)
        return aud

    eff_lib_guard = float(lib_guard) if is_rr else 2.0
    comp_dir = str(g.get("COMP")) if g.get("COMP") is not None else None
    tier_a = _load_tier_a(input_root=input_root, comp_dir=comp_dir)
    med_nm, has_pos_set = _median_neutral_mass_by_mid(test_pq, set(lists_by_mid.keys()) & set(raw_outsiders.keys()))

    # 3. Select collapsed molecules & mass-verified, non-tier_a unique-ik14 outsiders
    sel_outsiders: Dict[str, List[Tuple[str, str, str]]] = {}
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
        if is_rr and is_pos and top25_raw_mean >= max_top25_raw_collapse:
            continue
        if is_rr and (not is_pos) and top25_raw_mean >= max(max_top25_raw_collapse, 0.62):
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

    # 4. Score `[Top-25 + outsiders]` with 4 orthogonal 100% pure forward-physics engines!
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

    # Pure Forward `GenFwdDAG-V12` (`v12_avg`) + `NeuralRRKM-V1` (`rrkm`), reusing cached DAGs & spectra!
    v12_avg_sc: Dict[str, Dict[str, float]] = {}
    rrkm_sc: Dict[str, Dict[str, float]] = {}
    try:
        try:
            from v151_gen_v12_rrkm_scorer import score_cand_map_v12_rrkm
        except Exception:
            from route2.v151_gen_v12_rrkm_scorer import score_cand_map_v12_rrkm
        dag_cache = g.setdefault("_V151_DAG_CACHE", {})
        sp_cache = g.setdefault("_V151_SPECS_CACHE", {})
        v12_out, v12_aud = score_cand_map_v12_rrkm(
            test_pq=str(test_pq),
            cands_by_mid=joint_map,
            input_root=str(input_root),
            extra_dirs=extra_v12_dirs,
            ckpt_dirs=ckpt_v12_dirs,
            use_wise_if_found=use_wise_if_found,
            lib_max_map=None,   # already gated above!
            lib_shield_tau=9.9,
            is_rerun=is_rr,
            dag_cache_inout=dag_cache,
            specs_cache_inout=sp_cache,
        )
        v12_avg_sc = v12_out.get("v12_avg") or {}
        rrkm_sc = v12_out.get("rrkm") or {}
        aud["v12_rrkm_used"] = bool(v12_avg_sc or rrkm_sc)
        aud["v12_ckpts"] = v12_aud.get("ckpts", {})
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

    # 5. Strict Unanimous 4-Judge Pure-Forward Rescue Gate (`BeatALL25_100%`!)
    rescues: List[Tuple[float, str, str, bool, str]] = []
    for mid in target_mids:
        L = lists_by_mid[mid]
        is_pos = mid in has_pos_set
        d_c2 = {s: _c2_comb(mid, s) for s in joint_map[mid]}
        d_v10 = v10_sc.get(mid) or {}
        d_v12 = v12_avg_sc.get(mid) or {}
        d_rrk = rrkm_sc.get(mid) or {}

        judges = []
        for jname, jdict, grp in (
            ("c2", d_c2, "core"),
            ("v10", d_v10, "core"),
            ("v12", d_v12, "v12r"),
            ("rrkm", d_rrk, "v12r"),
        ):
            if not jdict:
                continue
            rvals = [_fv(jdict, s) for s in L]
            rvals = [v for v in rvals if math.isfinite(v)]
            if len(rvals) >= 2:
                judges.append((jname, jdict, max(rvals), grp))

        min_j = 4 if (v12_avg_sc and rrkm_sc) else (3 if (v12_avg_sc or rrkm_sc) else 2)
        if len(judges) < min_j:
            continue

        best_o: Optional[Tuple[float, str, str]] = None
        for smi_o, _ik, src_o in sel_outsiders[mid]:
            n_ok = n_ag = 0
            core_diffs: List[float] = []
            v12r_diffs: List[float] = []
            for jname, jdict, top_mx, grp in judges:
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
            if mean_core < raw_gap_min or min(core_diffs) < 0.02:
                continue
            if v12r_diffs and min(v12r_diffs) < v12r_gap_min:
                continue
            all_gap = float(np.mean(core_diffs + v12r_diffs))
            if best_o is None or all_gap > best_o[0]:
                best_o = (all_gap, smi_o, f"{src_o}:{n_ag}/{n_ok}:c2v10=+{mean_core:.3f}:all=+{all_gap:.3f}")

        if best_o is not None:
            rescues.append((best_o[0], mid, best_o[1], is_pos, best_o[2]))
            if is_pos:
                aud["qual_pos"] += 1
            else:
                aud["qual_neg"] += 1

    rescues.sort(key=lambda x: -x[0])
    picks = {mid: (smi_o, is_pos, info) for _, mid, smi_o, is_pos, info in rescues[:max_rescues_cap]}
    aud["sample_picks"] = {m: picks[m][2] for m in list(picks.keys())[:6]}

    if is_rr and picks:
        new_col = []
        for mid, raw in zip(sub["molecule_id"].astype(str), sub["smiles"]):
            if mid not in picks:
                new_col.append(raw)
                continue
            L = lists_by_mid[mid]
            smi_o, is_pos, _info = picks[mid]
            if smi_o in L:
                new_col.append(raw)
                continue
            ins_idx = max(1, (pos_insert_rank - 1) if is_pos else (neg_insert_rank - 1))
            ins_idx = min(ins_idx, len(L) - 1)
            out_L = L[:ins_idx] + [smi_o] + L[ins_idx:24]
            assert out_L[0] == L[0], f"Stage-D R1 lock violation on {mid}"
            if is_pos:
                assert out_L[:2] == L[:2], f"Stage-D POS R1/R2 lock violation on {mid}"
                aud["rescued_pos"] += 1
            else:
                aud["rescued_neg"] += 1
            new_col.append(";".join(out_L[:25]))
        sub["smiles"] = new_col
        sub.to_csv(sub_p, index=False)
        aud["applied"] = True
        aud["status"] = "applied"
    else:
        aud["status"] = "dryrun_smoke_ok" if not is_rr else "applied_zero_qualified"

    gc.collect()
    if c2_dev.type == "cuda":
        torch.cuda.empty_cache()

    aud["seconds"] = round(time.time() - t0, 2)
    print(f"[{tag}]", json.dumps(aud), flush=True)
    return aud
