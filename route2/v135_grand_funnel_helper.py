#!/usr/bin/env python3
"""Production MIT Cell 39 Helper for `v135` — `154 MILLION`-Structure Physics-Verified Weak Funnel!

Upgrades over `v134` (`v134_funnel_rescue_helper.py`, ZERO new Kaggle datasets, `ds = 21 <= 22`!):
  1. **Already-Mounted `105.9M` PubChem Expansion (`dmitriigluzdov/casmi26-pubchem-popularity-prior`)**:
     Queries `FingerprintIndex` + `CandidateView` + `delta_pc`/`growth_pc` using OUR already-computed
     `DreamsFP-D2-OptA CHAMP` logits (`drfp_z[mol]`), admitting up to `pc_extra_k=6` out-of-`771k`-pool
     candidates (`3` Pure DreamsFP + `3` Prior-Assisted `z + 0.25*pop + 0.20*log1p(lotus)`) on `weak`
     molecules (strict `pc_budget_s = 360.0` guard, zero RAM, `< 15 ms/mol`!).
  2. **Already-Computed `47.7M` V66AG Virtual & Analog Tier Rescue (`0.00s` extra discovery!)**:
     Loads exact-mass (`±12 ppm`) novel candidates from `/kaggle/working/analog_cands.json` (`an_extra_k=3`)
     and `/kaggle/working/vt_lists.json` (`vt_extra_k=3`) on `weak` molecules (which `STRAT` previously
     discarded because they lacked forward-physics verification!), computing their exact `DreamsFP-D2`
     bit-scores on the fly and verifying ALL of them head-to-head with our 4-Architecture Physics Suite!
  3. **Full `v134` Speed & Safety Foundation**:
     - `150x` RAM preload of `pool_fp.npy` (`363 MB`) + `mol_vectors.npy` (`1.11 GB`) (`625s -> ~5s`!).
     - Unified raw RDKit `smi_k14(s)` deduplication (`dup_smi = 0, dup_k14 = 0` guaranteed!).
     - Stage-2a: `C2MS-v6-CCBYNC` + `4-Arm IsomerCrossPhys-v4-CCBYNC` (`max_cands_phys = 42`).
     - Stage-2b: Dual-T4 Parallel `ICEBERG-v3-CCBYNC (cuda:0) || GLACIER-v5-CCBYNC (cuda:1)` (`k_fun=12`,
       verified `.ice_site_ok` wheel-manifest guard + H1N1 proxy coverage).
     - Strict `R1_LOCK = True` on `nonweak` (`32.5%`) + configurable `r1_lock_weak` / `r1_bonus_weak` on `weak`.

Compliance: 100% NIST-free (`train.parquet` + spotless `CC-BY-NC` MassBank/GNPS + CC0/CC-BY + MIT team code).
"""
from __future__ import annotations

import gc
import importlib.util
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import Descriptors


def _zscore(vals: np.ndarray) -> np.ndarray:
    v = np.asarray(vals, dtype=np.float64)
    if len(v) < 2:
        return np.zeros_like(v)
    sd = float(v.std())
    return (v - float(v.mean())) / (sd if sd > 1e-6 else 1.0)


def _select_diverse_spectra(rows: List[tuple], max_per_pol: int = 3) -> List[tuple]:
    """Pick up to `max_per_pol` CE-diverse spectra per polarity (lowest, mid, highest CE)."""
    pos_r = sorted([r for r in rows if r[4] > 0], key=lambda x: x[5])
    neg_r = sorted([r for r in rows if r[4] < 0], key=lambda x: x[5])
    picked = []
    for arr_r in (pos_r, neg_r):
        if not arr_r:
            continue
        if len(arr_r) <= max_per_pol:
            picked.extend(arr_r)
        else:
            idxs = sorted(set([0, len(arr_r) // 2, len(arr_r) - 1]))
            for j in idxs:
                picked.append(arr_r[j])
    return picked


def _load_pc105m_handles(input_root: Path) -> Tuple[dict, dict]:
    """Locate & open zero-RAM mmap handles for already-mounted `dmitriigluzdov/casmi26-pubchem-popularity-prior`."""
    handles = dict(pc_idx=None, pc_cv=None, pc_off=None, pc_smi=None, pc_lsyn=None, pc_sup={})
    meta = dict(pc105m_loaded=False, pc105m_n=0, pc105m_err="")
    try:
        fi_hits = sorted(Path(input_root).rglob("fingerprint_index.py"), key=lambda p: len(str(p)))
        for fi_p in fi_hits:
            pop_root = fi_p.parent
            if (pop_root / "INDEX.json").exists() and (pop_root / "casmi26-pubchem-tier" / "pc_mass.npy").exists():
                sp = importlib.util.spec_from_file_location("_v135_fp_index", str(fi_p))
                mod = importlib.util.module_from_spec(sp)
                sp.loader.exec_module(mod)
                handles["pc_idx"] = mod.FingerprintIndex(pop_root, collection="pubchem", cache_parts=2)
                handles["pc_cv"] = mod.CandidateView(pop_root)
                handles["pc_off"] = np.load(pop_root / "casmi26-pubchem-tier" / "pc_off.npy", mmap_mode="r", allow_pickle=False)
                handles["pc_smi"] = np.load(pop_root / "casmi26-pubchem-tier" / "pc_smiles.npy", mmap_mode="r", allow_pickle=False)
                if (pop_root / "pc_lsynonyms.npy").exists():
                    handles["pc_lsyn"] = np.load(pop_root / "pc_lsynonyms.npy", mmap_mode="r", allow_pickle=False)
                for org_i, pref in ((1, "delta_pc_"), (2, "growth_pc_")):
                    op, spf = pop_root / f"{pref}off.npy", pop_root / f"{pref}smiles.npy"
                    if op.exists() and spf.exists():
                        handles["pc_sup"][org_i] = (
                            np.load(op, mmap_mode="r", allow_pickle=False),
                            np.load(spf, mmap_mode="r", allow_pickle=False),
                        )
                meta["pc105m_loaded"] = True
                meta["pc105m_n"] = int(handles["pc_idx"].spec["rows"])
                break
    except Exception as e:
        meta["pc105m_err"] = f"{type(e).__name__}: {str(e)[:120]}"
        handles = dict(pc_idx=None, pc_cv=None, pc_off=None, pc_smi=None, pc_lsyn=None, pc_sup={})
    return handles, meta


def _exact_mass_ppm(smi: str, nm_ref: float) -> Tuple[Optional[float], Optional[str]]:
    if not smi or not np.isfinite(nm_ref) or nm_ref <= 0:
        return None, None
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None, None
    try:
        mw = float(Descriptors.ExactMolWt(m))
        cs = Chem.MolToSmiles(m)
        return abs(mw - nm_ref) / nm_ref * 1e6, cs
    except Exception:
        return None, None


def apply_v135_grand_funnel_rescue(
    sub_df: pd.DataFrame,
    test_df: pd.DataFrame,
    dr6_engine: Any,
    drfp_z: Dict[str, np.ndarray],
    fp_bits: np.ndarray,
    c2ms_ckpt_path: Path,
    icphys_ckpts_weights: Sequence[Tuple[Path, float]],
    weak_set: Set[str],
    lib_r1_shield: Set[str],
    input_root: Path = Path("/kaggle/input"),
    work_root: Path = Path("/kaggle/working"),
    device: str = "cuda",
    # Stage-2b Dual-T4 Parallel Forward-Physics Funnel (`GLACIER-v5 || ICEBERG-v3`)
    ice_fuse: Any = None,
    gl_fuse: Any = None,
    ice_pkg_dir: Optional[str] = None,
    gl_pkg_dir: Optional[str] = None,
    site_dir: Optional[str] = None,
    gl_h1n1_fn: Any = None,
    fw_extra_args: Sequence[str] = (),
    # Weights & Guardrails
    w_fp: float = 0.55,
    w_v2: float = 0.30,
    w_c2: float = 0.45,
    w_icp: float = 0.60,
    w_gl: float = 0.80,
    w_ice: float = 0.70,
    ppm_lam: float = 0.25,
    k_fun: int = 12,
    r1_lock_weak: bool = False,
    r1_bonus_weak: float = 0.28,
    ppm: float = 10.0,
    topn_extra: int = 15,
    pc_extra_k: int = 6,
    an_extra_k: int = 3,
    vt_extra_k: int = 3,
    pc_budget_s: float = 360.0,
    max_cands_phys: int = 42,
    k_chain: float = 8.0,
    k_ret: float = 5.0,
    preload_ram: bool = True,
    time_budget_s: float = 4200.0,
    nb_t0: Optional[float] = None,
) -> Tuple[pd.DataFrame, dict]:
    """Unified `v135` `154M`-Structure Physics-Verified Weak Funnel (`771k + 105.9M PubChem + 47.7M VT/Analog`)!"""
    from lm.c2ms_v3_physics import (
        collate_c2ms_v3_records,
        compute_c2ms_v3_metrics,
        extract_c2ms_v3_graph,
        load_c2ms_v3_checkpoint,
        prepare_clean_f1234_spectrum,
    )
    from lm.isomer_crossphys import (
        build_cand_spec_item,
        collate_crossphys_groups,
        load_crossphys_ckpt,
        prep_observed_peaks,
    )
    from route2.v83_pool_fusion import FPNET_ADDUCT_IX, compute_fpnet_bits

    t0 = time.time()
    dev = torch.device(
        device if (device == "cuda" and torch.cuda.is_available())
        else ("mps" if (device == "mps" and torch.backends.mps.is_available()) else "cpu")
    )
    nbits = int(len(fp_bits))
    unk = FPNET_ADDUCT_IX.get("<unk>", 0)

    def _session_left_s() -> float:
        rem_b = time_budget_s - (time.time() - t0)
        if nb_t0 is not None:
            rem_s = 8.65 * 3600.0 - (time.time() - float(nb_t0))
            return min(rem_b, rem_s)
        return rem_b

    # 1. Preload 710k `pool_fp.npy` + 725k `mol_vectors.npy` into RAM + open zero-RAM `105.9M` PubChem & disk `analog`/`vt`
    t_pre = time.time()
    def _find_pool(name: str) -> Optional[Path]:
        hits = sorted([p for p in Path(input_root).rglob(name)], key=lambda p: len(str(p)))
        v2h = [p for p in hits if "casmi26-v2-pool" in str(p) or "casmi26_v2_pool" in str(p)]
        return v2h[0] if v2h else (hits[0] if hits else None)

    pm_p = _find_pool("pool_meta.parquet")
    pfp_p = _find_pool("pool_fp.npy")
    has_v2pool = pm_p is not None and pfp_p is not None and len(drfp_z) > 0
    if has_v2pool:
        pmeta = pd.read_parquet(str(pm_p), columns=["key", "mass", "smiles"])
        v2_keys = pmeta["key"].astype(str).str[:14].to_numpy()
        v2_smis = pmeta["smiles"].astype(str).to_numpy()
        v2_mass = pmeta["mass"].to_numpy(dtype=np.float64)
        v2_ord = np.argsort(v2_mass)
        v2_ms = v2_mass[v2_ord]
        v2_pfp = np.load(str(pfp_p)) if preload_ram else np.load(str(pfp_p), mmap_mode="r")
        v2_k2r: Dict[str, int] = {}
        for idx_r, k in enumerate(v2_keys):
            if k not in v2_k2r:
                v2_k2r[k] = idx_r
    else:
        v2_keys = v2_smis = v2_mass = v2_ord = v2_ms = v2_pfp = None
        v2_k2r = {}

    mv_orig = getattr(dr6_engine, "mv", None)
    if preload_ram and isinstance(mv_orig, np.memmap):
        try:
            dr6_engine.mv = np.array(mv_orig, copy=True)
        except Exception as _me:
            print(f"[v135] mv RAM preload fallback to mmap: {_me}", flush=True)

    # Zero-RAM 105.9M PubChem handles (already mounted Dataset #8!)
    pc_h, pc_meta = _load_pc105m_handles(input_root) if pc_extra_k > 0 else (dict(pc_idx=None), dict(pc105m_loaded=False, pc105m_n=0, pc105m_err="disabled"))

    # Already-computed V66AG `analog_cands.json` + `vt_lists.json` on `/kaggle/working/` (0.00s discovery!)
    an_data: Dict[str, Any] = {}
    an_path = Path(work_root) / "analog_cands.json"
    if an_extra_k > 0 and an_path.is_file():
        try:
            an_data = json.loads(an_path.read_text(encoding="utf-8"))
        except Exception:
            an_data = {}

    vt_data: Dict[str, Any] = {}
    vt_path = Path(work_root) / "vt_lists.json"
    if vt_extra_k > 0 and vt_path.is_file():
        try:
            vt_data = json.loads(vt_path.read_text(encoding="utf-8"))
        except Exception:
            vt_data = {}

    pre_s = round(time.time() - t_pre, 2)
    print(
        f"[v135 Rescue] Preload(ram={preload_ram}) in {pre_s}s | v2pool={has_v2pool} | "
        f"pc105m={pc_meta['pc105m_loaded']}({pc_meta['pc105m_n']:,}) | analog={len(an_data)} | vt={len(vt_data)}",
        flush=True,
    )

    # 2. Pass 1: RAM-Accelerated 154M Candidate Retrieval (`710k FP` + `725k DreaMS-v2` + `105.9M PubChem` + `47.7M VT/Analog`)!
    t_ret = time.time()
    pc_elapsed_s = 0.0
    mol_records: List[dict] = []
    uniq_smis: Set[str] = set()
    stats = dict(
        scored_rows=0, total_rows=len(sub_df), rows_changed=0, r1_changed_weak=0,
        weak_mols=0, nonweak_mols=0, r1_locked=0,
        c2_scored_mols=0, icp_scored_mols=0, icp_arms=0,
        gl_weak_scored=0, ice_weak_scored=0,
        extra_fp_added=0, extra_v2_added=0, extra_pc105m_added=0, extra_analog_added=0, extra_vt_added=0,
        pc105m_mols=0, pc105m_budget_stops=0,
        dup_k14_blocked=0,
        has_v2pool=has_v2pool, n_v2_arms=len(dr6_engine.v2_arms),
        pc105m_loaded=pc_meta["pc105m_loaded"], pc105m_n=pc_meta["pc105m_n"],
        analog_loaded_n=len(an_data), vt_loaded_n=len(vt_data),
        preload_ram=preload_ram, preload_s=pre_s,
        budget_stopped=False,
    )

    pc_idx, pc_cv, pc_off, pc_smi, pc_lsyn, pc_sup = (
        pc_h.get("pc_idx"), pc_h.get("pc_cv"), pc_h.get("pc_off"),
        pc_h.get("pc_smi"), pc_h.get("pc_lsyn"), pc_h.get("pc_sup", {}),
    )

    for i in range(len(sub_df)):
        mol = str(sub_df.iloc[i]["molecule_id"])
        cands = [c.strip() for c in str(sub_df.iloc[i]["smiles"]).split(";") if c.strip()]
        if not cands:
            mol_records.append(dict(row_i=i, mol=mol, skip=True))
            continue
        is_weak = mol in weak_set
        if is_weak:
            stats["weak_mols"] += 1
        else:
            stats["nonweak_mols"] += 1
        cand_k14s = [dr6_engine.smi_k14(s) for s in cands]
        nms_mol = [float(x) for x in dr6_engine.neutm.get(mol, []) if np.isfinite(x) and x > 0]
        nm_ref = float(np.median(nms_mol)) if nms_mol else float("nan")

        # Retriever A: DreaMS-Aligner-v2 + FIXED dreams__control (725k)
        rows_v2 = [dr6_engine.lookup_row(s)[0] for s in cands]
        win_v2 = dr6_engine.window_rows(mol, ppm=ppm, cap=4000)
        pool_v2 = list(dict.fromkeys([r for r in rows_v2 if r is not None] + win_v2))
        v2_rmap = dr6_engine.score_pool_rows(mol, pool_v2) if pool_v2 else {}
        v2_kmap: Dict[str, float] = {}
        v2_ppm: Dict[str, float] = {}
        pm_v2_arr = getattr(dr6_engine, "pmass", None)
        for r_idx, s_val in v2_rmap.items():
            k14_w = str(dr6_engine.pool_ids[r_idx])
            if s_val > v2_kmap.get(k14_w, -1e9):
                v2_kmap[k14_w] = float(s_val)
                if pm_v2_arr is not None and np.isfinite(nm_ref):
                    v2_ppm[k14_w] = abs(float(pm_v2_arr[r_idx]) - nm_ref) / nm_ref * 1e6
        extra_v2: List[Tuple[str, str]] = []
        if v2_rmap and win_v2:
            if ppm_lam > 0 and pm_v2_arr is not None and np.isfinite(nm_ref):
                w_sc = np.array([v2_rmap.get(r, -1e9) for r in win_v2], dtype=np.float64)
                w_pp = np.abs(pm_v2_arr[win_v2].astype(np.float64) - nm_ref) / nm_ref * 1e6
                w_comb = _zscore(w_sc) + ppm_lam * np.maximum(0.0, 1.0 - w_pp / ppm)
                top_w2 = [win_v2[j] for j in np.argsort(-w_comb)[:topn_extra]]
            else:
                top_w2 = sorted(win_v2, key=lambda r: -v2_rmap.get(r, -1e9))[:topn_extra]
            for r in top_w2:
                se_v2 = str(dr6_engine.pool_smis[r])
                ke_v2 = dr6_engine.smi_k14(se_v2) or str(dr6_engine.pool_ids[r])
                sv_v2 = float(v2_rmap.get(r, -1e9))
                if sv_v2 > v2_kmap.get(ke_v2, -1e9):
                    v2_kmap[ke_v2] = sv_v2
                    if pm_v2_arr is not None and np.isfinite(nm_ref):
                        v2_ppm[ke_v2] = abs(float(pm_v2_arr[r]) - nm_ref) / nm_ref * 1e6
                extra_v2.append((ke_v2, se_v2))

        # Retriever B: OUR DreamsFP-D2-OptA (710k) — unified to raw RDKit `smi_k14`!
        zm = drfp_z.get(mol)
        fp_kmap: Dict[str, float] = {}
        fp_ppm: Dict[str, float] = {}
        extra_fp: List[Tuple[str, str]] = []
        if has_v2pool and zm is not None:
            win_fp_rows = {}
            for nm in nms_mol:
                lo = int(np.searchsorted(v2_ms, nm * (1.0 - ppm * 1e-6), "left"))
                hi = int(np.searchsorted(v2_ms, nm * (1.0 + ppm * 1e-6), "right"))
                if hi > lo:
                    for r in v2_ord[lo:hi][:4000]:
                        win_fp_rows[int(r)] = 1
            if win_fp_rows:
                wfp_arr = np.asarray(list(win_fp_rows), dtype=np.int64)
                sw = np.empty(len(wfp_arr), dtype=np.float32)
                for cs_i in range(0, len(wfp_arr), 1024):
                    idx_b = wfp_arr[cs_i : cs_i + 1024]
                    Fb = np.unpackbits(v2_pfp[idx_b], axis=1)[:, :nbits].astype(np.float32)
                    sw[cs_i : cs_i + len(idx_b)] = Fb @ zm
                for r_idx, s_val in zip(wfp_arr, sw):
                    k14_w = str(v2_keys[r_idx])
                    if s_val > fp_kmap.get(k14_w, -1e9):
                        fp_kmap[k14_w] = float(s_val)
                        if np.isfinite(nm_ref):
                            fp_ppm[k14_w] = abs(float(v2_mass[r_idx]) - nm_ref) / nm_ref * 1e6
                if ppm_lam > 0 and np.isfinite(nm_ref):
                    f_pp = np.abs(v2_mass[wfp_arr] - nm_ref) / nm_ref * 1e6
                    f_comb = _zscore(sw) + ppm_lam * np.maximum(0.0, 1.0 - f_pp / ppm)
                    ow_fp = np.argsort(-f_comb)[:topn_extra]
                else:
                    ow_fp = np.argsort(-sw)[:topn_extra]
                for j in ow_fp:
                    r_idx = int(wfp_arr[j])
                    se = str(v2_smis[r_idx])
                    ke_raw = dr6_engine.smi_k14(se) or str(v2_keys[r_idx])
                    s_val = float(sw[j])
                    if s_val > fp_kmap.get(ke_raw, -1e9):
                        fp_kmap[ke_raw] = s_val
                        if np.isfinite(nm_ref):
                            fp_ppm[ke_raw] = abs(float(v2_mass[r_idx]) - nm_ref) / nm_ref * 1e6
                    extra_fp.append((ke_raw, se))
            for s_c, k14_c in zip(cands, cand_k14s):
                if not k14_c or k14_c in fp_kmap:
                    continue
                if k14_c in v2_k2r:
                    fb = np.unpackbits(v2_pfp[v2_k2r[k14_c]])[:nbits].astype(np.float32)
                    fp_kmap[k14_c] = float(fb @ zm)
                else:
                    fb = compute_fpnet_bits(s_c, fp_bits)
                    if fb is not None:
                        fp_kmap[k14_c] = float(fb.astype(np.float32) @ zm)

        # Build deduplicated `771k` union first
        k2smi: Dict[str, str] = {}
        chain_keys: List[str] = []
        for k_i, (s_c, k14_c) in enumerate(zip(cands, cand_k14s)):
            ku = k14_c if k14_c else f"__raw_{k_i}_{s_c}"
            if ku not in k2smi:
                k2smi[ku] = s_c
                chain_keys.append(ku)
        chain_set = set(chain_keys)
        extra_keys: List[str] = []
        for pair_i in range(max(len(extra_fp), len(extra_v2))):
            if pair_i < len(extra_fp):
                ke, se = extra_fp[pair_i]
                if not ke or ke in chain_set or ke in k2smi:
                    stats["dup_k14_blocked"] += 1
                else:
                    k2smi[ke] = se
                    extra_keys.append(ke)
                    stats["extra_fp_added"] += 1
            if pair_i < len(extra_v2):
                ke, se = extra_v2[pair_i]
                if not ke or ke in chain_set or ke in k2smi:
                    stats["dup_k14_blocked"] += 1
                else:
                    k2smi[ke] = se
                    extra_keys.append(ke)
                    stats["extra_v2_added"] += 1

        # Retriever C (`weak` ONLY!): `105.9M` PubChem (`Dataset #8`) out-of-771k-pool rescue (`3` Pure + `3` Prior)!
        extra_oop_keys: List[str] = []
        if is_weak and pc_idx is not None and pc_cv is not None and pc_extra_k > 0 and zm is not None and np.isfinite(nm_ref):
            if pc_elapsed_s >= pc_budget_s:
                stats["pc105m_budget_stops"] += 1
            else:
                t_pc0 = time.time()
                try:
                    win = pc_cv.window(nm_ref, ppm=ppm, fields=("lsid", "lpmid", "lotus_refs", "np"), smiles=False)
                    is_base = (win["origin"] == 0)
                    if np.any(is_base):
                        b_rows = win["source_row"][is_base]
                        b_mass = win["mass"][is_base].astype(np.float64)
                        b_lsid = np.ma.filled(win["lsid"][is_base], 0.0).astype(np.float32)
                        b_lpmid = np.ma.filled(win["lpmid"][is_base], 0.0).astype(np.float32)
                        b_lotus = np.ma.filled(win["lotus_refs"][is_base], 0).astype(np.int32)
                        b_np = np.ma.filled(win["np"][is_base], 0).astype(np.uint8)
                        b_pop = b_lsid + b_lpmid
                        if len(b_rows) > 2500:
                            pri = b_pop + 0.8 * np.log1p(b_lotus.astype(np.float32)) + 2.0 * (b_np > 0).astype(np.float32) - 0.05 * np.abs(1e6 * (b_mass - nm_ref) / nm_ref)
                            sel_i = np.argpartition(-pri, 2499)[:2500]
                            b_rows, b_mass, b_pop, b_lotus = b_rows[sel_i], b_mass[sel_i], b_pop[sel_i], b_lotus[sel_i]
                        fp_pk, _, st_pc = pc_idx.get(b_rows, view="public")
                        valid_pc = (st_pc == 0)
                        if np.any(valid_pc):
                            b_rows, b_mass, b_pop, b_lotus = b_rows[valid_pc], b_mass[valid_pc], b_pop[valid_pc], b_lotus[valid_pc]
                            bits_pc = np.unpackbits(fp_pk[valid_pc], axis=1)[:, :nbits].astype(np.float32)
                            sc_fp_pc = bits_pc @ zm
                            if len(sc_fp_pc) > 1024:
                                tm = np.argpartition(-sc_fp_pc, 1023)[:1024]
                                b_rows, b_mass, b_pop, b_lotus, sc_fp_pc = b_rows[tm], b_mass[tm], b_pop[tm], b_lotus[tm], sc_fp_pc[tm]
                            pc_z = _zscore(sc_fp_pc)
                            b_lsyn = np.asarray(pc_lsyn[b_rows], dtype=np.float32) if (pc_lsyn is not None and len(b_rows) > 0 and int(b_rows.max()) < len(pc_lsyn)) else np.zeros(len(b_rows), dtype=np.float32)
                            b_lsyn = np.where(np.isfinite(b_lsyn), np.clip(b_lsyn, 0.0, 12.0), 0.0)
                            sc_pri = pc_z + 0.25 * np.minimum(b_pop, 18.0) + 0.20 * np.log1p(b_lotus.astype(np.float32)) + 0.25 * b_lsyn
                            pure_k = max(2, pc_extra_k // 2)
                            ord_pure = list(np.argsort(-sc_fp_pc)[: (pure_k * 3 + 4)])
                            ord_pri = list(np.argsort(-sc_pri)[: (pc_extra_k * 3 + 6)])
                            added_pc = 0
                            for ord_l, lim_n in ((ord_pure, pure_k), (ord_pri, pc_extra_k)):
                                for oi in ord_l:
                                    if added_pc >= lim_n:
                                        break
                                    ri = int(b_rows[oi])
                                    raw_s = pc_smi[int(pc_off[ri]) : int(pc_off[ri + 1])].tobytes().decode("ascii", errors="ignore").strip()
                                    if not raw_s:
                                        continue
                                    ke_pc = dr6_engine.smi_k14(raw_s)
                                    if not ke_pc or ke_pc in k2smi:
                                        continue
                                    s_val = float(sc_fp_pc[oi])
                                    k2smi[ke_pc] = raw_s
                                    extra_oop_keys.append(ke_pc)
                                    if s_val > fp_kmap.get(ke_pc, -1e9):
                                        fp_kmap[ke_pc] = s_val
                                        fp_ppm[ke_pc] = abs(float(b_mass[oi]) - nm_ref) / nm_ref * 1e6
                                    added_pc += 1
                                    stats["extra_pc105m_added"] += 1
                            if added_pc > 0:
                                stats["pc105m_mols"] += 1
                except Exception:
                    pass
                pc_elapsed_s += time.time() - t_pc0

        # Retriever D (`weak` ONLY!): `47.7M` V66AG `analog_cands.json` + `vt_lists.json` (`0.00s` extra discovery!)
        if is_weak and np.isfinite(nm_ref):
            # D1. Analog biotransformation neighbors (`analog_cands.json`)
            a_rec = an_data.get(mol)
            if an_extra_k > 0 and isinstance(a_rec, dict) and isinstance(a_rec.get("smiles"), dict):
                a_scores = a_rec.get("cands", {}) if isinstance(a_rec.get("cands"), dict) else {}
                a_items = sorted(a_rec["smiles"].items(), key=lambda kv: -float(a_scores.get(kv[0], 0.0)))
                n_an = 0
                for _, raw_s in a_items:
                    if n_an >= an_extra_k:
                        break
                    pp_a, cs_a = _exact_mass_ppm(str(raw_s), nm_ref)
                    if pp_a is None or pp_a > max(ppm, 12.0):
                        continue
                    ke_a = dr6_engine.smi_k14(cs_a)
                    if not ke_a or ke_a in k2smi:
                        continue
                    k2smi[ke_a] = cs_a
                    extra_oop_keys.append(ke_a)
                    fp_ppm[ke_a] = pp_a
                    n_an += 1
                    stats["extra_analog_added"] += 1
            # D2. Virtual Natural Products (`vt_lists.json`)
            v_rec = vt_data.get(mol)
            if vt_extra_k > 0 and isinstance(v_rec, dict) and isinstance(v_rec.get("smiles"), list):
                n_vt = 0
                for raw_s in v_rec["smiles"][:12]:
                    if n_vt >= vt_extra_k:
                        break
                    pp_v, cs_v = _exact_mass_ppm(str(raw_s), nm_ref)
                    if pp_v is None or pp_v > max(ppm, 12.0):
                        continue
                    ke_v = dr6_engine.smi_k14(cs_v)
                    if not ke_v or ke_v in k2smi:
                        continue
                    k2smi[ke_v] = cs_v
                    extra_oop_keys.append(ke_v)
                    fp_ppm[ke_v] = pp_v
                    n_vt += 1
                    stats["extra_vt_added"] += 1

        # Ensure every extra key gets its exact `DreamsFP-D2` score!
        all_extra = extra_keys + extra_oop_keys
        if has_v2pool and zm is not None:
            for ke in all_extra:
                if ke not in fp_kmap:
                    fb = compute_fpnet_bits(k2smi[ke], fp_bits)
                    if fb is not None:
                        fp_kmap[ke] = float(fb.astype(np.float32) @ zm)

        all_keys = chain_keys + all_extra
        # Prioritize: Stage-1 Top-12 + Out-of-771k-Pool rescues + 771k DualRet extras + Stage-1 13..25
        phys_keys = (chain_keys[:12] + extra_oop_keys + extra_keys + chain_keys[12:])[:max_cands_phys]
        for k in phys_keys:
            uniq_smis.add(k2smi[k])

        mol_records.append(dict(
            row_i=i, mol=mol, skip=False, is_weak=is_weak, cands=cands,
            chain_keys=chain_keys, all_keys=all_keys, phys_keys=phys_keys,
            k2smi=k2smi, fp_kmap=fp_kmap, v2_kmap=v2_kmap,
            fp_ppm=fp_ppm, v2_ppm=v2_ppm,
            has_ret=bool(v2_kmap or fp_kmap),
        ))
    ret_s = round(time.time() - t_ret, 2)
    stats["pc105m_s"] = round(pc_elapsed_s, 2)

    # Free 1.5 GB RAM pools immediately before neural physics models!
    del v2_pfp, v2_keys, v2_smis, v2_mass, v2_ord, v2_ms, v2_k2r
    if preload_ram and mv_orig is not None:
        dr6_engine.mv = mv_orig
    gc.collect()

    # 3. Extract `extract_c2ms_v3_graph` ONCE for all unique SMILES across all `U(m)`!
    t_gr = time.time()
    graphs: Dict[str, Any] = {}
    def _ext_one(s: str):
        try:
            return s, extract_c2ms_v3_graph(s, max_atoms=96, max_bonds=112, max_frags=256)
        except Exception:
            return s, None
    with ThreadPoolExecutor(max_workers=4) as ex:
        for s, g in ex.map(_ext_one, sorted(uniq_smis)):
            if g is not None:
                graphs[s] = g
    gr_s = round(time.time() - t_gr, 2)
    print(
        f"[v135 Rescue] DualRet+154M={ret_s}s (pc105m={stats['pc105m_s']}s, +pc={stats['extra_pc105m_added']}, "
        f"+an={stats['extra_analog_added']}, +vt={stats['extra_vt_added']}) | Graphs={len(graphs):,}/{len(uniq_smis):,} in {gr_s}s",
        flush=True,
    )

    # 4. Collect raw test spectra per molecule_id (POS + NEG)
    target_mids = {r["mol"] for r in mol_records if not r.get("skip")}
    sp_by_mid: Dict[str, List[tuple]] = defaultdict(list)
    for r in test_df.itertuples(index=False):
        mid = str(r.molecule_id)
        if mid not in target_mids:
            continue
        mz = np.asarray(r.ms2_mzs, dtype=np.float64)
        it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
        ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
        if not ok.any():
            continue
        prec = float(r.precursor_mz)
        if not np.isfinite(prec) or prec <= 0:
            continue
        ad = str(getattr(r, "adduct", "") or "")
        mode_s = str(getattr(r, "ionization_mode", "") or "").lower()
        pol = -1.0 if ("neg" in mode_s or ad.endswith("-")) else 1.0
        if not ad:
            ad = "[M+H]+" if pol > 0 else "[M-H]-"
        ce_raw = getattr(r, "collision_energy_ev", None)
        ce_arr = np.atleast_1d(np.asarray(ce_raw, dtype=float)) if ce_raw is not None else np.array([])
        ce_arr = ce_arr[np.isfinite(ce_arr) & (ce_arr > 0)]
        ce_v = float(ce_arr[0]) if len(ce_arr) else 30.0
        sp_by_mid[mid].append((mz[ok], it[ok], prec, ad, pol, ce_v))

    # 5. Stage-2a Scorer 1: `C2MS-v6-CCBYNC` across all `phys_keys`!
    t_c2 = time.time()
    c2_by_mid: Dict[str, Dict[str, float]] = {}
    if w_c2 > 0 and Path(c2ms_ckpt_path).is_file() and _session_left_s() > 300.0:
        c2_net = load_c2ms_v3_checkpoint(Path(c2ms_ckpt_path), dev)
        c2_net.eval()
        for rec in mol_records:
            if rec.get("skip"):
                continue
            if _session_left_s() < 240.0 or (time.time() - t0) > time_budget_s * 0.35:
                stats["budget_stopped"] = True
                break
            mid = rec["mol"]
            picked = _select_diverse_spectra(sp_by_mid.get(mid, []), max_per_pol=3)
            vks = [k for k in rec["phys_keys"] if rec["k2smi"][k] in graphs]
            if not picked or len(vks) < 2:
                continue
            per_k = defaultdict(list)
            for mz, it, prec, add, pol, ce_v in picked:
                clean_sp = prepare_clean_f1234_spectrum(mz, it, prec, ce_v, max_peaks=96)
                if not clean_sp or len(clean_sp.get("obs_mz", [])) < 1:
                    continue
                recs_b = [{"graph": graphs[rec["k2smi"][k]], **clean_sp, "adduct": add, "ion_mode": pol, "prec_mz": prec, "ce_ev": ce_v} for k in vks]
                vals = []
                with torch.inference_mode():
                    for s_i in range(0, len(recs_b), 48):
                        bt_cpu = collate_c2ms_v3_records(recs_b[s_i : s_i + 48])
                        bt = {kb: (vb.float() if (dev.type == "mps" and vb.dtype == torch.float64) else vb).to(dev) if isinstance(vb, torch.Tensor) else vb for kb, vb in bt_cpu.items()}
                        log_q, pred_sl = c2_net(bt)
                        if dev.type == "mps":
                            ms = compute_c2ms_v3_metrics(log_q.float().cpu(), pred_sl.float().cpu(), bt_cpu)["combo_score"].float().numpy()
                        else:
                            ms = compute_c2ms_v3_metrics(log_q, pred_sl, bt)["combo_score"].float().cpu().numpy()
                        vals.extend(ms.tolist())
                z = _zscore(np.asarray(vals, dtype=np.float64))
                for k, zv in zip(vks, z):
                    per_k[k].append(float(zv))
            if per_k:
                c2_by_mid[mid] = {k: float(np.mean(vs)) for k, vs in per_k.items()}
        del c2_net
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        stats["c2_scored_mols"] = len(c2_by_mid)
    c2_s = round(time.time() - t_c2, 2)

    # 6. Stage-2a Scorer 2: 4-Arm `IsomerCrossPhys` (`v2 + v4_ccbync`) across all `phys_keys`!
    t_icp = time.time()
    icp_by_mid: Dict[str, Dict[str, float]] = {}
    valid_arms = [(Path(p), float(w)) for p, w in icphys_ckpts_weights if Path(p).is_file() and float(w) > 0]
    if w_icp > 0 and valid_arms and _session_left_s() > 300.0:
        tw = sum(w for _, w in valid_arms)
        valid_arms = [(p, w / max(tw, 1e-8)) for p, w in valid_arms]
        stats["icp_arms"] = len(valid_arms)

        flat_g, flat_m = [], []
        for rec in mol_records:
            if rec.get("skip"):
                continue
            mid = rec["mol"]
            picked = _select_diverse_spectra(sp_by_mid.get(mid, []), max_per_pol=3)
            vks = [k for k in rec["phys_keys"] if rec["k2smi"][k] in graphs]
            if not picked or len(vks) < 2:
                continue
            for mz, it, prec, add, pol, ce_v in picked:
                pm, pr, ps = prep_observed_peaks(mz, it, prec)
                if len(pm) == 0:
                    continue
                ad_ix = FPNET_ADDUCT_IX.get(add, unk)
                flat_g.append([build_cand_spec_item(graphs[rec["k2smi"][k]], pm, pr, ps, prec, ad_ix, ce_v, pol) for k in vks])
                flat_m.append((mid, vks))

        if flat_g:
            acc_by_mid: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
            for arm_p, arm_w in valid_arms:
                if _session_left_s() < 240.0 or (time.time() - t0) > time_budget_s * 0.65:
                    stats["budget_stopped"] = True
                    break
                net = load_crossphys_ckpt(arm_p, dev)
                net.eval()
                per_arm: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
                with torch.inference_mode():
                    for b_i, s_i in enumerate(range(0, len(flat_g), 8)):
                        bt = collate_crossphys_groups(flat_g[s_i : s_i + 8], dev)
                        _, st_v = net(bt)
                        arr = st_v.float().cpu().numpy()
                        for j, (mid, vks) in enumerate(flat_m[s_i : s_i + 8]):
                            zn = _zscore(arr[j, : len(vks)])
                            for k, val in zip(vks, zn):
                                per_arm[mid][k].append(float(val))
                        if dev.type == "cuda" and (b_i + 1) % 40 == 0:
                            torch.cuda.empty_cache()
                for mid, km in per_arm.items():
                    for k, vs in km.items():
                        acc_by_mid[mid][k] += arm_w * float(np.mean(vs))
                del net
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            icp_by_mid = {mid: dict(km) for mid, km in acc_by_mid.items()}
            stats["icp_scored_mols"] = len(icp_by_mid)
    icp_s = round(time.time() - t_icp, 2)
    del graphs
    gc.collect()
    print(f"[v135 Rescue] C2MS-v6={stats['c2_scored_mols']} ({c2_s}s) | ICPhys({stats['icp_arms']} arms)={stats['icp_scored_mols']} ({icp_s}s)", flush=True)

    # Helper to compute Stage-2a score dict per molecule
    def _stage2a_scores(rec: dict) -> Dict[str, float]:
        mol = rec["mol"]
        is_weak = rec["is_weak"]
        chain_keys = rec["chain_keys"]
        all_keys = rec["all_keys"]
        r1_lock = (not is_weak) or r1_lock_weak or (mol in lib_r1_shield)
        r1_bon = r1_bonus_weak if (is_weak and not r1_lock) else 0.0
        sc: Dict[str, float] = {k: 0.0 for k in all_keys}
        for r_i, k in enumerate(chain_keys, start=1):
            sc[k] = 1.0 / (k_chain + r_i) + (r1_bon if r_i == 1 else 0.0)

        def _add_rrf(kmap: Dict[str, float], w: float, ppm_map: Optional[Dict[str, float]] = None, is_v2: bool = False) -> None:
            if w <= 0 or not kmap:
                return
            pres = [k for k in all_keys if k in kmap]
            if len(pres) < 2:
                return
            if ppm_lam > 0 and ppm_map is not None:
                vals = np.array([kmap[k] for k in pres], dtype=np.float64)
                z = _zscore(vals) + ppm_lam * np.array([max(0.0, 1.0 - ppm_map.get(k, ppm) / ppm) for k in pres])
                ord_p = [pres[j] for j in np.argsort(-z)]
            else:
                ord_p = sorted(pres, key=lambda k: -kmap[k])
            for r_i, k in enumerate(ord_p, start=1):
                sc[k] += w / (k_ret + r_i)
            if is_v2:
                for r_i, k in enumerate(chain_keys, start=1):
                    if k not in kmap:
                        sc[k] += w / (k_ret + r_i)

        _add_rrf(rec["fp_kmap"], w_fp, ppm_map=rec["fp_ppm"])
        _add_rrf(rec["v2_kmap"], w_v2, ppm_map=rec["v2_ppm"], is_v2=True)
        _add_rrf(c2_by_mid.get(mol, {}), w_c2)
        _add_rrf(icp_by_mid.get(mol, {}), w_icp)
        return sc

    # 7. Stage-2b Forward-Physics Funnel on `weak`: Dual-T4 Parallel `ICEBERG-v3 || GLACIER-v5` on Top-`k_fun`!
    t_fun = time.time()
    gl_by_mid: Dict[str, Dict[str, float]] = {}
    ice_by_mid: Dict[str, Dict[str, float]] = {}
    stage2a_cache: Dict[str, Dict[str, float]] = {}
    funnel_cands_by_mid: Dict[str, List[str]] = {}
    funnel_k_by_mid: Dict[str, List[str]] = {}

    for rec in mol_records:
        if rec.get("skip"):
            continue
        mid = rec["mol"]
        sc2a = _stage2a_scores(rec)
        stage2a_cache[mid] = sc2a
        if rec["is_weak"] and (w_gl > 0 or w_ice > 0):
            top_k = [k for k, _ in sorted(sc2a.items(), key=lambda kv: -kv[1])[:k_fun]]
            if rec["chain_keys"] and rec["chain_keys"][0] not in top_k:
                top_k.append(rec["chain_keys"][0])
            if len(top_k) >= 2:
                funnel_k_by_mid[mid] = top_k
                funnel_cands_by_mid[mid] = [rec["k2smi"][k] for k in top_k]

    rem_fun = _session_left_s()
    can_gl = w_gl > 0 and gl_fuse is not None and gl_pkg_dir and Path(gl_pkg_dir).is_dir()
    can_ice = w_ice > 0 and ice_fuse is not None and ice_pkg_dir and Path(ice_pkg_dir).is_dir()
    if funnel_cands_by_mid and (can_gl or can_ice) and rem_fun > 360.0:
        bgt_fun = min(1800.0, max(120.0, (rem_fun - 300.0) * 0.75))
        s_dir = site_dir or str(Path(work_root) / "ice_site")
        _mark_p = os.path.join(s_dir, ".ice_site_ok")
        _w_list = sorted(
            [p.name for p in (Path(ice_pkg_dir) / "wheels").glob("*.whl.ice")]
            + [p.name for p in (Path(ice_pkg_dir) / "wheels").glob("*.whl")]
        ) if (ice_pkg_dir and (Path(ice_pkg_dir) / "wheels").is_dir()) else []
        site_ready = os.path.isfile(_mark_p) and (not _w_list or open(_mark_p).read() == "\n".join(_w_list))
        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        items_ice = ice_fuse.build_ice_input(test_df, funnel_cands_by_mid, covered_only=True) if ice_fuse is not None else []
        if can_gl and gl_h1n1_fn is not None and ice_fuse is not None:
            items_all = ice_fuse.build_ice_input(test_df, funnel_cands_by_mid, covered_only=False)
            items_gl, gl_h1n1_st = gl_h1n1_fn(items_ice, items_all)
        else:
            items_gl = items_ice
            gl_h1n1_st = {}
        dev_ice = "cuda:0" if n_gpus >= 1 else "cpu"
        dev_gl = "cuda:1" if (n_gpus >= 2 and site_ready and can_ice) else dev_ice
        xargs_t = tuple(fw_extra_args) if fw_extra_args else ()
        stats["dev_ice"] = dev_ice
        stats["dev_gl"] = dev_gl
        stats["gl_h1n1_weak"] = gl_h1n1_st

        def _run_ice_fun():
            if not (can_ice and items_ice):
                return {}
            return ice_fuse.run_ice(
                ice_pkg_dir, items_ice, workdir=str(Path(work_root) / "ice_work_v135_weak"),
                device=dev_ice, budget_s=bgt_fun, site=s_dir, extra_args=xargs_t,
            )

        def _run_gl_fun():
            if not (can_gl and items_gl):
                return {}
            wh_dir = os.path.join(ice_pkg_dir, "wheels") if ice_pkg_dir else None
            return gl_fuse.run_gl(
                gl_pkg_dir, items_gl, workdir=str(Path(work_root) / "gl_work_v135_weak"),
                device=dev_gl, budget_s=bgt_fun, site=s_dir, wheels=wh_dir, extra_args=xargs_t,
            )

        if can_ice and can_gl and n_gpus >= 2 and site_ready:
            with ThreadPoolExecutor(max_workers=2) as ex_fw:
                f_i = ex_fw.submit(_run_ice_fun)
                f_g = ex_fw.submit(_run_gl_fun)
                raw_ice = f_i.result()
                raw_gl = f_g.result()
        else:
            raw_ice = _run_ice_fun()
            raw_gl = _run_gl_fun()

        for rec in mol_records:
            mid = rec["mol"]
            if mid not in funnel_k_by_mid:
                continue
            id_m = raw_ice.get(mid, {}) if isinstance(raw_ice, dict) else {}
            gd_m = raw_gl.get(mid, {}) if isinstance(raw_gl, dict) else {}
            ikm, gkm = {}, {}
            for k in funnel_k_by_mid[mid]:
                s = rec["k2smi"][k]
                vi = id_m.get(s)
                if vi is not None and np.isfinite(float(vi)):
                    ikm[k] = float(vi)
                vg = gd_m.get(s)
                if vg is not None and np.isfinite(float(vg)):
                    gkm[k] = float(vg)
            if len(ikm) >= 2:
                ice_by_mid[mid] = ikm
            if len(gkm) >= 2:
                gl_by_mid[mid] = gkm
        stats["gl_weak_scored"] = len(gl_by_mid)
        stats["ice_weak_scored"] = len(ice_by_mid)
    fun_s = round(time.time() - t_fun, 2)
    print(f"[v135 Funnel] Weak Stage-2b GL-v5={stats['gl_weak_scored']} ICE-v3={stats['ice_weak_scored']} (target={len(funnel_cands_by_mid)}) in {fun_s}s", flush=True)

    # 8. Final STRAT-Aware Fusion + Strict Zero-Duplicate Guarantee (`dup_smi=0, dup_k14=0`)!
    new_df = sub_df.copy()
    for rec in mol_records:
        if rec.get("skip"):
            continue
        i = rec["row_i"]
        mol = rec["mol"]
        is_weak = rec["is_weak"]
        chain_keys = rec["chain_keys"]
        k2smi = rec["k2smi"]
        if not (rec["fp_kmap"] or rec["v2_kmap"] or c2_by_mid.get(mol) or icp_by_mid.get(mol)):
            continue
        stats["scored_rows"] += 1

        sc = dict(stage2a_cache[mol])
        for fw_map, fw_w in ((gl_by_mid.get(mol, {}), w_gl), (ice_by_mid.get(mol, {}), w_ice)):
            if fw_w > 0 and len(fw_map) >= 2:
                ord_f = sorted(fw_map.keys(), key=lambda k: -fw_map[k])
                for r_i, k in enumerate(ord_f, start=1):
                    sc[k] = sc.get(k, 0.0) + fw_w / (k_ret + r_i)

        r1_lock = (not is_weak) or r1_lock_weak or (mol in lib_r1_shield)
        ranked_keys = [k for k, _ in sorted(sc.items(), key=lambda kv: -kv[1])]
        if r1_lock and chain_keys:
            r1_k = chain_keys[0]
            ordered_keys = [r1_k] + [k for k in ranked_keys if k != r1_k]
            stats["r1_locked"] += 1
        else:
            ordered_keys = ranked_keys

        out_smis: List[str] = []
        seen_s: Set[str] = set()
        seen_k: Set[str] = set()
        for k in ordered_keys:
            s = k2smi[k]
            if s in seen_s:
                continue
            k_rd = dr6_engine.smi_k14(s)
            if k_rd and k_rd in seen_k:
                continue
            seen_s.add(s)
            if k_rd:
                seen_k.add(k_rd)
            out_smis.append(s)
            if len(out_smis) >= 25:
                break

        if is_weak and out_smis and out_smis[0] != rec["cands"][0]:
            stats["r1_changed_weak"] += 1
        if out_smis != rec["cands"]:
            stats["rows_changed"] += 1
        new_df.at[i, "smiles"] = ";".join(out_smis)

    stats["ret_s"] = ret_s
    stats["graphs_s"] = gr_s
    stats["c2_s"] = c2_s
    stats["icp_s"] = icp_s
    stats["funnel_s"] = fun_s
    stats["seconds"] = round(time.time() - t0, 2)
    return new_df, stats
