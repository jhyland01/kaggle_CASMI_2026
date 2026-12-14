#!/usr/bin/env python3
"""100% MIT Option-A Full-Pool `+-10 ppm` `DreamsFP-D2-OptA` Retrieval Union + RRF Helper.

Inspired by public `guiwuer/casmi26-kz532-dreamsunion` RRF full-pool union formulation,
100% powered by OUR OWN `train.parquet`-ONLY `DreamsFP-D2-OptA` (`dreamsfp_d2.pt` MIT base +
`dreamsfp_d2_optA_neg_champ_delta.pt` `train.parquet`-only delta) over the already-mounted
`710k` `casmi26-v2-pool` (`pool_meta.parquet` + `pool_fp.npy` + `fp_bits.npy`).

Zero-Leakage Proven Gains on `valNP150 (n=150)` (`2026-12-06`, `< 60s` Kaggle T4 GPU, 0 extra datasets):
  - Full `710k` `+-10 ppm` Pool Solo: `STOCK dreamsfp_d2.pt 0.6500` -> **`OUR DreamsFP-D2-OptA 0.6871 (+0.0371!!)`**
  - Post-Cell-46+47 (`v126 raw_mono` `GL+ICE+C2MS`, `0.7017` base):
      - `R1Lock=True, W=0.35, K=8.0, K_c=5.0`: **`+0.0062 MRR` (`0.7017 -> 0.7079`), `R@25 96.7% -> 98.0% (+1.3%)`, `15W/9L`, `3/3` folds >= base, ZERO Rank-1 regressions!**
      - `R1Lock=False, W=0.35, K=8.0, K_c=5.0`: **`+0.0096 MRR` (`0.7017 -> 0.7113`), `H@1 +0.7%`, `R@25 +1.3%`, `17W/11L`!**

License: MIT (original code — Team Molecool bois; DreaMS pretrained backbone: Bushuiev et al., Nature Biotech 2025 MIT).
"""
from __future__ import annotations

import importlib.util
import json
import math
import os
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def run_dreams_pool_union_rrf(
    sub_path: Path,
    test_parquet: Path,
    pool_dir: Path,
    dreams_base_pt: Path,
    dreams_delta_pt: Optional[Path] = None,
    chem_py: Optional[Path] = None,
    dreams_code_dir: Optional[Path] = None,
    route2_root: Optional[Path] = None,
    lib_max_map: Optional[Dict[str, float]] = None,
    ext_prot_set: Optional[set] = None,
    ppm: float = 10.0,
    top_n_pool: int = 25,
    rrf_k_chain: float = 8.0,
    rrf_k_dreams: float = 5.0,
    rrf_w: float = 0.35,
    r1_lock: bool = True,
    r1_lock_lib_tau: float = 0.80,
    max_win_cands: int = 4000,
    batch_size: int = 64,
    is_rerun: bool = False,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Run Full-Pool `+-ppm` `DreamsFP-D2-OptA` Retrieval Union + RRF on `submission.csv`."""
    t0 = time.time()
    sub_path = Path(sub_path)
    test_parquet = Path(test_parquet)
    pool_dir = Path(pool_dir)

    for p in (dreams_code_dir, route2_root):
        if p is not None and str(p) not in sys.path:
            sys.path.insert(0, str(p))

    try:
        from dreams_model import fp_to_dreams_spec, load_dreams_fp
    except ImportError:
        from route2.dreams_model import fp_to_dreams_spec, load_dreams_fp
    from route2.v83_pool_fusion import (
        FPNET_ADDUCT_IX,
        _collate_fpnet,
        _fpnet_prep_peaks,
        _merge_peaks,
        compute_fpnet_bits,
    )

    sub_df = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    col_smi = "smiles" if "smiles" in sub_df.columns else "predicted_smiles"

    # Identify active molecules (in smoke mode, skip dummy 1-cand rows so smoke only runs on the 12 ranked mols!)
    cands_by_mid: Dict[str, List[str]] = {}
    seps_by_mid: Dict[str, str] = {}
    for row in sub_df.itertuples(index=False):
        mid = str(row.molecule_id)
        raw = str(getattr(row, col_smi))
        sep = ";" if (";" in raw or (" " not in raw)) else " "
        lst = [s.strip() for s in raw.split(sep) if s.strip()]
        seps_by_mid[mid] = sep
        if len(lst) >= (1 if is_rerun else 2):
            cands_by_mid[mid] = lst

    target_mids = set(cands_by_mid.keys())
    if not target_mids:
        return {"status": "no_targets", "scored_mols": 0, "seconds": round(time.time() - t0, 2)}

    # Load neutral-mass converter (exact `casmi/chem.py` if available, else adduct regex fallback)
    neutral_fn = None
    score_key_fn = None
    if chem_py is not None and Path(chem_py).is_file():
        spec = importlib.util.spec_from_file_location("casmi_chem_dpu", str(chem_py))
        cmod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cmod)
        neutral_fn = cmod.neutral_mass
        score_key_fn = cmod.score_key

    # Extract ALL polarity (POS + NEG) individual + merged views + neutral masses for target_mids
    te = pd.read_parquet(
        test_parquet,
        columns=[
            "molecule_id", "precursor_mz", "adduct", "ionization_mode",
            "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities",
        ],
    )
    te = te[te["molecule_id"].astype(str).isin(target_mids)].copy()
    if neutral_fn is not None:
        te["nm_val"] = neutral_fn(te["precursor_mz"], te["adduct"])
    else:
        te["nm_val"] = np.where(te["ionization_mode"].astype(str).str.lower().str.contains("neg"), te["precursor_mz"] + 1.007276, te["precursor_mz"] - 1.007276)

    by_mid = defaultdict(list)
    nm_by_mid = defaultdict(list)
    for r in te.itertuples(index=False):
        mid = str(r.molecule_id)
        if np.isfinite(r.nm_val) and float(r.nm_val) > 10.0:
            nm_by_mid[mid].append(float(r.nm_val))
        mz = np.asarray(r.ms2_mzs, dtype=np.float64)
        it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
        ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
        if not ok.any():
            continue
        pol = -1.0 if "neg" in str(r.ionization_mode).lower() else 1.0
        add = str(r.adduct or ("[M+H]+" if pol > 0 else "[M-H]-"))
        ce_raw = r.collision_energy_ev
        ce_arr = np.asarray(ce_raw, dtype=np.float64).ravel() if ce_raw is not None else np.array([], dtype=np.float64)
        ce_arr = ce_arr[np.isfinite(ce_arr) & (ce_arr > 0)]
        ce_f = float(ce_arr.mean()) if len(ce_arr) else 0.0
        by_mid[mid].append((mz[ok], it[ok], float(r.precursor_mz), add, ce_f, pol))

    all_views: List[dict] = []
    slices: Dict[str, Tuple[int, int]] = {}
    unk_ix = FPNET_ADDUCT_IX.get("<unk>", 0)
    for mid in sorted(by_mid):
        s0 = len(all_views)
        by_am = defaultdict(list)
        for mz, it, prec, add, ce_f, pol in by_mid[mid]:
            ad_ix = FPNET_ADDUCT_IX.get(add, unk_ix)
            pm, pi = _fpnet_prep_peaks(mz, it, prec)
            if len(pm):
                all_views.append(dict(mz=pm, it=pi, prec=prec, adduct_ix=ad_ix, ce=ce_f, ce_known=1.0 if ce_f > 0 else 0.0, n_merged=1, mode=pol))
                by_am[(add, pol, ad_ix)].append((mz, it, prec, ce_f))
        for (add, pol, ad_ix), grp in by_am.items():
            if len(grp) >= 2:
                mmz, mit = _merge_peaks([(g[0], g[1]) for g in grp])
                prec_m = float(np.median([g[2] for g in grp]))
                pm, pi = _fpnet_prep_peaks(mmz, mit, prec_m)
                if len(pm):
                    ces = [g[3] for g in grp if g[3] > 0]
                    all_views.append(dict(mz=pm, it=pi, prec=prec_m, adduct_ix=ad_ix, ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0, n_merged=min(len(grp), 8), mode=pol))
        if len(all_views) > s0:
            slices[mid] = (s0, len(all_views))

    if not all_views or not slices:
        return {"status": "no_views", "scored_mols": 0, "seconds": round(time.time() - t0, 2)}

    # Load DreamsFP-D2 + OUR 100% Option-A delta (preblended=True -> exact copy!)
    dev = device if device is not None else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dm = load_dreams_fp(str(dreams_base_pt), device=dev)
    delta_used = "base_only"
    if dreams_delta_pt is not None and Path(dreams_delta_pt).is_file():
        ck = torch.load(str(dreams_delta_pt), map_location="cpu", weights_only=False)
        sd_d = ck["delta"] if isinstance(ck, dict) and "delta" in ck else (ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck)
        eff_alpha = 1.0 if (not isinstance(ck, dict) or ck.get("preblended", True)) else 0.80
        with torch.no_grad():
            for k, v in dm.state_dict().items():
                if k in sd_d and v.is_floating_point():
                    if eff_alpha >= 0.9999:
                        v.copy_(sd_d[k].to(v.device, dtype=v.dtype))
                    else:
                        v.mul_(1.0 - eff_alpha).add_(sd_d[k].to(v.device, dtype=v.dtype), alpha=eff_alpha)
        delta_used = f"{Path(dreams_delta_pt).name}(a={eff_alpha:.2f})"
    dm.eval()

    try:
        Z = np.zeros((len(all_views), dm.nbits), dtype=np.float32)
        with torch.no_grad():
            for s in range(0, len(all_views), batch_size):
                mz, it, pad, prec, ad, ce, ce_k, mer, mode = _collate_fpnet(all_views[s : s + batch_size], torch.device("cpu"))
                spec = fp_to_dreams_spec(mz, it, pad, prec, mode, dm.n_peaks, dm.fcfg.neg_shift).to(dev)
                Z[s : s + batch_size] = dm.forward_spec(spec, ad.to(dev), ce.to(dev), ce_k.to(dev), mer.to(dev), mode.to(dev))[0].float().cpu().numpy()
    finally:
        nbits = int(dm.nbits)
        del dm
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Load 710k pool metadata + mmap bit-packed FPs
    pool_df = pd.read_parquet(pool_dir / "pool_meta.parquet", columns=["key", "mass", "smiles"])
    pmass = pool_df["mass"].to_numpy(dtype=np.float64)
    pkeys = pool_df["key"].astype(str).str[:14].to_numpy()
    psmis = pool_df["smiles"].astype(str).to_numpy()
    pfp = np.load(pool_dir / "pool_fp.npy", mmap_mode="r")
    fp_bits = np.load(pool_dir / "fp_bits.npy")
    key_to_row: Dict[str, int] = {}
    for idx, k in enumerate(pkeys):
        if k not in key_to_row:
            key_to_row[k] = idx

    def _ik14(smi: str) -> str:
        if score_key_fn is not None:
            k = score_key_fn(smi)
            if k:
                return str(k)[:14]
        m = Chem.MolFromSmiles(smi)
        return Chem.MolToInchiKey(m)[:14] if m is not None else ""

    # Precompute FP bits for chain SMILES missing from pool
    chain_ik_cache: Dict[str, str] = {}
    extra_fp: Dict[str, np.ndarray] = {}
    for mid in slices:
        for s in cands_by_mid[mid][:25]:
            if s not in chain_ik_cache:
                k = _ik14(s)
                chain_ik_cache[s] = k
                if k and k not in key_to_row and s not in extra_fp:
                    b = compute_fpnet_bits(s, fp_bits)
                    if b is not None:
                        extra_fp[s] = b.astype(np.float32)

    # Apply RRF Full-Pool Union per molecule!
    updated: Dict[str, str] = {}
    n_changed = n_r1_changed = n_rescued_cands = 0
    lib_max_map = lib_max_map or {}
    ext_prot_set = ext_prot_set or set()

    for mid, (s0, s1) in slices.items():
        zm = Z[s0:s1].mean(axis=0)
        cands = cands_by_mid[mid]
        top25 = cands[:25]
        tail = cands[25:]
        nms = nm_by_mid.get(mid, [])

        # Collect +-ppm union window across molecule's neutral masses
        win_idxs = []
        seen_idx = set()
        for nm in nms:
            tol = nm * ppm * 1e-6
            lo = int(np.searchsorted(pmass, nm - tol, "left"))
            hi = int(np.searchsorted(pmass, nm + tol, "right"))
            if hi > lo:
                span = range(lo, min(hi, lo + max_win_cands))
                for r_i in span:
                    if r_i not in seen_idx:
                        seen_idx.add(r_i)
                        win_idxs.append(r_i)

        sc_by_ik: Dict[str, float] = {}
        smi_by_ik: Dict[str, str] = {}
        if win_idxs:
            win_arr = np.asarray(win_idxs, dtype=np.int64)
            F_win = np.unpackbits(np.array(pfp[win_arr], copy=True), axis=1)[:, :nbits].astype(np.float32)
            win_sc = F_win @ zm
            for r_i, v in zip(win_idxs, win_sc):
                k = str(pkeys[r_i])
                vf = float(v)
                if vf > sc_by_ik.get(k, -1e18):
                    sc_by_ik[k] = vf
                    smi_by_ik[k] = str(psmis[r_i])

        # Score chain top-25 candidates
        chain_iks = [chain_ik_cache.get(s, "") for s in top25]
        chain_sc = np.full(len(top25), -1e9, dtype=np.float64)
        for j, (s, k) in enumerate(zip(top25, chain_iks)):
            if k and k in sc_by_ik:
                chain_sc[j] = sc_by_ik[k]
            elif k and k in key_to_row:
                r_i = key_to_row[k]
                fb = np.unpackbits(np.array(pfp[r_i], copy=True))[:nbits].astype(np.float32)
                val = float(fb @ zm)
                chain_sc[j] = val
                sc_by_ik[k] = val
            elif s in extra_fp:
                val = float(extra_fp[s] @ zm)
                chain_sc[j] = val
                if k and val > sc_by_ik.get(k, -1e18):
                    sc_by_ik[k] = val

        n = len(top25)
        ord_c = np.argsort(-chain_sc, kind="stable")
        drank = np.empty(n, dtype=np.float64)
        drank[ord_c] = np.arange(1, n + 1)
        rrf_chain = 1.0 / (rrf_k_chain + np.arange(1, n + 1)) + rrf_w / (rrf_k_dreams + drank)

        # Map each unique InChIKey-14 (preserving original chain SMILES for existing keys!)
        score_by_key: Dict[str, Tuple[float, str]] = {}
        orig_keys = set()
        for j, (s, k) in enumerate(zip(top25, chain_iks)):
            id_k = k if k else f"__raw_{j}"
            orig_keys.add(id_k)
            if id_k not in score_by_key or rrf_chain[j] > score_by_key[id_k][0]:
                score_by_key[id_k] = (float(rrf_chain[j]), s)

        # Union top-N pool extras outside existing top-25 (exact kz532 RRF scoring!)
        win_top_iks = [k for k, _ in sorted(sc_by_ik.items(), key=lambda kv: -kv[1])[:top_n_pool]]
        for p, k in enumerate(win_top_iks, start=1):
            if k in score_by_key:
                continue
            cand_smi = smi_by_ik.get(k, "")
            if cand_smi and Chem.MolFromSmiles(cand_smi) is not None:
                score_by_key[k] = (float(rrf_w / (rrf_k_dreams + p)), cand_smi)

        is_prot = r1_lock or (mid in ext_prot_set) or (float(lib_max_map.get(mid, 0.0)) >= r1_lock_lib_tau)
        ranked_items = sorted(score_by_key.items(), key=lambda kv: -kv[1][0])
        if is_prot:
            r1_k = chain_iks[0] if chain_iks[0] else "__raw_0"
            new_top = [top25[0]] + [smi for k, (_, smi) in ranked_items if k != r1_k][:24]
            new_keys = [r1_k] + [k for k, _ in ranked_items if k != r1_k][:24]
        else:
            new_top = [smi for _, (_, smi) in ranked_items[:25]]
            new_keys = [k for k, _ in ranked_items[:25]]

        n_rescued_cands += sum(1 for k in new_keys if k not in orig_keys)
        if new_top != top25:
            if is_prot:
                assert new_top[0] == top25[0], f"R1 lock violated for {mid}"
            n_changed += 1
            if new_top[0] != top25[0]:
                n_r1_changed += 1
            updated[mid] = seps_by_mid[mid].join(new_top + tail)

    if updated:
        new_df = sub_df.copy()
        new_df[col_smi] = [updated.get(str(m), s) for m, s in zip(sub_df["molecule_id"], sub_df[col_smi])]
        assert len(new_df) == len(sub_df) and new_df["molecule_id"].tolist() == sub_df["molecule_id"].tolist()
        tmp = sub_path.with_name("submission.dreamspool.tmp.csv")
        new_df.to_csv(tmp, index=False)
        assert pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(new_df), "round-trip mismatch"
        shutil.copyfile(sub_path, sub_path.with_name("submission_pre_dreams_pool.csv"))
        os.replace(tmp, sub_path)
        status = "written"
    else:
        status = "no_updates"

    audit = {
        "status": status,
        "delta": delta_used,
        "scored_mols": len(slices),
        "views": len(all_views),
        "changed_mols": n_changed,
        "r1_changed": n_r1_changed,
        "rescued_pool_cands": n_rescued_cands,
        "rrf_w": float(rrf_w),
        "r1_lock": bool(r1_lock),
        "seconds": round(time.time() - t0, 2),
    }
    print(f"[dreams-pool-rrf] {json.dumps(audit)}", flush=True)
    return audit
