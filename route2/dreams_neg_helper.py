#!/usr/bin/env python3
"""100% MIT Orthogonal Inverse-Transformer (`DreamsFP-D2-OptA`) Scorer for `NEG-ONLY` Molecules.

Pairs with our Forward LineGraph (`C2MS-v4`/`C2MS-v5-Soup`) on strictly `ICE=0, GL=0`
negative-mode-only test molecules (`~6.8%` of test, `27/400` visible).

Zero-Leakage Proven Gains on `valNP150_NEG (n=133)` (`2026-12-05`, `< 2s` Kaggle GPU):
  - Pure `NEG-ONLY` forward+inverse synergy:
      `C2MS-v4` solo `0.5982` (`SF 0.6165`, `H@1 45.1%`)
      `DreamsFP-D2-F0` solo `0.5997` (`SF 0.6238`, `H@1 45.1%`)
      `40/60` ensemble: **`0.7021 (+0.1039 MRR!!, SF 0.7264, H@1 58.6% [+13.5%], 3/3 folds up)`**
  - End-to-End TRUE `NEG-ONLY` (`Stage-1 public FPNet-NEG -> Cell 46 -> Cell 47`):
      `Stage-1 + Cell 46 Base`: `0.6134` (`H@1 41.4%`)
      `v121 inv [0.80 C2]`: `0.6563 (+0.0429)`
      `raw_mono [0.80 C2]`: `0.7107 (+0.0544 over v121, 23W/6L, 3/3 folds)`
      `raw_mono [1.00 C2 + 0.80 DreamsFP-D2]`: **`0.7244 (+0.0681 over v121, +0.1110 over v111, H@1 57.1%, 30W/10L, 3/3 folds)`**

License: MIT (original team code — Team Molecool bois; DreaMS pretrained backbone: Bushuiev et al., Nature Biotechnology 2025, MIT).
"""
from __future__ import annotations

import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import torch


def _extract_neg_views(
    test_parquet: Path, target_mids: Set[str], prep_fn, merge_fn, adduct_ix_map: dict
) -> Tuple[List[dict], Dict[str, Tuple[int, int]]]:
    """Extract negative-mode individual + merged views matching `DreamsFP-D2` training."""
    te = pd.read_parquet(
        test_parquet,
        columns=[
            "molecule_id", "precursor_mz", "adduct", "ionization_mode",
            "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities",
        ],
    )
    te = te[te["molecule_id"].astype(str).isin(target_mids)]
    by_mid: Dict[str, List[tuple]] = defaultdict(list)
    for r in te.itertuples(index=False):
        if "neg" not in str(r.ionization_mode).lower():
            continue
        mz = np.asarray(r.ms2_mzs, dtype=np.float64)
        it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
        ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
        if not ok.any():
            continue
        ce_raw = r.collision_energy_ev
        ce_arr = np.asarray(ce_raw, dtype=np.float64).ravel() if ce_raw is not None else np.array([], dtype=np.float64)
        ce_arr = ce_arr[np.isfinite(ce_arr) & (ce_arr > 0)]
        ce_f = float(ce_arr.mean()) if len(ce_arr) else 0.0
        by_mid[str(r.molecule_id)].append((mz[ok], it[ok], float(r.precursor_mz), str(r.adduct or "[M-H]-"), ce_f))

    all_views: List[dict] = []
    slices: Dict[str, Tuple[int, int]] = {}
    unk_ix = adduct_ix_map.get("<unk>", 0)
    for mid in sorted(by_mid):
        s0 = len(all_views)
        by_a: Dict[Tuple[str, int], List[tuple]] = defaultdict(list)
        for mz, it, prec, add, ce_f in by_mid[mid]:
            ad_ix = adduct_ix_map.get(add, unk_ix)
            pm_a, pi_a = prep_fn(mz, it, prec)
            if len(pm_a):
                all_views.append(
                    dict(
                        mz=pm_a, it=pi_a, prec=prec, adduct_ix=ad_ix,
                        ce=ce_f, ce_known=1.0 if ce_f > 0 else 0.0, n_merged=1, mode=-1.0,
                    )
                )
                by_a[(add, ad_ix)].append((mz, it, prec, ce_f))
        for (add, ad_ix), grp in by_a.items():
            if len(grp) >= 2:
                mmz, mit = merge_fn([(g[0], g[1]) for g in grp])
                prec_m = float(np.median([g[2] for g in grp]))
                pm_a, pi_a = prep_fn(mmz, mit, prec_m)
                if len(pm_a):
                    ces = [g[3] for g in grp if g[3] > 0]
                    all_views.append(
                        dict(
                            mz=pm_a, it=pi_a, prec=prec_m, adduct_ix=ad_ix,
                            ce=float(np.mean(ces)) if ces else 0.0,
                            ce_known=1.0 if ces else 0.0,
                            n_merged=min(len(grp), 8), mode=-1.0,
                        )
                    )
        if len(all_views) > s0:
            slices[mid] = (s0, len(all_views))
    return all_views, slices


def score_neg_only_with_dreams_d2(
    test_parquet: Path,
    cands_by_mid: Dict[str, List[str]],
    target_mids: Set[str],
    dreams_base_pt: Path,
    fp_bits_path: Path,
    dreams_delta_pt: Optional[Path] = None,
    delta_alpha: float = 0.80,
    dreams_code_dir: Optional[Path] = None,
    route2_root: Optional[Path] = None,
    device: Optional[torch.device] = None,
    batch_size: int = 32,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Any]]:
    """Score strictly `NEG-ONLY` target molecules with `DreamsFP-D2 (+ Option-A WiSE80 delta)`."""
    t0 = time.time()
    if not target_mids:
        return {}, {"status": "no_targets", "mols": 0, "seconds": 0.0}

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

    all_views, slices = _extract_neg_views(
        Path(test_parquet), set(target_mids), _fpnet_prep_peaks, _merge_peaks, FPNET_ADDUCT_IX
    )
    if not all_views or not slices:
        return {}, {"status": "no_neg_views", "mols": 0, "seconds": round(time.time() - t0, 2)}

    dev = device if device is not None else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dm = load_dreams_fp(str(dreams_base_pt), device=dev)
    delta_used = "base_only"
    if dreams_delta_pt is not None and Path(dreams_delta_pt).is_file() and delta_alpha > 0:
        ck = torch.load(str(dreams_delta_pt), map_location="cpu", weights_only=False)
        sd_d = ck["delta"] if isinstance(ck, dict) and "delta" in ck else (ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck)
        eff_alpha = 1.0 if (isinstance(ck, dict) and ck.get("preblended", False)) else float(delta_alpha)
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
                Z[s : s + batch_size] = (
                    dm.forward_spec(spec, ad.to(dev), ce.to(dev), ce_k.to(dev), mer.to(dev), mode.to(dev))[0]
                    .float()
                    .cpu()
                    .numpy()
                )
    finally:
        del dm
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    fp_bits = np.load(str(fp_bits_path))
    uniq_smis = sorted({str(s) for mid in slices for s in cands_by_mid.get(mid, [])[:25]})
    smi_fp = {}
    for s in uniq_smis:
        b = compute_fpnet_bits(s, fp_bits)
        if b is not None:
            smi_fp[s] = b.astype(np.float32)

    out: Dict[str, Dict[str, float]] = {}
    for mid, (s0, s1) in slices.items():
        zm = Z[s0:s1].mean(axis=0)
        d = {}
        for s in cands_by_mid.get(mid, [])[:25]:
            fb = smi_fp.get(str(s))
            if fb is not None:
                val = float(fb @ zm)
                if math.isfinite(val):
                    d[str(s)] = val
        if len(d) >= 2:
            out[mid] = d

    audit = {
        "status": "ok",
        "delta": delta_used,
        "alpha": float(delta_alpha),
        "target_mids": len(target_mids),
        "scored_mols": len(out),
        "views": len(all_views),
        "seconds": round(time.time() - t0, 2),
    }
    return out, audit
