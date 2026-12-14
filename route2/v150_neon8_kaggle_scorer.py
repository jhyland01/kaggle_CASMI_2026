#!/usr/bin/env python3
"""MIT-Licensed `v150` Production Read-Only Scorer for `cosmorin/casmi26-neon-3neural-scorers` (`CC0-1.0`).

Runs ALL 8 strictly `train.parquet`-trained, zero-prior-bias orthogonal architectures from
`cosmorin/casmi26-neon-3neural-scorers` ONCE per submission (reusing shared FP + 2D Graph +
spectra featurization, `~2-6 min` total on Kaggle T4!) and returns clean per-candidate
dictionaries `{mid: {smi: score}}` for:
  - All 8 individual architectures:
      1. `em_fpformer`       (`em_fpformer_v1.pt`, 42.0M Exact-Mass SwiGLU Transformer)
      2. `specconv`          (`specconv_fp_v1.pt`, 43.2M 1D Dilated ResNet MS2+NL Grid)
      3. `cross_attn`        (`cross_attn_v3.pt`, 8.2M Stage-2 Same-Formula + ~33% NEG Cross-Attn)
      4. `isoset_crossattn`  (`isoset_crossattn_v2.pt`, 15.5M Listwise Set-CrossAttn)
      5. `molgraph_2d`       (`molgraph_2d_v2.pt`, 18.8M Pure 2D Graphormer, ZERO FPs)
      6. `atompeak_bridge`   (`atompeak_bridge_v1.pt`, 5.9M 2D-Atom <-> Peak Cross-Attn, ZERO FPs)
      7. `fragdiff_emformer` (`fragdiff_v2.pt`, 59.2M Pairwise Δm/z Frag-Graph Transformer)
      8. `fragdiff_bridge`   (`fragdiff_bridge_v1.pt`, 43MB Pairwise Δm/z Bridge)
  - 4 balanced architectural sub-families (`neon_fp`, `neon_fd`, `neon_mg`, `neon_xa`)
    + polarity-calibrated composites (`neon_pos`, `neon_neg`).

NEVER mutates `submission.csv`! Uses a temporary working directory so `V66AG`'s files and
`submission.csv` stay 100% untouched. Credit: `cosmorin` (`CC0-1.0` checkpoints & model classes).
"""
from __future__ import annotations

import gc
import importlib.util
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

_BAD_SMIS = frozenset(("", "C", "CC", "CCC"))


def _zn_arr(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(a)
    out = np.zeros_like(a)
    if int(ok.sum()) < 2:
        return out
    sd = float(a[ok].std())
    if sd > 1e-9:
        out[ok] = (a[ok] - float(a[ok].mean())) / sd
    return out


def _find_one(root: Path, filename: str, must_contain: Optional[str] = None) -> Optional[Path]:
    for dirpath, _, filenames in os.walk(str(root)):
        if filename in filenames:
            p = Path(dirpath) / filename
            if must_contain is None or must_contain in str(p):
                return p
    return None


def _load_hooked_neon17(neon_dir: Path):
    src_p = neon_dir / "neon17_e160_12arch_fdb_fusion.py"
    assert src_p.is_file(), f"Missing neon17_e160_12arch_fdb_fusion.py in {neon_dir}"
    src = src_p.read_text(encoding="utf-8")
    hook_target = '    audit["models_used"] = used_weights'
    assert hook_target in src, "Could not locate models_used hook point in neon17"
    patched = src.replace(
        hook_target,
        (
            '    audit["models_used"] = used_weights\n'
            '    audit["_raw_model_scores"] = model_scores\n'
            '    audit["_active_cands"] = {m: all_cands_by_mid[m][:25] for m in active_mids}'
        ),
        1,
    )
    # Silence verbose per-array audit JSON dump by stripping _raw_model_scores before JSON print/write
    dump_target = '    (work_dir / "neon17_e160_12arch_fdb_audit.json").write_text('
    assert dump_target in patched, "Could not locate audit json write in neon17"
    patched = patched.replace(
        dump_target,
        '    _ret_raw = audit.pop("_raw_model_scores", {})\n'
        '    _ret_cands = audit.pop("_active_cands", {})\n'
        + dump_target,
        1,
    )
    ret_target = "    return audit"
    idx = patched.rfind(ret_target)
    assert idx >= 0
    patched = (
        patched[:idx]
        + '    audit["_raw_model_scores"] = _ret_raw\n'
        + '    audit["_active_cands"] = _ret_cands\n'
        + patched[idx:]
    )
    tmp_mod = Path(tempfile.gettempdir()) / "_v150_neon17_hooked.py"
    tmp_mod.write_text(patched, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("_v150_neon17_hooked", str(tmp_mod))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_v150_neon17_hooked"] = mod
    spec.loader.exec_module(mod)
    return mod


def build_neon8_family_scores(
    per_model: Dict[str, Dict[str, Dict[str, float]]],
    cands_by_mid: Dict[str, List[str]],
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Group all 8 NEON models into 4 balanced orthogonal architectural sub-families + POS/NEG composites:
      - `neon_fp`: `0.56 * EM-FPFormer + 0.44 * SpecConvResNet`
      - `neon_fd`: `0.68 * FragDiff-EMFormer v2 + 0.32 * FragDiff-Bridge v1`
      - `neon_mg`: `0.40 * MolGraph-2D v2 + 0.60 * AtomPeak-Bridge v1` (POS) / `0.65/0.35` (NEG)
      - `neon_xa`: `0.60 * CrossAttn-SpecMol v3 + 0.40 * IsoSet-CrossAttn v2`
      - `neon_pos`: `0.34*fp + 0.31*fd + 0.18*mg + 0.17*xa` (matches `cosmorin` Iter17 proven POS balance!)
      - `neon_neg`: `0.14*fp + 0.38*fd + 0.16*mg_neg + 0.32*xa` (`0.8915` MRR on 0%-overlap `EXT_NEG_109`!)
    """
    out: Dict[str, Dict[str, Dict[str, float]]] = {
        k: {} for k in ("neon_fp", "neon_fd", "neon_mg_pos", "neon_mg_neg", "neon_xa", "neon_pos", "neon_neg")
    }
    for mid, cands in cands_by_mid.items():
        if len(cands) < 2:
            continue

        def _get(mname: str) -> Optional[np.ndarray]:
            dm = (per_model.get(mname) or {}).get(mid)
            if not dm:
                return None
            a = np.array([float(dm.get(s, math.nan)) for s in cands], dtype=np.float64)
            return _zn_arr(a) if int(np.isfinite(a).sum()) >= 2 else None

        def _mix(pairs: List[Tuple[Optional[np.ndarray], float]]) -> Optional[np.ndarray]:
            acc = np.zeros(len(cands), dtype=np.float64)
            ws = 0.0
            for arr, w in pairs:
                if arr is not None:
                    acc += w * arr
                    ws += w
            return _zn_arr(acc / ws) if ws > 0.0 else None

        f_fp = _mix([(_get("em_fpformer"), 0.56), (_get("specconv"), 0.44)])
        f_fd = _mix([(_get("fragdiff_emformer"), 0.68), (_get("fragdiff_bridge"), 0.32)])
        f_mg_p = _mix([(_get("molgraph_2d"), 0.40), (_get("atompeak_bridge"), 0.60)])
        f_mg_n = _mix([(_get("molgraph_2d"), 0.65), (_get("atompeak_bridge"), 0.35)])
        f_xa = _mix([(_get("cross_attn"), 0.60), (_get("isoset_crossattn"), 0.40)])

        c_pos = _mix([(f_fp, 0.34), (f_fd, 0.31), (f_mg_p, 0.18), (f_xa, 0.17)])
        c_neg = _mix([(f_fp, 0.14), (f_fd, 0.38), (f_mg_n, 0.16), (f_xa, 0.32)])

        for k, arr in (
            ("neon_fp", f_fp),
            ("neon_fd", f_fd),
            ("neon_mg_pos", f_mg_p),
            ("neon_mg_neg", f_mg_n),
            ("neon_xa", f_xa),
            ("neon_pos", c_pos),
            ("neon_neg", c_neg),
        ):
            if arr is not None:
                out[k][mid] = {s: float(arr[j]) for j, s in enumerate(cands) if math.isfinite(arr[j])}
    return out


def score_test_neon8_v150(
    test_pq: str,
    cands_by_mid: Dict[str, List[str]],
    input_root: str = "/kaggle/input",
    lib_max_map: Optional[Dict[str, float]] = None,
    lib_shield_tau: float = 0.80,
    is_rerun: bool = True,
    models_dir_override: Optional[str] = None,
    fp_bits_override: Optional[str] = None,
    v2_pool_override: Optional[str] = None,
    casmi_code_override: Optional[str] = None,
    device: Optional[str] = None,
) -> Tuple[Dict[str, Dict[str, Dict[str, float]]], Dict[str, Dict[str, Dict[str, float]]], dict]:
    """Score `cands_by_mid` read-only with all 8 `cosmorin` NEON models.
    Returns `(per_model_scores, family_scores, audit_dict)`.
    """
    t0 = time.time()
    inp = Path(input_root)
    if models_dir_override:
        neon_dir = Path(models_dir_override)
    else:
        hit = _find_one(inp, "neon17_e160_12arch_fdb_fusion.py")
        assert hit is not None, f"Could not find cosmorin/casmi26-neon-3neural-scorers under {inp}"
        neon_dir = hit.parent

    if device is None:
        device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")

    eff_tau = float(lib_shield_tau) if is_rerun else 2.0  # score all smoke mols on dry-run!
    eff_lib = dict(lib_max_map or {}) if is_rerun else {m: 0.0 for m in cands_by_mid}

    rows_sub = []
    req_cands: Dict[str, List[str]] = {}
    for mid, cands in cands_by_mid.items():
        L = [s.strip() for s in cands if s and s.strip() not in _BAD_SMIS][:25]
        if len(L) >= 3:
            req_cands[str(mid)] = L
            rows_sub.append({"molecule_id": str(mid), "smiles": ";".join(L)})

    if not req_cands:
        return {}, {}, {"status": "empty_request", "seconds": 0.0}

    mod = _load_hooked_neon17(neon_dir)

    with tempfile.TemporaryDirectory(prefix="v150_neon8_") as td:
        td_p = Path(td)
        sub_p = td_p / "submission.csv"
        pd.DataFrame(rows_sub).to_csv(sub_p, index=False)
        aud = mod.run_neon17_e160_12arch_fdb_fusion(
            work_dir=td_p,
            sub_path=sub_p,
            jn4_cache={},
            test_parquet=Path(test_pq),
            assets_root=inp,
            alpha_jn=0.0,
            w_log=0.31,
            rrf_alpha=0.25,
            lib_shield_tau=eff_tau,
            device=device,
            lib_shield_override=eff_lib,
            models_dir_override=neon_dir,
            fp_bits_override=Path(fp_bits_override) if fp_bits_override else None,
            v2_pool_override=Path(v2_pool_override) if v2_pool_override else None,
            casmi_code_override=Path(casmi_code_override) if casmi_code_override else None,
        )

    raw_scores = aud.pop("_raw_model_scores", {}) or {}
    active_cands = aud.pop("_active_cands", {}) or {}

    per_model: Dict[str, Dict[str, Dict[str, float]]] = {}
    for mname, mol_map in raw_scores.items():
        d_m: Dict[str, Dict[str, float]] = {}
        for mid, arr in (mol_map or {}).items():
            cands = active_cands.get(mid) or req_cands.get(mid) or []
            a = np.asarray(arr, dtype=np.float64)
            if len(a) == len(cands) and len(cands) >= 2 and int(np.isfinite(a).sum()) >= 2:
                d_m[str(mid)] = {s: float(a[j]) for j, s in enumerate(cands) if math.isfinite(a[j])}
        if d_m:
            per_model[mname] = d_m

    fam_scores = build_neon8_family_scores(per_model, req_cands)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif torch.backends.mps.is_available():
        torch.mps.empty_cache()

    clean_aud = {
        "tag": "AUDIT-V150-NEON8",
        "status": aud.get("status"),
        "device": device,
        "is_rerun": is_rerun,
        "requested_mols": len(req_cands),
        "n_active": aud.get("n_active", 0),
        "n_lib_shielded": aud.get("n_lib_shielded", 0),
        "all_eight_self_ok": bool(aud.get("all_eight_self_ok", False)),
        "models_scored": {k: len(v) for k, v in per_model.items()},
        "model_seconds": aud.get("model_seconds", {}),
        "fp_stats": aud.get("fp_stats", {}),
        "seconds": round(time.time() - t0, 2),
    }
    return per_model, fam_scores, clean_aud


def score_cands_neon4_fast_for_outsiders(
    test_pq: str,
    cands_by_mid: Dict[str, List[str]],
    input_root: str = "/kaggle/input",
    models_dir_override: Optional[str] = None,
    fp_bits_override: Optional[str] = None,
    v2_pool_override: Optional[str] = None,
    casmi_code_override: Optional[str] = None,
    device: Optional[str] = None,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]], dict]:
    """Fast NEON-8 scoring for Stage-D outsider + Top-25 combined slates (<= 37 cands/mol!).
    Note: `neon17` clips to `[:25]`, so when `len(cands) > 25` we chunk `[top13_anchors + outsiders]`
    or directly score via `neon17` on `[top12_best + outsiders]` (`<= 25` per mol)!
    Returns `(neon_pos_scores, neon_neg_scores, audit)`.
    """
    clipped = {m: list(L)[:25] for m, L in cands_by_mid.items() if len(L) >= 3}
    per_model, fam_scores, aud = score_test_neon8_v150(
        test_pq=test_pq,
        cands_by_mid=clipped,
        input_root=input_root,
        lib_max_map={m: 0.0 for m in clipped},
        lib_shield_tau=2.0,
        is_rerun=False,  # force scoring all requested collapsed outsider mols!
        models_dir_override=models_dir_override,
        fp_bits_override=fp_bits_override,
        v2_pool_override=v2_pool_override,
        casmi_code_override=casmi_code_override,
        device=device,
    )
    return fam_scores.get("neon_pos") or {}, fam_scores.get("neon_neg") or {}, aud
