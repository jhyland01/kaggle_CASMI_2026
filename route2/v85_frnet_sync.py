"""Constituent #4 (v85): Train-Debiased `FRNet` (5-layer GINE Fragment Graph GNN with -0.484 bias fix)
+ Fixed `Dual-Mode Mass Sync` (replaces public 0.511's broken +3.0 ppm sign bug with our A1 timsTOF polarity shifts!).
"""
from __future__ import annotations

import glob
import importlib.util
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


def _find_files(roots: Sequence[str], pat: str) -> List[str]:
    out = []
    for rt in roots:
        for p in glob.glob(str(Path(rt) / "**" / pat), recursive=True):
            if "sample_submission" not in p.replace("\\", "/").split("/"):
                out.append(p)
    return sorted(out, key=len)


def compute_fixed_dual_mode_mass_sync(
    active_mids: List[str],
    row_indices: np.ndarray,
    row_mol_ids: np.ndarray,
    q_features: np.ndarray,
    neutral_by_mid: Dict[str, float],
    pos_shift_da: float = -0.000590,
    neg_shift_da: float = -0.000054,
    agree_ppm: float = 25.0,
    tight_ppm: float = 4.0,
) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, Any]]:
    """Fixed `Dual-Mode Mass Sync` eliminating public 0.511's active `+3.0 ppm` sign bug!

    Public `oz509`/`alex511` multiplied by `TIMSTOF_SCALE = 1.0 - (-1.5)*1e-6` (+1.5 ppm in the WRONG direction!).
    Here we apply our empirically verified `A1` Bruker timsTOF polarity-specific offsets (`-0.590 mDa` pos, `-0.054 mDa` neg).
    When a molecule has BOTH positive AND negative scans whose calibrated neutral masses agree within `agree_ppm` (25 ppm),
    we average them into a high-precision consensus neutral mass and tighten the curated-pool search window to `tight_ppm`!
    """
    active_set = set(str(m) for m in active_mids)
    pos_nm: Dict[str, List[float]] = defaultdict(list)
    neg_nm: Dict[str, List[float]] = defaultdict(list)
    for r in row_indices:
        ms = str(row_mol_ids[r])
        if ms not in active_set:
            continue
        nm_raw = float(q_features[r, 7])
        if not np.isfinite(nm_raw) or nm_raw <= 10.0:
            continue
        if float(q_features[r, 0]) > 0.5:
            pos_nm[ms].append(nm_raw + pos_shift_da)
        else:
            neg_nm[ms].append(nm_raw + neg_shift_da)

    synced_nm = dict(neutral_by_mid)
    tol_ppm_by_mid: Dict[str, float] = {}
    n_dual = n_agreed = 0
    for mid in active_mids:
        ms = str(mid)
        ps = pos_nm.get(ms)
        ns = neg_nm.get(ms)
        if ps and ns:
            n_dual += 1
            mp = float(np.median(ps)); mn = float(np.median(ns))
            avg = 0.5 * (mp + mn)
            diff_ppm = 1e6 * abs(mp - mn) / max(avg, 1.0)
            if diff_ppm <= agree_ppm:
                n_agreed += 1
                synced_nm[ms] = avg
                tol_ppm_by_mid[ms] = max(tight_ppm, 0.5 * diff_ppm + 2.5)
    return synced_nm, tol_ppm_by_mid, {"dual_mode_mols": n_dual, "dual_agreed_mols": n_agreed}


@torch.no_grad()
def score_unions_with_frnet(
    unions_by_mid: Dict[str, Dict[str, dict]],
    row_indices: np.ndarray,
    row_mol_ids: np.ndarray,
    q_mzs: np.ndarray,
    q_ints: np.ndarray,
    q_offsets: np.ndarray,
    q_lengths: np.ndarray,
    q_features: np.ndarray,
    q_adducts: Optional[np.ndarray],
    input_roots: Optional[List[str]] = None,
    budget_s: float = 900.0,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Any]]:
    """Score union candidates with `taeyangg4/casmi26-fr3to25-clean` 5-layer GINE `FRNet`."""
    t0 = time.time()
    roots = input_roots if input_roots is not None else ["/kaggle/input"]
    fr_base_pts = _find_files(roots, "fr_model.pt")
    if not fr_base_pts:
        return {}, {"loaded": False, "error": "fr_model.pt not found"}
    fr_dir = Path(fr_base_pts[0]).parent
    if not ((fr_dir / "fragfeat.py").exists() and (fr_dir / "model.py").exists()):
        return {}, {"loaded": False, "error": "fragfeat.py/model.py missing"}
    # Prefer our Option-A spotless domain-adapted FRNet checkpoint (`+0.0033 valNP150 / +0.0081 hard_np500` full fused!)
    fr_ckpt_p = (_find_files(roots, "fr_model_optA_wise.pt") or _find_files(roots, "fr_model_np_ext_wise.pt") or fr_base_pts)[0]

    tmp_fr = Path(tempfile.mkdtemp(prefix="v85_frnet_"))
    for fn in ("fragfeat.py", "model.py"):
        shutil.copy2(fr_dir / fn, tmp_fr / fn)

    def _imp(name: str, fp: Path):
        sp = importlib.util.spec_from_file_location(name, str(fp))
        mod = importlib.util.module_from_spec(sp)
        sys.modules[name] = mod
        sp.loader.exec_module(mod)
        return mod

    ff = _imp("v85_fr_fragfeat", tmp_fr / "fragfeat.py")
    fm = _imp("v85_fr_model", tmp_fr / "model.py")
    ff.warmup()
    ck = torch.load(fr_ckpt_p, map_location="cpu", weights_only=False)
    sd = ck.get("state", ck.get("model", ck.get("state_dict")))
    a_cfg = ck.get("args", {})
    net = fm.FRNet(d=int(a_cfg.get("d", 128)), layers=int(a_cfg.get("layers", 5)), no_frag=bool(a_cfg.get("no_frag", False)))
    net.load_state_dict(sd); net.eval()
    fr_debias_rec = float(ck.get("debias_recommended", 0.484))

    mol_to_rows: Dict[str, List[int]] = defaultdict(list)
    for r in row_indices:
        ms = str(row_mol_ids[r])
        if ms in unions_by_mid:
            mol_to_rows[ms].append(int(r))

    def _batch(feats):
        nn_ = np.array([f["node_cat"].shape[0] for f in feats], dtype=np.int32)
        ne = np.array([f["edge"].shape[0] for f in feats], dtype=np.int32)
        npk = np.array([f["peak_x"].shape[0] for f in feats], dtype=np.int32)
        node_shift = np.concatenate([[0], np.cumsum(nn_)[:-1]])
        edge = np.concatenate([f["edge"] for f in feats], axis=0).astype(np.int64)
        edge = edge + np.repeat(node_shift, ne)[:, None]
        P = int(npk.max())
        peak_x = np.zeros((len(feats), P, 7), dtype=np.float32)
        peak_mask = np.zeros((len(feats), P), dtype=bool)
        rr = np.repeat(np.arange(len(feats)), npk)
        cc = np.arange(int(npk.sum())) - np.repeat(np.concatenate([[0], np.cumsum(npk[:-1])]), npk)
        peak_x[rr, cc] = np.concatenate([f["peak_x"] for f in feats], axis=0)
        peak_mask[rr, cc] = True
        T = lambda a, dt=torch.float32: torch.as_tensor(np.ascontiguousarray(a), dtype=dt)
        return dict(
            node_cat=T(np.concatenate([f["node_cat"] for f in feats]).astype(np.int64), torch.long),
            node_x=T(np.concatenate([f["node_x"] for f in feats]).astype(np.float32)),
            edge=T(edge, torch.long),
            edge_cat=T(np.concatenate([f["edge_cat"] for f in feats]).astype(np.int64), torch.long),
            edge_x=T(np.concatenate([f["edge_x"] for f in feats]).astype(np.float32)),
            peak_x=T(peak_x), peak_mask=T(peak_mask, torch.bool),
            glob_x=T(np.stack([f["glob_x"] for f in feats]).astype(np.float32)),
            graph=T(np.repeat(np.arange(len(feats)), nn_).astype(np.int64), torch.long),
            n_graphs=len(feats),
        )

    out: Dict[str, Dict[str, float]] = {}
    n_mols_scored = n_cands_scored = 0
    for ms, um in unions_by_mid.items():
        if (time.time() - t0) > budget_s:
            break
        if not um or not mol_to_rows.get(ms):
            continue
        fr_sp = []
        for r in mol_to_rows[ms]:
            a = int(q_offsets[r]); b = a + int(q_lengths[r])
            mz = np.asarray(q_mzs[a:b], dtype=np.float64); it = np.asarray(q_ints[a:b], dtype=np.float64)
            mx = float(it.max()) if len(it) else 0.0
            if mx <= 0:
                continue
            pol = 1 if float(q_features[r, 0]) > 0.5 else -1
            prec = float(q_features[r, 1])
            add = str(q_adducts[r]) if (q_adducts is not None and r < len(q_adducts)) else ("[M+H]+" if pol == 1 else "[M-H]-")
            fr_sp.append(dict(mz=mz, it=it / mx, prec=prec, adduct=add, mode=pol))
        spec_m = ff.merge_spectra(fr_sp) if fr_sp else None
        if spec_m is None or len(spec_m["mz"]) < 3:
            continue
        qtab = ff.query_table(spec_m)
        iks = list(um.keys()); feats, pos = [], []
        for j, k in enumerate(iks):
            try:
                f_ = ff.featurize(spec_m, qtab, str(um[k]["smi"]))
                if f_ is not None:
                    feats.append(f_); pos.append(j)
            except Exception:
                pass
        if feats:
            logits = net(_batch(feats)).float().cpu().numpy()
            out[ms] = {iks[j]: float(lv) for j, lv in zip(pos, logits) if np.isfinite(lv)}
            n_mols_scored += 1; n_cands_scored += len(out[ms])

    return out, {
        "loaded": True, "ckpt": Path(fr_ckpt_p).name, "debias_recommended": fr_debias_rec,
        "mols_scored": n_mols_scored, "cands_scored": n_cands_scored, "wall_sec": round(time.time() - t0, 1),
    }
