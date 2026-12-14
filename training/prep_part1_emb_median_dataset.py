#!/usr/bin/env python3
"""Part 1A: Build Zero-Leakage Chemical Embedding-Median + Forward-Disagreement ML Dataset (`N=725` rows).

Covers 4 strict zero-leakage competition-matched cohorts:
  1. `dm200` (n=200): 142 VT+V10 hits vs 58 true DB+VT double-failures (`0%` train/710K overlap)
  2. `expA_present` (n=150) & `expA_absent` (n=150): paired zero-domain-shift DB-Present vs Stripped-Absent
     (same `group_id` per molecule so CV NEVER leaks the same spectrum across folds!)
  3. `zl121_pos` (n=121): real Enveda `timsTOF` POS spectra (`gt != r1`, `gt not in top5`, `1 - mrr_db`)
  4. `zl104_neg` (n=104): real Enveda `timsTOF` NEG spectra (`gt != r1`, `gt not in top5`, `1 - mrr_db`)

Saves `SCR/part1_emb_median_features.parquet` with 24 live-computable features + missingness flags + targets.
"""
from __future__ import annotations
import os

import gzip
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator, rdMolDescriptors
from scipy.stats import spearmanr

RDLogger.DisableLog("rdApp.*")

SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
sys.path.insert(0, str(SCR))
from bench_v10_on_vt_and_an2_dm200 import wf_zs, zs

_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)


class EmbedCache:
    def __init__(self) -> None:
        self._c: Dict[str, Optional[np.ndarray]] = {}
        self._fm: Dict[str, str] = {}

    def get(self, smi: str) -> Optional[np.ndarray]:
        if smi in self._c:
            return self._c[smi]
        m = Chem.MolFromSmiles(smi) if smi else None
        if m is None:
            self._c[smi] = None
            return None
        fp = _MORGAN_GEN.GetFingerprintAsNumPy(m).astype(np.float32)
        mac = np.zeros(167, dtype=np.float32)
        for b in MACCSkeys.GenMACCSKeys(m).GetOnBits():
            if b < 167:
                mac[b] = 1.0
        n1, n2 = float(np.linalg.norm(fp)), float(np.linalg.norm(mac))
        if n1 > 1e-6:
            fp /= n1
        if n2 > 1e-6:
            mac /= n2
        v = np.concatenate([fp, mac], axis=0)
        nv = float(np.linalg.norm(v))
        if nv > 1e-6:
            v /= nv
        self._c[smi] = v
        return v

    def fm(self, smi: str) -> str:
        if smi not in self._fm:
            m = Chem.MolFromSmiles(smi) if smi else None
            self._fm[smi] = rdMolDescriptors.CalcMolFormula(m) if m is not None else ""
        return self._fm[smi]


def geom_median(vecs: List[np.ndarray], max_iter: int = 12, eps: float = 1e-5) -> Optional[np.ndarray]:
    if not vecs:
        return None
    X = np.asarray(vecs, dtype=np.float32)
    if X.shape[0] == 1:
        n = float(np.linalg.norm(X[0]))
        return X[0] / n if n > 1e-6 else X[0]
    y = X.mean(axis=0)
    ny = float(np.linalg.norm(y))
    if ny > 1e-6:
        y /= ny
    for _ in range(max_iter):
        d = np.linalg.norm(X - y[None, :], axis=1)
        z = d < eps
        if np.any(z):
            return X[z][0]
        w = 1.0 / d
        y2 = (w[:, None] * X).sum(axis=0) / max(float(w.sum()), 1e-9)
        ny = float(np.linalg.norm(y2))
        if ny > 1e-6:
            y2 /= ny
        if float(np.linalg.norm(y2 - y)) < 1e-4:
            return y2
        y = y2
    return y


def cdist(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if a is None or b is None:
        return float("nan")
    return float(1.0 - np.clip(float(np.dot(a, b)), -1.0, 1.0))


def safe_rho(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if int(ok.sum()) < 4 or float(np.std(a[ok])) < 1e-9 or float(np.std(b[ok])) < 1e-9:
        return float("nan")
    r = spearmanr(a[ok], b[ok]).statistic
    return float(r) if np.isfinite(r) else float("nan")


def extract_row_features(
    smis: List[str],
    method_arrs: Dict[str, Optional[np.ndarray]],
    comb_order: np.ndarray,
    emb: EmbedCache,
) -> dict:
    L = [smis[int(i)] for i in comb_order[:25]]
    idx_top = [int(i) for i in comb_order[:25]]

    # Re-index each method array onto ranked order L[0..K-1]
    ranked: Dict[str, np.ndarray] = {}
    for m, arr in method_arrs.items():
        if arr is None or len(arr) == 0:
            continue
        sub = np.array([float(arr[i]) if (0 <= i < len(arr) and np.isfinite(arr[i])) else np.nan for i in idx_top], dtype=np.float64)
        if int(np.isfinite(sub).sum()) >= 2 and float(np.nanstd(sub)) > 1e-9:
            ranked[m] = sub

    # 1. Chemical Embedding-Median features across methods
    top1_e: Dict[str, np.ndarray] = {}
    med3_e: Dict[str, np.ndarray] = {}
    med5_e: Dict[str, np.ndarray] = {}
    gap_meds: Dict[str, float] = {}
    top1_idx: Dict[str, int] = {}

    for m, a in ranked.items():
        ok = np.where(np.isfinite(a))[0]
        o = ok[np.argsort(-a[ok], kind="stable")]
        top1_idx[m] = int(o[0])
        vals = a[o]
        sd = float(vals.std())
        if sd > 1e-9:
            gap_meds[m] = float(-(vals[0] - float(np.median(vals))) / sd)
        e1 = emb.get(L[o[0]])
        if e1 is not None:
            top1_e[m] = e1
        e3 = [emb.get(L[j]) for j in o[:3]]
        e3 = [e for e in e3 if e is not None]
        if e3:
            m3 = geom_median(e3)
            if m3 is not None:
                med3_e[m] = m3
        e5 = [emb.get(L[j]) for j in o[:5]]
        e5 = [e for e in e5 if e is not None]
        if e5:
            m5 = geom_median(e5)
            if m5 is not None:
                med5_e[m] = m5

    fw_names = ("c2", "v10", "v9", "gl", "ice")
    fw_t1 = [top1_e[k] for k in fw_names if k in top1_e]
    fw_m3 = [med3_e[k] for k in fw_names if k in med3_e]
    fw_m5 = [med5_e[k] for k in fw_names if k in med5_e]
    fw_med_k1 = geom_median(fw_t1) if fw_t1 else None
    fw_med_k3 = geom_median(fw_m3) if fw_m3 else None
    fw_med_k5 = geom_median(fw_m5) if fw_m5 else None

    dr_vs_fw_k1 = cdist(top1_e.get("dreams"), fw_med_k1)
    dr_vs_fw_k3 = cdist(med3_e.get("dreams"), fw_med_k3)
    dr_vs_fw_k5 = cdist(med5_e.get("dreams"), fw_med_k5)

    # Inter-method spread across ALL active methods' Top-1 & Top-3 medians
    all_t1 = list(top1_e.values())
    all_m3 = list(med3_e.values())
    pd1 = [cdist(all_t1[i], all_t1[j]) for i in range(len(all_t1)) for j in range(i + 1, len(all_t1))]
    pd3 = [cdist(all_m3[i], all_m3[j]) for i in range(len(all_m3)) for j in range(i + 1, len(all_m3))]
    inter_k1_mean = float(np.mean(pd1)) if pd1 else float("nan")
    inter_k1_max = float(np.max(pd1)) if pd1 else float("nan")
    inter_k3_mean = float(np.mean(pd3)) if pd3 else float("nan")

    # Forward-only internal disagreement (works even when DreamsFP is absent!)
    pd_fw = [cdist(fw_t1[i], fw_t1[j]) for i in range(len(fw_t1)) for j in range(i + 1, len(fw_t1))]
    fw_inter_k1 = float(np.mean(pd_fw)) if pd_fw else float("nan")

    # Distance from Rank-1 candidate embedding to overall method median
    e_r1 = emb.get(L[0])
    all_med1 = geom_median(all_t1) if all_t1 else None
    r1_vs_allmed = cdist(e_r1, all_med1)

    # Intra-Top-5 list scatter around Top-5 geometric median
    t5_embs = [emb.get(s) for s in L[:5]]
    t5_embs = [e for e in t5_embs if e is not None]
    t5_med = geom_median(t5_embs) if t5_embs else None
    intra_top5_scatter = float(np.mean([cdist(e, t5_med) for e in t5_embs])) if (t5_med is not None and len(t5_embs) >= 2) else float("nan")

    # 2. Raw forward-score ceilings & margins
    def _stats(m: str):
        a = ranked.get(m)
        if a is None:
            return float("nan"), float("nan"), float("nan")
        ok = a[np.isfinite(a)]
        r1 = float(a[0]) if np.isfinite(a[0]) else float("nan")
        m5_arr = a[:5][np.isfinite(a[:5])]
        m5 = float(np.max(m5_arr)) if len(m5_arr) else float("nan")
        so = np.sort(ok)[::-1]
        gap = float(so[0] - so[1]) if len(so) >= 2 else float("nan")
        return r1, m5, gap

    c2_r1, c2_m5, c2_gap = _stats("c2")
    v10_r1, v10_m5, v10_gap = _stats("v10")
    v9_r1, v9_m5, _ = _stats("v9")
    gl_r1, gl_m5, _ = _stats("gl")
    ice_r1, ice_m5, _ = _stats("ice")

    # 3. Rank-level agreement on R1 & pairwise Spearman correlation
    r1_mrrs = []
    for m, a in ranked.items():
        if np.isfinite(a[0]):
            r1_mrrs.append(1.0 / (1.0 + int(np.sum(a[np.isfinite(a)] > a[0]))))
    t1_mean_mrr = float(np.mean(r1_mrrs)) if r1_mrrs else float("nan")

    mnames = list(ranked.keys())
    rhos = []
    for i in range(len(mnames)):
        for j in range(i + 1, len(mnames)):
            r = safe_rho(ranked[mnames[i]], ranked[mnames[j]])
            if np.isfinite(r):
                rhos.append(r)
    mean_rho = float(np.mean(rhos)) if rhos else float("nan")

    t1_votes = list(top1_idx.values())
    n_distinct_t1_frac = float(len(set(t1_votes)) / max(1, len(t1_votes)))
    t1_fms = [emb.fm(L[i]) for i in t1_votes if emb.fm(L[i])]
    n_distinct_fm_frac = float(len(set(t1_fms)) / max(1, len(t1_fms))) if t1_fms else 1.0

    # Current v152 hand-tuned heuristic score (`fail_sc`) for exact apples-to-apples comparison!
    v152_heur = 0.0
    if np.isfinite(c2_m5):
        v152_heur += 2.0 * (0.55 - c2_m5)
    if np.isfinite(v10_m5):
        v152_heur += 1.5 * (0.50 - v10_m5)
    if np.isfinite(v9_m5):
        v152_heur += 1.0 * (0.50 - v9_m5)
    if np.isfinite(t1_mean_mrr):
        v152_heur += 0.9 * (0.75 - t1_mean_mrr)
    if np.isfinite(dr_vs_fw_k3):
        v152_heur += 1.10 * dr_vs_fw_k3
    if np.isfinite(inter_k1_mean):
        v152_heur += 0.85 * inter_k1_mean
    if np.isfinite(gap_meds.get("dreams", float("nan"))):
        v152_heur += 0.25 * max(-2.0, min(2.0, gap_meds["dreams"]))

    return {
        "dr_vs_fw_k1": dr_vs_fw_k1,
        "dr_vs_fw_k3": dr_vs_fw_k3,
        "dr_vs_fw_k5": dr_vs_fw_k5,
        "inter_k1_mean": inter_k1_mean,
        "inter_k1_max": inter_k1_max,
        "inter_k3_mean": inter_k3_mean,
        "fw_inter_k1": fw_inter_k1,
        "r1_vs_allmed": r1_vs_allmed,
        "intra_top5_scatter": intra_top5_scatter,
        "dr_gap_med": gap_meds.get("dreams", float("nan")),
        "fw_gap_med": float(np.mean([gap_meds[k] for k in fw_names if k in gap_meds])) if any(k in gap_meds for k in fw_names) else float("nan"),
        "c2_r1": c2_r1,
        "c2_m5": c2_m5,
        "c2_gap": c2_gap,
        "v10_r1": v10_r1,
        "v10_m5": v10_m5,
        "v10_gap": v10_gap,
        "v9_m5": v9_m5,
        "gl_m5": gl_m5,
        "ice_m5": ice_m5,
        "t1_mean_mrr": t1_mean_mrr,
        "mean_rho": mean_rho,
        "n_distinct_t1_frac": n_distinct_t1_frac,
        "n_distinct_fm_frac": n_distinct_fm_frac,
        "has_dr": float("dreams" in ranked),
        "has_gl_ice": float(("gl" in ranked) or ("ice" in ranked)),
        "v152_heur": v152_heur,
    }


def main() -> None:
    t0 = time.time()
    emb = EmbedCache()
    rows = []

    # 1. DM-200 (`n=200`, 142 VT+V10 hits vs 58 true DB+VT double-failures)
    dm_mols = pickle.load(open(SCR / "dm200_vt_s1a40_s2deca_cache.pkl", "rb"))
    v10_vt = pickle.load(open(SCR / "dm200_vt_s1a40_v10_cache.pkl", "rb"))
    for idx, rec in enumerate(dm_mols):
        mid = rec["mid"]
        smis = list(rec["smis"])
        s_fp = np.asarray(rec["s"], dtype=np.float64)
        s_dr = np.asarray(rec["dr"], dtype=np.float64)
        s_c2 = np.asarray(rec["c2"], dtype=np.float64)
        s_icp = np.asarray(rec["icp"], dtype=np.float64)
        vd = v10_vt.get(mid) or {}
        s_v10 = np.array([float(vd.get(s, np.nan)) for s in smis], dtype=np.float64)
        fms = rec["fms"]
        comb = s_fp + 0.35 * zs(s_dr) + 0.35 * zs(s_c2) + 0.30 * wf_zs(s_icp, fms) + 0.50 * zs(s_v10)
        ord_c = np.argsort(-comb, kind="stable")
        rk = (int(np.where(ord_c == rec["tpos"])[0][0]) + 1) if rec["tpos"] >= 0 else 999
        mrr_db = (1.0 / rk) if rk <= 25 else 0.0
        feats = extract_row_features(smis, {"dreams": s_dr, "c2": s_c2, "v10": s_v10}, ord_c, emb)
        feats.update({
            "cohort": "dm200", "mol_id": mid, "group_id": f"dm200_{mid}",
            "y_fail_top5": int(rk > 5), "y_fail_top8": int(rk > 8), "y_fail_r1": int(rk > 1),
            "y_sev": float(1.0 - mrr_db), "base_rk": int(rk), "base_mrr": float(mrr_db),
        })
        rows.append(feats)

    # 2. expA Paired Zero-Domain-Shift (`150` Present vs `150` Stripped-Absent, SAME `group_id` per mol!)
    expA = pickle.load(open(SCR / "expA_9p_scores_cache.pkl", "rb"))
    for idx, rec in enumerate(expA["panel"]):
        cands = list(rec["all_cands"])
        def _arr(d_i, cs):
            return np.array([float(d_i[s]) if (s in d_i and d_i[s] is not None and np.isfinite(float(d_i[s]))) else np.nan for s in cs], dtype=np.float64)
        s_dr = _arr(expA["dreams"][idx], cands)
        s_c2 = _arr(expA["c2"][idx], cands)
        s_v10 = _arr(expA["v10"][idx], cands)
        s_v9 = _arr(expA["v9"][idx], cands)
        s_gl = _arr(expA["gl"][idx], cands)
        s_ice = _arr(expA["ice"][idx], cands)
        comb = zs(s_gl) + 0.35 * zs(s_dr) + 0.35 * zs(s_c2) + 0.50 * zs(s_v10) + 0.30 * zs(s_ice)
        ord_p = np.argsort(-comb, kind="stable")
        rk_p = int(np.where(ord_p == 0)[0][0]) + 1
        mrr_p = (1.0 / rk_p) if rk_p <= 25 else 0.0
        f_p = extract_row_features(cands, {"dreams": s_dr, "c2": s_c2, "v10": s_v10, "v9": s_v9, "gl": s_gl, "ice": s_ice}, ord_p, emb)
        f_p.update({
            "cohort": "expA_present", "mol_id": f"expA_{idx}_p", "group_id": f"expA_{idx}",
            "y_fail_top5": int(rk_p > 5), "y_fail_top8": 0, "y_fail_r1": int(rk_p > 1),
            "y_sev": float(1.0 - mrr_p), "base_rk": int(rk_p), "base_mrr": float(mrr_p),
        })
        rows.append(f_p)

        # Stripped-Absent twin (remove GT at index 0 -> guaranteed DB failure on identical spectrum!)
        comb_a = zs(s_gl[1:]) + 0.35 * zs(s_dr[1:]) + 0.35 * zs(s_c2[1:]) + 0.50 * zs(s_v10[1:]) + 0.30 * zs(s_ice[1:])
        ord_a = np.argsort(-comb_a, kind="stable")
        f_a = extract_row_features(cands[1:], {"dreams": s_dr[1:], "c2": s_c2[1:], "v10": s_v10[1:], "v9": s_v9[1:], "gl": s_gl[1:], "ice": s_ice[1:]}, ord_a, emb)
        f_a.update({
            "cohort": "expA_absent", "mol_id": f"expA_{idx}_a", "group_id": f"expA_{idx}",
            "y_fail_top5": 1, "y_fail_top8": 1, "y_fail_r1": 1,
            "y_sev": 1.0, "base_rk": 999, "base_mrr": 0.0,
        })
        rows.append(f_a)

    # 3. Real Enveda timsTOF ZL121_POS & ZL104_NEG
    ev_zl = pickle.load(gzip.open(SCR / "regioxl_a100_data/eval_regioxl_zero_leak.pkl.gz", "rb"))
    for pk, cname, s1k in [("ZL121_POS", "zl121_pos", "s1_true"), ("ZL104_NEG", "zl104_neg", "s1_obs")]:
        for idx, it in enumerate(ev_zl[pk]):
            cands = list(it["cands"])
            s1 = np.asarray(it[s1k], dtype=np.float64)
            ord_z = np.argsort(-np.where(np.isfinite(s1), s1, -1e18), kind="stable")
            gt = int(it["gt_idx"])
            pos = np.where(ord_z[:25] == gt)[0] if gt >= 0 else []
            rk = (int(pos[0]) + 1) if len(pos) else 999
            mrr = (1.0 / rk) if rk <= 25 else 0.0
            md = {k: np.asarray(it[k], dtype=np.float64) for k in ("c2", "v10", "v9", "gl", "ice") if k in it}
            fz = extract_row_features(cands, md, ord_z, emb)
            fz.update({
                "cohort": cname, "mol_id": f"{cname}_{idx}", "group_id": f"{cname}_{it.get('ik14', idx)}",
                "y_fail_top5": int(rk > 5), "y_fail_top8": int(rk > 8), "y_fail_r1": int(rk > 1),
                "y_sev": float(1.0 - mrr), "base_rk": int(rk), "base_mrr": float(mrr),
            })
            rows.append(fz)

    df = pd.DataFrame(rows)
    out_p = SCR / "part1_emb_median_features.parquet"
    df.to_parquet(out_p, index=False)
    print(f"[Part1A] Built {out_p} | shape={df.shape} | elapsed={time.time()-t0:.1f}s")
    print(df.groupby("cohort")[["y_fail_r1", "y_fail_top5", "y_fail_top8", "y_sev"]].agg(["count", "mean"]).to_string())


if __name__ == "__main__":
    main()
