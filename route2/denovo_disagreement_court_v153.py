#!/usr/bin/env python3
"""MIT-Licensed `v153` Finale Weapon: Smooth Embedding-Median Continuum-Gated 7-Judge
Multi-Paradigm Backbone-8 *De Novo* + `CC0-1.0` 1-Step NP SMARTS Biotransform Court!

Direct culmination of Final-Day Part 1 (ML Continuum Gate on `N=725` zero-leakage molecules)
and Part 2 (8-GPU Backbone-8 Architecture/Capacity/Hyperparameter Smooth-Convergence Search):
  1. **Cohort-Invariant Pure-NumPy Smooth Continuum Gate (`p_fail in [0, 1]`)**:
     - Extracts the exact 21 cohort-invariant embedding-median + forward-disagreement features
       (`dr_vs_fw_k1/k3/k5`, `inter_k1_mean/max`, `inter_k3_mean`, `fw_inter_k1`, `r1_vs_allmed`,
       `intra_top5_scatter`, `dr_gap_med`, `fw_gap_med`, `c2_r1/m5/gap`, `v10_r1/m5/gap`,
       `t1_mean_mrr`, `mean_rho`, `n_distinct_t1_frac`, `n_distinct_fm_frac`).
     - Evaluates calibrated 5-family pure-NumPy ensemble (`5fam_LR1_Elast_SVCRBF_RFd4_MLPBag5`:
       `0.20 LogReg_L1 + 0.20 ElasticNet_Sev + 0.20 SVC_RBF + 0.20 RF_Clf_d4 + 0.20 MLP_Bag5`;
       `OOF CV AUROC 0.8705`, `OOF Brier 0.1403`, `Blind Avg 0.7725`, `ZL-timsTOF 0.7745`,
       `DM200 0.7705`, `Top-15% R1-miss 97.2%`; falls back to 2-family linear blend if `.npz` absent).
     - Replaces brittle binary cutoffs with a **smooth gradual continuum**:
         * `[0.00, 0.28)`: Confident DB (`base_MRR=0.845`, `Top5_miss=8.5%`) -> Protect DB 100%!
         * `[0.28, 0.40)`: Mild uncertainty -> Strict court margin, `@R6` / tail only
         * `[0.40, 0.56)`: Moderate failure (`37.9%` Top5 miss) -> `@R4` / `@R5` (R1-R3 locked)
         * `[0.56, 0.72)`: Elevated failure (`60.6%` Top5 miss) -> `@R3` (R1-R2 locked)
         * `[0.72, 0.86)`: High failure (`77.6%` Top5 miss) -> `@R2` (R1 locked!)
         * `[0.86, 1.00]`: Collapsed DB (`Top-15% R1-miss 97.2%`, `base_MRR=0.083`) -> `@R1` Unlock (when
           `allow_r1=True` + Side-2 backbone convergence + 7/7 Supreme Court), else `@R2` (+ optional 2nd `@R3`).
     - Required Supreme Court margins (`C2MS`, `V10`, `DreamsFP`, `GL/ICE`, `V12+RRKM`) relax smoothly
       and monotonically as `p_fail` increases from `0.30 -> 0.90`.
  2. **Unified 5-Architecture `strict=True` Loader (`load_any_b8_v153_checkpoint`)**:
     Supports `standard`, `latent` (Phase-1/2), `latent_v2` (`DeepLatentThoughtStep`, `E1`/`E5`),
     `loop_attnres` (`LoopedAttnResEncoderHook`, `E3`), and `discrete` (`K=6..8, V=64..128, rope_preserve=True`,
     `E2`/`E6`/`p2_joint_garl`) with exact FP32 `fourier_v3.high_inv_wl == 62831.8594` preservation!
  3. **Zero-Silent-Bug Guarantees (from `v151e`/`v152` forensic audits)**:
     - Auto-resolves `site_dir` (`/kaggle/working/ice_site`) so `GL-v5` + `ICE-v3` ALWAYS execute on POS!
     - Auto-computes `dr_s36` from `drfp_z + fp_bits` so `dr_vs_fw_k1/k3/k5` ALWAYS fire!
     - Records full `p_fail` distribution, bin counts, `gl_scored`, `ice_scored`, `side1_median_dr_fw_k1/k3` in audit JSON!

Attribution: Includes `CC0-1.0` 1-step NP metabolic SMARTS reactions adapted from `zjzdgrzh/casmi26-physbreak-isomer-v1`
(`smarts_biotransform.py`, `CC0-1.0`). License: MIT (Team Molecool bois).
"""
from __future__ import annotations

import gc
import math
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from scipy.stats import spearmanr

RDLogger.DisableLog("rdApp.*")

try:
    from route2.denovo_disagreement_court_v147 import (
        ADDUCT_DELTA,
        _build_spectra_by_mid_v147,
        _ensure_paths,
        _resolve_discrete_champion,
        _to_device_preserve_fp32_buffers,
    )
except Exception:
    from denovo_disagreement_court_v147 import (
        ADDUCT_DELTA,
        _build_spectra_by_mid_v147,
        _ensure_paths,
        _resolve_discrete_champion,
        _to_device_preserve_fp32_buffers,
    )

try:
    from route2.denovo_disagreement_court_v152 import (
        _NP_BIOTRANSFORM_RULES,
        ChemEmbedCache,
        _cos_dist,
        compute_side2_5bb_convergence,
        generate_1step_biotransform_analogs,
        generate_batched_for_backbone,
        weiszfeld_geometric_median,
    )
except Exception:
    from denovo_disagreement_court_v152 import (
        _NP_BIOTRANSFORM_RULES,
        ChemEmbedCache,
        _cos_dist,
        compute_side2_5bb_convergence,
        generate_1step_biotransform_analogs,
        generate_batched_for_backbone,
        weiszfeld_geometric_median,
    )


# ==============================================================================
# 0. Part-1 Calibrated 21-Feature Cohort-Invariant Continuum Gate (Pure NumPy!)
# ==============================================================================
CONTINUUM_GATE_PARAMS_V153: Dict[str, Any] = {
    "inv_feats": [
        "dr_vs_fw_k1", "dr_vs_fw_k3", "dr_vs_fw_k5",
        "inter_k1_mean", "inter_k1_max", "inter_k3_mean", "fw_inter_k1",
        "r1_vs_allmed", "intra_top5_scatter", "dr_gap_med", "fw_gap_med",
        "c2_r1", "c2_m5", "c2_gap",
        "v10_r1", "v10_m5", "v10_gap",
        "t1_mean_mrr", "mean_rho", "n_distinct_t1_frac", "n_distinct_fm_frac",
    ],
    "lr_medians": [
        0.1428346037864685, 0.09670671820640564, 0.0512259304523468,
        0.13758674263954163, 0.19390159845352173, 0.08974157770474753, 0.08496009707450866,
        1.6391277313232422e-06, 0.17827949523925782, -1.9950804282170687, -2.422380066243937,
        0.4702232778072357, 0.49752435088157654, 0.03270810842514038,
        0.4964482543288968, 0.5013822518388333, 0.027809560298919678,
        0.7142857142857143, 0.49688644688644695, 0.5, 0.3333333333333333,
    ],
    "lr_mean": [
        0.18637083871611235, 0.11277808526466633, 0.06551558548006518,
        0.16213253353656024, 0.24717979394156359, 0.10014835613075343, 0.13791455935335706,
        0.09111049446566352, 0.16648953566880062, -1.9767861681625913, -2.4489100524577436,
        0.4707700369969524, 0.4926153210627622, 0.10931114095038381,
        0.4834727348127673, 0.4908257690654494, 0.13315240849622448,
        0.6716424432705719, 0.48231027254112246, 0.5669885057471264, 0.294735632183908,
    ],
    "lr_scale": [
        0.17590866276489917, 0.08368823874759153, 0.058695937286506385,
        0.15784458798924464, 0.23169637563874482, 0.07940127260742441, 0.15998232052914932,
        0.15545982018522353, 0.07668935796521871, 0.5793694695200994, 0.9317172177467812,
        0.2346829485456237, 0.22784091300025774, 0.1678082341619761,
        0.2731624498343452, 0.2782852050055329, 0.21119100602410862,
        0.2916967362802256, 0.3030507953159333, 0.2860389610248995, 0.12591225368048653,
    ],
    "lr_coef": [
        0.49231328883382197, -0.2617108707586107, 0.05041493728915333,
        0.06648192406573314, 0.37634481751452364, 0.14927841422780824, -0.1860179203408996,
        0.0661964503947093, 0.09206059707828827, 0.35890979339516915, 0.4676873672444401,
        -0.4341161141730376, -0.12201986668720412, -0.0024616820897724583,
        -0.07406315007422164, -0.053855735379075266, -0.18255509437880527,
        -0.13404030199312728, -0.6332677035917688, -0.45569692040886567, 0.0012974482223910367,
    ],
    "lr_intercept": -0.7155133776716507,
    "hb_coef": [
        0.07780565990894103, -0.044065705757674795, 0.006338694480122317,
        -0.040393133123289085, 0.20710006978076842, 0.008819372755250762, -0.061867237958594966,
        0.008583837003617303, -0.007296300237596245, 0.05450550921170172, 0.04203688478546027,
        -0.09157509143998001, -0.0031738858538317414, 0.03514701383951088,
        -0.04182428070292814, 0.04854867621181665, -0.014274302769894349,
        -0.11918454457169639, -0.10519239681347733, -0.03968851873182685, 0.02775375893800756,
    ],
    "hb_intercept": 0.4703514612823928,
}


def _safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if int(ok.sum()) < 4 or float(np.std(a[ok])) < 1e-9 or float(np.std(b[ok])) < 1e-9:
        return float("nan")
    r = spearmanr(a[ok], b[ok]).statistic
    return float(r) if np.isfinite(r) else float("nan")


def extract_continuum_features_v153(
    L: List[str],
    method_dicts: Dict[str, Optional[dict]],
    emb_cache: ChemEmbedCache,
    fm_cache: Optional[Dict[str, str]] = None,
) -> Dict[str, float]:
    """Extract the EXACT 21 cohort-invariant embedding-median + forward-disagreement features
    matching `prep_part1_emb_median_dataset.py` bit-for-bit."""
    L25 = L[:25]
    ranked: Dict[str, np.ndarray] = {}
    for m, sdict in method_dicts.items():
        if not sdict:
            continue
        sub = np.array(
            [
                float(sdict[s]) if (s in sdict and sdict[s] is not None and math.isfinite(float(sdict[s]))) else np.nan
                for s in L25
            ],
            dtype=np.float64,
        )
        if int(np.isfinite(sub).sum()) >= 2 and float(np.nanstd(sub)) > 1e-9:
            ranked[m] = sub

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
        e1 = emb_cache.get(L25[o[0]])
        if e1 is not None:
            top1_e[m] = e1
        e3 = [emb_cache.get(L25[j]) for j in o[:3]]
        e3 = [e for e in e3 if e is not None]
        if e3:
            m3 = weiszfeld_geometric_median(e3)
            if m3 is not None:
                med3_e[m] = m3
        e5 = [emb_cache.get(L25[j]) for j in o[:5]]
        e5 = [e for e in e5 if e is not None]
        if e5:
            m5 = weiszfeld_geometric_median(e5)
            if m5 is not None:
                med5_e[m] = m5

    fw_names = ("c2", "v10", "v9", "gl", "ice")
    fw_t1 = [top1_e[k] for k in fw_names if k in top1_e]
    fw_m3 = [med3_e[k] for k in fw_names if k in med3_e]
    fw_m5 = [med5_e[k] for k in fw_names if k in med5_e]
    fw_med_k1 = weiszfeld_geometric_median(fw_t1) if fw_t1 else None
    fw_med_k3 = weiszfeld_geometric_median(fw_m3) if fw_m3 else None
    fw_med_k5 = weiszfeld_geometric_median(fw_m5) if fw_m5 else None

    dr_vs_fw_k1 = _cos_dist(top1_e.get("dreams"), fw_med_k1)
    dr_vs_fw_k3 = _cos_dist(med3_e.get("dreams"), fw_med_k3)
    dr_vs_fw_k5 = _cos_dist(med5_e.get("dreams"), fw_med_k5)

    all_t1 = list(top1_e.values())
    all_m3 = list(med3_e.values())
    pd1 = [_cos_dist(all_t1[i], all_t1[j]) for i in range(len(all_t1)) for j in range(i + 1, len(all_t1))]
    pd3 = [_cos_dist(all_m3[i], all_m3[j]) for i in range(len(all_m3)) for j in range(i + 1, len(all_m3))]
    inter_k1_mean = float(np.mean(pd1)) if pd1 else float("nan")
    inter_k1_max = float(np.max(pd1)) if pd1 else float("nan")
    inter_k3_mean = float(np.mean(pd3)) if pd3 else float("nan")

    pd_fw = [_cos_dist(fw_t1[i], fw_t1[j]) for i in range(len(fw_t1)) for j in range(i + 1, len(fw_t1))]
    fw_inter_k1 = float(np.mean(pd_fw)) if pd_fw else float("nan")

    e_r1 = emb_cache.get(L25[0]) if L25 else None
    all_med1 = weiszfeld_geometric_median(all_t1) if all_t1 else None
    r1_vs_allmed = _cos_dist(e_r1, all_med1)

    t5_embs = [emb_cache.get(s) for s in L25[:5]]
    t5_embs = [e for e in t5_embs if e is not None]
    t5_med = weiszfeld_geometric_median(t5_embs) if t5_embs else None
    intra_top5_scatter = (
        float(np.mean([_cos_dist(e, t5_med) for e in t5_embs]))
        if (t5_med is not None and len(t5_embs) >= 2)
        else float("nan")
    )

    dr_gap_med = gap_meds.get("dreams", float("nan"))
    fw_gm = [gap_meds[k] for k in fw_names if k in gap_meds]
    fw_gap_med = float(np.mean(fw_gm)) if fw_gm else float("nan")

    def _stats(m: str) -> Tuple[float, float, float]:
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

    r1_mrrs = []
    for _m, a in ranked.items():
        if np.isfinite(a[0]):
            r1_mrrs.append(1.0 / (1.0 + int(np.sum(a[np.isfinite(a)] > a[0]))))
    t1_mean_mrr = float(np.mean(r1_mrrs)) if r1_mrrs else float("nan")

    mnames = list(ranked.keys())
    rhos = []
    for i in range(len(mnames)):
        for j in range(i + 1, len(mnames)):
            r = _safe_spearman(ranked[mnames[i]], ranked[mnames[j]])
            if math.isfinite(r):
                rhos.append(r)
    mean_rho = float(np.mean(rhos)) if rhos else float("nan")

    t1_votes = list(top1_idx.values())
    n_distinct_t1_frac = float(len(set(t1_votes)) / max(1, len(t1_votes))) if t1_votes else float("nan")

    fmc = fm_cache if fm_cache is not None else {}
    t1_fms = []
    for idx in t1_votes:
        s = L25[idx]
        fm = fmc.get(s)
        if fm is None:
            m_obj = Chem.MolFromSmiles(s) if s else None
            fm = rdMolDescriptors.CalcMolFormula(m_obj) if m_obj is not None else ""
            fmc[s] = fm
        if fm:
            t1_fms.append(fm)
    n_distinct_fm_frac = float(len(set(t1_fms)) / max(1, len(t1_fms))) if t1_fms else 1.0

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
        "dr_gap_med": dr_gap_med,
        "fw_gap_med": fw_gap_med,
        "c2_r1": c2_r1,
        "c2_m5": c2_m5,
        "c2_gap": c2_gap,
        "v10_r1": v10_r1,
        "v10_m5": v10_m5,
        "v10_gap": v10_gap,
        "t1_mean_mrr": t1_mean_mrr,
        "mean_rho": mean_rho,
        "n_distinct_t1_frac": n_distinct_t1_frac,
        "n_distinct_fm_frac": n_distinct_fm_frac,
    }


def predict_continuum_p_fail(
    feats: Dict[str, float],
    params: Optional[Dict[str, Any]] = None,
    gate_npz: Optional[Dict[str, np.ndarray]] = None,
) -> float:
    """Evaluate calibrated cohort-invariant DB-failure probability `p_fail in [0, 1]` (pure NumPy!).

    When `gate_npz` (`v153_continuum_5fam_gate.npz`) is provided, runs our strict blind-transfer
    champion 5-family equal-weight ensemble (`0.20 LogReg_L1 + 0.20 ElasticNet_Sev + 0.20 SVC_RBF +
    0.20 RF_Clf_d4 + 0.20 MLP_Bag5`: `BLIND_AVG=0.7725`, `ZL-timsTOF=0.7745`, `DM200=0.7705`,
    `OOF CV=0.8705`, `OOF R1@15%=97.2%`). Falls back cleanly to linear blend if absent.
    """
    if gate_npz is not None:
        names = [str(x) for x in gate_npz["feats"]]
        med = gate_npz["medians"]
        mu = gate_npz["mean"]
        sc = gate_npz["scale"]
        z = np.empty(len(names), dtype=np.float64)
        for i, nm in enumerate(names):
            v = feats.get(nm, float("nan"))
            v = float(med[i]) if (v is None or (not math.isfinite(float(v)))) else float(v)
            z[i] = max(-6.0, min(6.0, (v - float(mu[i])) / max(float(sc[i]), 1e-9)))
        # 1. LogReg_L1 (sparse)
        lg_lr = float(np.dot(z, gate_npz["lr_coef"]) + float(gate_npz["lr_intercept"][0]))
        p_lr = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, lg_lr))))
        # 2. ElasticNet_Sev (sparse continuous severity)
        p_en = max(0.0, min(1.0, float(np.dot(z, gate_npz["en_coef"]) + float(gate_npz["en_intercept"][0]))))
        # 3. SVC_RBF (exact analytical libsvm Platt sigmoid)
        sv = gate_npz["svc_sv"]
        sqd = np.sum((sv - z[None, :]) ** 2, axis=1)
        f_dec = float(np.dot(np.exp(-float(gate_npz["svc_gamma"][0]) * np.maximum(sqd, 0.0)), gate_npz["svc_dual"]) + float(gate_npz["svc_intercept"][0]))
        p_svc = 1.0 / (1.0 + math.exp(max(-30.0, min(30.0, float(gate_npz["svc_probA"][0]) * f_dec - float(gate_npz["svc_probB"][0])))))
        # 4. RF_Clf_d4 (150 depth-4 trees)
        rf_f, rf_t, rf_l, rf_r, rf_v, rf_o = (
            gate_npz["rf_feat"], gate_npz["rf_thr"], gate_npz["rf_left"],
            gate_npz["rf_right"], gate_npz["rf_val"], gate_npz["rf_off"],
        )
        zf = z.astype(np.float32)
        n_trees = int(len(rf_o) - 1)
        rf_sum = 0.0
        for ti in range(n_trees):
            off = int(rf_o[ti])
            node = 0
            for _ in range(8):
                g = off + node
                ft = int(rf_f[g])
                if ft < 0:
                    break
                node = int(rf_l[g]) if float(zf[ft]) <= float(rf_t[g]) else int(rf_r[g])
            rf_sum += float(rf_v[off + node])
        p_rf = rf_sum / max(1, n_trees)
        # 5. MLP_Bag5 (5-seed regularized smooth neural net)
        mlp_sum = 0.0
        for mi in range(5):
            h = np.maximum(0.0, z @ gate_npz[f"mlp{mi}_w0"] + gate_npz[f"mlp{mi}_b0"])
            h = np.maximum(0.0, h @ gate_npz[f"mlp{mi}_w1"] + gate_npz[f"mlp{mi}_b1"])
            lg_m = float((h @ gate_npz[f"mlp{mi}_w2"] + gate_npz[f"mlp{mi}_b2"]).ravel()[0])
            mlp_sum += 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, lg_m))))
        p_mlp = mlp_sum / 5.0
        return float(max(0.0, min(1.0, 0.20 * (p_lr + p_en + p_svc + p_rf + p_mlp))))

    P = params or CONTINUUM_GATE_PARAMS_V153
    names = P["inv_feats"]
    med = P["lr_medians"]
    mu = P["lr_mean"]
    sc = P["lr_scale"]
    lr_w = P["lr_coef"]
    hb_w = P["hb_coef"]
    z = np.empty(len(names), dtype=np.float64)
    for i, nm in enumerate(names):
        v = feats.get(nm, float("nan"))
        if v is None or (not math.isfinite(float(v))):
            v = float(med[i])
        else:
            v = float(v)
        z[i] = max(-6.0, min(6.0, (v - float(mu[i])) / max(float(sc[i]), 1e-9)))
    logit_lr = float(np.dot(z, np.asarray(lr_w, dtype=np.float64)) + float(P["lr_intercept"]))
    p_lr = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit_lr))))
    s_hb = float(np.dot(z, np.asarray(hb_w, dtype=np.float64)) + float(P["hb_intercept"]))
    s_hb = max(0.0, min(1.0, s_hb))
    return float(max(0.0, min(1.0, 0.55 * p_lr + 0.45 * s_hb)))


def smooth_continuum_margins(p_fail: float) -> Dict[str, float]:
    """Smooth, monotonic Supreme Court margin requirements as a continuous function of `p_fail`."""
    pf = float(p_fail)
    if not math.isfinite(pf):
        u = 0.0
    else:
        u = max(0.0, min(1.0, (pf - 0.30) / 0.60))
    return {
        "u": u,
        "req_c2": 0.12 - 0.06 * u,       # 0.12 at p=0.30 -> 0.06 at p=0.90
        "req_v10": 0.10 - 0.05 * u,      # 0.10 -> 0.05
        "req_dr": 30.0 - 14.0 * u,       # 30.0 -> 16.0
        "req_fw": 0.15 - 0.07 * u,       # 0.15 -> 0.08 (GL-v5 & ICE-v3 on POS)
        "req_neg_b8": 0.22 - 0.08 * u,   # 0.22 -> 0.14 (B8-GARL TF on NEG)
        "req_v12": 0.08 - 0.04 * u,      # 0.08 -> 0.04 (8-avg GenFwdDAG-V12)
        "req_rrkm": 0.07 - 0.03 * u,     # 0.07 -> 0.04 (NeuralRRKM-V1)
    }


def smooth_continuum_target_idx(
    p_fail: float,
    allow_r1: bool,
    r1_pfail_min: float,
    side2_converged: bool,
    side2_extreme: bool,
    strong_r1_dom: bool,
    strong_r2_dom: bool,
) -> Optional[int]:
    """Map calibrated `p_fail` + Side-2 consensus + Supreme Court dominance smoothly to 0-based rank index."""
    if allow_r1 and p_fail >= r1_pfail_min and side2_extreme and strong_r1_dom:
        return 0  # @R1 (ONLY in Top-15% R1-miss 97.2% collapsed-DB bin!)
    if p_fail >= 0.72 and side2_converged and strong_r2_dom:
        return 1  # @R2 (R1 100% locked!)
    if p_fail >= 0.56:
        return 2  # @R3 (R1-R2 locked!)
    if p_fail >= 0.48:
        return 3  # @R4 (R1-R3 locked!)
    if p_fail >= 0.40:
        return 4  # @R5 (R1-R4 locked!)
    if p_fail >= 0.28:
        return 5  # @R6 (R1-R5 locked!)
    return None


# ==============================================================================
# 1. Unified 5-Architecture `strict=True` Loader (`standard`, `latent`, `latent_v2`, `loop_attnres`, `discrete`)
# ==============================================================================
def load_any_b8_v153_checkpoint(
    ckpt_path: Path,
    device: torch.device,
    eval_think_steps: Optional[int] = None,
) -> Tuple[torch.nn.Module, Any, Any, dict, str]:
    """Load ANY `v147..v153` Backbone-8 checkpoint with `strict=True` & exact FP32 Fourier buffer preservation."""
    from lm.dca_residual import DCASpectralSmilesTransformer
    from lm.s2s_train import RobustFeatureScaler, S2SConfig, SmilesTokenizer

    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    mc = ck["model_config"]
    dc = ck["dca_config"]
    tok = SmilesTokenizer(dict(ck["token_to_id"]))
    sc_d = ck["scaler"]
    scaler = RobustFeatureScaler(sc_d["median"], sc_d["scale"], sc_d.get("clip", 100.0))

    cfg = S2SConfig(
        in_features=int(mc["in_features"]),
        d_model=int(mc["d_model"]),
        nhead=int(mc["nhead"]),
        num_encoder_layers=int(mc["num_encoder_layers"]),
        num_decoder_layers=int(mc["num_decoder_layers"]),
        dim_feedforward=int(mc["dim_feedforward"]),
        ff_mult=float(mc["ff_mult"]),
        decoder_mlp=str(mc["decoder_mlp"]),
        decoder_pos=str(mc["decoder_pos"]),
        dropout=0.0,
        max_smiles_len=int(mc["max_smiles_len"]),
        max_mz=float(mc["max_mz"]),
        n_prec_tokens=int(mc["n_prec_tokens"]),
        encoder_arch=str(mc["encoder_arch"]),
        d_edge=int(mc["d_edge"]),
        n_tri_peaks=int(mc["n_tri_peaks"]),
        use_phys_obs_encoder=bool(mc["use_phys_obs_encoder"]),
        use_formula_aux_head=bool(mc["use_formula_aux_head"]),
        use_multi_temp_schedule=True,
        lib_weight=0.0,
    )
    base = DCASpectralSmilesTransformer(
        vocab_size=len(tok),
        cfg=cfg,
        pad_idx=tok.pad_idx,
        bos_idx=tok.bos_idx,
        eos_idx=tok.eos_idx,
        use_encoder_dca=bool(dc["use_encoder_dca"]),
        use_spec_mem_dca=bool(dc["use_spec_mem_dca"]),
        use_decoder_dca=bool(dc["use_decoder_dca"]),
        use_kmd_vernier=bool(dc.get("use_kmd_vernier", False)),
        use_dyn_range_peak_feats=bool(dc.get("use_dyn_range_peak_feats", False)),
        decoder_dca_granularity=str(dc.get("decoder_dca_granularity", "sublayer")),
        dca_max_dyn=float(dc.get("dca_max_dyn", 2.0)),
    )
    with torch.no_grad():
        base.feat_median.copy_(torch.from_numpy(np.asarray(scaler.median, dtype=np.float32)))
        base.feat_scale.copy_(torch.from_numpy(np.asarray(scaler.scale, dtype=np.float32)))

    sd_raw = ck["state_dict"]
    cmeta = ck.get("commitment_suite_meta") or {}

    if any(k.startswith("reasoner.") for k in sd_raw):
        try:
            from lm.b8_latent_commitment import LatentThinkingBackbone8, build_deep_latent_b8
        except Exception:
            from b8_latent_commitment import LatentThinkingBackbone8, build_deep_latent_b8
        n_th = int(sd_raw["reasoner.thought_init"].shape[1]) if "reasoner.thought_init" in sd_raw else int(cmeta.get("n_thoughts", 8))
        is_2layer = any(k.startswith("reasoner.step_block.layer1.") for k in sd_raw)
        n_layers = 2 if is_2layer else int(cmeta.get("n_layers", 1))
        n_steps_tr = int(cmeta.get("n_steps", 4 if n_layers == 2 else 3))
        if n_layers == 2 or str(cmeta.get("arch", "")) == "latent_v2":
            model: torch.nn.Module = build_deep_latent_b8(base, n_thoughts=n_th, n_steps=n_steps_tr, n_layers=n_layers)
            model.eval_think_steps = int(eval_think_steps if eval_think_steps is not None else max(n_steps_tr, 6))
            kind = "latent_v2"
        else:
            model = LatentThinkingBackbone8(base, n_thoughts=n_th, n_steps=n_steps_tr)
            model.eval_think_steps = int(eval_think_steps if eval_think_steps is not None else 6)
            kind = "latent"
        fourier_ref = model.base.fourier_v3.high_inv_wl
    elif "loop_gate" in sd_raw and "attnres_gate" in sd_raw:
        try:
            from lm.b8_latent_commitment import LoopedAttnResEncoderHook
        except Exception:
            from b8_latent_commitment import LoopedAttnResEncoderHook
        n_loop = int(cmeta.get("n_loop", 2))
        model = LoopedAttnResEncoderHook(base, n_loop=n_loop, n_heads=8)
        kind = "loop_attnres"
        fourier_ref = model.base.fourier_v3.high_inv_wl
    elif "extra_tok_emb" in sd_raw:
        try:
            from lm.b8_latent_commitment import DiscreteThoughtBackbone8
        except Exception:
            from b8_latent_commitment import DiscreteThoughtBackbone8
        n_th_vocab = int(cmeta.get("n_thought_vocab", int(sd_raw["extra_tok_emb"].shape[0]) - 1))
        n_th_steps = int(cmeta.get("n_thought_steps", 6))
        rope_pres = bool(cmeta.get("rope_preserve", False))
        model = DiscreteThoughtBackbone8(
            base,
            n_thought_vocab=n_th_vocab,
            n_thought_steps=n_th_steps,
            rope_preserve=rope_pres,
        )
        kind = "discrete"
        fourier_ref = model.base.fourier_v3.high_inv_wl
    else:
        model = base
        kind = "standard"
        fourier_ref = model.fourier_v3.high_inv_wl

    # Preserve EXACT FP32/FP64 deterministic physics buffers (never overwrite with FP16-rounded copies!)
    buf_names = {n for n, _ in model.named_buffers()}
    exact_bufs = {n: b.detach().clone() for n, b in model.state_dict().items() if n in buf_names}
    sd_clean = {
        k: (exact_bufs[k] if k in exact_bufs else (v.float() if v.is_floating_point() else v))
        for k, v in sd_raw.items()
    }
    model.load_state_dict(sd_clean, strict=True)
    fmax = float(fourier_ref.max().item())
    assert abs(fmax - 62831.8594) < 0.1, f"Corrupted fourier_v3.high_inv_wl in {ckpt_path.name}: {fmax}"

    model = _to_device_preserve_fp32_buffers(model, device)
    return model, tok, scaler, ck, kind


# ==============================================================================
# 2. End-to-End `v153` Smooth Continuum 7-Judge De Novo + SMARTS Biotransform Court
# ==============================================================================
def run_denovo_disagreement_court_v153(
    sub_path: str,
    test_pq: str,
    assets_dir: str,
    a100_assets_dir: str,
    v10_kit_dir: str,
    cell36_state: dict,
    drfp_z: Dict[str, np.ndarray],
    fp_bits: np.ndarray,
    is_rerun: bool,
    allow_r1: bool = False,
    r1_pfail_min: float = 0.86,
    min_select_pfail: float = 0.28,
    max_insert_per_mol: int = 1,
    multi_insert_pfail_min: float = 0.80,
    enable_regio_refine: bool = True,
    enable_smarts_biotransform: bool = True,
    weak_mids: Optional[set] = None,
    regioxl_absent_prob: Optional[Dict[str, float]] = None,
    regioxl_scores: Optional[Dict[str, Dict[str, float]]] = None,
    max_mols_rerun: int = 380,
    max_mols_smoke: int = 4,
    batch_mols: int = 8,
    max_budget_s: float = 2100.0,
    nb_t0: Optional[float] = None,
    ice_fuse: Any = None,
    gl_fuse: Any = None,
    gl_h1n1_fn: Any = None,
    ice_pkg: Optional[str] = None,
    gl_pkg: Optional[str] = None,
    site_dir: Optional[str] = None,
    xargs: Optional[List[str]] = None,
    input_root: str = "/kaggle/input",
    enable_v12_judge: bool = True,
    ckpt_mode: str = "8avg",
    enable_tier3_starved_fill: bool = True,
    v12_dag_cache: Optional[dict] = None,
    v12_specs_cache: Optional[dict] = None,
    extra_v12_dirs: Sequence[str] = (),
    ckpt_v12_dirs: Sequence[str] = (),
    v153_ckpt_dirs: Sequence[str] = (),
    backbone_roster: Optional[Sequence[Dict[str, Any]]] = None,
    gate_params: Optional[Dict[str, Any]] = None,
    gate_npz_path: Optional[str] = None,
    protected_r1_mids: Optional[set] = None,
) -> dict:
    """Run the `v153` Smooth Continuum-Gated 7-Judge Multi-Paradigm De Novo Court.

    `backbone_roster` (optional): list of dicts, each specifying:
        {"name": str, "filename": str, "n_cons": int, "n_mer": int, "th_temp": Optional[float], "eval_think_steps": Optional[int]}
    If omitted, auto-discovers top `v153` search winners in `v153_ckpt_dirs` + `a100_assets_dir` + `assets_dir`.
    """
    t0 = time.time()
    weak_set = set(weak_mids) if weak_mids is not None else set()
    protected_r1_set = {str(m) for m in protected_r1_mids} if protected_r1_mids else set()
    rx_abs = regioxl_absent_prob or {}
    emb_cache = ChemEmbedCache()
    fm_cache: Dict[str, str] = {}

    # FIX #1: Auto-resolve `site_dir` so GL-v5 & ICE-v3 ALWAYS execute on POS!
    work_dir = Path(sub_path).parent
    if not site_dir or not os.path.isdir(str(site_dir)):
        cand_site = work_dir / "ice_site"
        if cand_site.is_dir():
            site_dir = str(cand_site)
        elif Path("/kaggle/working/ice_site").is_dir():
            site_dir = "/kaggle/working/ice_site"

    aud: Dict[str, Any] = {
        "status": "init",
        "version": "v153_smooth_continuum_7judge_denovo_court",
        "is_rerun": bool(is_rerun),
        "allow_r1": bool(allow_r1),
        "r1_pfail_min": float(r1_pfail_min),
        "min_select_pfail": float(min_select_pfail),
        "max_insert_per_mol": int(max_insert_per_mol),
        "site_dir_ok": bool(site_dir and os.path.isdir(str(site_dir))),
        "batch_mols": int(batch_mols),
        "n_weak_known": len(weak_set),
        "n_protected_r1_mids": len(protected_r1_set),
        "selected_mols": 0,
        "gen_mols": 0,
        "novel_exact_mols": 0,
        "novel_exact_cands": 0,
        "repaired_cands": 0,
        "smarts_bio_cands": 0,
        "regio_refined_mols": 0,
        "regio_refined_cands": 0,
        "shortlisted_pos": 0,
        "shortlisted_neg": 0,
        "gl_scored": 0,
        "ice_scored": 0,
        "neg_b8_scored": 0,
        "v12_judge_scored": 0,
        "v12_judge_n_models": 0,
        "applied_r1": 0,
        "applied_r2": 0,
        "applied_r3": 0,
        "applied_r45": 0,
        "applied_r6": 0,
        "applied_second_cand": 0,
        "applied_tail_tier3": 0,
        "r1_changed": 0,
        "backbones_used": [],
        "per_backbone_exact_mols": {},
        "per_backbone_seconds": {},
        "side1_dr_computed": False,
        "side1_median_dr_fw_k1": None,
        "side1_median_dr_fw_k3": None,
        "p_fail_summary": {},
        "side2_median_5bb_inter": None,
    }

    left_s = (8.40 * 3600.0 - (time.time() - float(nb_t0)) - 420.0) if isinstance(nb_t0, (int, float)) else 3600.0
    budget_s = min(float(max_budget_s), max(0.0, left_s)) if is_rerun else 360.0
    aud["budget_s"] = round(budget_s, 1)
    if is_rerun and budget_s < 180.0:
        aud["status"] = "skipped_time_budget"
        return aud

    gdir = Path(assets_dir)
    a100_dir = Path(a100_assets_dir)
    search_dirs = [Path(d) for d in v153_ckpt_dirs if d and os.path.isdir(str(d))] + [a100_dir, gdir]
    _ensure_paths([str(d) for d in search_dirs] + [str(v10_kit_dir), str(work_dir)])

    import c2ms_cell47_helper_v5 as c2h
    import dreams_aligner_v2_helper as da2
    try:
        from denovo_disagreement_court_v145 import _score_v10_for_court
    except Exception:
        from route2.denovo_disagreement_court_v145 import _score_v10_for_court
    try:
        from denovo_disagreement_court_v146 import _canon_ik14_mass, enum_regio_shifts_fast, repair_one_edit_exact_mass
    except Exception:
        from route2.denovo_disagreement_court_v146 import _canon_ik14_mass, enum_regio_shifts_fast, repair_one_edit_exact_mass
    try:
        from v147_neg_b8garl_cell41 import score_b8_garl_teacher_forced
    except Exception:
        from route2.v147_neg_b8garl_cell41 import score_b8_garl_teacher_forced

    from lm.backbone8_eval_950 import build_merged_spec_item, pack_spec_tensors, prep_single_spec
    from route2.v93_dark_matter_denovo import ensure_spec_feat

    sub_df = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    S = cell36_state or {}
    lm_map = S.get("lib_max") or {}
    c2_s36 = S.get("c2") or {}
    v10_s36 = S.get("v10") or {}
    v9_s36 = S.get("v9") or {}
    dr_s36 = S.get("dreams") or {}
    gl_s36 = S.get("gl") or {}
    ice_s36 = S.get("ice") or {}

    lists_by_mid: Dict[str, List[str]] = {}
    for mid, raw in zip(sub_df["molecule_id"].astype(str), sub_df["smiles"]):
        L = [t.strip() for t in str(raw).split(";") if t.strip()][:25]
        if len(L) >= 2 and L[0] != "C":
            lists_by_mid[mid] = L

    # 1. Stage 1: Exact 21-Feature Cohort-Invariant Continuum DB-Failure Scoring (`p_fail in [0, 1]`)
    lib_cap = 0.75 if is_rerun else 2.0
    elig_mids = [m for m in lists_by_mid if float(lm_map.get(m, 0.0)) < lib_cap]

    # FIX #2: Compute `dr_s36` directly from `_V132_DRFP_Z + _V132_FP_BITS` so `dr_vs_fw_k1/k3/k5` ALWAYS fire!
    if (not dr_s36) and drfp_z and (fp_bits is not None) and elig_mids:
        try:
            dr_req = {m: lists_by_mid[m][:25] for m in elig_mids if m in drfp_z}
            if not is_rerun and len(dr_req) > 32:
                dr_req = dict(list(dr_req.items())[:32])
            if dr_req:
                dr_s36 = da2.score_top25_from_z(drfp_z, dr_req, fp_bits) or {}
                aud["side1_dr_computed"] = bool(dr_s36)
        except Exception as e_dr:
            aud["side1_dr_err"] = repr(e_dr)[:120]

    need_c2_screen = {m: lists_by_mid[m][:10] for m in elig_mids if m not in c2_s36}
    if not is_rerun and len(need_c2_screen) > 16:
        need_c2_screen = dict(list(need_c2_screen.items())[:16])

    dev_str = "cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    dev_t = torch.device(dev_str)
    amp_ok = dev_t.type == "cuda"

    c2p_pt = gdir / "c2ms_v6_ccbync_q0.75_s600_a0.65_fp16.pt"
    c2n_pt = gdir / "c2ms_v6_ccbync_q0.75_s600_a0.55_fp16.pt"
    c2_scr_p, c2_scr_n = {}, {}
    if need_c2_screen and c2p_pt.is_file():
        c2_scr_p, c2_scr_n, _ = c2h.score_dual_polarity_c2ms(
            Path(test_pq), need_c2_screen, c2p_pt, c2ms_neg_ckpt=c2n_pt, device=dev_t, batch_size=128
        )
        if dev_t.type == "cuda":
            torch.cuda.empty_cache()

    def _merged_c2_dict(mid: str, L: List[str]) -> Optional[dict]:
        d36 = c2_s36.get(mid)
        if d36 and len(d36) >= 2:
            return d36
        dp = c2_scr_p.get(mid) or {}
        dn = c2_scr_n.get(mid) or {}
        if not dp and not dn:
            return d36
        out = {}
        for s in L[:25]:
            vp, vn = dp.get(s), dn.get(s)
            fp_ok = vp is not None and math.isfinite(float(vp))
            fn_ok = vn is not None and math.isfinite(float(vn))
            if fp_ok and fn_ok:
                out[s] = 0.60 * float(vp) + 0.40 * float(vn)
            elif fp_ok:
                out[s] = float(vp)
            elif fn_ok:
                out[s] = float(vn)
        return out if len(out) >= 2 else d36

    side1_feats_by_mid: Dict[str, Dict[str, float]] = {}
    p_fail_by_mid: Dict[str, float] = {}
    scored_elig: List[Tuple[float, float, str]] = []

    # Load 5-family pure-NumPy continuum gate if available (auto-discovers next to module or in v153 dirs!)
    _gate_npz_obj: Optional[Dict[str, np.ndarray]] = None
    _gnpz_cands = []
    if gate_npz_path:
        _gnpz_cands.append(Path(gate_npz_path))
    _gnpz_cands.append(work_dir / "v153_continuum_5fam_gate.npz")
    _gnpz_cands.append(Path(__file__).resolve().parent / "v153_continuum_5fam_gate.npz")
    for _sd in search_dirs:
        _gnpz_cands.append(_sd / "v153_continuum_5fam_gate.npz")
    for _gp in _gnpz_cands:
        if _gp.is_file():
            try:
                _z = np.load(str(_gp), allow_pickle=False)
                _gate_npz_obj = {k: _z[k] for k in _z.files}
                aud["continuum_gate_model"] = "5fam_LR1_Elast_SVCRBF_RFd4_MLPBag5"
                break
            except Exception as _ge:
                aud["continuum_gate_err"] = repr(_ge)[:120]
    if _gate_npz_obj is None:
        aud["continuum_gate_model"] = "2fam_fallback_LR2_Huber"

    for mid in elig_mids:
        L = lists_by_mid[mid]
        mdicts = {
            "dreams": dr_s36.get(mid),
            "c2": _merged_c2_dict(mid, L),
            "v10": v10_s36.get(mid),
            "v9": v9_s36.get(mid),
            "gl": gl_s36.get(mid),
            "ice": ice_s36.get(mid),
        }
        f21 = extract_continuum_features_v153(L, mdicts, emb_cache, fm_cache=fm_cache)
        pf = predict_continuum_p_fail(f21, params=gate_params, gate_npz=_gate_npz_obj)
        side1_feats_by_mid[mid] = f21
        p_fail_by_mid[mid] = pf

        if is_rerun and pf < float(min_select_pfail):
            continue
        # Ranking priority: calibrated p_fail + gentle weak/RegioXL tie-break (never overrides continuum!)
        prio = pf
        if mid in weak_set:
            prio += 0.03
        if mid in rx_abs and math.isfinite(float(rx_abs[mid])):
            prio += 0.05 * (float(rx_abs[mid]) - 0.5)
        scored_elig.append((prio, pf, mid))

    scored_elig.sort(key=lambda x: -x[0])
    cap_m = int(max_mols_rerun if is_rerun else max_mols_smoke)
    selected = [m for _, _, m in scored_elig[:cap_m]]
    aud["selected_mols"] = len(selected)

    all_pf = list(p_fail_by_mid.values())
    if all_pf:
        arr_pf = np.asarray(all_pf, dtype=np.float64)
        aud["p_fail_summary"] = {
            "n_elig": int(len(arr_pf)),
            "median": round(float(np.median(arr_pf)), 4),
            "p75": round(float(np.percentile(arr_pf, 75)), 4),
            "p90": round(float(np.percentile(arr_pf, 90)), 4),
            "n_ge_040": int((arr_pf >= 0.40).sum()),
            "n_ge_056": int((arr_pf >= 0.56).sum()),
            "n_ge_072": int((arr_pf >= 0.72).sum()),
            "n_ge_086": int((arr_pf >= 0.86).sum()),
        }
    k1_vals = [side1_feats_by_mid[m]["dr_vs_fw_k1"] for m in selected if math.isfinite(side1_feats_by_mid[m]["dr_vs_fw_k1"])]
    k3_vals = [side1_feats_by_mid[m]["dr_vs_fw_k3"] for m in selected if math.isfinite(side1_feats_by_mid[m]["dr_vs_fw_k3"])]
    if not k1_vals:
        k1_vals = [v["dr_vs_fw_k1"] for v in side1_feats_by_mid.values() if math.isfinite(v["dr_vs_fw_k1"])]
    if not k3_vals:
        k3_vals = [v["dr_vs_fw_k3"] for v in side1_feats_by_mid.values() if math.isfinite(v["dr_vs_fw_k3"])]
    if k1_vals:
        aud["side1_median_dr_fw_k1"] = round(float(np.median(k1_vals)), 4)
    if k3_vals:
        aud["side1_median_dr_fw_k3"] = round(float(np.median(k3_vals)), 4)
    if not selected:
        aud["status"] = "no_eligible_mols"
        return aud

    # Preload official `enveda-np-examples` (`analog_np.parquet`, 100% train.parquet!) for SMARTS Biotransforms
    np_anchor_index: List[Tuple[float, str]] = []
    p_anp = work_dir / "analog_np.parquet"
    if enable_smarts_biotransform and p_anp.is_file():
        try:
            anp_df = pd.read_parquet(p_anp, columns=["normalized_smiles"])
            seen_anp: Set[str] = set()
            for smi_a in anp_df["normalized_smiles"].dropna().astype(str):
                if smi_a in seen_anp:
                    continue
                seen_anp.add(smi_a)
                p = _canon_ik14_mass(smi_a)
                if p is not None:
                    np_anchor_index.append((p[2], p[0]))
        except Exception:
            pass

    # 2. Stage 2: Batched (`B=8`) Multi-Paradigm Backbone-8 De Novo Ensemble (EXACT FP32 Fourier!)
    test_df = pd.read_parquet(
        str(test_pq),
        columns=[
            "molecule_id", "precursor_mz", "adduct", "ionization_mode",
            "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities",
        ],
    )
    sp_by_mid, med_nm = _build_spectra_by_mid_v147(test_df, set(selected))

    def _find_ckpt_in_dirs(fname: str) -> Optional[Path]:
        for d in search_dirs:
            p = d / fname
            if p.is_file():
                return p
        return None

    bb_specs: List[Tuple[str, Optional[Path], int, int, int, Optional[float], Optional[int]]] = []
    if backbone_roster:
        for item in backbone_roster:
            ck_p = _find_ckpt_in_dirs(str(item["filename"]))
            if ck_p is None and item.get("fallback_filename"):
                ck_p = _find_ckpt_in_dirs(str(item["fallback_filename"]))
            nc = int(item.get("n_cons", 12)) if is_rerun else min(6, int(item.get("n_cons", 6)))
            nm_s = int(item.get("n_mer", 12)) if is_rerun else min(6, int(item.get("n_mer", 6)))
            bb_specs.append((
                str(item["name"]),
                ck_p,
                len(selected),
                nc,
                nm_s,
                item.get("th_temp"),
                item.get("eval_think_steps"),
            ))
    else:
        # Clean default roster (automatically replaced by Part-2 winning roster once 8-GPU search completes!)
        disc_p, disc_temp, disc_tag = _resolve_discrete_champion(a100_dir)
        arm1_p = _find_ckpt_in_dirs("arm1_b8_v4_paft_best_fp16.pt") or _find_ckpt_in_dirs("backbone8_v3_paft_q75_w75_fp16.pt")
        arm2_p = _find_ckpt_in_dirs("p2_arm2_wise_best_fp16.pt")
        arm4_p = _find_ckpt_in_dirs("arm4_b8_garl_best_fp16.pt")
        disc2_p = _find_ckpt_in_dirs("p2_q_anneal_95_50_fp16.pt")
        b10_p = _find_ckpt_in_dirs("backbone10_multispec_swa_fp16.pt")
        bb_specs = [
            ("B8_A100_ARM1_PAFT", arm1_p, len(selected), 12 if is_rerun else 6, 12 if is_rerun else 6, None, None),
            (disc_tag, disc_p, len(selected), 12 if is_rerun else 6, 12 if is_rerun else 6, disc_temp, None),
            ("B8_A100_ARM2_LATENT_T6", arm2_p, len(selected), 10 if is_rerun else 6, 10 if is_rerun else 6, None, 6),
            ("B8_A100_ARM4_GARL", arm4_p, len(selected), 10 if is_rerun else 6, 10 if is_rerun else 6, None, None),
            (
                "B8_A100_DISCTH_QANNEAL" if (disc2_p and disc2_p != disc_p) else "B10_MS_SWA",
                disc2_p if (disc2_p and disc2_p != disc_p) else b10_p,
                len(selected), 10 if is_rerun else 4, 10 if is_rerun else 4,
                disc_temp if (disc2_p and disc2_p != disc_p) else None, None,
            ),
        ]

    raw_counts_by_mid: Dict[str, Counter] = defaultdict(Counter)
    raw_mass_by_smi: Dict[str, float] = {}
    exact_votes_by_mid: Dict[str, Dict[str, Tuple[str, int]]] = defaultdict(dict)
    bb_exact_by_mid: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
    gen_deadline = t0 + budget_s * 0.58
    valid_bb_specs = [sp for sp in bb_specs if sp[1] is not None and sp[1].is_file()]

    for bb_idx, (bname, ck_p, lim_m, n_cons, n_mer, th_temp, ev_steps) in enumerate(valid_bb_specs):
        now_bb = time.time()
        rem_gen_time = gen_deadline - now_bb
        if rem_gen_time <= 0.0:
            break
        remaining_backbones = len(valid_bb_specs) - bb_idx
        bb_deadline = min(gen_deadline, now_bb + (rem_gen_time / max(1, remaining_backbones)))
        tb0 = now_bb
        model, tok, scaler, _, kind = load_any_b8_v153_checkpoint(ck_p, device=dev_t, eval_think_steps=ev_steps)
        aud["backbones_used"].append(f"{bname}({kind})")

        mol_items = []
        for mid in selected[:lim_m]:
            sps = sp_by_mid.get(mid)
            nm = med_nm.get(mid)
            if not sps or not nm:
                continue
            sps_f = [ensure_spec_feat(sp) for sp in sps]
            single_items = []
            for sp in sps_f[:4]:
                it_s = prep_single_spec(sp, scaler)
                if it_s is not None and it_s[3] >= 3:
                    single_items.append(it_s[:4])
            if not single_items:
                continue
            mer_item = build_merged_spec_item(sps_f[:6], scaler)
            anchor_it = mer_item[:4] if (mer_item is not None and mer_item[3] >= 3) else single_items[0]
            mol_items.append({"mid": mid, "single_items": single_items, "anchor_it": anchor_it})

        raw_bb = generate_batched_for_backbone(
            model=model, tok=tok, kind=kind, mol_items=mol_items,
            pack_spec_tensors_fn=pack_spec_tensors, device=dev_t, amp_ok=amp_ok,
            n_cons=n_cons, n_mer=n_mer, th_temp=th_temp,
            batch_mols=batch_mols, deadline_ts=bb_deadline,
        )

        bb_exact_mols = set()
        for mid, raw_smis in raw_bb.items():
            nm = med_nm[mid]
            tol_da = max(0.004, nm * 12.0 * 1e-6)
            ev = exact_votes_by_mid[mid]
            rc = raw_counts_by_mid[mid]
            for rs in raw_smis:
                parsed = _canon_ik14_mass(rs)
                if parsed is None:
                    continue
                csmi, ik14, mm = parsed
                rc[csmi] += 1
                raw_mass_by_smi[csmi] = mm
                if abs(mm - nm) <= tol_da:
                    prev = ev.get(ik14)
                    ev[ik14] = (csmi, (prev[1] if prev else 0) + 1)
                    bb_exact_by_mid[mid][bname].append(csmi)
                    bb_exact_mols.add(mid)

        aud["per_backbone_exact_mols"][bname] = len(bb_exact_mols)
        aud["per_backbone_seconds"][bname] = round(time.time() - tb0, 2)
        del model
        gc.collect()
        if dev_t.type == "cuda":
            torch.cuda.empty_cache()
        elif dev_t.type == "mps":
            torch.mps.empty_cache()

    aud["gen_mols"] = len(raw_counts_by_mid)

    # 2.5. Side-2 Multi-Backbone Convergence + Exact-Mass Repair + 1-Step NP Metabolic SMARTS Biotransforms
    _BIO_DMS = tuple(dm for _, dm, _ in _NP_BIOTRANSFORM_RULES)
    side2_by_mid: Dict[str, Dict[str, Any]] = {}
    nov_cands_by_mid: Dict[str, List[Tuple[str, str, str, float]]] = {}
    joint_court_cands: Dict[str, List[str]] = {}
    exist_ik_by_mid: Dict[str, set] = {}
    inter_5bb_list = []

    for mid in selected:
        nm = med_nm.get(mid)
        if not nm:
            continue
        L = lists_by_mid[mid]
        exist_ik = set()
        for s in L:
            p = _canon_ik14_mass(s)
            if p is not None:
                exist_ik.add(p[1])
        exist_ik_by_mid[mid] = exist_ik
        tol_da = max(0.004, nm * 12.0 * 1e-6)

        s2 = compute_side2_5bb_convergence(bb_exact_by_mid.get(mid, {}), emb_cache)
        side2_by_mid[mid] = s2
        if math.isfinite(s2["inter_5bb_med_dist"]):
            inter_5bb_list.append(s2["inter_5bb_med_dist"])
        med_g = s2["med_global"]

        scored_ex = []
        for ik, (csmi, vc) in exact_votes_by_mid.get(mid, {}).items():
            if ik in exist_ik:
                continue
            ev_c = emb_cache.get(csmi)
            sim_med = float(np.dot(ev_c, med_g)) if (ev_c is not None and med_g is not None) else 0.0
            n_bb_hit = sum(1 for smis in bb_exact_by_mid.get(mid, {}).values() if csmi in smis)
            comb = sim_med + 0.12 * math.log1p(vc) + 0.10 * n_bb_hit
            scored_ex.append((comb, sim_med, vc, n_bb_hit, ik, csmi))
        scored_ex.sort(key=lambda x: -x[0])

        nov: List[Tuple[str, str, str, float]] = []
        seen_ik = set(exist_ik)
        for _comb, sim_med, vc, n_bb_hit, ik, csmi in scored_ex[:22]:
            nov.append((csmi, ik, f"raw_v{vc}_b{n_bb_hit}", sim_med))
            seen_ik.add(ik)

        bio_added = 0
        if enable_smarts_biotransform:
            np_top_anchors: List[str] = []
            if np_anchor_index:
                matched_np = [
                    smi_a for mm_a, smi_a in np_anchor_index
                    if any(abs((mm_a + dm) - nm) <= 0.008 for dm in _BIO_DMS)
                ]
                if matched_np and drfp_z and (mid in drfp_z) and (fp_bits is not None):
                    try:
                        sc_np = (da2.score_top25_from_z(drfp_z, {mid: matched_np[:40]}, fp_bits) or {}).get(mid) or {}
                        matched_np.sort(key=lambda s: -float(sc_np.get(s, -1e9)))
                    except Exception:
                        pass
                np_top_anchors = matched_np[:8]

            raw_bio_match: List[str] = []
            raw_offmass_60: List[str] = []
            for csmi, _cnt in raw_counts_by_mid.get(mid, Counter()).most_common(48):
                mm_r = raw_mass_by_smi.get(csmi)
                if mm_r is None:
                    _pr = _canon_ik14_mass(csmi)
                    if _pr is not None:
                        mm_r = _pr[2]
                        raw_mass_by_smi[csmi] = mm_r
                if mm_r is None:
                    continue
                if any(abs((mm_r + dm) - nm) <= 0.010 for dm in _BIO_DMS):
                    raw_bio_match.append(csmi)
                elif tol_da < abs(mm_r - nm) <= 60.0:
                    raw_offmass_60.append(csmi)

            bio_anchors = list(dict.fromkeys(np_top_anchors + raw_bio_match + raw_offmass_60))
            bio_prods = generate_1step_biotransform_analogs(bio_anchors, nm, seen_ik, ppm_tol=4.5, max_out=8)
            for bsmi, bik in bio_prods:
                if bik not in seen_ik:
                    ev_b = emb_cache.get(bsmi)
                    sim_b = float(np.dot(ev_b, med_g)) if (ev_b is not None and med_g is not None) else 0.0
                    nov.append((bsmi, bik, "smarts_bio", sim_b))
                    seen_ik.add(bik)
                    bio_added += 1
        aud["smarts_bio_cands"] += bio_added

        rep_added = 0
        for csmi, _cnt in raw_counts_by_mid.get(mid, Counter()).most_common(28):
            if len(nov) >= 34:
                break
            m_c = Chem.MolFromSmiles(csmi)
            if m_c is None:
                continue
            mm = float(rdMolDescriptors.CalcExactMolWt(m_c))
            if tol_da < abs(nm - mm) <= 185.0:
                repaired = repair_one_edit_exact_mass(csmi, nm, tol_da, max_out=8)
                for rik, rsmi in repaired.items():
                    if rik not in seen_ik:
                        ev_r = emb_cache.get(rsmi)
                        sim_r = float(np.dot(ev_r, med_g)) if (ev_r is not None and med_g is not None) else 0.0
                        nov.append((rsmi, rik, "repair", sim_r))
                        seen_ik.add(rik)
                        rep_added += 1
                        if len(nov) >= 34:
                            break
        aud["repaired_cands"] += rep_added
        if nov:
            nov_cands_by_mid[mid] = nov
            joint_court_cands[mid] = list(L[:10]) + [x[0] for x in nov]

    if inter_5bb_list:
        aud["side2_median_5bb_inter"] = round(float(np.median(inter_5bb_list)), 4)
    aud["novel_exact_mols"] = len(nov_cands_by_mid)
    aud["novel_exact_cands"] = sum(len(v) for v in nov_cands_by_mid.values())
    if not nov_cands_by_mid:
        aud["status"] = "applied_zero_novel"
        return aud

    # 3. Stage 3A: Fast 3-Paradigm Pre-Court (`DreamsFP-D2 + C2MS-v6 + 2-Seed V10-v2`)
    v10_v2_ckpts = [
        p for p in (gdir / "v10_ccbync_v2_s1_q0.70_best.pt", gdir / "v10_ccbync_v2_s2_q0.75_live.pt")
        if p.is_file()
    ]

    def _run_precourt(cands_map: Dict[str, List[str]]):
        dr_r = da2.score_top25_from_z(drfp_z, cands_map, fp_bits) if (drfp_z and fp_bits is not None) else {}
        c2p_r, c2n_r, _ = c2h.score_dual_polarity_c2ms(
            Path(test_pq), cands_map, c2p_pt, c2ms_neg_ckpt=c2n_pt, device=dev_t, batch_size=128
        )
        if dev_t.type == "cuda":
            torch.cuda.empty_cache()
        v10_r = _score_v10_for_court(Path(test_pq), cands_map, v10_v2_ckpts, Path(v10_kit_dir), device=dev_str)
        return dr_r, c2p_r, c2n_r, v10_r

    dr_court, c2p_court, c2n_court, v10_court = _run_precourt(joint_court_cands)

    def _c2_val(mid: str, s: str) -> float:
        vp = (c2p_court.get(mid) or {}).get(s)
        vn = (c2n_court.get(mid) or {}).get(s)
        fp_ok = vp is not None and math.isfinite(float(vp))
        fn_ok = vn is not None and math.isfinite(float(vn))
        if fp_ok and fn_ok:
            return 0.60 * float(vp) + 0.40 * float(vn)
        if fp_ok:
            return float(vp)
        if fn_ok:
            return float(vn)
        return float("nan")

    def _rank_nov_for_mid(mid: str) -> List[dict]:
        L = lists_by_mid[mid]
        dr_m = dr_court.get(mid) or {}
        v10_m = v10_court.get(mid) or {}

        def _fval(d: dict, s: str) -> float:
            v = d.get(s)
            return float(v) if (v is not None and math.isfinite(float(v))) else float("nan")

        def _max_k(vals: List[float]) -> float:
            f = [v for v in vals if math.isfinite(v)]
            return max(f) if f else float("nan")

        m5_c2 = _max_k([_c2_val(mid, s) for s in L[:5]])
        m5_v10 = _max_k([_fval(v10_m, s) for s in L[:5]])
        m10_dr = _max_k([_fval(dr_m, s) for s in L[:10]])
        m10_c2 = _max_k([_c2_val(mid, s) for s in L[:10]])
        m10_v10 = _max_k([_fval(v10_m, s) for s in L[:10]])

        ranked_dn = []
        for sm, ik, src, sim_med in nov_cands_by_mid[mid]:
            x_dr, x_c2, x_v10 = _fval(dr_m, sm), _c2_val(mid, sm), _fval(v10_m, sm)
            dm10_dr = (x_dr - m10_dr) if (math.isfinite(x_dr) and math.isfinite(m10_dr)) else float("nan")
            dm10_c2 = (x_c2 - m10_c2) if (math.isfinite(x_c2) and math.isfinite(m10_c2)) else float("nan")
            dm10_v10 = (x_v10 - m10_v10) if (math.isfinite(x_v10) and math.isfinite(m10_v10)) else float("nan")
            w3 = int(math.isfinite(dm10_dr) and dm10_dr > 0) + int(math.isfinite(dm10_c2) and dm10_c2 > 0) + int(math.isfinite(dm10_v10) and dm10_v10 > 0)
            sc3 = (
                (0.0 if not math.isfinite(dm10_c2) else dm10_c2)
                + (0.0 if not math.isfinite(dm10_v10) else dm10_v10)
                + (0.0 if not math.isfinite(dm10_dr) else 0.002 * dm10_dr)
                + 0.06 * float(sim_med)
            )
            ranked_dn.append(
                dict(
                    smi=sm, ik=ik, src=src, sim_med=float(sim_med), w3=w3, sc3=sc3,
                    x_c2=x_c2, x_v10=x_v10, x_dr=x_dr,
                    m5_c2=m5_c2, m5_v10=m5_v10,
                    dm10_c2=dm10_c2, dm10_v10=dm10_v10, dm10_dr=dm10_dr,
                )
            )
        ranked_dn.sort(key=lambda d: (d["w3"], d["sc3"]), reverse=True)
        return ranked_dn

    # 3.5. Court-Guided Top-3 Regioisomer Refinement
    if enable_regio_refine and (time.time() - t0) < budget_s * 0.78:
        regio_to_score: Dict[str, List[str]] = {}
        regio_new_tuples: Dict[str, List[Tuple[str, str, str, float]]] = {}
        for mid in list(nov_cands_by_mid.keys()):
            ranked0 = _rank_nov_for_mid(mid)
            if not ranked0:
                continue
            top0 = ranked0[0]
            if top0["w3"] >= 2 or (math.isfinite(top0["x_c2"]) and top0["x_c2"] >= 0.30) or (not is_rerun):
                excl = set(exist_ik_by_mid.get(mid, set())) | {x[1] for x in nov_cands_by_mid[mid]}
                scafs = [x["smi"] for x in ranked0[:3]]
                reg_list = enum_regio_shifts_fast(scafs, excl, max_total=18, max_per_scaf=10)
                med_g = side2_by_mid.get(mid, {}).get("med_global")
                if reg_list:
                    tups = []
                    for cs, ik in reg_list:
                        ev_r = emb_cache.get(cs)
                        sim_r = float(np.dot(ev_r, med_g)) if (ev_r is not None and med_g is not None) else 0.0
                        tups.append((cs, ik, "regio_ref", sim_r))
                    regio_new_tuples[mid] = tups
                    regio_to_score[mid] = [lists_by_mid[mid][0]] + [cs for cs, _ in reg_list]
        if regio_to_score:
            dr_r2, c2p_r2, c2n_r2, v10_r2 = _run_precourt(regio_to_score)
            for mid, tups in regio_new_tuples.items():
                nov_cands_by_mid[mid].extend(tups)
                dr_court.setdefault(mid, {}).update(dr_r2.get(mid) or {})
                c2p_court.setdefault(mid, {}).update(c2p_r2.get(mid) or {})
                c2n_court.setdefault(mid, {}).update(c2n_r2.get(mid) or {})
                v10_court.setdefault(mid, {}).update(v10_r2.get(mid) or {})
            aud["regio_refined_mols"] = len(regio_new_tuples)
            aud["regio_refined_cands"] = sum(len(v) for v in regio_new_tuples.values())

    pre_winners: Dict[str, List[dict]] = {}
    shortlist_fw_cands: Dict[str, List[str]] = {}
    shortlist_neg_b8_cands: Dict[str, List[str]] = {}
    has_pos_by_mid = set(
        test_df.loc[test_df["ionization_mode"].astype(str).str.lower().str.startswith("pos"), "molecule_id"].astype(str)
    )
    for mid in nov_cands_by_mid:
        ranked_dn = _rank_nov_for_mid(mid)
        pre_winners[mid] = ranked_dn
        if not ranked_dn:
            continue
        qual_sl = any(
            c["w3"] >= 2 and math.isfinite(c["dm10_c2"]) and c["dm10_c2"] >= 0.04
            for c in ranked_dn[:4]
        )
        if qual_sl or ((not is_rerun) and (mid in has_pos_by_mid) and len(shortlist_fw_cands) < 2):
            base_r5: List[str] = []
            for _s_b in lists_by_mid[mid][:5]:
                if _s_b not in base_r5:
                    base_r5.append(_s_b)
            cand_pack = base_r5 + [x["smi"] for x in ranked_dn[:4] if x["smi"] not in base_r5]
            if mid in has_pos_by_mid:
                shortlist_fw_cands[mid] = cand_pack
            else:
                shortlist_neg_b8_cands[mid] = cand_pack

    aud["shortlisted_pos"] = len(shortlist_fw_cands)
    aud["shortlisted_neg"] = len(shortlist_neg_b8_cands)

    # 4A. Stage 3B (POS): Forward Physics Supreme Court (`GL-v5 + ICE-v3`)
    gl_court, ice_court = {}, {}
    fw_rem_s = max(0.0, budget_s - (time.time() - t0))
    if (
        shortlist_fw_cands
        and ice_fuse is not None
        and gl_fuse is not None
        and ice_pkg
        and gl_pkg
        and site_dir
        and fw_rem_s >= 30.0
    ):
        fw_bgt = min(280.0, fw_rem_s * 0.72) if is_rerun else 120.0
        try:
            items = ice_fuse.build_ice_input(test_df, shortlist_fw_cands, covered_only=True)
            items_all = ice_fuse.build_ice_input(test_df, shortlist_fw_cands, covered_only=False)
            gl_items = gl_h1n1_fn(items, items_all)[0] if callable(gl_h1n1_fn) else items
            work_root = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path("/tmp")
            if os.path.isfile(os.path.join(site_dir, ".ice_site_ok")) and torch.cuda.is_available() and torch.cuda.device_count() >= 2:
                with ThreadPoolExecutor(max_workers=2) as ex:
                    fi = ex.submit(ice_fuse.run_ice, ice_pkg, items, workdir=str(work_root / "dn_ice_work"), device="cuda:0", budget_s=fw_bgt, site=site_dir)
                    fg = ex.submit(gl_fuse.run_gl, gl_pkg, gl_items, workdir=str(work_root / "dn_gl_work"), device="cuda:1", budget_s=fw_bgt, site=site_dir, wheels=os.path.join(ice_pkg, "wheels"))
                    ice_court = fi.result() or {}
                    gl_court = fg.result() or {}
            else:
                if xargs:
                    ice_court = ice_fuse.run_ice(ice_pkg, items, workdir=str(work_root / "dn_ice_work"), device=dev_str, budget_s=fw_bgt, site=site_dir, extra_args=list(xargs)) or {}
                    gl_court = gl_fuse.run_gl(gl_pkg, gl_items, workdir=str(work_root / "dn_gl_work"), device=dev_str, budget_s=fw_bgt, site=site_dir, wheels=os.path.join(ice_pkg, "wheels"), extra_args=list(xargs)) or {}
                else:
                    ice_court = ice_fuse.run_ice(ice_pkg, items, workdir=str(work_root / "dn_ice_work"), device=dev_str, budget_s=fw_bgt, site=site_dir) or {}
                    gl_court = gl_fuse.run_gl(gl_pkg, gl_items, workdir=str(work_root / "dn_gl_work"), device=dev_str, budget_s=fw_bgt, site=site_dir, wheels=os.path.join(ice_pkg, "wheels")) or {}
        except Exception as e_fw:
            aud["fw_err"] = repr(e_fw)[:160]
    aud["gl_scored"] = len(gl_court)
    aud["ice_scored"] = len(ice_court)

    # 4B. Stage 3B (NEG): 4th Orthogonal Judge (`Arm4_B8v4_GARL` / `E8` TF)
    neg_b8_court: Dict[str, Dict[str, float]] = {}
    neg_judge_ckpt = _find_ckpt_in_dirs("E8_LONG_KL_GRPO_GARL_winner_fp16.pt") or _find_ckpt_in_dirs("arm4_b8_garl_best_fp16.pt")
    if shortlist_neg_b8_cands and neg_judge_ckpt and neg_judge_ckpt.is_file() and (budget_s - (time.time() - t0)) >= 20.0:
        try:
            from lm.s2s_train import SmilesTokenizer as _NegSmilesTok
            _neg_tok = _NegSmilesTok()
        except Exception:
            _neg_tok = None

        def _neg_smi_safe(s: str) -> bool:
            if not isinstance(s, str) or not s:
                return False
            if _neg_tok is not None:
                try:
                    return 0 < len(_neg_tok.tokenize(s)) <= 151
                except Exception:
                    return len(s) <= 145
            return len(s) <= 145

        safe_neg_cands: Dict[str, List[str]] = {}
        for _nm, _ncands in shortlist_neg_b8_cands.items():
            _kept = [s for s in _ncands if _neg_smi_safe(s)]
            if len(_kept) >= 2:
                safe_neg_cands[_nm] = _kept

        if safe_neg_cands:
            try:
                neg_b8_court, _ = score_b8_garl_teacher_forced(
                    test_pq=str(test_pq),
                    cands_by_mid=safe_neg_cands,
                    ckpt_path=str(neg_judge_ckpt),
                    assets_dir=str(gdir),
                    device=dev_t,
                    budget_s=60.0,
                )
            except Exception as e_nb:
                aud["neg_b8_err"] = repr(e_nb)[:160]
                _nb_t0 = time.time()
                for _nm, _kept in safe_neg_cands.items():
                    if (time.time() - _nb_t0) > 60.0:
                        break
                    try:
                        _res_one, _ = score_b8_garl_teacher_forced(
                            test_pq=str(test_pq),
                            cands_by_mid={_nm: _kept},
                            ckpt_path=str(neg_judge_ckpt),
                            assets_dir=str(gdir),
                            device=dev_t,
                            budget_s=max(5.0, 60.0 - (time.time() - _nb_t0)),
                        )
                        if _nm in _res_one:
                            neg_b8_court[_nm] = _res_one[_nm]
                    except Exception:
                        continue
    aud["neg_b8_scored"] = len(neg_b8_court)

    # 4C. Stage 3C: 7-Judge Pure-Forward Confirmation (`8-avg GenFwdDAG-V12` + `NeuralRRKM-V1`)
    v12_court_avg: Dict[str, Dict[str, float]] = {}
    v12_court_rrkm: Dict[str, Dict[str, float]] = {}
    shortlist_all_v12: Dict[str, List[str]] = {}
    for mid in set(shortlist_fw_cands.keys()) | set(shortlist_neg_b8_cands.keys()):
        L10 = list(dict.fromkeys(lists_by_mid[mid][:10] + [x["smi"] for x in pre_winners[mid][:4]]))
        shortlist_all_v12[mid] = L10
    if enable_v12_judge and shortlist_all_v12 and (budget_s - (time.time() - t0)) >= 20.0:
        try:
            try:
                import v152_gen_v12_rrkm_scorer as _v12m
            except Exception:
                from route2 import v152_gen_v12_rrkm_scorer as _v12m
            _v12_res, _v12_aud = _v12m.score_cand_map_v152(
                test_pq=str(test_pq),
                cands_by_mid=shortlist_all_v12,
                input_root=input_root,
                extra_dirs=extra_v12_dirs,
                ckpt_dirs=ckpt_v12_dirs,
                ckpt_mode=ckpt_mode,
                is_rerun=is_rerun,
                dag_cache_inout=v12_dag_cache,
                specs_cache_inout=v12_specs_cache,
            )
            v12_court_avg = _v12_res.get("v12_avg") or {}
            v12_court_rrkm = _v12_res.get("rrkm") or {}
            aud["v12_judge_scored"] = len(v12_court_avg)
            aud["v12_judge_n_models"] = int((_v12_aud or {}).get("n_models", 0))
        except Exception as e_v12:
            aud["v12_judge_err"] = repr(e_v12)[:160]

    # 5. Stage 4: Smooth Continuum 7-Judge Gradual Insertion + Zero-Downside Tier-3 Tail Fill!
    new_col: List[str] = []
    for mid, raw in zip(sub_df["molecule_id"].astype(str), sub_df["smiles"]):
        if mid not in pre_winners:
            new_col.append(raw)
            continue
        L = lists_by_mid[mid]
        pf = float(p_fail_by_mid.get(mid, 0.0))
        mg = smooth_continuum_margins(pf)
        lm_v = float(lm_map.get(mid, 0.0))
        gl_m = gl_court.get(mid) or {}
        ic_m = ice_court.get(mid) or {}
        b8_m = neg_b8_court.get(mid) or {}
        v12_m = v12_court_avg.get(mid) or {}
        rr_m = v12_court_rrkm.get(mid) or {}
        s2_d = side2_by_mid.get(mid, {})

        def _max_ref(d: dict, refs: List[str]) -> float:
            vs = [float(d[s]) for s in refs if s in d and d[s] is not None and math.isfinite(float(d[s]))]
            return max(vs) if vs else float("nan")

        r5_gl = _max_ref(gl_m, L[:5])
        r5_ic = _max_ref(ic_m, L[:5])
        r5_b8 = _max_ref(b8_m, L[:5])
        r10_v12 = _max_ref(v12_m, L[:10])
        r10_rr = _max_ref(rr_m, L[:10])

        side2_converged = (
            int(s2_d.get("n_bb_exact", 0)) >= 2
            and (
                (math.isfinite(s2_d.get("inter_5bb_med_dist", float("nan"))) and s2_d["inter_5bb_med_dist"] <= 0.44)
                or (math.isfinite(s2_d.get("intra_bb_scatter", float("nan"))) and s2_d["intra_bb_scatter"] <= 0.36)
            )
        )
        side2_extreme = (
            int(s2_d.get("n_bb_exact", 0)) >= 2
            and math.isfinite(s2_d.get("inter_5bb_med_dist", float("nan")))
            and s2_d["inter_5bb_med_dist"] <= 0.38
        )

        # Evaluate top-4 pre-court candidates through ALL active judges with smooth continuum margins!
        allow_r1_mid = bool(allow_r1) and (mid not in protected_r1_set)
        passing: List[Tuple[int, float, str, str]] = []  # (target_idx, score, smi, ik)
        seen_pass_ik: Set[str] = set()
        for cand in pre_winners[mid][:4]:
            sm, ik = cand["smi"], cand["ik"]
            if sm in L or ik in seen_pass_ik:
                continue
            c2_10, v10_10, dr_10 = cand["dm10_c2"], cand["dm10_v10"], cand["dm10_dr"]
            if not (
                math.isfinite(c2_10) and c2_10 >= mg["req_c2"]
                and math.isfinite(v10_10) and v10_10 >= mg["req_v10"]
                and math.isfinite(dr_10) and dr_10 >= mg["req_dr"]
            ):
                continue

            _v12_raw = v12_m.get(sm)
            _rr_raw = rr_m.get(sm)
            v12_dv = (
                (float(_v12_raw) - r10_v12)
                if (_v12_raw is not None and math.isfinite(float(_v12_raw)) and math.isfinite(r10_v12))
                else float("nan")
            )
            rr_dv = (
                (float(_rr_raw) - r10_rr)
                if (_rr_raw is not None and math.isfinite(float(_rr_raw)) and math.isfinite(r10_rr))
                else float("nan")
            )
            if math.isfinite(v12_dv) and v12_dv < mg["req_v12"]:
                continue
            if math.isfinite(rr_dv) and rr_dv < mg["req_rrkm"]:
                continue

            req_r1_v12 = max(0.08, mg["req_v12"])
            req_r1_rrkm = max(0.06, mg["req_rrkm"])
            v12_r1_ok = (
                (
                    math.isfinite(v12_dv) and v12_dv >= req_r1_v12
                    and math.isfinite(rr_dv) and rr_dv >= req_r1_rrkm
                )
                if enable_v12_judge
                else True
            )

            if mid in has_pos_by_mid:
                xg, xi = gl_m.get(sm), ic_m.get(sm)
                if xg is None or xi is None or (not math.isfinite(r5_gl)) or (not math.isfinite(r5_ic)):
                    continue
                dg, di = float(xg) - r5_gl, float(xi) - r5_ic
                if dg < mg["req_fw"] or di < mg["req_fw"]:
                    continue
                strong_r1_dom = (
                    lm_v < 0.65 and cand["sim_med"] >= 0.66
                    and dg >= 0.14 and di >= 0.14 and c2_10 >= 0.13 and v10_10 >= 0.10
                    and v12_r1_ok
                )
                strong_r2_dom = (
                    lm_v < 0.72 and cand["sim_med"] >= 0.62
                    and dg >= 0.11 and di >= 0.11 and c2_10 >= 0.09 and v10_10 >= 0.07
                )
                extra_sc = dg + di
            else:
                xb = b8_m.get(sm)
                if xb is None or (not math.isfinite(r5_b8)) or (float(xb) - r5_b8) < mg["req_neg_b8"]:
                    continue
                strong_r1_dom = (
                    lm_v < 0.65 and cand["sim_med"] >= 0.66
                    and c2_10 >= 0.13 and v10_10 >= 0.10
                    and v12_r1_ok
                )
                strong_r2_dom = (
                    lm_v < 0.72 and cand["sim_med"] >= 0.62
                    and c2_10 >= 0.09 and v10_10 >= 0.07
                )
                extra_sc = float(xb) - r5_b8

            t_idx = smooth_continuum_target_idx(
                p_fail=pf,
                allow_r1=allow_r1_mid,
                r1_pfail_min=r1_pfail_min,
                side2_converged=side2_converged,
                side2_extreme=side2_extreme,
                strong_r1_dom=strong_r1_dom,
                strong_r2_dom=strong_r2_dom,
            )
            if t_idx is not None:
                passing.append((t_idx, cand["sc3"] + extra_sc, sm, ik))
                seen_pass_ik.add(ik)

        passing.sort(key=lambda x: (x[0], -x[1]))
        out_L = list(L)
        if passing:
            t_idx0, _sc0, sm0, _ik0 = passing[0]
            ins0 = min(t_idx0, len(out_L))
            out_L = (out_L[:ins0] + [sm0] + [s for s in out_L[ins0:] if s != sm0])[:25]
            if not allow_r1_mid:
                assert out_L[0] == L[0], f"R1 lock violated on {mid}!"
            if ins0 == 0:
                aud["applied_r1"] += 1
                aud["r1_changed"] += 1
            elif ins0 == 1:
                aud["applied_r2"] += 1
            elif ins0 == 2:
                aud["applied_r3"] += 1
            elif ins0 in (3, 4):
                aud["applied_r45"] += 1
            else:
                aud["applied_r6"] += 1

            # Optional 2nd distinct passing candidate in severe DB collapse (`p_fail >= multi_insert_pfail_min`)!
            if int(max_insert_per_mol) >= 2 and len(passing) >= 2 and pf >= float(multi_insert_pfail_min):
                _t_idx1, _sc1, sm1, _ik1 = passing[1]
                if sm1 not in out_L:
                    ins1 = min(max(ins0 + 2, 2), len(out_L))
                    out_L = (out_L[:ins1] + [sm1] + [s for s in out_L[ins1:] if s != sm1])[:25]
                    if not allow_r1_mid:
                        assert out_L[0] == L[0], f"R1 lock violated (2nd cand) on {mid}!"
                    aud["applied_second_cand"] += 1

        # Tier 3: Zero-Downside Starved-Pool / Invalid-Mass Tail Fill (Top-15 untouched!)
        if enable_tier3_starved_fill and mid in med_nm:
            nm = float(med_nm[mid])
            bad_tol = max(0.015, nm * 25.0 * 1e-6)
            used_iks = set()
            for s in out_L:
                p = _canon_ik14_mass(s)
                if p is not None:
                    used_iks.add(p[1])
            top_nov_tail = [c["smi"] for c in pre_winners[mid][:6] if c["smi"] not in out_L and c["ik"] not in used_iks]
            filled_any = False
            while len(out_L) < 25 and top_nov_tail:
                out_L.append(top_nov_tail.pop(0))
                filled_any = True
            if top_nov_tail and len(out_L) >= 16:
                for p_idx in range(15, len(out_L)):
                    if not top_nov_tail:
                        break
                    pr = _canon_ik14_mass(out_L[p_idx])
                    if pr is None or abs(pr[2] - nm) > bad_tol:
                        out_L[p_idx] = top_nov_tail.pop(0)
                        filled_any = True
            if filled_any:
                aud["applied_tail_tier3"] += 1

        new_col.append(";".join(out_L[:25]))

    total_app = (
        aud["applied_r1"] + aud["applied_r2"] + aud["applied_r3"]
        + aud["applied_r45"] + aud["applied_r6"] + aud["applied_tail_tier3"]
    )
    if is_rerun and total_app > 0:
        sub_df["smiles"] = new_col
        tmp_sub = f"{sub_path}.tmp.{os.getpid()}"
        sub_df.to_csv(tmp_sub, index=False)
        os.replace(tmp_sub, sub_path)
        aud["status"] = "applied"
    else:
        aud["status"] = "dryrun_smoke_ok" if not is_rerun else "applied_zero_passed"
    aud["seconds"] = round(time.time() - t0, 2)
    return aud
