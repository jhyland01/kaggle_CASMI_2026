#!/usr/bin/env python3
"""Part-1B Rigorous Multi-Family & Ensemble Benchmark (SVR/SVC, Lasso, ElasticNet, Ridge,
BayesianRidge, Huber, LogReg L1/L2, RandomForest, ExtraTrees, HistGBM + disciplined blends).

Evaluates strictly on the 21 Cohort-Invariant features across THREE leak-free protocols:
  1. 5-Fold Molecule-Grouped CV across ALL N=725 (zero spectrum/molecule leakage)
  2. Blind Zero-Shot Domain Transfer A: Train(expA + ZL)   -> Test(DM-200)
  3. Blind Zero-Shot Domain Transfer B: Train(expA + DM200)-> Test(real Enveda timsTOF ZL-225)
  (All imputers & scalers fit strictly INSIDE each train split!)
"""
from __future__ import annotations
import os

import itertools
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingClassifier, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import BayesianRidge, ElasticNet, HuberRegressor, Lasso, LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

warnings.filterwarnings("ignore")

SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
df = pd.read_parquet(SCR / "part1_emb_median_features.parquet")
P_OLD = json.loads((SCR / "v153_continuum_gate_params.json").read_text())
FEATS = P_OLD["inv_feats"]

X = df[FEATS].to_numpy(dtype=np.float64)
y_bin = df["y_fail_top5"].to_numpy(dtype=np.int64)
y_r1 = df["y_fail_r1"].to_numpy(dtype=np.int64)
y_sev = df["y_sev"].to_numpy(dtype=np.float64)
groups = df["group_id"].to_numpy()
cohorts = df["cohort"].astype(str).to_numpy()

m_dm = cohorts == "dm200"
m_zl = np.char.startswith(cohorts.astype(str), "zl")
m_exp = np.char.startswith(cohorts.astype(str), "expA")


def rec_at_fpr(y: np.ndarray, p: np.ndarray, fpr_cap: float = 0.10) -> float:
    neg = p[y == 0]
    if len(neg) == 0 or (y == 1).sum() == 0:
        return float("nan")
    thr = np.quantile(neg, 1.0 - fpr_cap)
    return float((p[y == 1] >= thr).mean())


def make_pipe(est):
    return Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
        ("est", est),
    ])


MODELS = {
    # Linear / Sparse / Robust
    "LogReg_L2": (make_pipe(LogisticRegression(C=0.20, max_iter=2000)), "clf"),
    "LogReg_L1": (make_pipe(LogisticRegression(penalty="l1", solver="liblinear", C=0.25, max_iter=2000)), "clf"),
    "Ridge_Sev": (make_pipe(Ridge(alpha=40.0)), "reg"),
    "BayesRidge_Sev": (make_pipe(BayesianRidge()), "reg"),
    "Lasso_Sev": (make_pipe(Lasso(alpha=0.015, max_iter=5000)), "reg"),
    "ElasticNet_Sev": (make_pipe(ElasticNet(alpha=0.02, l1_ratio=0.40, max_iter=5000)), "reg"),
    "Huber_Sev": (make_pipe(HuberRegressor(alpha=25.0, max_iter=1000)), "reg"),
    # Kernel SVM / SVR
    "SVC_RBF": (make_pipe(SVC(C=0.6, kernel="rbf", gamma="scale", probability=True, random_state=42)), "clf"),
    "SVR_RBF_Sev": (make_pipe(SVR(C=0.5, epsilon=0.05, kernel="rbf", gamma="scale")), "reg"),
    "SVR_Lin_Sev": (make_pipe(SVR(C=0.15, epsilon=0.05, kernel="linear")), "reg"),
    # Tree ensembles (shallow regularized!)
    "RF_Clf_d4": (make_pipe(RandomForestClassifier(n_estimators=400, max_depth=4, min_samples_leaf=8, random_state=42, n_jobs=-1)), "clf"),
    "RF_Sev_d4": (make_pipe(RandomForestRegressor(n_estimators=400, max_depth=4, min_samples_leaf=8, random_state=42, n_jobs=-1)), "reg"),
    "ET_Clf_d5": (make_pipe(ExtraTreesClassifier(n_estimators=400, max_depth=5, min_samples_leaf=6, random_state=42, n_jobs=-1)), "clf"),
    "ET_Sev_d5": (make_pipe(ExtraTreesRegressor(n_estimators=400, max_depth=5, min_samples_leaf=6, random_state=42, n_jobs=-1)), "reg"),
    "HGB_d2": (make_pipe(HistGradientBoostingClassifier(max_depth=2, max_iter=60, learning_rate=0.05, min_samples_leaf=20, l2_regularization=5.0, random_state=42)), "clf"),
    # Smooth Neural MLP
    "MLP_L2": (make_pipe(MLPClassifier(hidden_layer_sizes=(24, 12), alpha=2.5, max_iter=600, early_stopping=False, random_state=42)), "clf"),
}


def fit_pred(pipe, kind: str, tr: np.ndarray, te: np.ndarray) -> np.ndarray:
    m = clone(pipe)
    if kind == "clf":
        m.fit(X[tr], y_bin[tr])
        p = m.predict_proba(X[te])[:, 1]
    else:
        m.fit(X[tr], y_sev[tr])
        p = np.clip(m.predict(X[te]), 0.0, 1.0)
    return p


gkf = GroupKFold(n_splits=5)
splits = list(gkf.split(X, y_bin, groups))

oof_all = {}
pred_dm = {}
pred_zl = {}

for name, (pipe, kind) in MODELS.items():
    p_oof = np.zeros(len(df), dtype=np.float64)
    for tr, va in splits:
        p_oof[va] = fit_pred(pipe, kind, tr, va)
    oof_all[name] = p_oof
    pred_dm[name] = fit_pred(pipe, kind, ~m_dm, m_dm)
    pred_zl[name] = fit_pred(pipe, kind, ~m_zl, m_zl)


def score_row(name: str, p_oof: np.ndarray, p_dm: np.ndarray, p_zl: np.ndarray) -> dict:
    auc_all = roc_auc_score(y_bin, p_oof)
    br_all = brier_score_loss(y_bin, p_oof)
    rho_all = spearmanr(y_sev, p_oof).statistic
    auc_dm = roc_auc_score(y_bin[m_dm], p_dm)
    br_dm = brier_score_loss(y_bin[m_dm], p_dm)
    r10_dm = rec_at_fpr(y_bin[m_dm], p_dm, 0.10)
    auc_zl = roc_auc_score(y_bin[m_zl], p_zl)
    br_zl = brier_score_loss(y_bin[m_zl], p_zl)
    r10_zl = rec_at_fpr(y_bin[m_zl], p_zl, 0.10)
    mean_blind = 0.5 * (auc_dm + auc_zl)
    mean_brier = 0.5 * (br_dm + br_zl)
    # Top-15% precision for R1-miss (our @R1 unlock zone!)
    q85 = np.quantile(p_oof, 0.85)
    r1_top15 = float(y_r1[p_oof >= q85].mean())
    return dict(
        name=name, auc_all=auc_all, br_all=br_all, rho_all=rho_all,
        auc_dm=auc_dm, r10_dm=r10_dm, br_dm=br_dm,
        auc_zl=auc_zl, r10_zl=r10_zl, br_zl=br_zl,
        mean_blind=mean_blind, mean_brier=mean_brier, r1_top15=r1_top15,
    )


rows = [score_row(k, oof_all[k], pred_dm[k], pred_zl[k]) for k in MODELS]
rows.sort(key=lambda r: -r["mean_blind"])

print("\n=== STANDALONE MODEL FAMILIES (STRICT 21 COHORT-INVARIANT FEATURES, SORTED BY MEAN BLIND-TRANSFER AUROC) ===")
print(f"{'MODEL':18s} | {'BLIND_AVG':9s} {'BR_BLIND':8s} | {'DM200_AUC':9s} {'DM_R10':6s} | {'ZL_AUC':7s} {'ZL_R10':6s} | {'CV_725':7s} {'BR_725':7s} {'RHO':6s} {'R1@15%':6s}")
print("-" * 112)
for r in rows:
    print(
        f"{r['name']:18s} | {r['mean_blind']:9.4f} {r['mean_brier']:8.4f} | "
        f"{r['auc_dm']:9.4f} {r['r10_dm']*100:5.1f}% | "
        f"{r['auc_zl']:7.4f} {r['r10_zl']*100:5.1f}% | "
        f"{r['auc_all']:7.4f} {r['br_all']:7.4f} {r['rho_all']:+.3f} {r['r1_top15']*100:5.1f}%"
    )

# Inspect Lasso/LogReg_L1 sparsity (which features get zeroed?)
p_l1 = clone(MODELS["Lasso_Sev"][0]).fit(X, y_sev)
coefs = p_l1.named_steps["est"].coef_
print("\nLasso_Sev active features (non-zero out of 21):", int((np.abs(coefs) > 1e-6).sum()))
for f, c in sorted(zip(FEATS, coefs), key=lambda x: -abs(x[1])):
    if abs(c) > 1e-6:
        print(f"  {f:20s}: {c:+.4f}")

# Test disciplined, simple equal-weight & family-diverse ensembles (NO overfit meta-weights!)
print("\n=== DISCIPLINED ENSEMBLE COMBINATIONS (EQUAL / SIMPLE WEIGHTS — ZERO TUNING ON TEST!) ===")
COMBOS = {
    "CURRENT_v153 (0.55 LR + 0.45 Huber)": [("LogReg_L2", 0.55), ("Huber_Sev", 0.45)],
    "Lin_Ridge_Huber_Lasso (3-Lin)": [("LogReg_L2", 0.34), ("Ridge_Sev", 0.33), ("Lasso_Sev", 0.33)],
    "Lin + SVR_RBF (2-Fam)": [("LogReg_L2", 0.35), ("Ridge_Sev", 0.30), ("SVR_RBF_Sev", 0.35)],
    "Lin + SVC_RBF (2-Fam)": [("LogReg_L2", 0.35), ("Huber_Sev", 0.30), ("SVC_RBF", 0.35)],
    "Lin + ET_d5 (2-Fam)": [("LogReg_L2", 0.35), ("Ridge_Sev", 0.30), ("ET_Clf_d5", 0.35)],
    "Lin + RF_d4 (2-Fam)": [("LogReg_L2", 0.35), ("Huber_Sev", 0.30), ("RF_Clf_d4", 0.35)],
    "3-Fam (LR + SVR_RBF + ET_d5)": [("LogReg_L2", 0.34), ("SVR_RBF_Sev", 0.33), ("ET_Clf_d5", 0.33)],
    "3-Fam (Ridge + SVC_RBF + ET_Sev)": [("Ridge_Sev", 0.34), ("SVC_RBF", 0.33), ("ET_Sev_d5", 0.33)],
    "4-Fam (LR + Lasso + SVR_RBF + ET)": [("LogReg_L2", 0.25), ("Lasso_Sev", 0.25), ("SVR_RBF_Sev", 0.25), ("ET_Clf_d5", 0.25)],
    "4-Fam (Ridge + Huber + SVC_RBF + RF)": [("Ridge_Sev", 0.25), ("Huber_Sev", 0.25), ("SVC_RBF", 0.25), ("RF_Clf_d4", 0.25)],
    "5-Fam ALL (LR+Lasso+SVR+ET+MLP)": [("LogReg_L2", 0.20), ("Lasso_Sev", 0.20), ("SVR_RBF_Sev", 0.20), ("ET_Clf_d5", 0.20), ("MLP_L2", 0.20)],
    "Pure-NumPy-Easy (LR+Lasso+SVR_RBF)": [("LogReg_L2", 0.30), ("Lasso_Sev", 0.35), ("SVR_RBF_Sev", 0.35)],
    "Pure-NumPy-Easy (LR+Elastic+SVR_RBF)": [("LogReg_L2", 0.30), ("ElasticNet_Sev", 0.35), ("SVR_RBF_Sev", 0.35)],
}

crows = []
for cname, parts in COMBOS.items():
    p_o = sum(w * oof_all[m] for m, w in parts)
    p_d = sum(w * pred_dm[m] for m, w in parts)
    p_z = sum(w * pred_zl[m] for m, w in parts)
    crows.append(score_row(cname, p_o, p_d, p_z))

crows.sort(key=lambda r: -r["mean_blind"])
print(f"{'ENSEMBLE':38s} | {'BLIND_AVG':9s} {'BR_BLIND':8s} | {'DM200_AUC':9s} {'DM_R10':6s} | {'ZL_AUC':7s} {'ZL_R10':6s} | {'CV_725':7s} {'BR_725':7s} {'RHO':6s} {'R1@15%':6s}")
print("-" * 132)
for r in crows:
    print(
        f"{r['name']:38s} | {r['mean_blind']:9.4f} {r['mean_brier']:8.4f} | "
        f"{r['auc_dm']:9.4f} {r['r10_dm']*100:5.1f}% | "
        f"{r['auc_zl']:7.4f} {r['r10_zl']*100:5.1f}% | "
        f"{r['auc_all']:7.4f} {r['br_all']:7.4f} {r['rho_all']:+.3f} {r['r1_top15']*100:5.1f}%"
    )

# Also check pairwise correlation between top families on OOF to verify genuine diversity
print("\n=== PAIRWISE SPEARMAN CORRELATION BETWEEN MODEL FAMILIES (OOF ALL-725) ===")
fams = ["LogReg_L2", "Lasso_Sev", "Ridge_Sev", "SVR_RBF_Sev", "SVC_RBF", "ET_Clf_d5", "RF_Clf_d4", "MLP_L2"]
print(f"{'':13s} " + " ".join(f"{f[:8]:>8s}" for f in fams))
for f1 in fams:
    vals = [spearmanr(oof_all[f1], oof_all[f2]).statistic for f2 in fams]
    print(f"{f1:13s} " + " ".join(f"{v:8.3f}" for v in vals))
PY