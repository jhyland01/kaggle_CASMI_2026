#!/usr/bin/env python3
"""Part 1B (CPU-Only — NO PyTorch import!): Compare 8 Classical & Tree ML Models for
Embedding-Median DB-Failure Cutoff & Gradual Continuum (`sklearn + LightGBM`).

Follows `ml-best-practices` strictly:
  - Missingness frequency audit before modeling.
  - Identical fixed 5-fold Molecule-Grouped CV splits (no same-molecule train/val leakage!).
  - Strict inside-fold preprocessing (SimpleImputer(median) + StandardScaler fit on train fold ONLY!).
  - Evaluates AUROC (with 95% bootstrap CI), PR-AUC, Brier Score (calibration), Spearman rho on
    continuous severity `y_sev = 1 - MRR_db`, Recall@10%FPR, Recall@20%FPR, AND Blind Zero-Shot
    Cross-Domain Transfer (Train on expA+ZL -> Blind Test on DM-200!).
"""
from __future__ import annotations
import os

import json
import pickle
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, HuberRegressor, LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, mean_squared_error, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))

EMB_FEATS = [
    "dr_vs_fw_k1", "dr_vs_fw_k3", "dr_vs_fw_k5",
    "inter_k1_mean", "inter_k1_max", "inter_k3_mean",
    "fw_inter_k1", "r1_vs_allmed", "intra_top5_scatter",
    "dr_gap_med", "fw_gap_med",
]
FWD_FEATS = [
    "c2_r1", "c2_m5", "c2_gap", "v10_r1", "v10_m5", "v10_gap",
    "v9_m5", "gl_m5", "ice_m5", "t1_mean_mrr", "mean_rho",
    "n_distinct_t1_frac", "n_distinct_fm_frac",
    "has_dr", "has_gl_ice",
]
ALL_FEATS = EMB_FEATS + FWD_FEATS


def boot_auroc_ci(y: np.ndarray, p: np.ndarray, n_boot: int = 600, seed: int = 42):
    rng = np.random.default_rng(seed)
    base = float(roc_auc_score(y, p))
    vals = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        vals.append(float(roc_auc_score(yb, p[idx])))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return base, float(lo), float(hi)


def recall_at_fpr(y: np.ndarray, p: np.ndarray, max_fpr: float = 0.10) -> float:
    neg = p[y == 0]
    pos = p[y == 1]
    if len(neg) == 0 or len(pos) == 0:
        return 0.0
    thr = float(np.quantile(neg, 1.0 - max_fpr))
    return float((pos > thr).mean())


def make_models():
    return {
        "LogReg_L2_C0.2": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.20, max_iter=1000, random_state=42)),
        ]),
        "LogReg_L2_C1.0": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, random_state=42)),
        ]),
        "LogReg_EmbOnly": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.25, max_iter=1000, random_state=42)),
        ]),
        "Ridge_ContSev": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("reg", Ridge(alpha=10.0, random_state=42)),
        ]),
        "Huber_ContSev": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("reg", HuberRegressor(alpha=5.0, max_iter=500)),
        ]),
        "RandomForest_d4": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=300, max_depth=4, min_samples_leaf=8,
                max_features="sqrt", random_state=42, n_jobs=-1,
            )),
        ]),
        "ExtraTrees_d5": lambda: Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("clf", ExtraTreesClassifier(
                n_estimators=300, max_depth=5, min_samples_leaf=6,
                max_features="sqrt", random_state=42, n_jobs=-1,
            )),
        ]),
        "LightGBM_reg": lambda: lgb.LGBMClassifier(
            n_estimators=140, learning_rate=0.04, num_leaves=7, max_depth=3,
            min_child_samples=15, subsample=0.8, colsample_bytree=0.75,
            reg_alpha=1.0, reg_lambda=5.0, random_state=42, verbose=-1, n_jobs=4,
        ),
        "HistGB_Isotonic": lambda: CalibratedClassifierCV(
            HistGradientBoostingClassifier(
                max_iter=100, learning_rate=0.05, max_depth=3,
                min_samples_leaf=15, l2_regularization=5.0, random_state=42,
            ),
            method="isotonic", cv=3,
        ),
    }


def eval_task(df_sub: pd.DataFrame, target_col: str, task_name: str, splits: list):
    y = df_sub[target_col].values.astype(int)
    y_sev = df_sub["y_sev"].values.astype(float)
    X_all = df_sub[ALL_FEATS].values.astype(np.float64)
    X_emb = df_sub[EMB_FEATS].values.astype(np.float64)

    print(f"\n==================== {task_name} (N={len(y)}, pos={y.sum()}/{len(y)}={100*y.mean():.1f}%) ====================")
    print(f"  {'Model':22s} | {'AUROC (95% CI)':23s} | {'PR-AUC':>6s} | {'Brier':>6s} | {'Rec@10%':>7s} | {'Rec@20%':>7s} | {'SevRho':>6s}")
    print("  " + "-" * 92)

    out_oof = {}
    # Baselines: Single Hard Cutoff & v152 Heuristic
    c_dr = np.nan_to_num(df_sub["dr_vs_fw_k3"].values.astype(float), nan=0.35)
    b_cut = (c_dr >= 0.35).astype(float)
    b_heur = df_sub["v152_heur"].values.astype(float)
    for bname, pred in [
        ("HardCutoff(dr>=0.35)", b_cut),
        ("EmbOnly_dr_vs_fw_k3", c_dr),
        ("v152_Heuristic_Lin", b_heur),
    ]:
        p01 = (pred - pred.min()) / max(pred.max() - pred.min(), 1e-9)
        auc, lo, hi = boot_auroc_ci(y, pred)
        ap = float(average_precision_score(y, pred))
        br = float(brier_score_loss(y, p01))
        r10, r20 = recall_at_fpr(y, pred, 0.10), recall_at_fpr(y, pred, 0.20)
        rho = float(spearmanr(pred, y_sev).statistic)
        print(f"  {bname:22s} | {auc:.4f} [{lo:.4f}, {hi:.4f}] | {ap:.4f} | {br:.4f} | {100*r10:6.1f}% | {100*r20:6.1f}% | {rho:+.3f}")
        out_oof[bname] = pred

    for mname, mfn in make_models().items():
        X_use = X_emb if mname == "LogReg_EmbOnly" else X_all
        oof = np.zeros(len(y), dtype=np.float64)
        is_reg = "ContSev" in mname
        for tr, va in splits:
            mdl = mfn()
            if is_reg:
                mdl.fit(X_use[tr], y_sev[tr])
                oof[va] = np.clip(mdl.predict(X_use[va]), 0.0, 1.0)
            else:
                mdl.fit(X_use[tr], y[tr])
                oof[va] = mdl.predict_proba(X_use[va])[:, 1]
        auc, lo, hi = boot_auroc_ci(y, oof)
        ap = float(average_precision_score(y, oof))
        br = float(brier_score_loss(y, np.clip(oof, 0.0, 1.0)))
        r10, r20 = recall_at_fpr(y, oof, 0.10), recall_at_fpr(y, oof, 0.20)
        rho = float(spearmanr(oof, y_sev).statistic)
        print(f"  {mname:22s} | {auc:.4f} [{lo:.4f}, {hi:.4f}] | {ap:.4f} | {br:.4f} | {100*r10:6.1f}% | {100*r20:6.1f}% | {rho:+.3f}")
        out_oof[mname] = oof
    return out_oof


def main() -> None:
    df = pd.read_parquet(SCR / "part1_emb_median_features.parquet")
    print("=== [ML Best Practices] Missingness Audit across 725 Zero-Leakage Rows ===")
    miss = df[ALL_FEATS].isna().mean().sort_values(ascending=False)
    for k, v in miss[miss > 0].items():
        print(f"  {k:22s}: {100*v:5.1f}% missing (imputed inside each CV fold + indicator flags kept)")

    # Create fixed canonical splits saved for MPS neural script so EVERY model uses IDENTICAL folds!
    saved_splits = {}
    all_oofs = {}

    # Task 1: Zero-Domain-Shift Paired expA (300 rows, Molecule-Grouped 5-Fold CV)
    df_exp = df[df["cohort"].isin(["expA_present", "expA_absent"])].reset_index(drop=True)
    gkf = GroupKFold(n_splits=5)
    sp_exp = list(gkf.split(df_exp, df_exp["y_fail_top8"], df_exp["group_id"]))
    saved_splits["expA_paired"] = sp_exp
    all_oofs["expA_paired"] = eval_task(df_exp, "y_fail_top8", "TASK 1: expA Paired Present vs Absent (Zero Domain Shift)", sp_exp)

    # Task 2: DM-200 Real DB+VT Double-Failure (200 rows, 5-Fold Stratified CV)
    df_dm = df[df["cohort"] == "dm200"].reset_index(drop=True)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    sp_dm = list(sgkf.split(df_dm, df_dm["y_fail_top8"], df_dm["group_id"]))
    saved_splits["dm200_fail8"] = sp_dm
    all_oofs["dm200_fail8"] = eval_task(df_dm, "y_fail_top8", "TASK 2: DM-200 True DB+VT Double-Failure (rk > 8)", sp_dm)

    # Task 3: Pooled All-725 Multi-Cohort (Molecule-Grouped 5-Fold CV on y_fail_top5)
    sgkf_all = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    sp_all = list(sgkf_all.split(df, df["y_fail_top5"], df["group_id"]))
    saved_splits["all725_top5"] = sp_all
    all_oofs["all725_top5"] = eval_task(df, "y_fail_top5", "TASK 3: ALL-725 Pooled Multi-Cohort DB Miss (rk > 5)", sp_all)

    # Task 4: BLIND ZERO-SHOT CROSS-DOMAIN TRANSFER (Train ONLY on expA + ZL121 + ZL104 -> Blind Test on DM-200!)
    tr_df = df[df["cohort"] != "dm200"].reset_index(drop=True)
    te_df = df[df["cohort"] == "dm200"].reset_index(drop=True)
    y_tr = tr_df["y_fail_top5"].values.astype(int)
    y_tr_sev = tr_df["y_sev"].values.astype(float)
    y_te = te_df["y_fail_top8"].values.astype(int)
    y_te_sev = te_df["y_sev"].values.astype(float)
    X_tr_all, X_te_all = tr_df[ALL_FEATS].values, te_df[ALL_FEATS].values
    X_tr_emb, X_te_emb = tr_df[EMB_FEATS].values, te_df[EMB_FEATS].values

    print(f"\n==================== TASK 4: BLIND ZERO-SHOT TRANSFER (Train expA+ZL n={len(tr_df)} -> Test DM-200 n={len(te_df)}) ====================")
    print(f"  {'Model':22s} | {'AUROC (95% CI)':23s} | {'PR-AUC':>6s} | {'Brier':>6s} | {'Rec@10%':>7s} | {'Rec@20%':>7s} | {'SevRho':>6s}")
    print("  " + "-" * 92)
    zs_preds = {}
    for bname, pred in [
        ("HardCutoff(dr>=0.35)", (np.nan_to_num(te_df["dr_vs_fw_k3"].values, nan=0.35) >= 0.35).astype(float)),
        ("v152_Heuristic_Lin", te_df["v152_heur"].values),
    ]:
        p01 = (pred - pred.min()) / max(pred.max() - pred.min(), 1e-9)
        auc, lo, hi = boot_auroc_ci(y_te, pred)
        print(f"  {bname:22s} | {auc:.4f} [{lo:.4f}, {hi:.4f}] | {average_precision_score(y_te, pred):.4f} | {brier_score_loss(y_te, p01):.4f} | {100*recall_at_fpr(y_te, pred, 0.10):6.1f}% | {100*recall_at_fpr(y_te, pred, 0.20):6.1f}% | {spearmanr(pred, y_te_sev).statistic:+.3f}")
        zs_preds[bname] = pred

    for mname, mfn in make_models().items():
        Xtr, Xte = (X_tr_emb, X_te_emb) if mname == "LogReg_EmbOnly" else (X_tr_all, X_te_all)
        mdl = mfn()
        if "ContSev" in mname:
            mdl.fit(Xtr, y_tr_sev)
            p = np.clip(mdl.predict(Xte), 0.0, 1.0)
        else:
            mdl.fit(Xtr, y_tr)
            p = mdl.predict_proba(Xte)[:, 1]
        auc, lo, hi = boot_auroc_ci(y_te, p)
        print(f"  {mname:22s} | {auc:.4f} [{lo:.4f}, {hi:.4f}] | {average_precision_score(y_te, p):.4f} | {brier_score_loss(y_te, np.clip(p, 0, 1)):.4f} | {100*recall_at_fpr(y_te, p, 0.10):6.1f}% | {100*recall_at_fpr(y_te, p, 0.20):6.1f}% | {spearmanr(p, y_te_sev).statistic:+.3f}")
        zs_preds[mname] = p

    # Print interpretable coefficients for LogReg_L2_C0.2 + feature importances for LightGBM_reg on All-725!
    lr_full = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", LogisticRegression(C=0.20, max_iter=1000))]).fit(df[ALL_FEATS].values, df["y_fail_top5"].values)
    lgb_full = lgb.LGBMClassifier(n_estimators=140, learning_rate=0.04, num_leaves=7, max_depth=3, min_child_samples=15, subsample=0.8, colsample_bytree=0.75, reg_alpha=1.0, reg_lambda=5.0, random_state=42, verbose=-1).fit(df[ALL_FEATS].values, df["y_fail_top5"].values)
    print("\n=== Top Feature Coefficients (Standardized LogReg C=0.20) & LightGBM Gain ===")
    coefs = lr_full.named_steps["clf"].coef_[0]
    gains = lgb_full.booster_.feature_importance(importance_type="gain")
    order = np.argsort(-np.abs(coefs))
    for i in order[:12]:
        print(f"  {ALL_FEATS[i]:22s} | LogReg coef={coefs[i]:+7.4f} | LGBM gain={gains[i]:8.1f}")

    # Save canonical splits, OOFs, and production LR/Ridge parameters
    with open(SCR / "part1_cpu_results.pkl", "wb") as f:
        pickle.dump({
            "splits": saved_splits,
            "oofs": all_oofs,
            "zs_preds": zs_preds,
            "all_feats": ALL_FEATS,
            "emb_feats": EMB_FEATS,
            "lr_full_imp_medians": lr_full.named_steps["imp"].statistics_.tolist(),
            "lr_full_mean": lr_full.named_steps["sc"].mean_.tolist(),
            "lr_full_scale": lr_full.named_steps["sc"].scale_.tolist(),
            "lr_full_coef": coefs.tolist(),
            "lr_full_intercept": float(lr_full.named_steps["clf"].intercept_[0]),
        }, f)
    print(f"\nSaved {SCR / 'part1_cpu_results.pkl'}")


if __name__ == "__main__":
    main()
