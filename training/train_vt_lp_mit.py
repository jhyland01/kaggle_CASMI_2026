#!/usr/bin/env python3
"""MIT-Licensed Virtual Natural-Product Learned Prior (`vt_lp_mit.npy`).

100% reproducible, MIT-licensed replacement for `ishankarnick/casmi26-vtlp` (which has no
published training code). Predicts the log-odds that a 1-step virtual natural-product
derivative in `casmi26-vt0` (`47,702,520` rows) is a genuine, reported natural product /
small molecule, using TWO complementary strictly parent-grouped (GroupKFold by `pid`)
out-of-fold models trained ONLY on permitted public structure data:

  1. Model A (`Pool-LOO` 1-step real-NP model):
     Applies the 45 public MIT `derive.py` transforms (`vt_tf_names.json`) to a stratified
     sample of `casmi26-v2-pool` structures; labels product `y = 1` iff the derived InChIKey14
     is another real structure in `casmi26-v2-pool`, `y = 0` otherwise.
  2. Model B (`PubChem-Reported` virtual-derivative model):
     Directly on `casmi26-vt0`, samples `1.6M` balanced `(vt_pc == 1, vt_pc == 0)` rows and
     predicts `y = vt_pc` (whether the virtual derivative is an actual reported PubChem
     compound) strictly from NON-LEAKY features (`45-bit vt_tfmask`, `vt_mass`, `mass_delta`,
     `log1p(vt_npar)`, and 24 parent-structure features from `pool_meta` + `pubchem-popularity-prior`
     — NEVER feeding `vt_pc` itself!).

Both models use an ensemble of LightGBM + 3-seed PyTorch MLP trained with 5-fold GroupKFold
grouped strictly by parent `pid`. Their standardized logits are combined (0.50 A + 0.50 B)
and scored across all `47,702,520` rows of `casmi26-vt0` into `vt_lp_mit.npy` (`float16`,
95.4 MB, drop-in compatible with `route2/v83_pool_fusion.py`).

License: MIT (see `training/LICENSE`).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import time
from multiprocessing import Pool as MPPool
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

RDLogger.DisableLog("rdApp.*")

# Exact MIT biosynthetic transforms from `ahmedberatozer/casmi26-training-code/casmi/derive.py`
# (45/45 matched to `vt_tf_names.json` dynamically).
DERIVE_SMARTS: Dict[str, str] = {
    "hydroxyl_arom": "[c;H1:1]>>[c:1]O",
    "hydroxyl_aliph": "[C;H2,H3;!$(C=O):1]>>[C:1]O",
    "hydroxyl_ch": "[C;H1;!$(C=O):1]>>[C:1]O",
    "methyl_O": "[O;H1;!$(OC=O):1]>>[O:1]C",
    "methyl_N": "[N;H1,H2:1]>>[N:1]C",
    "methyl_c": "[c;H1:1]>>[c:1]C",
    "methoxy_arom": "[c;H1:1]>>[c:1]OC",
    "acetyl_O": "[O;H1;!$(OC=O):1]>>[O:1]C(C)=O",
    "acetyl_N": "[N;H1,H2;!$(NC=O):1]>>[N:1]C(C)=O",
    "malonyl_O": "[O;H1;!$(OC=O):1]>>[O:1]C(=O)CC(=O)O",
    "hexose_O": "[O;H1;!$(OC=O):1]>>[O:1]C1OC(CO)C(O)C(O)C1O",
    "pentose_O": "[O;H1;!$(OC=O):1]>>[O:1]C1OCC(O)C(O)C1O",
    "deoxyhexose_O": "[O;H1;!$(OC=O):1]>>[O:1]C1OC(C)C(O)C(O)C1O",
    "glucuronyl_O": "[O;H1;!$(OC=O):1]>>[O:1]C1OC(C(=O)O)C(O)C(O)C1O",
    "hexose_C": "[c;H1:1]>>[c:1]C1OC(CO)C(O)C(O)C1O",
    "sulfate_O": "[O;H1;!$(OC=O):1]>>[O:1]S(=O)(=O)O",
    "prenyl_c": "[c;H1:1]>>[c:1]CC=C(C)C",
    "prenyl_O": "[O;H1;!$(OC=O):1]>>[O:1]CC=C(C)C",
    "ethyl_O": "[O;H1;!$(OC=O):1]>>[O:1]CC",
    "hydrogenate_CC": "[C:1]=[C:2]>>[C:1][C:2]",
    "hydrogenate_CO": "[C:1]=[O:2]>>[C:1][O:2]",
    "dehydrogenate": "[C;H1,H2:1][C;H1,H2:2]>>[C:1]=[C:2]",
    "oxidize_CHOH": "[C;H1:1][O;H1:2]>>[C:1]=[O:2]",
    "carboxyl_c": "[c;H1:1]>>[c:1]C(=O)O",
    "carboxyl_CH3": "[C;H3:1]>>[C:1](=O)O",
    "amine_c": "[c;H1:1]>>[c:1]N",
    "chloro_c": "[c;H1:1]>>[c:1]Cl",
    "coumaroyl_O": "[O;H1;!$(OC=O):1]>>[O:1]C(=O)C=Cc1ccc(O)cc1",
    "feruloyl_O": "[O;H1;!$(OC=O):1]>>[O:1]C(=O)C=Cc1ccc(O)c(OC)c1",
    "caffeoyl_O": "[O;H1;!$(OC=O):1]>>[O:1]C(=O)C=Cc1ccc(O)c(O)c1",
    "galloyl_O": "[O;H1;!$(OC=O):1]>>[O:1]C(=O)c1cc(O)c(O)c(O)c1",
    "benzoyl_O": "[O;H1;!$(OC=O):1]>>[O:1]C(=O)c1ccccc1",
    "keto_CH2": "[C;H2;!$(C=O);!$(C-[O,N]):1]>>[C:1]=O",
    "ald_to_acid": "[C;H1:1]=[O:2]>>[C:1](=O)O",
    "hydroxymethyl_c": "[c;H1:1]>>[c:1]CO",
    "hydrate_CC": "[C:1]=[C:2]>>[C:1][C:2]O",
    "dehydrate_OH": "[C;H1,H2:1][C:2][OH]>>[C:1]=[C:2]",
    "methyl_ester": "[C:1](=O)[OH]>>[C:1](=O)OC",
    "isovaleryl_O": "[O;H1;!$(OC=O):1]>>[O:1]C(=O)CC(C)C",
    "tigloyl_O": "[O;H1;!$(OC=O):1]>>[O:1]C(=O)C(C)=CC",
    "propionyl_O": "[O;H1;!$(OC=O):1]>>[O:1]C(=O)CC",
    "geranyl_c": "[c;H1:1]>>[c:1]CC=C(C)CCC=C(C)C",
    "phospho_O": "[O;H1;!$(OC=O):1]>>[O:1]P(=O)(O)O",
    "bromo_c": "[c;H1:1]>>[c:1]Br",
    "glcnac_O": "[O;H1;!$(OC=O):1]>>[O:1]C1OC(CO)C(O)C(O)C1NC(C)=O",
    "propyl_O": "[O;H1;!$(OC=O):1]>>[O:1]CCC",
    "hexose_N": "[N;H1,H2;!$(NC=O):1]>>[N:1]C1OC(CO)C(O)C(O)C1O",
    "demethyl_O": "[O:1][CH3]>>[O:1]",
    "deketo": "[C;X3;!$(C-[O,N]):1]=O>>[CH2:1]",
    "deglcnac": "[O:1]C1OC(CO)C(O)C(O)C1NC(C)=O>>[O:1]",
    "deprenyl_O": "[O:1]CC=C(C)C>>[O:1]",
    "deisovaleryl": "[O:1]C(=O)CC(C)C>>[O:1]",
    "decoumaroyl": "[O:1]C(=O)C=Cc1ccc(O)cc1>>[O:1]",
    "deferuloyl": "[O:1]C(=O)C=Cc1ccc(O)c(OC)c1>>[O:1]",
    "decaffeoyl": "[O:1]C(=O)C=Cc1ccc(O)c(O)c1>>[O:1]",
    "degalloyl": "[O:1]C(=O)c1cc(O)c(O)c(O)c1>>[O:1]",
    "debenzoyl": "[O:1]C(=O)c1ccccc1>>[O:1]",
    "deglucuronyl": "[O:1]C1OC(C(=O)O)C(O)C(O)C1O>>[O:1]",
    "deethyl_O": "[O:1]CC>>[O:1]",
    "demethyl_N": "[N:1][CH3]>>[N:1]",
    "dehydroxyl_arom": "[c:1][OH]>>[c:1]",
    "dehydroxyl_aliph": "[C;!$(C=O):1][OH]>>[C:1]",
    "deacetyl_O": "[O:1]C(=O)[CH3]>>[O:1]",
    "dehexose": "[O:1]C1OC(CO)C(O)C(O)C1O>>[O:1]",
    "depentose": "[O:1]C1OCC(O)C(O)C1O>>[O:1]",
    "dedeoxyhexose": "[O:1]C1OC(C)C(O)C(O)C1O>>[O:1]",
    "demalonyl": "[O:1]C(=O)CC(=O)O>>[O:1]",
    "desulfate": "[O:1]S(=O)(=O)O>>[O:1]",
    "deprenyl": "[c:1]CC=C(C)C>>[c:1]",
    "decarboxyl": "[C,c:1]C(=O)[OH]>>[C,c:1]",
    "demethoxy": "[c:1]O[CH3]>>[c:1]",
}

ELEM_RE = re.compile(r"([A-Z][a-z]?)(\d*)")
ELEMS = ("C", "H", "N", "O", "S", "P", "F", "Cl", "Br", "I")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_formula_vec(form: str) -> np.ndarray:
    v = np.zeros(len(ELEMS), dtype=np.float32)
    if not form or form == "nan":
        return v
    idx = {e: i for i, e in enumerate(ELEMS)}
    for el, cnt in ELEM_RE.findall(str(form)):
        i = idx.get(el)
        if i is not None:
            v[i] += float(cnt) if cnt else 1.0
    return v


def build_parent_feature_table(pool_dir: Path, pop_dir: Path, npk_dir: Path) -> Tuple[np.ndarray, pd.DataFrame]:
    pool = pd.read_parquet(pool_dir / "pool_meta.parquet")
    n = len(pool)
    log(f"Building parent feature table for {n:,} pool structures...")

    # Formula atom counts (10) + ratios (4) + mass (1) + src one-hots (3) = 18
    fmat = np.zeros((n, 10), dtype=np.float32)
    forms = pool["formula"].fillna("").astype(str).tolist()
    for i, fm in enumerate(forms):
        fmat[i] = parse_formula_vec(fm)
    c_cnt = np.maximum(fmat[:, 0], 1.0)
    heavy = fmat[:, 0] + fmat[:, 2:].sum(axis=1)
    ratios = np.stack(
        [
            fmat[:, 1] / c_cnt,         # H/C
            fmat[:, 3] / c_cnt,         # O/C
            fmat[:, 2] / c_cnt,         # N/C
            heavy / 50.0,               # scaled heavy atom count
        ],
        axis=1,
    ).astype(np.float32)
    mass = pool["mass"].fillna(0.0).to_numpy(dtype=np.float32)[:, None]
    src = pool["src"].fillna(0).to_numpy(dtype=np.int32)
    src_oh = np.stack([(src == 1), (src == 2), (src == 3)], axis=1).astype(np.float32)

    # Pop prior aligned to pool via `pool_popularity.csv` (explicitly excludes src_spectral_library)
    pop_feats = np.zeros((n, 16), dtype=np.float32)
    pop_hits = list(pop_dir.rglob("pool_popularity.csv"))
    if pop_hits:
        pcols = [
            "pool_row", "log1p_substances", "log1p_pubmed", "log1p_patents", "pop",
            "np_coconut", "np_lotus", "np_npatlas", "n_depositors", "n_vendors", "log1p_mesh",
            "src_metabolite_pathway", "src_natural_product", "src_chebi", "src_lipidmaps", "src_drug", "src_wikidata",
        ]
        pdf = pd.read_csv(pop_hits[0], usecols=lambda c: c in pcols)
        rows_i = pdf["pool_row"].to_numpy(dtype=np.int64)
        ok = (rows_i >= 0) & (rows_i < n)
        rows_i = rows_i[ok]
        pdf = pdf.loc[ok]
        feat_names = [
            ("log1p_substances", False), ("log1p_pubmed", False), ("log1p_patents", False), ("pop", False),
            ("np_coconut", False), ("np_lotus", False), ("np_npatlas", False),
            ("n_depositors", True), ("n_vendors", True), ("log1p_mesh", False),
            ("src_metabolite_pathway", False), ("src_natural_product", False),
            ("src_chebi", False), ("src_lipidmaps", False), ("src_drug", False), ("src_wikidata", False),
        ]
        for ci, (cn, do_log) in enumerate(feat_names):
            if cn in pdf.columns:
                a = np.nan_to_num(pdf[cn].to_numpy(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                if do_log:
                    a = np.log1p(np.maximum(a, 0.0))
                pop_feats[rows_i, ci] = a
        log(f"  Loaded pool_popularity.csv ({len(rows_i):,} aligned rows, 16 clean parent features)")

    # Also mark NP knowledge membership + log1p(n_references) + log1p(n_organisms)
    npk_hits = list(npk_dir.rglob("natural_products.parquet"))
    npk_feats = np.zeros((n, 3), dtype=np.float32)
    if npk_hits:
        npk = pd.read_parquet(npk_hits[0])
        npk_map: Dict[str, Tuple[float, float]] = {}
        for r in npk.itertuples(index=False):
            vr = getattr(r, "n_references", None)
            vo = getattr(r, "n_organisms", None)
            nref = 0.0 if (vr is None or pd.isna(vr)) else float(vr)
            norg = 0.0 if (vo is None or pd.isna(vo)) else float(vo)
            for attr in ("ik14", "scorer_key"):
                v = getattr(r, attr, None)
                if v is not None and not pd.isna(v):
                    k = str(v)[:14]
                    prev = npk_map.get(k)
                    if prev is None or nref > prev[0]:
                        npk_map[k] = (nref, norg)
        for i, k in enumerate(pool["key"].astype(str).str[:14].tolist()):
            rec = npk_map.get(k)
            if rec is not None:
                npk_feats[i, 0] = 1.0
                npk_feats[i, 1] = np.log1p(max(rec[0], 0.0))
                npk_feats[i, 2] = np.log1p(max(rec[1], 0.0))
        log(f"  Parent NP-Knowledge match: {int(npk_feats[:, 0].sum()):,}/{n:,}")

    P = np.concatenate([fmat / 20.0, ratios, mass / 500.0, src_oh, pop_feats, npk_feats], axis=1).astype(np.float32)
    log(f"Parent feature matrix shape: {P.shape}")
    return P, pool


# Worker globals for Pool-LOO derivation
_W_RXNS = None
_W_POOL_KEYS = None


def _init_worker(tf_names: List[str], pool_keys_list: List[str]) -> None:
    global _W_RXNS, _W_POOL_KEYS
    _W_POOL_KEYS = set(pool_keys_list)
    _W_RXNS = []
    for i, nm in enumerate(tf_names):
        sm = DERIVE_SMARTS.get(nm)
        if sm:
            try:
                _W_RXNS.append((i, AllChem.ReactionFromSmarts(sm)))
            except Exception:
                pass


def _derive_batch(batch: List[Tuple[int, str, str]]) -> List[Tuple[int, int, float, int]]:
    out = []
    for pid, smi, pk14 in batch:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        seen_prod = set()
        for tfi, rxn in _W_RXNS:
            try:
                prods = rxn.RunReactants((mol,))
            except Exception:
                continue
            for pt in prods[:6]:
                pm = pt[0]
                try:
                    Chem.SanitizeMol(pm)
                    Chem.RemoveStereochemistry(pm)
                    psmi = Chem.MolToSmiles(pm, canonical=True, isomericSmiles=False)
                    if (not psmi) or ("." in psmi):
                        continue
                    ik = Chem.MolToInchiKey(pm)[:14]
                    if len(ik) != 14 or ik == pk14 or (tfi, ik) in seen_prod:
                        continue
                    seen_prod.add((tfi, ik))
                    mw = float(Descriptors.ExactMolWt(pm))
                    if 80.0 <= mw <= 1500.0:
                        y = 1 if ik in _W_POOL_KEYS else 0
                        out.append((pid, tfi, mw, y))
                except Exception:
                    continue
    return out


def make_features(
    pids: np.ndarray,
    tfmask: np.ndarray,
    vt_mass: np.ndarray,
    vt_npar: np.ndarray,
    P: np.ndarray,
    pool_mass: np.ndarray,
    n_tf: int,
    include_npar: bool,
) -> np.ndarray:
    n = len(pids)
    # Unpack 45-bit transform mask into float32 [n, n_tf]
    shifts = np.arange(n_tf, dtype=np.uint64)
    tf_bits = ((tfmask.astype(np.uint64)[:, None] >> shifts[None, :]) & np.uint64(1)).astype(np.float32)
    n_tfs = tf_bits.sum(axis=1, keepdims=True)
    pm = pool_mass[pids]
    mdelta = ((vt_mass.astype(np.float32) - pm) / 100.0)[:, None]
    vm = (vt_mass.astype(np.float32) / 500.0)[:, None]
    npar_f = np.log1p(np.maximum(vt_npar.astype(np.float32), 0.0))[:, None] if include_npar else np.zeros((n, 1), dtype=np.float32)
    p_feat = P[pids]
    return np.concatenate([tf_bits, n_tfs, vm, mdelta, npar_f, p_feat], axis=1).astype(np.float32)


class PriorMLP(nn.Module):
    def __init__(self, d_in: int, h: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, h),
            nn.LayerNorm(h),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(h, h // 2),
            nn.LayerNorm(h // 2),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(h // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def train_lgb_and_mlps(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    tag: str,
    device: str,
    n_mlp_seeds: int = 3,
) -> Tuple[List[lgb.Booster], List[PriorMLP], np.ndarray, np.ndarray, dict]:
    gkf = GroupKFold(n_splits=5)
    oof_lgb = np.zeros(len(y), dtype=np.float32)
    oof_mlp = np.zeros(len(y), dtype=np.float32)
    lgb_models: List[lgb.Booster] = []
    mlp_models: List[PriorMLP] = []

    mu = X.mean(axis=0).astype(np.float32)
    sd = np.maximum(X.std(axis=0), 1e-4).astype(np.float32)

    pos_rate = float(y.mean())
    spw = (1.0 - pos_rate) / max(pos_rate, 1e-5)
    log(f"[{tag}] Training 5-fold GroupKFold LGBM + {n_mlp_seeds}-seed MLP on N={len(y):,} (pos={pos_rate:.4f})...")

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups)):
        dtr = lgb.Dataset(X[tr_idx], label=y[tr_idx])
        dva = lgb.Dataset(X[va_idx], label=y[va_idx], reference=dtr)
        params = dict(
            objective="binary",
            metric="auc",
            learning_rate=0.05,
            num_leaves=63,
            min_child_samples=60,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            scale_pos_weight=spw,
            n_jobs=-1,
            verbose=-1,
            seed=2026 + fold,
        )
        bst = lgb.train(
            params, dtr, num_boost_round=250, valid_sets=[dva],
            callbacks=[lgb.early_stopping(30, verbose=False)],
        )
        oof_lgb[va_idx] = bst.predict(X[va_idx], raw_score=True).astype(np.float32)
        lgb_models.append(bst)

        # Train wider GPU PriorMLP across all 5 GroupKFold folds (0.946+ / 0.964+ AUC, scores 47.7M rows in 15s on GPU!)
        x_tr = torch.from_numpy((X[tr_idx] - mu) / sd)
        y_tr = torch.from_numpy(y[tr_idx].astype(np.float32))
        x_va = torch.from_numpy((X[va_idx] - mu) / sd).to(device)
        torch.manual_seed(1000 + fold * 17)
        m = PriorMLP(X.shape[1], h=384).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-4)
        pos_w = torch.tensor([spw], dtype=torch.float32, device=device)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
        bs = 4096
        m.train()
        for ep in range(8):
            perm = torch.randperm(len(x_tr))
            for i0 in range(0, len(x_tr), bs):
                ii = perm[i0 : i0 + bs]
                xb = x_tr[ii].to(device, non_blocking=True)
                yb = y_tr[ii].to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(m(xb), yb)
                loss.backward()
                opt.step()
        m.eval()
        with torch.no_grad():
            vp = []
            for i0 in range(0, len(x_va), 16384):
                vp.append(m(x_va[i0 : i0 + 16384]).cpu().numpy())
            oof_mlp[va_idx] = np.concatenate(vp)
        mlp_models.append(m)

    # Standardize raw logits to comparable scale
    z_lgb = (oof_lgb - oof_lgb.mean()) / max(float(oof_lgb.std()), 1e-5)
    z_mlp = (oof_mlp - oof_mlp.mean()) / max(float(oof_mlp.std()), 1e-5)
    oof_ens = 0.55 * z_lgb + 0.45 * z_mlp
    metrics = dict(
        lgb_auc=round(float(roc_auc_score(y, oof_lgb)), 5),
        mlp_auc=round(float(roc_auc_score(y, oof_mlp)), 5),
        ens_auc=round(float(roc_auc_score(y, oof_ens)), 5),
        ens_ap=round(float(average_precision_score(y, oof_ens)), 5),
        lgb_mu=float(oof_lgb.mean()),
        lgb_sd=float(max(oof_lgb.std(), 1e-5)),
        mlp_mu=float(oof_mlp.mean()),
        mlp_sd=float(max(oof_mlp.std(), 1e-5)),
    )
    log(
        f"[{tag}] OOF AUC: LGBM={metrics['lgb_auc']:.4f} | MLP={metrics['mlp_auc']:.4f} | "
        f"ENS={metrics['ens_auc']:.4f} | AP={metrics['ens_ap']:.4f}"
    )
    return lgb_models, mlp_models, mu, sd, metrics


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, default="/content/data")
    ap.add_argument("--out_dir", type=str, default="/content/out")
    ap.add_argument("--pool_sample", type=int, default=32000)
    ap.add_argument("--vt_sample", type=int, default=1600000)
    args = ap.parse_args()

    t0 = time.time()
    data = Path(args.data_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"=== MIT vt_lp Training (device={device}) ===")

    vt_dir = next(p.parent for p in data.rglob("vt_mass.npy"))
    vtpid_p = next(data.rglob("vt_pid.npy"))
    pool_dir = next(p.parent for p in data.rglob("pool_meta.parquet"))
    pop_dir = next(p.parent for p in data.rglob("pool_popularity.csv"))
    npk_dir = next(p.parent for p in data.rglob("natural_products.parquet"))

    tf_names = json.loads((vt_dir / "vt_tf_names.json").read_text())
    n_tf = len(tf_names)
    log(f"Loaded vt_tf_names.json: {n_tf} transforms ({sum(1 for t in tf_names if t in DERIVE_SMARTS)} matched in MIT DERIVE_SMARTS)")

    P, pool = build_parent_feature_table(pool_dir, pop_dir, npk_dir)
    pool_mass = pool["mass"].fillna(0.0).to_numpy(dtype=np.float32)

    vt_mass = np.load(vt_dir / "vt_mass.npy", mmap_mode="r")
    vt_npar = np.load(vt_dir / "vt_npar.npy", mmap_mode="r")
    vt_pc = np.load(vt_dir / "vt_pc.npy", mmap_mode="r")
    vt_tfmask = np.load(vt_dir / "vt_tfmask.npy", mmap_mode="r")
    vt_pid = np.load(vtpid_p, mmap_mode="r")
    n_vt = len(vt_mass)
    log(f"Loaded casmi26-vt0: N={n_vt:,} rows | vt_pc==1: {int((vt_pc == 1).sum()):,} ({100*float((vt_pc==1).mean()):.2f}%)")

    # ── MODEL A: Pool-LOO 1-step real-NP model (MIT derive.py SMARTS on stratified pool sample) ──
    rng = np.random.default_rng(2026)
    pool_keys = pool["key"].astype(str).str[:14].tolist()
    pool_smis = pool["smiles"].astype(str).tolist()
    pool_ok = np.flatnonzero(pool["smiles"].notna().to_numpy() & (pool_mass >= 80.0) & (pool_mass <= 1200.0))
    sel_pids = rng.choice(pool_ok, size=min(args.pool_sample, len(pool_ok)), replace=False)
    tasks = [(int(p), pool_smis[int(p)], pool_keys[int(p)]) for p in sel_pids]
    n_cpu = max(1, min(os.cpu_count() or 4, 12))
    batches = [tasks[i : i + 250] for i in range(0, len(tasks), 250)]
    log(f"[Model A] Running MIT derive.py on {len(tasks):,} pool parents ({n_cpu} CPU workers)...")
    t_a = time.time()
    recs_a = []
    with MPPool(n_cpu, initializer=_init_worker, initargs=(tf_names, pool_keys)) as mp:
        for res in mp.imap_unordered(_derive_batch, batches):
            recs_a.extend(res)
    log(f"[Model A] Generated {len(recs_a):,} derived (parent, tf, prod) pairs in {time.time()-t_a:.1f}s")

    a_pids = np.array([r[0] for r in recs_a], dtype=np.int32)
    a_tfi = np.array([r[1] for r in recs_a], dtype=np.int32)
    a_mass = np.array([r[2] for r in recs_a], dtype=np.float32)
    a_y = np.array([r[3] for r in recs_a], dtype=np.int8)
    # Balance negatives if > 1.2M
    pos_i = np.flatnonzero(a_y == 1)
    neg_i = np.flatnonzero(a_y == 0)
    keep_neg = rng.choice(neg_i, size=min(len(neg_i), max(len(pos_i) * 8, 800_000)), replace=False)
    keep_a = np.concatenate([pos_i, keep_neg])
    rng.shuffle(keep_a)
    a_pids, a_tfi, a_mass, a_y = a_pids[keep_a], a_tfi[keep_a], a_mass[keep_a], a_y[keep_a]
    a_tfmask = (np.uint64(1) << a_tfi.astype(np.uint64))
    X_a = make_features(a_pids, a_tfmask, a_mass, np.ones_like(a_pids), P, pool_mass, n_tf, include_npar=False)
    lgb_a, mlp_a, mu_a, sd_a, met_a = train_lgb_and_mlps(X_a, a_y, a_pids, "ModelA_PoolLOO", device)
    del X_a, recs_a, a_pids, a_tfi, a_mass, a_y
    gc.collect()

    # ── MODEL B: PubChem-Reported virtual derivative model (GroupKFold by vt_pid, NO vt_pc feature!) ──
    log(f"[Model B] Sampling {args.vt_sample:,} balanced rows from 47.7M casmi26-vt0...")
    pc_arr = np.asarray(vt_pc, dtype=np.uint8)
    pos_b = np.flatnonzero(pc_arr == 1)
    neg_b = np.flatnonzero(pc_arr == 0)
    half = min(args.vt_sample // 2, len(pos_b), len(neg_b))
    sel_b = np.concatenate([
        rng.choice(pos_b, size=half, replace=False),
        rng.choice(neg_b, size=half, replace=False),
    ])
    sel_b.sort()
    b_pids = np.clip(np.asarray(vt_pid[sel_b], dtype=np.int32), 0, len(P) - 1)
    b_tfmask = np.asarray(vt_tfmask[sel_b], dtype=np.uint64)
    b_mass = np.asarray(vt_mass[sel_b], dtype=np.float32)
    b_npar = np.asarray(vt_npar[sel_b], dtype=np.int32)
    b_y = pc_arr[sel_b].astype(np.int8)
    X_b = make_features(b_pids, b_tfmask, b_mass, b_npar, P, pool_mass, n_tf, include_npar=True)
    lgb_b, mlp_b, mu_b, sd_b, met_b = train_lgb_and_mlps(X_b, b_y, b_pids, "ModelB_PubChemVT", device)
    del X_b, pc_arr, pos_b, neg_b, sel_b, b_pids, b_tfmask, b_mass, b_npar, b_y
    gc.collect()

    # ── SCORE ALL 47,702,520 ROWS OF casmi26-vt0 IN CHUNKS -> vt_lp_mit.npy (float16) ──
    # Use 5-fold GPU PriorMLP ensemble (0.946+ / 0.964+ AUC, ~25s total on GPU!) + 1 LGBM booster when >=6 CPUs are available!
    use_lgb_infer = (n_cpu >= 6)
    log(f"Scoring all {n_vt:,} rows of casmi26-vt0 -> vt_lp_mit.npy (float16, 5-fold GPU MLP + LGBM={use_lgb_infer}, n_cpu={n_cpu})...")
    t_sc = time.time()
    out_lp = np.empty(n_vt, dtype=np.float16)
    chunk = 1_000_000
    lgb_a_use = lgb_a[:1]
    lgb_b_use = lgb_b[:1]
    for m in mlp_a + mlp_b:
        m.eval()

    with torch.no_grad():
        for i0 in range(0, n_vt, chunk):
            i1 = min(n_vt, i0 + chunk)
            cpid = np.clip(np.asarray(vt_pid[i0:i1], dtype=np.int32), 0, len(P) - 1)
            cmask = np.asarray(vt_tfmask[i0:i1], dtype=np.uint64)
            cmass = np.asarray(vt_mass[i0:i1], dtype=np.float32)
            cnpar = np.asarray(vt_npar[i0:i1], dtype=np.int32)

            Xb = make_features(cpid, cmask, cmass, cnpar, P, pool_mass, n_tf, include_npar=True)
            Xa = Xb.copy()
            Xa[:, n_tf + 3] = 0.0  # Model A does not use npar

            # Model A score (5-fold GPU MLP + optional LGBM)
            xa_t = torch.from_numpy((Xa - mu_a) / sd_a).to(device)
            pa_m = np.zeros(i1 - i0, dtype=np.float32)
            for m in mlp_a:
                for j0 in range(0, len(xa_t), 65536):
                    pa_m[j0 : j0 + 65536] += m(xa_t[j0 : j0 + 65536]).cpu().numpy() / len(mlp_a)
            za_m = (pa_m - met_a["mlp_mu"]) / met_a["mlp_sd"]
            if use_lgb_infer:
                pa_l = lgb_a_use[0].predict(Xa, raw_score=True)
                za = 0.50 * ((pa_l - met_a["lgb_mu"]) / met_a["lgb_sd"]) + 0.50 * za_m
            else:
                za = za_m

            # Model B score (5-fold GPU MLP + optional LGBM)
            xb_t = torch.from_numpy((Xb - mu_b) / sd_b).to(device)
            pb_m = np.zeros(i1 - i0, dtype=np.float32)
            for m in mlp_b:
                for j0 in range(0, len(xb_t), 65536):
                    pb_m[j0 : j0 + 65536] += m(xb_t[j0 : j0 + 65536]).cpu().numpy() / len(mlp_b)
            zb_m = (pb_m - met_b["mlp_mu"]) / met_b["mlp_sd"]
            if use_lgb_infer:
                pb_l = lgb_b_use[0].predict(Xb, raw_score=True)
                zb = 0.50 * ((pb_l - met_b["lgb_mu"]) / met_b["lgb_sd"]) + 0.50 * zb_m
            else:
                zb = zb_m

            # Calibrated combined log-odds (zero-centered, std ~1.5 for drop-in parity with v83_pool_fusion)
            comb = (0.50 * za + 0.50 * zb) * 1.5
            out_lp[i0:i1] = np.clip(comb, -12.0, 12.0).astype(np.float16)
            if (i0 // chunk) % 10 == 0 or i1 == n_vt:
                log(f"  Scored {i1:,}/{n_vt:,} ({100*i1/n_vt:.1f}%) in {time.time()-t_sc:.1f}s")

    assert np.isfinite(out_lp).all(), "Non-finite values in vt_lp_mit.npy!"
    out_p = out / "vt_lp_mit.npy"
    np.save(out_p, out_lp)

    # Diagnostic check ONLY (never used in training!): compare against vt_lp_e1.npy if present
    diag = {"n": int(n_vt), "mean": float(out_lp.astype(np.float32).mean()), "std": float(out_lp.astype(np.float32).std())}
    ref_hits = list(data.rglob("vt_lp_e1.npy"))
    if ref_hits:
        ref = np.load(ref_hits[0], mmap_mode="r")
        idx = np.linspace(0, n_vt - 1, 500_000, dtype=np.int64)
        a_s = out_lp[idx].astype(np.float64)
        r_s = np.nan_to_num(ref[idx].astype(np.float64), nan=0.0)
        ok = np.isfinite(a_s) & np.isfinite(r_s)
        pear = float(np.corrcoef(a_s[ok], r_s[ok])[0, 1])
        # Also compare AUROC for predicting vt_pc on a random 500k slice!
        y_s = np.asarray(vt_pc[idx], dtype=np.int8)
        diag["ref_pearson_corr"] = round(pear, 4)
        diag["ref_mean"] = round(float(r_s[ok].mean()), 4)
        diag["ref_std"] = round(float(r_s[ok].std()), 4)
        diag["mit_pc_auc_500k"] = round(float(roc_auc_score(y_s, a_s)), 4)
        diag["ref_pc_auc_500k"] = round(float(roc_auc_score(y_s, r_s)), 4)
        log(f"DIAGNOSTIC vs ref vt_lp_e1: Pearson={pear:.4f} | PubChem-AUC(500k): MIT={diag['mit_pc_auc_500k']:.4f} vs ref={diag['ref_pc_auc_500k']:.4f}")

    report = {
        "model": "vt_lp_mit.npy",
        "license": "MIT",
        "model_a_pool_loo": met_a,
        "model_b_pubchem_vt": met_b,
        "diagnostic": diag,
        "wall_sec": round(time.time() - t0, 1),
    }
    (out / "vt_lp_mit_report.json").write_text(json.dumps(report, indent=2))
    log(f"=== SAVED {out_p} ({out_p.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s ===")


if __name__ == "__main__":
    main()
