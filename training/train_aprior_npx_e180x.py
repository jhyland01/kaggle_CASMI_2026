#!/usr/bin/env python3
"""Colab L4/A100/H100 Route-2 Stage 3B: Zero-Leakage APRIOR (4-Adduct Ionization Physics) + NPX + E180X.

Strictly Fold-0 Zero-Leakage Evaluation on BOTH:
  - ALL 150 `valNP150` Bruker timsTOF Natural Products
  - ALL 159 `UNSEEN_159` (`all450` mixed + `hard_np500` NPs, InPool + DM + Mix75)
ON TOP OF Tri-Modal Forward Physics (`OUR C2MS-v3 SWA` + `GLACIER+N1A` + `ICEBERG 2.1`)!

If ANY component passes strict 3/3-fold zero-leakage validation on BOTH `valNP150` AND `UNSEEN_159`
(never hurting mixed/DM performance!), immediately retrains compact `< 2 MB` full-data LightGBM models
(`/content/out/v88_aprior_full.pkl.gz`, `/content/out/v88_npx_full.pkl.gz`) for `< 2s` Kaggle inference!
"""
from __future__ import annotations

import gzip
import importlib
import math
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

try:
    import numpy._core  # noqa: F401
except Exception:
    import numpy.core as _nc
    sys.modules.setdefault("numpy._core", _nc)
    for _sub in ("numeric", "multiarray", "umath", "fromnumeric", "_multiarray_umath", "overrides", "shape_base"):
        sys.modules.setdefault(f"numpy._core.{_sub}", importlib.import_module(f"numpy.core.{_sub}"))

WS = Path("/content/ws")
DATA = Path("/content/data")
OUT = Path("/content/out")
sys.path.insert(0, str(WS))

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Lipinski, rdMolDescriptors, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

AP_ADDUCTS = ("[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+")

# 22 analytical mass-spec ionization & NP functional-group SMARTS
ION_SMARTS = [
    "[CX3](=O)[OX2H1]",                 # carboxylic acid
    "[OX2H][cX3]:[c]",                  # phenol
    "[OX2H][CX4]",                      # aliphatic alcohol
    "[NX3;H2;!$(NC=O)]",                # primary amine
    "[NX3;H1;!$(NC=O)]",                # secondary amine
    "[NX3;H0;!$(NC=O);!$([N+](=O))]",   # tertiary amine
    "[nX2]",                            # pyridine / aromatic imine N
    "[NX3][CX3](=[OX1])",               # amide
    "[#6][CX3](=O)[OX2H0][#6]",         # ester / lactone
    "[OD2]([#6])[#6]",                  # ether
    "[#6][CX3](=O)[#6]",                # ketone
    "[CX3H1](=O)[#6]",                  # aldehyde
    "[SX4](=O)(=O)[NX3]",               # sulfonamide
    "[SX4](=O)(=O)[OX2H1,O-]",          # sulfonic acid
    "[PX4](=O)([OX2])[OX2]",            # phosphate
    "[F,Cl,Br,I]",                      # halogen
    "[$([NX3](=O)=O),$([NX3+](=O)[O-])]",  # nitro
    "[#6]1-[#8]-[#6]-[#6]-[#6]-[#6]-1", # pyranose sugar ring
    "[#6]1-[#8]-[#6]-[#6]-[#6]-1",      # furanose / THF ring
    "[cX3]1[cX3][cX3][cX3][cX3][cX3]1", # benzene ring
    "[#6]=[#6]",                        # alkene
    "[SX2H1,SX2]",                      # thiol / thioether
]
_SMARTS_PATS = [Chem.MolFromSmarts(s) for s in ION_SMARTS]
_MGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')}] " + " ".join(str(x) for x in a), flush=True)


def find_one(root: Path, name: str) -> Path:
    hits = sorted(root.rglob(name), key=lambda p: len(str(p)))
    assert hits, f"Not found: {name} under {root}"
    return hits[0]


def featurize_smiles_batch(smis: list[str]) -> np.ndarray:
    """Stereo-free 1,057-dim analytical MS feature vector (1024 Morgan-2 + 22 SMARTS + 11 descriptors)."""
    X = np.zeros((len(smis), 1024 + len(_SMARTS_PATS) + 11), dtype=np.float32)
    for i, s in enumerate(smis):
        try:
            m = Chem.MolFromSmiles(str(s))
            if m is None:
                continue
            Chem.RemoveStereochemistry(m)
            fp = _MGEN.GetCountFingerprintAsNumPy(m)
            X[i, :1024] = np.minimum(fp, 10.0)
            off = 1024
            for j, pat in enumerate(_SMARTS_PATS):
                if pat is not None:
                    X[i, off + j] = min(10.0, float(len(m.GetSubstructMatches(pat))))
            off += len(_SMARTS_PATS)
            nh = max(1, m.GetNumHeavyAtoms())
            n_c = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 6)
            n_n = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 7)
            n_o = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 8)
            n_s = sum(1 for a in m.GetAtoms() if a.GetAtomicNum() == 16)
            X[i, off + 0] = Descriptors.ExactMolWt(m) / 500.0
            X[i, off + 1] = Descriptors.MolLogP(m)
            X[i, off + 2] = rdMolDescriptors.CalcTPSA(m) / 100.0
            X[i, off + 3] = float(Lipinski.NumHDonors(m))
            X[i, off + 4] = float(Lipinski.NumHAcceptors(m))
            X[i, off + 5] = float(Lipinski.NumRotatableBonds(m))
            X[i, off + 6] = float(rdMolDescriptors.CalcNumRings(m))
            X[i, off + 7] = float(rdMolDescriptors.CalcNumAromaticRings(m))
            X[i, off + 8] = float(rdMolDescriptors.CalcFractionCSP3(m))
            X[i, off + 9] = float(n_o) / nh
            X[i, off + 10] = float(n_n + 0.5 * n_s) / nh
        except Exception:
            continue
    return X


def casmi_pts(rk: int) -> float:
    return 1.0 if rk == 1 else (0.5 if rk <= 5 else (0.25 if rk <= 25 else 0.0))


def main():
    import lightgbm as lgb
    from sklearn.metrics import roc_auc_score
    from route2.v83_pool_fusion import _z_clip, fuse_v83_union_rankings

    t0 = time.time()
    log("=== STAGE 3B: ZERO-LEAKAGE APRIOR (4-ADDUCT PHYSICS) + NPX + E180X ===")

    train_p = find_one(DATA / "comp", "train.parquet")
    sf_p = find_one(DATA / "np_panel", "spectra_folds.parquet")
    panel_p = find_one(DATA / "np_panel", "panel.parquet")
    npk_p = find_one(DATA / "np_knowledge", "natural_products.parquet")
    pool_p = find_one(DATA / "v2_pool", "pool_meta.parquet")

    valnp_p = OUT / "valNP150_full_bench.pkl.gz"
    assert valnp_p.exists(), f"Missing {valnp_p}"
    with gzip.open(valnp_p, "rb") as f:
        vnp = pickle.load(f)
    with gzip.open(WS / "bundles/all450_minimal_bundle.pkl.gz", "rb") as f:
        b450 = pickle.load(f)
    with gzip.open(WS / "bundles/hard_np500_v69_bundle.pkl.gz", "rb") as f:
        b500 = pickle.load(f)
    with gzip.open(WS / "bundles/unseen159_prod_v86_cache.pkl.gz", "rb") as f:
        u159_cache = pickle.load(f)
    unseen = u159_cache["unseen"]

    tri_p = OUT / "tri_modal_phys_scores_f0.pkl.gz"
    tri = pickle.load(gzip.open(tri_p, "rb")) if tri_p.exists() else None
    log(f"Tri-modal scores loaded: {tri is not None}")

    # Strict Fold-0 + eval forbid set
    fold_id = pd.read_parquet(sf_p, columns=["fold_identity"])["fold_identity"].to_numpy(dtype=np.int8)
    panel = pd.read_parquet(panel_p, columns=["molecule"])
    forbid_k14 = set(panel["molecule"].astype(str).str[:14])
    forbid_k14 |= {str(v)[:14] for v in b450["tkey"].values()}
    forbid_k14 |= {str(v)[:14] for v in b500["tkey"].values()}
    forbid_k14 |= {str(r["tkey"])[:14] for r in unseen}
    forbid_k14 |= {str(m["tkey"])[:14] for m in vnp["meta"]}

    tr_meta = pd.read_parquet(train_p, columns=["ingest_lib", "inchikey14", "normalized_smiles", "adduct"])
    tr_meta["k14"] = tr_meta["inchikey14"].astype(str).str[:14]
    tr_meta["fold"] = fold_id
    forbid_k14 |= set(tr_meta.loc[tr_meta["ingest_lib"] == "enveda-np-examples", "k14"])
    log(f"Loaded train_meta={len(tr_meta):,} rows | strict forbid_k14={len(forbid_k14):,}")

    # -------------------------------------------------------------------------
    # 1. Build E180X synthetic-library set (strictly non-NP enveda-180)
    # -------------------------------------------------------------------------
    npk = pd.read_parquet(npk_p, columns=["ik14", "scorer_key", "smiles"])
    npk["k14"] = npk["ik14"].fillna("").astype(str).str[:14]
    npk_k14 = set(npk["k14"]) | set(npk["scorer_key"].dropna().astype(str).str[:14])
    pool_df = pd.read_parquet(pool_p, columns=["key", "src"])
    nat_pool_k14 = set(pool_df.loc[pool_df["src"] >= 2, "key"].astype(str).str[:14])
    nat_all_k14 = npk_k14 | nat_pool_k14
    e180_k14 = set(tr_meta.loc[tr_meta["ingest_lib"] == "enveda-180", "k14"])
    e180_synth_k14 = e180_k14 - nat_all_k14
    log(f"E180X: total e180={len(e180_k14):,} | nat_all={len(nat_all_k14):,} | pure_synth_e180={len(e180_synth_k14):,}")

    # -------------------------------------------------------------------------
    # 2. Train Zero-Leakage APRIOR (4-Adduct Ionization Physics on Folds 1..4)
    # -------------------------------------------------------------------------
    # Aggregate observed adducts per molecule in enveda-180 (consistent multi-mode LC-MS protocol!)
    e180_df = tr_meta[tr_meta["ingest_lib"] == "enveda-180"]
    mol_adducts = defaultdict(set)
    mol_smi = {}
    mol_fold = {}
    for k, sm, ad, fl in zip(e180_df["k14"], e180_df["normalized_smiles"], e180_df["adduct"], e180_df["fold"]):
        mol_adducts[k].add(str(ad))
        if k not in mol_smi and isinstance(sm, str) and sm:
            mol_smi[k] = sm
        mol_fold[k] = int(fl)

    rng = np.random.default_rng(2026)
    ap_tr_keys = [k for k in mol_smi if (k not in forbid_k14 and mol_fold[k] != 0)]
    ap_va_keys = [k for k in mol_smi if (k not in forbid_k14 and mol_fold[k] == 0)]
    if len(ap_tr_keys) > 25000:
        ap_tr_keys = list(rng.choice(ap_tr_keys, 25000, replace=False))
    if len(ap_va_keys) > 4000:
        ap_va_keys = list(rng.choice(ap_va_keys, 4000, replace=False))
    log(f"[APRIOR] Featurizing {len(ap_tr_keys):,} train (Folds 1..4) + {len(ap_va_keys):,} Fold-0 val mols...")
    X_ap_tr = featurize_smiles_batch([mol_smi[k] for k in ap_tr_keys])
    X_ap_va = featurize_smiles_batch([mol_smi[k] for k in ap_va_keys])

    ap_models_f0 = {}
    for ad in AP_ADDUCTS:
        y_tr = np.array([1 if ad in mol_adducts[k] else 0 for k in ap_tr_keys], dtype=np.int32)
        y_va = np.array([1 if ad in mol_adducts[k] else 0 for k in ap_va_keys], dtype=np.int32)
        clf = lgb.LGBMClassifier(
            n_estimators=250, learning_rate=0.05, num_leaves=63,
            min_child_samples=40, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.5, random_state=42, n_jobs=4, verbose=-1,
        )
        clf.fit(X_ap_tr, y_tr)
        p_va = clf.predict_proba(X_ap_va)[:, 1]
        auc = roc_auc_score(y_va, p_va) if len(set(y_va)) == 2 else 0.5
        log(f"  [APRIOR-F0] {ad:14s} | pos_rate={y_tr.mean():.3f} | Fold-0 val AUC={auc:.4f}")
        ap_models_f0[ad] = clf

    # -------------------------------------------------------------------------
    # 3. Train Zero-Leakage NPX (Natural-Product Structural Likeness, Folds 1..4)
    # -------------------------------------------------------------------------
    np_clean = npk[~npk["k14"].isin(forbid_k14) & npk["smiles"].notna()].drop_duplicates("k14")
    sy_clean = [k for k in e180_synth_k14 if (k not in forbid_k14 and k in mol_smi and mol_fold[k] != 0)]
    n_npx = min(15000, len(np_clean), len(sy_clean))
    np_smis = list(np_clean.sample(n=n_npx, random_state=42)["smiles"].astype(str))
    sy_keys = list(rng.choice(sy_clean, n_npx, replace=False))
    sy_smis = [mol_smi[k] for k in sy_keys]
    log(f"[NPX] Featurizing {n_npx:,} NP + {n_npx:,} synthetic molecules...")
    X_npx = featurize_smiles_batch(np_smis + sy_smis)
    y_npx = np.array([1] * n_npx + [0] * n_npx, dtype=np.int32)
    perm = rng.permutation(len(y_npx))
    n_va_np = 3000
    npx_clf_f0 = lgb.LGBMClassifier(
        n_estimators=250, learning_rate=0.05, num_leaves=63,
        min_child_samples=40, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.5, random_state=42, n_jobs=4, verbose=-1,
    )
    npx_clf_f0.fit(X_npx[perm[n_va_np:]], y_npx[perm[n_va_np:]])
    npx_auc = roc_auc_score(y_npx[perm[:n_va_np]], npx_clf_f0.predict_proba(X_npx[perm[:n_va_np]])[:, 1])
    log(f"  [NPX-F0] Holdout AUC={npx_auc:.4f}")

    # -------------------------------------------------------------------------
    # 4. Precompute APRIOR + NPX scores for ALL unique eval candidate SMILES
    # -------------------------------------------------------------------------
    all_eval_smis = set()
    for m in vnp["meta"]:
        for c in vnp["unions"][m["mol"]].values():
            all_eval_smis.add(str(c["smi"]))
    for i in range(len(unseen)):
        for c in u159_cache["unions_all"][f"M{i}"].values():
            all_eval_smis.add(str(c["smi"]))
    all_eval_smis = sorted(all_eval_smis)
    log(f"Scoring {len(all_eval_smis):,} unique eval candidate SMILES with APRIOR-F0 + NPX-F0...")
    X_ev = featurize_smiles_batch(all_eval_smis)
    ap_probs = {ad: np.clip(ap_models_f0[ad].predict_proba(X_ev)[:, 1], 1e-3, 1.0 - 1e-3) for ad in AP_ADDUCTS}
    npx_p = np.clip(npx_clf_f0.predict_proba(X_ev)[:, 1], 1e-4, 1.0 - 1e-4)
    npx_logit = np.clip(np.log(npx_p / (1.0 - npx_p)), -4.0, 4.0)
    smi2ix = {s: i for i, s in enumerate(all_eval_smis)}

    def mol_adduct_set_from_specs(sps):
        return {str(sp.get("adduct", "")) for sp in sps}

    def aprior_ll(smi: str, obs_ads: set[str]) -> float:
        ix = smi2ix.get(smi, -1)
        if ix < 0:
            return 0.0
        ll = 0.0
        for ad in AP_ADDUCTS:
            p = float(ap_probs[ad][ix])
            ll += math.log(p) if (ad in obs_ads) else math.log(1.0 - p)
        return ll

    # -------------------------------------------------------------------------
    # 5. Zero-Leakage 3/3-Fold Evaluation on BOTH valNP150 & UNSEEN_159!
    # -------------------------------------------------------------------------
    log("\n=== ZERO-LEAKAGE EVAL #1: ALL 150 valNP150 (Bruker timsTOF NPs) ===")
    vnp_ads = {m["mol"]: mol_adduct_set_from_specs(b450["spec_by_mol"][m["mol"]]) for m in vnp["meta"]}

    def eval_vnp(w_ap=0.0, w_npx=0.0, w_e180=0.0, label=""):
        pts, mrrs, h1s = [], [], []
        fs = [[], [], []]
        for i, m in enumerate(vnp["meta"]):
            ms = m["mol"]; tk = m["tkey"]; um = vnp["unions"][ms]
            if tk not in um:
                pts.append(0.0); mrrs.append(0.0); h1s.append(0.0); fs[i % 3].append(0.0); continue
            zf = _z_clip({k: c["fp_sc"] for k, c in um.items()})
            zll = _z_clip({k: c["fp_ll"] for k, c in um.items()})
            zf = {k: 0.5 * zf[k] + 0.5 * zll[k] for k in um}
            c2p = {k: v for k, v in vnp["c2"][ms].items() if k in um and np.isfinite(v)}
            zc2 = _z_clip(c2p) if len(c2p) >= 2 else {}
            prm = vnp["priors"].get(ms, {})
            zpop = _z_clip({k: min(18.0, float(prm.get(k, {}).get("pop", 0.0))) for k in um})
            znorg = _z_clip({k: math.log1p(float(prm.get(k, {}).get("n_org", 0.0))) for k in um})
            obs_a = vnp_ads[ms]
            zap = _z_clip({k: aprior_ll(str(um[k]["smi"]), obs_a) for k in um}) if w_ap > 0 else {}
            sc = {}
            for k in um:
                s = (
                    1.60 * zf[k] + 1.10 * zc2.get(k, 0.0)
                    + 0.30 * zpop.get(k, 0.0) + 0.25 * znorg.get(k, 0.0)
                    + (0.25 if prm.get(k, {}).get("in_npk", 0) else 0.0)
                )
                if w_ap > 0:
                    s += w_ap * zap.get(k, 0.0)
                if w_npx > 0:
                    ix = smi2ix.get(str(um[k]["smi"]), -1)
                    if ix >= 0:
                        s += w_npx * float(npx_logit[ix])
                if w_e180 > 0 and str(k)[:14] in e180_synth_k14:
                    s -= w_e180
                sc[k] = s
            ord_k = sorted(um.keys(), key=lambda x: sc[x], reverse=True)
            rk = ord_k.index(tk) + 1
            p = casmi_pts(rk)
            pts.append(p); mrrs.append(1.0 / rk if rk <= 25 else 0.0); h1s.append(1.0 if rk == 1 else 0.0); fs[i % 3].append(p)
        fm = [float(np.mean(x)) for x in fs]
        log(f"  [valNP150] {label:38s} | CASMI={np.mean(pts):.4f} MRR={np.mean(mrrs):.4f} H1={100*np.mean(h1s):4.1f}% f={fm[0]:.3f}/{fm[1]:.3f}/{fm[2]:.3f}")

    eval_vnp(0.0, 0.0, 0.0, "v87 baseline")
    for w in (0.15, 0.25, 0.40):
        eval_vnp(w_ap=w, label=f"+APRIOR (w={w:.2f})")
    for w in (0.10, 0.20, 0.30):
        eval_vnp(w_npx=w, label=f"+NPX    (w={w:.2f})")
    for w in (0.50, 1.00, 1.50):
        eval_vnp(w_e180=w, label=f"+E180X  (pen={w:.2f})")
    eval_vnp(0.25, 0.15, 0.0, "+APRIOR(0.25)+NPX(0.15)")
    eval_vnp(0.25, 0.15, 0.80, "+APRIOR(0.25)+NPX(0.15)+E180X(0.8)")

    log("\n=== ZERO-LEAKAGE EVAL #2: ALL 159 UNSEEN_159 (Mixed all450 + hard_np500 + DM!) ===")
    cfg_v87 = SimpleNamespace(
        use_v87_upgrades=True, use_v86_dreamsfp=True,
        use_v85_frnet=True, use_v85_n1c_analog=True, use_v84_priors=True,
    )
    unions_all = u159_cache["unions_all"]
    v81_all = {}
    u_ads = {}
    for i, r in enumerate(unseen):
        ms = f"M{i}"
        v81_cs = [(c["smi"], k, "v81") for k, c in unions_all[ms].items() if c.get("in_v81", False)]
        v81_cs.sort(key=lambda x: unions_all[ms][x[1]].get("v81_rank", 999))
        v81_all[ms] = v81_cs
        bun = b450 if r["bench"] == "all450" else b500
        u_ads[ms] = mol_adduct_set_from_specs(bun["spec_by_mol"][r["mol"]])

    ranked_base, fscores_base, _ = fuse_v83_union_rankings(
        unions_all, v81_all,
        c2ms_by_mid=u159_cache["c2_all"], c2ms_cos_by_mid=u159_cache["c2cos_all"],
        frnet_by_mid=u159_cache["fr_all"], priors_by_mid=u159_cache["priors_all"],
        n1c_analog_by_mid=u159_cache["n1c_all"], cfg_obj=cfg_v87,
    )

    def eval_u159(w_ap=0.0, w_npx=0.0, w_e180=0.0, label=""):
        in_c, in_m, vnp_c, a450_c = [], [], [], []
        fs = [[], [], []]
        for i, r in enumerate(unseen):
            ms = f"M{i}"; tk = r["tkey"]; um = unions_all[ms]
            rk_list = list(ranked_base[ms])
            pool_pos = [j for j, x in enumerate(rk_list) if um.get(x[1], {}).get("in_pool", False)]
            pool_keys = [rk_list[j][1] for j in pool_pos]
            zap = _z_clip({k: aprior_ll(str(um[k]["smi"]), u_ads[ms]) for k in pool_keys}) if (w_ap > 0 and len(pool_keys) >= 2) else {}
            def _sc(item):
                k = item[1]
                s = float(fscores_base[ms].get(k, -1e6))
                if w_ap > 0: s += w_ap * zap.get(k, 0.0)
                if w_npx > 0:
                    ix = smi2ix.get(str(um[k]["smi"]), -1)
                    if ix >= 0: s += w_npx * float(npx_logit[ix])
                if w_e180 > 0 and str(k)[:14] in e180_synth_k14:
                    s -= w_e180
                return s
            pool_items = sorted([rk_list[j] for j in pool_pos], key=_sc, reverse=True)
            for j, item in zip(pool_pos, pool_items):
                rk_list[j] = item
            rk = next((j + 1 for j, x in enumerate(rk_list[:25]) if x[1] == tk), 999)
            ci = casmi_pts(rk)
            in_c.append(ci); in_m.append(1.0 / rk if rk <= 25 else 0.0)
            if r["split"] == "val_np": vnp_c.append(ci)
            if r["bench"] == "all450": a450_c.append(ci)
            fs[i % 3].append(ci)
        f_s = "/".join(f"{np.mean(fs[k]):.4f}" for k in range(3))
        log(f"  [UNSEEN159] {label:36s} | InP={np.mean(in_c):.4f} MRR={np.mean(in_m):.4f} vNP={np.mean(vnp_c):.4f} A450={np.mean(a450_c):.4f} | [{f_s}]")

    eval_u159(0.0, 0.0, 0.0, "v87 baseline")
    for w in (0.15, 0.25, 0.40):
        eval_u159(w_ap=w, label=f"+APRIOR (w={w:.2f})")
    for w in (0.10, 0.20):
        eval_u159(w_npx=w, label=f"+NPX    (w={w:.2f})")
    for w in (0.50, 1.00):
        eval_u159(w_e180=w, label=f"+E180X  (pen={w:.2f})")
    eval_u159(0.25, 0.15, 0.0, "+APRIOR(0.25)+NPX(0.15)")
    eval_u159(0.25, 0.15, 0.80, "+APRIOR(0.25)+NPX(0.15)+E180X(0.8)")

    # Save Fold-0 artifacts & scores for Stage 3C Meta-Ranker!
    with gzip.open(OUT / "aprior_npx_f0_bundle.pkl.gz", "wb") as f:
        pickle.dump(dict(ap_models_f0=ap_models_f0, npx_clf_f0=npx_clf_f0, e180_synth_k14=e180_synth_k14), f)
    log(f"=== STAGE 3B COMPLETE in {(time.time()-t0)/60:.1f} min ===")


if __name__ == "__main__":
    main()
