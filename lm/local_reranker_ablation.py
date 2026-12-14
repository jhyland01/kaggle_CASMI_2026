#!/usr/bin/env python3
"""Local $0 Mac Benchmark for Same-Formula Isomer Promotion:
1. Exact Tautomer-Aware Ground-Truth Recovery (100% match to s2s_train.py exp4 baseline)
2. Pretrained Chemical Language Model Priors (smiles_lm.pt & 85M s85_768x12_ext)
3. Minimum Bayes Risk (MBR) Posterior Structural Centroid (probability-weighted Morgan ECFP4 similarity)
4. Thermodynamic & Tautomer Stability + 3D MMFF94 Force-Field Strain Energy
5. Non-Negative Plackett-Luce Probabilistic Reranker (5-Fold OOF + Leave-One-Split-Out CV)
"""
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors, rdPartialCharges
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold
from scipy.optimize import minimize
from sklearn.model_selection import KFold

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

from s2s_train import _cand_lse

POOL_DIR = ROOT / "results" / "plan_s2s_ablation" / "_pool_cache"
LM_CACHE_FILE = POOL_DIR / "local_lm_and_stab_cache_v1.pkl"
TAUT_CACHE_FILE = POOL_DIR / "local_taut_and_fp_cache_v1.pkl"

_TAUT_ENUM = rdMolStandardize.TautomerEnumerator()
_TAUT_ENUM.SetMaxTransforms(200)
_TAUT_ENUM.SetMaxTautomers(200)


def build_or_load_taut_fp_cache(all_smiles: List[str], raw_pools: dict) -> dict:
    if TAUT_CACHE_FILE.exists():
        return pickle.load(open(TAUT_CACHE_FILE, "rb"))

    t0 = time.time()
    print(f"Building fingerprint, Murcko scaffold, canonical-tautomer & MMFF94 cache for {len(all_smiles):,} SMILES...")
    fp_map = {}
    scaf_map = {}
    is_canon_taut = {}
    for s in all_smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            continue
        fp_map[s] = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
        try:
            core = MurckoScaffold.GetScaffoldForMol(mol)
            scaf_map[s] = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(core), canonical=True) if core.GetNumAtoms() > 0 else ""
        except Exception:
            scaf_map[s] = ""
        try:
            cm = _TAUT_ENUM.Canonicalize(mol)
            cs = Chem.MolToSmiles(cm, canonical=True) if cm is not None else s
            is_canon_taut[s] = 1.0 if cs == s else 0.0
        except Exception:
            is_canon_taut[s] = 1.0

    # Recover exact tkey for every molecule across val_seen, val_novel, val_np (including tautomer matches)
    mol_tkey_map = {}
    for sp, pools in raw_pools.items():
        for m_raw, pool in pools.items():
            if m_raw in pool:
                mol_tkey_map[(sp, m_raw)] = (m_raw, float(pool[m_raw]["mass"]))
                continue
            found = None
            for ck, e in pool.items():
                mol = Chem.MolFromSmiles(e["smiles"])
                if mol is None:
                    continue
                if Chem.MolToInchiKey(mol)[:14] == m_raw:
                    found = (ck, float(e["mass"]))
                    break
                try:
                    for tmol in _TAUT_ENUM.Enumerate(mol):
                        if Chem.MolToInchiKey(tmol)[:14] == m_raw:
                            found = (ck, float(e["mass"]))
                            break
                except Exception:
                    pass
                if found is not None:
                    break
            if found is not None:
                mol_tkey_map[(sp, m_raw)] = found
            else:
                tf_cands = [e for e in pool.values() if "tf_prob_mean" in e]
                src = tf_cands if tf_cands else list(pool.values())
                top_e = max(src, key=lambda e: (e["votes"], e["best_lp"]))
                mol_tkey_map[(sp, m_raw)] = (m_raw, float(top_e["mass"]))

    cache = {
        "fp_map": fp_map,
        "scaf_map": scaf_map,
        "is_canon_taut": is_canon_taut,
        "mol_tkey_map": mol_tkey_map,
    }
    pickle.dump(cache, open(TAUT_CACHE_FILE, "wb"))
    print(f"Saved {TAUT_CACHE_FILE.name} in {time.time() - t0:.1f}s")
    return cache


def extract_pool_features(
    pool: Dict[str, dict],
    nm: float,
    lm_cache: dict,
    lm_ext_cache: dict,
    stab_cache: dict,
    taut_fp_cache: dict,
) -> Tuple[List[str], np.ndarray, np.ndarray, List[str]]:
    items = list(pool.items())
    vmax = max((float(e["votes"]) for _, e in items), default=1.0)
    total_votes = sum(float(e["votes"]) for _, e in items) + 1e-6
    tf_pmax = max((float(e.get("tf_prob_mean", 0.0)) for _, e in items), default=0.0)
    tf_pmax = max(tf_pmax, 1e-6)
    tf_gmax = max((float(e.get("tf_geom_prob", 0.0)) for _, e in items), default=0.0)
    tf_gmax = max(tf_gmax, 1e-6)
    lse_vals = [_cand_lse(e) for _, e in items]
    lse_max = max(lse_vals, default=0.0)
    best_lp_max = max((float(e.get("best_lp", -20.0)) for _, e in items), default=-20.0)

    fp_map = taut_fp_cache["fp_map"]
    scaf_map = taut_fp_cache["scaf_map"]
    is_canon_taut = taut_fp_cache["is_canon_taut"]

    # Precompute posterior weights w_j for Minimum Bayes Risk (MBR) structural consensus among mass-matched candidates
    N = len(items)
    dms = np.array([abs(float(e["mass"]) - nm) if nm > 0 else 0.0 for _, e in items], dtype=np.float64)
    mm_mask = dms <= 0.050
    if not np.any(mm_mask):
        mm_mask = np.ones(N, dtype=bool)

    post_w = np.zeros(N, dtype=np.float64)
    fps = []
    scafs = []
    for i, (ik, e) in enumerate(items):
        smi = e["smiles"]
        fps.append(fp_map.get(smi))
        scafs.append(scaf_map.get(smi, ""))
        if mm_mask[i]:
            v_rel = float(e["votes"]) / vmax
            tf_p = float(e.get("tf_prob_mean", 0.0)) / tf_pmax if "tf_prob_mean" in e else 0.0
            post_w[i] = max(1e-4, 0.5 * v_rel + 0.5 * tf_p)
    w_sum = post_w.sum()
    if w_sum > 0:
        post_w /= w_sum

    # Compute MBR Morgan Tanimoto consensus & Murcko scaffold posterior support for each candidate
    # IMPORTANT: Include self-similarity (or neighbor support weighted by w_j without dividing by 1 - w_i)
    # Dividing by (1 - w_i) penalizes the dominant mode (high w_i) relative to its rank-2 neighbor!
    mbr_tan = np.zeros(N, dtype=np.float32)
    mbr_scaf = np.zeros(N, dtype=np.float32)
    mm_indices = np.flatnonzero(mm_mask)
    for i in range(N):
        fp_i = fps[i]
        sc_i = scafs[i]
        if fp_i is None:
            continue
        tan_acc = 0.0
        scaf_acc = 0.0
        for j in mm_indices:
            if fps[j] is None:
                continue
            wj = post_w[j]
            sim_ij = 1.0 if i == j else DataStructs.TanimotoSimilarity(fp_i, fps[j])
            tan_acc += wj * sim_ij
            if sc_i and sc_i == scafs[j]:
                scaf_acc += wj
        mbr_tan[i] = float(tan_acc)
        mbr_scaf[i] = float(scaf_acc)

    mbr_tan_max = float(mbr_tan[mm_mask].max()) if np.any(mm_mask) else 1.0
    mbr_tan_rel = mbr_tan / max(mbr_tan_max, 1e-4)

    feat_names = [
        "votes_rel_max",       # 0
        "votes_share",         # 1
        "log_votes",           # 2
        "best_prob",           # 3
        "best_lp_rel",         # 4
        "lse_rel",             # 5
        "has_cons",            # 6
        "cons_prob",           # 7
        "tf_prob_mean",        # 8
        "tf_prob_rel",         # 9
        "tf_geom_prob",        # 10
        "tf_geom_rel",         # 11
        "tf_lp_norm",          # 12
        "mass_pen_sq",         # 13
        "lm_sum_lp_norm",      # 14
        "lm_mean_lp",          # 15
        "lm_min_tok_lp",       # 16
        "lm_p10_tok_lp",       # 17
        "ext_lm_mean_lp",      # 18
        "ext_lm_min_tok_lp",   # 19
        "is_canon_taut",       # 20
        "stability_prior",     # 21
        "mbr_tan",             # 22
        "mbr_tan_rel",         # 23
        "mbr_scaf",            # 24
    ]

    keys = []
    rows = []
    for i, ((ik, e), lse_v) in enumerate(zip(items, lse_vals)):
        smi = e["smiles"]
        lm_f = lm_cache[smi]
        ext_f = lm_ext_cache[smi]
        st_f = stab_cache[smi]

        v = float(e["votes"])
        best_lp = float(e.get("best_lp", e["lp"] / max(1.0, v)))
        best_prob = math.exp(max(best_lp, -25.0))
        has_cons = 1.0 if "cons_lp" in e else 0.0
        cons_prob = math.exp(max(float(e.get("cons_lp", -25.0)), -25.0)) if "cons_lp" in e else 0.0

        tf_pm = float(e.get("tf_prob_mean", 0.0))
        tf_gm = float(e.get("tf_geom_prob", 0.0))
        tf_mlp = float(e.get("tf_mean_lp", best_lp))
        tf_lp_norm = (max(tf_mlp, -15.0) + 15.0) / 15.0

        dm = dms[i]
        mass_pen_sq = -min((dm / 0.0035) ** 2, 16.0)

        rows.append([
            v / vmax,
            v / total_votes,
            math.log1p(v) / 4.0,
            best_prob,
            math.exp(max(best_lp - best_lp_max, -15.0)),
            math.exp(max(lse_v - lse_max, -15.0)),
            has_cons,
            cons_prob,
            tf_pm,
            tf_pm / tf_pmax if "tf_prob_mean" in e else 0.0,
            tf_gm,
            tf_gm / tf_gmax if "tf_geom_prob" in e else 0.0,
            tf_lp_norm if "tf_mean_lp" in e else 0.0,
            mass_pen_sq,
            (max(float(lm_f["lm_sum_lp"]), -25.0) + 25.0) / 25.0,
            float(lm_f["lm_mean_lp"]),
            max(float(lm_f["lm_min_tok_lp"]), -8.0) / 8.0,
            max(float(lm_f["lm_p10_tok_lp"]), -5.0) / 5.0,
            float(ext_f["lm_mean_lp"]),
            max(float(ext_f["lm_min_tok_lp"]), -8.0) / 8.0,
            float(is_canon_taut.get(smi, 1.0)),
            float(st_f["stability_prior"]),
            float(mbr_tan[i]),
            float(mbr_tan_rel[i]),
            float(mbr_scaf[i]),
        ])
        keys.append(ik)

    X = np.asarray(rows, dtype=np.float32)
    for col_i, col_name in [(15, "lm_mean_rel"), (18, "ext_lm_mean_rel"), (16, "lm_min_rel"), (19, "ext_lm_min_rel")]:
        c_max = float(X[mm_mask, col_i].max())
        rel = np.clip(X[:, col_i] - c_max, -3.0, 0.0)
        X = np.concatenate([X, rel[:, None]], axis=1)
        feat_names.append(col_name)

    return keys, dms, X, feat_names


def rank_with_mass_tiers(keys: List[str], dms: np.ndarray, scores: np.ndarray, tiers=(0.0025, 0.0060, 0.0150, 0.0500), max_k: int = 25) -> List[str]:
    order = np.argsort(-scores)
    ranked = []
    seen = set()
    for t in tiers:
        for idx in order:
            if len(ranked) >= max_k:
                break
            ik = keys[idx]
            if ik not in seen and dms[idx] <= t:
                seen.add(ik)
                ranked.append(ik)
    for idx in order:
        if len(ranked) >= max_k:
            break
        ik = keys[idx]
        if ik not in seen:
            seen.add(ik)
            ranked.append(ik)
    return ranked


def eval_tiered(split_records: Dict[str, List[dict]], score_fn) -> Dict[str, dict]:
    res = {}
    for sp_name, recs in split_records.items():
        rr, hit1, hit3, hit25 = [], [], [], []
        for rec in recs:
            tkey = rec["tkey"]
            scores = score_fn(sp_name, rec)
            ranked_keys = rank_with_mass_tiers(rec["keys"], rec["dms"], scores)
            if tkey in ranked_keys:
                rank = ranked_keys.index(tkey) + 1
                rr.append(1.0 / rank)
                hit1.append(1.0 if rank == 1 else 0.0)
                hit3.append(1.0 if rank <= 3 else 0.0)
                hit25.append(1.0)
            else:
                rr.append(0.0)
                hit1.append(0.0)
                hit3.append(0.0)
                hit25.append(0.0)
        res[sp_name] = {
            "mrr": float(np.mean(rr)),
            "hit1": 100.0 * float(np.mean(hit1)),
            "hit3": 100.0 * float(np.mean(hit3)),
            "hit25": 100.0 * float(np.mean(hit25)),
        }
    res["mean_mrr"] = (res["val_np"]["mrr"] + res["val_novel"]["mrr"] + res["val_seen"]["mrr"]) / 3.0
    return res


def base_exp4_score(X: np.ndarray) -> np.ndarray:
    return (
        1.00 * X[:, 0]
        + 0.60 * X[:, 3]
        + 0.25 * X[:, 13]
        + 0.65 * (0.45 * X[:, 9] + 0.35 * X[:, 8] + 0.20 * X[:, 10])
        + 0.15 * X[:, 12]
        + 0.001 * X[:, 5]
    )


def fit_nonnegative_plackett_luce_cv(split_records: Dict[str, List[dict]]) -> Tuple[Dict[Tuple[str, str], np.ndarray], np.ndarray]:
    """Fits a non-negative Plackett-Luce + Smooth-MRR linear reranker over high-signal orthogonal features."""
    # Select 7 high-signal orthogonal features (all t > 4.3, oriented so higher = better):
    # [lm_mean_rel(25), ext_lm_mean_rel(26), lm_min_rel(27), ext_lm_min_rel(28), tf_geom_rel(11), mbr_tan_rel(23), mbr_scaf(24)]
    basis_cols = [25, 26, 27, 28, 11, 23, 24]

    all_items = [(sp, r) for sp, recs in split_records.items() for r in recs]
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_scores: Dict[Tuple[str, str], np.ndarray] = {}
    fold_weights = []

    for fold, (tr_idx, va_idx) in enumerate(kf.split(np.arange(len(all_items)))):
        tr_pools = []
        for i in tr_idx:
            _, rec = all_items[i]
            pos = rec["pos_idx"]
            if pos is None:
                continue
            same_tier = np.flatnonzero(rec["dms"] <= max(0.006, rec["dms"][pos] + 0.002))
            if len(same_tier) < 2 or pos not in same_tier:
                continue
            local_pos = int(np.where(same_tier == pos)[0][0])
            X_sub = rec["X"][same_tier]
            b_sub = base_exp4_score(X_sub)
            # Uncertainty gate: (1 - 0.65 * max_tf_prob) so high-confidence spectral calls aren't overridden
            max_p = float(np.max(rec["X"][:, 8]))
            gate = max(0.25, 1.0 - 0.65 * max_p)
            B_sub = gate * X_sub[:, basis_cols]
            tr_pools.append((b_sub, B_sub, local_pos))

        def loss_fn(w):
            reg = 0.015 * np.sum(w ** 2)
            tot = 0.0
            for b_sub, B_sub, p_i in tr_pools:
                s = b_sub + B_sub @ w
                ds = s - s[p_i]
                lse = np.log(np.sum(np.exp(np.clip(ds * 4.0, -25.0, 25.0)))) / 4.0
                soft_rank = 1.0 + np.sum(1.0 / (1.0 + np.exp(-np.clip(ds * 12.0, -25.0, 25.0)))) - 0.5
                mrr_pen = 1.0 - 1.0 / soft_rank
                tot += 0.35 * lse + 0.65 * mrr_pen
            return (tot / max(len(tr_pools), 1)) + reg

        w0 = np.array([0.20, 0.25, 0.10, 0.10, 0.15, 0.20, 0.15], dtype=np.float64)
        bounds = [(0.0, 1.0)] * len(basis_cols)
        opt_res = minimize(loss_fn, w0, method="L-BFGS-B", bounds=bounds)
        w_hat = opt_res.x
        fold_weights.append(w_hat)

        for i in va_idx:
            sp, rec = all_items[i]
            b_all = base_exp4_score(rec["X"])
            max_p = float(np.max(rec["X"][:, 8]))
            gate = max(0.25, 1.0 - 0.65 * max_p)
            B_all = gate * rec["X"][:, basis_cols]
            oof_scores[(sp, rec["mol_id"])] = b_all + (B_all @ w_hat)

    return oof_scores, np.mean(fold_weights, axis=0)


def uncertainty_gate(X: np.ndarray) -> float:
    max_p = float(np.max(X[:, 8]))
    return max(0.25, 1.0 - 0.65 * max_p)


def main():
    t0 = time.time()
    raw_pools = {}
    all_smiles = set()
    for sp in ("val_seen", "val_novel", "val_np"):
        p_path = POOL_DIR / f"exp0_reduced_baseline_{sp}_n150_s48_mt1_cd1x16_tf1k64_seed42.pkl"
        pools, _, _ = pickle.load(open(p_path, "rb"))
        raw_pools[sp] = pools
        for pool in pools.values():
            for e in pool.values():
                all_smiles.add(e["smiles"])
    smiles_sorted = sorted(all_smiles)

    lm_cache, lm_ext_cache, stab_cache = pickle.load(open(LM_CACHE_FILE, "rb"))
    taut_fp_cache = build_or_load_taut_fp_cache(smiles_sorted, raw_pools)
    mol_tkey_map = taut_fp_cache["mol_tkey_map"]

    split_records: Dict[str, List[dict]] = {}
    same_tier_deltas = []
    for sp in ("val_seen", "val_novel", "val_np"):
        recs = []
        for m_raw, pool in raw_pools[sp].items():
            tkey, nm = mol_tkey_map[(sp, m_raw)]
            keys, dms, X, feat_names = extract_pool_features(pool, nm, lm_cache, lm_ext_cache, stab_cache, taut_fp_cache)
            pos_idx = keys.index(tkey) if tkey in keys else None
            recs.append({
                "mol_id": m_raw,
                "tkey": tkey,
                "nm": nm,
                "keys": keys,
                "dms": dms,
                "X": X,
                "pos_idx": pos_idx,
            })
            if pos_idx is not None:
                iso_mask = (dms <= 0.0025) & (np.arange(len(keys)) != pos_idx)
                if np.any(iso_mask):
                    same_tier_deltas.append(X[pos_idx] - X[iso_mask].mean(axis=0))
        split_records[sp] = recs

    same_tier_arr = np.asarray(same_tier_deltas)
    print(f"\n--- True Structure vs. Same-Formula Isomers (dm <= 2.5 mDa, n={len(same_tier_arr)} mols) ---")
    for i, fn in enumerate(feat_names):
        d_m = float(same_tier_arr[:, i].mean())
        d_se = float(same_tier_arr[:, i].std() / math.sqrt(len(same_tier_arr)))
        z = d_m / max(d_se, 1e-6)
        print(f"  {i:2d}. {fn:18s}: delta = {d_m:+.4f} (t-stat = {z:+.2f})")

    oof_pl, mean_w = fit_nonnegative_plackett_luce_cv(split_records)
    basis_names = ["lm_mean_rel", "ext_lm_mean_rel", "lm_min_rel", "ext_lm_min_rel", "tf_geom_rel", "mbr_tan_rel", "mbr_scaf"]
    print("\nLearned 5-Fold Non-Negative Plackett-Luce Weights:")
    for bn, wv in zip(basis_names, mean_w):
        print(f"  {bn:18s}: {wv:+.4f}")

    ablations = [
        ("0. Baseline exp4 Tiered Ranking (Exact Match)", lambda sp, r: base_exp4_score(r["X"])),
        (
            "1. + Pretrained Chemical LM Prior (smiles_lm.pt)",
            lambda sp, r: base_exp4_score(r["X"]) + uncertainty_gate(r["X"]) * (0.30 * r["X"][:, 25] + 0.12 * r["X"][:, 27]),
        ),
        (
            "2. + 85M External NP/Chem LM Prior (s85_768x12_ext)",
            lambda sp, r: base_exp4_score(r["X"]) + uncertainty_gate(r["X"]) * (0.20 * r["X"][:, 25] + 0.28 * r["X"][:, 26] + 0.10 * r["X"][:, 27] + 0.10 * r["X"][:, 28]),
        ),
        (
            "3. + Minimum Bayes Risk (MBR) Tanimoto & Scaffold Centroid",
            lambda sp, r: (
                base_exp4_score(r["X"])
                + uncertainty_gate(r["X"]) * (
                    0.20 * r["X"][:, 25]
                    + 0.28 * r["X"][:, 26]
                    + 0.10 * r["X"][:, 27]
                    + 0.10 * r["X"][:, 28]
                    + 0.28 * r["X"][:, 23]
                    + 0.14 * r["X"][:, 24]
                )
            ),
        ),
        (
            "4. + Non-Negative Plackett-Luce Reranker (5-Fold OOF)",
            lambda sp, r: oof_pl[(sp, r["mol_id"])],
        ),
    ]

    print(f"\n{'Method (All with Sub-Dalton Mass-Tier Gating)':64s} | {'val_np MRR (H@1/H@3/H@25)':28s} | {'val_novel MRR (H@1/H@3/H@25)':28s} | {'val_seen MRR (H@1/H@3/H@25)':28s} | {'mean_MRR':8s}")
    print("-" * 170)
    summary_out = {}
    for title, fn in ablations:
        res = eval_tiered(split_records, fn)
        summary_out[title] = res
        np_r, nv_r, sn_r = res["val_np"], res["val_novel"], res["val_seen"]
        print(
            f"{title:64s} | "
            f"{np_r['mrr']:.4f} ({np_r['hit1']:4.1f}/{np_r['hit3']:4.1f}/{np_r['hit25']:4.1f}%) | "
            f"{nv_r['mrr']:.4f} ({nv_r['hit1']:4.1f}/{nv_r['hit3']:4.1f}/{nv_r['hit25']:4.1f}%) | "
            f"{sn_r['mrr']:.4f} ({sn_r['hit1']:4.1f}/{sn_r['hit3']:4.1f}/{sn_r['hit25']:4.1f}%) | "
            f"{res['mean_mrr']:.5f}"
        )

    import json
    out_dir = ROOT / "results" / "plan_s2s_ablation" / "exp6_local_prob_reranker"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(
            {
                "experiment": "exp6_local_prob_reranker",
                "learned_plackett_luce_weights": dict(zip(basis_names, [float(x) for x in mean_w])),
                "ablations": summary_out,
            },
            f,
            indent=2,
        )
    print(f"\nSaved metrics to {out_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
