"""Controlled Phase 25 DeepCrossAttention (DCA) Pilot & Backbone-8 Full Trainer.

Runs strictly apples-to-apples, zero-leakage experiments comparing standard additive residuals
against Google Research's DeepCrossAttention (ICML 2025, arXiv:2502.06785) on MS/MS Spec2Smiles:
  - Track 1 (`retrofit`):   B3 SWA Unfrozen Continued SFT (No DCA vs Full Encoder+SpecMem+Decoder DCA)
  - Track 2 (`scratch12`):  12-Layer GyroCascade + smiles_lm.pt (No DCA vs Full DCA)
  - Track 3 (`backbone8`):  Full multi-epoch End-to-End Backbone-8 (DCA-GyroSpec2Smiles + SWA)

Zero-Leakage Guarantee:
  - Excludes 100% of `val_np_keys` (`enveda-np-examples`), 100% of `val_novel_keys` (`md5 < 0.02`),
    100% of `Hard-NP-500` keys, and all `val_seen` held-out spectra from training.
  - Pilot selection & rollout evaluation runs ONLY on `Pilot-Val` (disjoint unseen molecules with
    0.000% overlap with train, All-450, AND Hard-NP-500), keeping All-450 and Hard-NP-500 untouched
    for final 6/6-gate benchmark auditing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors
from rdkit.Chem.Descriptors import ExactMolWt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dca_residual import (  # noqa: E402
    DCASmilesDecoder,
    DCASpectralSmilesTransformer,
    GRNv3DepthRouter,
    is_dca_param_name,
)
from s2s_prep import featurize_parquet  # noqa: E402
from s2s_train import (  # noqa: E402
    BayesianCollisionEnergyResolver,
    MassSpecDataset,
    RobustFeatureScaler,
    S2SConfig,
    SmilesTokenizer,
    collate_spectral_batch,
    metric_key,
    parse_candidate,
)

RDLogger.DisableLog("rdApp.*")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


_FORMULA_VEC_CACHE: Dict[str, np.ndarray] = {}


def get_formula_vec(smi: str) -> np.ndarray:
    v = _FORMULA_VEC_CACHE.get(smi)
    if v is not None:
        return v
    vec = np.zeros(12, dtype=np.float32)
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            cnt: Dict[str, int] = {}
            h_cnt = 0
            for a in mol.GetAtoms():
                sym = a.GetSymbol()
                cnt[sym] = cnt.get(sym, 0) + 1
                h_cnt += a.GetTotalNumHs()
            c_c, n_c, o_c = cnt.get("C", 0), cnt.get("N", 0), cnt.get("O", 0)
            p_c, s_c = cnt.get("P", 0), cnt.get("S", 0)
            f_c, cl_c, br_c, i_c = cnt.get("F", 0), cnt.get("Cl", 0), cnt.get("Br", 0), cnt.get("I", 0)
            hal = h_cnt + f_c + cl_c + br_c + i_c
            dbe = max(0.0, c_c + 1.0 - 0.5 * hal + 0.5 * (n_c + p_c))
            vec[:] = [
                c_c / 30.0, h_cnt / 50.0, n_c / 10.0, o_c / 15.0,
                p_c / 4.0, s_c / 4.0, f_c / 6.0, cl_c / 4.0,
                br_c / 4.0, i_c / 4.0, dbe / 15.0, float(n_c % 2),
            ]
    except Exception:
        pass
    _FORMULA_VEC_CACHE[smi] = vec
    return vec


def build_shared_data_bundle(
    data_dir: Path,
    lm_path: Path,
    out_dir: Path,
    forbidden_json: Optional[Path] = None,
    seed: int = 42,
    b3_scaler_ckpt: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load competition spectral arrays once and build strictly leak-free train + disjoint pilot-val splits."""
    t0 = time.time()
    train_features_mmap = np.load(data_dir / "train_features.npy", mmap_mode="r")
    train_offsets = np.load(data_dir / "train_ms2_offsets.npy")
    train_lengths = np.load(data_dir / "train_ms2_lengths.npy")
    train_mzs = np.load(data_dir / "train_ms2_mzs_flat.npy", mmap_mode="r")
    train_ints = np.load(data_dir / "train_ms2_intensities_flat.npy", mmap_mode="r")
    df_train_targets = pq.read_table(data_dir / "train_targets.parquet").to_pandas()

    lib_arr = df_train_targets["ingest_lib"].astype(str).to_numpy()
    adduct_arr = df_train_targets["adduct"].astype(str).to_numpy()
    smiles_arr = df_train_targets["normalized_smiles"].to_numpy()
    key_arr = df_train_targets["inchikey14"].to_numpy()
    train_prec = np.asarray(train_features_mmap[:, 1], dtype=np.float64)
    train_npeaks = np.asarray(train_lengths)

    lm_ckpt = torch.load(lm_path, map_location="cpu", weights_only=False)
    smiles_tokenizer = SmilesTokenizer(dict(lm_ckpt["token_to_id"]))

    # Load forbidden benchmark keys (All-450 + Hard-NP-500)
    forb_all450_unseen: set = set()
    forb_all450_seen: set = set()
    forb_hard500: set = set()
    if forbidden_json is not None and forbidden_json.exists():
        f_obj = json.loads(forbidden_json.read_text())
        forb_all450_unseen = set(f_obj.get("all450_unseen", []))
        forb_all450_seen = set(f_obj.get("all450_seen", []))
        forb_hard500 = set(f_obj.get("hard_np500", []))
        log(f"[Data] loaded forbidden keys: all450_unseen={len(forb_all450_unseen)}, "
            f"all450_seen={len(forb_all450_seen)}, hard_np500={len(forb_hard500)}")

    # Exact B3 pool construction ([80, 1200] Da, max_target_tokens=148, enveda180_cap=2, max_spectra_per_mol=5)
    in_window = (train_prec >= 80.0) & (train_prec <= 1200.0)
    valid_row = (train_npeaks >= 1) & pd.notna(smiles_arr) & pd.notna(key_arr)
    pool_pos = np.flatnonzero(valid_row & in_window)

    token_re = re.compile(SmilesTokenizer.REGEX_PATTERN)
    pool_unique_smiles = pd.unique(smiles_arr[pool_pos])
    tok_len = {s: len(token_re.findall(s)) for s in pool_unique_smiles}
    too_long = np.fromiter((tok_len[s] > 148 for s in smiles_arr[pool_pos]), dtype=bool, count=len(pool_pos))
    pool_idx = pool_pos[~too_long]

    _cap = pd.DataFrame({"row": pool_idx, "key": key_arr[pool_idx], "e180": lib_arr[pool_idx] == "enveda-180"})
    _cap = _cap.sample(frac=1.0, random_state=seed).sort_values("e180", kind="stable")
    _cap["n"] = _cap.groupby("key", sort=False).cumcount()
    _only_e180 = _cap.groupby("key")["e180"].transform("all").to_numpy()
    _keep = _cap["n"].to_numpy() < np.where(_only_e180, 2, 5)
    pool_idx = np.sort(_cap.loc[_keep, "row"].to_numpy())

    # Exact B3 held-out splits (MD5 hash < 0.02 + all enveda-np-examples + val_seen rows)
    EVAL_ADDUCTS = ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+K]+", "[M+Cl]-", "[M+CH2O2-H]-"]
    NP_VAL_LIB = "enveda-np-examples"
    _all_keys = pd.unique(key_arr[pd.notna(key_arr)])
    _hash = pd.Series(
        [int(hashlib.md5(str(k).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF for k in _all_keys],
        index=_all_keys,
    )
    _key_s = pd.Series(key_arr)
    _row_ok = (
        pd.notna(key_arr)
        & np.isin(adduct_arr, EVAL_ADDUCTS)
        & (train_npeaks >= 3)
        & (train_prec >= 100.0)
        & (train_prec <= 1000.0)
    )

    def _pick(rows, per_mol, n_mols=None):
        rows = np.asarray(rows, dtype=np.int64)
        df = pd.DataFrame({
            "row": rows,
            "key": key_arr[rows],
            "o": (rows.astype(np.uint64) * np.uint64(2654435761)) % np.uint64(2 ** 32),
        })
        df = df.sort_values("o").groupby("key", sort=False).head(per_mol)
        if n_mols is not None:
            keep = _hash[pd.unique(df["key"])].sort_values().index[:n_mols]
            df = df[df["key"].isin(set(keep))]
        return np.sort(df["row"].to_numpy())

    _np_rows = np.flatnonzero((lib_arr == NP_VAL_LIB) & _row_ok)
    val_np_keys = set(key_arr[_np_rows])
    val_novel_keys = set(_hash.index[_hash.to_numpy() < 0.02]) - val_np_keys

    _seen_cand = set(_hash.index[(_hash.to_numpy() >= 0.02) & (_hash.to_numpy() < 0.04)]) - val_np_keys
    _sr = np.flatnonzero(_row_ok & (lib_arr == "enveda-180") & _key_s.isin(_seen_cand).to_numpy())
    _sr = _sr[pd.Series(key_arr[_sr]).map(pd.Series(key_arr[_sr]).value_counts()).to_numpy() >= 3]
    val_seen_idx = _pick(_sr, 2, n_mols=150)

    # Strictly hold out ALL val_np_keys, val_novel_keys, AND any benchmark unseen keys (All-450 unseen + Hard-NP-500)
    forb_train_keys = val_np_keys | val_novel_keys | forb_all450_unseen | forb_hard500
    _held = _key_s.isin(forb_train_keys).to_numpy()
    train_idx = np.sort(np.setdiff1d(pool_idx[~_held[pool_idx]], val_seen_idx))
    train_key_set = set(pd.unique(key_arr[train_idx]).astype(str).tolist())
    assert not (train_key_set & forb_train_keys), "LEAK: held-out or benchmark molecule in train_idx!"
    assert not (train_key_set & forb_all450_unseen), "LEAK: All-450 unseen molecule in train_idx!"
    assert not (train_key_set & forb_hard500), "LEAK: Hard-NP-500 molecule in train_idx!"

    # Build DISJOINT Pilot-Val splits (0% overlap with train, All-450, AND Hard-NP-500!)
    forb_bench_all = forb_all450_unseen | forb_all450_seen | forb_hard500
    val_pool_idx = np.sort(pool_idx[_key_s.iloc[pool_idx].isin(val_novel_keys | val_np_keys).to_numpy()])
    val_pool_disjoint = val_pool_idx[~_key_s.iloc[val_pool_idx].isin(forb_bench_all).to_numpy()]

    val_np_nll_idx = val_pool_disjoint[lib_arr[val_pool_disjoint] != "enveda-180"]
    val_tims_nll_idx = val_pool_disjoint[lib_arr[val_pool_disjoint] == "enveda-180"]
    # Cap NLL eval sets to deterministic 2,500 spectra each for fast exact mid-run & end-run NLL/MI
    rng_v = np.random.default_rng(seed + 101)
    if len(val_np_nll_idx) > 2500:
        val_np_nll_idx = np.sort(rng_v.choice(val_np_nll_idx, 2500, replace=False))
    if len(val_tims_nll_idx) > 2500:
        val_tims_nll_idx = np.sort(rng_v.choice(val_tims_nll_idx, 2500, replace=False))

    # Disjoint rollout evaluation molecules: 80 unseen NP/non-e180 + 80 unseen timsTOF/e180
    roll_ok = _row_ok & ~_key_s.isin(forb_bench_all | train_key_set).to_numpy()
    roll_np_cand = np.flatnonzero(roll_ok & _key_s.isin(val_np_keys | val_novel_keys).to_numpy() & (lib_arr != "enveda-180"))
    roll_tims_cand = np.flatnonzero(roll_ok & _key_s.isin(val_novel_keys).to_numpy() & (lib_arr == "enveda-180"))
    roll_np_rows = _pick(roll_np_cand, per_mol=3, n_mols=80)
    roll_tims_rows = _pick(roll_tims_cand, per_mol=3, n_mols=80)

    # Assert 0% overlap everywhere
    r_np_k = set(key_arr[roll_np_rows])
    r_tm_k = set(key_arr[roll_tims_rows])
    assert not ((r_np_k | r_tm_k) & (train_key_set | forb_bench_all)), "LEAK in pilot rollout eval sets!"

    # Fit or load cached Bayesian Collision Energy Resolver strictly on train_idx
    ce_cache_file = out_dir.parent / f"_dca_ce_cache_s{seed}.npz"
    if ce_cache_file.exists():
        train_ce_resolved = np.load(ce_cache_file)["train_ce"]
        log(f"[Data] loaded cached resolved CE array from {ce_cache_file.name}")
    else:
        ce_resolver = BayesianCollisionEnergyResolver(seed=seed).fit(
            train_idx, train_features_mmap, train_offsets, train_lengths, train_mzs, train_ints, adduct_arr, key_arr
        )
        active_rows = np.unique(np.concatenate([train_idx, val_np_nll_idx, val_tims_nll_idx, roll_np_rows, roll_tims_rows]))
        train_ce_resolved = ce_resolver.resolve(
            train_features_mmap, train_offsets, train_lengths, train_mzs, train_ints, adduct_arr,
            split_label="dca_active", only_rows=active_rows,
        )
        ce_cache_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez(ce_cache_file, train_ce=train_ce_resolved)

    # Fit RobustFeatureScaler strictly on train_idx (exact same protocol as B3)
    fit_rows = (
        train_idx
        if len(train_idx) <= 500_000
        else np.sort(np.random.default_rng(seed).choice(train_idx, 500_000, replace=False))
    )
    fit_mat = np.nan_to_num(np.asarray(train_features_mmap[fit_rows], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    fit_mat[:, 2] = train_ce_resolved[fit_rows]
    feature_scaler = RobustFeatureScaler.fit(fit_mat, clip=100.0)

    # Also read B3's exact saved scaler if doing Track 1 retrofit (so Step-0 is bit-identical to B3!)
    b3_scaler = None
    if b3_scaler_ckpt is not None and b3_scaler_ckpt.exists():
        b3_ck = torch.load(b3_scaler_ckpt, map_location="cpu", weights_only=False)
        if "scaler" in b3_ck:
            sc_d = b3_ck["scaler"]
            b3_scaler = RobustFeatureScaler(sc_d["median"], sc_d["scale"], sc_d.get("clip", 100.0))

    # Non-e180 2x oversample (exact B3 recipe!)
    _non_e180 = train_idx[lib_arr[train_idx] != "enveda-180"]
    train_fit_idx = np.concatenate([train_idx, _non_e180])

    # Precompute tokenized SMILES dictionary for active rows
    all_active = np.unique(np.concatenate([train_idx, val_np_nll_idx, val_tims_nll_idx, roll_np_rows, roll_tims_rows]))
    active_smiles = pd.unique(smiles_arr[all_active]).tolist()
    smi_variants = {
        smi: [[smiles_tokenizer.token_to_id.get(t, smiles_tokenizer.unk_idx) for t in smiles_tokenizer.tokenize(smi)]]
        for smi in active_smiles
    }

    # Build homogeneous-adduct multi-CE partner map strictly on train_idx (exact B3 recipe!)
    _h_grps: Dict[Tuple[str, int, int], List[int]] = {}
    for _r in train_idx:
        _ri = int(_r)
        _ik = str(key_arr[_ri])
        _im = int(round(float(train_features_mmap[_ri, 0])))
        _pm = int(round(float(train_features_mmap[_ri, 1]) * 5.0))
        _lst = _h_grps.setdefault((_ik, _im, _pm), [])
        if len(_lst) < 8:
            _lst.append(_ri)
    homog_partner_map: Dict[int, tuple] = {}
    for _grp_rows in _h_grps.values():
        if len(_grp_rows) >= 2:
            for _ri in _grp_rows:
                homog_partner_map[_ri] = tuple(x for x in _grp_rows if x != _ri)

    log(
        f"[Data] READY in {time.time() - t0:.1f}s | train_idx={len(train_idx):,} (fit={len(train_fit_idx):,}, "
        f"{len(train_key_set):,} mols) | pilot_val_np={len(val_np_nll_idx):,} | pilot_val_tims={len(val_tims_nll_idx):,} | "
        f"roll_np={len(r_np_k)} mols ({len(roll_np_rows)} sp) | roll_tims={len(r_tm_k)} mols ({len(roll_tims_rows)} sp) | "
        f"0.000% benchmark overlap verified!"
    )
    return {
        "features": train_features_mmap,
        "offsets": train_offsets,
        "lengths": train_lengths,
        "mzs": train_mzs,
        "ints": train_ints,
        "smiles_arr": smiles_arr,
        "key_arr": key_arr,
        "lib_arr": lib_arr,
        "ce_resolved": train_ce_resolved,
        "scaler_fresh": feature_scaler,
        "scaler_b3": b3_scaler or feature_scaler,
        "tokenizer": smiles_tokenizer,
        "lm_ckpt": lm_ckpt,
        "smi_variants": smi_variants,
        "homog_partner_map": homog_partner_map,
        "train_idx": train_idx,
        "train_fit_idx": train_fit_idx,
        "val_np_nll_idx": val_np_nll_idx,
        "val_tims_nll_idx": val_tims_nll_idx,
        "roll_np_rows": roll_np_rows,
        "roll_tims_rows": roll_tims_rows,
    }


@torch.no_grad()
def evaluate_nll_and_mi(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    vocab_size: int,
    device: torch.device,
    amp_dtype: torch.dtype,
    mi_batches: int = 16,
) -> Dict[str, float]:
    model.eval()
    tot_loss = 0.0
    n_b = 0
    shuf_diff = 0.0
    n_mi = 0
    for i, batch in enumerate(loader):
        feats = batch["features"].to(device, non_blocking=True)
        mzs = batch["mzs"].to(device, non_blocking=True)
        ints = batch["intensities"].to(device, non_blocking=True)
        lens = batch["lengths"].to(device, non_blocking=True)
        dec_in = batch["decoder_input_ids"].to(device, non_blocking=True)
        tgt = batch["target_ids"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
            logits = model(feats, mzs, ints, lens, dec_in)
            loss = criterion(logits.float().reshape(-1, vocab_size), tgt.reshape(-1))
            if i < mi_batches and feats.shape[0] > 1:
                perm = torch.roll(torch.arange(feats.shape[0], device=device), shifts=1)
                s_logits = model(feats[perm], mzs[perm], ints[perm], lens[perm], dec_in)
                s_loss = criterion(s_logits.float().reshape(-1, vocab_size), tgt.reshape(-1))
                shuf_diff += float(s_loss.item() - loss.item())
                n_mi += 1
        tot_loss += float(loss.item())
        n_b += 1
    avg_loss = tot_loss / max(1, n_b)
    return {
        "nll": round(avg_loss, 5),
        "ppl": round(math.exp(min(avg_loss, 20.0)), 3),
        "spec_mi_nats": round(shuf_diff / max(1, n_mi), 5),
    }


@torch.no_grad()
def evaluate_pure_denovo_rollouts(
    model: DCASpectralSmilesTransformer,
    bundle: Dict[str, Any],
    rows: np.ndarray,
    scaler: RobustFeatureScaler,
    device: torch.device,
    amp_dtype: torch.dtype,
    num_samples: int = 16,
    gen_batch_size: int = 16,
    max_gen_len: int = 128,
) -> Dict[str, Any]:
    """Pure first-principles generator evaluation (LIB_WEIGHT=0, zero reranker crutches!).

    Aggregates multi-spectrum candidate log-sum-exp probability per molecule and measures:
      validity%, on_mass_5mDa%, formula_top1%, formula_pool%, hit1%, hit16%, mrr, tanimoto_top1, tanimoto_best.
    """
    model.eval()
    tok = bundle["tokenizer"]
    ds = MassSpecDataset(
        indices=rows,
        features=bundle["features"],
        offsets=bundle["offsets"],
        lengths=bundle["lengths"],
        mzs=bundle["mzs"],
        ints=bundle["ints"],
        smiles_arr=bundle["smiles_arr"],
        max_peaks=128,
        min_peak_rel_int=0.002,
        min_keep_peaks=8,
        feature_idx=[0, 1, 2, 3, 4, 5, 6, 7],
        scaler=scaler,
        smi_variants=bundle["smi_variants"],
        bos_idx=tok.bos_idx,
        eos_idx=tok.eos_idx,
        ce_override=bundle["ce_resolved"],
        augment_p=0.0,
    )
    collate_fn = partial(collate_spectral_batch, pad_idx=tok.pad_idx)
    loader = DataLoader(ds, batch_size=gen_batch_size, shuffle=False, num_workers=2, collate_fn=collate_fn)

    mol_pools: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    mol_gt_smi: Dict[str, str] = {}
    mol_gt_nm: Dict[str, float] = {}
    n_total_gen = 0
    n_valid_gen = 0

    row_cursor = 0
    for batch in loader:
        bsz = batch["features"].shape[0]
        batch_rows = rows[row_cursor : row_cursor + bsz]
        row_cursor += bsz

        feats = batch["features"].to(device, non_blocking=True)
        mzs = batch["mzs"].to(device, non_blocking=True)
        ints = batch["intensities"].to(device, non_blocking=True)
        lens = batch["lengths"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
            gen_ids, gen_lps = model.generate(
                feats, mzs, ints, lens,
                max_len=max_gen_len,
                num_samples=num_samples,
                multi_temp_schedule=True,
                return_logprobs=True,
            )

        gen_ids_np = gen_ids.cpu().numpy()
        gen_lps_np = gen_lps.cpu().numpy()
        for bi in range(bsz):
            r_idx = int(batch_rows[bi])
            ik = str(bundle["key_arr"][r_idx])
            gt_smi = str(bundle["smiles_arr"][r_idx])
            mol_gt_smi.setdefault(ik, gt_smi)
            mol_gt_nm.setdefault(ik, float(bundle["features"][r_idx, 7]))
            pool = mol_pools[ik]

            for si in range(num_samples):
                n_total_gen += 1
                raw_s = tok.decode(gen_ids_np[bi, si].tolist())
                lp = float(gen_lps_np[bi, si])
                parsed = parse_candidate(raw_s)
                if parsed is None:
                    continue
                n_valid_gen += 1
                canon_smi, mkey, exact_mw = parsed
                rec = pool.get(mkey)
                if rec is None:
                    pool[mkey] = {"smi": canon_smi, "mw": exact_mw, "lps": [lp], "best_lp": lp}
                else:
                    rec["lps"].append(lp)
                    if lp > rec["best_lp"]:
                        rec["best_lp"] = lp
                        rec["smi"] = canon_smi

    # Score molecules by pure generator probability + continuous exact-mass prior (same as s2s_train baseline!)
    mrrs, hit1s, hit_pools, m5_top1s, form_top1s, form_pools, tan_top1s, tan_bests = [], [], [], [], [], [], [], []
    for ik, gt_smi in mol_gt_smi.items():
        gt_key = metric_key(gt_smi)
        gt_mol = Chem.MolFromSmiles(gt_smi)
        if gt_key is None or gt_mol is None:
            continue
        gt_form = rdMolDescriptors.CalcMolFormula(gt_mol)
        gt_fp = AllChem.GetMorganFingerprintAsBitVect(gt_mol, 2, nBits=2048)
        gt_nm = float(ExactMolWt(gt_mol))

        pool = mol_pools.get(ik, {})
        scored = []
        for mk, rec in pool.items():
            lps = np.asarray(rec["lps"], dtype=np.float64)
            m_lp = float(lps.max())
            lse_lp = m_lp + math.log(float(np.exp(lps - m_lp).sum()))
            dm = abs(float(rec["mw"]) - gt_nm)
            # Pure generator + exact neutral mass prior (no C2MS/FP/external retrieval!)
            mass_pen = -0.25 * min(20.0, (dm / 0.0035) ** 2)
            sc = 0.60 * rec["best_lp"] + 0.40 * lse_lp + mass_pen
            scored.append((sc, mk, rec["smi"], dm))
        scored.sort(key=lambda x: x[0], reverse=True)
        top_list = scored[:25]

        rank = None
        for idx, (_, mk, _, _) in enumerate(top_list, start=1):
            if mk == gt_key:
                rank = idx
                break
        mrrs.append(1.0 / rank if rank is not None else 0.0)
        hit1s.append(1.0 if rank == 1 else 0.0)
        hit_pools.append(1.0 if rank is not None else 0.0)

        if top_list:
            _, _, s1, dm1 = top_list[0]
            m5_top1s.append(1.0 if dm1 <= 0.005 else 0.0)
            m1 = Chem.MolFromSmiles(s1)
            f1 = rdMolDescriptors.CalcMolFormula(m1) if m1 is not None else ""
            form_top1s.append(1.0 if f1 == gt_form else 0.0)
            t1 = DataStructs.TanimotoSimilarity(gt_fp, AllChem.GetMorganFingerprintAsBitVect(m1, 2, nBits=2048)) if m1 is not None else 0.0
            tan_top1s.append(float(t1))

            best_t = t1
            has_form = (f1 == gt_form)
            for _, _, sk, _ in top_list[1:]:
                mk_mol = Chem.MolFromSmiles(sk)
                if mk_mol is not None:
                    if not has_form and rdMolDescriptors.CalcMolFormula(mk_mol) == gt_form:
                        has_form = True
                    tk = DataStructs.TanimotoSimilarity(gt_fp, AllChem.GetMorganFingerprintAsBitVect(mk_mol, 2, nBits=2048))
                    if tk > best_t:
                        best_t = float(tk)
            tan_bests.append(best_t)
            form_pools.append(1.0 if has_form else 0.0)
        else:
            m5_top1s.append(0.0)
            form_top1s.append(0.0)
            form_pools.append(0.0)
            tan_top1s.append(0.0)
            tan_bests.append(0.0)

    n_m = max(1, len(mrrs))
    return {
        "n_molecules": len(mrrs),
        "validity_pct": round(100.0 * n_valid_gen / max(1, n_total_gen), 2),
        "mrr": round(float(np.mean(mrrs)), 5),
        "hit1_pct": round(100.0 * float(np.mean(hit1s)), 2),
        "hit_pool_pct": round(100.0 * float(np.mean(hit_pools)), 2),
        "mass_5mDa_top1_pct": round(100.0 * float(np.mean(m5_top1s)), 2),
        "formula_top1_pct": round(100.0 * float(np.mean(form_top1s)), 2),
        "formula_pool_pct": round(100.0 * float(np.mean(form_pools)), 2),
        "tanimoto_top1": round(float(np.mean(tan_top1s)), 4),
        "tanimoto_best": round(float(np.mean(tan_bests)), 4),
    }


def run_arm(
    arm_name: str,
    bundle: Dict[str, Any],
    out_dir: Path,
    *,
    init_mode: str,             # "b3_retrofit" | "scratch_lm"
    b3_ckpt_path: Optional[Path],
    num_encoder_layers: int,
    use_encoder_dca: bool,
    use_spec_mem_dca: bool,
    use_decoder_dca: bool,
    use_kmd_vernier: bool = False,
    dropout: float = 0.08,
    weight_decay: float = 0.015,
    batch_size: int = 128,
    grad_accum: int = 2,
    max_steps: int = 1200,
    epochs_full: int = 0,       # if > 0, overrides max_steps and runs full epochs with SWA
    base_lr: float = 3.5e-4,
    lm_lr_mult: float = 0.05,
    dca_lr: float = 3.5e-4,
    warmup_ratio: float = 0.05,
    freeze_lm_ratio: float = 0.04,
    seed: int = 42,
    eval_rollout_samples: int = 16,
    save_fp16: bool = True,
) -> Dict[str, Any]:
    """Run one cleanly isolated experimental arm with deterministic seed & identical batch order."""
    arm_dir = out_dir / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    tok = bundle["tokenizer"]
    lm_ckpt = bundle["lm_ckpt"]
    dc = lm_ckpt["decoder_config"]

    scaler = bundle["scaler_b3"] if init_mode == "b3_retrofit" else bundle["scaler_fresh"]

    cfg = S2SConfig(
        in_features=8,
        d_model=int(dc["d_model"]),
        nhead=int(dc["n_heads"]),
        num_encoder_layers=int(num_encoder_layers),
        num_decoder_layers=int(dc["n_layers"]),
        dim_feedforward=int(round(float(dc["ff_mult"]) * int(dc["d_model"]))),
        ff_mult=float(dc["ff_mult"]),
        decoder_mlp=str(dc["mlp"]),
        decoder_pos=str(dc["pos"]),
        dropout=float(dropout),
        max_smiles_len=int(dc["max_len"]),
        max_mz=2000.0,
        n_prec_tokens=4,
        encoder_arch="gyro_cascade_v3",
        d_edge=48,
        n_tri_peaks=32,
        use_phys_obs_encoder=True,
        use_formula_aux_head=True,
        formula_loss_weight=0.08,
        use_multi_temp_schedule=True,
        lib_weight=0.0,
    )

    model = DCASpectralSmilesTransformer(
        vocab_size=len(tok),
        cfg=cfg,
        pad_idx=tok.pad_idx,
        bos_idx=tok.bos_idx,
        eos_idx=tok.eos_idx,
        use_encoder_dca=use_encoder_dca,
        use_spec_mem_dca=use_spec_mem_dca,
        use_decoder_dca=use_decoder_dca,
        use_kmd_vernier=use_kmd_vernier,
        dca_max_dyn=2.0,
    ).to(device)
    with torch.no_grad():
        model.feat_median.copy_(torch.from_numpy(scaler.median).to(device))
        model.feat_scale.copy_(torch.from_numpy(scaler.scale).to(device))

    pretrained_dec_keys: set = set()
    if init_mode == "b3_retrofit":
        assert b3_ckpt_path is not None and b3_ckpt_path.exists(), f"Missing B3 ckpt: {b3_ckpt_path}"
        b3_ck = torch.load(b3_ckpt_path, map_location="cpu", weights_only=False)
        miss, unexp = model.load_state_dict(b3_ck["state_dict"], strict=False)
        assert not unexp, f"[{arm_name}] Unexpected keys from B3: {unexp[:5]}"
        bad_m = [k for k in miss if not (is_dca_param_name(k) or k.startswith("kmd_vernier."))]
        assert not bad_m, f"[{arm_name}] Missing core B3 keys: {bad_m[:5]}"
        pretrained_dec_keys = {f"smiles_decoder.{k}" for k in lm_ckpt["state_dict"].keys()}
        log(f"[{arm_name}] retrofitted B3 ({b3_ckpt_path.name}): loaded {len(b3_ck['state_dict'])} tensors, "
            f"{len(miss)} new DCA/KMD tensors")
    elif init_mode == "scratch_lm":
        lm_sd = lm_ckpt["state_dict"]
        miss, unexp = model.smiles_decoder.load_state_dict(lm_sd, strict=False)
        assert not unexp, f"[{arm_name}] Unexpected keys from smiles_lm: {unexp[:5]}"
        bad_m = [
            k for k in miss
            if not (".ln_x." in k or ".xattn." in k or k.endswith(".x_gate") or is_dca_param_name("smiles_decoder." + k))
        ]
        assert not bad_m, f"[{arm_name}] Missing core LM keys: {bad_m[:5]}"
        pretrained_dec_keys = {f"smiles_decoder.{k}" for k in lm_sd.keys()}
        log(f"[{arm_name}] scratch {num_encoder_layers}L encoder + warmstarted {len(lm_sd)} SmilesDecoder tensors "
            f"(enc_dca={use_encoder_dca}, spec_mem_dca={use_spec_mem_dca}, dec_dca={use_decoder_dca}, kmd={use_kmd_vernier})")
    else:
        raise ValueError(f"Unknown init_mode: {init_mode}")

    # Re-seed right after model initialization so DataLoader shuffling is 100% identical across Control & DCA arms!
    seed_everything(seed + 777)

    ds_common = dict(
        features=bundle["features"],
        offsets=bundle["offsets"],
        lengths=bundle["lengths"],
        mzs=bundle["mzs"],
        ints=bundle["ints"],
        smiles_arr=bundle["smiles_arr"],
        max_peaks=128,
        min_peak_rel_int=0.002,
        min_keep_peaks=8,
        feature_idx=[0, 1, 2, 3, 4, 5, 6, 7],
        scaler=scaler,
        smi_variants=bundle["smi_variants"],
        bos_idx=tok.bos_idx,
        eos_idx=tok.eos_idx,
        ce_override=bundle["ce_resolved"],
    )
    train_ds = MassSpecDataset(
        indices=bundle["train_fit_idx"],
        augment_p=0.0,
        homog_partner_map=bundle["homog_partner_map"],
        homog_multi_ce_prob=0.20,
        sft_marlin_peak_dropout_p=0.25,
        **ds_common,
    )
    val_np_ds = MassSpecDataset(indices=bundle["val_np_nll_idx"], augment_p=0.0, **ds_common)
    val_tims_ds = MassSpecDataset(indices=bundle["val_tims_nll_idx"], augment_p=0.0, **ds_common)

    collate_fn = partial(collate_spectral_batch, pad_idx=tok.pad_idx)
    g_dl = torch.Generator().manual_seed(seed + 1000)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, generator=g_dl,
        num_workers=2, pin_memory=True, collate_fn=collate_fn, persistent_workers=True,
    )
    val_np_loader = DataLoader(val_np_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate_fn)
    val_tims_loader = DataLoader(val_tims_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate_fn)

    # Clean parameter grouping: NEVER apply weight decay to DCA base_w (init=1.0), norms, biases, or gates!
    g_new_decay, g_new_nodecay, g_dca_decay, g_dca_nodecay, g_lm_decay, g_lm_nodecay = [], [], [], [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        no_wd = bool(getattr(p, "_no_weight_decay", False)) or (p.dim() < 2) or n.endswith((".x_gate", ".edge_val_gate"))
        if is_dca_param_name(n):
            (g_dca_nodecay if no_wd else g_dca_decay).append(p)
        elif n in pretrained_dec_keys:
            (g_lm_nodecay if no_wd else g_lm_decay).append(p)
        else:
            (g_new_nodecay if no_wd else g_new_decay).append(p)

    lm_lr = base_lr * lm_lr_mult
    param_groups = [
        {"params": g_new_decay, "lr": base_lr, "weight_decay": weight_decay},
        {"params": g_new_nodecay, "lr": base_lr, "weight_decay": 0.0},
        {"params": g_dca_decay, "lr": dca_lr, "weight_decay": weight_decay},
        {"params": g_dca_nodecay, "lr": dca_lr, "weight_decay": 0.0},
        {"params": g_lm_decay, "lr": lm_lr, "weight_decay": weight_decay},
        {"params": g_lm_nodecay, "lr": lm_lr, "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(param_groups, lr=base_lr, betas=(0.9, 0.95))

    steps_per_epoch = max(1, math.ceil(len(train_loader) / float(grad_accum)))
    if epochs_full > 0:
        total_steps = steps_per_epoch * epochs_full
        n_epochs_loop = epochs_full
    else:
        total_steps = int(max_steps)
        n_epochs_loop = max(1, math.ceil(total_steps / float(steps_per_epoch)))

    warmup_steps = max(20, int(round(total_steps * warmup_ratio)))
    freeze_lm_steps = int(round(total_steps * freeze_lm_ratio)) if (init_mode == "scratch_lm") else 0
    min_lr_ratio = 1e-6 / max(base_lr, 1e-12)

    def _main_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    def _lm_lambda(step: int) -> float:
        if step < freeze_lm_steps:
            return 0.0
        s = step - freeze_lm_steps
        if s < warmup_steps:
            return float(s + 1) / float(max(1, warmup_steps))
        prog = min(1.0, float(s - warmup_steps) / float(max(1, total_steps - freeze_lm_steps - warmup_steps)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = LambdaLR(
        optimizer,
        lr_lambda=[_main_lambda, _main_lambda, _main_lambda, _main_lambda, _lm_lambda, _lm_lambda],
    )
    criterion = nn.CrossEntropyLoss(ignore_index=tok.pad_idx)
    grad_scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    n_total_params = sum(p.numel() for p in model.parameters())
    n_dca_params = sum(p.numel() for n, p in model.named_parameters() if is_dca_param_name(n))
    log(
        f"[{arm_name}] params={n_total_params:,} (dca={n_dca_params:,}, {100.0 * n_dca_params / n_total_params:.3f}%) | "
        f"total_steps={total_steps:,} (steps/ep={steps_per_epoch:,}, eff_bs={batch_size * grad_accum}) | "
        f"lr={base_lr:.2e}, dca_lr={dca_lr:.2e}, lm_lr={lm_lr:.2e}, amp={amp_dtype}"
    )

    # Step-0 Baseline Evaluation (proves exact identity at Step 0!)
    v0_np = evaluate_nll_and_mi(model, val_np_loader, criterion, len(tok), device, amp_dtype)
    v0_tims = evaluate_nll_and_mi(model, val_tims_loader, criterion, len(tok), device, amp_dtype)
    v0_mean = round(0.5 * (v0_np["nll"] + v0_tims["nll"]), 5)
    log(
        f"[{arm_name}] STEP 0 | val_np={v0_np['nll']:.5f} (MI={v0_np['spec_mi_nats']:+.4f}) | "
        f"val_tims={v0_tims['nll']:.5f} (MI={v0_tims['spec_mi_nats']:+.4f}) | mean={v0_mean:.5f}"
    )

    history: List[Dict[str, Any]] = [
        {"step": 0, "elapsed_s": 0.0, "val_np": v0_np, "val_tims": v0_tims, "val_mean_nll": v0_mean}
    ]
    best_mean_nll = v0_mean
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    swa_states: List[Tuple[float, Dict[str, torch.Tensor]]] = []
    eval_points = (
        sorted({int(round(total_steps * f)) for f in (0.25, 0.50, 0.75, 1.0)})
        if epochs_full == 0
        else sorted({steps_per_epoch * e for e in range(1, epochs_full + 1)} | {steps_per_epoch // 2})
    )
    eval_set = set(eval_points)

    t_start = time.time()
    global_step = 0
    accum_cnt = 0
    run_loss = 0.0
    run_n = 0
    lm_all_params = g_lm_decay + g_lm_nodecay
    optimizer.zero_grad(set_to_none=True)

    for ep in range(1, n_epochs_loop + 1):
        model.train()
        for step_in_ep, batch in enumerate(train_loader):
            if global_step >= total_steps:
                break
            if accum_cnt == 0:
                lm_active = global_step >= freeze_lm_steps
                for p in lm_all_params:
                    if p.requires_grad != lm_active:
                        p.requires_grad_(lm_active)

            feats = batch["features"].to(device, non_blocking=True)
            mzs = batch["mzs"].to(device, non_blocking=True)
            ints = batch["intensities"].to(device, non_blocking=True)
            lens = batch["lengths"].to(device, non_blocking=True)
            dec_in = batch["decoder_input_ids"].to(device, non_blocking=True)
            tgt = batch["target_ids"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                logits, mem_out = model(feats, mzs, ints, lens, dec_in, return_memory=True)
                ce_loss = criterion(logits.float().reshape(-1, len(tok)), tgt.reshape(-1))
                f_tgt_np = np.stack([get_formula_vec(s) for s in batch["targets"]["normalized_smiles"]])
                f_tgt = torch.from_numpy(f_tgt_np).to(device, non_blocking=True)
                f_pred = model.predict_formula(mem_out).float()
                f_loss = F.smooth_l1_loss(f_pred, f_tgt, beta=0.05)
                loss = ce_loss + 0.08 * f_loss

            if (not torch.isfinite(loss)) or float(loss.item()) > 2.5:
                log(f"[{arm_name}] WARNING: skipping anomalous micro-batch loss={float(loss.item()):.4f} at step {global_step}")
                optimizer.zero_grad(set_to_none=True)
                accum_cnt = 0
                continue

            grad_scaler.scale(loss / float(grad_accum)).backward()
            accum_cnt += 1
            run_loss += float(ce_loss.item())
            run_n += 1

            if accum_cnt < grad_accum:
                continue

            grad_scaler.unscale_(optimizer)
            gn = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=1.0
            )
            accum_cnt = 0
            global_step += 1

            if torch.isfinite(gn):
                grad_scaler.step(optimizer)
            else:
                log(f"[{arm_name}] WARNING: skipping step {global_step} non-finite grad_norm")
            grad_scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

            with torch.no_grad():
                for b_blk in model.smiles_decoder.blocks:
                    b_blk.x_gate.clamp_(min=-2.0, max=2.0)
                for e_blk in model.encoder_layers:
                    if hasattr(e_blk, "edge_val_gate"):
                        e_blk.edge_val_gate.clamp_(min=-2.0, max=2.0)

            if global_step % 200 == 0 or global_step == total_steps:
                tr_l = run_loss / max(1, run_n)
                run_loss = 0.0
                run_n = 0
                log(
                    f"[{arm_name}] Step {global_step:4d}/{total_steps:4d} (ep {ep}) | "
                    f"train_ce={tr_l:.4f} | lr={optimizer.param_groups[0]['lr']:.2e} | "
                    f"gn={float(gn):.2f} | {time.time() - t_start:.1f}s"
                )

            if global_step in eval_set:
                v_np = evaluate_nll_and_mi(model, val_np_loader, criterion, len(tok), device, amp_dtype)
                v_tims = evaluate_nll_and_mi(model, val_tims_loader, criterion, len(tok), device, amp_dtype)
                v_mean = round(0.5 * (v_np["nll"] + v_tims["nll"]), 5)
                diag = model.dca_diagnostics()
                rec = {
                    "step": global_step,
                    "epoch": ep,
                    "elapsed_s": round(time.time() - t_start, 1),
                    "val_np": v_np,
                    "val_tims": v_tims,
                    "val_mean_nll": v_mean,
                    "val_mean_mi": round(0.5 * (v_np["spec_mi_nats"] + v_tims["spec_mi_nats"]), 5),
                    "dca_diag": diag,
                }
                history.append(rec)
                (arm_dir / "history.json").write_text(json.dumps(history, indent=2))
                log(
                    f"[{arm_name}] EVAL step={global_step} | val_np={v_np['nll']:.5f} (MI={v_np['spec_mi_nats']:+.4f}) | "
                    f"val_tims={v_tims['nll']:.5f} (MI={v_tims['spec_mi_nats']:+.4f}) | mean={v_mean:.5f}"
                )
                if diag:
                    log(f"[{arm_name}] DCA_DIAG: {json.dumps(diag)}")

                snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if v_mean < best_mean_nll:
                    best_mean_nll = v_mean
                    best_state = snap
                if epochs_full >= 2 and global_step >= steps_per_epoch:
                    swa_states.append((v_mean, snap))
                    swa_states.sort(key=lambda x: x[0])
                    swa_states = swa_states[:3]
                model.train()

        if global_step >= total_steps:
            break

    # Check if Top-K SWA beats single best checkpoint (for multi-epoch full runs)
    selected_tag = "best_val"
    final_state = best_state
    if len(swa_states) >= 2:
        swa_sd: Dict[str, torch.Tensor] = {}
        for k in swa_states[0][1]:
            if swa_states[0][1][k].is_floating_point():
                swa_sd[k] = sum(st[k].float() for _, st in swa_states) / float(len(swa_states))
            else:
                swa_sd[k] = swa_states[0][1][k].clone()
        model.load_state_dict(swa_sd)
        s_np = evaluate_nll_and_mi(model, val_np_loader, criterion, len(tok), device, amp_dtype)
        s_tm = evaluate_nll_and_mi(model, val_tims_loader, criterion, len(tok), device, amp_dtype)
        s_mean = round(0.5 * (s_np["nll"] + s_tm["nll"]), 5)
        log(f"[{arm_name}] Top-{len(swa_states)} SWA check: mean_nll={s_mean:.5f} vs best_single={best_mean_nll:.5f}")
        if s_mean <= best_mean_nll + 0.004:
            final_state = swa_sd
            best_mean_nll = s_mean
            selected_tag = f"swa_top{len(swa_states)}"

    model.load_state_dict(final_state)
    final_np_nll = evaluate_nll_and_mi(model, val_np_loader, criterion, len(tok), device, amp_dtype)
    final_tims_nll = evaluate_nll_and_mi(model, val_tims_loader, criterion, len(tok), device, amp_dtype)
    final_diag = model.dca_diagnostics()

    # Pure First-Principles De-Novo Rollout Eval on 160 Disjoint Unseen Molecules (80 NP + 80 timsTOF)
    t_roll = time.time()
    roll_np = evaluate_pure_denovo_rollouts(
        model, bundle, bundle["roll_np_rows"], scaler, device, amp_dtype,
        num_samples=eval_rollout_samples, gen_batch_size=16, max_gen_len=128,
    )
    roll_tims = evaluate_pure_denovo_rollouts(
        model, bundle, bundle["roll_tims_rows"], scaler, device, amp_dtype,
        num_samples=eval_rollout_samples, gen_batch_size=16, max_gen_len=128,
    )
    mean_roll_mrr = round(0.5 * (roll_np["mrr"] + roll_tims["mrr"]), 5)
    log(
        f"[{arm_name}] ROLLOUT ({time.time() - t_roll:.1f}s, S={eval_rollout_samples}, LIB_WEIGHT=0) | "
        f"NP: MRR={roll_np['mrr']:.4f} H@1={roll_np['hit1_pct']}% Pool={roll_np['hit_pool_pct']}% "
        f"Form@1={roll_np['formula_top1_pct']}% Tan@1={roll_np['tanimoto_top1']:.4f} | "
        f"timsTOF: MRR={roll_tims['mrr']:.4f} H@1={roll_tims['hit1_pct']}% Pool={roll_tims['hit_pool_pct']}% "
        f"Form@1={roll_tims['formula_top1_pct']}% Tan@1={roll_tims['tanimoto_top1']:.4f} | "
        f"MEAN_MRR={mean_roll_mrr:.5f}"
    )

    # Save compact FP16 checkpoint
    if save_fp16:
        sd_save = {
            k: (v.half().cpu() if (v.is_floating_point() and v.dtype != torch.float16) else v.cpu())
            for k, v in final_state.items()
        }
        ckpt_file = arm_dir / f"{arm_name}_fp16.pt"
        torch.save(
            {
                "format": "dca_spec2smiles_v1",
                "arm_name": arm_name,
                "selected_ckpt": selected_tag,
                "dca_config": {
                    "use_encoder_dca": use_encoder_dca,
                    "use_spec_mem_dca": use_spec_mem_dca,
                    "use_decoder_dca": use_decoder_dca,
                    "use_kmd_vernier": use_kmd_vernier,
                    "dca_max_dyn": 2.0,
                },
                "model_config": {
                    "in_features": 8,
                    "d_model": cfg.d_model,
                    "nhead": cfg.nhead,
                    "num_encoder_layers": cfg.num_encoder_layers,
                    "num_decoder_layers": cfg.num_decoder_layers,
                    "dim_feedforward": cfg.dim_feedforward,
                    "ff_mult": cfg.ff_mult,
                    "decoder_mlp": cfg.decoder_mlp,
                    "decoder_pos": cfg.decoder_pos,
                    "dropout": cfg.dropout,
                    "max_smiles_len": cfg.max_smiles_len,
                    "max_mz": cfg.max_mz,
                    "n_prec_tokens": cfg.n_prec_tokens,
                    "encoder_arch": cfg.encoder_arch,
                    "d_edge": cfg.d_edge,
                    "n_tri_peaks": cfg.n_tri_peaks,
                    "use_phys_obs_encoder": cfg.use_phys_obs_encoder,
                    "use_formula_aux_head": cfg.use_formula_aux_head,
                },
                "decoder_config": model.dec_cfg.to_dict(),
                "scaler": {"median": scaler.median.tolist(), "scale": scaler.scale.tolist(), "clip": scaler.clip},
                "token_to_id": tok.token_to_id,
                "special_ids": {"pad": tok.pad_idx, "bos": tok.bos_idx, "eos": tok.eos_idx, "unk": tok.unk_idx},
                "history": history,
                "final_val_np": final_np_nll,
                "final_val_tims": final_tims_nll,
                "roll_np": roll_np,
                "roll_tims": roll_tims,
                "dca_diag": final_diag,
                "state_dict": sd_save,
            },
            ckpt_file,
        )
        log(f"[{arm_name}] saved FP16 checkpoint -> {ckpt_file} ({ckpt_file.stat().st_size / 1e6:.1f} MB)")

    summary = {
        "arm_name": arm_name,
        "selected_ckpt": selected_tag,
        "params_total": n_total_params,
        "params_dca": n_dca_params,
        "elapsed_s": round(time.time() - t_start, 1),
        "step0_mean_nll": v0_mean,
        "final_val_np": final_np_nll,
        "final_val_tims": final_tims_nll,
        "final_mean_nll": round(0.5 * (final_np_nll["nll"] + final_tims_nll["nll"]), 5),
        "final_mean_mi": round(0.5 * (final_np_nll["spec_mi_nats"] + final_tims_nll["spec_mi_nats"]), 5),
        "roll_np": roll_np,
        "roll_tims": roll_tims,
        "roll_mean_mrr": mean_roll_mrr,
        "dca_diag": final_diag,
        "history": history,
    }
    (arm_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    del model, optimizer, scheduler
    torch.cuda.empty_cache()
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["pilot_both", "pilot_retrofit", "pilot_scratch12", "full_backbone8"])
    ap.add_argument("--arm_only", default="all", choices=["all", "prep_ce_only", "t1_ctrl", "t1_dca", "t2_ctrl", "t2_dca"])
    ap.add_argument("--data_dir", default="/content/ws/s2s_data")
    ap.add_argument("--lm_path", default="/content/ws/lm_ckpt/smiles_lm.pt")
    ap.add_argument("--b3_ckpt", default="/content/models/spec2smiles_b3_gyro_swa_fp16.pt")
    ap.add_argument("--forbidden_json", default="/content/forbidden_keys.json")
    ap.add_argument("--out_dir", default="/content/results/phase25_dca")
    ap.add_argument("--retrofit_steps", type=int, default=1200)
    ap.add_argument("--scratch_steps", type=int, default=1600)
    ap.add_argument("--full_epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--eval_samples", type=int, default=16)
    ap.add_argument("--use_kmd_vernier", action="store_true")
    ap.add_argument("--no_save_fp16", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    b3_path = Path(args.b3_ckpt)
    forb_path = Path(args.forbidden_json) if args.forbidden_json else None

    bundle = build_shared_data_bundle(
        data_dir=Path(args.data_dir),
        lm_path=Path(args.lm_path),
        out_dir=out_dir,
        forbidden_json=forb_path,
        seed=args.seed,
        b3_scaler_ckpt=b3_path if b3_path.exists() else None,
    )
    if args.arm_only == "prep_ce_only":
        log("PREP_CE_ONLY_DONE")
        return

    results: Dict[str, Any] = {}
    save_fp16 = not bool(args.no_save_fp16)

    if args.mode in ("pilot_retrofit", "pilot_both"):
        if args.arm_only in ("all", "t1_ctrl"):
            log("======================================================================")
            log("TRACK 1A: CONTROL B3 UNFREEZE SFT (No DCA)")
            log("======================================================================")
            results["track1_ctrl_b3_cont"] = run_arm(
                "track1_ctrl_b3_cont", bundle, out_dir,
                init_mode="b3_retrofit", b3_ckpt_path=b3_path,
                num_encoder_layers=8,
                use_encoder_dca=False, use_spec_mem_dca=False, use_decoder_dca=False,
                dropout=0.08, weight_decay=0.015,
                batch_size=args.batch_size, grad_accum=args.grad_accum,
                max_steps=args.retrofit_steps,
                base_lr=4.0e-5, lm_lr_mult=0.35, dca_lr=4.0e-4,
                seed=args.seed, eval_rollout_samples=args.eval_samples,
                save_fp16=save_fp16,
            )
        if args.arm_only in ("all", "t1_dca"):
            log("======================================================================")
            log("TRACK 1B: TREATMENT B3 FULL DCA RETROFIT (Enc + SpecMem + Dec DCA)")
            log("======================================================================")
            results["track1_dca_b3_retrofit"] = run_arm(
                "track1_dca_b3_retrofit", bundle, out_dir,
                init_mode="b3_retrofit", b3_ckpt_path=b3_path,
                num_encoder_layers=8,
                use_encoder_dca=True, use_spec_mem_dca=True, use_decoder_dca=True,
                dropout=0.08, weight_decay=0.015,
                batch_size=args.batch_size, grad_accum=args.grad_accum,
                max_steps=args.retrofit_steps,
                base_lr=4.0e-5, lm_lr_mult=0.35, dca_lr=4.0e-4,
                seed=args.seed, eval_rollout_samples=args.eval_samples,
                save_fp16=save_fp16,
            )
        if "track1_ctrl_b3_cont" in results and "track1_dca_b3_retrofit" in results:
            c1, t1 = results["track1_ctrl_b3_cont"], results["track1_dca_b3_retrofit"]
            log(
                f">>> TRACK 1 DELTA (DCA - CTRL): "
                f"mean_nll={t1['final_mean_nll'] - c1['final_mean_nll']:+.5f} "
                f"(np={t1['final_val_np']['nll'] - c1['final_val_np']['nll']:+.5f}, "
                f"tims={t1['final_val_tims']['nll'] - c1['final_val_tims']['nll']:+.5f}) | "
                f"spec_MI={t1['final_mean_mi'] - c1['final_mean_mi']:+.5f} | "
                f"roll_MRR={t1['roll_mean_mrr'] - c1['roll_mean_mrr']:+.5f} "
                f"(np={t1['roll_np']['mrr'] - c1['roll_np']['mrr']:+.4f}, "
                f"tims={t1['roll_tims']['mrr'] - c1['roll_tims']['mrr']:+.4f})"
            )

    if args.mode in ("pilot_scratch12", "pilot_both"):
        if args.arm_only in ("all", "t2_ctrl"):
            log("======================================================================")
            log("TRACK 2A: CONTROL 12-LAYER GYRO FROM SCRATCH (No DCA)")
            log("======================================================================")
            results["track2_ctrl_12L_std"] = run_arm(
                "track2_ctrl_12L_std", bundle, out_dir,
                init_mode="scratch_lm", b3_ckpt_path=None,
                num_encoder_layers=12,
                use_encoder_dca=False, use_spec_mem_dca=False, use_decoder_dca=False,
                dropout=0.08, weight_decay=0.015,
                batch_size=args.batch_size, grad_accum=args.grad_accum,
                max_steps=args.scratch_steps,
                base_lr=3.5e-4, lm_lr_mult=0.05, dca_lr=3.5e-4,
                seed=args.seed, eval_rollout_samples=args.eval_samples,
                save_fp16=save_fp16,
            )
        if args.arm_only in ("all", "t2_dca"):
            log("======================================================================")
            log("TRACK 2B: TREATMENT 12-LAYER FULL DCA-GYRO FROM SCRATCH")
            log("======================================================================")
            results["track2_dca_12L_full"] = run_arm(
                "track2_dca_12L_full", bundle, out_dir,
                init_mode="scratch_lm", b3_ckpt_path=None,
                num_encoder_layers=12,
                use_encoder_dca=True, use_spec_mem_dca=True, use_decoder_dca=True,
                dropout=0.08, weight_decay=0.015,
                batch_size=args.batch_size, grad_accum=args.grad_accum,
                max_steps=args.scratch_steps,
                base_lr=3.5e-4, lm_lr_mult=0.05, dca_lr=3.5e-4,
                seed=args.seed, eval_rollout_samples=args.eval_samples,
                save_fp16=save_fp16,
            )
        if "track2_ctrl_12L_std" in results and "track2_dca_12L_full" in results:
            c2, t2 = results["track2_ctrl_12L_std"], results["track2_dca_12L_full"]
            log(
                f">>> TRACK 2 DELTA (DCA - CTRL): "
                f"mean_nll={t2['final_mean_nll'] - c2['final_mean_nll']:+.5f} "
                f"(np={t2['final_val_np']['nll'] - c2['final_val_np']['nll']:+.5f}, "
                f"tims={t2['final_val_tims']['nll'] - c2['final_val_tims']['nll']:+.5f}) | "
                f"spec_MI={t2['final_mean_mi'] - c2['final_mean_mi']:+.5f} | "
                f"roll_MRR={t2['roll_mean_mrr'] - c2['roll_mean_mrr']:+.5f} "
                f"(np={t2['roll_np']['mrr'] - c2['roll_np']['mrr']:+.4f}, "
                f"tims={t2['roll_tims']['mrr'] - c2['roll_tims']['mrr']:+.4f})"
            )

    if args.mode == "full_backbone8":
        log("======================================================================")
        log("PHASE 25B: FULL END-TO-END BACKBONE-8 (12L DCA-GyroSpec2Smiles)")
        log("======================================================================")
        results["backbone8_dca12_sft"] = run_arm(
            "backbone8_dca12_sft", bundle, out_dir,
            init_mode="scratch_lm", b3_ckpt_path=None,
            num_encoder_layers=12,
            use_encoder_dca=True, use_spec_mem_dca=True, use_decoder_dca=True,
            use_kmd_vernier=bool(args.use_kmd_vernier),
            dropout=0.09, weight_decay=0.02,
            batch_size=args.batch_size, grad_accum=args.grad_accum,
            epochs_full=args.full_epochs,
            base_lr=3.5e-4, lm_lr_mult=0.05, dca_lr=3.5e-4,
            seed=args.seed + 8, eval_rollout_samples=24,
            save_fp16=save_fp16,
        )

    tag = f"{args.mode}_{args.arm_only}"
    (out_dir / f"results_{tag}.json").write_text(json.dumps(results, indent=2))
    log("PHASE25_DONE", tag)


if __name__ == "__main__":
    main()
