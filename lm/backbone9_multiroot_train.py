"""Phase 26B: Backbone-9 (12L DCA-MultiRoot Spec2Smiles) Multi-GPU DDP Trainer.

Trains an independent 12-Layer Full-DCA + DCA-SpecMem + 8-Base KMD Vernier + Dynamic-Range Peak
Features Transformer from scratch (warmstarting decoder from `smiles_lm.pt`) on Multi-Root SMILES
Augmentation:
  - 25.0% Standard Canonical SMILES
  - 18.75% Murcko-Core-Hub-Rooted SMILES (inside-out scaffold-first traversal)
  - 18.75% Cleavage/Charge-Anchor-Rooted SMILES (MS/MS ionization-anchor-first traversal)
  - 37.50% Randomized Atom-Rooted SMILES (4 diverse atom-rooted traversals per molecule)

Why this is a massive pure de-novo force multiplier:
  1. Replaces frozen-6L B3-encoder `B4`/`B5` with a full 12-Layer DCA + DCA-SpecMem encoder-decoder
     native to multi-root traversals!
  2. Enables **Deterministic 5-Root Test-Time Marginalization** in ONE single batched decoder pass
     (encode spectrum ONCE -> decode `[Canonical, Core, Anchor, Peripheral-Leaf, Mid-Hetero]` ->
     average log-likelihood), eliminating left-to-right SMILES factorization bias!
  3. Independent initialization + seed=99 + balanced `enveda180_cap=3` (~42% timsTOF / 58% NP)
     running for 0.00 Colab CU on free Kaggle `2x T4` DDP!
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import random
import re
import sys
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backbone4_core_rooted import canonical_to_core_rooted_smiles  # noqa: E402
from backbone5_anchor_rooted import canonical_to_anchor_rooted_smiles  # noqa: E402
from backbone8_dca_train import save_fp16_bundle, setup_ddp  # noqa: E402
from dca_pilot_train import (  # noqa: E402
    evaluate_nll_and_mi,
    evaluate_pure_denovo_rollouts,
    get_formula_vec,
    log,
    seed_everything,
)
from dca_residual import DCASpectralSmilesTransformer, is_dca_param_name  # noqa: E402
from s2s_train import (  # noqa: E402
    BayesianCollisionEnergyResolver,
    MassSpecDataset,
    RobustFeatureScaler,
    S2SConfig,
    SmilesTokenizer,
    collate_spectral_batch,
)

RDLogger.DisableLog("rdApp.*")


# ---------------------------------------------------------------------------
# 1. Deterministic 5-Root Test-Time Traversals + Parallel Training Augmentation
# ---------------------------------------------------------------------------

def deterministic_multiroot_smiles(smi: str, max_roots: int = 5) -> List[str]:
    """Generate up to `max_roots` permutation-invariant, chemically orthogonal SMILES rootings.

    Order:
      0: Standard RDKit Canonical SMILES
      1: Murcko-Core-Hub-Rooted SMILES (inside-out central ring hub)
      2: Cleavage/Charge-Anchor-Rooted SMILES (MS/MS CID ionization anchor)
      3: Peripheral-Leaf-Rooted SMILES (highest-canonical-rank terminal atom, outside-in!)
      4: Mid-Rank Heteroatom/Ring-Rooted SMILES (maximally distant orthogonal start)
    """
    mol = Chem.MolFromSmiles(smi)
    if mol is None or mol.GetNumAtoms() <= 1:
        return [smi]
    c_smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    if "." in c_smi:
        return [c_smi]
    mol = Chem.MolFromSmiles(c_smi)
    if mol is None or mol.GetNumAtoms() <= 1:
        return [c_smi]

    roots: List[str] = [c_smi]
    seen = {c_smi}

    for fn in (canonical_to_core_rooted_smiles, canonical_to_anchor_rooted_smiles):
        try:
            rs = fn(c_smi)
            if rs and rs not in seen and "." not in rs:
                seen.add(rs)
                roots.append(rs)
        except Exception:
            pass

    n = mol.GetNumAtoms()
    canon_ranks = list(Chem.CanonicalRankAtoms(mol))
    order_by_rank = sorted(range(n), key=lambda i: canon_ranks[i])

    # Root 3: Highest-canonical-rank terminal leaf atom (outside-in traversal)
    leaves = [i for i in reversed(order_by_rank) if mol.GetAtomWithIdx(i).GetDegree() == 1]
    cand_atoms: List[int] = []
    if leaves:
        cand_atoms.append(leaves[0])
    # Root 4: Median-rank heteroatom, else median-rank heavy atom, else last atom
    het_atoms = [i for i in order_by_rank if mol.GetAtomWithIdx(i).GetAtomicNum() not in (1, 6)]
    if het_atoms:
        cand_atoms.append(het_atoms[len(het_atoms) // 2])
    cand_atoms.append(order_by_rank[len(order_by_rank) // 2])
    cand_atoms.append(order_by_rank[-1])
    if len(leaves) >= 2:
        cand_atoms.append(leaves[len(leaves) // 2])

    for a_idx in cand_atoms:
        if len(roots) >= max_roots:
            break
        try:
            rs = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False, rootedAtAtom=int(a_idx))
            if rs and rs not in seen and "." not in rs:
                seen.add(rs)
                roots.append(rs)
        except Exception:
            continue
    return roots[:max_roots]


def _worker_build_multiroot_variants(args) -> List[Tuple[str, List[List[int]]]]:
    smis, tok_map, unk_idx, max_len, seed = args
    tok_re = re.compile(SmilesTokenizer.REGEX_PATTERN)

    def _enc(s: str) -> Optional[List[int]]:
        ids = [tok_map.get(t, unk_idx) for t in tok_re.findall(s)]
        return ids if (0 < len(ids) <= max_len) else None

    out: List[Tuple[str, List[List[int]]]] = []
    for smi in smis:
        c_ids = _enc(smi)
        if c_ids is None:
            continue
        variants: List[List[int]] = [c_ids]  # index 0 = canonical!
        mol = Chem.MolFromSmiles(smi)
        if mol is not None and mol.GetNumAtoms() >= 3 and "." not in smi:
            # Core-rooted (x2 weight in augment pool) & Anchor-rooted (x2 weight in augment pool)
            for fn in (canonical_to_core_rooted_smiles, canonical_to_anchor_rooted_smiles):
                try:
                    rs = fn(smi)
                    r_ids = _enc(rs)
                    if r_ids is not None:
                        variants.append(r_ids)
                        variants.append(r_ids)
                except Exception:
                    pass
            # Up to 4 diverse random atom-rooted traversals
            n_at = mol.GetNumAtoms()
            h = int(hashlib.md5(smi.encode()).hexdigest()[:8], 16) ^ seed
            rng = random.Random(h)
            idxs = list(range(n_at))
            rng.shuffle(idxs)
            n_added = 0
            seen_s = {smi}
            for a_i in idxs[: min(n_at, 12)]:
                if n_added >= 4:
                    break
                try:
                    rs = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False, rootedAtAtom=int(a_i))
                    if rs not in seen_s and "." not in rs:
                        r_ids = _enc(rs)
                        if r_ids is not None:
                            seen_s.add(rs)
                            variants.append(r_ids)
                            n_added += 1
                except Exception:
                    continue
        out.append((smi, variants))
    return out


def build_multiroot_bundle(
    data_dir: Path,
    lm_path: Path,
    out_dir: Path,
    forbidden_json: Path,
    enveda180_cap: int = 3,
    non_e180_oversample: int = 2,
    seed: int = 99,
) -> Dict[str, Any]:
    """Build zero-leakage balanced multi-root training & disjoint Pilot-Val bundle."""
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
    tok = SmilesTokenizer(dict(lm_ckpt["token_to_id"]))

    f_obj = json.loads(forbidden_json.read_text())
    forb_all450_unseen = set(f_obj.get("all450_unseen", []))
    forb_all450_seen = set(f_obj.get("all450_seen", []))
    forb_hard500 = set(f_obj.get("hard_np500", []))

    in_window = (train_prec >= 80.0) & (train_prec <= 1200.0)
    valid_row = (train_npeaks >= 1) & pd.notna(smiles_arr) & pd.notna(key_arr)
    pool_pos = np.flatnonzero(valid_row & in_window)

    token_re = re.compile(SmilesTokenizer.REGEX_PATTERN)
    pool_unique_smiles = pd.unique(smiles_arr[pool_pos])
    tok_len = {s: len(token_re.findall(s)) for s in pool_unique_smiles}
    too_long = np.fromiter((tok_len[s] > 148 for s in smiles_arr[pool_pos]), dtype=bool, count=len(pool_pos))
    pool_valid = pool_pos[~too_long]

    _cap = pd.DataFrame({"row": pool_valid, "key": key_arr[pool_valid], "e180": lib_arr[pool_valid] == "enveda-180"})
    _cap = _cap.sample(frac=1.0, random_state=42).sort_values("e180", kind="stable")
    _cap["n"] = _cap.groupby("key", sort=False).cumcount()
    _only_e180 = _cap.groupby("key")["e180"].transform("all").to_numpy()
    _keep = _cap["n"].to_numpy() < np.where(_only_e180, enveda180_cap, 5)
    pool_idx = np.sort(_cap.loc[_keep, "row"].to_numpy())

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

    forb_train_keys = val_np_keys | val_novel_keys | forb_all450_unseen | forb_hard500
    _held = _key_s.isin(forb_train_keys).to_numpy()
    train_idx = np.sort(np.setdiff1d(pool_idx[~_held[pool_idx]], val_seen_idx))
    train_key_set = set(pd.unique(key_arr[train_idx]).astype(str).tolist())
    assert not (train_key_set & forb_train_keys), "LEAK in Backbone-9 train_idx!"

    forb_bench_all = forb_all450_unseen | forb_all450_seen | forb_hard500
    val_pool_idx = np.sort(pool_idx[_key_s.iloc[pool_idx].isin(val_novel_keys | val_np_keys).to_numpy()])
    val_pool_disjoint = val_pool_idx[~_key_s.iloc[val_pool_idx].isin(forb_bench_all).to_numpy()]

    val_np_nll_idx = val_pool_disjoint[lib_arr[val_pool_disjoint] != "enveda-180"]
    val_tims_nll_idx = val_pool_disjoint[lib_arr[val_pool_disjoint] == "enveda-180"]
    rng_v = np.random.default_rng(143)
    if len(val_np_nll_idx) > 2500:
        val_np_nll_idx = np.sort(rng_v.choice(val_np_nll_idx, 2500, replace=False))
    if len(val_tims_nll_idx) > 2500:
        val_tims_nll_idx = np.sort(rng_v.choice(val_tims_nll_idx, 2500, replace=False))

    roll_ok = _row_ok & ~_key_s.isin(forb_bench_all | train_key_set).to_numpy()
    roll_np_cand = np.flatnonzero(roll_ok & _key_s.isin(val_np_keys | val_novel_keys).to_numpy() & (lib_arr != "enveda-180"))
    roll_tims_cand = np.flatnonzero(roll_ok & _key_s.isin(val_novel_keys).to_numpy() & (lib_arr == "enveda-180"))
    roll_np_rows = _pick(roll_np_cand, per_mol=3, n_mols=80)
    roll_tims_rows = _pick(roll_tims_cand, per_mol=3, n_mols=80)
    assert not ((set(key_arr[roll_np_rows]) | set(key_arr[roll_tims_rows])) & (train_key_set | forb_bench_all))

    # CE Resolver (cached for DDP rank parity)
    ce_cache = out_dir / f"_b9_ce_cap{enveda180_cap}_s{seed}.npz"
    if ce_cache.exists():
        train_ce_resolved = np.load(ce_cache)["train_ce"]
    else:
        ce_resolver = BayesianCollisionEnergyResolver(seed=42).fit(
            train_idx, train_features_mmap, train_offsets, train_lengths, train_mzs, train_ints, adduct_arr, key_arr
        )
        active_rows = np.unique(np.concatenate([train_idx, val_np_nll_idx, val_tims_nll_idx, roll_np_rows, roll_tims_rows]))
        train_ce_resolved = ce_resolver.resolve(
            train_features_mmap, train_offsets, train_lengths, train_mzs, train_ints, adduct_arr,
            split_label="b9_active", only_rows=active_rows,
        )
        ce_cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez(ce_cache, train_ce=train_ce_resolved)

    fit_rows = train_idx if len(train_idx) <= 500_000 else np.sort(np.random.default_rng(42).choice(train_idx, 500_000, replace=False))
    fit_mat = np.nan_to_num(np.asarray(train_features_mmap[fit_rows], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    fit_mat[:, 2] = train_ce_resolved[fit_rows]
    scaler = RobustFeatureScaler.fit(fit_mat, clip=100.0)

    _non_e180 = train_idx[lib_arr[train_idx] != "enveda-180"]
    _e180 = train_idx[lib_arr[train_idx] == "enveda-180"]
    train_fit_idx = np.concatenate([_e180] + [_non_e180] * max(1, int(non_e180_oversample)))

    # Multi-Root SMILES variants (cached for DDP rank parity!)
    var_cache = out_dir / f"_b9_multiroot_variants_s{seed}.pkl"
    if var_cache.exists():
        smi_variants = pickle.loads(var_cache.read_bytes())
    else:
        all_active = np.unique(np.concatenate([train_idx, val_np_nll_idx, val_tims_nll_idx, roll_np_rows, roll_tims_rows]))
        active_smiles = pd.unique(smiles_arr[all_active]).tolist()
        nw = min(8, max(2, os.cpu_count() or 4))
        ch_sz = max(1, (len(active_smiles) + nw * 4 - 1) // (nw * 4))
        tasks = [
            (active_smiles[i : i + ch_sz], dict(tok.token_to_id), tok.unk_idx, 148, seed)
            for i in range(0, len(active_smiles), ch_sz)
        ]
        with Pool(nw) as pool:
            res = pool.map(_worker_build_multiroot_variants, tasks)
        smi_variants = {s: v for sub in res for s, v in sub}
        tmp = var_cache.with_suffix(".pkl.tmp")
        tmp.write_bytes(pickle.dumps(smi_variants, protocol=pickle.HIGHEST_PROTOCOL))
        os.replace(tmp, var_cache)

    _h_grps: Dict[Tuple[str, int, int], List[int]] = {}
    for _r in train_idx:
        _ri = int(_r)
        _ik = str(key_arr[_ri])
        _im = int(round(float(train_features_mmap[_ri, 0])))
        _pm = int(round(float(train_features_mmap[_ri, 1]) * 5.0))
        _lst = _h_grps.setdefault((_ik, _im, _pm), [])
        if len(_lst) < 8:
            _lst.append(_ri)
    homog_partner_map = {
        _ri: tuple(x for x in _grp_rows if x != _ri)
        for _grp_rows in _h_grps.values() if len(_grp_rows) >= 2
        for _ri in _grp_rows
    }

    avg_vars = float(np.mean([len(v) for v in smi_variants.values()]))
    log(
        f"[Backbone-9 Data] READY in {time.time() - t0:.1f}s | fit={len(train_fit_idx):,} "
        f"(e180={100*len(_e180)/max(1,len(train_fit_idx)):.1f}%) | avg_root_variants={avg_vars:.2f} | 0.000% leak!"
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
        "scaler_fresh": scaler,
        "tokenizer": tok,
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


def run_self_test() -> None:
    log("[Backbone-9 SelfTest] Testing deterministic 5-root SMILES & worker variant builder...")
    smis = [
        "COc1ccc(C2=Cc3c(O)cc(O)cc3OC2=O)cc1",
        "CC1=CCC(C(C)(C)O)CC1",
        "CC(=O)Nc1ccc(O)cc1",
    ]
    for s in smis:
        roots = deterministic_multiroot_smiles(s, max_roots=5)
        assert len(roots) >= 3, f"Expected >= 3 unique roots for {s}, got {roots}"
        # Verify EVERY rooting maps back to exact identical canonical InChIKey14!
        ik0 = Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14]
        for rs in roots:
            assert Chem.MolToInchiKey(Chem.MolFromSmiles(rs))[:14] == ik0
        # Verify permutation invariance!
        m = Chem.MolFromSmiles(s)
        s_rand = Chem.MolToSmiles(m, canonical=False, doRandom=True)
        roots2 = deterministic_multiroot_smiles(s_rand, max_roots=5)
        assert roots == roots2, f"Permutation invariance broken: {roots} vs {roots2}"
    log("BACKBONE9_MULTIROOT_SELFTEST_PASSED")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--data_dir", default="")
    ap.add_argument("--lm_path", default="")
    ap.add_argument("--forbidden_json", default="")
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--resume_ckpt", default="")
    ap.add_argument("--enveda180_cap", type=int, default=3)
    ap.add_argument("--augment_p", type=float, default=0.75)
    ap.add_argument("--total_epochs", type=float, default=2.6)
    ap.add_argument("--micro_bs", type=int, default=16)
    ap.add_argument("--eff_bs", type=int, default=256)
    ap.add_argument("--base_lr", type=float, default=3.5e-4)
    ap.add_argument("--lm_lr_mult", type=float, default=0.08)
    ap.add_argument("--dropout", type=float, default=0.09)
    ap.add_argument("--weight_decay", type=float, default=0.02)
    ap.add_argument("--eval_every_steps", type=int, default=800)
    ap.add_argument("--eval_rollout_samples", type=int, default=24)
    ap.add_argument("--max_wall_hours", type=float, default=10.3)
    ap.add_argument("--seed", type=int, default=99)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    t_wall0 = time.time()
    rank, world_size, local_rank, device = setup_ddp()
    is_main = rank == 0
    out_dir = Path(args.out_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    seed_everything(args.seed + rank * 97)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8) else torch.float16

    if is_main:
        bundle = build_multiroot_bundle(
            Path(args.data_dir), Path(args.lm_path), out_dir, Path(args.forbidden_json),
            enveda180_cap=args.enveda180_cap, seed=args.seed,
        )
    if world_size > 1:
        dist.barrier()
    if not is_main:
        bundle = build_multiroot_bundle(
            Path(args.data_dir), Path(args.lm_path), out_dir, Path(args.forbidden_json),
            enveda180_cap=args.enveda180_cap, seed=args.seed,
        )

    tok = bundle["tokenizer"]
    scaler = bundle["scaler_fresh"]
    lm_ckpt = bundle["lm_ckpt"]
    dc = lm_ckpt["decoder_config"]

    cfg = S2SConfig(
        in_features=8,
        d_model=int(dc["d_model"]),
        nhead=int(dc["n_heads"]),
        num_encoder_layers=12,
        num_decoder_layers=int(dc["n_layers"]),
        dim_feedforward=int(round(float(dc["ff_mult"]) * int(dc["d_model"]))),
        ff_mult=float(dc["ff_mult"]),
        decoder_mlp=str(dc["mlp"]),
        decoder_pos=str(dc["pos"]),
        dropout=float(args.dropout),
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

    raw_model = DCASpectralSmilesTransformer(
        vocab_size=len(tok),
        cfg=cfg,
        pad_idx=tok.pad_idx,
        bos_idx=tok.bos_idx,
        eos_idx=tok.eos_idx,
        use_encoder_dca=True,
        use_spec_mem_dca=True,
        use_decoder_dca=True,
        use_kmd_vernier=True,
        use_dyn_range_peak_feats=True,
        decoder_dca_granularity="block",
        dca_max_dyn=2.0,
    ).to(device)
    with torch.no_grad():
        raw_model.feat_median.copy_(torch.from_numpy(scaler.median).to(device))
        raw_model.feat_scale.copy_(torch.from_numpy(scaler.scale).to(device))

    lm_sd = lm_ckpt["state_dict"]
    miss, unexp = raw_model.smiles_decoder.load_state_dict(lm_sd, strict=False)
    assert not unexp, f"Unexpected LM keys: {unexp[:5]}"
    pretrained_dec_keys = {f"smiles_decoder.{k}" for k in lm_sd.keys()}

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
        augment_p=float(args.augment_p),
        homog_partner_map=bundle["homog_partner_map"],
        homog_multi_ce_prob=0.25,
        sft_marlin_peak_dropout_p=0.25,
        **ds_common,
    )
    collate_fn = partial(collate_spectral_batch, pad_idx=tok.pad_idx)
    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed) if world_size > 1 else None
    train_loader = DataLoader(
        train_ds, batch_size=args.micro_bs, shuffle=(sampler is None), sampler=sampler,
        num_workers=2, pin_memory=True, drop_last=True, collate_fn=collate_fn, persistent_workers=True,
    )
    if is_main:
        val_np_loader = DataLoader(MassSpecDataset(indices=bundle["val_np_nll_idx"], augment_p=0.0, **ds_common), batch_size=args.micro_bs * 2, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate_fn)
        val_tims_loader = DataLoader(MassSpecDataset(indices=bundle["val_tims_nll_idx"], augment_p=0.0, **ds_common), batch_size=args.micro_bs * 2, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate_fn)
        # Also evaluate multi-root NLL (core/anchor/random roots on unseen Pilot-Val!)
        val_np_mr_loader = DataLoader(MassSpecDataset(indices=bundle["val_np_nll_idx"], augment_p=1.0, **ds_common), batch_size=args.micro_bs * 2, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate_fn)
    else:
        val_np_loader = val_tims_loader = val_np_mr_loader = None

    grad_accum = max(1, int(round(args.eff_bs / float(args.micro_bs * world_size))))
    steps_per_epoch = max(1, len(train_loader) // grad_accum)
    total_steps = int(round(steps_per_epoch * float(args.total_epochs)))
    warmup_steps = max(40, int(round(total_steps * 0.04)))
    freeze_lm_steps = int(round(total_steps * 0.025))
    min_lr_ratio = 5e-6 / max(args.base_lr, 1e-12)

    g_new_decay, g_new_nodecay, g_lm_decay, g_lm_nodecay = [], [], [], []
    for n, p in raw_model.named_parameters():
        if not p.requires_grad:
            continue
        no_wd = bool(getattr(p, "_no_weight_decay", False)) or (p.dim() < 2) or n.endswith((".x_gate", ".edge_val_gate"))
        if n in pretrained_dec_keys:
            (g_lm_nodecay if no_wd else g_lm_decay).append(p)
        else:
            (g_new_nodecay if no_wd else g_new_decay).append(p)

    lm_lr = args.base_lr * args.lm_lr_mult
    optimizer = torch.optim.AdamW(
        [
            {"params": g_new_decay, "lr": args.base_lr, "weight_decay": args.weight_decay},
            {"params": g_new_nodecay, "lr": args.base_lr, "weight_decay": 0.0},
            {"params": g_lm_decay, "lr": lm_lr, "weight_decay": args.weight_decay},
            {"params": g_lm_nodecay, "lr": lm_lr, "weight_decay": 0.0},
        ],
        lr=args.base_lr, betas=(0.9, 0.95),
    )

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

    scheduler = LambdaLR(optimizer, lr_lambda=[_main_lambda, _main_lambda, _lm_lambda, _lm_lambda])
    criterion = nn.CrossEntropyLoss(ignore_index=tok.pad_idx)
    grad_scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    global_step = 0
    start_epoch = 1
    history: List[Dict[str, Any]] = []
    best_mean_nll = float("inf")
    swa_pool: List[Tuple[float, int, Dict[str, torch.Tensor]]] = []
    late_pool: List[Tuple[int, Dict[str, torch.Tensor]]] = []
    best_state_cpu: Optional[Dict[str, torch.Tensor]] = None

    model = DDP(raw_model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False) if world_size > 1 else raw_model
    lm_all_params = g_lm_decay + g_lm_nodecay
    max_wall_sec = float(args.max_wall_hours) * 3600.0
    stop_flag = False
    accum_cnt = 0
    run_ce = 0.0
    run_n = 0
    optimizer.zero_grad(set_to_none=True)

    if is_main:
        log(f"[Backbone-9 MultiRoot-12L] world={world_size} | augment_p={args.augment_p} | total_steps={total_steps:,} ({args.total_epochs:.2f} ep) | amp={amp_dtype}")

    for ep in range(start_epoch, max(start_epoch, int(math.ceil(args.total_epochs)) + 1) + 1):
        if sampler is not None:
            sampler.set_epoch(ep)
        model.train()
        for batch in train_loader:
            if global_step >= total_steps or stop_flag:
                break
            feats = batch["features"].to(device, non_blocking=True)
            mzs = batch["mzs"].to(device, non_blocking=True)
            ints = batch["intensities"].to(device, non_blocking=True)
            lens = batch["lengths"].to(device, non_blocking=True)
            dec_in = batch["decoder_input_ids"].to(device, non_blocking=True)
            tgt = batch["target_ids"].to(device, non_blocking=True)

            is_sync_step = (accum_cnt + 1) >= grad_accum
            ctx = model.no_sync() if (world_size > 1 and not is_sync_step) else torch.enable_grad()
            with ctx:
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                    logits, mem_out = model(feats, mzs, ints, lens, dec_in, return_memory=True)
                    ce_loss = criterion(logits.float().reshape(-1, len(tok)), tgt.reshape(-1))
                    f_tgt_np = np.stack([get_formula_vec(s) for s in batch["targets"]["normalized_smiles"]])
                    f_tgt = torch.from_numpy(f_tgt_np).to(device, non_blocking=True)
                    f_loss = F.smooth_l1_loss(raw_model.predict_formula(mem_out).float(), f_tgt, beta=0.05)
                    loss = ce_loss + 0.08 * f_loss
                if not torch.isfinite(loss):
                    loss = torch.zeros_like(loss)
                grad_scaler.scale(loss / float(grad_accum)).backward()

            accum_cnt += 1
            if torch.isfinite(ce_loss):
                run_ce += float(ce_loss.item())
                run_n += 1
            if not is_sync_step:
                continue

            grad_scaler.unscale_(optimizer)
            if global_step < freeze_lm_steps:
                for p in lm_all_params:
                    if p.grad is not None:
                        p.grad.zero_()
            gn = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=1.0)
            accum_cnt = 0
            global_step += 1
            if torch.isfinite(gn):
                grad_scaler.step(optimizer)
            grad_scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

            with torch.no_grad():
                for b_blk in raw_model.smiles_decoder.blocks:
                    b_blk.x_gate.clamp_(min=-2.0, max=2.0)
                for e_blk in raw_model.encoder_layers:
                    if hasattr(e_blk, "edge_val_gate"):
                        e_blk.edge_val_gate.clamp_(min=-2.0, max=2.0)

            if is_main and (global_step % 200 == 0 or global_step == total_steps):
                el_m = (time.time() - t_wall0) / 60.0
                log(
                    f"[Backbone-9] Step {global_step:5d}/{total_steps:5d} (ep {global_step/steps_per_epoch:.2f}) | "
                    f"train_ce={run_ce/max(1,run_n):.4f} | lr={optimizer.param_groups[0]['lr']:.2e} | gn={float(gn):.2f} | {el_m:.1f}m"
                )
                run_ce = 0.0
                run_n = 0

            need_stop = 1 if (is_main and (time.time() - t_wall0) >= max_wall_sec) else 0
            if world_size > 1:
                t_stop = torch.tensor([need_stop], device=device)
                dist.broadcast(t_stop, src=0)
                need_stop = int(t_stop.item())
            if need_stop:
                stop_flag = True

            if (global_step % args.eval_every_steps == 0) or (global_step == total_steps) or stop_flag:
                if world_size > 1:
                    dist.barrier()
                if is_main:
                    v_np = evaluate_nll_and_mi(raw_model, val_np_loader, criterion, len(tok), device, amp_dtype)
                    v_tm = evaluate_nll_and_mi(raw_model, val_tims_loader, criterion, len(tok), device, amp_dtype)
                    v_mr = evaluate_nll_and_mi(raw_model, val_np_mr_loader, criterion, len(tok), device, amp_dtype)
                    v_mean = round(0.5 * (v_np["nll"] + v_tm["nll"]), 5)
                    rec = {"step": global_step, "epoch": round(global_step / float(steps_per_epoch), 3), "val_np": v_np, "val_tims": v_tm, "val_np_mr": v_mr, "val_mean_nll": v_mean}
                    history.append(rec)
                    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
                    log(
                        f"[Backbone-9] EVAL step={global_step} | val_np={v_np['nll']:.5f} (mr={v_mr['nll']:.5f}) | "
                        f"val_tims={v_tm['nll']:.5f} | mean={v_mean:.5f}"
                    )
                    snap_cpu = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
                    if v_mean < best_mean_nll:
                        best_mean_nll = v_mean
                        best_state_cpu = snap_cpu
                        save_fp16_bundle(out_dir / "backbone9_best_fp16.pt", best_state_cpu, raw_model, cfg, scaler, tok, {"step": global_step, "val_mean_nll": v_mean, "multiroot": True})
                    if global_step >= int(round(steps_per_epoch * 0.65)):
                        if all(abs(global_step - s_i) >= 400 for _, s_i, _ in swa_pool):
                            swa_pool.append((v_mean, global_step, snap_cpu))
                            swa_pool.sort(key=lambda x: x[0])
                            swa_pool = swa_pool[:3]
                        if all(abs(global_step - s_i) >= 400 for s_i, _ in late_pool):
                            late_pool.append((global_step, snap_cpu))
                            late_pool = late_pool[-3:]
                    raw_model.train()
                if world_size > 1:
                    dist.barrier()
            if stop_flag:
                break
        if global_step >= total_steps or stop_flag:
            break

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()

    if is_main:
        final_state = best_state_cpu or {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
        if len(late_pool) >= 2:
            late_sd = {
                k: (sum(st[k].float() for _, st in late_pool) / float(len(late_pool)) if late_pool[0][1][k].is_floating_point() else late_pool[0][1][k].clone())
                for k in late_pool[0][1]
            }
            save_fp16_bundle(out_dir / "backbone9_multiroot_swa_late_fp16.pt", late_sd, raw_model, cfg, scaler, tok, {"swa_steps": [s for s, _ in late_pool], "multiroot": True})
            final_state = late_sd
        save_fp16_bundle(out_dir / "backbone9_multiroot_final_fp16.pt", final_state, raw_model, cfg, scaler, tok, {"global_step": global_step, "multiroot": True, "history": history})
        (out_dir / "backbone9_summary.json").write_text(json.dumps({"global_step": global_step, "total_steps": total_steps, "best_mean_nll": best_mean_nll, "history": history}, indent=2))
        log("BACKBONE9_MULTIROOT_DONE", f"step={global_step}/{total_steps}", f"best_mean_nll={best_mean_nll:.5f}")


if __name__ == "__main__":
    main()
