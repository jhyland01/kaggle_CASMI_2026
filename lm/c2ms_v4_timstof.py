"""Training-Aligned Bruker timsTOF DualLineGraph C2MS-v4 Forward Simulator & Hard-Isomer Reranker.

Phase 23 Stage-2 (`v76` Candidate):
  - Aligns `DualLineGraphC2MSNet` end-to-end (Stage-1 forward spectral entropy + Stage-2 4-way
    hard-regioisomer InfoNCE + WiSE-FT) with our Stage-1 domain-consistent winners:
      1. Sub-precursor adaptive noise floor (`V1_sub_anchor`): rescues diagnostic low-intensity
         product ions on low-CE (`20 eV`) timsTOF scans dominated by unfragmented precursor.
      2. High-m/z (`>= 0.45 * prec_mz`) skeletal peak quota (`max_obs_peaks = 112`, `32` skeletal
         slots) so ring/bridge cleavages are never evicted by low-m/z alkyl clutter.
      3. Decoupled product-ion spectral entropy weighting: prevents unfragmented precursor height
         from distorting Li's dynamic entropy exponent `w = 0.25 + 0.25 * S` across product ions.
      4. Leak-free synthetic `timsTOF` stepped-CE (`[20, 40, 60] eV`) composite training spectra
         across multi-CE same-`(ion_mode, adduct)` training scans (matching the `24.6%` stepped-CE
         rows / `68.5%` stepped-CE molecules in `test.parquet`!).
  - Keeps `sigma_mz_da = 0.0075 Da` (`7.5 mDa`) intact to match Bruker `timsTOF` (`R ~ 40k`) jitter.
  - Pure first-principles (`LIB_WEIGHT = 0.0`) & 0.000% overlap with `All-450` and `Hard-NP-500`.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import pickle
import random
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from c2ms_linegraph import (
        C2MSConfig,
        DualLineGraphC2MSNet,
        _worker_extract_graph_and_decoys,
        build_leak_free_c2ms_splits,
        collate_c2ms_records,
        compute_c2ms_spectral_metrics,
        extract_c2ms_graph,
        log,
        synthesize_isomer_decoys,
    )
    from s2s_train import merge_molecule_peaks
except ImportError:
    from lm.c2ms_linegraph import (
        C2MSConfig,
        DualLineGraphC2MSNet,
        _worker_extract_graph_and_decoys,
        build_leak_free_c2ms_splits,
        collate_c2ms_records,
        compute_c2ms_spectral_metrics,
        extract_c2ms_graph,
        log,
        synthesize_isomer_decoys,
    )
    from lm.s2s_train import merge_molecule_peaks


def _li_entropy_weight(ints: np.ndarray) -> np.ndarray:
    s = float(ints.sum())
    if s <= 0.0:
        return np.ones_like(ints, dtype=np.float32) / max(len(ints), 1)
    p = ints / s
    s_raw = float(-np.sum(p * np.log(np.maximum(p, 1e-12))))
    if s_raw < 3.0:
        w = 0.25 + 0.25 * max(s_raw, 0.0)
        pw = np.power(p, w)
        p = pw / float(pw.sum())
    return p.astype(np.float32)


def prepare_v4_adaptive_spectrum(
    mzs: np.ndarray,
    ints: np.ndarray,
    prec_mz: float,
    max_peaks: int = 112,
    hi_quota: int = 32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sub-precursor adaptive floor + high-m/z skeletal quota + decoupled product-ion spectral entropy."""
    mzs = np.asarray(mzs, dtype=np.float64)
    ints = np.asarray(ints, dtype=np.float64)
    valid = np.isfinite(mzs) & np.isfinite(ints) & (ints > 0.0) & (mzs >= 25.0)
    if not np.any(valid):
        return np.array([100.0], dtype=np.float64), np.array([1.0], dtype=np.float32)
    mzs, ints = mzs[valid], ints[valid]

    imax = float(ints.max())
    is_prod = np.abs(mzs - prec_mz) > 1.50
    sub_max = float(ints[is_prod].max()) if np.any(is_prod) else imax
    is_hi_skel = is_prod & (mzs >= 0.45 * prec_mz)

    thr_hi = max(0.0003 * imax, 0.0030 * sub_max)
    thr_lo = max(0.0004 * imax, 0.0050 * sub_max)
    thr_pr = 0.0050 * imax
    thr_vec = np.where(is_hi_skel, thr_hi, np.where(is_prod, thr_lo, thr_pr))
    keep = ints >= thr_vec
    if int(keep.sum()) >= 3:
        mzs, ints = mzs[keep], ints[keep]

    if len(ints) > max_peaks:
        hi_idx = np.where((np.abs(mzs - prec_mz) > 1.50) & (mzs >= 0.45 * prec_mz))[0]
        if len(hi_idx) > hi_quota:
            hi_keep = hi_idx[np.argpartition(-ints[hi_idx], hi_quota - 1)[:hi_quota]]
        else:
            hi_keep = hi_idx
        rem_mask = np.ones(len(ints), dtype=np.bool_)
        rem_mask[hi_keep] = False
        rem_idx = np.where(rem_mask)[0]
        n_rem = max_peaks - len(hi_keep)
        if len(rem_idx) > n_rem > 0:
            rem_keep = rem_idx[np.argpartition(-ints[rem_idx], n_rem - 1)[:n_rem]]
        else:
            rem_keep = rem_idx[: max(n_rem, 0)]
        sel = np.concatenate([hi_keep, rem_keep])
        mzs, ints = mzs[sel], ints[sel]

    order = np.argsort(mzs)
    mzs, ints = mzs[order], ints[order]

    is_prod_f = np.abs(mzs - prec_mz) > 1.50
    tot_sum = float(ints.sum())
    if np.any(is_prod_f) and np.any(~is_prod_f) and tot_sum > 0.0:
        prod_share = float(ints[is_prod_f].sum()) / tot_sum
        p_out = np.zeros(len(ints), dtype=np.float64)
        p_prod = _li_entropy_weight(ints[is_prod_f]).astype(np.float64)
        p_prec = ints[~is_prod_f] / max(float(ints[~is_prod_f].sum()), 1e-12)
        eff_prod_share = max(prod_share, min(0.20, 3.0 * prod_share))
        p_out[is_prod_f] = eff_prod_share * p_prod
        p_out[~is_prod_f] = (1.0 - eff_prod_share) * p_prec
        return mzs, (p_out / max(float(p_out.sum()), 1e-12)).astype(np.float32)
    return mzs, _li_entropy_weight(ints)


class C2MSV4Stage1Dataset(Dataset):
    """Supports both raw training spectra AND synthetic stepped-CE merged spectra (`row >= len(smiles_arr)`)."""

    def __init__(
        self,
        row_indices: np.ndarray,
        smiles_arr: np.ndarray,
        adduct_arr: np.ndarray,
        features_mmap: np.ndarray,
        ce_resolved: np.ndarray,
        offsets: np.ndarray,
        lengths: np.ndarray,
        mzs_flat: np.ndarray,
        ints_flat: np.ndarray,
        graph_dict: Dict[str, Dict[str, Any]],
        synth_records: Optional[Dict[int, Dict[str, Any]]] = None,
        max_obs_peaks: int = 112,
    ):
        self.synth_records = synth_records or {}
        n_base = len(smiles_arr)
        valid_rows = []
        for r in row_indices:
            ri = int(r)
            if ri < n_base:
                if str(smiles_arr[ri]) in graph_dict:
                    valid_rows.append(ri)
            elif ri in self.synth_records and self.synth_records[ri]["smi"] in graph_dict:
                valid_rows.append(ri)
        self.rows = np.asarray(valid_rows, dtype=np.int64)
        self.smiles_arr = smiles_arr
        self.adduct_arr = adduct_arr
        self.features = features_mmap
        self.ce_resolved = ce_resolved
        self.offsets = offsets
        self.lengths = lengths
        self.mzs_flat = mzs_flat
        self.ints_flat = ints_flat
        self.graph_dict = graph_dict
        self.max_obs_peaks = max_obs_peaks

    def smi_at_row(self, r: int) -> str:
        if r < len(self.smiles_arr):
            return str(self.smiles_arr[r])
        return str(self.synth_records[r]["smi"])

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        r = int(self.rows[idx])
        if r >= len(self.smiles_arr):
            sr = self.synth_records[r]
            return {
                "graph": self.graph_dict[sr["smi"]],
                "obs_mz": sr["obs_mz"],
                "obs_p": sr["obs_p"],
                "adduct": sr["adduct"],
                "ion_mode": sr["ion_mode"],
                "prec_mz": sr["prec_mz"],
                "ce_ev": sr["ce_ev"],
            }
        smi = str(self.smiles_arr[r])
        g = self.graph_dict[smi]
        feat = self.features[r]
        ion_mode = 1.0 if float(feat[0]) > 0.5 else -1.0
        prec_mz = float(feat[1])
        ce_ev = float(self.ce_resolved[r])
        if not np.isfinite(ce_ev) or ce_ev <= 0.0:
            ce_ev = 30.0
        off = int(self.offsets[r])
        ln = int(self.lengths[r])
        omz, op = prepare_v4_adaptive_spectrum(
            self.mzs_flat[off : off + ln],
            self.ints_flat[off : off + ln],
            prec_mz=prec_mz,
            max_peaks=self.max_obs_peaks,
        )
        return {
            "graph": g,
            "obs_mz": omz,
            "obs_p": op,
            "adduct": str(self.adduct_arr[r]),
            "ion_mode": ion_mode,
            "prec_mz": prec_mz,
            "ce_ev": ce_ev,
        }


class C2MSV4Stage2ContrastiveDataset(Dataset):
    """4-way [G+, G_decoy_1..3] contrastive dataset over both single-CE and synthetic stepped-CE spectra."""

    def __init__(
        self,
        stage1_ds: C2MSV4Stage1Dataset,
        decoys_by_smi: Dict[str, List[str]],
        n_decoys: int = 3,
    ):
        self.base = stage1_ds
        self.decoys_by_smi = decoys_by_smi
        self.n_decoys = n_decoys
        valid_pos = [
            i for i, r in enumerate(stage1_ds.rows)
            if len(decoys_by_smi.get(stage1_ds.smi_at_row(int(r)), ())) >= 1
        ]
        self.valid_pos = np.asarray(valid_pos, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.valid_pos)

    def __getitem__(self, idx: int) -> List[Dict[str, Any]]:
        base_i = int(self.valid_pos[idx])
        r = int(self.base.rows[base_i])
        smi = self.base.smi_at_row(r)
        pos_rec = self.base[base_i]
        cand_pool = self.decoys_by_smi[smi]
        if len(cand_pool) >= self.n_decoys:
            chosen = random.sample(cand_pool, self.n_decoys)
        else:
            chosen = list(cand_pool) + [random.choice(cand_pool) for _ in range(self.n_decoys - len(cand_pool))]
        grp = [pos_rec]
        for d_smi in chosen:
            rec_d = dict(pos_rec)
            rec_d["graph"] = self.base.graph_dict[d_smi]
            grp.append(rec_d)
        return grp


def _collate_v4_stage2_groups(groups: Sequence[List[Dict[str, Any]]]) -> Dict[str, torch.Tensor]:
    flat = [rec for grp in groups for rec in grp]
    out = collate_c2ms_records(flat)
    out["group_size"] = torch.tensor(len(groups[0]), dtype=torch.long)
    return out


def _export_fp16_sd(model: DualLineGraphC2MSNet) -> Dict[str, torch.Tensor]:
    return {
        k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
        for k, v in model.state_dict().items()
    }


def load_c2ms_v4_checkpoint(ckpt_path: Path, device: torch.device) -> DualLineGraphC2MSNet:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg_d = dict(payload.get("cfg", {}))
    cfg_d["max_obs_peaks"] = int(cfg_d.get("max_obs_peaks", 112))
    cfg = C2MSConfig(**cfg_d)
    net = DualLineGraphC2MSNet(cfg)
    raw_sd = payload.get("state_dict_fp16") or payload["state_dict"]
    sd = {k: (v.float() if v.is_floating_point() else v) for k, v in raw_sd.items()}
    net.load_state_dict(sd, strict=True)
    net.to(device).eval()
    return net


@torch.no_grad()
def score_pools_with_c2ms_v4(
    c2ms_net: DualLineGraphC2MSNet,
    pools: Dict[Any, Dict[str, dict]],
    spec_by_mol: Dict[Any, List[dict]],
    device: torch.device,
    batch_size: int = 256,
    graph_cache: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
    prefix: str = "c2ms_v4",
    include_merged_view: bool = True,
) -> Dict[str, Optional[Dict[str, Any]]]:
    """Scores candidate pools with C2MS-v4 using training-aligned `prepare_v4_adaptive_spectrum` + clean merged views."""
    c2ms_net.eval()
    cfg = c2ms_net.cfg
    if graph_cache is None:
        graph_cache = {}

    missing_smis = set()
    for pool in pools.values():
        for e in pool.values():
            s = e.get("smiles", "")
            if s and s not in graph_cache:
                missing_smis.add(s)
    for s in sorted(missing_smis):
        graph_cache[s] = extract_c2ms_graph(s, max_atoms=cfg.max_atoms, max_bonds=cfg.max_bonds, max_frags=cfg.max_frags)

    prep_specs_by_mol: Dict[Any, List[Tuple[Dict[str, Any], float]]] = {}
    for mk, sp_list in spec_by_mol.items():
        p_list: List[Tuple[Dict[str, Any], float]] = []
        rows_by_pk: Dict[Tuple[int, int], List[Tuple[np.ndarray, np.ndarray, float, float, str, float]]] = defaultdict(list)
        for sp in sp_list:
            mz_a = np.asarray(sp["mz"], dtype=np.float64)
            it_a = np.asarray(sp["it"], dtype=np.float64)
            prec_mz = float(sp.get("prec", sp["feat"][1] if "feat" in sp else 300.0))
            ion_m = 1.0 if float(sp.get("ion_mode", sp["feat"][0] if "feat" in sp else 1.0)) > 0.0 else -1.0
            adduct_s = str(sp.get("adduct", "[M+H]+" if ion_m > 0 else "[M-H]-"))
            ce_val = float(sp.get("ce_resolved", sp["feat"][2] if "feat" in sp else 30.0))
            if not np.isfinite(ce_val) or ce_val <= 0.0:
                ce_val = 30.0
            omz, op = prepare_v4_adaptive_spectrum(mz_a, it_a, prec_mz=prec_mz, max_peaks=cfg.max_obs_peaks)
            p_list.append(({
                "obs_mz": omz,
                "obs_p": op,
                "adduct": adduct_s,
                "ion_mode": ion_m,
                "prec_mz": prec_mz,
                "ce_ev": ce_val,
            }, 1.0))
            pk = (1 if ion_m > 0 else -1, int(round(prec_mz * 5.0)))
            rows_by_pk[pk].append((mz_a, it_a, prec_mz, ion_m, adduct_s, ce_val))

        if include_merged_view and len(sp_list) >= 2:
            ranked_grps = sorted(
                [(pk, grp) for pk, grp in rows_by_pk.items() if len(grp) >= 2],
                key=lambda x: (-len(x[1]), -x[0][0]),
            )[:2]
            for _, grp in ranked_grps:
                m_mer, i_mer = merge_molecule_peaks(
                    [x[0] for x in grp], [x[1] for x in grp],
                    merge_tol_da=0.005, max_peaks=128, min_rel_int=0.001,
                )
                if len(m_mer) >= 4:
                    prec_m = float(np.mean([x[2] for x in grp]))
                    ce_m = float(np.clip(np.mean([x[5] for x in grp]), 20.0, 55.0))
                    omz_m, op_m = prepare_v4_adaptive_spectrum(m_mer, i_mer, prec_mz=prec_m, max_peaks=cfg.max_obs_peaks)
                    p_list.append(({
                        "obs_mz": omz_m,
                        "obs_p": op_m,
                        "adduct": grp[0][4],
                        "ion_mode": grp[0][3],
                        "prec_mz": prec_m,
                        "ce_ev": ce_m,
                    }, 0.25))
        prep_specs_by_mol[mk] = p_list

    jobs: List[Dict[str, Any]] = []
    job_refs: List[Tuple[Any, str, float]] = []
    for mk, pool in pools.items():
        p_specs = prep_specs_by_mol.get(mk, [])
        for ik, e in pool.items():
            g = graph_cache.get(e.get("smiles", ""))
            if not p_specs or g is None:
                for suf in ("combo", "full", "sub", "cos", "prec"):
                    e[f"{prefix}_{suf}"] = 0.0
                continue
            e["c2ms_formula"] = g["formula"]
            for sp_d, w_sp in p_specs:
                jobs.append({"graph": g, **sp_d})
                job_refs.append((mk, ik, w_sp))

    order = sorted(
        range(len(jobs)),
        key=lambda idx: (int(jobs[idx]["graph"]["n_frags"]), int(jobs[idx]["graph"]["n_atoms"])),
    )

    acc: Dict[Tuple[Any, str], List[Tuple[float, float, float, float, float, float]]] = defaultdict(list)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(device)[0] >= 8) else torch.float16

    for start in range(0, len(order), batch_size):
        b_idx = order[start : start + batch_size]
        batch = collate_c2ms_records([jobs[i] for i in b_idx])
        bg = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            log_q = c2ms_net(bg)
        met = compute_c2ms_spectral_metrics(log_q.float(), bg, sigma_mz_da=cfg.sigma_mz_da, tau_mz_da=cfg.tau_mz_da)
        m_combo = met["combo_score"].cpu().numpy()
        m_full = met["ent_full"].cpu().numpy()
        m_sub = met["ent_sub"].cpu().numpy()
        m_cos = met["cos_sub"].cpu().numpy()
        m_prec = met["non_halluc"].cpu().numpy()
        for k_pos, orig_i in enumerate(b_idx):
            mk, ik, w_sp = job_refs[orig_i]
            acc[(mk, ik)].append((
                w_sp,
                float(m_combo[k_pos]),
                float(m_full[k_pos]),
                float(m_sub[k_pos]),
                float(m_cos[k_pos]),
                float(m_prec[k_pos]),
            ))

    for mk, pool in pools.items():
        for ik, e in pool.items():
            vals = acc.get((mk, ik))
            if vals:
                arr = np.asarray(vals, dtype=np.float64)
                w = arr[:, 0]
                w_sum = max(float(w.sum()), 1e-12)
                e[f"{prefix}_combo"] = float(np.dot(w, arr[:, 1]) / w_sum)
                e[f"{prefix}_full"] = float(np.dot(w, arr[:, 2]) / w_sum)
                e[f"{prefix}_sub"] = float(np.dot(w, arr[:, 3]) / w_sum)
                e[f"{prefix}_cos"] = float(np.dot(w, arr[:, 4]) / w_sum)
                e[f"{prefix}_prec"] = float(np.dot(w, arr[:, 5]) / w_sum)
            else:
                for suf in ("combo", "full", "sub", "cos", "prec"):
                    e.setdefault(f"{prefix}_{suf}", 0.0)
    return graph_cache


def train_c2ms_v4_pipeline(
    data_dir: Path,
    out_dir: Path,
    warmstart_ckpt_path: Path,
    forbidden_eval_keys: Optional[set] = None,
    epochs: int = 2,
    stage2_steps: int = 1400,
    batch_size: int = 112,
    stage2_batch_groups: int = 24,
    lr_stage1: float = 8e-5,
    lr_stage2: float = 2.5e-5,
    seed: int = 44,
) -> Tuple[Path, Path]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16

    cfg = C2MSConfig(max_obs_peaks=112, sigma_mz_da=0.0075, tau_mz_da=0.0180)
    splits = build_leak_free_c2ms_splits(data_dir, out_dir, seed=42)
    smiles_arr = splits["smiles_arr"]
    key_arr = splits["key_arr"]
    adduct_arr = splits["adduct_arr"]
    features = splits["features"]
    offsets = splits["offsets"]
    lengths = splits["lengths"]
    mzs_flat = splits["mzs"]
    ints_flat = splits["ints"]
    ce_resolved = splits["ce_resolved"]
    lib_arr = pq.read_table(data_dir / "train_targets.parquet", columns=["ingest_lib"])["ingest_lib"].to_pandas().astype(str).to_numpy()

    # Exact zero-leakage alignment with B4/B5/B6: exclude All-450 + Hard-NP-500 + 1,200 internal-val NP keys!
    forb_eval = set(str(k) for k in (forbidden_eval_keys or set()))
    raw_train_idx = np.asarray(splits["train_idx"], dtype=np.int64)
    rng_np = np.random.default_rng(42 + 101)
    non_e180_mask = lib_arr[raw_train_idx] != "enveda-180"
    all_np_keys = list(pd.unique(key_arr[raw_train_idx[non_e180_mask]]))
    rng_np.shuffle(all_np_keys)
    internal_val_keys = set([str(k) for k in all_np_keys if str(k) not in forb_eval][:1200])

    forb_all = forb_eval | internal_val_keys
    in_forb = pd.Series(key_arr[raw_train_idx]).astype(str).isin(forb_all).to_numpy()
    pure_train_idx = raw_train_idx[~in_forb]
    cand_val_rows = raw_train_idx[pd.Series(key_arr[raw_train_idx]).astype(str).isin(internal_val_keys).to_numpy()]
    if len(cand_val_rows) > 3600:
        cand_val_rows = np.sort(rng_np.choice(cand_val_rows, size=3600, replace=False))
    assert not (set(key_arr[pure_train_idx].astype(str)) & forb_all), "LEAK IN C2MS-v4 PURE_TRAIN_IDX!"

    non_e180_train = pure_train_idx[lib_arr[pure_train_idx] != "enveda-180"]
    fit_base_idx = np.concatenate([pure_train_idx, non_e180_train])

    train_smis = set(pd.unique(smiles_arr[pure_train_idx]).tolist())
    val_smis = set(pd.unique(smiles_arr[cand_val_rows]).tolist())
    all_smis = sorted(train_smis | val_smis)

    t_g = time.time()
    n_workers = max(1, min(12, os.cpu_count() or 4))
    need_decoys = bool(stage2_steps > 0)
    worker_args = [
        (s, cfg.max_atoms, cfg.max_bonds, cfg.max_frags, (need_decoys and (s in train_smis)))
        for s in all_smis
    ]
    graph_dict: Dict[str, Dict[str, Any]] = {}
    synth_decoys: Dict[str, List[str]] = {}
    extra_decoy_smis = set()

    with Pool(n_workers) as pool:
        for smi, g, decs in pool.imap_unordered(_worker_extract_graph_and_decoys, worker_args, chunksize=250):
            if g is not None:
                graph_dict[smi] = g
                if decs:
                    synth_decoys[smi] = decs
                    for ds in decs:
                        if ds not in graph_dict:
                            extra_decoy_smis.add(ds)

    extra_list = [s for s in sorted(extra_decoy_smis) if s not in graph_dict]
    if extra_list:
        extra_args = [(s, cfg.max_atoms, cfg.max_bonds, cfg.max_frags, False) for s in extra_list]
        with Pool(n_workers) as pool:
            for smi, g, _ in pool.imap_unordered(_worker_extract_graph_and_decoys, extra_args, chunksize=250):
                if g is not None:
                    graph_dict[smi] = g
    log(f"[C2MS-v4] Precomputed {len(graph_dict):,} molecular graphs + hard-isomer decoys in {time.time() - t_g:.1f}s")

    # Synthesize leak-free timsTOF stepped-CE ([20, 40, 60] eV) merged spectra strictly from pure_train_idx!
    t_syn = time.time()
    rows_by_mol: Dict[str, List[int]] = defaultdict(list)
    for r in pure_train_idx.tolist():
        if str(smiles_arr[r]) in graph_dict:
            rows_by_mol[str(key_arr[r])].append(int(r))

    synth_records: Dict[int, Dict[str, Any]] = {}
    synth_row_ids: List[int] = []
    next_syn = int(len(smiles_arr)) + 1000
    for ik_m, r_list in rows_by_mol.items():
        if len(r_list) < 2:
            continue
        by_pk: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        for r in r_list:
            rf = features[r]
            pk = (1 if float(rf[0]) > 0.5 else -1, int(round(float(rf[1]) * 5.0)))
            by_pk[pk].append(r)
        for pk, grp_rs in by_pk.items():
            if len(grp_rs) < 2:
                continue
            ces = [float(ce_resolved[r]) if np.isfinite(ce_resolved[r]) and ce_resolved[r] > 0 else 30.0 for r in grp_rs]
            if max(ces) - min(ces) < 12.0:
                continue
            mzs_l, ints_l, precs_l = [], [], []
            for r in grp_rs:
                off, ln = int(offsets[r]), int(lengths[r])
                mzs_l.append(np.asarray(mzs_flat[off : off + ln], dtype=np.float64))
                ints_l.append(np.asarray(ints_flat[off : off + ln], dtype=np.float64))
                precs_l.append(float(features[r, 1]))
            m_mer, i_mer = merge_molecule_peaks(mzs_l, ints_l, merge_tol_da=0.005, max_peaks=144, min_rel_int=0.0005)
            if len(m_mer) >= 6:
                prec_m = float(np.mean(precs_l))
                ce_m = float(np.clip(np.mean(ces), 22.0, 52.0))
                omz_m, op_m = prepare_v4_adaptive_spectrum(m_mer, i_mer, prec_mz=prec_m, max_peaks=cfg.max_obs_peaks)
                r0 = grp_rs[0]
                synth_records[next_syn] = {
                    "smi": str(smiles_arr[r0]),
                    "obs_mz": omz_m,
                    "obs_p": op_m,
                    "adduct": str(adduct_arr[r0]),
                    "ion_mode": 1.0 if pk[0] > 0 else -1.0,
                    "prec_mz": prec_m,
                    "ce_ev": ce_m,
                }
                synth_row_ids.append(next_syn)
                next_syn += 1
                if len(synth_row_ids) >= 55000:
                    break
        if len(synth_row_ids) >= 55000:
            break
    log(f"[C2MS-v4] Synthesized {len(synth_row_ids):,} leak-free timsTOF stepped-CE composite training spectra in {time.time() - t_syn:.1f}s")

    form_to_train_smis: Dict[str, List[Tuple[str, str]]] = {}
    smi_to_ik: Dict[str, str] = {}
    for r in pure_train_idx.tolist():
        s = str(smiles_arr[r])
        if s in graph_dict and s not in smi_to_ik:
            ik = str(key_arr[r])
            smi_to_ik[s] = ik
            form_to_train_smis.setdefault(graph_dict[s]["formula"], []).append((s, ik))

    decoys_by_smi: Dict[str, List[str]] = {}
    for s in train_smis:
        if s not in graph_dict:
            continue
        ik_true = smi_to_ik.get(s, "")
        fs = graph_dict[s]["formula"]
        cands = []
        for ds in synth_decoys.get(s, ()):
            if ds in graph_dict and ds != s:
                cands.append(ds)
        for ts, tik in form_to_train_smis.get(fs, ())[:12]:
            if ts != s and tik != ik_true and ts not in cands:
                cands.append(ts)
            if len(cands) >= 8:
                break
        if cands:
            decoys_by_smi[s] = cands

    fit_all_rows = np.concatenate([fit_base_idx, np.asarray(synth_row_ids, dtype=np.int64)])
    train_ds = C2MSV4Stage1Dataset(
        fit_all_rows, smiles_arr, adduct_arr, features, ce_resolved,
        offsets, lengths, mzs_flat, ints_flat, graph_dict,
        synth_records=synth_records, max_obs_peaks=cfg.max_obs_peaks,
    )
    val_ds = C2MSV4Stage1Dataset(
        cand_val_rows, smiles_arr, adduct_arr, features, ce_resolved,
        offsets, lengths, mzs_flat, ints_flat, graph_dict,
        synth_records=None, max_obs_peaks=cfg.max_obs_peaks,
    )
    log(f"[C2MS-v4] Stage-1 train_rows={len(train_ds):,} (incl. {len(synth_row_ids):,} stepped-CE) | unseen_NP_val={len(val_ds):,}")

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=4,
        pin_memory=use_amp, collate_fn=collate_c2ms_records, persistent_workers=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=2,
        pin_memory=use_amp, collate_fn=collate_c2ms_records,
    )

    model = load_c2ms_v4_checkpoint(warmstart_ckpt_path, device)
    model.cfg = cfg

    @torch.no_grad()
    def _eval_val() -> Dict[str, float]:
        model.eval()
        tot_n = 0
        sums = {"loss": 0.0, "combo": 0.0, "ent_full": 0.0, "ent_sub": 0.0, "cos_sub": 0.0}
        for b in val_loader:
            bg = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                lq = model(bg)
            met = compute_c2ms_spectral_metrics(lq.float(), bg, cfg.sigma_mz_da, cfg.tau_mz_da)
            bs = lq.shape[0]
            tot_n += bs
            sums["loss"] += float(met["loss"].sum().item())
            sums["combo"] += float(met["combo_score"].sum().item())
            sums["ent_full"] += float(met["ent_full"].sum().item())
            sums["ent_sub"] += float(met["ent_sub"].sum().item())
            sums["cos_sub"] += float(met["cos_sub"].sum().item())
        return {k: v / max(tot_n, 1) for k, v in sums.items()}

    swa_ckpt_path = out_dir / "c2ms_v4_swa_fp16.pt"
    s2_ckpt_path = out_dir / "c2ms_v4_s2_fp16.pt"

    init_val = _eval_val()
    log(f"[C2MS-v4 Step-0 Warmstart] val_combo={init_val['combo']:.5f} (ent_full={init_val['ent_full']:.4f}, ent_sub={init_val['ent_sub']:.4f}, cos_sub={init_val['cos_sub']:.4f})")
    history: List[Dict[str, Any]] = [{"stage": "0_warmstart", **{f"val_{k}": round(v, 5) for k, v in init_val.items()}}]

    step0_sd16 = _export_fp16_sd(model)
    scored_snaps: List[Tuple[float, float, Dict[str, torch.Tensor]]] = [(float(init_val["combo"]), 0.0, step0_sd16)]
    best_val_combo = float(init_val["combo"])
    best_s1_sd16 = step0_sd16

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr_stage1, betas=(0.9, 0.95), weight_decay=1e-2)
    total_s1_steps = max(1, epochs * len(train_loader))
    warmup_s1 = max(25, int(0.05 * total_s1_steps))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda st: (st + 1) / warmup_s1 if st < warmup_s1 else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (st - warmup_s1) / max(1, total_s1_steps - warmup_s1)))),
    )
    scaler_amp = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    for ep in range(1, epochs + 1):
        model.train()
        t_ep = time.time()
        loss_acc, combo_acc, n_seen = 0.0, 0.0, 0
        half_step = max(1, len(train_loader) // 2)
        for step_i, b in enumerate(train_loader, 1):
            bg = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                lq = model(bg)
            met = compute_c2ms_spectral_metrics(lq.float(), bg, cfg.sigma_mz_da, cfg.tau_mz_da)
            loss = met["loss"].mean()
            if scaler_amp.is_enabled():
                scaler_amp.scale(loss).backward()
                scaler_amp.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler_amp.step(optimizer)
                scaler_amp.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

            bs = lq.shape[0]
            loss_acc += float(loss.item()) * bs
            combo_acc += float(met["combo_score"].mean().item()) * bs
            n_seen += bs
            if step_i % 400 == 0:
                log(f"  [C2MS-v4 S1 Ep {ep}/{epochs} step {step_i}/{len(train_loader)}] train_combo={combo_acc / n_seen:.4f} | {time.time() - t_ep:.1f}s")

            if step_i == half_step and step_i < len(train_loader):
                vh = _eval_val()
                sd_h = _export_fp16_sd(model)
                ep_f = round(ep - 0.5, 2)
                scored_snaps.append((float(vh["combo"]), ep_f, sd_h))
                history.append({"stage": 1, "epoch": ep_f, **{f"val_{k}": round(v, 5) for k, v in vh.items()}})
                log(f"[C2MS-v4 S1 Ep {ep_f:.1f}/{epochs}] val_combo={vh['combo']:.5f} (ent_sub={vh['ent_sub']:.4f}, cos_sub={vh['cos_sub']:.4f})")
                if float(vh["combo"]) > best_val_combo:
                    best_val_combo = float(vh["combo"])
                    best_s1_sd16 = sd_h
                model.train()

        vm = _eval_val()
        sd_e = _export_fp16_sd(model)
        scored_snaps.append((float(vm["combo"]), float(ep), sd_e))
        history.append({"stage": 1, "epoch": float(ep), "train_combo": round(combo_acc / max(n_seen, 1), 5), **{f"val_{k}": round(v, 5) for k, v in vm.items()}, "sec": round(time.time() - t_ep, 1)})
        log(f"[C2MS-v4 S1 Ep {ep:.1f}/{epochs}] train_combo={combo_acc / max(n_seen, 1):.4f} | val_combo={vm['combo']:.5f} (step0={init_val['combo']:.5f}) | {time.time() - t_ep:.1f}s")
        if float(vm["combo"]) > best_val_combo:
            best_val_combo = float(vm["combo"])
            best_s1_sd16 = sd_e

    non_zero = [x for x in scored_snaps if x[1] > 0.0]
    top_snaps = sorted(non_zero if len(non_zero) >= 2 else scored_snaps, key=lambda x: -x[0])[:3]
    if len(top_snaps) >= 2:
        avg_sd16: Dict[str, torch.Tensor] = {}
        for k in top_snaps[0][2]:
            t0 = top_snaps[0][2][k]
            if t0.is_floating_point():
                avg_sd16[k] = (sum(x[2][k].float() for x in top_snaps) / float(len(top_snaps))).half()
            else:
                avg_sd16[k] = t0
        model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in avg_sd16.items()}, strict=True)
        swa_m = _eval_val()
        snap_eps = [x[1] for x in top_snaps]
        log(f"[C2MS-v4 Stage-1 Top-3 SWA {snap_eps}] val_combo={swa_m['combo']:.5f} vs best_single={best_val_combo:.5f}")
        history.append({"stage": "1_swa", "snap_epochs": snap_eps, **{f"val_{k}": round(v, 5) for k, v in swa_m.items()}})
        if float(swa_m["combo"]) >= best_val_combo - 0.0003:
            best_val_combo = max(best_val_combo, float(swa_m["combo"]))
            best_s1_sd16 = avg_sd16

    model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in best_s1_sd16.items()}, strict=True)
    torch.save({"cfg": asdict(cfg), "state_dict_fp16": best_s1_sd16, "history": history}, swa_ckpt_path)

    best_s2_sd16 = copy.deepcopy(best_s1_sd16)
    if stage2_steps > 0 and len(decoys_by_smi) >= 100:
        s2_ds = C2MSV4Stage2ContrastiveDataset(train_ds, decoys_by_smi, n_decoys=3)
        s2_loader = DataLoader(
            s2_ds, batch_size=stage2_batch_groups, shuffle=True, num_workers=4,
            pin_memory=use_amp, collate_fn=_collate_v4_stage2_groups, drop_last=True,
        )
        opt_s2 = torch.optim.AdamW(model.parameters(), lr=lr_stage2, betas=(0.9, 0.95), weight_decay=1e-2)
        sched_s2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s2, T_max=stage2_steps, eta_min=1e-6)

        val_iso_groups = []
        rng_v = random.Random(seed + 7)
        seen_val_smi = set()
        for vi in range(len(val_ds)):
            r = int(val_ds.rows[vi])
            vsmi = str(smiles_arr[r])
            if vsmi in seen_val_smi:
                continue
            seen_val_smi.add(vsmi)
            vdecs = [d for d in synthesize_isomer_decoys(vsmi, max_out=3) if d != vsmi]
            for ds in vdecs:
                if ds not in graph_dict:
                    gd = extract_c2ms_graph(ds, cfg.max_atoms, cfg.max_bonds, cfg.max_frags)
                    if gd is not None:
                        graph_dict[ds] = gd
            vdecs = [d for d in vdecs if d in graph_dict]
            if len(vdecs) >= 2:
                while len(vdecs) < 3:
                    vdecs.append(rng_v.choice(vdecs))
                pos_rec = val_ds[vi]
                grp = [pos_rec]
                for ds in vdecs[:3]:
                    rd = dict(pos_rec)
                    rd["graph"] = graph_dict[ds]
                    grp.append(rd)
                val_iso_groups.append(grp)
            if len(val_iso_groups) >= 400:
                break

        @torch.no_grad()
        def _eval_val_isomer_top1() -> Tuple[float, float]:
            if not val_iso_groups:
                return 0.0, 0.0
            model.eval()
            hits = 0
            margins = []
            for st in range(0, len(val_iso_groups), 24):
                chunk = val_iso_groups[st : st + 24]
                bg = _collate_v4_stage2_groups(chunk)
                gsz = int(bg.pop("group_size").item())
                bg = {k: v.to(device, non_blocking=True) for k, v in bg.items()}
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    lq = model(bg)
                met = compute_c2ms_spectral_metrics(lq.float(), bg, cfg.sigma_mz_da, cfg.tau_mz_da)
                sc = met["combo_score"].view(-1, gsz)
                hits += int((sc[:, 0] > sc[:, 1:].max(dim=1).values).sum().item())
                margins.extend((sc[:, 0] - sc[:, 1:].max(dim=1).values).cpu().tolist())
            return hits / len(val_iso_groups), float(np.mean(margins))

        base_top1, base_marg = _eval_val_isomer_top1()
        base_vm = _eval_val()
        best_s2_crit = base_top1 + 0.50 * base_marg + 0.35 * float(base_vm["combo"])
        best_s2_step = 0
        log(f"[C2MS-v4 Stage-2 Init] 4-way regioisomer Top-1={100.0 * base_top1:.2f}% | margin={base_marg:+.4f} | crit={best_s2_crit:.4f}")

        s2_iter = iter(s2_loader)
        t_s2 = time.time()
        tau_nce = 0.06
        loss_run, acc_run, n_run = 0.0, 0.0, 0

        for step in range(1, stage2_steps + 1):
            model.train()
            try:
                b = next(s2_iter)
            except StopIteration:
                s2_iter = iter(s2_loader)
                b = next(s2_iter)

            gsz = int(b.pop("group_size").item())
            bg = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            opt_s2.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                lq = model(bg)
            met = compute_c2ms_spectral_metrics(lq.float(), bg, cfg.sigma_mz_da, cfg.tau_mz_da)

            s1_pos_loss = met["loss"].view(-1, gsz)[:, 0].mean()
            scores_grp = met["combo_score"].view(-1, gsz) / tau_nce
            targets = torch.zeros(scores_grp.shape[0], dtype=torch.long, device=device)
            nce_loss = F.cross_entropy(scores_grp, targets)
            loss = 0.45 * s1_pos_loss + 0.55 * nce_loss

            if scaler_amp.is_enabled():
                scaler_amp.scale(loss).backward()
                scaler_amp.unscale_(opt_s2)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler_amp.step(opt_s2)
                scaler_amp.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt_s2.step()
            sched_s2.step()

            loss_run += float(loss.item())
            acc_run += float((scores_grp[:, 0] > scores_grp[:, 1:].max(dim=1).values).float().mean().item())
            n_run += 1

            if step % 200 == 0 or step == stage2_steps:
                v_top1, v_marg = _eval_val_isomer_top1()
                v_m = _eval_val()
                s2_crit = v_top1 + 0.50 * v_marg + 0.35 * float(v_m["combo"])
                log(
                    f"[C2MS-v4 S2 step {step}/{stage2_steps}] train_4way={100.0 * acc_run / n_run:.1f}% | "
                    f"val_4way_top1={100.0 * v_top1:.2f}% (marg={v_marg:+.4f}) | val_combo={v_m['combo']:.4f} | crit={s2_crit:.4f} | {time.time() - t_s2:.1f}s"
                )
                history.append({
                    "stage": 2,
                    "step": step,
                    "train_loss": round(loss_run / n_run, 5),
                    "val_4way_top1": round(v_top1, 5),
                    "val_4way_margin": round(v_marg, 5),
                    "val_combo": round(float(v_m["combo"]), 5),
                    "s2_crit": round(s2_crit, 5),
                })
                loss_run, acc_run, n_run = 0.0, 0.0, 0
                if s2_crit >= best_s2_crit:
                    best_s2_crit = s2_crit
                    best_s2_step = step
                    best_s2_sd16 = _export_fp16_sd(model)

        # WiSE-FT sweep between Stage-1 SWA and Stage-2 Hard-Isomer checkpoint on unseen NP validation!
        best_wise_sd16 = best_s2_sd16
        best_wise_alpha = 1.0 if best_s2_step > 0 else 0.0
        if best_s2_step > 0:
            for alpha in (0.55, 0.75, 0.90):
                cand_sd16: Dict[str, torch.Tensor] = {}
                for k in best_s2_sd16:
                    tr = best_s2_sd16[k]
                    if tr.is_floating_point():
                        cand_sd16[k] = (alpha * tr.float() + (1.0 - alpha) * best_s1_sd16[k].float()).half()
                    else:
                        cand_sd16[k] = tr
                model.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in cand_sd16.items()}, strict=True)
                wt1, wm = _eval_val_isomer_top1()
                wv = _eval_val()
                wcrit = wt1 + 0.50 * wm + 0.35 * float(wv["combo"])
                history.append({"stage": "2_wise_ft", "alpha": alpha, "val_4way_top1": round(wt1, 5), "val_4way_margin": round(wm, 5), "val_combo": round(float(wv["combo"]), 5), "s2_crit": round(wcrit, 5)})
                if wcrit >= best_s2_crit:
                    best_s2_crit = wcrit
                    best_wise_alpha = alpha
                    best_wise_sd16 = cand_sd16
        log(f"[C2MS-v4 Stage-2 Selected] best_step={best_s2_step}/{stage2_steps} | wise_alpha={best_wise_alpha:.2f} | crit={best_s2_crit:.4f}")
        best_s2_sd16 = best_wise_sd16

    torch.save({"cfg": asdict(cfg), "state_dict_fp16": best_s2_sd16, "history": history}, s2_ckpt_path)
    json.dump(history, open(out_dir / "c2ms_v4_history.json", "w"), indent=2)
    log(f"[C2MS-v4] Saved SWA ({swa_ckpt_path.stat().st_size / 1e6:.1f} MB) & Stage-2 ({s2_ckpt_path.stat().st_size / 1e6:.1f} MB)")
    return swa_ckpt_path, s2_ckpt_path


def _self_test() -> None:
    t0 = time.time()
    ckpt = Path("results/kaggle_substructure_fpnet/c2ms_linegraph_swa.pt")
    if not ckpt.exists():
        ckpt = Path("/content/models/c2ms_linegraph_swa.pt")
    assert ckpt.exists(), f"Missing {ckpt}"
    dev = torch.device("cpu")
    net = load_c2ms_v4_checkpoint(ckpt, dev)

    # Verify sub-precursor floor rescues low-intensity product ions under 98% unfragmented precursor!
    mzs = np.array([109.029, 137.024, 153.019, 287.055, 303.050], dtype=np.float64)
    ints = np.array([120.0, 240.0, 350.0, 180.0, 100000.0], dtype=np.float64)
    omz, op = prepare_v4_adaptive_spectrum(mzs, ints, prec_mz=303.050, max_peaks=112)
    assert len(omz) == 5, f"Expected all 5 sub-precursor peaks rescued, got {len(omz)}"
    assert float(op[:-1].sum()) >= 0.025, f"Expected decoupled product share >= 2.5%, got {float(op[:-1].sum()):.4f}"

    rutin = "CC1OC(OCC2OC(Oc3c(-c4ccc(O)c(O)c4)oc4cc(O)cc(O)c4c3=O)C(O)C(O)C2O)C(O)C(O)C1O"
    g = extract_c2ms_graph(rutin, max_atoms=net.cfg.max_atoms, max_bonds=net.cfg.max_bonds, max_frags=net.cfg.max_frags)
    assert g is not None
    rec = {"graph": g, "obs_mz": omz, "obs_p": op, "adduct": "[M+H]+", "ion_mode": 1.0, "prec_mz": 611.161, "ce_ev": 25.0}
    batch = collate_c2ms_records([rec])
    net.train()
    lq = net(batch)
    met = compute_c2ms_spectral_metrics(lq, batch)
    loss = met["loss"].mean()
    loss.backward()
    gn = [p.grad.norm().item() for p in net.parameters() if p.grad is not None]
    assert len(gn) > 20 and all(math.isfinite(x) for x in gn)

    dummy_pools = {"m1": {"IK_RUT": {"smiles": rutin, "mass": 610.1534}}}
    dummy_specs = {"m1": [
        {"mz": np.array([303.050, 465.103, 611.161]), "it": np.array([900.0, 450.0, 10000.0]), "prec": 611.161, "ion_mode": 1.0, "adduct": "[M+H]+", "ce_resolved": 20.0},
        {"mz": np.array([153.019, 303.050, 611.161]), "it": np.array([600.0, 2200.0, 800.0]), "prec": 611.161, "ion_mode": 1.0, "adduct": "[M+H]+", "ce_resolved": 40.0},
    ]}
    score_pools_with_c2ms_v4(net, dummy_pools, dummy_specs, dev, batch_size=16, prefix="c2ms_v4")
    c_val = dummy_pools["m1"]["IK_RUT"]["c2ms_v4_combo"]
    assert 0.0 < c_val <= 1.0
    print(f"  C2MS-v4 timsTOF self-test OK in {time.time() - t0:.2f}s | rutin_c2ms_v4_combo={c_val:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--data", type=Path, default=Path("/content/ws/s2s_data"))
    ap.add_argument("--out", type=Path, default=Path("/content/results/c2ms_v4_exp"))
    ap.add_argument("--warmstart", type=Path, default=Path("/content/models/c2ms_linegraph_swa.pt"))
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--stage2_steps", type=int, default=1400)
    ap.add_argument("--batch_size", type=int, default=112)
    ap.add_argument("--seed", type=int, default=44)
    args = ap.parse_args()
    if args.self_test:
        _self_test()
    elif args.train:
        train_c2ms_v4_pipeline(
            data_dir=args.data,
            out_dir=args.out,
            warmstart_ckpt_path=args.warmstart,
            epochs=args.epochs,
            stage2_steps=args.stage2_steps,
            batch_size=args.batch_size,
            seed=args.seed,
        )
    else:
        ap.print_help()
