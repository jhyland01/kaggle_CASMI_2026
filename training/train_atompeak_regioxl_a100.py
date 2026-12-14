#!/usr/bin/env python3
"""Colab A100/L4 Trainer for `AtomPeak-RegioXL v2` (Physics-Grounded Dual-Polarity
Bidirectional Peak<->Atom Cross-Attention + Exact 1+2-Bond Cleavage Bias
+ Listwise Differential Regioisomer Slate Transformer + CLIP & 256-Bit FP Grounding).

Fixes ALL 3 bottlenecks caught in v1:
  1. ZERO COCONUT Domain-Shift Shortcut: Training decoys are mined STRICTLY from the
     same spectrum-bearing training distribution (`allowed_train_mols`, 296,705 CV-clean /
     366,035 full molecules — NEVER spectrum-less COCONUT!) AND raw `gdesc` is removed
     from `ind_fuse` & `set_in`.
  2. Immediate Chemical Grounding from Step 1:
     - 256-bit Morgan R2 FP BCE on spectral encoder (`w=1.5`) + molecular encoder (`w=0.25`)
     - 240-way In-Batch Global CLIP InfoNCE (`z_spec @ z_mol_all.T`, `w=1.0`)
     - Exact FP32 1-bond & 2-bond ring cleavage peak<->atom physics bias inside `BiCrossLayer`!
  3. Easy->Hard Regioisomer Curriculum:
     - Ep 1-2: 35% hard same-formula + 65% near-mass/diverse decoys, absent_prob=0.0
     - Ep 3:   60% hard same-formula + 40% near-mass decoys, absent_prob=0.08
     - Ep 4+:  80% hard same-formula regioisomers + 20% near-mass decoys, absent_prob=0.15

License: MIT (original code — Team Molecool bois).
"""
from __future__ import annotations

import argparse
import copy
import gzip
import json
import math
import multiprocessing as mp
import os
import pickle
import random
import sys
import time
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

_THIS_DIR = Path(__file__).resolve().parent
for _cand in (_THIS_DIR.parent, _THIS_DIR, Path.cwd()):
    if (_cand / "route2" / "atompeak_regioxl_kit.py").is_file():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break
    if (_cand / "atompeak_regioxl_kit.py").is_file():
        if str(_cand) not in sys.path:
            sys.path.insert(0, str(_cand))
        break

try:
    from route2.atompeak_regioxl_kit import (
        AtomPeakRegioXL,
        collate_multi_spectra,
        collate_regio_graphs,
        featurize_multi_spectra,
        score_panel_regioxl,
        smiles_to_regio_graph,
    )
except ImportError:
    from atompeak_regioxl_kit import (
        AtomPeakRegioXL,
        collate_multi_spectra,
        collate_regio_graphs,
        featurize_multi_spectra,
        score_panel_regioxl,
        smiles_to_regio_graph,
    )

_POPCNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _zn(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    ok = np.isfinite(a)
    out = np.full_like(a, np.nan)
    if ok.sum() < 2:
        out[ok] = 0.0
        return out
    mu = float(a[ok].mean())
    sd = float(a[ok].std())
    out[ok] = 0.0 if sd < 1e-9 else (a[ok] - mu) / sd
    return out


def _tanimoto_u64(anchor_fp: np.ndarray, cand_fps: np.ndarray) -> np.ndarray:
    inter = np.bitwise_and(cand_fps, anchor_fp[None, :]).view(np.uint8)
    union = np.bitwise_or(cand_fps, anchor_fp[None, :]).view(np.uint8)
    ci = _POPCNT_LUT[inter].sum(axis=1, dtype=np.float32)
    cu = _POPCNT_LUT[union].sum(axis=1, dtype=np.float32)
    return ci / np.maximum(cu, 1.0)


def _unpack_fp256(fp_u64: np.ndarray) -> np.ndarray:
    """Convert uint64[4] -> float32[256] binary vector (matching packbits bitorder='little')."""
    return np.unpackbits(fp_u64.view(np.uint8), bitorder="little").astype(np.float32)


def _auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int32)
    s = np.asarray(y_score, dtype=np.float64)
    ok = np.isfinite(s)
    y, s = y[ok], s[ok]
    pos = int((y == 1).sum())
    neg = int((y == 0).sum())
    if pos == 0 or neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1, dtype=np.float64)
    s_sorted = s[order]
    i = 0
    while i < len(s_sorted):
        j = i + 1
        while j < len(s_sorted) and s_sorted[j] == s_sorted[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    return float((float(ranks[y == 1].sum()) - pos * (pos + 1) / 2.0) / (pos * neg))


# ==============================================================================
# 1. Zero-Domain-Shift Same-Distribution Hard-Regioisomer Dataset
# ==============================================================================
class RegioSlateDataset(Dataset):
    """Same-distribution dual-polarity hard-regioisomer slate dataset with Easy->Hard curriculum."""

    def __init__(
        self,
        data_dir: Path,
        stage: str = "cv",
        epoch_samples: int = 40000,
        k_slate: int = 12,
        seed: int = 20261210,
        lru_max: int = 60000,
    ):
        self.data_dir = Path(data_dir)
        self.stage = stage
        self.epoch_samples = int(epoch_samples)
        self.k_slate = int(k_slate)
        self.base_seed = int(seed)
        self.lru_max = int(lru_max)
        self._gcache: OrderedDict[int, Optional[dict]] = OrderedDict()

        pool_df = pd.read_parquet(self.data_dir / "regioxl_pool_mols.parquet")
        self.pool_smiles = pool_df["smiles"].astype(str).tolist()
        self.pool_formula = pool_df["formula"].astype(str).tolist()
        self.pool_mass = pool_df["mass"].values.astype(np.float32)
        self.fp256 = np.load(self.data_dir / "regioxl_pool_fp256.npy", mmap_mode="r")

        sp = np.load(self.data_dir / "regioxl_train_specs.npz", allow_pickle=False)
        self.sp_mz = sp["mz"]
        self.sp_it = sp["it"]
        self.sp_off = sp["off"]
        self.sp_mol = sp["mol_idx"]
        self.sp_mode = sp["mode"]
        self.sp_adduct = sp["adduct_id"]
        self.sp_prec = sp["prec_mz"]
        self.sp_ce = sp["ce_ev"]
        self.sp_tims = sp["is_tims"]
        self.sp_np = sp["is_np"]
        self.sp_src = sp["src_id"]
        self.sp_quar = sp["cv_quarantined"]

        # Group allowed spectra by (mol_idx, mode) anchor
        anchor_map: Dict[Tuple[int, int], List[int]] = defaultdict(list)
        allowed_mols_set = set()
        for i in range(len(self.sp_mol)):
            if stage == "cv" and int(self.sp_quar[i]) != 0:
                continue
            midx = int(self.sp_mol[i])
            allowed_mols_set.add(midx)
            anchor_map[(midx, int(self.sp_mode[i]))].append(i)

        # CRITICAL v2 FIX: Build decoy pools STRICTLY from `allowed_mols` (spectrum-bearing training mols ONLY!)
        # Eliminates 100% of COCONUT (in_train==0) distribution-shift shortcuts!
        self.allowed_mols = np.array(sorted(allowed_mols_set), dtype=np.int32)
        f_buckets: Dict[str, List[int]] = defaultdict(list)
        for midx in self.allowed_mols:
            f_buckets[self.pool_formula[midx]].append(int(midx))
        self.form_to_arr = {fm: np.asarray(v, dtype=np.int32) for fm, v in f_buckets.items()}
        a_masses = self.pool_mass[self.allowed_mols]
        m_ord_local = np.argsort(a_masses, kind="mergesort")
        self.mass_order = self.allowed_mols[m_ord_local].astype(np.int32)
        self.mass_sorted = a_masses[m_ord_local].astype(np.float32)

        self.anchors: List[Tuple[int, int, np.ndarray]] = []
        weights = []
        for (midx, mode), s_list in anchor_map.items():
            s_arr = np.asarray(s_list, dtype=np.int32)
            self.anchors.append((midx, mode, s_arr))
            w = 1.0
            if np.any(self.sp_tims[s_arr] == 1):
                w *= 2.2
            if np.any(self.sp_np[s_arr] == 1):
                w *= 1.6
            if mode == -1:
                w *= 1.85
            if float(self.pool_mass[midx]) >= 380.0:
                w *= 1.4
            n_iso = len(self.form_to_arr.get(self.pool_formula[midx], ()))
            if n_iso >= 4:
                w *= 1.6
            elif n_iso < 2:
                w *= 0.50
            if np.all(self.sp_src[s_arr] == 1):
                w *= 0.70
            weights.append(w)

        w_arr = np.asarray(weights, dtype=np.float64)
        self.anchor_probs = w_arr / w_arr.sum()
        self.anchor_cdf = np.cumsum(self.anchor_probs)
        self.anchor_cdf[-1] = 1.0
        self.epoch_shared = mp.Value("i", 1)

    def set_epoch(self, ep: int) -> None:
        self.epoch_shared.value = int(ep)

    def _get_graph(self, midx: int) -> Optional[dict]:
        g = self._gcache.get(midx)
        if g is not None:
            self._gcache.move_to_end(midx)
            return g
        g = smiles_to_regio_graph(self.pool_smiles[midx])
        self._gcache[midx] = g
        if len(self._gcache) > self.lru_max:
            self._gcache.popitem(last=False)
        return g

    def _mine_decoys(self, midx: int, n_need: int, ep_cur: int, rng: np.random.Generator) -> List[int]:
        """Same-distribution decoy mining with Easy->Hard regioisomer curriculum."""
        fm = self.pool_formula[midx]
        same_f = self.form_to_arr.get(fm, np.zeros(0, dtype=np.int32))
        same_f = same_f[same_f != midx]
        picked: List[int] = []
        picked_set = {midx}

        # Curriculum fraction of same-formula hard regioisomers: Ep1-2: 35%, Ep3: 60%, Ep4+: 80%
        if ep_cur <= 2:
            sf_frac = 0.35
        elif ep_cur == 3:
            sf_frac = 0.60
        else:
            sf_frac = 0.80
        n_sf_target = min(len(same_f), max(1, int(round(n_need * sf_frac)))) if len(same_f) > 0 else 0

        if n_sf_target > 0:
            if len(same_f) <= n_sf_target:
                for c in same_f:
                    ci = int(c)
                    if ci not in picked_set:
                        picked.append(ci)
                        picked_set.add(ci)
            else:
                sub = rng.choice(same_f, size=96, replace=False) if len(same_f) > 96 else same_f
                a_fp = np.array(self.fp256[midx], dtype=np.uint64)
                c_fps = np.array(self.fp256[sub], dtype=np.uint64)
                tans = _tanimoto_u64(a_fp, c_fps)
                order = np.argsort(-tans)
                n_hard = min(max(1, (2 * n_sf_target) // 3), len(order))
                hard_pool = order[: min(max(n_hard * 2, 12), len(order))]
                for oi in rng.choice(hard_pool, size=min(n_hard, len(hard_pool)), replace=False):
                    ci = int(sub[oi])
                    if ci not in picked_set:
                        picked.append(ci)
                        picked_set.add(ci)
                rem = [int(sub[oi]) for oi in order if int(sub[oi]) not in picked_set]
                if rem and len(picked) < n_sf_target:
                    take = min(n_sf_target - len(picked), len(rem))
                    for ci in rng.choice(rem, size=take, replace=False):
                        picked.append(int(ci))
                        picked_set.add(int(ci))

        # Near-mass cross-formula decoys (same-mass +/-15ppm first; wider in Ep 1-2 for smooth curriculum!)
        mass = float(self.pool_mass[midx])
        tols = (max(0.01, mass * 25e-6), 0.25, 2.5, 20.0) if ep_cur <= 2 else (max(0.005, mass * 15e-6), 0.05, 0.5, 5.0)
        for tol_da in tols:
            if len(picked) >= n_need:
                break
            lo = int(np.searchsorted(self.mass_sorted, mass - tol_da, side="left"))
            hi = int(np.searchsorted(self.mass_sorted, mass + tol_da, side="right"))
            if hi <= lo:
                continue
            cand_slice = self.mass_order[lo:hi]
            if len(cand_slice) > 64:
                cand_slice = rng.choice(cand_slice, size=64, replace=False)
            for ci in cand_slice:
                ci = int(ci)
                if ci not in picked_set:
                    picked.append(ci)
                    picked_set.add(ci)
                    if len(picked) >= n_need:
                        break

        while len(picked) < n_need:
            ci = int(self.allowed_mols[int(rng.integers(0, len(self.allowed_mols)))])
            if ci not in picked_set:
                picked.append(ci)
                picked_set.add(ci)
        return picked[:n_need]

    def __len__(self) -> int:
        return self.epoch_samples

    def __getitem__(self, idx: int) -> dict:
        ep_cur = int(self.epoch_shared.value)
        rng = np.random.default_rng(self.base_seed + ep_cur * 1000003 + idx * 7919)
        u = float(rng.random())
        anc_i = int(np.searchsorted(self.anchor_cdf, u, side="right"))
        if anc_i >= len(self.anchors):
            anc_i = len(self.anchors) - 1
        midx, mode, s_arr = self.anchors[anc_i]

        n_avail = len(s_arr)
        if n_avail == 1:
            chosen_s = s_arr
        else:
            k_sp = 1 if rng.random() < 0.35 else int(rng.integers(2, min(n_avail, 4) + 1))
            chosen_s = rng.choice(s_arr, size=k_sp, replace=False)

        specs = []
        for si in chosen_s:
            si = int(si)
            s0, s1 = int(self.sp_off[si]), int(self.sp_off[si + 1])
            mz = self.sp_mz[s0:s1].astype(np.float32).copy()
            it = (self.sp_it[s0:s1].astype(np.float32) / 65535.0)
            if mz.size >= 5:
                keep = (it >= 0.05) | (rng.random(mz.size) > 0.10)
                if keep.sum() >= 3:
                    mz, it = mz[keep], it[keep]
            mz = np.maximum(1.0, mz + rng.normal(0.0, 0.0012, size=mz.size).astype(np.float32))
            it = np.clip(it * rng.uniform(0.85, 1.15, size=it.size).astype(np.float32), 1e-5, 1.0)
            specs.append({
                "mz": mz,
                "it": it,
                "prec": float(self.sp_prec[si]),
                "adduct_id": int(self.sp_adduct[si]),
                "mode": int(self.sp_mode[si]),
                "ce": float(self.sp_ce[si]),
            })

        nm_est = float(self.pool_mass[midx]) + float(rng.normal(0.0, 0.0015))
        sfeat = featurize_multi_spectra(specs, nm_est=nm_est, max_peaks=96, max_specs=4)
        spec_fp = _unpack_fp256(np.array(self.fp256[midx], dtype=np.uint64))

        # Absent curriculum: 0% Ep 1-2 (pure grounding!), 8% Ep 3, 15% Ep 4+
        abs_p = 0.0 if ep_cur <= 2 else (0.08 if ep_cur == 3 else 0.15)
        is_absent = bool(rng.random() < abs_p)
        n_dec = self.k_slate if is_absent else (self.k_slate - 1)
        decs = self._mine_decoys(midx, n_dec + 4, ep_cur, rng)

        cand_mids: List[int] = []
        cand_graphs: List[dict] = []
        cand_fps: List[np.ndarray] = []
        target = -1
        if not is_absent:
            g_pos = self._get_graph(midx)
            if g_pos is not None:
                cand_mids.append(midx)
                cand_graphs.append(g_pos)
                cand_fps.append(spec_fp)
            else:
                is_absent = True

        for d_mid in decs:
            if len(cand_mids) >= self.k_slate:
                break
            g_d = self._get_graph(d_mid)
            if g_d is not None:
                cand_mids.append(d_mid)
                cand_graphs.append(g_d)
                cand_fps.append(_unpack_fp256(np.array(self.fp256[d_mid], dtype=np.uint64)))

        while len(cand_mids) < 2:
            r_mid = int(self.allowed_mols[int(rng.integers(0, len(self.allowed_mols)))])
            g_r = self._get_graph(r_mid)
            if g_r is not None:
                cand_mids.append(r_mid)
                cand_graphs.append(g_r)
                cand_fps.append(_unpack_fp256(np.array(self.fp256[r_mid], dtype=np.uint64)))

        perm = rng.permutation(len(cand_mids))
        cand_mids = [cand_mids[p] for p in perm]
        cand_graphs = [cand_graphs[p] for p in perm]
        cand_fps = [cand_fps[p] for p in perm]
        if not is_absent:
            target = int(np.where(perm == 0)[0][0])

        return {
            "sfeat": sfeat,
            "spec_fp": spec_fp,
            "cand_mids": cand_mids,
            "cand_graphs": cand_graphs,
            "cand_fps": cand_fps,
            "target": target,
            "is_absent": 1.0 if is_absent else 0.0,
        }


def collate_regio_slates(batch: List[dict]) -> dict:
    sfeats = [b["sfeat"] for b in batch]
    spec_fps = np.stack([b["spec_fp"] for b in batch], axis=0)
    B = len(batch)
    max_k = max(len(b["cand_mids"]) for b in batch)
    mid_to_uid: Dict[int, int] = {}
    uniq_graphs: List[dict] = []
    uniq_fps: List[np.ndarray] = []
    cand_idx = np.zeros((B, max_k), dtype=np.int64)
    cand_pad = np.ones((B, max_k), dtype=bool)
    targets = np.full(B, -1, dtype=np.int64)
    pos_uid = np.full(B, -1, dtype=np.int64)
    is_absent = np.zeros(B, dtype=np.float32)

    for bi, b in enumerate(batch):
        targets[bi] = b["target"]
        is_absent[bi] = b["is_absent"]
        for ci, (mid, g, fp) in enumerate(zip(b["cand_mids"], b["cand_graphs"], b["cand_fps"])):
            uid = mid_to_uid.get(mid, -1)
            if uid < 0:
                uid = len(uniq_graphs)
                mid_to_uid[mid] = uid
                uniq_graphs.append(g)
                uniq_fps.append(fp)
            cand_idx[bi, ci] = uid
            cand_pad[bi, ci] = False
        if b["target"] >= 0:
            pos_uid[bi] = cand_idx[bi, b["target"]]

    return {
        "sfeats": sfeats,
        "spec_fps": torch.from_numpy(spec_fps),
        "uniq_graphs": uniq_graphs,
        "uniq_fps": torch.from_numpy(np.stack(uniq_fps, axis=0)),
        "cand_idx": torch.from_numpy(cand_idx),
        "cand_pad": torch.from_numpy(cand_pad),
        "targets": torch.from_numpy(targets),
        "pos_uid": torch.from_numpy(pos_uid),
        "is_absent": torch.from_numpy(is_absent),
    }


# ==============================================================================
# 2. Multi-Task Loss: Listwise Tsallis + Margin + 240-Way CLIP + 256-Bit FP + Absent
# ==============================================================================
def compute_regioxl_v2_loss(
    model: AtomPeakRegioXL,
    out: Dict[str, torch.Tensor],
    z_spec: torch.Tensor,
    spec_fp_logits: torch.Tensor,
    u_z_mol: torch.Tensor,
    u_mol_fp_logits: torch.Tensor,
    spec_fps: torch.Tensor,
    uniq_fps: torch.Tensor,
    cand_pad: torch.Tensor,
    targets: torch.Tensor,
    pos_uid: torch.Tensor,
    is_absent: torch.Tensor,
    q_commit: float = 0.80,
    absent_weight: float = 0.25,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    # 1. 256-bit Morgan FP supervision on BOTH Spectral Encoder & Molecular Graphormer!
    loss_sfp = F.binary_cross_entropy_with_logits(spec_fp_logits.float(), spec_fps.float())
    loss_mfp = F.binary_cross_entropy_with_logits(u_mol_fp_logits.float(), uniq_fps.float())

    # 2. Absent-From-Slate BCE (active whenever absent_weight > 0)
    if absent_weight > 0.0:
        loss_abs = F.binary_cross_entropy_with_logits(
            out["absent_logit"].float(),
            is_absent.float(),
            pos_weight=torch.tensor(2.5, device=z_spec.device),
        )
    else:
        loss_abs = z_spec.new_tensor(0.0)

    present = (targets >= 0) & (pos_uid >= 0) & (is_absent < 0.5)
    n_pres = int(present.sum().item())
    if n_pres == 0:
        tot = 1.5 * loss_sfp + 0.25 * loss_mfp + absent_weight * loss_abs
        return tot, {"ce": 0.0, "clip": 0.0, "sfp": float(loss_sfp.item()), "mrg": 0.0, "abs": float(loss_abs.item())}

    # 3. Massive In-Batch Global CLIP InfoNCE across ALL unique molecules in batch (B*K ~ 200-350!)
    scale = model.clip_logit_scale.clamp(max=math.log(50.0)).exp()
    clip_logits = (z_spec[present].float() @ u_z_mol.float().t()) * scale
    loss_clip = F.cross_entropy(clip_logits, pos_uid[present], label_smoothing=0.02)

    # 4. Listwise Slate CE + Tsallis Commitment Weighting + Hard-Negative Margin
    score_ind = out["score_ind"].float().masked_fill(cand_pad, -1e4)[present]
    score_set = out["score_set"].float().masked_fill(cand_pad, -1e4)[present]
    t_p = targets[present]
    pad_p = cand_pad[present]

    ce_ind = F.cross_entropy(score_ind, t_p, reduction="none", label_smoothing=0.02)
    ce_set = F.cross_entropy(score_set, t_p, reduction="none", label_smoothing=0.02)

    with torch.no_grad():
        probs = torch.softmax(score_set, dim=-1)
        p_true = probs.gather(1, t_p.unsqueeze(1)).squeeze(1).clamp(1e-4, 0.9999)
        w_q = torch.pow(1.0 - p_true, max(0.0, 1.0 - q_commit)).clamp(0.35, 2.2)
        w_q = w_q / w_q.mean().clamp(min=1e-6)

    loss_ce = (w_q * (0.40 * ce_ind + 0.60 * ce_set)).mean()

    idx_ar = torch.arange(n_pres, device=score_set.device)
    pos_set = score_set[idx_ar, t_p]
    neg_mask = pad_p.clone()
    neg_mask[idx_ar, t_p] = True
    hard_neg_set = score_set.masked_fill(neg_mask, -1e4).max(dim=-1).values
    loss_mrg = (w_q * F.softplus(1.25 - (pos_set - hard_neg_set))).mean()

    total = loss_ce + 0.25 * loss_mrg + 0.85 * loss_clip + 1.50 * loss_sfp + 0.25 * loss_mfp + absent_weight * loss_abs
    return total, {
        "ce": float(loss_ce.item()),
        "clip": float(loss_clip.item()),
        "sfp": float(loss_sfp.item()),
        "mrg": float(loss_mrg.item()),
        "abs": float(loss_abs.item()),
    }


# ==============================================================================
# 3. Live Zero-Leakage 3-Panel + v148 CONT_S1 Synergy Evaluator
# ==============================================================================
def _eval_mrr_h1(items: Sequence[dict], scores_list: Sequence[np.ndarray]) -> Tuple[float, float, int]:
    mrrs, h1s = [], []
    for it, sc in zip(items, scores_list):
        gt = int(it["gt_idx"])
        if gt < 0 or gt >= len(sc):
            mrrs.append(0.0)
            h1s.append(0.0)
            continue
        sc_clean = np.where(np.isfinite(sc), sc, -1e9)
        order = np.argsort(-sc_clean, kind="stable")
        rk = int(np.where(order == gt)[0][0]) + 1
        mrrs.append(1.0 / rk if rk <= 25 else 0.0)
        h1s.append(1.0 if rk == 1 else 0.0)
    return float(np.mean(mrrs)), float(np.mean(h1s)), len(mrrs)


def _eval_v148_synergy(
    items: Sequence[dict],
    regio_scores: Sequence[np.ndarray],
    is_neg: bool = False,
    w_fw: float = 0.45,
    w_regio: float = 1.10,
) -> dict:
    def _run(use_regio: bool):
        base_mrrs, new_mrrs = [], []
        tp = fp = 0
        for it, rsc in zip(items, regio_scores):
            gt = int(it["gt_idx"])
            n = len(it["cands"])
            base_mrrs.append(1.0 / (gt + 1) if 0 <= gt < 25 else 0.0)
            s1_z = _zn(it["s1_obs"])
            if is_neg:
                arrs = [
                    (1.2, _zn(it["v10"])),
                    (1.0, _zn(it["v9"])),
                    (1.0, _zn(it["c2"])),
                    (1.1, _zn(it["gln"])),
                    (0.7, _zn(it["icen"])),
                    (0.8, _zn(it["b8"])),
                ]
            else:
                arrs = [
                    (1.3, _zn(it["v10"])),
                    (1.0, _zn(it["v9"])),
                    (1.0, _zn(it["c2"])),
                    (0.65, _zn(it["ice"])),
                ]
            if use_regio:
                arrs.append((w_regio, _zn(rsc)))

            num = np.zeros(n, dtype=np.float64)
            den = np.zeros(n, dtype=np.float64)
            for w, a in arrs:
                ok = np.isfinite(a)
                num[ok] += w * a[ok]
                den[ok] += w
            fw = _zn(np.where(den > 0, num / np.maximum(den, 1e-9), np.nan))
            best_j, best_m = -1, 0.0
            for j in range(1, n):
                if not (np.isfinite(fw[j]) and np.isfinite(fw[0])):
                    continue
                fg = fw[j] - fw[0]
                if fg < 0.70:
                    continue
                sg = max(0.0, float(s1_z[0] - s1_z[j]))
                margin = w_fw * fg - sg - 0.05
                if margin <= 0.0:
                    continue
                ok_v = pos_v = 0
                for _, a in arrs:
                    if np.isfinite(a[j]) and np.isfinite(a[0]):
                        ok_v += 1
                        if a[j] > a[0]:
                            pos_v += 1
                if ok_v >= 3 and (pos_v / ok_v) >= 0.75 and margin > best_m:
                    best_m = margin
                    best_j = j
            order = list(range(n))
            if best_j > 0:
                order = [best_j] + [x for x in order if x != best_j]
                if gt == best_j:
                    tp += 1
                elif gt == 0:
                    fp += 1
            rk = order.index(gt) + 1 if 0 <= gt < n else 999
            new_mrrs.append(1.0 / rk if rk <= 25 else 0.0)
        return float(np.mean(base_mrrs)), float(np.mean(new_mrrs)), tp, fp

    b0, m_no, tp0, fp0 = _run(False)
    _, m_yes, tp1, fp1 = _run(True)
    return {
        "base_mrr": round(b0, 4),
        "v148_no_rx": round(m_no, 4),
        "v148_plus_rx": round(m_yes, 4),
        "d_vs_v148": round(m_yes - m_no, 4),
        "d_vs_base": round(m_yes - b0, 4),
        "tp_fp_no": f"{tp0}/{fp0}",
        "tp_fp_plus": f"{tp1}/{fp1}",
    }


@torch.no_grad()
def evaluate_zero_leak_all(
    model: AtomPeakRegioXL,
    eval_bundle: dict,
    device: torch.device,
    eval_gcache: dict,
) -> dict:
    t0 = time.time()
    zl_pos = eval_bundle["ZL121_POS"]
    zl_neg = eval_bundle["ZL104_NEG"]
    expa = eval_bundle["EXPA_GNPS150"]

    sc_pos, abs_pos_pres = score_panel_regioxl(model, zl_pos, device, batch_size=16, graph_cache=eval_gcache)
    sc_neg, abs_neg_pres = score_panel_regioxl(model, zl_neg, device, batch_size=16, graph_cache=eval_gcache)
    sc_ea, _ = score_panel_regioxl(model, expa, device, batch_size=16, graph_cache=eval_gcache)

    mrr_pos, h1_pos, _ = _eval_mrr_h1(zl_pos, sc_pos)
    mrr_neg, h1_neg, _ = _eval_mrr_h1(zl_neg, sc_neg)
    mrr_ea, h1_ea, _ = _eval_mrr_h1(expa, sc_ea)

    r17_items = [it for it in zl_pos if int(it["gt_idx"]) > 0]
    r17_sc = [sc for it, sc in zip(zl_pos, sc_pos) if int(it["gt_idx"]) > 0]
    mrr_r17, h1_r17, n_r17 = _eval_mrr_h1(r17_items, r17_sc)

    abs_items, y_abs, p_abs = [], [], []
    for panel, p_pres in ((zl_pos, abs_pos_pres), (zl_neg, abs_neg_pres)):
        for it, pp in zip(panel, p_pres):
            gt = int(it["gt_idx"])
            if gt >= 0 and len(it["cands"]) >= 4:
                y_abs.append(0)
                p_abs.append(float(pp))
                it_rm = dict(it)
                it_rm["cands"] = [s for ci, s in enumerate(it["cands"]) if ci != gt]
                abs_items.append(it_rm)
    if abs_items:
        _, p_rm = score_panel_regioxl(model, abs_items, device, batch_size=16, graph_cache=eval_gcache)
        y_abs.extend([1] * len(p_rm))
        p_abs.extend([float(x) for x in p_rm])
        abs_auroc = _auroc(np.asarray(y_abs), np.asarray(p_abs))
    else:
        abs_auroc = 0.5

    syn_pos = _eval_v148_synergy(zl_pos, sc_pos, is_neg=False, w_fw=0.45, w_regio=1.10)
    syn_neg = _eval_v148_synergy(zl_neg, sc_neg, is_neg=True, w_fw=0.65, w_regio=1.10)
    syn_ea = _eval_v148_synergy(expa, sc_ea, is_neg=False, w_fw=0.45, w_regio=1.10)

    sel = (
        0.30 * mrr_pos
        + 0.25 * mrr_neg
        + 0.20 * mrr_ea
        + 0.15 * mrr_r17
        + 0.10 * abs_auroc
        + 0.50 * (syn_pos["d_vs_v148"] + syn_neg["d_vs_v148"] + syn_ea["d_vs_v148"])
    )
    return {
        "sel_score": round(float(sel), 5),
        "ZL121_POS": {"mrr": round(mrr_pos, 4), "h1": round(h1_pos, 4)},
        "ZL121_R17": {"mrr": round(mrr_r17, 4), "h1": round(h1_r17, 4), "n": n_r17},
        "ZL104_NEG": {"mrr": round(mrr_neg, 4), "h1": round(h1_neg, 4)},
        "EXPA_GNPS150": {"mrr": round(mrr_ea, 4), "h1": round(h1_ea, 4)},
        "absent_auroc": round(float(abs_auroc), 4),
        "syn_pos": syn_pos,
        "syn_neg": syn_neg,
        "syn_ea": syn_ea,
        "eval_sec": round(time.time() - t0, 1),
    }


def _update_ema(ema_model: nn.Module, model: nn.Module, decay: float = 0.996) -> None:
    with torch.no_grad():
        for ep, mp in zip(ema_model.parameters(), model.parameters()):
            ep.data.mul_(decay).add_(mp.data, alpha=1.0 - decay)
        for eb, mb in zip(ema_model.buffers(), model.buffers()):
            eb.data.copy_(mb.data)


def _save_clean_ckpt(model: AtomPeakRegioXL, path: Path, meta: dict) -> None:
    sd = {}
    fp32_buf_keys = {name for name, _ in model.named_buffers()}
    for k, v in model.state_dict().items():
        t = v.detach().cpu()
        if k in fp32_buf_keys or not t.is_floating_point():
            sd[k] = t.float() if t.is_floating_point() else t
        else:
            sd[k] = t.half()
    torch.save({"cfg": model.cfg, "state_dict": sd, "meta": meta}, str(path))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)
    ap.add_argument("--stage", type=str, choices=["cv", "full"], default="cv")
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--epoch_samples", type=int, default=42000)
    ap.add_argument("--batch_size", type=int, default=24)
    ap.add_argument("--k_slate", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--wd", type=float, default=2e-2)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--eval_every", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--resume", type=str, default="")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.epochs = 1
        args.epoch_samples = 64
        args.batch_size = 8
        args.k_slate = 6
        args.workers = 0
        args.eval_every = 1

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    use_bf16 = bool(device.type == "cuda" and torch.cuda.is_bf16_supported())
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)
    amp_enabled = device.type == "cuda"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    log(
        f"AtomPeak-RegioXL v2 START | stage={args.stage} device={device} amp={amp_dtype if amp_enabled else 'fp32'} "
        f"epochs={args.epochs} samples/ep={args.epoch_samples} B={args.batch_size} K={args.k_slate} seed={args.seed}"
    )

    ev_gz = data_dir / "eval_regioxl_zero_leak.pkl.gz"
    ev_raw = data_dir / "eval_regioxl_zero_leak.pkl"
    if ev_gz.is_file():
        with gzip.open(ev_gz, "rb") as f:
            eval_bundle = pickle.load(f)
    elif ev_raw.is_file():
        with open(ev_raw, "rb") as f:
            eval_bundle = pickle.load(f)
    else:
        raise FileNotFoundError(f"Missing eval_regioxl_zero_leak.pkl(.gz) in {data_dir}")
    if args.smoke:
        eval_bundle = {k: v[:12] for k, v in eval_bundle.items()}

    ds = RegioSlateDataset(
        data_dir=data_dir,
        stage=args.stage,
        epoch_samples=args.epoch_samples,
        k_slate=args.k_slate,
        seed=args.seed,
    )
    log(
        f"Loaded RegioSlateDataset v2 (SAME-DIST): {len(ds.anchors):,} anchors, "
        f"{len(ds.allowed_mols):,} allowed train+ext mols (ZERO COCONUT decoy shortcut!)"
    )

    model = AtomPeakRegioXL(d=256, heads=8, spec_layers=4, graph_layers=5, bicross_layers=2, set_layers=3, drop=0.10).to(device)
    if args.resume and Path(args.resume).is_file():
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state_dict"].items()}, strict=True)
        log(f"Resumed weights from {args.resume}")
    n_params = sum(p.numel() for p in model.parameters())
    log(f"AtomPeak-RegioXL v2 params: {n_params/1e6:.2f}M")

    ema_model = copy.deepcopy(model).to(device).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    decay_p, nodecay_p = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in n or "bias" in n or "emb" in n or "scale" in n:
            nodecay_p.append(p)
        else:
            decay_p.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": args.wd}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.95),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_enabled and amp_dtype == torch.float16))

    steps_per_ep = max(1, math.ceil(args.epoch_samples / args.batch_size))
    total_steps = args.epochs * steps_per_ep
    warmup_steps = max(10, int(0.05 * total_steps))

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    eval_gcache: dict = {}
    history = []
    best_sel = -1e9
    gstep = 0

    dl = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=collate_regio_slates,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.workers > 0),
        prefetch_factor=(4 if args.workers > 0 else None),
        drop_last=True if not args.smoke else False,
    )

    for ep in range(1, args.epochs + 1):
        t_ep = time.time()
        ds.set_epoch(ep)
        frac_ep = (ep - 1) / max(args.epochs - 1, 1)
        q_cur = 0.92 - 0.32 * frac_ep
        abs_w = 0.0 if ep <= 2 else (0.15 if ep == 3 else 0.25)

        model.train()
        sums = {"loss": 0.0, "ce": 0.0, "clip": 0.0, "sfp": 0.0, "mrg": 0.0, "abs": 0.0}
        n_b = 0
        for step_i, batch in enumerate(dl, 1):
            lr_now = args.lr * _lr_mult(gstep)
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            sb = collate_multi_spectra(batch["sfeats"], device)
            gb = collate_regio_graphs(batch["uniq_graphs"], device)
            c_idx = batch["cand_idx"].to(device, non_blocking=False)
            c_pad = batch["cand_pad"].to(device, non_blocking=False)
            targs = batch["targets"].to(device, non_blocking=False)
            p_uid = batch["pos_uid"].to(device, non_blocking=False)
            is_abs = batch["is_absent"].to(device, non_blocking=False)
            s_fps = batch["spec_fps"].to(device, non_blocking=False)
            u_fps = batch["uniq_fps"].to(device, non_blocking=False)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                s_tok, s_pad, z_spec, s_fp_log = model.encode_spectra(sb)
                u_a_tok, u_a_pad, u_z_mol, u_fp_log = model.encode_graphs(gb, chunk_size=256)
                out = model.score_slates(
                    s_tok, s_pad, z_spec, sb,
                    u_a_tok, u_a_pad, u_z_mol, gb,
                    c_idx, c_pad,
                )
                loss, parts = compute_regioxl_v2_loss(
                    model, out, z_spec, s_fp_log, u_z_mol, u_fp_log,
                    s_fps, u_fps, c_pad, targs, p_uid, is_abs,
                    q_commit=q_cur, absent_weight=abs_w,
                )

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
                opt.step()

            _update_ema(ema_model, model, decay=0.996 if gstep > 200 else 0.98)
            sums["loss"] += float(loss.item())
            for kk in ("ce", "clip", "sfp", "mrg", "abs"):
                sums[kk] += parts[kk]
            n_b += 1
            gstep += 1

            if step_i % 200 == 0 or step_i == len(dl):
                log(
                    f"  Ep {ep:02d}/{args.epochs} [{step_i:4d}/{len(dl)}] lr={lr_now:.2e} q={q_cur:.2f} "
                    f"loss={sums['loss']/n_b:.4f} (ce={sums['ce']/n_b:.4f} clip={sums['clip']/n_b:.4f} "
                    f"sfp={sums['sfp']/n_b:.4f} mrg={sums['mrg']/n_b:.4f} abs={sums['abs']/n_b:.4f}) "
                    f"dt={time.time()-t_ep:.1f}s"
                )

        rec = {
            "epoch": ep,
            "stage": args.stage,
            "q_commit": round(q_cur, 3),
            "train_loss": round(sums["loss"] / max(n_b, 1), 4),
            "train_ce": round(sums["ce"] / max(n_b, 1), 4),
            "train_clip": round(sums["clip"] / max(n_b, 1), 4),
            "train_sfp": round(sums["sfp"] / max(n_b, 1), 4),
            "ep_sec": round(time.time() - t_ep, 1),
        }

        if ep % args.eval_every == 0 or ep == args.epochs:
            ev_raw = evaluate_zero_leak_all(model, eval_bundle, device, eval_gcache)
            ev_ema = evaluate_zero_leak_all(ema_model, eval_bundle, device, eval_gcache)
            use_ema = ev_ema["sel_score"] >= ev_raw["sel_score"]
            ev_best = ev_ema if use_ema else ev_raw
            rec["eval_raw"] = ev_raw
            rec["eval_ema"] = ev_ema
            rec["best_kind"] = "ema" if use_ema else "raw"

            log(
                f"=== EVAL Ep {ep:02d} ({rec['best_kind']}) sel={ev_best['sel_score']:.5f} | "
                f"ZL121_POS={ev_best['ZL121_POS']['mrr']:.4f} (H1={ev_best['ZL121_POS']['h1']:.3f}) | "
                f"R17={ev_best['ZL121_R17']['mrr']:.4f} (H1={ev_best['ZL121_R17']['h1']:.3f}) | "
                f"ZL104_NEG={ev_best['ZL104_NEG']['mrr']:.4f} (H1={ev_best['ZL104_NEG']['h1']:.3f}) | "
                f"EXPA={ev_best['EXPA_GNPS150']['mrr']:.4f} (H1={ev_best['EXPA_GNPS150']['h1']:.3f}) | "
                f"ABS_AUC={ev_best['absent_auroc']:.4f} ==="
            )
            log(
                f"    v148 SYNERGY | POS: {ev_best['syn_pos']} | NEG: {ev_best['syn_neg']} | EA: {ev_best['syn_ea']}"
            )

            if ev_best["sel_score"] > best_sel or args.stage == "full":
                if ev_best["sel_score"] > best_sel:
                    best_sel = ev_best["sel_score"]
                    _save_clean_ckpt(
                        ema_model if use_ema else model,
                        out_dir / f"atompeak_regioxl_v2_{args.stage}_best_fp16.pt",
                        meta={"epoch": ep, "stage": args.stage, "seed": args.seed, "best_kind": rec["best_kind"], "eval": ev_best},
                    )
                    log(f"  *** NEW BEST SAVED: sel={best_sel:.5f} ({rec['best_kind']}) ***")

        _save_clean_ckpt(
            ema_model,
            out_dir / f"atompeak_regioxl_v2_{args.stage}_last_ema_fp16.pt",
            meta={"epoch": ep, "stage": args.stage, "seed": args.seed},
        )
        history.append(rec)
        (out_dir / f"history_{args.stage}.json").write_text(json.dumps(history, indent=2) + "\n")

    log(f"TRAINING COMPLETE! Best sel={best_sel:.5f} | Saved in {out_dir}")


if __name__ == "__main__":
    main()
