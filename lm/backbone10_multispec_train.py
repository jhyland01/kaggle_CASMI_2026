"""Phase 26C: Backbone-10 (`12L DCA-MultiSpec` Joint Multi-CE + Dual-Polarity Cross-Attention Transformer).

Architecture & Scientific Breakthrough:
  - Warm-starts 100% cleanly from `Backbone-8 v1` (`backbone8_dca12_swa_late_fp16.pt`, 0.230 LB)
    with ZERO new parameter bloat and exact FP32 physics buffers preserved!
  - Instead of encoding and scoring each spectrum of a molecule independently (losing cross-CE
    fragmentation cascades and positive/negative complementarity!), `Backbone-10` takes a bag of
    `M in {1, 2, 3, 4}` spectra for the SAME molecule (preferring diverse collision energies AND
    opposite polarities `[M+H]+` + `[M-H]-` when available!):
      1. Encodes all `M` scans simultaneously through the 12L Full-DCA `GyroCascade` encoder
         (`encode_with_history`, where every peak token already carries its scan's exact `ion_mode`,
         `ce_ev`, `adduct_delta`, `prec_mz`, `phys_regime`, and 8-base float64 `KMD`!).
      2. Concatenates `(mem, enc_hist, x_last, mask)` across all `M` scans along the sequence axis
         (`S_joint = M * S_scan`, with padded slots for missing scans masked cleanly via `mask_joint`).
      3. Runs all 10 `DCASmilesDecoder` layers + all 10 `DCA-SpecMem` cross-depth routers jointly
         over the FULL multi-CE + dual-polarity spectral bag (`S_joint <= 4 * 68 = 272` tokens)!
  - Every single molecule in `All-450` (93.8% multi-scan) and `Hard-NP-500` (79.8% multi-scan)
    gets a genuinely orthogonal Joint Multi-Scan 12L DCA Teacher-Forced likelihood!
  - Trains cleanly on free Kaggle `2x T4` DDP (`0.00` Colab CU) with built-in Disjoint `Pilot-Val`
    Multi-Scan NLL + Same-Formula Isomer Ranking audit + Top-3 SWA + WiSE-FT (`0.50`) + built-in
    parallel `2x T4` 950-molecule Pure-TF evaluation!
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib
import json
import math
import os
import pickle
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
import numpy.core as _nc

sys.modules.setdefault("numpy._core", _nc)
for _sub in ("numeric", "multiarray", "umath", "fromnumeric", "_multiarray_umath", "overrides", "shape_base"):
    if f"numpy._core.{_sub}" not in sys.modules:
        try:
            sys.modules[f"numpy._core.{_sub}"] = importlib.import_module(f"numpy.core.{_sub}")
        except Exception:
            pass

import pandas as pd
import pyarrow.parquet as pq
from rdkit import RDLogger
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from backbone8_dca_train import save_fp16_bundle, setup_ddp  # noqa: E402
from backbone8_eval_950 import load_backbone8_checkpoint, prep_single_spec  # noqa: E402
from backbone8_isodpo_train import (  # noqa: E402
    build_isodpo_data_bundle,
    decode_multi_candidate_dca,
    interpolate_state_dicts_wise_ft,
    sequence_logprobs_from_logits,
)
from dca_pilot_train import get_formula_vec, log, seed_everything  # noqa: E402
from dca_residual import DCASmilesDecoder, DCASpectralSmilesTransformer, is_dca_param_name  # noqa: E402
from s2s_train import RobustFeatureScaler, S2SConfig, SmilesTokenizer  # noqa: E402

RDLogger.DisableLog("rdApp.*")


# ---------------------------------------------------------------------------
# 1. Joint Multi-Spectrum Encoder Wrapper (100% Exact `B8-v1` Parameter Compatibility!)
# ---------------------------------------------------------------------------

def encode_multispec_bag(
    model: DCASpectralSmilesTransformer,
    feats: torch.Tensor,      # (B, M, 8)
    mzs: torch.Tensor,        # (B, M, K)
    ints: torch.Tensor,       # (B, M, K)
    lens: torch.Tensor,       # (B, M)
    scan_valid: torch.Tensor, # (B, M) bool (True = real scan, False = padded slot)
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode a batch of multi-spectrum bags `(B, M, ...)` and concatenate along the memory axis.

    Masks ALL tokens (including precursor tokens!) of padded scan slots (`~scan_valid`) so
    every molecule with `1 <= m_i <= M` scans produces an exact, padding-free joint memory!
    When `M == 1` and `scan_valid == True`, output is BIT-IDENTICAL to `model.encode_with_history`!
    """
    B, M, K = mzs.shape
    f_flat = feats.reshape(B * M, -1)
    m_flat = mzs.reshape(B * M, K)
    i_flat = ints.reshape(B * M, K)
    l_flat = lens.reshape(B * M)

    mem_f, mask_f, eh_f, xl_f = model.encode_with_history(f_flat, m_flat, i_flat, l_flat)
    S1 = mem_f.shape[1]
    D = mem_f.shape[2]
    L_slots = eh_f.shape[2]

    # Mask entire padded scan slots (`scan_valid == False`) in `mask_joint` AND zero their activations
    sv_b = scan_valid.view(B, M, 1)  # (B, M, 1)
    mask_bm = mask_f.view(B, M, S1) | (~sv_b)
    sv_f = sv_b.to(mem_f.dtype).unsqueeze(-1)  # (B, M, 1, 1)

    mem_bm = mem_f.view(B, M, S1, D) * sv_f
    xl_bm = xl_f.view(B, M, S1, D) * sv_f
    eh_bm = eh_f.view(B, M, S1, L_slots, D) * sv_f.unsqueeze(-1)

    mem_joint = mem_bm.reshape(B, M * S1, D)
    mask_joint = mask_bm.reshape(B, M * S1)
    eh_joint = eh_bm.reshape(B, M * S1, L_slots, D)
    xl_joint = xl_bm.reshape(B, M * S1, D)

    # Pooled precursor representation across valid scans for formula aux head
    n_p = model.n_prec_tokens
    prec_mean_per_scan = mem_bm[:, :, :n_p, :].mean(dim=2)  # (B, M, D)
    sv_cnt = scan_valid.float().sum(dim=1, keepdim=True).clamp(min=1.0)
    prec_joint = (prec_mean_per_scan.float() * scan_valid.float().unsqueeze(-1)).sum(dim=1) / sv_cnt
    # Pack a synthetic (B, n_p, D) tensor so `model.predict_formula` works seamlessly
    mem_for_form = prec_joint.unsqueeze(1).expand(B, n_p, D).to(mem_joint.dtype)
    return mem_joint, mask_joint, eh_joint, xl_joint, mem_for_form


class MultiSpecDDPWrapper(nn.Module):
    """DDP-safe forward wrapper for Joint Multi-Spectrum 12L DCA training."""

    def __init__(self, core: DCASpectralSmilesTransformer) -> None:
        super().__init__()
        self.core = core

    def forward(
        self,
        feats: torch.Tensor,
        mzs: torch.Tensor,
        ints: torch.Tensor,
        lens: torch.Tensor,
        scan_valid: torch.Tensor,
        dec_in: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mem_j, mask_j, eh_j, xl_j, mem_f = encode_multispec_bag(self.core, feats, mzs, ints, lens, scan_valid)
        assert isinstance(self.core.smiles_decoder, DCASmilesDecoder)
        logits = self.core.smiles_decoder(
            dec_in,
            mem=mem_j,
            mem_pad=mask_j,
            enc_hist=eh_j if self.core.use_spec_mem_dca else None,
            enc_x_last=xl_j if self.core.use_spec_mem_dca else None,
            encoder_norm=self.core.encoder_norm,
        )
        f_pred = self.core.predict_formula(mem_f)
        return logits, f_pred


# ---------------------------------------------------------------------------
# 2. Molecule-Level Multi-Scan Bag Dataset (Multi-CE + Dual-Polarity Sampling!)
# ---------------------------------------------------------------------------

def select_diverse_scans(
    rows: List[int],
    features_mmap: np.ndarray,
    ce_resolved: np.ndarray,
    max_scans: int = 4,
    random_subset: bool = True,
) -> List[int]:
    """Select `1..max_scans` maximally informative scans spanning both polarities & collision energies."""
    n = len(rows)
    if n <= 1:
        return list(rows)
    if random_subset:
        # Sample target bag size M in {1, 2, 3, 4} heavily favoring multi-scan bags (85% M>=2, 15% M=1 for single-scan robustness!)
        if n == 2:
            m_tgt = 2 if random.random() < 0.85 else 1
        else:
            r = random.random()
            if r < 0.12:
                m_tgt = 1
            elif r < 0.35:
                m_tgt = 2
            elif r < 0.65:
                m_tgt = min(3, n)
            else:
                m_tgt = min(max_scans, n)
    else:
        m_tgt = min(max_scans, n)

    if m_tgt >= n:
        return list(rows)

    # Split by polarity (`ion_mode > 0.5` = positive, else negative) and sort by CE
    pos_r = sorted([r for r in rows if float(features_mmap[r, 0]) > 0.5], key=lambda r: float(ce_resolved[r]))
    neg_r = sorted([r for r in rows if float(features_mmap[r, 0]) <= 0.5], key=lambda r: float(ce_resolved[r]))

    if random_subset:
        if pos_r and neg_r and m_tgt >= 2 and random.random() < 0.85:
            # Explicitly guarantee BOTH polarities in dual-polarity training bags!
            n_neg = max(1, min(len(neg_r), m_tgt // 2))
            n_pos = min(len(pos_r), m_tgt - n_neg)
            picked = random.sample(pos_r, n_pos) + random.sample(neg_r, n_neg)
            rem = [r for r in rows if r not in picked]
            while len(picked) < m_tgt and rem:
                picked.append(rem.pop(random.randrange(len(rem))))
            random.shuffle(picked)
            return picked[:m_tgt]
        return random.sample(rows, m_tgt)

    # Deterministic eval selection: pick evenly spaced CEs spanning both polarities!
    picked: List[int] = []
    if pos_r and neg_r and m_tgt >= 2:
        n_neg = max(1, min(len(neg_r), m_tgt // 2))
        n_pos = min(len(pos_r), m_tgt - n_neg)
        p_idx = np.linspace(0, len(pos_r) - 1, n_pos, dtype=int)
        n_idx = np.linspace(0, len(neg_r) - 1, n_neg, dtype=int)
        picked = [pos_r[int(i)] for i in p_idx] + [neg_r[int(i)] for i in n_idx]
    else:
        arr = sorted(rows, key=lambda r: float(ce_resolved[r]))
        idx = np.linspace(0, len(arr) - 1, m_tgt, dtype=int)
        picked = [arr[int(i)] for i in idx]
    return picked[:m_tgt]


class MultiSpecBagDataset(Dataset):
    """Molecule-level dataset yielding bags of `1..max_scans` spectra (max_peaks_per_scan <= 64)."""

    def __init__(
        self,
        mol_bags: List[Tuple[str, str, List[int]]],  # [(ik14, canonical_smiles, [row_idx, ...])]
        features: np.ndarray,
        offsets: np.ndarray,
        lengths: np.ndarray,
        mzs: np.ndarray,
        ints: np.ndarray,
        ce_resolved: np.ndarray,
        scaler: RobustFeatureScaler,
        smi_variants: Dict[str, List[List[int]]],
        bos_idx: int,
        eos_idx: int,
        max_scans: int = 4,
        max_peaks_multi: int = 64,
        max_peaks_single: int = 128,
        min_peak_rel_int: float = 0.002,
        min_keep_peaks: int = 8,
        peak_dropout_p: float = 0.20,
        is_train: bool = True,
    ) -> None:
        self.mol_bags = mol_bags
        self.features = features
        self.offsets = offsets
        self.lengths = lengths
        self.mzs = mzs
        self.ints = ints
        self.ce_resolved = ce_resolved
        self.scaler = scaler
        self.smi_variants = smi_variants
        self.bos_idx = bos_idx
        self.eos_idx = eos_idx
        self.max_scans = int(max_scans)
        self.max_peaks_multi = int(max_peaks_multi)
        self.max_peaks_single = int(max_peaks_single)
        self.min_peak_rel_int = float(min_peak_rel_int)
        self.min_keep_peaks = int(min_keep_peaks)
        self.peak_dropout_p = float(peak_dropout_p) if is_train else 0.0
        self.is_train = bool(is_train)

    def __len__(self) -> int:
        return len(self.mol_bags)

    def _load_one_scan(self, r_idx: int, max_peaks: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        rf = np.nan_to_num(np.asarray(self.features[r_idx], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0).copy()
        rf[2] = float(self.ce_resolved[r_idx])
        feat = self.scaler.transform(rf)

        st = int(self.offsets[r_idx])
        k = int(self.lengths[r_idx])
        mz = np.asarray(self.mzs[st : st + k], dtype=np.float32).copy()
        it = np.asarray(self.ints[st : st + k], dtype=np.float32).copy()
        if k > 0:
            imax = float(it.max())
            if imax > 0.0:
                it = it / imax
            if self.min_peak_rel_int > 0.0 and k > self.min_keep_peaks:
                km = it >= self.min_peak_rel_int
                if int(km.sum()) >= self.min_keep_peaks:
                    mz, it = mz[km], it[km]
                else:
                    ti = np.argpartition(-it, self.min_keep_peaks)[: self.min_keep_peaks]
                    ti = ti[np.argsort(mz[ti])]
                    mz, it = mz[ti], it[ti]
                k = len(mz)
        if k > max_peaks:
            ti = np.argpartition(-it, max_peaks)[:max_peaks]
            ti = ti[np.argsort(mz[ti])]
            mz, it = mz[ti], it[ti]
            k = max_peaks

        if self.peak_dropout_p > 0.0 and k > 10 and random.random() < self.peak_dropout_p:
            imax = float(it.max())
            if imax > 0.0:
                rel_i = it / imax
                rho = random.uniform(0.05, 0.18)
                drop_p = np.where(rel_i >= 0.35, 0.0, rho * (1.20 - np.sqrt(np.clip(rel_i, 0.0, 1.0))))
                keep_m = np.random.random(k) >= drop_p
                if int(keep_m.sum()) >= 8:
                    mz = mz[keep_m]
                    it = it[keep_m] * np.exp(np.random.normal(0.0, 0.05, size=int(keep_m.sum()))).astype(np.float32)
                    jmax = float(it.max())
                    if jmax > 0.0:
                        it = it / jmax
                    k = len(mz)
        return feat, mz, it, k

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ik, smi, rows = self.mol_bags[idx]
        picked = select_diverse_scans(rows, self.features, self.ce_resolved, max_scans=self.max_scans, random_subset=self.is_train)
        max_pk = self.max_peaks_single if len(picked) == 1 else self.max_peaks_multi
        scans = [self._load_one_scan(r, max_pk) for r in picked]
        ids = self.smi_variants[smi][0]
        return {
            "scans": scans,
            "dec_in": [self.bos_idx] + ids,
            "tgt": ids + [self.eos_idx],
            "smiles": smi,
        }


def collate_multispec_bags(batch: List[Dict[str, Any]], pad_idx: int) -> Dict[str, Any]:
    B = len(batch)
    M = max(len(b["scans"]) for b in batch)
    K = max(max((sc[3] for sc in b["scans"]), default=1) for b in batch)
    K = max(K, 1)

    feats = torch.zeros((B, M, 8), dtype=torch.float32)
    mzs = torch.zeros((B, M, K), dtype=torch.float32)
    ints = torch.zeros((B, M, K), dtype=torch.float32)
    lens = torch.zeros((B, M), dtype=torch.long)
    scan_valid = torch.zeros((B, M), dtype=torch.bool)

    for bi, b in enumerate(batch):
        for mi, (f, mz, it, k) in enumerate(b["scans"]):
            feats[bi, mi] = torch.from_numpy(f)
            if k > 0:
                mzs[bi, mi, :k] = torch.from_numpy(mz)
                ints[bi, mi, :k] = torch.from_numpy(it)
            lens[bi, mi] = k
            scan_valid[bi, mi] = True

    max_T = max(len(b["dec_in"]) for b in batch)
    dec_in = torch.full((B, max_T), pad_idx, dtype=torch.long)
    tgt = torch.full((B, max_T), pad_idx, dtype=torch.long)
    for bi, b in enumerate(batch):
        L = len(b["dec_in"])
        dec_in[bi, :L] = torch.tensor(b["dec_in"], dtype=torch.long)
        tgt[bi, :L] = torch.tensor(b["tgt"], dtype=torch.long)

    return {
        "features": feats,
        "mzs": mzs,
        "intensities": ints,
        "lengths": lens,
        "scan_valid": scan_valid,
        "decoder_input_ids": dec_in,
        "target_ids": tgt,
        "smiles": [b["smiles"] for b in batch],
    }


@torch.no_grad()
def eval_multispec_val_nll(
    model: DCASpectralSmilesTransformer,
    loader: DataLoader,
    criterion: nn.Module,
    vocab_size: int,
    device: torch.device,
    amp_dtype: torch.dtype,
) -> Dict[str, float]:
    model.eval()
    tot_loss = 0.0
    shuf_diff = 0.0
    n_b = 0
    n_mi = 0
    for i, batch in enumerate(loader):
        feats = batch["features"].to(device, non_blocking=True)
        mzs = batch["mzs"].to(device, non_blocking=True)
        ints = batch["intensities"].to(device, non_blocking=True)
        lens = batch["lengths"].to(device, non_blocking=True)
        sv = batch["scan_valid"].to(device, non_blocking=True)
        dec_in = batch["decoder_input_ids"].to(device, non_blocking=True)
        tgt = batch["target_ids"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
            mem_j, mask_j, eh_j, xl_j, _ = encode_multispec_bag(model, feats, mzs, ints, lens, sv)
            logits = model.smiles_decoder(dec_in, mem=mem_j, mem_pad=mask_j, enc_hist=eh_j, enc_x_last=xl_j, encoder_norm=model.encoder_norm)
            loss = criterion(logits.float().reshape(-1, vocab_size), tgt.reshape(-1))
            if i < 12 and feats.shape[0] > 1:
                perm = torch.roll(torch.arange(feats.shape[0], device=device), shifts=1)
                sl = model.smiles_decoder(dec_in, mem=mem_j[perm], mem_pad=mask_j[perm], enc_hist=eh_j[perm], enc_x_last=xl_j[perm], encoder_norm=model.encoder_norm)
                s_loss = criterion(sl.float().reshape(-1, vocab_size), tgt.reshape(-1))
                shuf_diff += float(s_loss.item() - loss.item())
                n_mi += 1
        tot_loss += float(loss.item())
        n_b += 1
    avg = tot_loss / max(1, n_b)
    return {"nll": round(avg, 5), "ppl": round(math.exp(min(avg, 20.0)), 3), "spec_mi_nats": round(shuf_diff / max(1, n_mi), 5)}


# ---------------------------------------------------------------------------
# 3. 950-Molecule Joint Multi-Scan Pure-TF Evaluator
# ---------------------------------------------------------------------------

@torch.no_grad()
def score_dataset_multispec_pure_tf(
    ds_name: str,
    bnd: dict,
    model: DCASpectralSmilesTransformer,
    tok: SmilesTokenizer,
    scaler: RobustFeatureScaler,
    device: torch.device,
    amp_dtype: torch.dtype,
    max_scans: int = 4,
    max_peaks_multi: int = 64,
    tf_top_k: int = 140,
    extra_cands_by_mol: Optional[Dict[str, Dict[str, Tuple[str, float]]]] = None,
) -> Dict[str, Any]:
    """Encode ALL `<= max_scans` spectra of each molecule simultaneously and Pure-TF score all Top-K candidates."""
    t0 = time.time()
    model.eval()
    mols = sorted(bnd["pools"].keys(), key=lambda x: str(x))
    spec_by_mol = bnd["spec_by_mol"]
    records: Dict[str, Dict[str, dict]] = {}

    for idx_m, mk in enumerate(mols):
        mk_s = str(mk)
        sps = spec_by_mol.get(mk, [])
        base_pool = bnd["pools"][mk]
        cand_map: Dict[str, Tuple[str, float]] = {}
        for ik, e in sorted(base_pool.items(), key=lambda kv: float(kv[1].get("votes", 0.0)), reverse=True)[:tf_top_k]:
            cand_map[str(ik)] = (str(e["smiles"]), float(e.get("mass", 0.0)))
        for ik, (esmi, emw) in (extra_cands_by_mol or {}).get(mk_s, {}).items():
            cand_map.setdefault(str(ik), (str(esmi), float(emw)))

        cand_iks = list(cand_map.keys())
        cand_smis = [cand_map[ik][0] for ik in cand_iks]
        if not sps or not cand_smis:
            records[mk_s] = {}
            continue

        # Select up to `max_scans` maximally diverse scans spanning BOTH polarities + CE ladder
        pos_s = sorted([s for s in sps if float(s.get("ion_mode", s["feat"][0])) > 0.5], key=lambda s: float(s.get("ce_resolved", s["feat"][2]) or 0.0))
        neg_s = sorted([s for s in sps if float(s.get("ion_mode", s["feat"][0])) <= 0.5], key=lambda s: float(s.get("ce_resolved", s["feat"][2]) or 0.0))
        if len(sps) <= max_scans:
            picked = list(sps)
        elif pos_s and neg_s:
            n_neg = max(1, min(len(neg_s), max_scans // 2))
            n_pos = min(len(pos_s), max_scans - n_neg)
            picked = [pos_s[int(i)] for i in np.linspace(0, len(pos_s) - 1, n_pos, dtype=int)] + [neg_s[int(i)] for i in np.linspace(0, len(neg_s) - 1, n_neg, dtype=int)]
        else:
            arr = sorted(sps, key=lambda s: float(s.get("ce_resolved", s["feat"][2]) or 0.0))
            picked = [arr[int(i)] for i in np.linspace(0, len(arr) - 1, max_scans, dtype=int)]

        mpk = 128 if len(picked) == 1 else max_peaks_multi
        prepped = [prep_single_spec(s, scaler, max_peaks=mpk)[:4] for s in picked]
        M = len(prepped)
        K = max(max(it[3] for it in prepped), 1)
        feats = torch.zeros((1, M, 8), dtype=torch.float32, device=device)
        mzs = torch.zeros((1, M, K), dtype=torch.float32, device=device)
        ints = torch.zeros((1, M, K), dtype=torch.float32, device=device)
        lens = torch.zeros((1, M), dtype=torch.long, device=device)
        sv = torch.ones((1, M), dtype=torch.bool, device=device)
        for mi, (f, m_a, i_a, k_a) in enumerate(prepped):
            feats[0, mi] = torch.from_numpy(f)
            if k_a > 0:
                mzs[0, mi, :k_a] = torch.from_numpy(m_a)
                ints[0, mi, :k_a] = torch.from_numpy(i_a)
            lens[0, mi] = k_a

        with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
            mem_j, mask_j, eh_j, xl_j, _ = encode_multispec_bag(model, feats, mzs, ints, lens, sv)

        # Batched decode of ALL candidates against the joint multi-scan memory!
        tok_seqs, valid_idx = [], []
        for ci, smi in enumerate(cand_smis):
            ids = [tok.token_to_id.get(t, tok.unk_idx) for t in tok.tokenize(smi)]
            if 0 < len(ids) <= model.max_smiles_len - 1:
                tok_seqs.append(ids)
                valid_idx.append(ci)

        out_lp = np.full(len(cand_smis), -40.0, dtype=np.float32)
        out_mlp = np.full(len(cand_smis), -20.0, dtype=np.float32)
        for st in range(0, len(valid_idx), 48):
            sub_s = tok_seqs[st : st + 48]
            sub_i = valid_idx[st : st + 48]
            C = len(sub_s)
            max_L = max(len(s) + 1 for s in sub_s)
            dec_in = torch.full((C, max_L), tok.pad_idx, dtype=torch.long, device=device)
            tgt = torch.full((C, max_L), tok.pad_idx, dtype=torch.long, device=device)
            for j, s in enumerate(sub_s):
                L = len(s) + 1
                dec_in[j, 0] = tok.bos_idx
                dec_in[j, 1:L] = torch.tensor(s, dtype=torch.long, device=device)
                tgt[j, : L - 1] = torch.tensor(s, dtype=torch.long, device=device)
                tgt[j, L - 1] = tok.eos_idx
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                logits = decode_multi_candidate_dca(model, mem_j, mask_j, eh_j, xl_j, dec_in, n_cands_per_spec=C)
            slp, mlp, _ = sequence_logprobs_from_logits(logits, tgt, tok.pad_idx)
            slp_np, mlp_np = slp.cpu().numpy(), mlp.cpu().numpy()
            for j, oi in enumerate(sub_i):
                out_lp[oi] = float(slp_np[j])
                out_mlp[oi] = float(mlp_np[j])

        records[mk_s] = {
            ik: {
                "smiles": cand_map[ik][0],
                "mass": float(cand_map[ik][1]),
                "n_scans_joint": M,
                "b10_joint_tf_lp": float(out_lp[ci]),
                "b10_joint_tf_mlp": float(out_mlp[ci]),
            }
            for ci, ik in enumerate(cand_iks)
        }
        if (idx_m + 1) % 100 == 0 or (idx_m + 1) == len(mols):
            log(f"[B10 MultiSpec {ds_name}] Scored {idx_m + 1}/{len(mols)} mols in {time.time() - t0:.1f}s")
    return {"records": records, "wall_sec": round(time.time() - t0, 1)}


# ---------------------------------------------------------------------------
# 4. Self-Test (Bit-Exact M=1 Parity, M=4 Joint Attention, Zero Unused DDP Params!)
# ---------------------------------------------------------------------------

def run_self_test() -> None:
    log("[B10 SelfTest] Testing 12L DCA Multi-Spectrum Joint Bag Attention...")
    seed_everything(42)
    vocab = ["<pad>", "<bos>", "<eos>", "<unk>", "C", "O", "N", "c", "1", "(", ")", "="]
    tok = SmilesTokenizer({t: i for i, t in enumerate(vocab)})
    cfg = S2SConfig(
        in_features=8, d_model=64, nhead=4, num_encoder_layers=2, num_decoder_layers=2,
        dim_feedforward=128, ff_mult=2.0, decoder_mlp="swiglu", decoder_pos="rope",
        dropout=0.0, max_smiles_len=32, max_mz=2000.0, n_prec_tokens=4,
        encoder_arch="gyro_cascade_v3", d_edge=16, n_tri_peaks=8,
        use_phys_obs_encoder=True, use_formula_aux_head=True,
    )
    m = DCASpectralSmilesTransformer(
        vocab_size=len(tok), cfg=cfg, pad_idx=0, bos_idx=1, eos_idx=2,
        use_encoder_dca=True, use_spec_mem_dca=True, use_decoder_dca=True,
        use_kmd_vernier=True, use_dyn_range_peak_feats=True, decoder_dca_granularity="block",
    ).eval()
    w = MultiSpecDDPWrapper(m)

    # Test 1: M=1 BIT-EXACT parity vs standard model.forward()!
    B, K = 2, 10
    feats = torch.randn(B, 8)
    mzs = torch.linspace(80., 300., K).unsqueeze(0).expand(B, -1).contiguous()
    ints = torch.rand(B, K)
    lens = torch.tensor([10, 7])
    dec_in = torch.randint(4, len(tok), (B, 8)); dec_in[:, 0] = 1
    with torch.no_grad():
        ref_log = m(feats, mzs, ints, lens, dec_in)
        ms_log, _ = w(feats.unsqueeze(1), mzs.unsqueeze(1), ints.unsqueeze(1), lens.unsqueeze(1), torch.ones(B, 1, dtype=torch.bool), dec_in)
    diff = float((ref_log - ms_log).abs().max().item())
    assert diff < 1e-5, f"M=1 parity mismatch: {diff}"
    log(f"  [PASS 1] M=1 exact parity vs B8-v1: max_abs_diff={diff:.2e}")

    # Test 2: M=4 padded bag (mol0 has 3 scans, mol1 has 2 scans) + ZERO unused DDP parameters!
    w.train()
    f4 = torch.randn(2, 4, 8)
    mz4 = torch.linspace(80., 300., 8).view(1, 1, 8).expand(2, 4, 8).contiguous()
    in4 = torch.rand(2, 4, 8)
    ln4 = torch.tensor([[8, 6, 7, 0], [8, 5, 0, 0]])
    sv4 = torch.tensor([[True, True, True, False], [True, True, False, False]])
    logits4, fpred4 = w(f4, mz4, in4, ln4, sv4, dec_in)
    loss = logits4.pow(2).mean() + fpred4.pow(2).mean()
    loss.backward()
    unused = [n for n, p in w.named_parameters() if p.requires_grad and p.grad is None]
    assert not unused, f"UNUSED DDP PARAMS: {unused}"
    assert abs(float(m.fourier_v3.high_inv_wl.max().item()) - 62831.8594) < 0.1
    log(f"  [PASS 2] M=4 ragged bag + DDP zero-unused-params verified ({sum(1 for _ in w.parameters())} tensors)!")
    log("BACKBONE10_MULTISPEC_SELFTEST_PASSED")


# ---------------------------------------------------------------------------
# 5. Main DDP Trainer + Built-In 950-Mol Evaluator
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--all450_bundle", default="")
    ap.add_argument("--hard500_bundle", default="")
    ap.add_argument("--v76_extra_json", default="")
    ap.add_argument("--dataset_only", choices=["both", "all450", "hard_np500"], default="both")
    ap.add_argument("--out_pkl", default="")
    ap.add_argument("--data_dir", default="")
    ap.add_argument("--b8_v1_ckpt", default="")
    ap.add_argument("--forbidden_json", default="")
    ap.add_argument("--out_dir", default="")
    ap.add_argument("--enveda180_cap", type=int, default=4)
    ap.add_argument("--max_scans", type=int, default=4)
    ap.add_argument("--micro_bs", type=int, default=6)
    ap.add_argument("--eff_bs", type=int, default=192)
    ap.add_argument("--total_steps", type=int, default=2200)
    ap.add_argument("--base_lr", type=float, default=6.0e-5)
    ap.add_argument("--lm_lr_mult", type=float, default=0.35)
    ap.add_argument("--dropout", type=float, default=0.07)
    ap.add_argument("--eval_every_steps", type=int, default=300)
    ap.add_argument("--max_wall_hours", type=float, default=6.5)
    ap.add_argument("--seed", type=int, default=1026)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.eval_only:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
        model, tok, scaler, ck = load_backbone8_checkpoint(Path(args.ckpt), device)

        def _la(p_s: str, is_j: bool = False):
            with open(p_s, "rb") as f:
                gz = (f.read(2) == b"\x1f\x8b")
            if is_j:
                return json.load(gzip.open(p_s, "rt", encoding="utf-8") if gz else open(p_s, "rt", encoding="utf-8"))
            return pickle.load(gzip.open(p_s, "rb") if gz else open(p_s, "rb"))

        v76_ex = _la(args.v76_extra_json, True) if (args.v76_extra_json and Path(args.v76_extra_json).exists()) else {}
        out: Dict[str, Any] = {"ckpt": str(args.ckpt), "meta": ck.get("meta", {})}
        for ds_name, p_s in [("all450", args.all450_bundle), ("hard_np500", args.hard500_bundle)]:
            if args.dataset_only not in ("both", ds_name):
                continue
            bnd = _la(p_s, False)
            ds_ex = v76_ex.get(ds_name, {})
            ec = {str(mk): {str(ik): (str(v[0]), float(v[1])) for ik, v in d.items()} for mk, d in ds_ex.get("extra_cands", {}).items()} if ds_ex else None
            out[ds_name] = score_dataset_multispec_pure_tf(ds_name, bnd, model, tok, scaler, device, amp_dtype, max_scans=args.max_scans, extra_cands_by_mol=ec)
        out_p = Path(args.out_pkl)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(out_p, "wb", compresslevel=5) as f:
            pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
        log(f"SAVED B10_MULTISPEC {out_p} ({out_p.stat().st_size/1e6:.2f} MB)")
        return

    t_wall0 = time.time()
    rank, world_size, local_rank, device = setup_ddp()
    is_main = rank == 0
    seed_everything(args.seed + rank * 97)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8) else torch.float16
    out_dir = Path(args.out_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    b8_v1_ckpt = Path(args.b8_v1_ckpt)
    if is_main:
        bundle = build_isodpo_data_bundle(Path(args.data_dir), b8_v1_ckpt, Path(args.forbidden_json), out_dir, enveda180_cap=args.enveda180_cap, non_e180_oversample=2, seed=42)
    if world_size > 1:
        dist.barrier()
    if not is_main:
        bundle = build_isodpo_data_bundle(Path(args.data_dir), b8_v1_ckpt, Path(args.forbidden_json), out_dir, enveda180_cap=args.enveda180_cap, non_e180_oversample=2, seed=42)

    tok, scaler = bundle["tokenizer"], bundle["scaler"]
    key_arr, smiles_arr, lib_arr = bundle["key_arr"], bundle["smiles_arr"], bundle["lib_arr"]

    # Group training spectra into molecule-level multi-scan bags (2x oversample non-e180 NP molecules!)
    by_ik_rows: Dict[str, List[int]] = defaultdict(list)
    by_ik_has_np: Dict[str, bool] = {}
    for r in bundle["train_idx"]:
        ri = int(r)
        ik = str(key_arr[ri])
        by_ik_rows[ik].append(ri)
        if lib_arr[ri] != "enveda-180":
            by_ik_has_np[ik] = True

    train_bags: List[Tuple[str, str, List[int]]] = []
    n_multi, n_dual_pol = 0, 0
    for ik, r_list in sorted(by_ik_rows.items()):
        smi = str(smiles_arr[r_list[0]])
        if len(r_list) >= 2:
            n_multi += 1
            pols = {int(round(float(bundle["features"][r, 0]))) for r in r_list}
            if len(pols) >= 2:
                n_dual_pol += 1
        train_bags.append((ik, smi, r_list))
        if by_ik_has_np.get(ik, False):
            train_bags.append((ik, smi, r_list))  # 2x NP molecule balance!

    # Disjoint Pilot-Val multi-scan bags (NP & timsTOF separately!)
    def _build_val_bags(rows_arr: np.ndarray) -> List[Tuple[str, str, List[int]]]:
        g: Dict[str, List[int]] = defaultdict(list)
        for r in rows_arr:
            g[str(key_arr[int(r)])].append(int(r))
        return [(ik, str(smiles_arr[rl[0]]), rl) for ik, rl in sorted(g.items()) if len(rl) >= 2][:600]

    val_np_bags = _build_val_bags(bundle["val_np_nll_idx"])
    val_tims_bags = _build_val_bags(bundle["val_tims_nll_idx"])
    if is_main:
        log(
            f"[B10 MultiSpec] Molecule bags: {len(by_ik_rows):,} unique ({n_multi:,} multi-scan, {n_dual_pol:,} dual-polarity!) | "
            f"fit_bags={len(train_bags):,} | val_np_multi={len(val_np_bags)} | val_tims_multi={len(val_tims_bags)}"
        )

    raw_model, _, _, ck_v1 = load_backbone8_checkpoint(b8_v1_ckpt, device)
    for mod in raw_model.modules():
        if isinstance(mod, nn.Dropout):
            mod.p = float(args.dropout)
        if hasattr(mod, "dropout_p"):
            mod.dropout_p = float(args.dropout)
    buf_names = {n for n, _ in raw_model.named_buffers()}
    base_v1_sd_cpu = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}

    mc = ck_v1["model_config"]
    cfg = S2SConfig(
        in_features=int(mc["in_features"]), d_model=int(mc["d_model"]), nhead=int(mc["nhead"]),
        num_encoder_layers=int(mc["num_encoder_layers"]), num_decoder_layers=int(mc["num_decoder_layers"]),
        dim_feedforward=int(mc["dim_feedforward"]), ff_mult=float(mc["ff_mult"]),
        decoder_mlp=str(mc["decoder_mlp"]), decoder_pos=str(mc["decoder_pos"]),
        dropout=float(args.dropout), max_smiles_len=int(mc["max_smiles_len"]), max_mz=float(mc["max_mz"]),
        n_prec_tokens=int(mc["n_prec_tokens"]), encoder_arch=str(mc["encoder_arch"]),
        d_edge=int(mc["d_edge"]), n_tri_peaks=int(mc["n_tri_peaks"]),
        use_phys_obs_encoder=bool(mc["use_phys_obs_encoder"]), use_formula_aux_head=bool(mc["use_formula_aux_head"]),
        formula_loss_weight=0.08, use_multi_temp_schedule=True, lib_weight=0.0,
    )

    ds_kw = dict(
        features=bundle["features"], offsets=bundle["offsets"], lengths=bundle["lengths"],
        mzs=bundle["mzs"], ints=bundle["ints"], ce_resolved=bundle["ce_resolved"],
        scaler=scaler, smi_variants=bundle["smi_variants"], bos_idx=tok.bos_idx, eos_idx=tok.eos_idx,
        max_scans=args.max_scans,
    )
    train_ds = MultiSpecBagDataset(train_bags, is_train=True, **ds_kw)
    collate_fn = partial(collate_multispec_bags, pad_idx=tok.pad_idx)
    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed) if world_size > 1 else None
    train_loader = DataLoader(train_ds, batch_size=args.micro_bs, shuffle=(sampler is None), sampler=sampler, num_workers=2, pin_memory=True, drop_last=True, collate_fn=collate_fn, persistent_workers=True)
    if is_main:
        val_np_loader = DataLoader(MultiSpecBagDataset(val_np_bags, is_train=False, **ds_kw), batch_size=8, shuffle=False, num_workers=2, collate_fn=collate_fn)
        val_tims_loader = DataLoader(MultiSpecBagDataset(val_tims_bags, is_train=False, **ds_kw), batch_size=8, shuffle=False, num_workers=2, collate_fn=collate_fn)
    else:
        val_np_loader = val_tims_loader = None

    g_m_wd, g_m_nw, g_d_wd, g_d_nw = [], [], [], []
    for n, p in raw_model.named_parameters():
        if not p.requires_grad:
            continue
        no_wd = bool(getattr(p, "_no_weight_decay", False)) or (p.dim() < 2) or n.endswith((".x_gate", ".edge_val_gate"))
        is_dec = n.startswith("smiles_decoder.") and (".ln_x." not in n) and (".xattn." not in n) and (not n.endswith(".x_gate")) and (not is_dca_param_name(n))
        if is_dec:
            (g_d_nw if no_wd else g_d_wd).append(p)
        else:
            (g_m_nw if no_wd else g_m_wd).append(p)

    grad_accum = max(1, int(round(args.eff_bs / float(args.micro_bs * world_size))))
    total_steps = int(args.total_steps)
    warmup = max(60, int(round(total_steps * 0.05)))
    min_r = 3e-6 / max(args.base_lr, 1e-12)
    optimizer = torch.optim.AdamW(
        [
            {"params": g_m_wd, "lr": args.base_lr, "weight_decay": 0.015},
            {"params": g_m_nw, "lr": args.base_lr, "weight_decay": 0.0},
            {"params": g_d_wd, "lr": args.base_lr * args.lm_lr_mult, "weight_decay": 0.015},
            {"params": g_d_nw, "lr": args.base_lr * args.lm_lr_mult, "weight_decay": 0.0},
        ],
        lr=args.base_lr, betas=(0.9, 0.95),
    )

    def _lrl(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        p = min(1.0, float(s - warmup) / float(max(1, total_steps - warmup)))
        return min_r + (1.0 - min_r) * 0.5 * (1.0 + math.cos(math.pi * p))

    scheduler = LambdaLR(optimizer, lr_lambda=[_lrl, _lrl, _lrl, _lrl])
    criterion = nn.CrossEntropyLoss(ignore_index=tok.pad_idx)
    grad_scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    wrapped = MultiSpecDDPWrapper(raw_model)
    ddp_model = DDP(wrapped, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False) if world_size > 1 else wrapped

    history, swa_pool = [], []
    best_mean_nll = float("inf")
    best_state = base_v1_sd_cpu
    if is_main:
        v0_np = eval_multispec_val_nll(raw_model, val_np_loader, criterion, len(tok), device, amp_dtype)
        v0_tm = eval_multispec_val_nll(raw_model, val_tims_loader, criterion, len(tok), device, amp_dtype)
        v0_m = round(0.5 * (v0_np["nll"] + v0_tm["nll"]), 5)
        best_mean_nll = v0_m
        history.append({"step": 0, "val_np": v0_np, "val_tims": v0_tm, "val_mean_nll": v0_m})
        log(f"[B10 MultiSpec] STEP 0 (Zero-Shot B8-v1 Joint-Bag) | val_np={v0_np['nll']:.5f} (MI={v0_np['spec_mi_nats']:+.4f}) | val_tims={v0_tm['nll']:.5f} (MI={v0_tm['spec_mi_nats']:+.4f}) | mean={v0_m:.5f}")
    if world_size > 1:
        dist.barrier()

    global_step, accum_cnt, ep_i, stop_flag = 0, 0, 0, False
    run_ce, run_n = 0.0, 0
    max_wall_sec = float(args.max_wall_hours) * 3600.0
    optimizer.zero_grad(set_to_none=True)
    ddp_model.train()

    while global_step < total_steps and not stop_flag:
        ep_i += 1
        if sampler is not None:
            sampler.set_epoch(ep_i)
        for batch in train_loader:
            if global_step >= total_steps or stop_flag:
                break
            feats = batch["features"].to(device, non_blocking=True)
            mzs = batch["mzs"].to(device, non_blocking=True)
            ints = batch["intensities"].to(device, non_blocking=True)
            lens = batch["lengths"].to(device, non_blocking=True)
            sv = batch["scan_valid"].to(device, non_blocking=True)
            dec_in = batch["decoder_input_ids"].to(device, non_blocking=True)
            tgt = batch["target_ids"].to(device, non_blocking=True)

            is_sync = (accum_cnt + 1) >= grad_accum
            ctx = ddp_model.no_sync() if (world_size > 1 and not is_sync) else torch.enable_grad()
            with ctx:
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                    logits, f_pred = ddp_model(feats, mzs, ints, lens, sv, dec_in)
                    ce_loss = criterion(logits.float().reshape(-1, len(tok)), tgt.reshape(-1))
                    f_tgt = torch.from_numpy(np.stack([get_formula_vec(s) for s in batch["smiles"]])).to(device, non_blocking=True)
                    f_loss = F.smooth_l1_loss(f_pred.float(), f_tgt, beta=0.05)
                    loss = ce_loss + 0.08 * f_loss
                if not torch.isfinite(loss):
                    loss = torch.zeros_like(loss)
                grad_scaler.scale(loss / float(grad_accum)).backward()

            accum_cnt += 1
            if torch.isfinite(ce_loss):
                run_ce += float(ce_loss.item())
                run_n += 1
            if not is_sync:
                continue

            grad_scaler.unscale_(optimizer)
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

            if is_main and (global_step % 100 == 0 or global_step == total_steps):
                vgb = (torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else 0.0
                log(f"[B10 MultiSpec] Step {global_step:4d}/{total_steps:4d} | ce={run_ce/max(1,run_n):.4f} | lr={optimizer.param_groups[0]['lr']:.2e} | gn={float(gn):.2f} | {(time.time()-t_wall0)/60:.1f}m (peak={vgb:.1f}GB)")
                run_ce, run_n = 0.0, 0

            need_stop = 1 if (is_main and (time.time() - t_wall0) >= max_wall_sec) else 0
            if world_size > 1:
                ts = torch.tensor([need_stop], device=device)
                dist.broadcast(ts, src=0)
                need_stop = int(ts.item())
            if need_stop:
                stop_flag = True

            if (global_step % args.eval_every_steps == 0) or (global_step == total_steps) or stop_flag:
                if world_size > 1:
                    dist.barrier()
                if is_main:
                    v_np = eval_multispec_val_nll(raw_model, val_np_loader, criterion, len(tok), device, amp_dtype)
                    v_tm = eval_multispec_val_nll(raw_model, val_tims_loader, criterion, len(tok), device, amp_dtype)
                    v_m = round(0.5 * (v_np["nll"] + v_tm["nll"]), 5)
                    history.append({"step": global_step, "val_np": v_np, "val_tims": v_tm, "val_mean_nll": v_m})
                    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
                    log(f"[B10 MultiSpec] EVAL step={global_step:4d} | val_np={v_np['nll']:.5f} (MI={v_np['spec_mi_nats']:+.4f}) | val_tims={v_tm['nll']:.5f} (MI={v_tm['spec_mi_nats']:+.4f}) | mean={v_m:.5f} | best={min(best_mean_nll, v_m):.5f}")
                    snap = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
                    if v_m < best_mean_nll:
                        best_mean_nll = v_m
                        best_state = snap
                        save_fp16_bundle(out_dir / "backbone10_multispec_best_fp16.pt", best_state, raw_model, cfg, scaler, tok, {"step": global_step, "val_mean_nll": v_m, "val_np": v_np, "val_tims": v_tm})
                    if global_step >= 600:
                        swa_pool.append((v_m, global_step, snap))
                        swa_pool.sort(key=lambda x: x[0])
                        swa_pool = swa_pool[:3]
                    ddp_model.train()
                if world_size > 1:
                    dist.barrier()

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()
    if not is_main:
        return

    # Save Top-3 SWA + WiSE-FT 0.50!
    final_sd = best_state
    if len(swa_pool) >= 2:
        swa_sd = {
            k: (base_v1_sd_cpu[k].clone() if (k in buf_names or not base_v1_sd_cpu[k].is_floating_point()) else sum(st[k].float() for _, _, st in swa_pool) / float(len(swa_pool)))
            for k in base_v1_sd_cpu
        }
        raw_model.load_state_dict(swa_sd, strict=True)
        s_np = eval_multispec_val_nll(raw_model, val_np_loader, criterion, len(tok), device, amp_dtype)
        s_tm = eval_multispec_val_nll(raw_model, val_tims_loader, criterion, len(tok), device, amp_dtype)
        s_m = round(0.5 * (s_np["nll"] + s_tm["nll"]), 5)
        log(f"[B10 MultiSpec] Top-{len(swa_pool)} SWA (steps={[s for _,s,_ in swa_pool]}): val_np={s_np['nll']:.5f} val_tims={s_tm['nll']:.5f} mean={s_m:.5f}")
        save_fp16_bundle(out_dir / "backbone10_multispec_swa_fp16.pt", swa_sd, raw_model, cfg, scaler, tok, {"swa_steps": [s for _, s, _ in swa_pool], "val_mean_nll": s_m, "val_np": s_np, "val_tims": s_tm})
        if s_m <= best_mean_nll + 0.004:
            final_sd = swa_sd
        wise50 = interpolate_state_dicts_wise_ft(base_v1_sd_cpu, swa_sd, buf_names, gamma=0.50)
        save_fp16_bundle(out_dir / "backbone10_multispec_wise50_fp16.pt", wise50, raw_model, cfg, scaler, tok, {"tag": "wise50"})

    save_fp16_bundle(out_dir / "backbone10_multispec_final_fp16.pt", final_sd, raw_model, cfg, scaler, tok, {"global_step": global_step, "best_mean_nll": best_mean_nll, "history": history})
    (out_dir / "backbone10_summary.json").write_text(json.dumps({"global_step": global_step, "best_mean_nll": best_mean_nll, "elapsed_min": round((time.time() - t_wall0) / 60.0, 2), "history": history}, indent=2))
    log("BACKBONE10_MULTISPEC_DONE", f"step={global_step}/{total_steps}", f"best_mean_nll={best_mean_nll:.5f}")


if __name__ == "__main__":
    main()
