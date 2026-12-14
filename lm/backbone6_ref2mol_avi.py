"""Backbone-6 v2 (Ref2Mol + Forward Differential ΔC2MS-AVI): AlphaGenome-Inspired Reference-Analog
Causal Prefix-Edit Transducer, Biosynthetic Reaction Mapper & Differential Variant-Impact Scorer (`v73`).

Core First-Principles Innovations (`LIB_WEIGHT = 0.0`, Zero External Compound Lookup):
  1. Compact Leak-Free Non-Isobaric Reference-Analog Atlas (`CompactReferenceAtlas`):
     - Pre-distills consensus MS/MS spectra, Core-Rooted SMILES token sequences, exact masses, and
       128-d int8-quantized GyroCascade B3 SVD spectral embeddings strictly from training data.
     - Enforces a strict non-isobaric mass gap (`1.50 Da <= |m_ref - m_query| <= 330.0 Da`) at BOTH
       training and inference time, mathematically guaranteeing `InChIKey14(ref) != InChIKey14(query)`
       100% of the time (zero identity copy-collapse, zero exact-match library lookup).
  2. Causal Prefix-Edit Reference-to-Molecule Transducer (`Backbone6Ref2MolNet`) + `Ref2Mol-BioEdit`:
     - Initializes cleanly from `b3_proto` (avoiding memorized `Backbone-4` shortcuts) and places
       `[Bridge(Δm, ΔS), Ref_Core_Tokens, SEP_EDIT]` directly inside the RoPE causal decoder prefix
       before `[BOS, Target_Core_Tokens]`, with 25% fragment-peak dropout during SFT so all 10 causal
       self-attention layers natively copy conserved rings/chains and edit the exact `Δm` locus.
     - Couples neural Prefix-Edit rollouts with exact-mass deterministic Biosynthetic Reaction
       Transduction (`enumerate_biosynthetic_edits_v2`), scoring BOTH candidate streams under GPU
       Reference-Conditioned Prefix-Edit Teacher-Forcing (`b6_tf_prob`, `b6_tf_mlp`).
  3. True Forward Differential Molecular AVI (`compute_pool_differential_avi`):
     - Runs forward `DualLineGraphC2MSNet` (`C2MS v2`) on retrieved `SMILES_ref` and candidate
       molecules at the query's CE, comparing `pred_cand - pred_ref` against observed `S_query - S_ref`
       (conserved-peak preservation, `+Δm`-shifted/novel peak gain, and disappeared-ref-peak suppression)
       alongside `ΔFormula` biosynthetic edit stoichiometry.
"""
from __future__ import annotations

import argparse
import copy
import gzip
import json
import math
import os
import pickle
import random
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.Scaffolds import MurckoScaffold

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lm.backbone4_core_rooted import (
    B4_PEAK_F1234_DIM,
    canonical_to_core_rooted_smiles,
    load_frozen_b3_prototype,
    parse_valid_generated_smiles,
    prepare_b4_spectrum_and_f1234,
)
from lm.c2ms_linegraph import (
    C2MSConfig,
    C2MS_H_SHIFTS,
    DualLineGraphC2MSNet,
    MAX_CARRIERS,
    N_H_SHIFTS,
    _H_MASS,
    build_leak_free_c2ms_splits,
    collate_c2ms_records,
    extract_c2ms_graph,
    log,
    prepare_entropy_weighted_spectrum,
)
from lm.c2ms_v3_physics import (
    DualLineGraphC2MSNetV3,
    V3_SPEC_GLOB_DIM,
    collate_c2ms_v3_records,
    compute_c2ms_v3_metrics,
    extract_c2ms_v3_graph,
    load_c2ms_v3_checkpoint,
)
from lm.kmd_vernier import KMD_SINGLE_DIM, MultiBaseKMDVernier
from lm.model import DecoderConfig, _apply_rope
from lm.s2s_train import (
    RobustFeatureScaler,
    SmilesTokenizer,
    SpectralSmilesTransformer,
    merge_molecule_peaks,
)

RDLogger.DisableLog("rdApp.*")
if hasattr(torch.sparse, "check_sparse_tensor_invariants"):
    torch.sparse.check_sparse_tensor_invariants.disable()

B6_DELTA_PEAK_EXTRA = 6
B6_PEAK_DIM = B4_PEAK_F1234_DIM + B6_DELTA_PEAK_EXTRA  # 6 + 6 = 12
B6_DELTA_GLOB_EXTRA = 12
B6_GLOB_DIM = V3_SPEC_GLOB_DIM + B6_DELTA_GLOB_EXTRA  # 16 + 12 = 28

MIN_REF_DM_DA = 1.50
MAX_REF_DM_DA = 330.0
ATLAS_MAX_PEAKS = 28
ATLAS_BIN_DA = 0.02
ATLAS_MAX_BIN = 60000

BIOTRANSFORM_DELTAS_DA = np.array(sorted({
    round(x, 6) for x in [
        2.015650, 12.000000, 13.979265, 14.015650, 15.010899, 15.994915, 17.026549, 17.990560,
        18.010565, 25.979265, 26.015650, 27.994915, 28.031300, 29.974179, 30.010565, 31.972071,
        31.989829, 32.026215, 33.961028, 42.010565, 42.046950, 43.989829, 44.026215, 46.005479,
        56.026215, 58.005479, 60.021129, 68.062600, 70.041865, 72.021129, 77.910511, 79.956815,
        79.966331, 84.057515, 86.000394, 86.073165, 90.031694, 104.026215, 132.042259, 136.125201,
        146.036779, 146.057909, 162.031694, 162.052823, 176.032088, 176.047344, 176.068473,
        178.047738, 192.063388, 204.063388, 206.057909, 248.053217, 294.095082, 308.110732, 324.105647,
    ]
}), dtype=np.float64)


def min_biotransform_dist(abs_dm: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(BIOTRANSFORM_DELTAS_DA, abs_dm)
    idx_r = np.clip(idx, 0, len(BIOTRANSFORM_DELTAS_DA) - 1)
    idx_l = np.clip(idx - 1, 0, len(BIOTRANSFORM_DELTAS_DA) - 1)
    return np.minimum(np.abs(abs_dm - BIOTRANSFORM_DELTAS_DA[idx_l]), np.abs(abs_dm - BIOTRANSFORM_DELTAS_DA[idx_r]))


def cap_peaks_sorted(mz: np.ndarray, it: np.ndarray, max_peaks: int = 64) -> Tuple[np.ndarray, np.ndarray]:
    if len(mz) == 0:
        return np.array([100.0], dtype=np.float32), np.array([1.0], dtype=np.float32)
    v = np.isfinite(mz) & np.isfinite(it) & (it > 0.0)
    if not np.any(v):
        return np.array([100.0], dtype=np.float32), np.array([1.0], dtype=np.float32)
    mz_c = np.asarray(mz[v], dtype=np.float64)
    it_c = np.asarray(it[v], dtype=np.float64)
    o = np.argsort(mz_c)
    mz_c, it_c = mz_c[o], it_c[o]
    it_c = it_c / max(float(it_c.max()), 1e-12)
    if len(mz_c) > max_peaks:
        ti = np.argpartition(-it_c, max_peaks)[:max_peaks]
        ti = ti[np.argsort(mz_c[ti])]
        mz_c, it_c = mz_c[ti], it_c[ti]
    return mz_c.astype(np.float32), it_c.astype(np.float32)


def _build_row_norm_coo(
    row_ids: np.ndarray,
    bins: np.ndarray,
    weights: np.ndarray,
    n_rows: int,
    max_bin: int = ATLAS_MAX_BIN,
) -> torch.Tensor:
    if n_rows == 0 or len(weights) == 0:
        return torch.sparse_coo_tensor(
            torch.zeros((2, 0), dtype=torch.long),
            torch.zeros(0, dtype=torch.float32),
            size=(n_rows, max_bin),
            check_invariants=False,
        ).coalesce()
    idx = torch.from_numpy(np.stack([row_ids.astype(np.int64), bins.astype(np.int64)], axis=0))
    val = torch.from_numpy(weights.astype(np.float32))
    sp = torch.sparse_coo_tensor(idx, val, size=(n_rows, max_bin), check_invariants=False).coalesce()
    ri = sp.indices()[0]
    vv = sp.values()
    sq = torch.zeros(n_rows, dtype=torch.float32).scatter_add_(0, ri, vv * vv)
    vv_norm = vv / (torch.sqrt(sq[ri]) + 1e-9)
    return torch.sparse_coo_tensor(sp.indices(), vv_norm, size=(n_rows, max_bin), check_invariants=False).coalesce()


def build_coo_dual_ms2(
    mzs_list: Sequence[np.ndarray],
    ints_list: Sequence[np.ndarray],
    prec_arr: np.ndarray,
    bin_da: float = ATLAS_BIN_DA,
    max_bin: int = ATLAS_MAX_BIN,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch sparse COO builder for Stein mass-weighted direct MS2 cosine + non-precursor Neutral-Loss cosine."""
    N = len(mzs_list)
    if N == 0:
        empty = _build_row_norm_coo(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32), 0, max_bin)
        return empty, empty
    lens = np.array([len(m) for m in mzs_list], dtype=np.int64)
    if int(lens.sum()) == 0:
        empty = _build_row_norm_coo(np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32), N, max_bin)
        return empty, empty
    row_ids = np.repeat(np.arange(N, dtype=np.int32), lens)
    mzs_cat = np.concatenate(mzs_list).astype(np.float64)
    ints_cat = np.concatenate(ints_list).astype(np.float64)
    prec_cat = np.repeat(np.asarray(prec_arr, dtype=np.float64), lens)

    frag_m = (ints_cat > 0.0) & (np.abs(mzs_cat - prec_cat) >= 1.20)
    frag_cnt = np.bincount(row_ids[frag_m], minlength=N)
    keep_d = (ints_cat > 0.0) & (frag_m | (frag_cnt[row_ids] == 0))
    rd = row_ids[keep_d]
    mzd = mzs_cat[keep_d]
    itd = ints_cat[keep_d]
    wd = (np.sqrt(np.maximum(itd, 1e-6)) * np.power(np.clip(mzd / 200.0, 0.25, 4.0), 0.30)).astype(np.float32)
    bd = np.clip(np.rint(mzd / bin_da).astype(np.int32), 1, max_bin - 2)
    coo_d = _build_row_norm_coo(
        np.concatenate([rd, rd, rd]),
        np.concatenate([bd, bd - 1, bd + 1]),
        np.concatenate([wd, 0.45 * wd, 0.45 * wd]),
        N,
        max_bin,
    )

    nl_all = prec_cat - mzs_cat
    nl_m = frag_m & (nl_all >= 1.50) & (nl_all <= 900.0) & (mzs_cat >= 45.0)
    rnl = row_ids[nl_m]
    nlv = nl_all[nl_m]
    itnl = ints_cat[nl_m]
    wnl = (np.sqrt(np.maximum(itnl, 1e-6)) * np.power(np.clip(nlv / 120.0, 0.30, 3.5), 0.25)).astype(np.float32)
    bnl = np.clip(np.rint(nlv / bin_da).astype(np.int32), 1, max_bin - 2)
    coo_nl = _build_row_norm_coo(
        np.concatenate([rnl, rnl, rnl]),
        np.concatenate([bnl, bnl - 1, bnl + 1]),
        np.concatenate([wnl, 0.45 * wnl, 0.45 * wnl]),
        N,
        max_bin,
    )
    return coo_d, coo_nl


@torch.no_grad()
def compute_b3_128d_queries(
    b3_proto: SpectralSmilesTransformer,
    scaler: RobustFeatureScaler,
    proj_128: np.ndarray,
    feat_list: Sequence[np.ndarray],
    mzs_list: Sequence[np.ndarray],
    ints_list: Sequence[np.ndarray],
    device: torch.device,
    bs: int = 256,
) -> np.ndarray:
    """Computes L2-normalized 128-d projected GyroCascade B3 embeddings `[N, 128]` for query spectra."""
    N = len(mzs_list)
    if N == 0:
        return np.zeros((0, 128), dtype=np.float32)
    out = np.zeros((N, 128), dtype=np.float32)
    proj_t = torch.from_numpy(np.asarray(proj_128, dtype=np.float32)).to(device)
    amp_dt = torch.bfloat16 if (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8) else torch.float16
    n_pr = b3_proto.n_prec_tokens
    b3_proto.eval()

    for st in range(0, N, bs):
        ed = min(N, st + bs)
        B = ed - st
        max_k = min(max(max(len(mzs_list[i]) for i in range(st, ed)), 1), 64)
        f_np = np.stack([scaler.transform(np.asarray(feat_list[i][:8], dtype=np.float32)) for i in range(st, ed)], axis=0).astype(np.float32)
        m_np = np.zeros((B, max_k), dtype=np.float32)
        it_np = np.zeros((B, max_k), dtype=np.float32)
        ln_np = np.zeros(B, dtype=np.int64)
        for bi, idx in enumerate(range(st, ed)):
            mz_i, it_i = mzs_list[idx][:max_k], ints_list[idx][:max_k]
            k = len(mz_i)
            if k > 0:
                ln_np[bi] = k
                m_np[bi, :k] = mz_i
                it_np[bi, :k] = it_i
            else:
                ln_np[bi] = 1
                m_np[bi, 0] = 100.0
                it_np[bi, 0] = 1.0
        ft_t = torch.from_numpy(f_np).to(device)
        mz_t = torch.from_numpy(m_np).to(device)
        it_t = torch.from_numpy(it_np).to(device)
        ln_t = torch.from_numpy(ln_np).to(device)
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device.type == "cuda")):
            mem, mask = b3_proto.encode(ft_t, mz_t, it_t, ln_t)
        mem_f = mem.float()
        ep = F.normalize(mem_f[:, :n_pr, :].mean(dim=1), dim=-1)
        w_pk = torch.sqrt(it_t.clamp(min=0.0)) * (~mask[:, n_pr:]).float()
        w_pk = w_pk / w_pk.sum(dim=1, keepdim=True).clamp(min=1e-6)
        ef = F.normalize((mem_f[:, n_pr:, :] * w_pk.unsqueeze(-1)).sum(dim=1), dim=-1)
        cat_e = F.normalize(torch.cat([ep, ef], dim=-1), dim=-1)
        q_128 = F.normalize(cat_e @ proj_t, dim=-1)
        out[st:ed] = q_128.cpu().numpy()
    return out


class CompactReferenceAtlas:
    """Self-contained, ~31 MB quantized non-isobaric Reference-Analog Atlas with identical train/eval/Kaggle behavior."""

    def __init__(
        self,
        mol_uid: np.ndarray,
        ion_sign: np.ndarray,
        neutral_mass: np.ndarray,
        prec_mz: np.ndarray,
        pk_mz_u16: np.ndarray,
        pk_int_u8: np.ndarray,
        core_tok_flat: np.ndarray,
        core_tok_offsets: np.ndarray,
        emb_128_int8: np.ndarray,
        proj_128: np.ndarray,
    ):
        self.mol_uid = np.asarray(mol_uid, dtype=np.int32)
        self.ion_sign = np.asarray(ion_sign, dtype=np.int8)
        self.neutral_mass = np.asarray(neutral_mass, dtype=np.float32)
        self.prec_mz = np.asarray(prec_mz, dtype=np.float32)
        self.pk_mz_u16 = np.asarray(pk_mz_u16, dtype=np.uint16)
        self.pk_int_u8 = np.asarray(pk_int_u8, dtype=np.uint8)
        self.core_tok_flat = np.asarray(core_tok_flat, dtype=np.uint16)
        self.core_tok_offsets = np.asarray(core_tok_offsets, dtype=np.int32)
        self.emb_128_int8 = np.asarray(emb_128_int8, dtype=np.int8)
        self.proj_128 = np.asarray(proj_128, dtype=np.float32)

        # Reconstruct quantized peak arrays once so CSR and per-peak delta features are 100% consistent everywhere
        N = len(self.neutral_mass)
        mzs_l, ints_l = [], []
        mz_dense = self.pk_mz_u16.astype(np.float32) * ATLAS_BIN_DA
        it_dense = self.pk_int_u8.astype(np.float32) / 255.0
        for i in range(N):
            valid = self.pk_int_u8[i] > 0
            mzs_l.append(mz_dense[i, valid])
            ints_l.append(it_dense[i, valid])
        self.mzs_list = mzs_l
        self.ints_list = ints_l
        self.coo_d, self.coo_nl = build_coo_dual_ms2(mzs_l, ints_l, self.prec_mz)
        emb_f = self.emb_128_int8.astype(np.float32)
        norms = np.linalg.norm(emb_f, axis=1, keepdims=True) + 1e-9
        self.emb_128_norm = (emb_f / norms).astype(np.float32)
        self._smi_cache: Dict[int, str] = {}
        self._gpu_cache: Dict[str, Tuple[torch.Tensor, ...]] = {}

    def __len__(self) -> int:
        return len(self.neutral_mass)

    def get_core_tokens(self, idx: int) -> List[int]:
        a = int(self.core_tok_offsets[idx])
        b = int(self.core_tok_offsets[idx + 1])
        return self.core_tok_flat[a:b].astype(np.int64).tolist()

    def get_canonical_smiles(self, idx: int, tok: SmilesTokenizer) -> str:
        if idx in self._smi_cache:
            return self._smi_cache[idx]
        raw = tok.decode(self.get_core_tokens(idx))
        parsed = parse_valid_generated_smiles(raw)
        cs = parsed[0] if parsed is not None else raw
        self._smi_cache[idx] = cs
        return cs

    def save_npz(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            mol_uid=self.mol_uid,
            ion_sign=self.ion_sign,
            neutral_mass=self.neutral_mass,
            prec_mz=self.prec_mz,
            pk_mz_u16=self.pk_mz_u16,
            pk_int_u8=self.pk_int_u8,
            core_tok_flat=self.core_tok_flat,
            core_tok_offsets=self.core_tok_offsets,
            emb_128_int8=self.emb_128_int8,
            proj_128=self.proj_128.astype(np.float16),
        )

    @classmethod
    def load_npz(cls, path: Path) -> "CompactReferenceAtlas":
        z = np.load(path, allow_pickle=False)
        return cls(
            mol_uid=z["mol_uid"],
            ion_sign=z["ion_sign"],
            neutral_mass=z["neutral_mass"],
            prec_mz=z["prec_mz"],
            pk_mz_u16=z["pk_mz_u16"],
            pk_int_u8=z["pk_int_u8"],
            core_tok_flat=z["core_tok_flat"],
            core_tok_offsets=z["core_tok_offsets"],
            emb_128_int8=z["emb_128_int8"],
            proj_128=z["proj_128"].astype(np.float32),
        )

    @classmethod
    def from_raw_profiles(
        cls,
        iks: Sequence[str],
        smis: Sequence[str],
        ion_sign: np.ndarray,
        neutral_mass: np.ndarray,
        prec_mz: np.ndarray,
        mzs_list: Sequence[np.ndarray],
        ints_list: Sequence[np.ndarray],
        emb_128_int8: np.ndarray,
        proj_128: np.ndarray,
        tok: SmilesTokenizer,
        core_tok_cache: Optional[Dict[str, List[int]]] = None,
    ) -> "CompactReferenceAtlas":
        uid_map: Dict[str, int] = {}
        keep_idx = []
        uids = []
        tok_flat: List[int] = []
        offsets = [0]

        for i, (ik, smi) in enumerate(zip(iks, smis)):
            tids = core_tok_cache.get(smi) if core_tok_cache is not None else None
            if tids is None:
                try:
                    cr = canonical_to_core_rooted_smiles(smi)
                    tks = tok.tokenize(cr)
                    if not tks or len(tks) > 152 or any(t not in tok.token_to_id for t in tks):
                        continue
                    tids = [tok.token_to_id[t] for t in tks]
                except Exception:
                    continue
            if any(t > 65534 for t in tids):
                continue
            uid = uid_map.setdefault(str(ik), len(uid_map))
            keep_idx.append(i)
            uids.append(uid)
            tok_flat.extend(tids)
            offsets.append(len(tok_flat))

        keep_arr = np.asarray(keep_idx, dtype=np.int64)
        M = len(keep_arr)
        pk_mz_u16 = np.zeros((M, ATLAS_MAX_PEAKS), dtype=np.uint16)
        pk_int_u8 = np.zeros((M, ATLAS_MAX_PEAKS), dtype=np.uint8)
        for out_i, src_i in enumerate(keep_idx):
            mz_c, it_c = cap_peaks_sorted(mzs_list[src_i], ints_list[src_i], max_peaks=ATLAS_MAX_PEAKS)
            k = len(mz_c)
            pk_mz_u16[out_i, :k] = np.clip(np.rint(mz_c / ATLAS_BIN_DA), 1, 65534).astype(np.uint16)
            pk_int_u8[out_i, :k] = np.clip(np.rint(it_c * 255.0), 1, 255).astype(np.uint8)

        return cls(
            mol_uid=np.asarray(uids, dtype=np.int32),
            ion_sign=np.asarray(ion_sign, dtype=np.int8)[keep_arr],
            neutral_mass=np.asarray(neutral_mass, dtype=np.float32)[keep_arr],
            prec_mz=np.asarray(prec_mz, dtype=np.float32)[keep_arr],
            pk_mz_u16=pk_mz_u16,
            pk_int_u8=pk_int_u8,
            core_tok_flat=np.asarray(tok_flat, dtype=np.uint16),
            core_tok_offsets=np.asarray(offsets, dtype=np.int32),
            emb_128_int8=np.asarray(emb_128_int8, dtype=np.int8)[keep_arr],
            proj_128=np.asarray(proj_128, dtype=np.float32),
        )

    @torch.no_grad()
    def retrieve_top_k(
        self,
        q_ion_sign: np.ndarray,
        q_nm: np.ndarray,
        q_prec: np.ndarray,
        q_mzs: Sequence[np.ndarray],
        q_ints: Sequence[np.ndarray],
        q_emb_128: np.ndarray,
        top_k: int = 3,
        min_dm: float = MIN_REF_DM_DA,
        max_dm: float = MAX_REF_DM_DA,
        device: Optional[torch.device] = None,
        chunk_size: int = 256,
    ) -> List[List[Dict[str, Any]]]:
        """Retrieves Top-K unique-molecule non-isobaric reference analogs (`min_dm <= |Δm| <= max_dm`) via fast PyTorch/cuSPARSE."""
        Q = len(q_nm)
        if Q == 0 or len(self) == 0:
            return [[] for _ in range(Q)]
        dev = device if (device is not None and device.type == "cuda") else torch.device("cpu")
        dev_key = str(dev)
        if dev_key not in self._gpu_cache:
            self._gpu_cache[dev_key] = (
                self.coo_d.to(dev),
                self.coo_nl.to(dev),
                torch.from_numpy(self.emb_128_norm).to(dev),
                torch.from_numpy(self.neutral_mass.astype(np.float64)).to(dev),
                torch.from_numpy(self.ion_sign).to(dev),
                torch.from_numpy(BIOTRANSFORM_DELTAS_DA).to(dev),
            )
        sp_d_dev, sp_nl_dev, at_emb_t, at_nm_t, at_ion_t, bio_deltas_t = self._gpu_cache[dev_key]
        n_bio = int(bio_deltas_t.numel())
        cand_cap = min(max(top_k * 5, 12), len(self))

        results: List[List[Dict[str, Any]]] = []
        for st in range(0, Q, chunk_size):
            ed = min(Q, st + chunk_size)
            qd_coo, qnl_coo = build_coo_dual_ms2(q_mzs[st:ed], q_ints[st:ed], q_prec[st:ed])
            qd_dense_T = qd_coo.t().to_dense().to(dev)
            qnl_dense_T = qnl_coo.t().to_dense().to(dev)

            cd_t = torch.sparse.mm(sp_d_dev, qd_dense_T).t()
            cnl_t = torch.sparse.mm(sp_nl_dev, qnl_dense_T).t()
            qe_t = torch.from_numpy(q_emb_128[st:ed].astype(np.float32)).to(dev)
            cb3_t = qe_t @ at_emb_t.t()

            q_nm_t = torch.from_numpy(np.asarray(q_nm[st:ed], dtype=np.float64)).to(dev)[:, None]
            q_ion_t = torch.from_numpy(np.asarray(q_ion_sign[st:ed], dtype=np.int8)).to(dev)[:, None]
            abs_dm_t = (q_nm_t - at_nm_t[None, :]).abs()

            idx_r = torch.searchsorted(bio_deltas_t, abs_dm_t)
            idx_rc = idx_r.clamp(0, n_bio - 1)
            idx_lc = (idx_r - 1).clamp(0, n_bio - 1)
            min_bdist = torch.minimum((abs_dm_t - bio_deltas_t[idx_lc]).abs(), (abs_dm_t - bio_deltas_t[idx_rc]).abs())
            bio_res_t = torch.exp(-0.5 * (min_bdist / 0.008) ** 2).float()
            m_prox_t = torch.exp(-abs_dm_t / 160.0).float()

            sc_t = 0.36 * cd_t + 0.22 * cnl_t + 0.34 * cb3_t + 0.10 * bio_res_t + 0.04 * m_prox_t
            dm_ok = (abs_dm_t >= min_dm) & (abs_dm_t <= max_dm)
            valid_m = (q_ion_t == at_ion_t[None, :]) & dm_ok
            no_ion_hit = ~valid_m.any(dim=1)
            if bool(no_ion_hit.any()):
                valid_m = torch.where(no_ion_hit[:, None], dm_ok, valid_m)
            sc_masked = torch.where(valid_m, sc_t, torch.full_like(sc_t, -1e9))

            top_sc_t, top_idx_t = torch.topk(sc_masked, k=cand_cap, dim=1)
            top_cd = cd_t.gather(1, top_idx_t).cpu().numpy()
            top_cnl = cnl_t.gather(1, top_idx_t).cpu().numpy()
            top_cb3 = cb3_t.gather(1, top_idx_t).cpu().numpy()
            top_bio = bio_res_t.gather(1, top_idx_t).cpu().numpy()
            top_sc = top_sc_t.cpu().numpy()
            top_idx = top_idx_t.cpu().numpy()

            for bi in range(ed - st):
                picked = []
                seen_uid = set()
                for j, ci in enumerate(top_idx[bi].tolist()):
                    if top_sc[bi, j] < -1e8:
                        break
                    uid = int(self.mol_uid[ci])
                    if uid in seen_uid:
                        continue
                    seen_uid.add(uid)
                    picked.append({
                        "atlas_idx": int(ci),
                        "mol_uid": uid,
                        "retr_score": float(top_sc[bi, j]),
                        "cos_d": float(top_cd[bi, j]),
                        "cos_nl": float(top_cnl[bi, j]),
                        "cos_b3": float(top_cb3[bi, j]),
                        "bio_res": float(top_bio[bi, j]),
                        "ref_nm": float(self.neutral_mass[ci]),
                        "ref_prec": float(self.prec_mz[ci]),
                    })
                    if len(picked) >= top_k:
                        break
                results.append(picked)
        return results


def compute_ref_delta_features(
    mz_q: np.ndarray,
    it_q: np.ndarray,
    prec_q: float,
    nm_q: float,
    atlas: Optional[CompactReferenceAtlas],
    ref_entry: Optional[Dict[str, Any]],
    min_retr_score: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, List[int], bool]:
    """Computes aligned `[K_q, 6]` per-peak and `[12]` global Reference-Delta features (exact zeros when null-ref)."""
    K = len(mz_q)
    delta_pk = np.zeros((K, B6_DELTA_PEAK_EXTRA), dtype=np.float32)
    delta_glob = np.zeros(B6_DELTA_GLOB_EXTRA, dtype=np.float32)
    if atlas is None or ref_entry is None:
        return delta_pk, delta_glob, [0], False
    if min_retr_score > 0.0 and float(ref_entry.get("retr_score", 0.0)) < min_retr_score:
        return delta_pk, delta_glob, [0], False

    a_idx = int(ref_entry["atlas_idx"])
    mz_r = atlas.mzs_list[a_idx]
    it_r = atlas.ints_list[a_idx]
    prec_r = float(ref_entry["ref_prec"])
    nm_r = float(ref_entry["ref_nm"])
    dm = float(nm_q - nm_r)
    abs_dm = abs(dm)
    if abs_dm < 1.49 or len(mz_r) == 0 or K == 0:
        return delta_pk, delta_glob, [0], False

    mz_q64 = np.asarray(mz_q, dtype=np.float64)
    sq_q = np.sqrt(np.maximum(np.asarray(it_q, dtype=np.float64), 0.0))
    mz_r64 = np.asarray(mz_r, dtype=np.float64)
    sq_r = np.sqrt(np.maximum(np.asarray(it_r, dtype=np.float64), 0.0))

    # 1. Conserved direct fragment m/z match (excludes intact precursor |mz - prec| < 1.2 Da)
    r_frag_m = np.abs(mz_r64 - prec_r) >= 1.20
    mz_rf = mz_r64[r_frag_m] if np.any(r_frag_m) else mz_r64
    sq_rf = sq_r[r_frag_m] if np.any(r_frag_m) else sq_r
    idx_r = np.clip(np.searchsorted(mz_rf, mz_q64), 0, len(mz_rf) - 1)
    idx_l = np.clip(idx_r - 1, 0, len(mz_rf) - 1)
    bp = np.where(np.abs(mz_rf[idx_l] - mz_q64) < np.abs(mz_rf[idx_r] - mz_q64), idx_l, idx_r)
    dist_d = np.abs(mz_rf[bp] - mz_q64)
    q_is_frag = (np.abs(mz_q64 - prec_q) >= 1.20).astype(np.float64)
    cons_match = np.exp(-0.5 * (dist_d / 0.012) ** 2) * (dist_d <= 0.030) * q_is_frag
    cons_diff = (sq_q - sq_rf[bp]) * (cons_match > 0.25)

    # 2. Shifted Neutral-Loss match: NL_q == NL_r  <=>  mz_q == mz_r + (prec_q - prec_r)
    nl_q = prec_q - mz_q64
    nl_r = prec_r - mz_rf
    valid_nl_r = (nl_r >= 1.50) & (mz_rf >= 45.0)
    if np.any(valid_nl_r):
        nl_rs = nl_r[valid_nl_r]
        sq_r_nl = sq_rf[valid_nl_r]
        o_nl = np.argsort(nl_rs)
        nl_rs, sq_r_nl = nl_rs[o_nl], sq_r_nl[o_nl]
        ir_n = np.clip(np.searchsorted(nl_rs, nl_q), 0, len(nl_rs) - 1)
        il_n = np.clip(ir_n - 1, 0, len(nl_rs) - 1)
        bp_n = np.where(np.abs(nl_rs[il_n] - nl_q) < np.abs(nl_rs[ir_n] - nl_q), il_n, ir_n)
        dist_nl = np.abs(nl_rs[bp_n] - nl_q)
        q_valid_nl = ((nl_q >= 1.50) & (mz_q64 >= 45.0)).astype(np.float64)
        shift_match = np.exp(-0.5 * (dist_nl / 0.015) ** 2) * (dist_nl <= 0.035) * q_valid_nl
        shift_diff = (sq_q - sq_r_nl[bp_n]) * (shift_match > 0.25)
    else:
        shift_match = np.zeros(K, dtype=np.float64)
        shift_diff = np.zeros(K, dtype=np.float64)

    # 3. Novel query cleavage peak prominence + Intact Reference-Precursor-as-Subfragment resonance!
    novel_prom = sq_q * (1.0 - np.maximum(cons_match, shift_match)) * q_is_frag
    intact_ref_subion = (np.abs(mz_q64 - prec_r) <= 0.018).astype(np.float64)
    if np.any(np.abs(mz_r64 - prec_q) <= 0.018):
        # Symmetric flag when query is the cleaved aglycone appearing inside S_ref!
        intact_q_in_ref = 1.0
    else:
        intact_q_in_ref = -1.0

    delta_pk[:, 0] = cons_match.astype(np.float32)
    delta_pk[:, 1] = np.clip(cons_diff, -1.5, 1.5).astype(np.float32)
    delta_pk[:, 2] = shift_match.astype(np.float32)
    delta_pk[:, 3] = np.clip(shift_diff, -1.5, 1.5).astype(np.float32)
    delta_pk[:, 4] = novel_prom.astype(np.float32)
    delta_pk[:, 5] = intact_ref_subion.astype(np.float32)

    nom_dm = int(round(abs_dm))
    dm_defect = float(np.clip((abs_dm - nom_dm) / 0.20, -2.0, 2.0))
    ch2_phase = 2.0 * math.pi * (dm / 14.01565)

    delta_glob[0] = float(np.clip(dm / 200.0, -2.0, 2.0))
    delta_glob[1] = float(np.clip(abs_dm / 200.0, 0.0, 2.0))
    delta_glob[2] = 1.0 if dm >= 0.0 else -1.0
    delta_glob[3] = float(ref_entry.get("bio_res", 0.0))
    delta_glob[4] = float(ref_entry.get("cos_d", 0.0))
    delta_glob[5] = float(ref_entry.get("cos_nl", 0.0))
    delta_glob[6] = float(ref_entry.get("cos_b3", 0.0))
    delta_glob[7] = float(ref_entry.get("retr_score", 0.0))
    delta_glob[8] = dm_defect
    delta_glob[9] = 1.0 if (nom_dm % 2 == 1) else -1.0
    delta_glob[10] = float(math.sin(ch2_phase))
    delta_glob[11] = float(intact_q_in_ref if intact_q_in_ref > 0 else (1.0 if np.any(intact_ref_subion > 0.5) else 0.0))

    ref_tids = atlas.get_core_tokens(a_idx)
    return delta_pk, delta_glob, ref_tids, True



# ==============================================================================
# 4. Causal Prefix-Edit Reference-to-Molecule Architecture (`Backbone6Ref2MolNet`)
# ==============================================================================
class RefDeltaGyroMemoryRefiner(nn.Module):
    """Zero-init Spectral-Delta + F1-F4 + optional 8-base Δm KMD Vernier adapter over frozen GyroCascade B3 memory."""

    def __init__(
        self,
        d_model: int = 640,
        nhead: int = 10,
        n_prec_tokens: int = 4,
        dropout: float = 0.05,
        use_kmd_vernier: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_prec_tokens = n_prec_tokens

        self.glob_proj = nn.Sequential(
            nn.Linear(B6_GLOB_DIM, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, n_prec_tokens * d_model),
        )
        nn.init.zeros_(self.glob_proj[2].weight)
        nn.init.zeros_(self.glob_proj[2].bias)

        self.glob_film = nn.Sequential(
            nn.Linear(B6_GLOB_DIM, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 2 * d_model),
        )
        nn.init.zeros_(self.glob_film[2].weight)
        nn.init.zeros_(self.glob_film[2].bias)

        self.peak_b6_proj = nn.Sequential(
            nn.Linear(B6_PEAK_DIM, d_model // 4),
            nn.SiLU(),
            nn.Linear(d_model // 4, d_model),
        )
        nn.init.zeros_(self.peak_b6_proj[2].weight)
        nn.init.zeros_(self.peak_b6_proj[2].bias)

        self.refiner_block = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 3,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.refiner_gate = nn.Parameter(torch.tensor(0.05))
        self.kmd_vernier: Optional[MultiBaseKMDVernier] = (
            MultiBaseKMDVernier(d_model=d_model, n_prec_tokens=n_prec_tokens, with_delta_mass=True)
            if use_kmd_vernier
            else None
        )

    def enable_kmd_vernier(self, enabled: bool) -> None:
        if enabled and self.kmd_vernier is None:
            dev = self.refiner_gate.device
            dt = self.refiner_gate.dtype
            self.kmd_vernier = MultiBaseKMDVernier(
                d_model=self.d_model, n_prec_tokens=self.n_prec_tokens, with_delta_mass=True
            ).to(device=dev, dtype=dt)
        elif (not enabled) and self.kmd_vernier is not None:
            self.kmd_vernier = None

    def forward(
        self,
        base_memory: torch.Tensor,
        src_key_padding_mask: torch.Tensor,
        spec_glob_b6: torch.Tensor,
        peak_b6: torch.Tensor,
        feat_scaled: Optional[torch.Tensor] = None,
        mzs: Optional[torch.Tensor] = None,
        feat_median: Optional[torch.Tensor] = None,
        feat_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, _, d = base_memory.shape
        n_p = self.n_prec_tokens
        dt = base_memory.dtype
        sg = spec_glob_b6.to(dt)
        pf = peak_b6.to(dt)
        valid_pk = (~src_key_padding_mask[:, n_p:]).unsqueeze(-1).to(dt)
        prec_delta = self.glob_proj(sg).view(bsz, n_p, d)
        peak_delta = self.peak_b6_proj(pf) * valid_pk

        if (
            self.kmd_vernier is not None
            and feat_scaled is not None
            and mzs is not None
            and feat_median is not None
            and feat_scale is not None
        ):
            dm_da = spec_glob_b6[:, V3_SPEC_GLOB_DIM].float() * 200.0
            has_dm = spec_glob_b6[:, V3_SPEC_GLOB_DIM + 1].float() > 1e-6
            kmd_p, kmd_pk = self.kmd_vernier(
                feat_scaled, mzs, valid_pk, feat_median, feat_scale, dt, delta_mass_da=dm_da, has_delta=has_dm
            )
            prec_delta = prec_delta + kmd_p
            peak_delta = peak_delta + kmd_pk

        mem = torch.cat([base_memory[:, :n_p, :] + prec_delta, base_memory[:, n_p:, :] + peak_delta], dim=1)
        gamma, beta = self.glob_film(sg).chunk(2, dim=-1)
        mem = mem * (1.0 + 0.25 * torch.tanh(gamma).unsqueeze(1)) + 0.25 * beta.unsqueeze(1)
        ref_out = self.refiner_block(mem, src_key_padding_mask=src_key_padding_mask)
        g = torch.tanh(self.refiner_gate).to(dt)
        out = mem + g * (ref_out - mem)
        return out * (~src_key_padding_mask).unsqueeze(-1).to(dt)


class PrefixEditCausalDecoder(nn.Module):
    """RoPE Causal Prefix-Edit Decoder: places `[Bridge(4), Ref_Core_Tokens, SEP_EDIT]` directly
    into the causal self-attention prefix before `[BOS, Target_Core_Tokens]`.

    - Parallel `forward()` packs `[Prefix_i, Target_i]` contiguously from position 0 (zero internal pad)
      so native FlashAttention (`is_causal=True`) runs at full hardware throughput.
    - `prefill_prefix_kv()` + `forward_step_prefix()` left-aligns heterogeneous prefixes with exact
      per-sequence RoPE positions `0 .. P_i - 1` and `P_i + step`, matching `forward()` to `< 1e-4`.
    """

    def __init__(self, base_decoder: nn.Module, n_bridge: int = 4):
        super().__init__()
        base_decoder._rope = None
        self.dec = copy.deepcopy(base_decoder)
        self.dec._rope = None
        c: DecoderConfig = self.dec.cfg
        self.n_bridge = n_bridge
        self.d_model = c.d_model
        self.pad_id = c.pad_id

        self.bridge_mlp = nn.Sequential(
            nn.Linear(B6_DELTA_GLOB_EXTRA, c.d_model),
            nn.SiLU(),
            nn.Linear(c.d_model, n_bridge * c.d_model),
        )
        nn.init.normal_(self.bridge_mlp[0].weight, std=0.02)
        nn.init.zeros_(self.bridge_mlp[0].bias)
        nn.init.normal_(self.bridge_mlp[2].weight, std=0.02)
        nn.init.zeros_(self.bridge_mlp[2].bias)

        self.ref_type_emb = nn.Parameter(torch.randn(1, c.d_model) * 0.02)
        self.sep_edit_emb = nn.Parameter(torch.randn(1, c.d_model) * 0.02)
        self.null_ref_emb = nn.Parameter(torch.randn(1, c.d_model) * 0.02)

    def prefix_adapter_parameters(self) -> List[nn.Parameter]:
        return list(self.bridge_mlp.parameters()) + [self.ref_type_emb, self.sep_edit_emb, self.null_ref_emb]

    def _build_prefix_list(
        self,
        ref_ids: torch.Tensor,
        ref_pad: torch.Tensor,
        delta_glob: torch.Tensor,
        has_ref: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], List[int]]:
        B = ref_ids.shape[0]
        dt = self.dec.tok_emb.weight.dtype
        dg_eff = delta_glob.to(dt) * has_ref.unsqueeze(-1).to(dt)
        br_all = self.bridge_mlp(dg_eff).view(B, self.n_bridge, self.d_model)
        ref_lens = (~ref_pad).sum(dim=1).tolist()
        href_l = has_ref.tolist()
        r_type = self.ref_type_emb.to(dt)
        sep_e = self.sep_edit_emb.to(dt)
        null_e = self.null_ref_emb.to(dt)

        prefixes: List[torch.Tensor] = []
        p_lens: List[int] = []
        for i in range(B):
            r_len = int(ref_lens[i]) if href_l[i] else 0
            if r_len > 0:
                r_emb = self.dec.tok_emb(ref_ids[i, :r_len]).to(dt) + r_type
                p_i = torch.cat([br_all[i], r_emb, sep_e], dim=0)
            else:
                p_i = torch.cat([br_all[i], null_e], dim=0)
            prefixes.append(p_i)
            p_lens.append(int(p_i.shape[0]))
        return prefixes, p_lens

    def forward(
        self,
        tokens: torch.Tensor,
        mem: torch.Tensor,
        mem_pad: torch.Tensor,
        ref_ids: torch.Tensor,
        ref_pad: torch.Tensor,
        delta_glob: torch.Tensor,
        has_ref: torch.Tensor,
    ) -> torch.Tensor:
        B, T = tokens.shape
        dev = tokens.device
        prefixes, p_lens = self._build_prefix_list(ref_ids, ref_pad, delta_glob, has_ref)
        dt = prefixes[0].dtype
        t_lens = (tokens != self.pad_id).sum(dim=1).clamp(min=1).tolist()
        l_max = max(p + int(tl) for p, tl in zip(p_lens, t_lens)) + 1

        x_full = torch.zeros((B, l_max, self.d_model), dtype=dt, device=dev)
        tok_all = self.dec.tok_emb(tokens).to(dt)
        for i in range(B):
            pi = p_lens[i]
            ti = int(t_lens[i])
            x_full[i, :pi] = prefixes[i]
            x_full[i, pi : pi + ti] = tok_all[i, :ti]

        rope = self.dec._rope_for(l_max, dev)
        x = self.dec.drop(x_full)
        for b in self.dec.blocks:
            x = b(x, rope, mem, mem_pad)

        p_vec = torch.tensor(p_lens, dtype=torch.long, device=dev)
        gather_idx = (p_vec[:, None] + torch.arange(T, device=dev)[None, :]).clamp(max=l_max - 1)
        h_tgt = x.gather(1, gather_idx.unsqueeze(-1).expand(B, T, self.d_model))
        return self.dec.head(self.dec.ln_f(h_tgt))

    def _attn_with_pos_and_mask(
        self,
        attn_mod: nn.Module,
        x: torch.Tensor,
        pos_ids: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
        kv_cache: Optional[List[Optional[torch.Tensor]]] = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        H = attn_mod.h
        hd = D // H
        q, k, v = attn_mod.qkv(x).view(B, T, 3, H, hd).permute(2, 0, 3, 1, 4)
        max_p = int(pos_ids.max().item()) + 1
        cos_f, sin_f = self.dec._rope_for(max_p, x.device)
        cos_b = cos_f[0, 0][pos_ids].unsqueeze(1)
        sin_b = sin_f[0, 0][pos_ids].unsqueeze(1)
        q = _apply_rope(q, cos_b, sin_b)
        k = _apply_rope(k, cos_b, sin_b)
        if kv_cache is not None:
            if kv_cache[0] is not None:
                k = torch.cat([kv_cache[0], k], dim=2)
                v = torch.cat([kv_cache[1], v], dim=2)
            kv_cache[0], kv_cache[1] = k, v
        mask_cast = attn_mask.to(q.dtype) if attn_mask is not None else None
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask_cast, dropout_p=0.0)
        return attn_mod.proj(y.transpose(1, 2).reshape(B, T, D))

    def prefill_prefix_kv(
        self,
        mem: torch.Tensor,
        mem_pad: torch.Tensor,
        ref_ids: torch.Tensor,
        ref_pad: torch.Tensor,
        delta_glob: torch.Tensor,
        has_ref: torch.Tensor,
        num_samples: int = 1,
    ) -> Tuple[List[List[torch.Tensor]], List[Tuple[torch.Tensor, torch.Tensor]], torch.Tensor, torch.Tensor, torch.Tensor]:
        B = mem.shape[0]
        dev = mem.device
        prefixes, p_lens = self._build_prefix_list(ref_ids, ref_pad, delta_glob, has_ref)
        dt = prefixes[0].dtype
        p_max = max(p_lens)
        x_pref = torch.zeros((B, p_max, self.d_model), dtype=dt, device=dev)
        left_pad = torch.ones((B, p_max), dtype=torch.bool, device=dev)
        p_vec = torch.tensor(p_lens, dtype=torch.long, device=dev)
        for i, pi in enumerate(p_lens):
            st = p_max - pi
            x_pref[i, st:p_max] = prefixes[i]
            left_pad[i, st:p_max] = False

        col_idx = torch.arange(p_max, device=dev)[None, :]
        pos_pref = (col_idx - (p_max - p_vec)[:, None]).clamp(min=0)
        r_idx = torch.arange(p_max, device=dev)[None, :, None]
        c_idx = torch.arange(p_max, device=dev)[None, None, :]
        forbid = ((c_idx > r_idx) | left_pad[:, None, :]) & (r_idx != c_idx)
        neg_val = -1e4 if dt == torch.float16 else -1e9
        pref_mask = torch.zeros((B, 1, p_max, p_max), dtype=torch.float32, device=dev).masked_fill(forbid.unsqueeze(1), neg_val)

        spec_kvs_base = [b.xattn.proj_kv(mem) for b in self.dec.blocks]
        kv_caches = [[None, None] for _ in range(len(self.dec.blocks))]
        x = self.dec.drop(x_pref)
        for li, b in enumerate(self.dec.blocks):
            x = x + b.drop(self._attn_with_pos_and_mask(b.attn, b.ln1(x), pos_pref, pref_mask, kv_cache=kv_caches[li]))
            x = x + torch.tanh(b.x_gate) * b.drop(b.xattn(b.ln_x(x), None, mem_pad, mem_kv=spec_kvs_base[li]))
            x = x + b.mlp(b.ln2(x))

        if num_samples > 1:
            kv_rep = [
                [kv_caches[li][0].repeat_interleave(num_samples, dim=0), kv_caches[li][1].repeat_interleave(num_samples, dim=0)]
                for li in range(len(self.dec.blocks))
            ]
            spec_kvs = [
                (sk.repeat_interleave(num_samples, dim=0), sv.repeat_interleave(num_samples, dim=0))
                for sk, sv in spec_kvs_base
            ]
            mem_pad_rep = mem_pad.repeat_interleave(num_samples, dim=0)
            left_pad_rep = left_pad.repeat_interleave(num_samples, dim=0)
            p_vec_rep = p_vec.repeat_interleave(num_samples, dim=0)
        else:
            kv_rep = kv_caches
            spec_kvs = [(sk[0], sk[1]) for sk in spec_kvs_base]
            mem_pad_rep = mem_pad
            left_pad_rep = left_pad
            p_vec_rep = p_vec
        return kv_rep, spec_kvs, mem_pad_rep, left_pad_rep, p_vec_rep

    def forward_step_prefix(
        self,
        tok_1: torch.Tensor,
        step_idx: int,
        kv_caches: List[List[torch.Tensor]],
        spec_kvs: List[Tuple[torch.Tensor, torch.Tensor]],
        mem_pad: torch.Tensor,
        left_pad: torch.Tensor,
        p_vec: torch.Tensor,
    ) -> torch.Tensor:
        B_tot = tok_1.shape[0]
        dev = tok_1.device
        x = self.dec.tok_emb(tok_1)
        pos_step = (p_vec + step_idx).unsqueeze(1)
        cur_kv_len = int(kv_caches[0][0].shape[2]) + 1
        p_max = left_pad.shape[1]
        neg_val = -1e4 if x.dtype == torch.float16 else -1e9
        step_mask = torch.zeros((B_tot, 1, 1, cur_kv_len), dtype=torch.float32, device=dev)
        if bool(left_pad.any()):
            step_mask[:, 0, 0, :p_max] = step_mask[:, 0, 0, :p_max].masked_fill(left_pad, neg_val)

        for li, b in enumerate(self.dec.blocks):
            x = x + b.drop(self._attn_with_pos_and_mask(b.attn, b.ln1(x), pos_step, step_mask, kv_cache=kv_caches[li]))
            x = x + torch.tanh(b.x_gate) * b.drop(b.xattn(b.ln_x(x), None, mem_pad, mem_kv=spec_kvs[li]))
            x = x + b.mlp(b.ln2(x))
        return self.dec.head(self.dec.ln_f(x))[:, 0, :]


class CrossMemRefEncoder(nn.Module):
    """Bidirectional Reference-Analog Cross-Attention Memory Encoder (`arch = 'cross_mem_v3'`).

    Keeps `[BOS, Target_Core_Tokens]` strictly at clean RoPE position 0 in causal self-attention
    while encoding `[Bridge(4), Ref_Core_Tokens]` via a 2-layer Pre-LN bidirectional Transformer
    into cross-attention memory `ref_mem` (masked completely when `has_ref == False` / `retr_score < min_ref_retr_score`).
    """

    def __init__(
        self,
        d_model: int = 640,
        nhead: int = 10,
        n_layers: int = 2,
        n_bridge: int = 4,
        max_len: int = 192,
        dropout: float = 0.08,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_bridge = n_bridge
        self.max_len = max_len

        self.bridge_mlp = nn.Sequential(
            nn.Linear(B6_DELTA_GLOB_EXTRA, d_model),
            nn.SiLU(),
            nn.Linear(d_model, n_bridge * d_model),
        )
        nn.init.normal_(self.bridge_mlp[0].weight, std=0.02)
        nn.init.zeros_(self.bridge_mlp[0].bias)
        nn.init.normal_(self.bridge_mlp[2].weight, std=0.02)
        nn.init.zeros_(self.bridge_mlp[2].bias)

        self.bridge_type_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.ref_type_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pos_emb = nn.Embedding(max_len, d_model)
        nn.init.normal_(self.pos_emb.weight, std=0.02)
        self.drop = nn.Dropout(dropout)

        self.enc_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_model * 3,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(n_layers)
        ])
        self.dm_film = nn.Sequential(
            nn.Linear(B6_DELTA_GLOB_EXTRA, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 2 * d_model),
        )
        nn.init.zeros_(self.dm_film[2].weight)
        nn.init.zeros_(self.dm_film[2].bias)

        self.ln_out = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        nn.init.normal_(self.out_proj.weight, std=0.02)
        nn.init.zeros_(self.out_proj.bias)
        self.ref_gate = nn.Parameter(torch.tensor(0.50))

    def forward(
        self,
        tok_emb_fn: nn.Embedding,
        ref_ids: torch.Tensor,
        ref_pad: torch.Tensor,
        delta_glob: torch.Tensor,
        has_ref: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, R = ref_ids.shape
        dev = ref_ids.device
        dt = tok_emb_fn.weight.dtype
        dg_eff = delta_glob.to(dt) * has_ref.unsqueeze(-1).to(dt)
        br = self.bridge_mlp(dg_eff).view(B, self.n_bridge, self.d_model) + self.bridge_type_emb.to(dt)

        valid_r = (~ref_pad) & has_ref.unsqueeze(1)
        r_tok = (tok_emb_fn(ref_ids).to(dt) + self.ref_type_emb.to(dt)) * valid_r.unsqueeze(-1).to(dt)
        x = torch.cat([br, r_tok], dim=1)
        pos_idx = torch.arange(x.shape[1], device=dev).clamp(max=self.max_len - 1)
        x = self.drop(x + self.pos_emb(pos_idx).unsqueeze(0).to(dt))

        # Keep bridge slots unmasked inside self-attention so ~has_ref rows never hit all-masked softmax NaN!
        enc_pad = torch.cat([torch.zeros((B, self.n_bridge), dtype=torch.bool, device=dev), ~valid_r], dim=1)
        for lyr in self.enc_layers:
            x = lyr(x, src_key_padding_mask=enc_pad)

        gamma, beta = self.dm_film(dg_eff).chunk(2, dim=-1)
        x = x * (1.0 + 0.25 * torch.tanh(gamma).unsqueeze(1)) + 0.25 * beta.unsqueeze(1)
        ref_mem = self.out_proj(self.ln_out(x)) * torch.tanh(self.ref_gate).to(dt)

        # In decoder cross-attention, mask ALL reference slots when has_ref == False (pure B4-v2 fallback!)
        dec_ref_pad = enc_pad | (~has_ref[:, None])
        ref_mem = ref_mem * (~dec_ref_pad).unsqueeze(-1).to(dt)
        return ref_mem, dec_ref_pad


class Backbone6Ref2MolNet(nn.Module):
    """Unified Backbone-6 Ref2Mol Network supporting both `prefix_edit_v2` (v73/v74) and `cross_mem_v3` (v75)."""

    def __init__(
        self,
        b3_proto: SpectralSmilesTransformer,
        dropout: float = 0.05,
        arch: str = "prefix_edit_v2",
        use_kmd_vernier: bool = False,
        min_ref_retr_score: Optional[float] = None,
    ):
        super().__init__()
        self.b3_encoder = b3_proto
        for p in self.b3_encoder.parameters():
            p.requires_grad_(False)
        self.dropout = float(dropout)
        self.arch = ""
        self.min_ref_retr_score: float = 0.0
        self.mem_refiner: RefDeltaGyroMemoryRefiner = None  # type: ignore[assignment]
        self.prefix_decoder: Optional[PrefixEditCausalDecoder] = None
        self.ref_encoder: Optional[CrossMemRefEncoder] = None
        self.core_decoder: Optional[nn.Module] = None
        self._configure_arch(arch=arch, use_kmd_vernier=use_kmd_vernier, min_ref_retr_score=min_ref_retr_score)

    def _configure_arch(
        self,
        arch: str,
        use_kmd_vernier: bool = False,
        min_ref_retr_score: Optional[float] = None,
    ) -> None:
        dev = next(self.b3_encoder.parameters()).device
        if self.arch != arch or self.mem_refiner is None:
            self.arch = str(arch)
            self.mem_refiner = RefDeltaGyroMemoryRefiner(
                d_model=self.b3_encoder.d_model,
                nhead=self.b3_encoder.nhead,
                n_prec_tokens=self.b3_encoder.n_prec_tokens,
                dropout=self.dropout,
                use_kmd_vernier=use_kmd_vernier,
            ).to(dev)
            if self.arch == "cross_mem_v3":
                self.prefix_decoder = None
                self.ref_encoder = CrossMemRefEncoder(
                    d_model=self.b3_encoder.d_model,
                    nhead=self.b3_encoder.nhead,
                    n_layers=2,
                    n_bridge=4,
                    dropout=self.dropout,
                ).to(dev)
                self.b3_encoder.smiles_decoder._rope = None
                self.core_decoder = copy.deepcopy(self.b3_encoder.smiles_decoder).to(dev)
                self.core_decoder._rope = None
                for m in self.core_decoder.modules():
                    if isinstance(m, nn.Dropout):
                        m.p = float(self.dropout)
                for p in self.core_decoder.parameters():
                    p.requires_grad_(True)
            else:
                self.ref_encoder = None
                self.core_decoder = None
                self.prefix_decoder = PrefixEditCausalDecoder(self.b3_encoder.smiles_decoder, n_bridge=4).to(dev)
        else:
            self.mem_refiner.enable_kmd_vernier(use_kmd_vernier)

        if min_ref_retr_score is not None:
            self.min_ref_retr_score = float(min_ref_retr_score)
        else:
            self.min_ref_retr_score = 0.36 if self.arch == "cross_mem_v3" else 0.0

    def adapter_parameters(self) -> List[nn.Parameter]:
        if self.arch == "cross_mem_v3":
            assert self.ref_encoder is not None
            return list(self.mem_refiner.parameters()) + list(self.ref_encoder.parameters())
        assert self.prefix_decoder is not None
        return list(self.mem_refiner.parameters()) + self.prefix_decoder.prefix_adapter_parameters()

    def decoder_body_parameters(self) -> List[nn.Parameter]:
        if self.arch == "cross_mem_v3":
            assert self.core_decoder is not None
            return list(self.core_decoder.parameters())
        assert self.prefix_decoder is not None
        return list(self.prefix_decoder.dec.parameters())

    @torch.no_grad()
    def warmstart_from_b4_swa(self, b4_payload: Dict[str, Any]) -> None:
        """Warm-starts `cross_mem_v3` from unmemorized `Backbone-4 v2 SWA` so Step-0 null-ref matches B4-v2 SWA to <1e-5."""
        assert self.arch == "cross_mem_v3" and self.core_decoder is not None
        sd_dec = {
            k: (v.float() if v.is_floating_point() else v)
            for k, v in b4_payload["core_decoder"].items()
            if not k.startswith("_rope.")
        }
        self.core_decoder._rope = None
        self.core_decoder.load_state_dict(sd_dec, strict=True)

        mr_src = {k: (v.float() if v.is_floating_point() else v) for k, v in b4_payload["mem_refiner"].items()}
        mr = self.mem_refiner
        dev = mr.refiner_gate.device
        dt = mr.refiner_gate.dtype

        mr.glob_proj[0].weight.zero_()
        mr.glob_proj[0].weight[:, :V3_SPEC_GLOB_DIM].copy_(mr_src["glob_proj.0.weight"].to(dev, dt))
        mr.glob_proj[0].bias.copy_(mr_src["glob_proj.0.bias"].to(dev, dt))
        mr.glob_proj[2].weight.copy_(mr_src["glob_proj.2.weight"].to(dev, dt))
        mr.glob_proj[2].bias.copy_(mr_src["glob_proj.2.bias"].to(dev, dt))

        mr.glob_film[0].weight.zero_()
        mr.glob_film[0].weight[:, :V3_SPEC_GLOB_DIM].copy_(mr_src["glob_film.0.weight"].to(dev, dt))
        mr.glob_film[0].bias.copy_(mr_src["glob_film.0.bias"].to(dev, dt))
        mr.glob_film[2].weight.copy_(mr_src["glob_film.2.weight"].to(dev, dt))
        mr.glob_film[2].bias.copy_(mr_src["glob_film.2.bias"].to(dev, dt))

        mr.peak_b6_proj[0].weight.zero_()
        mr.peak_b6_proj[0].weight[:, :B4_PEAK_F1234_DIM].copy_(mr_src["peak_f1234_proj.0.weight"].to(dev, dt))
        mr.peak_b6_proj[0].bias.copy_(mr_src["peak_f1234_proj.0.bias"].to(dev, dt))
        mr.peak_b6_proj[2].weight.copy_(mr_src["peak_f1234_proj.2.weight"].to(dev, dt))
        mr.peak_b6_proj[2].bias.copy_(mr_src["peak_f1234_proj.2.bias"].to(dev, dt))

        blk_sd = {k[len("refiner_block.") :]: v.to(dev, dt) if v.is_floating_point() else v.to(dev) for k, v in mr_src.items() if k.startswith("refiner_block.")}
        mr.refiner_block.load_state_dict(blk_sd, strict=True)
        mr.refiner_gate.copy_(mr_src["refiner_gate"].to(dev, dt))

        if mr.kmd_vernier is not None and "kmd_vernier.glob_proj.0.weight" in mr_src:
            kv = mr.kmd_vernier
            kv.glob_proj[0].weight.zero_()
            kv.glob_proj[0].weight[:, :KMD_SINGLE_DIM].copy_(mr_src["kmd_vernier.glob_proj.0.weight"].to(dev, dt))
            kv.glob_proj[0].bias.copy_(mr_src["kmd_vernier.glob_proj.0.bias"].to(dev, dt))
            kv.glob_proj[2].weight.copy_(mr_src["kmd_vernier.glob_proj.2.weight"].to(dev, dt))
            kv.glob_proj[2].bias.copy_(mr_src["kmd_vernier.glob_proj.2.bias"].to(dev, dt))
            kv.peak_proj[0].weight.copy_(mr_src["kmd_vernier.peak_proj.0.weight"].to(dev, dt))
            kv.peak_proj[0].bias.copy_(mr_src["kmd_vernier.peak_proj.0.bias"].to(dev, dt))
            kv.peak_proj[2].weight.copy_(mr_src["kmd_vernier.peak_proj.2.weight"].to(dev, dt))
            kv.peak_proj[2].bias.copy_(mr_src["kmd_vernier.peak_proj.2.bias"].to(dev, dt))

    def encode_spec_memory(
        self,
        features: torch.Tensor,
        mzs: torch.Tensor,
        ints: torch.Tensor,
        lengths: torch.Tensor,
        spec_glob_b6: torch.Tensor,
        peak_b6: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            self.b3_encoder.eval()
            base_mem, mask = self.b3_encoder.encode(features, mzs, ints, lengths)
        mem = self.mem_refiner(
            base_mem.detach(),
            mask,
            spec_glob_b6,
            peak_b6,
            feat_scaled=features,
            mzs=mzs,
            feat_median=self.b3_encoder.feat_median,
            feat_scale=self.b3_encoder.feat_scale,
        )
        delta_glob = spec_glob_b6[:, V3_SPEC_GLOB_DIM:]
        return mem, mask, delta_glob

    def decode_from_spec_mem(
        self,
        tgt_in: torch.Tensor,
        mem: torch.Tensor,
        mask: torch.Tensor,
        ref_ids: torch.Tensor,
        ref_pad: torch.Tensor,
        delta_glob: torch.Tensor,
        has_ref: torch.Tensor,
    ) -> torch.Tensor:
        if self.arch == "cross_mem_v3":
            assert self.ref_encoder is not None and self.core_decoder is not None
            ref_mem, ref_mem_pad = self.ref_encoder(self.core_decoder.tok_emb, ref_ids, ref_pad, delta_glob, has_ref)
            mem_ext = torch.cat([mem, ref_mem], dim=1)
            mask_ext = torch.cat([mask, ref_mem_pad], dim=1)
            return self.core_decoder(tgt_in, mem=mem_ext, mem_pad=mask_ext)
        assert self.prefix_decoder is not None
        return self.prefix_decoder(tgt_in, mem, mask, ref_ids, ref_pad, delta_glob, has_ref)

    def forward(
        self,
        features: torch.Tensor,
        mzs: torch.Tensor,
        ints: torch.Tensor,
        lengths: torch.Tensor,
        spec_glob_b6: torch.Tensor,
        peak_b6: torch.Tensor,
        ref_ids: torch.Tensor,
        ref_pad: torch.Tensor,
        has_ref: torch.Tensor,
        tgt_in: torch.Tensor,
    ) -> torch.Tensor:
        mem, mask, delta_glob = self.encode_spec_memory(features, mzs, ints, lengths, spec_glob_b6, peak_b6)
        return self.decode_from_spec_mem(tgt_in, mem, mask, ref_ids, ref_pad, delta_glob, has_ref)

    @torch.no_grad()
    def sample_prefix_edit(
        self,
        mem: torch.Tensor,
        mask_base: torch.Tensor,
        ref_ids: torch.Tensor,
        ref_pad: torch.Tensor,
        delta_glob: torch.Tensor,
        has_ref: torch.Tensor,
        num_samples: int = 16,
        max_len: int = 148,
        temperature: float = 0.80,
        top_p: float = 0.92,
        use_mt: bool = True,
        rl_stochastic_anchor: bool = False,
        rl_anchor_temp: float = 0.40,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """KV-cached multi-temperature top-p Ref2Mol rollout (`cross_mem_v3` or `prefix_edit_v2`)."""
        self.eval()
        if self.arch == "cross_mem_v3":
            assert self.ref_encoder is not None and self.core_decoder is not None
            ref_mem, ref_mem_pad = self.ref_encoder(self.core_decoder.tok_emb, ref_ids, ref_pad, delta_glob, has_ref)
            mem_ext = torch.cat([mem, ref_mem], dim=1)
            mask_ext = torch.cat([mask_base, ref_mem_pad], dim=1)
            out = self.b3_encoder._decode_from_memory(
                self.core_decoder,
                mem_ext,
                mask_ext,
                num_samples=num_samples,
                max_len=max_len,
                temperature=temperature,
                top_p=top_p,
                use_mt=use_mt,
                return_sampler_probs=False,
                rl_stochastic_anchor=rl_stochastic_anchor,
                rl_anchor_temp=rl_anchor_temp,
            )
            return out[0], out[1]

        assert self.prefix_decoder is not None
        B = mem.shape[0]
        device = mem.device
        kv_caches, spec_kvs, mem_pad, left_pad, p_vec = self.prefix_decoder.prefill_prefix_kv(
            mem, mask_base, ref_ids, ref_pad, delta_glob, has_ref, num_samples=num_samples
        )
        total_B = B * num_samples
        bos_id = self.b3_encoder.bos_idx
        eos_id = self.b3_encoder.eos_idx
        pad_id = self.b3_encoder.pad_idx
        generated = torch.full((total_B, 1), bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(total_B, dtype=torch.bool, device=device)
        seq_logprob = torch.zeros(total_B, dtype=torch.float32, device=device)

        if use_mt and num_samples >= 4:
            t_per_s = torch.empty(num_samples, dtype=torch.float32, device=device)
            p_per_s = torch.empty(num_samples, dtype=torch.float32, device=device)
            n_low = max(1, int(round(0.35 * (num_samples - 1))))
            n_mid = max(1, int(round(0.35 * (num_samples - 1))))
            t_per_s[0] = max(0.15, float(rl_anchor_temp)) if rl_stochastic_anchor else 0.0
            p_per_s[0] = 0.90 if rl_stochastic_anchor else 1.0
            t_per_s[1 : 1 + n_low] = 0.55
            p_per_s[1 : 1 + n_low] = 0.90
            t_per_s[1 + n_low : 1 + n_low + n_mid] = 0.80
            p_per_s[1 + n_low : 1 + n_low + n_mid] = 0.92
            t_per_s[1 + n_low + n_mid :] = 1.00
            p_per_s[1 + n_low + n_mid :] = 0.95
            t_vec = t_per_s.repeat(B).unsqueeze(1)
            p_vec_s = p_per_s.repeat(B).unsqueeze(1)
            greedy_mask = t_vec.squeeze(1) <= 0.0
        else:
            t_vec = None
            p_vec_s = None
            greedy_mask = None

        for step in range(max_len):
            next_logits = self.prefix_decoder.forward_step_prefix(
                generated[:, -1:], step, kv_caches, spec_kvs, mem_pad, left_pad, p_vec
            )
            next_logits = torch.nan_to_num(next_logits.float(), nan=-1e4, posinf=1e4, neginf=-1e4)
            token_logprobs = torch.log_softmax(next_logits, dim=-1)

            if t_vec is not None:
                logits_scaled = next_logits / t_vec.clamp(min=0.1)
                sorted_logits, sorted_indices = torch.sort(logits_scaled, descending=True)
                cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                rem = cumulative_probs > p_vec_s
                rem[..., 1:] = rem[..., :-1].clone()
                rem[..., 0] = False
                idx_rem = torch.zeros_like(logits_scaled, dtype=torch.bool).scatter_(1, sorted_indices, rem)
                probs = torch.softmax(logits_scaled.masked_fill(idx_rem, -float("inf")), dim=-1)
                probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).clamp_(min=0.0)
                rs = probs.sum(dim=-1, keepdim=True)
                probs = torch.where(rs > 1e-12, probs / rs.clamp(min=1e-12), torch.full_like(probs, 1.0 / probs.shape[-1]))
                sampled = torch.multinomial(probs, num_samples=1)
                argmax_t = torch.argmax(next_logits, dim=-1, keepdim=True)
                next_tokens = torch.where(greedy_mask.unsqueeze(1), argmax_t, sampled)
            elif temperature > 0.0:
                logits_scaled = next_logits / max(temperature, 0.1)
                probs = torch.softmax(logits_scaled, dim=-1)
                next_tokens = torch.multinomial(probs, num_samples=1)
            else:
                next_tokens = torch.argmax(next_logits, dim=-1, keepdim=True)

            chosen_lp = token_logprobs.gather(1, next_tokens).squeeze(1)
            seq_logprob = torch.where(finished, seq_logprob, seq_logprob + chosen_lp)
            next_tok_1d = torch.where(finished, torch.full_like(next_tokens.squeeze(1), pad_id), next_tokens.squeeze(1))
            generated = torch.cat([generated, next_tok_1d.unsqueeze(1)], dim=1)
            finished = finished | (next_tok_1d == eos_id)
            if bool(finished.all()):
                break

        return generated.view(B, num_samples, -1), seq_logprob.view(B, num_samples)

    def export_compact_fp16_state(self) -> Dict[str, Any]:
        if self.arch == "cross_mem_v3":
            assert self.ref_encoder is not None and self.core_decoder is not None
            self.core_decoder._rope = None
            return {
                "arch": "cross_mem_v3",
                "use_kmd_vernier": bool(self.mem_refiner.kmd_vernier is not None),
                "min_ref_retr_score": float(self.min_ref_retr_score),
                "mem_refiner": {
                    k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
                    for k, v in self.mem_refiner.state_dict().items()
                },
                "ref_encoder": {
                    k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
                    for k, v in self.ref_encoder.state_dict().items()
                },
                "core_decoder": {
                    k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
                    for k, v in self.core_decoder.state_dict().items()
                    if not k.startswith("_rope.")
                },
            }
        assert self.prefix_decoder is not None
        self.prefix_decoder.dec._rope = None
        return {
            "arch": "prefix_edit_v2",
            "use_kmd_vernier": bool(self.mem_refiner.kmd_vernier is not None),
            "min_ref_retr_score": float(self.min_ref_retr_score),
            "mem_refiner": {
                k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
                for k, v in self.mem_refiner.state_dict().items()
            },
            "prefix_decoder": {
                k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
                for k, v in self.prefix_decoder.state_dict().items()
                if not k.startswith("dec._rope.")
            },
        }

    def load_compact_state(self, payload: Dict[str, Any]) -> None:
        arch_p = str(payload.get("arch", "prefix_edit_v2"))
        has_kmd = bool(payload.get("use_kmd_vernier", False)) or any(
            k.startswith("kmd_vernier.") for k in payload.get("mem_refiner", {})
        )
        min_rs = payload.get("min_ref_retr_score", 0.36 if arch_p == "cross_mem_v3" else 0.0)
        self._configure_arch(arch=arch_p, use_kmd_vernier=has_kmd, min_ref_retr_score=float(min_rs))

        sd_ref = {k: (v.float() if v.is_floating_point() else v) for k, v in payload["mem_refiner"].items()}
        self.mem_refiner.load_state_dict(sd_ref, strict=True)
        if arch_p == "cross_mem_v3":
            assert self.ref_encoder is not None and self.core_decoder is not None
            sd_re = {k: (v.float() if v.is_floating_point() else v) for k, v in payload["ref_encoder"].items()}
            self.ref_encoder.load_state_dict(sd_re, strict=True)
            sd_cd = {
                k: (v.float() if v.is_floating_point() else v)
                for k, v in payload["core_decoder"].items()
                if not k.startswith("_rope.")
            }
            self.core_decoder._rope = None
            self.core_decoder.load_state_dict(sd_cd, strict=True)
        else:
            assert self.prefix_decoder is not None
            sd_dec = {
                k: (v.float() if v.is_floating_point() else v)
                for k, v in payload["prefix_decoder"].items()
                if not k.startswith("dec._rope.")
            }
            self.prefix_decoder.dec._rope = None
            self.prefix_decoder.load_state_dict(sd_dec, strict=False)


# ==============================================================================
# 5. Exact-Mass Biosynthetic Reaction Transduction (`Ref2Mol-BioEdit`)
# ==============================================================================
_BIOEDIT_ATTACH_FRAGS: Tuple[Tuple[float, str], ...] = (
    (14.015650, "C"),                                        # +CH2 (methylation)
    (15.994915, "O"),                                        # +O (hydroxylation)
    (17.990560, "F"),                                        # +F
    (27.994915, "C=O"),                                      # +CO (formylation)
    (28.031300, "CC"),                                       # +C2H4 (ethylation)
    (30.010565, "CO"),                                       # +CH2OH
    (30.010565, "OC"),                                       # +OCH3 (methoxylation on C-H)
    (33.961028, "Cl"),                                       # +Cl
    (42.010565, "C(=O)C"),                                   # +COCH2 (acetylation)
    (42.046950, "CCC"),                                      # +propyl
    (42.046950, "C(C)C"),                                    # +isopropyl
    (43.989829, "C(=O)O"),                                   # +CO2 (carboxylation)
    (44.026215, "CCO"),                                      # +hydroxyethyl
    (44.026215, "OCC"),                                      # +ethoxy
    (56.026215, "C(=O)CC"),                                  # +propionyl
    (58.005479, "C(=O)OC"),                                  # +COOCH3
    (58.005479, "OC(=O)C"),                                  # +acetoxy on C-H
    (68.062600, "CC=C(C)C"),                                 # +prenyl (3,3-dimethylallyl)
    (70.041865, "C(=O)C=C(C)C"),                             # +senecioyl
    (77.910511, "Br"),                                       # +Br
    (84.057515, "C(=O)CC(C)C"),                              # +isovaleryl
    (86.000394, "C(=O)CC(=O)O"),                             # +malonyl
    (132.042259, "C1OC(O)C(O)C1O"),                          # +pentofuranosyl
    (132.042259, "C1OCC(O)C(O)C1O"),                         # +pentopyranosyl
    (136.125201, "CC=C(C)CCC=C(C)C"),                        # +geranyl
    (146.057909, "C1OC(C)C(O)C(O)C1O"),                      # +rhamnosyl
    (146.036779, "C(=O)C=Cc1ccc(O)cc1"),                     # +coumaroyl
    (162.052823, "C1OC(CO)C(O)C(O)C1O"),                     # +hexosyl
    (162.031694, "C(=O)C=Cc1ccc(O)c(O)c1"),                  # +caffeoyl
    (176.032088, "C1OC(C(=O)O)C(O)C(O)C1O"),                 # +glucuronyl
    (176.047344, "C(=O)C=Cc1ccc(O)c(OC)c1"),                 # +feruloyl
)


def _bioedit_ik14_and_mw(mol: Chem.Mol) -> Optional[Tuple[str, str, float]]:
    try:
        Chem.SanitizeMol(mol)
        cs = Chem.MolToSmiles(mol, canonical=True)
        if not cs or "." in cs:
            return None
        m2 = Chem.MolFromSmiles(cs)
        if m2 is None:
            return None
        return cs, Chem.MolToInchiKey(m2)[:14], float(ExactMolWt(m2))
    except Exception:
        return None


def _attach_single_frag_ordered(
    mol: Chem.Mol,
    frag: Chem.Mol,
    out: Dict[str, Tuple[str, float]],
    target_nm: float,
    tol_da: float,
    max_cands: int,
) -> None:
    n_base = mol.GetNumAtoms()
    # Prioritize O/N/S sites and aromatic/ring sites before aliphatic chain CH2 sites
    sites = [
        ai for ai in range(n_base)
        if mol.GetAtomWithIdx(ai).GetTotalNumHs() > 0 and mol.GetAtomWithIdx(ai).GetAtomicNum() in (6, 7, 8, 16)
    ]
    sites.sort(key=lambda ai: (
        0 if mol.GetAtomWithIdx(ai).GetAtomicNum() in (8, 7, 16) else (1 if mol.GetAtomWithIdx(ai).IsInRing() else 2),
        ai,
    ))
    for ai in sites:
        if len(out) >= max_cands:
            break
        comb = Chem.RWMol(Chem.CombineMols(mol, frag))
        comb.AddBond(ai, n_base, Chem.BondType.SINGLE)
        res = _bioedit_ik14_and_mw(comb)
        if res is not None and abs(res[2] - target_nm) <= tol_da:
            out.setdefault(res[1], (res[0], res[2]))


def enumerate_biosynthetic_edits_v2(
    ref_smi: str,
    target_nm: float,
    tol_da: float = 0.0055,
    max_cands: int = 44,
) -> Dict[str, Tuple[str, float]]:
    """Exact-mass-gated 1-step & 2-step biosynthetic reaction mappings from `ref_smi` to `target_nm ± tol_da`."""
    out: Dict[str, Tuple[str, float]] = {}
    mol = Chem.MolFromSmiles(ref_smi)
    if mol is None:
        return out
    ref_mw = float(ExactMolWt(mol))
    dm = target_nm - ref_mw
    if abs(dm) < 1.48 or abs(dm) > 335.0:
        return out

    def _try_add(rw_mol: Chem.Mol) -> None:
        if len(out) >= max_cands:
            return
        res = _bioedit_ik14_and_mw(rw_mol)
        if res is not None and abs(res[2] - target_nm) <= tol_da:
            out.setdefault(res[1], (res[0], res[2]))

    if dm > 10.0:
        for f_dm, frag_smi in _BIOEDIT_ATTACH_FRAGS:
            if abs(dm - f_dm) <= 0.020:
                frag = Chem.MolFromSmiles(frag_smi)
                if frag is not None:
                    _attach_single_frag_ordered(mol, frag, out, target_nm, tol_da, max_cands)

        TWO_SITE = (
            (28.031300, "C", "C"),
            (31.989829, "O", "O"),
            (30.010565, "O", "C"),
            (44.026215, "OC", "C"),
            (46.005479, "OC", "O"),
            (60.021129, "OC", "OC"),
        )
        for f2_dm, s1, s2 in TWO_SITE:
            if abs(dm - f2_dm) <= 0.020 and len(out) < max_cands:
                f1, f2 = Chem.MolFromSmiles(s1), Chem.MolFromSmiles(s2)
                if f1 is None or f2 is None:
                    continue
                sites = [
                    ai for ai in range(mol.GetNumAtoms())
                    if mol.GetAtomWithIdx(ai).GetTotalNumHs() > 0 and mol.GetAtomWithIdx(ai).GetAtomicNum() in (8, 7, 6)
                ]
                sites.sort(key=lambda ai: (0 if mol.GetAtomWithIdx(ai).GetAtomicNum() in (8, 7) else 1, ai))
                inter_iks: Dict[str, Optional[Chem.Mol]] = {}
                for ai in sites[:12]:
                    comb1 = Chem.RWMol(Chem.CombineMols(mol, f1))
                    comb1.AddBond(ai, mol.GetNumAtoms(), Chem.BondType.SINGLE)
                    r1 = _bioedit_ik14_and_mw(comb1)
                    if r1 is not None and r1[1] not in inter_iks:
                        inter_iks[r1[1]] = Chem.MolFromSmiles(r1[0])
                for m_int in list(inter_iks.values())[:8]:
                    if m_int is not None and len(out) < max_cands:
                        _attach_single_frag_ordered(m_int, f2, out, target_nm, tol_da, max_cands)

    if dm < -1.0:
        cleaved_frags = []
        for b in mol.GetBonds():
            if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
                continue
            em = Chem.EditableMol(mol)
            em.RemoveBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx())
            for fm in Chem.GetMolFrags(em.GetMol(), asMols=True, sanitizeFrags=False):
                if fm.GetNumHeavyAtoms() >= 4:
                    res = _bioedit_ik14_and_mw(fm)
                    if res is not None:
                        if abs(res[2] - target_nm) <= tol_da:
                            out.setdefault(res[1], (res[0], res[2]))
                        elif -35.0 <= (target_nm - res[2]) <= 62.0:
                            cleaved_frags.append(res)
        seen_cf = set()
        for cf_smi, cf_ik, cf_mw in cleaved_frags:
            if cf_ik in seen_cf or len(out) >= max_cands:
                continue
            seen_cf.add(cf_ik)
            rem_dm = target_nm - cf_mw
            cf_mol = Chem.MolFromSmiles(cf_smi)
            if cf_mol is None:
                continue
            if rem_dm > 12.0:
                for f_dm, frag_smi in _BIOEDIT_ATTACH_FRAGS[:12]:
                    if abs(rem_dm - f_dm) <= 0.020:
                        frag = Chem.MolFromSmiles(frag_smi)
                        if frag is not None:
                            _attach_single_frag_ordered(cf_mol, frag, out, target_nm, tol_da, max_cands)
            elif rem_dm < -12.0:
                for b2 in cf_mol.GetBonds():
                    if b2.IsInRing() or b2.GetBondType() != Chem.BondType.SINGLE:
                        continue
                    em2 = Chem.EditableMol(cf_mol)
                    em2.RemoveBond(b2.GetBeginAtomIdx(), b2.GetEndAtomIdx())
                    for fm2 in Chem.GetMolFrags(em2.GetMol(), asMols=True, sanitizeFrags=False):
                        if fm2.GetNumHeavyAtoms() >= 4:
                            _try_add(fm2)

        if -85.0 <= dm <= -13.0:
            for ai in range(mol.GetNumAtoms()):
                at = mol.GetAtomWithIdx(ai)
                if at.GetDegree() == 1 and not at.IsInRing():
                    nb = at.GetNeighbors()[0]
                    bd = mol.GetBondBetweenAtoms(ai, nb.GetIdx())
                    if bd and bd.GetBondType() == Chem.BondType.SINGLE:
                        em = Chem.EditableMol(mol)
                        em.RemoveAtom(ai)
                        _try_add(em.GetMol())

    if abs(dm - 2.015650) <= 0.020:
        for b in mol.GetBonds():
            if b.GetBondType() == Chem.BondType.DOUBLE and not b.GetIsAromatic():
                rw = Chem.RWMol(mol)
                rw.GetBondBetweenAtoms(b.GetBeginAtomIdx(), b.GetEndAtomIdx()).SetBondType(Chem.BondType.SINGLE)
                _try_add(rw)
    if abs(dm + 2.015650) <= 0.020:
        for b in mol.GetBonds():
            if b.GetBondType() == Chem.BondType.SINGLE:
                u_a, v_a = b.GetBeginAtom(), b.GetEndAtom()
                if u_a.GetTotalNumHs() >= 1 and v_a.GetTotalNumHs() >= 1 and u_a.GetAtomicNum() in (6, 7, 8) and v_a.GetAtomicNum() in (6, 7, 8):
                    rw = Chem.RWMol(mol)
                    rw.GetBondBetweenAtoms(u_a.GetIdx(), v_a.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
                    _try_add(rw)

    if abs(abs(dm) - 13.979265) <= 0.025:
        if dm > 0:
            for ai in range(mol.GetNumAtoms()):
                at = mol.GetAtomWithIdx(ai)
                if at.GetAtomicNum() == 6 and at.GetTotalNumHs() >= 2:
                    rw = Chem.RWMol(mol)
                    oi = rw.AddAtom(Chem.Atom(8))
                    rw.AddBond(ai, oi, Chem.BondType.DOUBLE)
                    _try_add(rw)
        else:
            for ai in range(mol.GetNumAtoms()):
                at = mol.GetAtomWithIdx(ai)
                if at.GetAtomicNum() == 8 and at.GetDegree() == 1:
                    nb = at.GetNeighbors()[0]
                    bd = mol.GetBondBetweenAtoms(ai, nb.GetIdx())
                    if bd and bd.GetBondType() == Chem.BondType.DOUBLE and nb.GetAtomicNum() == 6:
                        em = Chem.EditableMol(mol)
                        em.RemoveAtom(ai)
                        _try_add(em.GetMol())

    if abs(abs(dm) - 1.979265) <= 0.022:
        t_from, t_to = (6, 8) if dm > 0 else (8, 6)
        for ai in range(mol.GetNumAtoms()):
            at = mol.GetAtomWithIdx(ai)
            if at.GetAtomicNum() == t_from and not at.GetIsAromatic() and at.GetDegree() in (1, 2):
                rw = Chem.RWMol(mol)
                rw.GetAtomWithIdx(ai).SetAtomicNum(t_to)
                _try_add(rw)

    if abs(dm - 18.010565) <= 0.020:
        for b in mol.GetBonds():
            if b.GetBondType() == Chem.BondType.SINGLE:
                u_a, v_a = b.GetBeginAtom(), b.GetEndAtom()
                for c_at, het_at in ((u_a, v_a), (v_a, u_a)):
                    if c_at.GetAtomicNum() == 6 and het_at.GetAtomicNum() in (8, 7):
                        has_co = any(
                            nb.GetAtomicNum() == 8 and mol.GetBondBetweenAtoms(c_at.GetIdx(), nb.GetIdx()).GetBondType() == Chem.BondType.DOUBLE
                            for nb in c_at.GetNeighbors() if nb.GetIdx() != het_at.GetIdx()
                        )
                        if has_co:
                            rw = Chem.RWMol(mol)
                            rw.RemoveBond(c_at.GetIdx(), het_at.GetIdx())
                            oi = rw.AddAtom(Chem.Atom(8))
                            rw.AddBond(c_at.GetIdx(), oi, Chem.BondType.SINGLE)
                            _try_add(rw)
            elif b.GetBondType() == Chem.BondType.DOUBLE and not b.GetIsAromatic():
                u_a, v_a = b.GetBeginAtom(), b.GetEndAtom()
                if u_a.GetAtomicNum() == 6 and v_a.GetAtomicNum() == 6:
                    for c_idx in (u_a.GetIdx(), v_a.GetIdx()):
                        rw = Chem.RWMol(mol)
                        rw.GetBondBetweenAtoms(u_a.GetIdx(), v_a.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                        oi = rw.AddAtom(Chem.Atom(8))
                        rw.AddBond(c_idx, oi, Chem.BondType.SINGLE)
                        _try_add(rw)
    if abs(dm + 18.010565) <= 0.020:
        for ai in range(mol.GetNumAtoms()):
            at = mol.GetAtomWithIdx(ai)
            if at.GetAtomicNum() == 8 and at.GetDegree() == 1 and at.GetTotalNumHs() == 1:
                c1 = at.GetNeighbors()[0]
                if c1.GetAtomicNum() == 6 and not c1.GetIsAromatic():
                    for c2 in c1.GetNeighbors():
                        if c2.GetIdx() != ai and c2.GetAtomicNum() == 6 and c2.GetTotalNumHs() >= 1:
                            b12 = mol.GetBondBetweenAtoms(c1.GetIdx(), c2.GetIdx())
                            if b12 and b12.GetBondType() == Chem.BondType.SINGLE:
                                rw = Chem.RWMol(mol)
                                rw.GetBondBetweenAtoms(c1.GetIdx(), c2.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
                                rw.RemoveAtom(ai)
                                _try_add(rw)
    return out


# ==============================================================================
# 6. True Forward Differential Molecular AVI (`ΔC2MS-AVI` + `ΔFormula` Stoichiometry)
# ==============================================================================
_AVI_ELEMS = (6, 1, 7, 8, 15, 16, 9, 17, 35, 53)


def _mol_avi_profile(smi: str) -> Optional[Tuple[Any, str, np.ndarray]]:
    if not smi:
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    try:
        sc = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        sc = ""
    cnt = np.zeros(len(_AVI_ELEMS), dtype=np.int32)
    emap = {z: i for i, z in enumerate(_AVI_ELEMS)}
    h_tot = 0
    for a in mol.GetAtoms():
        z = a.GetAtomicNum()
        if z in emap and z != 1:
            cnt[emap[z]] += 1
        h_tot += int(a.GetTotalNumHs())
    cnt[1] = h_tot
    return fp, sc, cnt


def stoichiometric_edit_coherence(cnt_cand: np.ndarray, cnt_ref: np.ndarray, dm: float) -> float:
    df = cnt_cand.astype(np.int32) - cnt_ref.astype(np.int32)
    heavy_df = np.concatenate([df[:1], df[2:]])
    hetero_df = df[2:]
    l1_heavy = int(np.abs(heavy_df).sum())
    if dm >= 0.0:
        wrong_sign_heavy = int(np.abs(np.minimum(heavy_df, 0)).sum())
    else:
        wrong_sign_heavy = int(np.abs(np.maximum(heavy_df, 0)).sum())
    hetero_types_changed = int(np.sum(hetero_df != 0))
    penalty = 0.55 * wrong_sign_heavy + 0.30 * max(0, hetero_types_changed - 2) + 0.06 * min(l1_heavy, 18)
    return float(math.exp(-penalty))


@torch.no_grad()
def _project_c2ms_sub_onto_probes(
    c2ms_net: DualLineGraphC2MSNet,
    jobs: List[Dict[str, Any]],
    device: torch.device,
    batch_size: int = 128,
    sigma_mz_da: float = 0.0085,
    tau_mz_da: float = 0.0200,
) -> List[np.ndarray]:
    """Runs `c2ms_net` on `jobs` and returns normalized predicted product-ion intensity `[P_i]` on each job's `obs_mz`."""
    if not jobs:
        return []
    c2ms_net.eval()
    out: List[Optional[np.ndarray]] = [None] * len(jobs)
    order = sorted(range(len(jobs)), key=lambda i: (int(jobs[i]["graph"]["n_frags"]), int(jobs[i]["graph"]["n_atoms"])))
    use_amp = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    shifts_t = torch.tensor(C2MS_H_SHIFTS, dtype=torch.float64, device=device) * _H_MASS

    for st in range(0, len(order), batch_size):
        b_idx = order[st : st + batch_size]
        batch = collate_c2ms_records([jobs[i] for i in b_idx])
        bg = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            log_q = c2ms_net(bg)
        with torch.amp.autocast("cuda", enabled=False):
            bsz, n_f, _, _ = log_q.shape
            r_tot = n_f * MAX_CARRIERS * N_H_SHIFTS
            q = torch.exp(log_q.float()).reshape(bsz, r_tot)
            chan_valid = bg["channel_valid"].reshape(bsz, r_tot)
            is_sub_chan = bg["is_sub"][:, :, None, None].expand(-1, -1, MAX_CARRIERS, N_H_SHIFTS).reshape(bsz, r_tot) & chan_valid
            q_sub = torch.where(is_sub_chan, q, torch.zeros_like(q))
            q_sub = q_sub / q_sub.sum(dim=1, keepdim=True).clamp(min=1e-6)

            frag_m = bg["frag_mass_f64"]
            carriers = torch.stack([bg["c0_mass_f64"], bg["c1_mass_f64"]], dim=-1)
            ion_mz = (frag_m[:, :, None, None] + carriers[:, None, :, None] + shifts_t[None, None, None, :]).reshape(bsz, r_tot)

            obs_mz = bg["obs_mz_f64"]
            obs_valid = bg["obs_valid"]
            dm = (ion_mz.unsqueeze(2) - obs_mz.unsqueeze(1)).abs().float()
            active = is_sub_chan.unsqueeze(2) & obs_valid.unsqueeze(1) & (dm <= tau_mz_da)
            wk = torch.where(active, torch.exp(-0.5 * (dm / sigma_mz_da) ** 2), torch.zeros_like(dm))
            wk = wk / wk.sum(dim=2, keepdim=True).clamp(min=1.0)
            p_hat = torch.bmm(q_sub.unsqueeze(1), wk).squeeze(1).cpu().numpy()
            obs_lens = obs_valid.sum(dim=1).cpu().tolist()
            for k_pos, orig_i in enumerate(b_idx):
                out[orig_i] = p_hat[k_pos, : int(obs_lens[k_pos])].astype(np.float64)
    return [x if x is not None else np.zeros(1, dtype=np.float64) for x in out]


@torch.no_grad()
def compute_pool_differential_avi(
    atlas: CompactReferenceAtlas,
    tok: SmilesTokenizer,
    b3_proto: SpectralSmilesTransformer,
    scaler: RobustFeatureScaler,
    pools: Dict[Any, Dict[str, dict]],
    spec_by_mol: Dict[Any, List[dict]],
    neutral_by_mol: Dict[Any, float],
    device: torch.device,
    extra_cands_by_mol: Optional[Dict[str, Dict[str, dict]]] = None,
    c2ms_v2_net: Optional[DualLineGraphC2MSNet] = None,
    c2ms_graph_cache: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
    top_k_refs: int = 4,
    anchor_transform_first: bool = False,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, Dict[str, float]]]]:
    """Retrieves Top-K non-isobaric reference analogs per molecule AND computes True Forward Differential AVI
    (`avi_score`, `avi_diff_c2ms`, `avi_diff_iso_z`, `avi_stoich`, `avi_tan_w`, `avi_scaf_hit`, `avi_ref_conf`).
    When `anchor_transform_first=True`, retrieves across up to 2 polarity groups (`top_k=14`, strictly `|Δm|>=1.50 Da`)
    and promotes biotransform-plausible (`ANCHor` / `P5`) analogs yielding exact-mass `BioEdit` products or `bio_res >= 0.60`.
    """
    mol_list = list(pools.keys())
    q_mols = []
    q_is_primary = []
    q_ion, q_nm, q_prec, q_feat, q_mzs, q_ints, q_adduct, q_ce = [], [], [], [], [], [], [], []

    for mk in mol_list:
        sps = spec_by_mol.get(mk, [])
        if not sps:
            continue
        nm_v = float(neutral_by_mol.get(mk, 300.0))
        by_pk: Dict[Tuple[int, int], List[dict]] = defaultdict(list)
        for s in sps:
            im_s = 1 if float(s.get("ion_mode", s["feat"][0] if "feat" in s else 1.0)) > 0.0 else -1
            pr_s = float(s["feat"][1]) if ("feat" in s and len(s["feat"]) >= 2) else float(s.get("prec", nm_v + (1.007276 if im_s > 0 else -1.007276)))
            by_pk[(im_s, int(round(pr_s * 5.0)))].append(s)
        sorted_pks = sorted(
            by_pk.items(),
            key=lambda kv: (len(kv[1]), int(str(kv[1][0].get("adduct", "")) in ("[M+H]+", "[M-H]-")), kv[0][0]),
            reverse=True,
        )
        # Primary group + optional opposite-polarity group when anchor_transform_first=True
        chosen_pks = [sorted_pks[0]]
        if anchor_transform_first:
            p0_sign = sorted_pks[0][0][0]
            for kv_alt in sorted_pks[1:]:
                if kv_alt[0][0] != p0_sign:
                    chosen_pks.append(kv_alt)
                    break

        for grp_rank, (pk_cur, use_s) in enumerate(chosen_pks):
            isign = pk_cur[0]
            m_l, i_l, f_l, ce_l = [], [], [], []
            adduct_str = str(use_s[0].get("adduct", "[M+H]+" if isign > 0 else "[M-H]-"))
            for s in use_s[:6]:
                mc_i, ic_i = cap_peaks_sorted(np.asarray(s["mz"]), np.asarray(s["it"]), max_peaks=64)
                m_l.append(mc_i.astype(np.float64))
                i_l.append(ic_i.astype(np.float64))
                if "feat" in s and len(s["feat"]) >= 8:
                    rf = np.asarray(s["feat"][:8], dtype=np.float32).copy()
                else:
                    pr = float(s.get("prec", nm_v + (1.007276 if isign > 0 else -1.007276)))
                    rf = np.array([1.0 if isign > 0 else 0.0, pr, 30.0, float(len(mc_i)), 0.0, 0.0, pr - nm_v, nm_v], dtype=np.float32)
                ce_v = float(s.get("ce_resolved", rf[2]))
                if not np.isfinite(ce_v) or ce_v <= 0:
                    ce_v = 30.0
                rf[2] = ce_v
                f_l.append(rf)
                ce_l.append(ce_v)
            if len(m_l) >= 2:
                mz_m, it_m = merge_molecule_peaks(m_l, i_l, merge_tol_da=0.006, max_peaks=64, min_rel_int=0.003)
                mz_m, it_m = cap_peaks_sorted(mz_m, it_m, max_peaks=64)
            else:
                mz_m, it_m = m_l[0].astype(np.float32), i_l[0].astype(np.float32)
            rf_m = np.mean(np.stack(f_l, axis=0), axis=0).astype(np.float32)
            q_mols.append(mk)
            q_is_primary.append(grp_rank == 0)
            q_ion.append(isign)
            q_nm.append(nm_v)
            q_prec.append(float(rf_m[1]))
            q_feat.append(rf_m)
            q_mzs.append(mz_m)
            q_ints.append(it_m)
            q_adduct.append(adduct_str)
            q_ce.append(float(np.median(ce_l)))

    eff_top_k = max(top_k_refs, 14) if anchor_transform_first else top_k_refs
    q_emb_128 = compute_b3_128d_queries(b3_proto, scaler, atlas.proj_128, q_feat, q_mzs, q_ints, device, bs=256)
    topk_all_queries = atlas.retrieve_top_k(
        np.asarray(q_ion, dtype=np.int8),
        np.asarray(q_nm, dtype=np.float32),
        np.asarray(q_prec, dtype=np.float32),
        q_mzs,
        q_ints,
        q_emb_128,
        top_k=eff_top_k,
        device=device,
    )

    # Consolidate primary (+ optional opposite-polarity) retrieved references per molecule
    prim_q_mols, prim_nm, prim_prec, prim_ion, prim_add, prim_ce, prim_mzs, prim_ints, topk_list = [], [], [], [], [], [], [], [], []
    by_mol_q: Dict[str, List[Tuple[bool, int, List[Dict[str, Any]]]]] = defaultdict(list)
    for qi, (mk, is_p, isign, r_list) in enumerate(zip(q_mols, q_is_primary, q_ion, topk_all_queries)):
        mk_s = str(mk)
        for r_d in r_list:
            r_d["ref_ion_sign"] = int(isign)
            r_d["ref_smiles"] = atlas.get_canonical_smiles(int(r_d["atlas_idx"]), tok)
        by_mol_q[mk_s].append((is_p, qi, r_list))

    seen_mols_prim = set()
    for qi, (mk, is_p) in enumerate(zip(q_mols, q_is_primary)):
        if not is_p or str(mk) in seen_mols_prim:
            continue
        seen_mols_prim.add(str(mk))
        mk_s = str(mk)
        nm_v = float(q_nm[qi])
        if not anchor_transform_first:
            merged_refs = topk_all_queries[qi][:top_k_refs]
        else:
            # Merge unique-uid references across primary & secondary polarity, keeping highest retr_score per uid
            uid_best: Dict[int, Dict[str, Any]] = {}
            pol_refs: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
            for _, _, r_list in by_mol_q[mk_s]:
                for r_d in r_list:
                    pol_refs[int(r_d["ref_ion_sign"])].append(r_d)
                    u = int(r_d["mol_uid"])
                    if u not in uid_best or float(r_d["retr_score"]) > float(uid_best[u]["retr_score"]):
                        uid_best[u] = dict(r_d)
            raw_union = sorted(uid_best.values(), key=lambda x: -float(x["retr_score"]))
            # ANCHor / P5 Transformable-First promotion among high-similarity non-isobaric analogs (|Δm| >= 1.50 Da):
            # Any analog within 0.14 of top-1 retr_score (and >= 0.27) whose |Δm| matches a canonical biotransformation
            # (`bio_res >= 0.60`) OR produces >= 1 exact-mass RDKit BioEdit product is promoted ahead of non-transformable gaps!
            top_sc0 = float(raw_union[0]["retr_score"]) if raw_union else 0.0
            trans_tier, plain_tier = [], []
            for idx_u, r_d in enumerate(raw_union[:14]):
                sc_u = float(r_d["retr_score"])
                has_edit = False
                if sc_u >= 0.26 and idx_u < 10 and nm_v > 40.0:
                    ed_probe = enumerate_biosynthetic_edits_v2(str(r_d["ref_smiles"]), nm_v, tol_da=0.0055, max_cands=8)
                    has_edit = len(ed_probe) > 0
                r_d["anchor_transformable"] = int(has_edit or float(r_d.get("bio_res", 0.0)) >= 0.60)
                if r_d["anchor_transformable"] and sc_u >= max(0.27, top_sc0 - 0.14):
                    trans_tier.append(r_d)
                else:
                    plain_tier.append(r_d)
            # Keep absolute top-1 if ultra-confident (retr_score >= 0.52), otherwise put transformable-first!
            if plain_tier and trans_tier and float(plain_tier[0]["retr_score"]) >= max(0.52, float(trans_tier[0]["retr_score"]) + 0.08):
                merged_refs = [plain_tier[0]] + trans_tier + plain_tier[1:]
            else:
                merged_refs = trans_tier + plain_tier
            merged_refs = merged_refs[:max(top_k_refs, 10)]
            for r_d in merged_refs:
                r_d["_pol_refs"] = dict(pol_refs)

        prim_q_mols.append(mk)
        prim_nm.append(nm_v)
        prim_prec.append(q_prec[qi])
        prim_ion.append(q_ion[qi])
        prim_add.append(q_adduct[qi])
        prim_ce.append(q_ce[qi])
        prim_mzs.append(q_mzs[qi])
        prim_ints.append(q_ints[qi])
        topk_list.append(merged_refs)

    q_mols, q_nm, q_prec, q_ion, q_adduct, q_ce, q_mzs, q_ints = (
        prim_q_mols, prim_nm, prim_prec, prim_ion, prim_add, prim_ce, prim_mzs, prim_ints
    )

    refs_by_mol: Dict[str, List[Dict[str, Any]]] = {}
    avi_by_mol: Dict[str, Dict[str, Dict[str, float]]] = {}
    prof_cache: Dict[str, Optional[Tuple[Any, str, np.ndarray]]] = {}
    g_cache = c2ms_graph_cache if c2ms_graph_cache is not None else {}

    def _get_prof(s: str):
        if s not in prof_cache:
            prof_cache[s] = _mol_avi_profile(s)
        return prof_cache[s]

    # Prepare optional forward Differential ΔC2MS-AVI jobs across Top-2 refs + all on-mass candidates
    diff_mol_specs: Dict[str, Dict[str, Any]] = {}
    c2ms_jobs: List[Dict[str, Any]] = []
    c2ms_job_keys: List[Tuple[str, str]] = []  # (mk_s, "__ref0__" / "__ref1__" / ik_s)

    for qi, (mk, nm_v, pr_v, isign, add_s, ce_v, mz_q, it_q, refs) in enumerate(
        zip(q_mols, q_nm, q_prec, q_ion, q_adduct, q_ce, q_mzs, q_ints, topk_list)
    ):
        mk_s = str(mk)
        for r_d in refs:
            if "ref_smiles" not in r_d:
                r_d["ref_smiles"] = atlas.get_canonical_smiles(int(r_d["atlas_idx"]), tok)
        refs_by_mol[mk_s] = refs
        avi_by_mol[mk_s] = {}
        if not refs:
            continue

        cand_smis: Dict[str, str] = {}
        for ik, e in pools[mk].items():
            mw = float(e.get("mass", 0.0))
            if nm_v <= 0.0 or abs(mw - nm_v) <= 0.05:
                cand_smis[str(ik)] = str(e.get("smiles", ""))
        if extra_cands_by_mol and mk_s in extra_cands_by_mol:
            for ik, e in extra_cands_by_mol[mk_s].items():
                if str(ik) not in cand_smis:
                    cand_smis[str(ik)] = str(e.get("smiles", ""))

        if c2ms_v2_net is not None and cand_smis and float(refs[0]["retr_score"]) >= 0.28:
            r0 = refs[0]
            a0 = int(r0["atlas_idx"])
            mz_r0 = np.asarray(atlas.mzs_list[a0], dtype=np.float64)
            it_r0 = np.asarray(atlas.ints_list[a0], dtype=np.float64)
            pr_r0 = float(r0["ref_prec"])
            dm0 = float(pr_v - pr_r0)

            mz_q64 = np.asarray(mz_q, dtype=np.float64)
            it_q64 = np.asarray(it_q, dtype=np.float64)
            q_prod = np.abs(mz_q64 - pr_v) > 1.50
            r_prod = np.abs(mz_r0 - pr_r0) > 1.50
            q_m_p = mz_q64[q_prod]
            q_w_p = np.sqrt(np.maximum(it_q64[q_prod], 1e-6))
            r_m_p = mz_r0[r_prod]
            r_w_p = np.sqrt(np.maximum(it_r0[r_prod], 1e-6))

            if len(q_m_p) >= 1 and len(r_m_p) >= 1:
                # Partition query product peaks into Conserved (|mz_q - mz_r|<=0.022) vs Shifted/Novel!
                d_cons = np.min(np.abs(q_m_p[:, None] - r_m_p[None, :]), axis=1)
                d_shft = np.min(np.abs((q_m_p - dm0)[:, None] - r_m_p[None, :]), axis=1)
                is_cons = d_cons <= 0.022
                is_shft = (~is_cons) & (d_shft <= 0.025)
                w_cons = np.where(is_cons, q_w_p, 0.0)
                w_shift = np.where(is_shft, 1.35 * q_w_p, np.where(~is_cons, 0.75 * q_w_p, 0.0))

                # Disappeared reference peaks (strong in S_ref, absent in S_query at same m/z)
                d_r_in_q = np.min(np.abs(r_m_p[:, None] - q_m_p[None, :]), axis=1)
                lost_mask = (d_r_in_q > 0.028) & (r_m_p >= 45.0)
                lost_mz = r_m_p[lost_mask][:24]
                lost_w = r_w_p[lost_mask][:24]

                probe_mz = np.concatenate([q_m_p, lost_mz])[:96]
                nq_probe = min(len(q_m_p), len(probe_mz))
                nl_probe = len(probe_mz) - nq_probe
                probe_p = np.ones(len(probe_mz), dtype=np.float32) / max(len(probe_mz), 1)

                r0_smi = str(r0["ref_smiles"])
                if r0_smi not in g_cache:
                    g_cache[r0_smi] = extract_c2ms_graph(
                        r0_smi, max_atoms=c2ms_v2_net.cfg.max_atoms, max_bonds=c2ms_v2_net.cfg.max_bonds, max_frags=c2ms_v2_net.cfg.max_frags
                    )
                g_r0 = g_cache.get(r0_smi)
                if g_r0 is not None:
                    diff_mol_specs[mk_s] = {
                        "nq": nq_probe,
                        "nl": nl_probe,
                        "w_cons": w_cons[:nq_probe],
                        "w_shift": w_shift[:nq_probe],
                        "w_lost": lost_w[:nl_probe],
                        "cand_smis": cand_smis,
                    }
                    c2ms_jobs.append({
                        "graph": g_r0,
                        "obs_mz": probe_mz,
                        "obs_p": probe_p,
                        "adduct": add_s,
                        "ion_mode": float(isign),
                        "prec_mz": pr_r0,
                        "ce_ev": ce_v,
                    })
                    c2ms_job_keys.append((mk_s, "__ref0__"))
                    for ik_s, csmi in cand_smis.items():
                        if csmi not in g_cache:
                            g_cache[csmi] = extract_c2ms_graph(
                                csmi, max_atoms=c2ms_v2_net.cfg.max_atoms, max_bonds=c2ms_v2_net.cfg.max_bonds, max_frags=c2ms_v2_net.cfg.max_frags
                            )
                        gc = g_cache.get(csmi)
                        if gc is not None:
                            c2ms_jobs.append({
                                "graph": gc,
                                "obs_mz": probe_mz,
                                "obs_p": probe_p,
                                "adduct": add_s,
                                "ion_mode": float(isign),
                                "prec_mz": pr_v,
                                "ce_ev": ce_v,
                            })
                            c2ms_job_keys.append((mk_s, ik_s))

    proj_map: Dict[Tuple[str, str], np.ndarray] = {}
    if c2ms_v2_net is not None and c2ms_jobs:
        proj_vecs = _project_c2ms_sub_onto_probes(c2ms_v2_net, c2ms_jobs, device, batch_size=128)
        for k_pair, vec in zip(c2ms_job_keys, proj_vecs):
            proj_map[k_pair] = vec

    for mk, nm_v in zip(q_mols, q_nm):
        mk_s = str(mk)
        refs = refs_by_mol.get(mk_s, [])
        if not refs:
            continue
        avi_m = avi_by_mol[mk_s]
        ref_profs = []
        for r_d in refs[:3]:
            pr = _get_prof(str(r_d.get("ref_smiles", "")))
            if pr is not None:
                ref_profs.append((r_d, pr[0], pr[1], pr[2]))
        if not ref_profs:
            continue

        top1_conf = float(ref_profs[0][0]["retr_score"])
        conf_gate = float(np.clip((top1_conf - 0.28) / 0.38, 0.0, 1.0))

        cand_smis = {}
        for ik, e in pools[mk].items():
            mw = float(e.get("mass", 0.0))
            if nm_v <= 0.0 or abs(mw - nm_v) <= 0.05:
                cand_smis[str(ik)] = str(e.get("smiles", ""))
        if extra_cands_by_mol and mk_s in extra_cands_by_mol:
            for ik, e in extra_cands_by_mol[mk_s].items():
                if str(ik) not in cand_smis:
                    cand_smis[str(ik)] = str(e.get("smiles", ""))

        d_spec = diff_mol_specs.get(mk_s)
        p_ref0 = proj_map.get((mk_s, "__ref0__")) if d_spec is not None else None
        w_sum = sum(max(float(r[0]["retr_score"]) - 0.22, 0.05) for r in ref_profs)
        by_form_key: Dict[str, List[str]] = defaultdict(list)

        for ik_s, c_smi in cand_smis.items():
            cp = _get_prof(c_smi)
            if cp is None:
                continue
            fp_c, sc_c, cnt_c = cp
            f_key = ",".join(str(int(x)) for x in cnt_c.tolist())
            by_form_key[f_key].append(ik_s)

            tan_w, tan_max, scaf_hit, stoich_best = 0.0, 0.0, 0.0, 0.0
            for r_d, fp_r, sc_r, cnt_r in ref_profs:
                w_r = max(float(r_d["retr_score"]) - 0.22, 0.05) / w_sum
                t_v = float(DataStructs.TanimotoSimilarity(fp_c, fp_r))
                tan_w += w_r * t_v
                if t_v > tan_max:
                    tan_max = t_v
                if sc_c and sc_r and sc_c == sc_r:
                    scaf_hit = max(scaf_hit, float(r_d["retr_score"]))
                st_v = stoichiometric_edit_coherence(cnt_c, cnt_r, nm_v - float(r_d["ref_nm"]))
                st_eff = st_v * (0.65 + 0.35 * float(r_d.get("bio_res", 0.0)))
                if st_eff > stoich_best:
                    stoich_best = st_eff

            cons_m, shift_g, lost_s, diff_c2ms = 0.0, 0.0, 0.0, 0.0
            p_cand = proj_map.get((mk_s, ik_s)) if p_ref0 is not None else None
            if p_ref0 is not None and p_cand is not None and d_spec is not None:
                nq = int(d_spec["nq"])
                nl = int(d_spec["nl"])
                wc = d_spec["w_cons"]
                ws = d_spec["w_shift"]
                wl = d_spec["w_lost"]
                sq_r_q = np.sqrt(np.maximum(p_ref0[:nq], 0.0))
                sq_c_q = np.sqrt(np.maximum(p_cand[:nq], 0.0))
                if float(wc.sum()) > 1e-6:
                    # Candidate preserves conserved peaks (especially those also predicted on SMILES_ref!)
                    target_cons = wc * (0.45 + 0.55 * np.minimum(1.0, sq_r_q * 3.0))
                    cons_m = float(np.sum(target_cons * np.minimum(1.0, sq_c_q * 2.5)) / max(float(target_cons.sum()), 1e-6))
                if float(ws.sum()) > 1e-6:
                    # Candidate gains fragment probability over SMILES_ref on +Δm-shifted & novel query peaks!
                    gain_q = np.maximum(0.0, sq_c_q - 0.85 * sq_r_q)
                    shift_g = float(np.clip(2.2 * np.sum(ws * gain_q) / max(float(ws.sum()), 1e-6), 0.0, 1.0))
                if nl > 0 and float(wl.sum()) > 1e-6:
                    sq_r_l = np.sqrt(np.maximum(p_ref0[nq : nq + nl], 0.0))
                    sq_c_l = np.sqrt(np.maximum(p_cand[nq : nq + nl], 0.0))
                    supp_l = np.maximum(0.0, sq_r_l - sq_c_l)
                    lost_s = float(np.clip(2.5 * np.sum(wl * supp_l) / max(float(wl.sum()), 1e-6), 0.0, 1.0))
                diff_c2ms = 0.35 * cons_m + 0.45 * shift_g + 0.20 * lost_s

            if p_ref0 is not None:
                avi_raw = 0.45 * diff_c2ms + 0.25 * tan_w + 0.15 * (1.0 if scaf_hit > 0.0 else 0.0) + 0.15 * stoich_best
            else:
                avi_raw = 0.48 * tan_w + 0.22 * tan_max + 0.16 * (1.0 if scaf_hit > 0.0 else 0.0) + 0.14 * stoich_best

            avi_m[ik_s] = {
                "avi_score": float(conf_gate * avi_raw),
                "avi_raw": float(avi_raw),
                "avi_diff_c2ms": float(conf_gate * diff_c2ms),
                "avi_diff_raw": float(diff_c2ms),
                "avi_diff_iso_z": 0.0,
                "avi_cons_match": float(cons_m),
                "avi_shift_gain": float(shift_g),
                "avi_lost_supp": float(lost_s),
                "avi_tan_w": float(tan_w),
                "avi_tan_max": float(tan_max),
                "avi_scaf_hit": float(1.0 if scaf_hit > 0.0 else 0.0),
                "avi_stoich": float(stoich_best),
                "avi_ref_conf": float(top1_conf),
            }

        # Within-formula Differential ΔC2MS-AVI isomer z-score (distinguishes positional isomers!)
        for ik_grp in by_form_key.values():
            if len(ik_grp) < 2:
                continue
            vals = np.array([avi_m[k]["avi_diff_raw"] for k in ik_grp], dtype=np.float64)
            mu = float(vals.mean())
            sd = max(float(vals.std()), 0.025)
            for k in ik_grp:
                avi_m[k]["avi_diff_iso_z"] = float(conf_gate * np.clip((avi_m[k]["avi_diff_raw"] - mu) / sd, -2.5, 2.5))

    return refs_by_mol, avi_by_mol


# ==============================================================================
# 7. Hybrid Prefix-Edit Rollouts + BioEdit + Reference-Conditioned Teacher-Forcing
# ==============================================================================
@torch.no_grad()
def score_and_augment_pools_with_backbone6(
    b6_net: Backbone6Ref2MolNet,
    atlas: CompactReferenceAtlas,
    tok: SmilesTokenizer,
    scaler: RobustFeatureScaler,
    pools: Dict[Any, Dict[str, dict]],
    spec_by_mol: Dict[Any, List[dict]],
    neutral_by_mol: Dict[Any, float],
    device: torch.device,
    refs_by_mol: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    samples_per_spec_ref1: int = 18,
    samples_per_spec_ref2: int = 10,
    samples_per_spec_ref3: int = 6,
    merged_samples_ref1: int = 12,
    merged_samples_ref2: int = 8,
    merged_samples_ref3: int = 4,
    enable_bioedit: bool = True,
    bioedit_max_per_mol: int = 36,
    tf_top_k: int = 84,
    max_peaks: int = 128,
    clean_multipol: bool = False,
    bioedit_ref_cap: int = 4,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Multi-Hypothesis Reference-to-Molecule Transduction:
      1. Neural Causal Prefix-Edit rollouts conditioned on `(ref_1, ref_2, ref_3)` + `Δ(S_query, S_ref)`.
      2. Exact-mass Biosynthetic Reaction Transduction (`Ref2Mol-BioEdit`) over Top-K retrieved analogs.
      3. Reference-Conditioned Prefix-Edit Teacher-Forcing (`b6_tf_prob`, `b6_tf_mlp`) across pool + all Ref2Mol candidates.
    """
    b6_net.eval()
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(device)[0] >= 8) else torch.float16

    if refs_by_mol is None:
        refs_by_mol, _ = compute_pool_differential_avi(
            atlas, tok, b6_net.b3_encoder, scaler, pools, spec_by_mol, neutral_by_mol, device,
            anchor_transform_first=(bioedit_ref_cap > 4),
        )

    mol_list = list(pools.keys())
    spec_entries_by_mol: Dict[Any, Tuple[List[Dict[str, Any]], np.ndarray]] = {}
    all_jobs = []

    for mk in mol_list:
        raw_sps = spec_by_mol.get(mk, [])
        if not raw_sps:
            continue
        nm_m = float(neutral_by_mol.get(mk, 300.0))
        items, weights = [], []
        if not clean_multipol:
            sibs_by_pol: Dict[int, List[Tuple[np.ndarray, np.ndarray, float]]] = {1: [], -1: []}
            clean_raw = []
            for sp in raw_sps:
                mz_c, it_c = cap_peaks_sorted(np.asarray(sp["mz"]), np.asarray(sp["it"]), max_peaks=max_peaks)
                ce_v = float(sp.get("ce_resolved", sp["feat"][2] if "feat" in sp else 30.0))
                if not np.isfinite(ce_v) or ce_v <= 0:
                    ce_v = 30.0
                im = 1.0 if float(sp.get("ion_mode", sp["feat"][0] if "feat" in sp else 1.0)) > 0.0 else -1.0
                if "feat" in sp and len(sp["feat"]) >= 8:
                    rf = np.asarray(sp["feat"][:8], dtype=np.float32).copy()
                    rf[2] = ce_v
                else:
                    pr_m = float(sp.get("prec", nm_m + (1.007276 if im > 0 else -1.007276)))
                    rf = np.array([1.0 if im > 0 else 0.0, pr_m, ce_v, float(len(mz_c)), 0.0, 0.0, pr_m - nm_m, nm_m], dtype=np.float32)
                pol = 1 if im > 0 else -1
                mz64, it64 = mz_c.astype(np.float64), it_c.astype(np.float64)
                clean_raw.append((mz64, it64, rf, pol))
                sibs_by_pol[pol].append((mz64, it64, ce_v))

            for mz_c, it_c, rf, pol in clean_raw:
                sibs = sibs_by_pol[pol]
                p_sp = prepare_b4_spectrum_and_f1234(mz_c, it_c, rf, scaler, sibling_specs=sibs if len(sibs) >= 2 else None, max_peaks=max_peaks)
                p_sp["prec_mz"] = float(rf[1])
                p_sp["nm"] = nm_m
                p_sp["ion_sign"] = pol
                items.append(p_sp)
                weights.append(1.0)

            if len(clean_raw) >= 2 and (merged_samples_ref1 + merged_samples_ref2 + merged_samples_ref3) > 0:
                dom_pol = 1 if len(sibs_by_pol[1]) >= len(sibs_by_pol[-1]) else -1
                hom_rows = [(m, i, rf) for (m, i, rf, p) in clean_raw if p == dom_pol and len(m) > 0]
                if len(hom_rows) >= 2:
                    m_mer, i_mer = merge_molecule_peaks([x[0] for x in hom_rows], [x[1] for x in hom_rows], merge_tol_da=0.005, max_peaks=max_peaks, min_rel_int=0.002)
                    if len(m_mer) >= 4:
                        rf_mer = np.mean(np.stack([x[2] for x in hom_rows], axis=0), axis=0).astype(np.float32)
                        sibs = sibs_by_pol[dom_pol]
                        p_mer = prepare_b4_spectrum_and_f1234(m_mer, i_mer, rf_mer, scaler, sibling_specs=sibs, max_peaks=max_peaks)
                        p_mer["prec_mz"] = float(rf_mer[1])
                        p_mer["nm"] = nm_m
                        p_mer["ion_sign"] = dom_pol
                        p_mer["is_merged"] = True
                        items.append(p_mer)
                        weights.append(0.35)
        else:
            sibs_by_pkey: Dict[Tuple[int, int], List[Tuple[np.ndarray, np.ndarray, float]]] = {}
            rows_by_pkey: Dict[Tuple[int, int], List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
            clean_raw_pk = []
            for sp in raw_sps:
                mz_c, it_c = cap_peaks_sorted(np.asarray(sp["mz"]), np.asarray(sp["it"]), max_peaks=max_peaks)
                ce_v = float(sp.get("ce_resolved", sp["feat"][2] if "feat" in sp else 30.0))
                if not np.isfinite(ce_v) or ce_v <= 0:
                    ce_v = 30.0
                im = 1.0 if float(sp.get("ion_mode", sp["feat"][0] if "feat" in sp else 1.0)) > 0.0 else -1.0
                if "feat" in sp and len(sp["feat"]) >= 8:
                    rf = np.asarray(sp["feat"][:8], dtype=np.float32).copy()
                    rf[2] = ce_v
                else:
                    pr_m = float(sp.get("prec", nm_m + (1.007276 if im > 0 else -1.007276)))
                    rf = np.array([1.0 if im > 0 else 0.0, pr_m, ce_v, float(len(mz_c)), 0.0, 0.0, pr_m - nm_m, nm_m], dtype=np.float32)
                pol = 1 if im > 0 else -1
                pk = (pol, int(round(float(rf[1]) * 5.0)))
                mz64, it64 = mz_c.astype(np.float64), it_c.astype(np.float64)
                clean_raw_pk.append((mz64, it64, rf, pk))
                sibs_by_pkey.setdefault(pk, []).append((mz64, it64, ce_v))
                if len(mz64) > 0:
                    rows_by_pkey.setdefault(pk, []).append((mz64, it64, rf))

            for mz_c, it_c, rf, pk in clean_raw_pk:
                sibs = sibs_by_pkey[pk]
                p_sp = prepare_b4_spectrum_and_f1234(mz_c, it_c, rf, scaler, sibling_specs=sibs if len(sibs) >= 2 else None, max_peaks=max_peaks)
                p_sp["prec_mz"] = float(rf[1])
                p_sp["nm"] = nm_m
                p_sp["ion_sign"] = pk[0]
                items.append(p_sp)
                weights.append(1.0)

            if len(clean_raw_pk) >= 2 and (merged_samples_ref1 + merged_samples_ref2 + merged_samples_ref3) > 0:
                ranked_grps = sorted(
                    [(pk, grp) for pk, grp in rows_by_pkey.items() if len(grp) >= 2],
                    key=lambda x: (-len(x[1]), -x[0][0]),
                )[:2]
                for pk, hom_rows in ranked_grps:
                    m_mer, i_mer = merge_molecule_peaks([x[0] for x in hom_rows], [x[1] for x in hom_rows], merge_tol_da=0.005, max_peaks=max_peaks, min_rel_int=0.002)
                    if len(m_mer) >= 4:
                        rf_mer = np.mean(np.stack([x[2] for x in hom_rows], axis=0), axis=0).astype(np.float32)
                        sibs = sibs_by_pkey[pk]
                        p_mer = prepare_b4_spectrum_and_f1234(m_mer, i_mer, rf_mer, scaler, sibling_specs=sibs, max_peaks=max_peaks)
                        p_mer["prec_mz"] = float(rf_mer[1])
                        p_mer["nm"] = nm_m
                        p_mer["ion_sign"] = pk[0]
                        p_mer["is_merged"] = True
                        items.append(p_mer)
                        weights.append(0.35)

        w_arr = np.asarray(weights, dtype=np.float64)
        w_arr /= max(w_arr.sum(), 1e-9)
        spec_entries_by_mol[mk] = (items, w_arr)

        refs_m = refs_by_mol.get(str(mk), [])
        pol_ref_lookup = refs_m[0].get("_pol_refs") if (clean_multipol and refs_m and isinstance(refs_m[0], dict)) else None
        min_rs = float(getattr(b6_net, "min_ref_retr_score", 0.0))

        for s_idx, it_d in enumerate(items):
            # When clean_multipol + dual-polarity refs exist, match scan polarity so mz_q and mz_r share ion polarity!
            sp_pol = int(it_d.get("ion_sign", 1))
            active_refs = refs_m
            if pol_ref_lookup and sp_pol in pol_ref_lookup and len(pol_ref_lookup[sp_pol]) >= 1:
                same_pol_uids = {int(x["mol_uid"]) for x in pol_ref_lookup[sp_pol]}
                pol_ordered = [r for r in refs_m if int(r["mol_uid"]) in same_pol_uids]
                if pol_ordered:
                    active_refs = pol_ordered + [r for r in refs_m if int(r["mol_uid"]) not in same_pol_uids]
            ref1 = active_refs[0] if len(active_refs) >= 1 else None
            ref2 = active_refs[1] if len(active_refs) >= 2 else None
            ref3 = active_refs[2] if len(active_refs) >= 3 else None

            is_mer = bool(it_d.get("is_merged", False))
            ns1 = merged_samples_ref1 if is_mer else samples_per_spec_ref1
            ns2 = merged_samples_ref2 if is_mer else samples_per_spec_ref2
            ns3 = merged_samples_ref3 if is_mer else samples_per_spec_ref3
            vw = 0.35 if is_mer else 1.0

            dpk1, dgl1, rtids1, href1 = compute_ref_delta_features(
                it_d["mzs"], it_d["ints"], it_d["prec_mz"], nm_m, atlas, ref1, min_retr_score=min_rs
            )
            all_jobs.append((mk, s_idx, 0, ns1, vw, it_d, dpk1, dgl1, rtids1, href1))

            if ns2 > 0 and ref2 is not None:
                dpk2, dgl2, rtids2, href2 = compute_ref_delta_features(
                    it_d["mzs"], it_d["ints"], it_d["prec_mz"], nm_m, atlas, ref2, min_retr_score=min_rs
                )
                all_jobs.append((mk, s_idx, 1, ns2, 0.85 * vw, it_d, dpk2, dgl2, rtids2, href2))

            if ns3 > 0 and ref3 is not None:
                dpk3, dgl3, rtids3, href3 = compute_ref_delta_features(
                    it_d["mzs"], it_d["ints"], it_d["prec_mz"], nm_m, atlas, ref3, min_retr_score=min_rs
                )
                all_jobs.append((mk, s_idx, 2, ns3, 0.72 * vw, it_d, dpk3, dgl3, rtids3, href3))

    tf_mem_by_job: Dict[Tuple[Any, int], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    out_mol_data: Dict[str, Dict[str, Dict[str, float]]] = {str(mk): {} for mk in mol_list}

    bs_enc = 32
    for st in range(0, len(all_jobs), bs_enc):
        chunk = all_jobs[st : st + bs_enc]
        B = len(chunk)
        max_k = max(len(x[5]["mzs"]) for x in chunk)
        max_r = max(max(len(x[8]), 1) for x in chunk)
        max_ns = max(x[3] for x in chunk)

        feat_t = torch.from_numpy(np.stack([x[5]["feat"] for x in chunk])).to(device)
        sg6_np = np.stack([np.concatenate([x[5]["spec_glob"], x[7]], axis=0) for x in chunk]).astype(np.float32)
        mzs_np = np.zeros((B, max_k), dtype=np.float32)
        ints_np = np.zeros((B, max_k), dtype=np.float32)
        pf6_np = np.zeros((B, max_k, B6_PEAK_DIM), dtype=np.float32)
        lens_np = np.zeros(B, dtype=np.int64)
        rids_np = np.full((B, max_r), tok.pad_idx, dtype=np.int64)
        rpad_np = np.ones((B, max_r), dtype=np.bool_)
        href_np = np.zeros(B, dtype=np.bool_)

        for bi, (_, _, _, _, _, it_d, dpk, _, rtids, href) in enumerate(chunk):
            k = len(it_d["mzs"])
            lens_np[bi] = k
            mzs_np[bi, :k] = it_d["mzs"]
            ints_np[bi, :k] = it_d["ints"]
            pf6_np[bi, :k, :B4_PEAK_F1234_DIM] = it_d["peak_f1234"]
            pf6_np[bi, :k, B4_PEAK_F1234_DIM:] = dpk
            lr = len(rtids)
            if lr > 0:
                rids_np[bi, :lr] = rtids
                rpad_np[bi, :lr] = False
            href_np[bi] = href

        rids_t = torch.from_numpy(rids_np).to(device)
        rpad_t = torch.from_numpy(rpad_np).to(device)
        href_t = torch.from_numpy(href_np).to(device)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            mem_b, mask_b, dgl_b = b6_net.encode_spec_memory(
                feat_t,
                torch.from_numpy(mzs_np).to(device),
                torch.from_numpy(ints_np).to(device),
                torch.from_numpy(lens_np).to(device),
                torch.from_numpy(sg6_np).to(device),
                torch.from_numpy(pf6_np).to(device),
            )
            if max_ns > 0:
                gen_ids, gen_lp = b6_net.sample_prefix_edit(
                    mem_b, mask_b, rids_t, rpad_t, dgl_b, href_t,
                    num_samples=max_ns, max_len=148, temperature=0.80, top_p=0.92, use_mt=True,
                )
            else:
                gen_ids, gen_lp = None, None

        n_pr = b6_net.b3_encoder.n_prec_tokens
        for bi, (mk, s_idx, hyp_idx, keep_ns, vw, _, _, _, rtids, _) in enumerate(chunk):
            if hyp_idx == 0:
                k_i = int(lens_np[bi])
                lr_i = max(len(rtids), 1)
                tf_mem_by_job[(mk, s_idx)] = (
                    mem_b[bi : bi + 1, : n_pr + k_i, :].detach().cpu(),
                    mask_b[bi : bi + 1, : n_pr + k_i].detach().cpu(),
                    rids_t[bi : bi + 1, :lr_i].detach().cpu(),
                    rpad_t[bi : bi + 1, :lr_i].detach().cpu(),
                    dgl_b[bi : bi + 1].detach().cpu(),
                    href_t[bi : bi + 1].detach().cpu(),
                )
            if gen_ids is not None and keep_ns > 0:
                nm_target = float(neutral_by_mol.get(mk, 0.0))
                row_s = gen_ids[bi, :keep_ns].cpu().tolist()
                row_lp = gen_lp[bi, :keep_ns].cpu().tolist()
                m_dict = out_mol_data[str(mk)]
                for tids, lp_v in zip(row_s, row_lp):
                    raw_s = tok.decode(tids)
                    parsed = parse_valid_generated_smiles(raw_s)
                    if parsed is None:
                        continue
                    c_smi, ik14, mw, _ = parsed
                    if nm_target > 0.0 and abs(mw - nm_target) > 0.05:
                        continue
                    rec = m_dict.setdefault(ik14, {
                        "smiles": c_smi,
                        "mass": mw,
                        "b6_votes": 0.0,
                        "b6_neural_votes": 0.0,
                        "bioedit_support": 0.0,
                        "bioedit_spec": 0.0,
                        "b6_best_prob": 0.0,
                        "b6_tf_prob": 0.0,
                        "b6_tf_mlp": -20.0,
                        "is_new_from_b6": int(ik14 not in pools[mk]),
                    })
                    rec["b6_neural_votes"] += vw
                    rec["b6_votes"] += vw
                    rec["b6_best_prob"] = max(rec["b6_best_prob"], float(math.exp(max(lp_v, -40.0))))

    # Deterministic exact-mass Biosynthetic Reaction Transduction (`Ref2Mol-BioEdit`) over Top-4 retrieved analogs
    if enable_bioedit and bioedit_max_per_mol > 0:
        for mk in mol_list:
            nm_t = float(neutral_by_mol.get(mk, 0.0))
            if nm_t <= 40.0:
                continue
            mk_s = str(mk)
            refs_m = refs_by_mol.get(mk_s, [])
            if not refs_m:
                continue
            bio_acc: Dict[str, Tuple[str, float, float, float]] = {}  # ik -> (smi, mw, sup, max_spec)
            for r_rank, r_d in enumerate(refs_m[:max(1, int(bioedit_ref_cap))]):
                sc_r = float(r_d.get("retr_score", 0.0))
                if sc_r < 0.25:
                    continue
                rsmi = str(r_d.get("ref_smiles") or atlas.get_canonical_smiles(int(r_d["atlas_idx"]), tok))
                if not rsmi:
                    continue
                edits = enumerate_biosynthetic_edits_v2(rsmi, nm_t, tol_da=0.0055, max_cands=44)
                if not edits:
                    continue
                spec_r = 1.0 / math.sqrt(max(float(len(edits)), 1.0))
                rank_decay = 1.0 if r_rank == 0 else (0.85 if r_rank == 1 else (0.72 if r_rank == 2 else (0.60 if r_rank == 3 else 0.60 * (0.88 ** (r_rank - 3)))))
                sup_inc = sc_r * spec_r * rank_decay
                for ik_e, (smi_e, mw_e) in edits.items():
                    if ik_e in bio_acc:
                        old_s, old_m, old_sup, old_sp = bio_acc[ik_e]
                        bio_acc[ik_e] = (old_s, old_m, old_sup + sup_inc, max(old_sp, spec_r))
                    else:
                        bio_acc[ik_e] = (smi_e, mw_e, sup_inc, spec_r)

            if bio_acc:
                m_dict = out_mol_data[mk_s]
                sorted_bio = sorted(bio_acc.items(), key=lambda kv: (-kv[1][2], -kv[1][3], kv[0]))[:bioedit_max_per_mol]
                for ik_e, (smi_e, mw_e, sup_v, sp_v) in sorted_bio:
                    rec = m_dict.setdefault(ik_e, {
                        "smiles": smi_e,
                        "mass": float(mw_e),
                        "b6_votes": 0.0,
                        "b6_neural_votes": 0.0,
                        "bioedit_support": 0.0,
                        "bioedit_spec": 0.0,
                        "b6_best_prob": 0.0,
                        "b6_tf_prob": 0.0,
                        "b6_tf_mlp": -20.0,
                        "is_new_from_b6": int(ik_e not in pools[mk]),
                    })
                    rec["bioedit_support"] = max(float(rec.get("bioedit_support", 0.0)), float(sup_v))
                    rec["bioedit_spec"] = max(float(rec.get("bioedit_spec", 0.0)), float(sp_v))
                    rec["b6_votes"] = float(rec.get("b6_neural_votes", 0.0)) + 2.2 * float(rec["bioedit_support"])

    # Reference-Conditioned Prefix-Edit Teacher-Forced Rescoring!
    core_smi_cache: Dict[str, Optional[Tuple[List[int], List[int]]]] = {}

    def _get_core_pair(c_smi: str):
        if c_smi in core_smi_cache:
            return core_smi_cache[c_smi]
        try:
            cr = canonical_to_core_rooted_smiles(c_smi)
            tks = tok.tokenize(cr)
            if not tks or len(tks) > 158 or any(t not in tok.token_to_id for t in tks):
                core_smi_cache[c_smi] = None
                return None
            ids = [tok.token_to_id[t] for t in tks]
            core_smi_cache[c_smi] = ([tok.bos_idx] + ids, ids + [tok.eos_idx])
            return core_smi_cache[c_smi]
        except Exception:
            core_smi_cache[c_smi] = None
            return None

    for mk in mol_list:
        if mk not in spec_entries_by_mol:
            continue
        _, sp_weights = spec_entries_by_mol[mk]
        nm_t = float(neutral_by_mol.get(mk, 0.0))
        pool = pools[mk]
        m_dict = out_mol_data[str(mk)]

        cand_items: List[Tuple[str, str, float]] = []
        for ik, e in pool.items():
            mw = float(e.get("mass", 0.0))
            if nm_t <= 0.0 or abs(mw - nm_t) <= 0.05:
                prio = float(e.get("votes", 0.0)) + 5.0 * float(e.get("tf_prob_mean", 0.0)) + float(e.get("c2ms_combo", 0.0))
                cand_items.append((str(ik), str(e.get("smiles", "")), prio))
        cand_items.sort(key=lambda x: -x[2])
        cand_items = cand_items[:tf_top_k]
        seen_iks = {x[0] for x in cand_items}
        for ik_b6, r_b6 in m_dict.items():
            if ik_b6 not in seen_iks:
                cand_items.append((ik_b6, str(r_b6["smiles"]), 0.0))

        valid_cands = []
        for ik_s, c_smi, _ in cand_items:
            pair = _get_core_pair(c_smi)
            if pair is not None:
                valid_cands.append((ik_s, c_smi, pair[0], pair[1]))
        if not valid_cands:
            continue

        C = len(valid_cands)
        max_t = max(len(x[2]) for x in valid_cands)
        tin_np = np.full((C, max_t), tok.pad_idx, dtype=np.int64)
        tout_np = np.full((C, max_t), tok.pad_idx, dtype=np.int64)
        tok_cnt = np.zeros(C, dtype=np.float64)
        for ci, (_, _, tin, tout) in enumerate(valid_cands):
            lt = len(tin)
            tin_np[ci, :lt] = tin
            tout_np[ci, :lt] = tout
            tok_cnt[ci] = float(lt)

        tin_gpu = torch.from_numpy(tin_np).to(device)
        tout_gpu = torch.from_numpy(tout_np).to(device)
        valid_tgt = tout_gpu != tok.pad_idx
        prob_acc = np.zeros(C, dtype=np.float64)
        mlp_acc = np.zeros(C, dtype=np.float64)

        for s_idx, w_sp in enumerate(sp_weights):
            mem_c, mask_c, rids_c, rpad_c, dgl_c, href_c = tf_mem_by_job[(mk, s_idx)]
            seq_lps = np.zeros(C, dtype=np.float64)
            if b6_net.arch == "cross_mem_v3":
                assert b6_net.ref_encoder is not None and b6_net.core_decoder is not None
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    ref_m1, ref_p1 = b6_net.ref_encoder(
                        b6_net.core_decoder.tok_emb,
                        rids_c.to(device),
                        rpad_c.to(device),
                        dgl_c.to(device),
                        href_c.to(device),
                    )
                    mem_ext_1 = torch.cat([mem_c.to(device), ref_m1], dim=1)
                    mask_ext_1 = torch.cat([mask_c.to(device), ref_p1], dim=1)
                for c0 in range(0, C, 64):
                    c1 = min(C, c0 + 64)
                    cb = c1 - c0
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        logits = b6_net.core_decoder(
                            tin_gpu[c0:c1],
                            mem=mem_ext_1.expand(cb, -1, -1),
                            mem_pad=mask_ext_1.expand(cb, -1),
                        )
                    lps = F.log_softmax(logits.float(), dim=-1)
                    tok_lp = lps.gather(2, tout_gpu[c0:c1].unsqueeze(-1)).squeeze(-1)
                    tok_lp = torch.where(valid_tgt[c0:c1], tok_lp, torch.zeros_like(tok_lp))
                    seq_lps[c0:c1] = tok_lp.sum(dim=1).cpu().numpy()
            else:
                assert b6_net.prefix_decoder is not None
                mem_s = mem_c.to(device).expand(C, -1, -1)
                mask_s = mask_c.to(device).expand(C, -1)
                rids_s = rids_c.to(device).expand(C, -1)
                rpad_s = rpad_c.to(device).expand(C, -1)
                dgl_s = dgl_c.to(device).expand(C, -1)
                href_s = href_c.to(device).expand(C)
                for c0 in range(0, C, 64):
                    c1 = min(C, c0 + 64)
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        logits = b6_net.prefix_decoder(
                            tin_gpu[c0:c1], mem_s[c0:c1], mask_s[c0:c1],
                            rids_s[c0:c1], rpad_s[c0:c1], dgl_s[c0:c1], href_s[c0:c1],
                        )
                    lps = F.log_softmax(logits.float(), dim=-1)
                    tok_lp = lps.gather(2, tout_gpu[c0:c1].unsqueeze(-1)).squeeze(-1)
                    tok_lp = torch.where(valid_tgt[c0:c1], tok_lp, torch.zeros_like(tok_lp))
                    seq_lps[c0:c1] = tok_lp.sum(dim=1).cpu().numpy()
            prob_acc += w_sp * np.exp(np.clip(seq_lps, -50.0, 0.0))
            mlp_acc += w_sp * (seq_lps / np.maximum(tok_cnt, 1.0))

        for ci, (ik_s, c_smi, _, _) in enumerate(valid_cands):
            rec = m_dict.setdefault(ik_s, {
                "smiles": c_smi,
                "mass": float(pool[ik_s].get("mass", nm_t)) if ik_s in pool else nm_t,
                "b6_votes": 0.0,
                "b6_neural_votes": 0.0,
                "bioedit_support": 0.0,
                "bioedit_spec": 0.0,
                "b6_best_prob": 0.0,
                "b6_tf_prob": 0.0,
                "b6_tf_mlp": -20.0,
                "is_new_from_b6": int(ik_s not in pool),
            })
            rec["b6_tf_prob"] = float(prob_acc[ci])
            rec["b6_tf_mlp"] = float(mlp_acc[ci])
            if float(rec["b6_best_prob"]) <= 0.0 and float(rec["bioedit_support"]) > 0.0:
                rec["b6_best_prob"] = float(prob_acc[ci])

    return out_mol_data


# ==============================================================================
# 8. Datasets, Collation & Leak-Free Two-Stage Trainer (Prefix-Edit SFT+SWA + RLVR)
# ==============================================================================
def _worker_core_tok_b6(args: Tuple[str, Dict[str, int], int]) -> Tuple[str, Optional[List[int]]]:
    smi, token_to_id, max_tok = args
    try:
        cr = canonical_to_core_rooted_smiles(smi)
        tok = SmilesTokenizer(token_to_id)
        tks = tok.tokenize(cr)
        if not tks or len(tks) > max_tok or any(t not in token_to_id for t in tks):
            return smi, None
        return smi, [token_to_id[t] for t in tks]
    except Exception:
        return smi, None


def _worker_prep_b6_specs(args) -> List[Tuple[int, Dict[str, Any]]]:
    raw_rows, median, scale, clip, max_peaks, min_rel, min_keep = args
    scaler = RobustFeatureScaler(median=median, scale=scale, clip=clip)
    sibs_by_pol: Dict[int, List[Tuple[np.ndarray, np.ndarray, float]]] = {1: [], -1: []}
    for _, mz, it, rf in raw_rows:
        pol = 1 if float(rf[0]) > 0.5 else -1
        sibs_by_pol[pol].append((mz, it, float(rf[2])))
    out = []
    for r_id, mz, it, rf in raw_rows:
        pol = 1 if float(rf[0]) > 0.5 else -1
        sibs = sibs_by_pol[pol]
        sp = prepare_b4_spectrum_and_f1234(
            mz, it, rf, scaler,
            sibling_specs=sibs if len(sibs) >= 2 else None,
            max_peaks=max_peaks, min_peak_rel_int=min_rel, min_keep_peaks=min_keep,
        )
        out.append((r_id, sp))
    return out


class B6Ref2MolDataset(Dataset):
    def __init__(
        self,
        rows: np.ndarray,
        smiles_arr: np.ndarray,
        key_arr: np.ndarray,
        adduct_arr: np.ndarray,
        prep_cache: Dict[int, Dict[str, Any]],
        core_tok_map: Dict[str, List[int]],
        refs_by_ik_ion: Dict[Tuple[str, int], List[Dict[str, Any]]],
        atlas: CompactReferenceAtlas,
        features_mmap: np.ndarray,
        ce_resolved: np.ndarray,
        bos_idx: int,
        eos_idx: int,
        is_train: bool = True,
        null_ref_prob: float = 0.15,
        force_null_ref: bool = False,
        enable_peak_dropout: bool = False,
        peak_drop_prob: float = 0.45,
        peak_drop_frac: float = 0.25,
        min_retr_score: float = 0.0,
    ):
        self.smiles_arr = smiles_arr
        self.key_arr = key_arr
        self.adduct_arr = adduct_arr
        self.prep_cache = prep_cache
        self.core_tok_map = core_tok_map
        self.refs_by_ik_ion = refs_by_ik_ion
        self.atlas = atlas
        self.features = features_mmap
        self.ce_resolved = ce_resolved
        self.bos_idx = bos_idx
        self.eos_idx = eos_idx
        self.is_train = is_train
        self.null_ref_prob = null_ref_prob
        self.force_null_ref = force_null_ref
        self.enable_peak_dropout = enable_peak_dropout
        self.peak_drop_prob = peak_drop_prob
        self.peak_drop_frac = peak_drop_frac
        self.min_retr_score = float(min_retr_score)
        self.rows = np.zeros(0, dtype=np.int64)
        self.set_rows(rows)

    def set_rows(self, rows: np.ndarray) -> None:
        self.rows = np.asarray(
            [r for r in rows if int(r) in self.prep_cache and str(self.smiles_arr[int(r)]) in self.core_tok_map],
            dtype=np.int64,
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        r = int(self.rows[idx])
        smi = str(self.smiles_arr[r])
        ik = str(self.key_arr[r])
        sp = self.prep_cache[r]
        tids = self.core_tok_map[smi]
        rf = np.asarray(self.features[r, :8], dtype=np.float32)
        isign = 1 if float(rf[0]) > 0.5 else -1
        prec_mz = float(rf[1])
        nm = float(rf[7])

        cand_refs = self.refs_by_ik_ion.get((ik, isign), [])
        top1_rs = float(cand_refs[0]["retr_score"]) if cand_refs else 0.0
        if self.min_retr_score > 0.0 and cand_refs:
            cand_refs = [cr for cr in cand_refs if float(cr.get("retr_score", 0.0)) >= self.min_retr_score]

        chosen_ref = None
        if (not self.force_null_ref) and cand_refs:
            if not self.is_train:
                chosen_ref = cand_refs[0]
            elif random.random() >= self.null_ref_prob:
                if len(cand_refs) == 1:
                    chosen_ref = cand_refs[0]
                elif len(cand_refs) == 2:
                    chosen_ref = cand_refs[0 if random.random() < 0.65 else 1]
                else:
                    u = random.random()
                    chosen_ref = cand_refs[0 if u < 0.55 else (1 if u < 0.85 else 2)]

        mzs_use = sp["mzs"]
        ints_use = sp["ints"]
        pf4_use = sp["peak_f1234"]
        dpk, dgl, ref_tids, has_ref = compute_ref_delta_features(
            mzs_use, ints_use, prec_mz, nm, self.atlas, chosen_ref, min_retr_score=self.min_retr_score
        )

        # Anti-shortcut regularization: drop non-precursor fragment peaks on ref-conditioned SFT steps!
        if self.is_train and self.enable_peak_dropout and has_ref and len(mzs_use) >= 9 and random.random() < self.peak_drop_prob:
            K = len(mzs_use)
            is_prec = np.abs(mzs_use.astype(np.float64) - prec_mz) < 1.25
            frag_idxs = [j for j in range(K) if not is_prec[j]]
            n_drop = min(int(round(len(frag_idxs) * self.peak_drop_frac)), K - 6)
            if n_drop >= 1:
                drop_set = set(random.sample(frag_idxs, n_drop))
                keep_m = np.array([j not in drop_set for j in range(K)], dtype=np.bool_)
                mzs_use = mzs_use[keep_m]
                ints_use = ints_use[keep_m]
                pf4_use = pf4_use[keep_m]
                dpk = dpk[keep_m]

        sg6 = np.concatenate([sp["spec_glob"], dgl], axis=0).astype(np.float32)
        pf6 = np.concatenate([pf4_use, dpk], axis=1).astype(np.float32)

        return {
            "row": r,
            "smi": smi,
            "ik14": ik,
            "adduct": str(self.adduct_arr[r]),
            "ion_mode": float(isign),
            "prec_mz": prec_mz,
            "ce_ev": float(self.ce_resolved[r]) if np.isfinite(self.ce_resolved[r]) and self.ce_resolved[r] > 0 else 30.0,
            "neutral_mass": nm,
            "feat": sp["feat"],
            "mzs": mzs_use,
            "ints": ints_use,
            "spec_glob_b6": sg6,
            "peak_b6": pf6,
            "clean_spec": sp["clean_spec"],
            "ref_ids": ref_tids,
            "has_ref": has_ref,
            "chosen_ref": chosen_ref,
            "top1_retr_score": top1_rs,
            "tgt_in": [self.bos_idx] + tids,
            "tgt_out": tids + [self.eos_idx],
        }


def collate_b6_records(recs: Sequence[Dict[str, Any]], pad_idx: int = 0) -> Dict[str, Any]:
    bsz = len(recs)
    max_k = max(max(len(r["mzs"]) for r in recs), 1)
    max_r = max(max(len(r["ref_ids"]) for r in recs), 1)
    max_t = max(len(r["tgt_in"]) for r in recs)

    feat = np.stack([r["feat"] for r in recs], axis=0)
    mzs = np.zeros((bsz, max_k), dtype=np.float32)
    ints = np.zeros((bsz, max_k), dtype=np.float32)
    lengths = np.zeros(bsz, dtype=np.int64)
    sg6 = np.stack([r["spec_glob_b6"] for r in recs], axis=0)
    pf6 = np.zeros((bsz, max_k, B6_PEAK_DIM), dtype=np.float32)
    ref_ids = np.full((bsz, max_r), pad_idx, dtype=np.int64)
    ref_pad = np.ones((bsz, max_r), dtype=np.bool_)
    has_ref = np.zeros(bsz, dtype=np.bool_)
    tgt_in = np.full((bsz, max_t), pad_idx, dtype=np.int64)
    tgt_out = np.full((bsz, max_t), pad_idx, dtype=np.int64)

    for i, r in enumerate(recs):
        k = len(r["mzs"])
        lengths[i] = k
        if k > 0:
            mzs[i, :k] = r["mzs"]
            ints[i, :k] = r["ints"]
            pf6[i, :k] = r["peak_b6"]
        lr = len(r["ref_ids"])
        if lr > 0:
            ref_ids[i, :lr] = r["ref_ids"]
            ref_pad[i, :lr] = False
        has_ref[i] = bool(r["has_ref"])
        lt = len(r["tgt_in"])
        tgt_in[i, :lt] = r["tgt_in"]
        tgt_out[i, :lt] = r["tgt_out"]

    return {
        "feat": torch.from_numpy(feat),
        "mzs": torch.from_numpy(mzs),
        "ints": torch.from_numpy(ints),
        "lengths": torch.from_numpy(lengths),
        "spec_glob_b6": torch.from_numpy(sg6),
        "peak_b6": torch.from_numpy(pf6),
        "ref_ids": torch.from_numpy(ref_ids),
        "ref_pad": torch.from_numpy(ref_pad),
        "has_ref": torch.from_numpy(has_ref),
        "tgt_in": torch.from_numpy(tgt_in),
        "tgt_out": torch.from_numpy(tgt_out),
        "meta": recs,
    }


@torch.no_grad()
def _build_raw_atlas_from_pure_train(
    pure_train_pool: np.ndarray,
    smiles_arr: np.ndarray,
    key_arr: np.ndarray,
    lib_arr: np.ndarray,
    features: np.ndarray,
    offsets: np.ndarray,
    lengths: np.ndarray,
    mzs_flat: np.ndarray,
    ints_flat: np.ndarray,
    ce_resolved: np.ndarray,
    b3_proto: SpectralSmilesTransformer,
    scaler: RobustFeatureScaler,
    device: torch.device,
) -> Dict[str, Any]:
    np_grp: Dict[Tuple[str, int], List[int]] = defaultdict(list)
    e180_grp: Dict[Tuple[str, int], List[int]] = defaultdict(list)
    ion_col = np.asarray(features[:, 0], dtype=np.float32)
    for r in pure_train_pool.tolist():
        ik = str(key_arr[r])
        if not ik or ik == "nan":
            continue
        isign = 1 if ion_col[r] > 0.5 else -1
        tgt_d = np_grp if str(lib_arr[r]) != "enveda-180" else e180_grp
        if len(tgt_d[(ik, isign)]) < 6:
            tgt_d[(ik, isign)].append(r)

    e180_keys = sorted(e180_grp.keys())
    rng_e = np.random.default_rng(2026)
    if len(e180_keys) > 55000:
        pick_e = rng_e.choice(len(e180_keys), size=55000, replace=False)
        e180_selected = [e180_keys[int(i)] for i in sorted(pick_e.tolist())]
    else:
        e180_selected = e180_keys

    combined_items = [(k, np_grp[k]) for k in sorted(np_grp.keys())] + [(k, e180_grp[k]) for k in e180_selected if k not in np_grp]
    atlas_iks, atlas_smis, atlas_ion, atlas_nm, atlas_prec = [], [], [], [], []
    atlas_feat, atlas_mzs, atlas_ints = [], [], []
    mw_cache: Dict[str, Tuple[str, float]] = {}

    for (ik, isign), r_list in combined_items:
        raw_smi = str(smiles_arr[r_list[0]])
        if raw_smi not in mw_cache:
            m = Chem.MolFromSmiles(raw_smi)
            if m is None or m.GetNumHeavyAtoms() < 4:
                mw_cache[raw_smi] = ("", -1.0)
            else:
                cs = Chem.MolToSmiles(m, canonical=True)
                mw_cache[raw_smi] = (cs, float(ExactMolWt(m)) if "." not in cs else -1.0)
        cs, mw = mw_cache[raw_smi]
        if mw <= 50.0:
            continue

        m_list, i_list, rf_list = [], [], []
        for r in r_list:
            st_i, ln_i = int(offsets[r]), int(lengths[r])
            if ln_i <= 0:
                continue
            mz_c, it_c = cap_peaks_sorted(np.asarray(mzs_flat[st_i : st_i + ln_i]), np.asarray(ints_flat[st_i : st_i + ln_i]), max_peaks=64)
            m_list.append(mz_c.astype(np.float64))
            i_list.append(it_c.astype(np.float64))
            rf = np.asarray(features[r, :8], dtype=np.float32).copy()
            if np.isfinite(ce_resolved[r]) and ce_resolved[r] > 0:
                rf[2] = float(ce_resolved[r])
            rf_list.append(rf)
        if not m_list:
            continue
        if len(m_list) >= 2:
            mz_m, it_m = merge_molecule_peaks(m_list, i_list, merge_tol_da=0.006, max_peaks=64, min_rel_int=0.003)
            mz_m, it_m = cap_peaks_sorted(mz_m, it_m, max_peaks=64)
            rf_m = np.mean(np.stack(rf_list, axis=0), axis=0).astype(np.float32)
        else:
            mz_m, it_m = m_list[0].astype(np.float32), i_list[0].astype(np.float32)
            rf_m = rf_list[0]
        if len(mz_m) < 2:
            continue

        atlas_iks.append(ik)
        atlas_smis.append(cs)
        atlas_ion.append(isign)
        atlas_nm.append(mw)
        atlas_prec.append(float(rf_m[1]))
        atlas_feat.append(rf_m)
        atlas_mzs.append(mz_m)
        atlas_ints.append(it_m)

    N = len(atlas_iks)
    cat_embs = np.zeros((N, 2 * b3_proto.d_model), dtype=np.float32)
    amp_dt = torch.bfloat16 if (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8) else torch.float16
    n_pr = b3_proto.n_prec_tokens
    b3_proto.eval()
    for st in range(0, N, 512):
        ed = min(N, st + 512)
        B = ed - st
        max_k = min(max(max(len(atlas_mzs[i]) for i in range(st, ed)), 1), 64)
        f_np = np.stack([scaler.transform(np.asarray(atlas_feat[i][:8], dtype=np.float32)) for i in range(st, ed)], axis=0).astype(np.float32)
        m_np = np.zeros((B, max_k), dtype=np.float32)
        it_np = np.zeros((B, max_k), dtype=np.float32)
        ln_np = np.zeros(B, dtype=np.int64)
        for bi, idx in enumerate(range(st, ed)):
            mz_i, it_i = atlas_mzs[idx][:max_k], atlas_ints[idx][:max_k]
            k = len(mz_i)
            ln_np[bi] = max(k, 1)
            if k > 0:
                m_np[bi, :k] = mz_i
                it_np[bi, :k] = it_i
            else:
                m_np[bi, 0] = 100.0
                it_np[bi, 0] = 1.0
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device.type == "cuda")):
            mem, mask = b3_proto.encode(
                torch.from_numpy(f_np).to(device),
                torch.from_numpy(m_np).to(device),
                torch.from_numpy(it_np).to(device),
                torch.from_numpy(ln_np).to(device),
            )
        mem_f = mem.float()
        ep = F.normalize(mem_f[:, :n_pr, :].mean(dim=1), dim=-1)
        w_pk = torch.sqrt(torch.from_numpy(it_np).to(device).clamp(min=0.0)) * (~mask[:, n_pr:]).float()
        w_pk = w_pk / w_pk.sum(dim=1, keepdim=True).clamp(min=1e-6)
        ef = F.normalize((mem_f[:, n_pr:, :] * w_pk.unsqueeze(-1)).sum(dim=1), dim=-1)
        cat_embs[st:ed] = F.normalize(torch.cat([ep, ef], dim=-1), dim=-1).cpu().numpy()

    rng_svd = np.random.default_rng(73)
    svd_sub = rng_svd.choice(N, size=min(16000, N), replace=False)
    sub_t = torch.from_numpy(cat_embs[svd_sub]).to(device)
    _, _, Vh = torch.linalg.svd(sub_t, full_matrices=False)
    proj_128 = Vh[:128, :].t().contiguous()
    emb_128_int8 = np.zeros((N, 128), dtype=np.int8)
    for st in range(0, N, 16384):
        ed = min(N, st + 16384)
        p_blk = F.normalize(torch.from_numpy(cat_embs[st:ed]).to(device) @ proj_128, dim=-1).cpu().numpy()
        emb_128_int8[st:ed] = np.clip(np.rint(p_blk * 127.0), -127, 127).astype(np.int8)
    del cat_embs, sub_t

    return {
        "iks": atlas_iks,
        "smis": atlas_smis,
        "ion": np.asarray(atlas_ion, dtype=np.int8),
        "nm": np.asarray(atlas_nm, dtype=np.float32),
        "prec": np.asarray(atlas_prec, dtype=np.float32),
        "mzs": atlas_mzs,
        "ints": atlas_ints,
        "emb_128_int8": emb_128_int8,
        "proj_128": proj_128.cpu().numpy().astype(np.float32),
    }


def train_backbone6_pipeline(
    data_dir: Path,
    out_dir: Path,
    b3_ckpt_path: Path,
    b4_swa_ckpt_path: Optional[Path] = None,
    cached_raw_atlas_pkl: Optional[Path] = None,
    cached_atlas_npz: Optional[Path] = None,
    c2ms_v3_ckpt_path: Optional[Path] = None,
    forbidden_eval_keys: Optional[set] = None,
    arch: str = "cross_mem_v3",
    use_kmd_vernier: bool = True,
    min_ref_retr_score: float = 0.36,
    stage1a_epochs: int = 1,
    sft_epochs: int = 2,
    rlvr_steps: int = 240,
    batch_size: int = 128,
    lr_sft: float = 1.4e-4,
    lr_rlvr: float = 1.2e-5,
    dropout: float = 0.08,
    label_smoothing: float = 0.02,
    max_specs_per_ik_ion: int = 2,
    e180_mol_cap: int = 26000,
    seed: int = 75,
    **unused_kwargs: Any,
) -> Tuple[Path, Path, Path]:
    """Trains Backbone-6 v3 (`CrossMemRef2Mol` + 8-base Δm KMD Vernier) cleanly warm-started from unmemorized `B4-v2 SWA`."""
    import shutil
    import pyarrow.parquet as pq

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16

    eff_min_rs = float(min_ref_retr_score) if arch == "cross_mem_v3" else 0.0
    b3_proto, tok, scaler, mc = load_frozen_b3_prototype(b3_ckpt_path, device)
    model = Backbone6Ref2MolNet(
        b3_proto,
        dropout=dropout,
        arch=arch,
        use_kmd_vernier=use_kmd_vernier,
        min_ref_retr_score=eff_min_rs,
    ).to(device)
    if arch == "cross_mem_v3" and b4_swa_ckpt_path is not None and b4_swa_ckpt_path.exists():
        ck_b4 = torch.load(b4_swa_ckpt_path, map_location="cpu", weights_only=False)
        model.warmstart_from_b4_swa(ck_b4)
        log(f"[Backbone-6 v3] Warm-started CrossMemRef2MolNet from {b4_swa_ckpt_path.name} (kmd={use_kmd_vernier}, min_rs={eff_min_rs:.2f})")
    n_adap = sum(p.numel() for p in model.adapter_parameters())
    n_body = sum(p.numel() for p in model.decoder_body_parameters())
    log(f"[Backbone-6 ({arch})] adapter={n_adap/1e6:.2f}M | decoder={n_body/1e6:.2f}M")

    splits = build_leak_free_c2ms_splits(data_dir, out_dir, seed=42)
    smiles_arr = splits["smiles_arr"]
    key_arr = splits["key_arr"]
    adduct_arr = splits["adduct_arr"]
    features = splits["features"]
    offsets = splits["offsets"]
    lengths = splits["lengths"]
    mzs = splits["mzs"]
    ints = splits["ints"]
    ce_resolved = splits["ce_resolved"]
    lib_arr = pq.read_table(data_dir / "train_targets.parquet", columns=["ingest_lib"])["ingest_lib"].to_pandas().astype(str).to_numpy()

    # Exact RNG alignment (`seed=42+101`) with Backbone-4 v2 & Backbone-5 v2 so all 1,200 internal_val_keys have 0% memorization!
    forb_eval = set(forbidden_eval_keys or set())
    raw_train_idx = np.asarray(splits["train_idx"], dtype=np.int64)
    rng_np = np.random.default_rng(42 + 101)
    non_e180_mask = lib_arr[raw_train_idx] != "enveda-180"
    all_np_keys = list(pd.unique(key_arr[raw_train_idx[non_e180_mask]]))
    rng_np.shuffle(all_np_keys)
    internal_val_keys = set([str(k) for k in all_np_keys if str(k) not in forb_eval][:1200])

    forb_all = forb_eval | internal_val_keys
    in_forb = pd.Series(key_arr[raw_train_idx]).astype(str).isin(forb_all).to_numpy()
    pure_train_pool = raw_train_idx[~in_forb]
    cand_val_rows = raw_train_idx[pd.Series(key_arr[raw_train_idx]).astype(str).isin(internal_val_keys).to_numpy()]
    if len(cand_val_rows) > 3000:
        cand_val_rows = np.sort(rng_np.choice(cand_val_rows, size=3000, replace=False))
    assert not (set(key_arr[pure_train_pool].astype(str)) & forb_all), "LEAK IN PURE_TRAIN_POOL!"

    atlas_npz_path = out_dir / "backbone6_ref_atlas.npz"
    if (not atlas_npz_path.exists()) and cached_atlas_npz is not None and cached_atlas_npz.exists():
        shutil.copy2(cached_atlas_npz, atlas_npz_path)
    n_workers = max(1, min(12, os.cpu_count() or 4))
    if atlas_npz_path.exists():
        t_at = time.time()
        atlas = CompactReferenceAtlas.load_npz(atlas_npz_path)
        log(f"[Backbone-6 ({arch})] Loaded CompactReferenceAtlas ({len(atlas):,} profiles, {atlas_npz_path.stat().st_size/1e6:.1f} MB) in {time.time()-t_at:.1f}s")
    else:
        t_at = time.time()
        if cached_raw_atlas_pkl is not None and cached_raw_atlas_pkl.exists():
            raw_at = pickle.load(open(cached_raw_atlas_pkl, "rb"))
        else:
            log(f"[Backbone-6 ({arch})] Building leak-free Reference-Analog Atlas from pure_train_pool ...")
            raw_at = _build_raw_atlas_from_pure_train(
                pure_train_pool, smiles_arr, key_arr, lib_arr, features, offsets, lengths, mzs, ints, ce_resolved, b3_proto, scaler, device
            )
        u_at_smis = sorted(set(raw_at["smis"]))
        at_tok_map: Dict[str, List[int]] = {}
        with Pool(n_workers) as p_cpu:
            for s, tids in p_cpu.imap_unordered(_worker_core_tok_b6, [(s, tok.token_to_id, 150) for s in u_at_smis], chunksize=500):
                if tids is not None:
                    at_tok_map[s] = tids
        atlas = CompactReferenceAtlas.from_raw_profiles(
            iks=raw_at["iks"],
            smis=raw_at["smis"],
            ion_sign=raw_at["ion"],
            neutral_mass=raw_at["nm"],
            prec_mz=raw_at["prec"],
            mzs_list=raw_at["mzs"],
            ints_list=raw_at["ints"],
            emb_128_int8=raw_at["emb_128_int8"],
            proj_128=raw_at["proj_128"],
            tok=tok,
            core_tok_cache=at_tok_map,
        )
        atlas.save_npz(atlas_npz_path)
        del raw_at
        log(f"[Backbone-6 ({arch})] Distilled & saved CompactReferenceAtlas ({len(atlas):,} profiles, {atlas_npz_path.stat().st_size/1e6:.1f} MB) in {time.time()-t_at:.1f}s")

    ion_col = np.asarray(features[:, 0], dtype=np.float32)
    np_by_iki: Dict[Tuple[str, int], List[int]] = defaultdict(list)
    e180_by_iki: Dict[Tuple[str, int], List[int]] = defaultdict(list)
    for r in pure_train_pool.tolist():
        ik = str(key_arr[r])
        isign = 1 if ion_col[r] > 0.5 else -1
        if str(lib_arr[r]) != "enveda-180":
            np_by_iki[(ik, isign)].append(r)
        else:
            e180_by_iki[(ik, isign)].append(r)

    def _pick_diverse_ce_rows(r_list: List[int], cap_n: int, rng_ep: Optional[np.random.Generator] = None) -> List[int]:
        if len(r_list) <= cap_n:
            return r_list
        r_sorted = sorted(r_list, key=lambda x: float(ce_resolved[x]) if np.isfinite(ce_resolved[x]) else 30.0)
        if rng_ep is None:
            if cap_n == 1:
                return [r_sorted[len(r_sorted) // 2]]
            idxs = np.linspace(0, len(r_sorted) - 1, cap_n).round().astype(int).tolist()
            return [r_sorted[i] for i in sorted(set(idxs))]
        n_s = len(r_sorted)
        picked = []
        for bi in range(cap_n):
            lo = int((bi * n_s) // cap_n)
            hi = max(lo + 1, int(((bi + 1) * n_s) // cap_n))
            picked.append(r_sorted[int(rng_ep.integers(lo, hi))])
        return sorted(set(picked))

    # Precompute superset of candidate rows so dynamic per-epoch CE & enveda-180 sampling is zero-duplication!
    superset_rows: List[int] = []
    for r_list in np_by_iki.values():
        mw0 = float(features[r_list[0], 7])
        cap_sup = (max_specs_per_ik_ion + 2) if mw0 >= 300.0 else (max_specs_per_ik_ion + 1)
        superset_rows.extend(_pick_diverse_ce_rows(r_list, cap_sup))
    e180_keys_all = sorted(e180_by_iki.keys())
    rng_sup = np.random.default_rng(seed)
    e180_sup_cap = min(len(e180_keys_all), max(e180_mol_cap * 2, 44000))
    if len(e180_keys_all) > e180_sup_cap:
        e_idx = rng_sup.choice(len(e180_keys_all), size=e180_sup_cap, replace=False)
        e180_sup_keys = [e180_keys_all[int(i)] for i in sorted(e_idx.tolist())]
    else:
        e180_sup_keys = e180_keys_all
    for k in e180_sup_keys:
        superset_rows.extend(_pick_diverse_ce_rows(e180_by_iki[k], 1))
    selected_fit_rows = np.asarray(sorted(set(superset_rows)), dtype=np.int64)

    active_smis = sorted(set(pd.unique(smiles_arr[selected_fit_rows]).tolist()) | set(pd.unique(smiles_arr[cand_val_rows]).tolist()))
    core_tok_map: Dict[str, List[int]] = {}
    with Pool(n_workers) as p_cpu:
        for s, tids in p_cpu.imap_unordered(_worker_core_tok_b6, [(s, tok.token_to_id, 148) for s in active_smis], chunksize=500):
            if tids is not None:
                core_tok_map[s] = tids
    log(f"[Backbone-6 ({arch})] Superset fit rows={len(selected_fit_rows):,} | Core-tokenized={len(core_tok_map):,}")

    t_sp = time.time()
    active_rows_all = np.concatenate([selected_fit_rows, cand_val_rows])
    target_row_set = set(active_rows_all.tolist())
    active_keys = set(key_arr[active_rows_all].astype(str).tolist())
    sibling_rows = raw_train_idx[pd.Series(key_arr[raw_train_idx]).astype(str).isin(active_keys).to_numpy()]

    mol_groups: Dict[str, List[int]] = defaultdict(list)
    for r in sibling_rows.tolist():
        if str(smiles_arr[r]) in core_tok_map and (r in target_row_set or len(mol_groups[str(key_arr[r])]) < 8):
            mol_groups[str(key_arr[r])].append(int(r))

    max_peaks = int(mc.get("max_peaks", 128))
    min_rel = float(mc.get("min_peak_rel_int", 0.002))
    min_keep = int(mc.get("min_keep_peaks", 8))
    spec_tasks = []
    for _, r_list in mol_groups.items():
        raw_rows = []
        for r in r_list:
            off, ln_r = int(offsets[r]), int(lengths[r])
            mz_r = np.asarray(mzs[off : off + ln_r], dtype=np.float32)
            it_r = np.asarray(ints[off : off + ln_r], dtype=np.float32)
            rf = np.nan_to_num(np.asarray(features[r, :8], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0).copy()
            rf[2] = float(ce_resolved[r]) if np.isfinite(ce_resolved[r]) and ce_resolved[r] > 0 else 30.0
            raw_rows.append((r, mz_r, it_r, rf))
        spec_tasks.append((raw_rows, scaler.median, scaler.scale, scaler.clip, max_peaks, min_rel, min_keep))

    prep_cache: Dict[int, Dict[str, Any]] = {}
    with Pool(n_workers) as p_cpu:
        for res_list in p_cpu.imap_unordered(_worker_prep_b6_specs, spec_tasks, chunksize=250):
            for r_id, sp_d in res_list:
                if r_id in target_row_set:
                    prep_cache[r_id] = sp_d
    log(f"[Backbone-6 ({arch})] Precomputed {len(prep_cache):,} F1-F4 GyroCascade spectra in {time.time() - t_sp:.1f}s")

    t_ret = time.time()
    iki_rows: Dict[Tuple[str, int], List[int]] = defaultdict(list)
    for r in active_rows_all.tolist():
        if r in prep_cache:
            isign = 1 if float(features[r, 0]) > 0.5 else -1
            iki_rows[(str(key_arr[r]), isign)].append(r)

    iki_keys = list(iki_rows.keys())
    q_ion_l, q_nm_l, q_pr_l, q_ft_l, q_mz_l, q_it_l = [], [], [], [], [], []
    for (_, isign), r_list in iki_rows.items():
        m_l = [prep_cache[r]["mzs"].astype(np.float64) for r in r_list[:4]]
        i_l = [prep_cache[r]["ints"].astype(np.float64) for r in r_list[:4]]
        rf_l = [np.asarray(features[r, :8], dtype=np.float32) for r in r_list[:4]]
        if len(m_l) >= 2:
            mz_m, it_m = merge_molecule_peaks(m_l, i_l, merge_tol_da=0.006, max_peaks=64, min_rel_int=0.003)
            mz_m, it_m = cap_peaks_sorted(mz_m, it_m, max_peaks=64)
        else:
            mz_m, it_m = cap_peaks_sorted(m_l[0], i_l[0], max_peaks=64)
        rf_m = np.mean(np.stack(rf_l, axis=0), axis=0).astype(np.float32)
        q_ion_l.append(isign)
        q_nm_l.append(float(rf_m[7]))
        q_pr_l.append(float(rf_m[1]))
        q_ft_l.append(rf_m)
        q_mz_l.append(mz_m)
        q_it_l.append(it_m)

    q_emb = compute_b3_128d_queries(b3_proto, scaler, atlas.proj_128, q_ft_l, q_mz_l, q_it_l, device, bs=512)
    top3_all = atlas.retrieve_top_k(
        np.asarray(q_ion_l, dtype=np.int8),
        np.asarray(q_nm_l, dtype=np.float32),
        np.asarray(q_pr_l, dtype=np.float32),
        q_mz_l,
        q_it_l,
        q_emb,
        top_k=3,
        device=device,
    )
    refs_by_ik_ion = {k_iki: r_top3 for k_iki, r_top3 in zip(iki_keys, top3_all)}
    log(f"[Backbone-6 ({arch})] Retrieved Top-3 non-isobaric analogs (|Δm|>=1.50 Da) for {len(refs_by_ik_ion):,} groups in {time.time()-t_ret:.1f}s")

    def _sample_epoch_rows(ep_seed: int, confident_only: bool = False) -> np.ndarray:
        rng_ep = np.random.default_rng(seed + 1009 * ep_seed)
        rows_ep: List[int] = []
        for k_iki, r_list in np_by_iki.items():
            cands = [r for r in r_list if r in prep_cache]
            if not cands:
                continue
            rfs = refs_by_ik_ion.get(k_iki, [])
            rs0 = float(rfs[0]["retr_score"]) if rfs else 0.0
            if confident_only and rs0 < eff_min_rs:
                continue
            mw0 = float(features[cands[0], 7])
            cap_ep = (max_specs_per_ik_ion + 1) if (mw0 >= 300.0 and rs0 >= eff_min_rs) else max_specs_per_ik_ion
            rows_ep.extend(_pick_diverse_ce_rows(cands, cap_ep, rng_ep))

        e_cands = [k_iki for k_iki in e180_sup_keys if any(r in prep_cache for r in e180_by_iki[k_iki])]
        if confident_only:
            e_cands = [
                k_iki for k_iki in e_cands
                if refs_by_ik_ion.get(k_iki) and float(refs_by_ik_ion[k_iki][0]["retr_score"]) >= eff_min_rs
            ]
        if len(e_cands) > e180_mol_cap:
            pick_i = rng_ep.choice(len(e_cands), size=e180_mol_cap, replace=False)
            e_sel = [e_cands[int(i)] for i in sorted(pick_i.tolist())]
        else:
            e_sel = e_cands
        for k_iki in e_sel:
            cands = [r for r in e180_by_iki[k_iki] if r in prep_cache]
            if cands:
                rows_ep.extend(_pick_diverse_ce_rows(cands, 1, rng_ep))
        out_arr = np.asarray(sorted(set(rows_ep)), dtype=np.int64)
        rng_ep.shuffle(out_arr)
        return out_arr

    collate_fn = lambda recs: collate_b6_records(recs, pad_idx=tok.pad_idx)
    val_ds_ref = B6Ref2MolDataset(
        cand_val_rows, smiles_arr, key_arr, adduct_arr, prep_cache, core_tok_map, refs_by_ik_ion, atlas,
        features, ce_resolved, tok.bos_idx, tok.eos_idx, is_train=False, force_null_ref=False, min_retr_score=eff_min_rs,
    )
    val_ds_null = B6Ref2MolDataset(
        cand_val_rows, smiles_arr, key_arr, adduct_arr, prep_cache, core_tok_map, refs_by_ik_ion, atlas,
        features, ce_resolved, tok.bos_idx, tok.eos_idx, is_train=False, force_null_ref=True, min_retr_score=eff_min_rs,
    )
    val_loader_ref = DataLoader(val_ds_ref, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=use_amp, collate_fn=collate_fn)
    val_loader_null = DataLoader(val_ds_null, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=use_amp, collate_fn=collate_fn)

    swa_ckpt_path = out_dir / "backbone6_ref2mol_sft_swa_fp16.pt"
    rlvr_ckpt_path = out_dir / "backbone6_ref2mol_rlvr_fp16.pt"
    resume_from_sft = False
    if swa_ckpt_path.exists():
        try:
            ck_probe = torch.load(swa_ckpt_path, map_location="cpu", weights_only=False)
            resume_from_sft = (
                ck_probe.get("arch") == arch
                and bool(ck_probe.get("use_kmd_vernier", False)) == bool(use_kmd_vernier)
            )
        except Exception:
            resume_from_sft = False

    @torch.no_grad()
    def _eval_loader_detailed(ldr: DataLoader) -> Tuple[float, float, float]:
        """Returns `(val_nll_all, val_nll_hc, tok_acc_all)` with unsmoothed cross-entropy."""
        model.eval()
        loss_all, tok_all, acc_all = 0.0, 0, 0
        loss_hc, tok_hc = 0.0, 0
        hc_thr = max(eff_min_rs, 0.36)
        for b in ldr:
            ft = b["feat"].to(device, non_blocking=True)
            mz = b["mzs"].to(device, non_blocking=True)
            it = b["ints"].to(device, non_blocking=True)
            ln = b["lengths"].to(device, non_blocking=True)
            sg = b["spec_glob_b6"].to(device, non_blocking=True)
            pf = b["peak_b6"].to(device, non_blocking=True)
            ri = b["ref_ids"].to(device, non_blocking=True)
            rp = b["ref_pad"].to(device, non_blocking=True)
            hr = b["has_ref"].to(device, non_blocking=True)
            ti = b["tgt_in"].to(device, non_blocking=True)
            to = b["tgt_out"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(ft, mz, it, ln, sg, pf, ri, rp, hr, ti)
                ce_tok = F.cross_entropy(
                    logits.float().transpose(1, 2), to, ignore_index=tok.pad_idx, reduction="none"
                )
            vm = to != tok.pad_idx
            row_loss = ce_tok.sum(dim=1).cpu().numpy()
            row_nt = vm.sum(dim=1).cpu().numpy()
            loss_all += float(row_loss.sum())
            tok_all += int(row_nt.sum())
            acc_all += int(((logits.argmax(dim=-1) == to) & vm).sum().item())
            for bi, m_rec in enumerate(b["meta"]):
                if float(m_rec.get("top1_retr_score", 0.0)) >= hc_thr:
                    loss_hc += float(row_loss[bi])
                    tok_hc += int(row_nt[bi])
        return loss_all / max(tok_all, 1), loss_hc / max(tok_hc, 1), acc_all / max(tok_all, 1)

    def _eval_pair() -> Tuple[float, float, float, float, float]:
        vr_all, vr_hc, acc_r = _eval_loader_detailed(val_loader_ref)
        vn_all, vn_hc, _ = _eval_loader_detailed(val_loader_null)
        return vr_all, vn_all, vr_hc, vn_hc, acc_r

    state_sec_keys = ("mem_refiner", "ref_encoder", "core_decoder") if arch == "cross_mem_v3" else ("mem_refiner", "prefix_decoder")

    if resume_from_sft:
        ck_s = torch.load(swa_ckpt_path, map_location="cpu", weights_only=False)
        best_sft_state = {
            "arch": arch,
            "use_kmd_vernier": bool(use_kmd_vernier),
            "min_ref_retr_score": float(eff_min_rs),
            **{sk: ck_s[sk] for sk in state_sec_keys},
        }
        history = list(ck_s.get("history", []))
        model.load_compact_state(best_sft_state)
        vr_l, vn_l, vr_hc, vn_hc, vr_a = _eval_pair()
        log(
            f"[Backbone-6 ({arch}) Resume] val_nll_ref={vr_l:.4f} | val_nll_null={vn_l:.4f} "
            f"(gain_all={vn_l-vr_l:+.4f}, gain_hc={vn_hc-vr_hc:+.4f}) | tok_acc={100*vr_a:.2f}%"
        )
    else:
        l0_ref, l0_null, l0_ref_hc, l0_null_hc, a0_ref = _eval_pair()
        log(
            f"[Backbone-6 ({arch}) Step-0 Init] val_nll_ref={l0_ref:.4f} | val_nll_null={l0_null:.4f} "
            f"(gain_all={l0_null-l0_ref:+.4f}, gain_hc={l0_null_hc-l0_ref_hc:+.4f}) | tok_acc={100*a0_ref:.2f}%"
        )
        history = [{
            "stage": "0_init",
            "val_nll_ref": round(l0_ref, 5),
            "val_nll_null": round(l0_null, 5),
            "ref_gain_all": round(l0_null - l0_ref, 5),
            "ref_gain_hc": round(l0_null_hc - l0_ref_hc, 5),
            "tok_acc": round(a0_ref, 5),
        }]
        scaler_amp = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
        top_ckpts: List[Tuple[float, Dict[str, Any]]] = []
        best_val_nll = 1e9
        best_sft_state: Optional[Dict[str, Any]] = None

        def _record_ckpt(tag_label: str, ep_num: float, elapsed_s: float, tr_loss: float) -> None:
            nonlocal best_val_nll, best_sft_state
            vr_l, vn_l, vr_hc, vn_hc, vr_a = _eval_pair()
            st_cur = model.export_compact_fp16_state()
            log(
                f"[Backbone-6 ({arch}) {tag_label}] train_loss={tr_loss:.4f} | val_nll_ref={vr_l:.4f} | "
                f"val_nll_null={vn_l:.4f} (gain_all={vn_l-vr_l:+.4f}, gain_hc={vn_hc-vr_hc:+.4f}) | "
                f"tok_acc={100*vr_a:.2f}% | {elapsed_s:.1f}s"
            )
            history.append({
                "stage": tag_label,
                "epoch": ep_num,
                "train_loss": round(tr_loss, 5),
                "val_nll_ref": round(vr_l, 5),
                "val_nll_null": round(vn_l, 5),
                "ref_gain_all": round(vn_l - vr_l, 5),
                "ref_gain_hc": round(vn_hc - vr_hc, 5),
                "tok_acc": round(vr_a, 5),
                "sec": round(elapsed_s, 1),
            })
            if vr_l < best_val_nll:
                best_val_nll = vr_l
                best_sft_state = st_cur
            top_ckpts.append((vr_l, st_cur))
            top_ckpts.sort(key=lambda x: x[0])
            del top_ckpts[3:]

        # Stage 1A (cross_mem_v3 only): Freeze core_decoder + base F1-F4 slices so val_nll_null stays 100% invariant
        # while CrossMemRefEncoder + delta weight columns align cleanly under 35% fragment-peak masking!
        if arch == "cross_mem_v3" and stage1a_epochs > 0:
            assert model.ref_encoder is not None and model.core_decoder is not None
            mr = model.mem_refiner
            for p in model.core_decoder.parameters():
                p.requires_grad_(False)
            for p in mr.parameters():
                p.requires_grad_(False)
            mr.glob_proj[0].weight.requires_grad_(True)
            mr.glob_film[0].weight.requires_grad_(True)
            mr.peak_b6_proj[0].weight.requires_grad_(True)
            if mr.kmd_vernier is not None:
                mr.kmd_vernier.glob_proj[0].weight.requires_grad_(True)
            for p in model.ref_encoder.parameters():
                p.requires_grad_(True)

            hooks_1a = [
                mr.glob_proj[0].weight.register_hook(lambda g: _mask_cols_grad(g, V3_SPEC_GLOB_DIM)),
                mr.glob_film[0].weight.register_hook(lambda g: _mask_cols_grad(g, V3_SPEC_GLOB_DIM)),
                mr.peak_b6_proj[0].weight.register_hook(lambda g: _mask_cols_grad(g, B4_PEAK_F1234_DIM)),
            ]
            if mr.kmd_vernier is not None:
                hooks_1a.append(mr.kmd_vernier.glob_proj[0].weight.register_hook(lambda g: _mask_cols_grad(g, KMD_SINGLE_DIM)))

            try:
                rows_1a = _sample_epoch_rows(0, confident_only=True)
                ds_1a = B6Ref2MolDataset(
                    rows_1a, smiles_arr, key_arr, adduct_arr, prep_cache, core_tok_map, refs_by_ik_ion, atlas,
                    features, ce_resolved, tok.bos_idx, tok.eos_idx, is_train=True, null_ref_prob=0.0,
                    enable_peak_dropout=True, peak_drop_prob=0.60, peak_drop_frac=0.35, min_retr_score=eff_min_rs,
                )
                ldr_1a = DataLoader(ds_1a, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=use_amp, collate_fn=collate_fn)
                tr_1a = [p for p in model.parameters() if p.requires_grad]
                opt_1a = torch.optim.AdamW(tr_1a, lr=3.2e-4, betas=(0.9, 0.95), weight_decay=1e-2)
                tot_1a = max(1, stage1a_epochs * len(ldr_1a))
                w_1a = max(20, int(0.10 * tot_1a))
                sch_1a = torch.optim.lr_scheduler.LambdaLR(
                    opt_1a,
                    lambda st: (st + 1) / w_1a if st < w_1a else 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (st - w_1a) / max(1, tot_1a - w_1a))),
                )
                log(f"[Backbone-6 v3 Stage-1A Adapter Alignment] rows={len(ds_1a):,} ({len(ldr_1a):,} steps/ep)")
                for ep_a in range(1, stage1a_epochs + 1):
                    model.train()
                    model.b3_encoder.eval()
                    model.core_decoder.eval()
                    t_a = time.time()
                    ls_a, n_a = 0.0, 0
                    for b in ldr_1a:
                        ft = b["feat"].to(device, non_blocking=True)
                        mz = b["mzs"].to(device, non_blocking=True)
                        it = b["ints"].to(device, non_blocking=True)
                        ln = b["lengths"].to(device, non_blocking=True)
                        sg = b["spec_glob_b6"].to(device, non_blocking=True)
                        pf = b["peak_b6"].to(device, non_blocking=True)
                        ri = b["ref_ids"].to(device, non_blocking=True)
                        rp = b["ref_pad"].to(device, non_blocking=True)
                        hr = b["has_ref"].to(device, non_blocking=True)
                        ti = b["tgt_in"].to(device, non_blocking=True)
                        to = b["tgt_out"].to(device, non_blocking=True)

                        opt_1a.zero_grad(set_to_none=True)
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                            logits = model(ft, mz, it, ln, sg, pf, ri, rp, hr, ti)
                            loss = F.cross_entropy(
                                logits.float().view(-1, logits.shape[-1]),
                                to.view(-1),
                                ignore_index=tok.pad_idx,
                                label_smoothing=label_smoothing,
                            )
                        if scaler_amp.is_enabled():
                            scaler_amp.scale(loss).backward()
                            scaler_amp.unscale_(opt_1a)
                            torch.nn.utils.clip_grad_norm_(tr_1a, 1.0)
                            scaler_amp.step(opt_1a)
                            scaler_amp.update()
                        else:
                            loss.backward()
                            torch.nn.utils.clip_grad_norm_(tr_1a, 1.0)
                            opt_1a.step()
                        sch_1a.step()
                        ls_a += float(loss.item())
                        n_a += 1
                    _record_ckpt(f"sft_1a_ep{ep_a}", float(ep_a) * 0.25, time.time() - t_a, ls_a / max(n_a, 1))
            finally:
                for h_k in hooks_1a:
                    h_k.remove()
                for p in model.adapter_parameters():
                    p.requires_grad_(True)
                for p in model.decoder_body_parameters():
                    p.requires_grad_(True)

        # Stage 1B: Dynamic Molecule-Balanced Joint Co-Adaptation + Half-Epoch Top-3 Best-Val SWA
        adap_params = model.adapter_parameters()
        body_params = model.decoder_body_parameters()
        all_trainable = adap_params + body_params
        lr_body = (lr_sft * 0.22) if arch == "cross_mem_v3" else lr_sft
        lr_adap = lr_sft if arch == "cross_mem_v3" else (lr_sft * 1.5)

        rows_ep1 = _sample_epoch_rows(1, confident_only=False)
        train_ds = B6Ref2MolDataset(
            rows_ep1, smiles_arr, key_arr, adduct_arr, prep_cache, core_tok_map, refs_by_ik_ion, atlas,
            features, ce_resolved, tok.bos_idx, tok.eos_idx, is_train=True, null_ref_prob=0.20,
            enable_peak_dropout=True, peak_drop_prob=0.35, peak_drop_frac=0.22, min_retr_score=eff_min_rs,
        )
        steps_per_ep_est = max(1, math.ceil(len(train_ds) / batch_size))
        total_steps = max(1, sft_epochs * steps_per_ep_est)
        warm_s = max(25, int(0.06 * total_steps))
        opt_sft = torch.optim.AdamW(
            [
                {"params": adap_params, "lr": lr_adap, "weight_decay": 1e-2},
                {"params": body_params, "lr": lr_body, "weight_decay": 1e-2},
            ],
            betas=(0.9, 0.95),
        )
        sched_sft = torch.optim.lr_scheduler.LambdaLR(
            opt_sft,
            lambda st: (st + 1) / warm_s if st < warm_s else 0.12 + 0.88 * 0.5 * (1.0 + math.cos(math.pi * min(st - warm_s, max(1, total_steps - warm_s)) / max(1, total_steps - warm_s))),
        )
        log(f"[Backbone-6 ({arch}) Stage-1B Joint SFT] ep_rows~{len(train_ds):,} | lr_adap={lr_adap:.2e} | lr_body={lr_body:.2e} | unseen_val={len(val_ds_ref):,}")

        for ep in range(1, sft_epochs + 1):
            if ep > 1:
                train_ds.set_rows(_sample_epoch_rows(ep, confident_only=False))
            train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=use_amp, collate_fn=collate_fn)
            half_step = max(1, len(train_loader) // 2)
            model.train()
            model.b3_encoder.eval()
            t_ep = time.time()
            loss_run, n_run = 0.0, 0
            for step_i, b in enumerate(train_loader, 1):
                ft = b["feat"].to(device, non_blocking=True)
                mz = b["mzs"].to(device, non_blocking=True)
                it = b["ints"].to(device, non_blocking=True)
                ln = b["lengths"].to(device, non_blocking=True)
                sg = b["spec_glob_b6"].to(device, non_blocking=True)
                pf = b["peak_b6"].to(device, non_blocking=True)
                ri = b["ref_ids"].to(device, non_blocking=True)
                rp = b["ref_pad"].to(device, non_blocking=True)
                hr = b["has_ref"].to(device, non_blocking=True)
                ti = b["tgt_in"].to(device, non_blocking=True)
                to = b["tgt_out"].to(device, non_blocking=True)

                opt_sft.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    logits = model(ft, mz, it, ln, sg, pf, ri, rp, hr, ti)
                    loss = F.cross_entropy(
                        logits.float().view(-1, logits.shape[-1]),
                        to.view(-1),
                        ignore_index=tok.pad_idx,
                        label_smoothing=label_smoothing,
                    )

                if scaler_amp.is_enabled():
                    scaler_amp.scale(loss).backward()
                    scaler_amp.unscale_(opt_sft)
                    torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
                    scaler_amp.step(opt_sft)
                    scaler_amp.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(all_trainable, 1.0)
                    opt_sft.step()
                sched_sft.step()

                loss_run += float(loss.item())
                n_run += 1
                if step_i == half_step and len(train_loader) >= 20:
                    _record_ckpt(f"sft_ep{ep - 0.5:.1f}", ep - 0.5, time.time() - t_ep, loss_run / max(n_run, 1))
                    model.train()
                    model.b3_encoder.eval()

            _record_ckpt(f"sft_ep{ep:.1f}", float(ep), time.time() - t_ep, loss_run / max(n_run, 1))

        good_snaps = [st for vl, st in top_ckpts if vl <= best_val_nll + 0.004]
        if len(good_snaps) >= 2:
            avg_state: Dict[str, Any] = {
                "arch": arch,
                "use_kmd_vernier": bool(use_kmd_vernier),
                "min_ref_retr_score": float(eff_min_rs),
                **{sk: {} for sk in state_sec_keys},
            }
            for sec_k in state_sec_keys:
                for pk in good_snaps[0][sec_k]:
                    t0_p = good_snaps[0][sec_k][pk]
                    if t0_p.is_floating_point():
                        avg_state[sec_k][pk] = (sum(st[sec_k][pk].float() for st in good_snaps) / float(len(good_snaps))).half()
                    else:
                        avg_state[sec_k][pk] = t0_p
            model.load_compact_state(avg_state)
            swa_lr, swa_ln, swa_lr_hc, swa_ln_hc, swa_a = _eval_pair()
            log(
                f"[Backbone-6 ({arch}) Top-{len(good_snaps)} Best-Val SWA] val_nll_ref={swa_lr:.4f} | "
                f"val_nll_null={swa_ln:.4f} (gain_all={swa_ln-swa_lr:+.4f}, gain_hc={swa_ln_hc-swa_lr_hc:+.4f}) | tok_acc={100*swa_a:.2f}%"
            )
            history.append({
                "stage": "sft_swa",
                "n_snaps": len(good_snaps),
                "val_nll_ref": round(swa_lr, 5),
                "val_nll_null": round(swa_ln, 5),
                "ref_gain_all": round(swa_ln - swa_lr, 5),
                "ref_gain_hc": round(swa_ln_hc - swa_lr_hc, 5),
                "tok_acc": round(swa_a, 5),
            })
            if swa_lr <= best_val_nll:
                best_val_nll = swa_lr
                best_sft_state = avg_state

        assert best_sft_state is not None
        model.load_compact_state(best_sft_state)
        torch.save({**best_sft_state, "history": history}, swa_ckpt_path)
        torch.save({**best_sft_state, "history": history}, rlvr_ckpt_path)

    # Stage-2 Unseen-Val Checkpointed RLVR + SFT GT Anchor + Unseen-Val WiSE-FT Selection
    if rlvr_steps > 0:
        c2ms_v3_net: Optional[DualLineGraphC2MSNetV3] = None
        if c2ms_v3_ckpt_path is not None and c2ms_v3_ckpt_path.exists():
            c2ms_v3_net = load_c2ms_v3_checkpoint(c2ms_v3_ckpt_path, device)
            for p in c2ms_v3_net.parameters():
                p.requires_grad_(False)
            log(f"[Backbone-6 ({arch}) RLVR] Loaded frozen C2MS-v3 physics reward model ({c2ms_v3_ckpt_path.name})")

        ref_policy = Backbone6Ref2MolNet(
            b3_proto, dropout=0.0, arch=arch, use_kmd_vernier=use_kmd_vernier, min_ref_retr_score=eff_min_rs
        ).to(device)
        ref_policy.load_compact_state(best_sft_state)
        ref_policy.eval()
        for p in ref_policy.parameters():
            p.requires_grad_(False)

        rl_rows = np.array([
            r for r in selected_fit_rows
            if int(r) in prep_cache and str(lib_arr[int(r)]) != "enveda-180" and float(features[int(r), 7]) >= 260.0
        ], dtype=np.int64)
        rl_ds = B6Ref2MolDataset(
            rl_rows, smiles_arr, key_arr, adduct_arr, prep_cache, core_tok_map, refs_by_ik_ion, atlas,
            features, ce_resolved, tok.bos_idx, tok.eos_idx, is_train=True, null_ref_prob=0.10,
            enable_peak_dropout=False, min_retr_score=eff_min_rs,
        )
        rl_loader = DataLoader(rl_ds, batch_size=12, shuffle=True, num_workers=2, collate_fn=collate_fn, drop_last=True)
        rl_iter = iter(rl_loader)

        # Build fixed 192-molecule unseen validation subset for RLVR checkpointing & WiSE-FT selection!
        seen_v_iks = set()
        val_rl_rows = []
        for r_v in sorted(
            cand_val_rows.tolist(),
            key=lambda rx: -float(
                (refs_by_ik_ion.get((str(key_arr[rx]), 1 if float(features[rx, 0]) > 0.5 else -1)) or [{"retr_score": 0.0}])[0]["retr_score"]
            ),
        ):
            ik_v = str(key_arr[r_v])
            if ik_v in seen_v_iks or r_v not in prep_cache or str(smiles_arr[r_v]) not in core_tok_map:
                continue
            if float(features[r_v, 7]) < 240.0:
                continue
            seen_v_iks.add(ik_v)
            val_rl_rows.append(r_v)
            if len(val_rl_rows) >= 192:
                break
        val_rl_ds = B6Ref2MolDataset(
            np.asarray(val_rl_rows, dtype=np.int64), smiles_arr, key_arr, adduct_arr, prep_cache, core_tok_map,
            refs_by_ik_ion, atlas, features, ce_resolved, tok.bos_idx, tok.eos_idx, is_train=False,
            force_null_ref=False, min_retr_score=eff_min_rs,
        )
        val_rl_loader = DataLoader(val_rl_ds, batch_size=24, shuffle=False, num_workers=0, collate_fn=collate_fn)

        rl_trainable = model.adapter_parameters() + model.decoder_body_parameters()
        opt_rl = torch.optim.AdamW(
            [
                {"params": model.adapter_parameters(), "lr": lr_rlvr},
                {"params": model.decoder_body_parameters(), "lr": lr_rlvr * (0.50 if arch == "cross_mem_v3" else 0.80)},
            ],
            betas=(0.9, 0.95),
            weight_decay=1e-2,
        )
        sched_rl = torch.optim.lr_scheduler.CosineAnnealingLR(opt_rl, T_max=rlvr_steps, eta_min=2e-6)
        rl_v3_cache: Dict[str, Optional[Dict[str, Any]]] = {}
        avi_prof_cache: Dict[str, Any] = {}
        gt_fp_cache: Dict[str, Any] = {}

        def _score_rollout_batch(metas: Sequence[Dict[str, Any]], gen_cpu: List[List[int]], g_num: int) -> Tuple[np.ndarray, int, int, int, int]:
            bp_n = len(metas)
            rewards = np.full((bp_n, g_num), -0.25, dtype=np.float32)
            c2ms_jobs, c2ms_pos = [], []
            n_val, n_om, n_hit, n_ref_copy = 0, 0, 0, 0
            for pi, m_rec in enumerate(metas):
                gt_smi = m_rec["smi"]
                gt_ik = m_rec["ik14"]
                nm_true = float(m_rec["neutral_mass"])
                if gt_smi not in gt_fp_cache:
                    gm = Chem.MolFromSmiles(gt_smi)
                    gt_fp_cache[gt_smi] = AllChem.GetMorganFingerprintAsBitVect(gm, 2, nBits=1024) if gm is not None else None
                gt_fp = gt_fp_cache[gt_smi]

                ch_ref = m_rec.get("chosen_ref")
                ref_cnt = None
                ref_nm = -100.0
                if ch_ref is not None and bool(m_rec.get("has_ref", False)):
                    ref_nm = float(ch_ref["ref_nm"])
                    r_smi_c = atlas.get_canonical_smiles(int(ch_ref["atlas_idx"]), tok)
                    if r_smi_c not in avi_prof_cache:
                        avi_prof_cache[r_smi_c] = _mol_avi_profile(r_smi_c)
                    if avi_prof_cache[r_smi_c] is not None:
                        ref_cnt = avi_prof_cache[r_smi_c][2]

                for gi in range(g_num):
                    raw_s = tok.decode(gen_cpu[pi * g_num + gi])
                    parsed = parse_valid_generated_smiles(raw_s)
                    if parsed is None:
                        continue
                    n_val += 1
                    c_smi, ik14, mw, mol_g = parsed
                    if ref_nm > 0.0 and abs(mw - ref_nm) <= 0.05:
                        n_ref_copy += 1
                        rewards[pi, gi] = -0.30
                        continue
                    dm = abs(mw - nm_true)
                    r_val = 0.05 + 0.35 * math.exp(-0.5 * (dm / 0.015) ** 2)
                    if dm <= 0.005:
                        r_val += 0.25
                    if dm <= 0.050:
                        n_om += 1
                        r_val += 0.15
                        if ref_cnt is not None and float(ch_ref.get("retr_score", 0.0)) >= max(eff_min_rs, 0.36):
                            if c_smi not in avi_prof_cache:
                                avi_prof_cache[c_smi] = _mol_avi_profile(c_smi)
                            if avi_prof_cache[c_smi] is not None:
                                st_c = stoichiometric_edit_coherence(avi_prof_cache[c_smi][2], ref_cnt, nm_true - ref_nm)
                                r_val += 0.10 * st_c
                        if ik14 == gt_ik:
                            n_hit += 1
                            r_val += 0.60
                        elif gt_fp is not None:
                            fp_g = AllChem.GetMorganFingerprintAsBitVect(mol_g, 2, nBits=1024)
                            r_val += 0.25 * float(DataStructs.TanimotoSimilarity(gt_fp, fp_g))
                    rewards[pi, gi] = float(r_val)
                    if c2ms_v3_net is not None and dm <= 0.050:
                        if c_smi not in rl_v3_cache:
                            rl_v3_cache[c_smi] = extract_c2ms_v3_graph(c_smi)
                        g_v3 = rl_v3_cache[c_smi]
                        if g_v3 is not None:
                            c2ms_jobs.append({
                                "graph": g_v3,
                                **m_rec["clean_spec"],
                                "adduct": m_rec["adduct"],
                                "ion_mode": m_rec["ion_mode"],
                                "prec_mz": m_rec["prec_mz"],
                                "ce_ev": m_rec["ce_ev"],
                            })
                            c2ms_pos.append((pi, gi))

            if c2ms_v3_net is not None and c2ms_jobs:
                with torch.no_grad():
                    for j0 in range(0, len(c2ms_jobs), 128):
                        bg_v3 = collate_c2ms_v3_records(c2ms_jobs[j0 : j0 + 128])
                        bg_v3 = {k: v.to(device, non_blocking=True) for k, v in bg_v3.items()}
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                            lq_v3, sl_v3 = c2ms_v3_net(bg_v3)
                        c_sc = compute_c2ms_v3_metrics(lq_v3, sl_v3, bg_v3)["combo_score"].cpu().numpy()
                        for (pi, gi), cv in zip(c2ms_pos[j0 : j0 + 128], c_sc):
                            rewards[pi, gi] += 0.35 * float(cv)
            return rewards, n_val, n_om, n_hit, n_ref_copy

        @torch.no_grad()
        def _eval_unseen_rlvr(g_eval: int = 6) -> Tuple[float, float, float, float]:
            model.eval()
            tot_r, tot_om, tot_gt, tot_mol_gt, tot_n, tot_m = 0.0, 0, 0, 0, 0, 0
            for vb in val_rl_loader:
                bp_v = vb["feat"].shape[0]
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    mem_v, mask_v, dgl_v = model.encode_spec_memory(
                        vb["feat"].to(device), vb["mzs"].to(device), vb["ints"].to(device),
                        vb["lengths"].to(device), vb["spec_glob_b6"].to(device), vb["peak_b6"].to(device),
                    )
                    g_seqs, _ = model.sample_prefix_edit(
                        mem_v, mask_v, vb["ref_ids"].to(device), vb["ref_pad"].to(device),
                        dgl_v, vb["has_ref"].to(device), num_samples=g_eval, max_len=148,
                        temperature=0.80, top_p=0.92, use_mt=True, rl_stochastic_anchor=False,
                    )
                g_cpu = g_seqs.reshape(bp_v * g_eval, -1).cpu().tolist()
                rw_v, _, om_v, hit_v, _ = _score_rollout_batch(vb["meta"], g_cpu, g_eval)
                tot_r += float(rw_v.sum())
                tot_om += om_v
                tot_gt += hit_v
                tot_n += bp_v * g_eval
                tot_m += bp_v
                for pi, m_rec in enumerate(vb["meta"]):
                    gt_ik = m_rec["ik14"]
                    if any(
                        (parse_valid_generated_smiles(tok.decode(g_cpu[pi * g_eval + gi])) or ("", ""))[1] == gt_ik
                        for gi in range(g_eval)
                    ):
                        tot_mol_gt += 1
            mean_r = tot_r / max(tot_n, 1)
            om_rate = tot_om / max(tot_n, 1)
            mol_gt_rate = tot_mol_gt / max(tot_m, 1)
            comp_sc = mean_r + 0.25 * om_rate + 0.40 * mol_gt_rate
            return comp_sc, mean_r, om_rate, mol_gt_rate

        v0_sc, v0_r, v0_om, v0_gt = _eval_unseen_rlvr()
        log(f"[Backbone-6 ({arch}) RLVR Step-0 Unseen-Val] score={v0_sc:.4f} | R={v0_r:.4f} | on_mass={100*v0_om:.1f}% | mol_gt@{6}={100*v0_gt:.2f}%")
        history.append({"stage": "rlvr_val", "step": 0, "val_score": round(v0_sc, 5), "val_R": round(v0_r, 5), "val_on_mass": round(v0_om, 5), "val_mol_gt": round(v0_gt, 5)})
        best_rl_score = v0_sc
        best_rl_state = copy.deepcopy(best_sft_state)

        G = 8
        beta_kl = 0.045
        sft_anchor_coef = 0.12
        eval_every = max(40, rlvr_steps // 4)
        t_rl = time.time()
        rew_h, val_h, om_h, hit_h, copy_err_h = [], [], [], [], []

        for step_rl in range(1, rlvr_steps + 1):
            try:
                b = next(rl_iter)
            except StopIteration:
                rl_iter = iter(rl_loader)
                b = next(rl_iter)

            B_p = b["feat"].shape[0]
            ft = b["feat"].to(device)
            mz = b["mzs"].to(device)
            it = b["ints"].to(device)
            ln = b["lengths"].to(device)
            sg = b["spec_glob_b6"].to(device)
            pf = b["peak_b6"].to(device)
            ri = b["ref_ids"].to(device)
            rp = b["ref_pad"].to(device)
            hr = b["has_ref"].to(device)
            ti_gt = b["tgt_in"].to(device)
            to_gt = b["tgt_out"].to(device)
            metas = b["meta"]

            model.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                mem_e, mask_e, dgl_e = model.encode_spec_memory(ft, mz, it, ln, sg, pf)
                gen_seqs, _ = model.sample_prefix_edit(
                    mem_e, mask_e, ri, rp, dgl_e, hr,
                    num_samples=G, max_len=148, temperature=0.80, top_p=0.92, use_mt=True, rl_stochastic_anchor=True, rl_anchor_temp=0.40,
                )

            gen_cpu = gen_seqs.reshape(B_p * G, -1).cpu().tolist()
            rewards, n_val, n_om, n_hit, n_ref_copy = _score_rollout_batch(metas, gen_cpu, G)

            rew_h.append(float(rewards.mean()))
            val_h.append(n_val / float(B_p * G))
            om_h.append(n_om / float(B_p * G))
            hit_h.append(n_hit / float(B_p * G))
            copy_err_h.append(n_ref_copy / float(B_p * G))

            r_t = torch.from_numpy(rewards).to(device)
            r_mean = r_t.mean(dim=1, keepdim=True)
            r_std = r_t.std(dim=1, keepdim=True)
            active_grp = r_std.squeeze(1) > 1e-3
            if not bool(active_grp.any()):
                sched_rl.step()
                continue
            adv = ((r_t - r_mean) / (r_std + 0.05)).clamp(-2.5, 2.5).reshape(-1)

            seq_in_l, seq_out_l = [], []
            for seq in gen_cpu:
                body = []
                for tid in seq[1:]:
                    if tid in (tok.eos_idx, tok.pad_idx):
                        break
                    body.append(int(tid))
                if not body:
                    body = [tok.unk_idx]
                seq_in_l.append([tok.bos_idx] + body)
                seq_out_l.append(body + [tok.eos_idx])

            max_rt = max(len(x) for x in seq_in_l)
            rl_in = torch.full((B_p * G, max_rt), tok.pad_idx, dtype=torch.long, device=device)
            rl_out = torch.full((B_p * G, max_rt), tok.pad_idx, dtype=torch.long, device=device)
            for idx_s, (si, so) in enumerate(zip(seq_in_l, seq_out_l)):
                rl_in[idx_s, :len(si)] = torch.tensor(si, dtype=torch.long, device=device)
                rl_out[idx_s, :len(so)] = torch.tensor(so, dtype=torch.long, device=device)
            tok_mask = (rl_out != tok.pad_idx).float()
            seq_lens = tok_mask.sum(dim=1).clamp(min=1.0)

            model.train()
            model.b3_encoder.eval()
            opt_rl.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                mem_tr, mask_tr, dgl_tr = model.encode_spec_memory(ft, mz, it, ln, sg, pf)
                logits_gt = model.decode_from_spec_mem(ti_gt, mem_tr, mask_tr, ri, rp, dgl_tr, hr)
                ce_gt = F.cross_entropy(logits_gt.float().view(-1, logits_gt.shape[-1]), to_gt.view(-1), ignore_index=tok.pad_idx)

                mem_rep = mem_tr.repeat_interleave(G, dim=0)
                mask_rep = mask_tr.repeat_interleave(G, dim=0)
                ri_rep = ri.repeat_interleave(G, dim=0)
                rp_rep = rp.repeat_interleave(G, dim=0)
                dgl_rep = dgl_tr.repeat_interleave(G, dim=0)
                hr_rep = hr.repeat_interleave(G, dim=0)
                logits_pi = model.decode_from_spec_mem(rl_in, mem_rep, mask_rep, ri_rep, rp_rep, dgl_rep, hr_rep)
                with torch.no_grad():
                    mem_r0, mask_r0, dgl_r0 = ref_policy.encode_spec_memory(ft, mz, it, ln, sg, pf)
                    logits_ref = ref_policy.decode_from_spec_mem(
                        rl_in, mem_r0.repeat_interleave(G, dim=0), mask_r0.repeat_interleave(G, dim=0),
                        ri_rep, rp_rep, dgl_r0.repeat_interleave(G, dim=0), hr_rep,
                    )

            logp_pi = F.log_softmax(logits_pi.float(), dim=-1)
            logp_ref = F.log_softmax(logits_ref.float(), dim=-1)
            tok_lp_pi = logp_pi.gather(2, rl_out.unsqueeze(-1)).squeeze(-1) * tok_mask
            tok_lp_ref = logp_ref.gather(2, rl_out.unsqueeze(-1)).squeeze(-1) * tok_mask
            diff_lp = (tok_lp_ref - tok_lp_pi).clamp(-8.0, 8.0)
            kl_tok = (torch.exp(diff_lp) - diff_lp - 1.0) * tok_mask

            grp_active_flat = active_grp.repeat_interleave(G).float()
            pg_loss = -(adv.detach() * (tok_lp_pi.sum(dim=1) / seq_lens) - beta_kl * (kl_tok.sum(dim=1) / seq_lens))
            loss_rl = (pg_loss * grp_active_flat).sum() / grp_active_flat.sum().clamp(min=1.0) + sft_anchor_coef * ce_gt

            loss_rl.backward()
            torch.nn.utils.clip_grad_norm_(rl_trainable, 0.8)
            opt_rl.step()
            sched_rl.step()

            if step_rl % eval_every == 0 or step_rl == rlvr_steps:
                v_sc, v_r, v_om, v_gt = _eval_unseen_rlvr()
                log(
                    f"[Backbone-6 ({arch}) RLVR step {step_rl}/{rlvr_steps}] "
                    f"train_R={np.mean(rew_h[-eval_every:]):.4f} (om={100*np.mean(om_h[-eval_every:]):.1f}%, copy={100*np.mean(copy_err_h[-eval_every:]):.2f}%) | "
                    f"UNSEEN_VAL score={v_sc:.4f} (R={v_r:.4f}, om={100*v_om:.1f}%, mol_gt@6={100*v_gt:.2f}%) | {time.time()-t_rl:.1f}s"
                )
                history.append({
                    "stage": "rlvr",
                    "step": step_rl,
                    "mean_reward": round(float(np.mean(rew_h[-eval_every:])), 5),
                    "valid_rate": round(float(np.mean(val_h[-eval_every:])), 5),
                    "on_mass_rate": round(float(np.mean(om_h[-eval_every:])), 5),
                    "gt_hit_rate": round(float(np.mean(hit_h[-eval_every:])), 5),
                    "ref_copy_rate": round(float(np.mean(copy_err_h[-eval_every:])), 5),
                    "val_score": round(v_sc, 5),
                    "val_R": round(v_r, 5),
                    "val_on_mass": round(v_om, 5),
                    "val_mol_gt": round(v_gt, 5),
                })
                if v_sc >= best_rl_score:
                    best_rl_score = v_sc
                    best_rl_state = model.export_compact_fp16_state()

        # Select optimal WiSE-FT blend alpha in {0.65, 0.80, 1.00} on unseen validation molecules!
        best_wise_state = best_rl_state
        best_wise_sc = best_rl_score
        best_alpha = 1.0
        for alpha_w in (0.65, 0.80):
            cand_w: Dict[str, Any] = {
                "arch": arch,
                "use_kmd_vernier": bool(use_kmd_vernier),
                "min_ref_retr_score": float(eff_min_rs),
                **{sk: {} for sk in state_sec_keys},
            }
            for sec_k in state_sec_keys:
                for pk in best_rl_state[sec_k]:
                    t_r = best_rl_state[sec_k][pk]
                    if t_r.is_floating_point():
                        cand_w[sec_k][pk] = (alpha_w * t_r.float() + (1.0 - alpha_w) * best_sft_state[sec_k][pk].float()).half()
                    else:
                        cand_w[sec_k][pk] = t_r
            model.load_compact_state(cand_w)
            w_sc, w_r, w_om, w_gt = _eval_unseen_rlvr()
            log(f"[Backbone-6 ({arch}) WiSE-FT alpha={alpha_w:.2f}] unseen_score={w_sc:.4f} | R={w_r:.4f} | om={100*w_om:.1f}% | mol_gt@6={100*w_gt:.2f}%")
            if w_sc > best_wise_sc:
                best_wise_sc = w_sc
                best_wise_state = cand_w
                best_alpha = alpha_w
        history.append({"stage": "rlvr_wise_selected", "alpha": best_alpha, "val_score": round(best_wise_sc, 5)})
        torch.save({**best_wise_state, "history": history}, rlvr_ckpt_path)

    (out_dir / "backbone6_history.json").write_text(json.dumps(history, indent=2))
    log(
        f"[Backbone-6 ({arch})] Saved SFT-SWA ({swa_ckpt_path.stat().st_size/1e6:.1f} MB), "
        f"RLVR ({rlvr_ckpt_path.stat().st_size/1e6:.1f} MB), & Atlas ({atlas_npz_path.stat().st_size/1e6:.1f} MB)"
    )
    return swa_ckpt_path, rlvr_ckpt_path, atlas_npz_path


def _mask_cols_grad(grad: torch.Tensor, freeze_cols: int) -> torch.Tensor:
    g = grad.clone()
    g[:, :freeze_cols] = 0.0
    return g


def _self_test() -> None:
    import tempfile
    from lm.backbone4_core_rooted import Backbone4CoreRootedNet

    t0 = time.time()
    dev = torch.device("cpu")
    b3_local = Path("results/kaggle_substructure_fpnet/spec2smiles_b3_gyro_swa_fp16.pt")
    if not b3_local.exists():
        b3_local = Path("/content/models/spec2smiles_b3_gyro_swa_fp16.pt")
    assert b3_local.exists(), f"Missing b3 prototype at {b3_local}"

    b3_proto, tok, scaler, _ = load_frozen_b3_prototype(b3_local, dev)
    b6 = Backbone6Ref2MolNet(b3_proto, arch="prefix_edit_v2", use_kmd_vernier=False).eval()

    # 1. Verify exact numerical equivalence between parallel forward() and KV-cached prefill+step for v2!
    B_t, S_t, T_t = 3, 12, 9
    mem_t = torch.randn(B_t, S_t, b3_proto.d_model)
    mpad_t = torch.zeros(B_t, S_t, dtype=torch.bool)
    mpad_t[1, 9:] = True
    rids_t = torch.zeros(B_t, 14, dtype=torch.long)
    rpad_t = torch.ones(B_t, 14, dtype=torch.bool)
    rids_t[0, :14] = torch.randint(4, 90, (14,))
    rpad_t[0, :14] = False
    rids_t[1, :6] = torch.randint(4, 90, (6,))
    rpad_t[1, :6] = False
    href_t = torch.tensor([True, True, False])
    dgl_t = torch.randn(B_t, B6_DELTA_GLOB_EXTRA)
    tgt_t = torch.randint(4, 90, (B_t, T_t))
    tgt_t[:, 0] = tok.bos_idx

    with torch.no_grad():
        assert b6.prefix_decoder is not None
        logits_par = b6.prefix_decoder(tgt_t, mem_t, mpad_t, rids_t, rpad_t, dgl_t, href_t)
        kvc, skv, mp_r, lp_r, pv_r = b6.prefix_decoder.prefill_prefix_kv(
            mem_t, mpad_t, rids_t, rpad_t, dgl_t, href_t, num_samples=1
        )
        step_logits = []
        for s in range(T_t):
            step_logits.append(b6.prefix_decoder.forward_step_prefix(tgt_t[:, s : s + 1], s, kvc, skv, mp_r, lp_r, pv_r))
        logits_step = torch.stack(step_logits, dim=1)
    kv_diff = float((logits_par - logits_step).abs().max().item())
    assert kv_diff < 1e-4, f"Prefix-Edit KV cache mismatch: {kv_diff}"

    # 2. Verify CrossMemRef2Mol v3 (`arch='cross_mem_v3'`, `use_kmd_vernier=True`) warmstart from B4-v2 SWA!
    b4_v2 = Backbone4CoreRootedNet(b3_proto, dropout=0.0, use_kmd_vernier=True).eval()
    # Perturb B4-v2 weights slightly so zero-init trivial equality cannot mask a copy bug!
    with torch.no_grad():
        b4_v2.mem_refiner.glob_proj[2].weight.normal_(0.0, 0.02)
        b4_v2.mem_refiner.peak_f1234_proj[2].weight.normal_(0.0, 0.02)
        assert b4_v2.mem_refiner.kmd_vernier is not None
        b4_v2.mem_refiner.kmd_vernier.glob_proj[2].weight.normal_(0.0, 0.02)
        b4_v2.mem_refiner.kmd_vernier.peak_proj[2].weight.normal_(0.0, 0.02)
    b4_sd_fp32 = {
        "use_kmd_vernier": True,
        "mem_refiner": {k: v.clone() for k, v in b4_v2.mem_refiner.state_dict().items()},
        "core_decoder": {k: v.clone() for k, v in b4_v2.core_decoder.state_dict().items() if not k.startswith("_rope.")},
    }
    b6_v3 = Backbone6Ref2MolNet(b3_proto, dropout=0.0, arch="cross_mem_v3", use_kmd_vernier=True).eval()
    b6_v3.warmstart_from_b4_swa(b4_sd_fp32)

    ft_test = torch.randn(2, 8)
    mz_test = torch.tensor([[121.05, 167.03, 317.07, 0.0], [153.02, 303.05, 0.0, 0.0]], dtype=torch.float32)
    it_test = torch.tensor([[0.4, 0.7, 1.0, 0.0], [0.5, 1.0, 0.0, 0.0]], dtype=torch.float32)
    ln_test = torch.tensor([3, 2], dtype=torch.long)
    sg4 = torch.randn(2, V3_SPEC_GLOB_DIM)
    pf4 = torch.randn(2, 4, B4_PEAK_F1234_DIM)
    sg6_null = torch.cat([sg4, torch.zeros(2, B6_DELTA_GLOB_EXTRA)], dim=-1)
    pf6_null = torch.cat([pf4, torch.zeros(2, 4, B6_DELTA_PEAK_EXTRA)], dim=-1)
    rids_null = torch.zeros(2, 5, dtype=torch.long)
    rpad_null = torch.ones(2, 5, dtype=torch.bool)
    href_null = torch.zeros(2, dtype=torch.bool)

    with torch.no_grad():
        y_b4 = b4_v2(ft_test, mz_test, it_test, ln_test, sg4, pf4, tgt_t[:2])
        y_b6_null = b6_v3(ft_test, mz_test, it_test, ln_test, sg6_null, pf6_null, rids_null, rpad_null, href_null, tgt_t[:2])
    warm_diff = float((y_b4 - y_b6_null).abs().max().item())
    assert warm_diff < 1e-4, f"B6-v3 Step-0 null-ref warmstart mismatch vs B4-v2: {warm_diff}"

    # Verify round-trip state export/load between v3 and v2 on a single instance!
    st_v3 = b6_v3.export_compact_fp16_state()
    b6_reload = Backbone6Ref2MolNet(b3_proto).eval()
    b6_reload.load_compact_state(st_v3)
    assert b6_reload.arch == "cross_mem_v3" and b6_reload.mem_refiner.kmd_vernier is not None

    # 3. Verify BioEdit exact-mass transduction & Forward Differential ΔC2MS-AVI + CrossMem v3 pool scoring
    quercetin = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
    kaempferol = "O=c1c(O)c(-c2ccc(O)cc2)oc2cc(O)cc(O)c12"
    isoquercitrin = "O=c1c(OC2OC(CO)C(O)C(O)C2O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
    rhamnetin = "COc1cc(O)c2c(=O)c(O)c(-c3ccc(O)c(O)c3)oc2c1"
    isorhamnetin = "COc1cc(-c2oc3cc(O)cc(O)c3c(=O)c2O)ccc1O"

    edits_q_to_isoq = enumerate_biosynthetic_edits_v2(quercetin, 464.0955)
    isoq_ik = Chem.MolToInchiKey(Chem.MolFromSmiles(isoquercitrin))[:14]
    assert isoq_ik in edits_q_to_isoq, "BioEdit failed to map Quercetin -> Isoquercitrin!"

    rng = np.random.default_rng(7)
    proj_128 = rng.standard_normal((1280, 128)).astype(np.float32) / math.sqrt(1280)
    atlas = CompactReferenceAtlas.from_raw_profiles(
        iks=["REF_QUER_00001", "REF_KAEM_00002", "REF_ISOQ_00003"],
        smis=[quercetin, kaempferol, isoquercitrin],
        ion_sign=np.array([1, 1, 1], dtype=np.int8),
        neutral_mass=np.array([302.0427, 286.0477, 464.0955], dtype=np.float32),
        prec_mz=np.array([303.0500, 287.0550, 465.1028], dtype=np.float32),
        mzs_list=[
            np.array([153.018, 229.050, 257.045, 303.050], dtype=np.float32),
            np.array([153.018, 213.055, 287.055], dtype=np.float32),
            np.array([153.018, 303.050, 465.103], dtype=np.float32),
        ],
        ints_list=[
            np.array([0.55, 0.25, 0.20, 1.00], dtype=np.float32),
            np.array([0.40, 0.25, 1.00], dtype=np.float32),
            np.array([0.25, 0.95, 1.00], dtype=np.float32),
        ],
        emb_128_int8=rng.integers(-80, 80, size=(3, 128), dtype=np.int8),
        proj_128=proj_128,
        tok=tok,
    )
    with tempfile.TemporaryDirectory() as td:
        ap = Path(td) / "mini_atlas.npz"
        atlas.save_npz(ap)
        atlas = CompactReferenceAtlas.load_npz(ap)

    mini_c2ms = DualLineGraphC2MSNet(C2MSConfig(d_model=64, n_heads=4, n_layers=1, n_frag_layers=1)).eval()
    dummy_pools = {
        "m1": {
            "IK_RHAM000001": {"smiles": rhamnetin, "mass": 316.0583, "votes": 4.0, "tf_prob_mean": 0.10, "c2ms_combo": 0.62},
            "IK_ISOR000002": {"smiles": isorhamnetin, "mass": 316.0583, "votes": 4.0, "tf_prob_mean": 0.10, "c2ms_combo": 0.62},
        }
    }
    dummy_specs = {
        "m1": [{
            "mz": np.array([167.034, 243.066, 317.066], dtype=np.float32),
            "it": np.array([0.60, 0.30, 1.00], dtype=np.float32),
            "feat": np.array([1.0, 317.066, 25.0, 3.0, 0.0, 0.0, 1.0073, 316.0583], dtype=np.float32),
            "prec": 317.066,
            "ce_resolved": 25.0,
            "ion_mode": 1.0,
            "adduct": "[M+H]+",
        }]
    }
    refs_m, avi_m = compute_pool_differential_avi(
        atlas, tok, b3_proto, scaler, dummy_pools, dummy_specs, {"m1": 316.0583}, dev, c2ms_v2_net=mini_c2ms
    )
    assert "IK_RHAM000001" in avi_m["m1"] and "avi_diff_c2ms" in avi_m["m1"]["IK_RHAM000001"]

    res6_v3 = score_and_augment_pools_with_backbone6(
        b6_reload, atlas, tok, scaler, dummy_pools, dummy_specs, {"m1": 316.0583}, dev,
        refs_by_mol=refs_m, samples_per_spec_ref1=2, samples_per_spec_ref2=2, samples_per_spec_ref3=0,
        merged_samples_ref1=0, merged_samples_ref2=0, merged_samples_ref3=0, enable_bioedit=True, tf_top_k=8,
    )
    rham_ik = Chem.MolToInchiKey(Chem.MolFromSmiles(rhamnetin))[:14]
    assert rham_ik in res6_v3["m1"] and res6_v3["m1"][rham_ik]["bioedit_support"] > 0.0
    print(
        f"  Backbone6 v2+v3 (CrossMemRef2Mol + KMD Vernier + BioEdit + Forward ΔC2MS-AVI) self-test OK in {time.time()-t0:.2f}s | "
        f"kv_diff={kv_diff:.7f} | warm_diff={warm_diff:.7f} | n_b6_cands={len(res6_v3['m1'])}"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self_test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        _self_test()
    else:
        ap.print_help()
