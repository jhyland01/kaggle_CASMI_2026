"""Backbone-5: Cleavage/Charge-Anchor-Rooted SMILES + Heavy-NP Curriculum + Bridge-Physics GyroRefiner + C2MS-v3 RLVR.

Targets the exact 265/500 Hard-NP-500 natural-product misses remaining after v71 (Canonical 9-Policy + Backbone-4 Murcko-Hub):
  - Audit finding on Hard-NP-500: 89.4% of v71 misses have MW >= 350 Da, 87.2% have >= 2 rings, 81.9% contain an
    exocyclic N/O/S cleavage bridge (glycosidic/ester O, amide/amine N), and 79.2% are nitrogenous alkaloids/peptides/amides.
  1. Deterministic Graph-Invariant Cleavage/Charge-Anchor-Rooted SMILES (`canonical_to_anchor_rooted_smiles`):
     - Roots `Chem.MolToSmiles(mol, canonical=True, rootedAtAtom=anchor_idx)` at the central exocyclic protonation /
       CID-cleavage heteroatom bridge (Tier 4 internal N/P/S -> Tier 3 internal glycosidic/ester O -> Tier 2 sp2 C=O/C=N ->
       Tier 1 heteroatom-bonded bridgehead C), breaking ties by exocyclic bridge status, closeness centrality, and canonical rank.
     - Emits multi-domain natural products as `X(domain_1)domain_2` right from the CID cleavage bond, aligning `domain_1` and
       `domain_2` directly with the observed MS2 fragment peak `m(A)` and complementary neutral loss `M - m(A)`.
     - 100.0% distinct from Canonical SMILES and 97.4% distinct from Backbone-4 Murcko-Hub SMILES across v71's Hard-NP-500 misses.
  2. Bridge-Physics Memory Refiner (`AnchorBridgeGyroMemoryRefiner`):
     - Augments F1-F4 CLEAN/2D-COS features with exact Nitrogen-rule nominal mass parity, mass defect, B/Y complementary
       ion-pair resonance (`m_i + m_j = M + 2*carrier`), glycosidic/acyl neutral-loss resonances, and per-peak fragment mass fraction.
  3. Leak-Free Heavy-NP Curriculum SFT+SWA (3 epochs, 2x oversampled multi-ring/bridge NPs >= 300 Da) + trl#7760 C2MS-v3 RLVR.

Strictly 100% de-novo / first-principles (LIB_WEIGHT = 0.0, zero external compound databases).
"""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import inspect
import json
import math
import os
import pickle
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Descriptors import ExactMolWt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from collections import defaultdict
from lm.backbone4_core_rooted import (
    load_frozen_b3_prototype,
    parse_valid_generated_smiles,
)
from lm.c2ms_linegraph import build_leak_free_c2ms_splits, log
from lm.c2ms_v3_physics import (
    DualLineGraphC2MSNetV3,
    V3_SPEC_GLOB_DIM,
    collate_c2ms_v3_records,
    compute_c2ms_v3_metrics,
    extract_c2ms_v3_graph,
    load_c2ms_v3_checkpoint,
    prepare_clean_f1234_spectrum,
)
from lm.kmd_vernier import MultiBaseKMDVernier
from lm.s2s_train import (
    RobustFeatureScaler,
    SmilesTokenizer,
    SpectralSmilesTransformer,
    merge_molecule_peaks,
)

RDLogger.DisableLog("rdApp.*")

B5_GLOB_EXTRA_DIM = 8
B5_GLOB_TOTAL_DIM = V3_SPEC_GLOB_DIM + B5_GLOB_EXTRA_DIM  # 36 + 8 = 44
B5_PEAK_DIM = 10  # 6 (F1-F4 CLEAN/2D-COS) + 4 (NL fraction, B/Y comp partner, glycoside NL flag, N-rule parity)

_GLYCO_NLS = np.array([132.042259, 146.057909, 162.052824, 176.032088, 294.095082, 308.110732, 324.105647], dtype=np.float64)
_ACYL_NLS = np.array([17.026549, 18.010565, 27.994915, 42.010565, 43.989829, 60.021129, 146.036779, 162.031694, 176.047344], dtype=np.float64)


# ==============================================================================
# 1. Deterministic Graph-Invariant Cleavage/Charge-Anchor-Rooted SMILES
# ==============================================================================
def canonical_to_anchor_rooted_smiles(smi: str) -> str:
    """Maps any SMILES to its unique, atom-permutation-invariant Cleavage/Charge-Anchor-Rooted SMILES."""
    from rdkit import Chem

    if not smi:
        return smi
    mol = Chem.MolFromSmiles(smi)
    if mol is None or mol.GetNumAtoms() <= 1:
        return smi
    c_smi = Chem.MolToSmiles(mol, canonical=True)
    if "." in c_smi:
        return c_smi
    mol = Chem.MolFromSmiles(c_smi)
    if mol is None or mol.GetNumAtoms() <= 1:
        return c_smi

    n = mol.GetNumAtoms()
    ri = mol.GetRingInfo()
    atom_n_rings = [ri.NumAtomRings(i) for i in range(n)]

    dmat = Chem.GetDistanceMatrix(mol)
    inv_d = np.where(dmat > 0, 1.0 / np.maximum(dmat, 1.0), 0.0)
    closeness = inv_d.sum(axis=1) / max(n - 1, 1)
    canon_ranks = list(Chem.CanonicalRankAtoms(mol))

    best_key = None
    best_idx = 0
    for i in range(n):
        at = mol.GetAtomWithIdx(i)
        z = at.GetAtomicNum()
        d_i = at.GetDegree()
        is_hetero = z not in (1, 6)

        has_dbl_het = False
        has_sgl_het = False
        for b in at.GetBonds():
            oth = b.GetOtherAtom(at).GetAtomicNum()
            if oth not in (1, 6):
                if b.GetBondTypeAsDouble() >= 1.5 and not b.GetIsAromatic():
                    has_dbl_het = True
                else:
                    has_sgl_het = True

        # MS/MS protonation & CID cleavage bridge priority hierarchy:
        # Tier 4: Internal amine / amide / heterocyclic N, P, S (d >= 2)
        # Tier 3: Internal glycosidic / ester / ether / lactone O (d >= 2)
        # Tier 2: Carbonyl / imine / carboxyl sp2 carbon (C=O, C=N) or terminal N/S
        # Tier 1: Heteroatom-bonded bridgehead carbon (C-O / C-N, d >= 2) or terminal O/halogen
        # Tier 0: Plain hydrocarbon atom
        if z in (7, 15, 16) and d_i >= 2:
            func_tier = 4
        elif z == 8 and d_i >= 2:
            func_tier = 3
        elif (z == 6 and has_dbl_het) or (is_hetero and d_i == 1 and z in (7, 16)):
            func_tier = 2
        elif (z == 6 and has_sgl_het and d_i >= 2) or is_hetero:
            func_tier = 1
        else:
            func_tier = 0

        is_exo_bridge = 1 if (d_i >= 2 and atom_n_rings[i] == 0) else 0
        score = (
            func_tier,
            is_exo_bridge,
            round(float(closeness[i]) + 0.06 * min(d_i, 4), 6),
            -int(canon_ranks[i]),
        )
        if best_key is None or score > best_key:
            best_key = score
            best_idx = i

    return Chem.MolToSmiles(mol, canonical=True, rootedAtAtom=int(best_idx))


def smiles_heavy_np_curriculum_meta(smi: str) -> Tuple[int, int, int]:
    """Returns (n_rings, has_exo_hetero_bridge, has_nitrogen) for leak-free curriculum weighting."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return 0, 0, 0
    ri = mol.GetRingInfo()
    n_rings = ri.NumRings()
    has_exo = 0
    has_n = 0
    for i in range(mol.GetNumAtoms()):
        at = mol.GetAtomWithIdx(i)
        z = at.GetAtomicNum()
        if z == 7:
            has_n = 1
        if z in (7, 8, 15, 16) and at.GetDegree() >= 2 and ri.NumAtomRings(i) == 0:
            has_exo = 1
    return n_rings, has_exo, has_n


# ==============================================================================
# 2. Multi-Spectrum F1-F4 + Exocyclic Cleavage-Bridge Physics Conditioning
# ==============================================================================
def prepare_b5_spectrum_and_bridge_phys(
    raw_mz: np.ndarray,
    raw_int: np.ndarray,
    raw_feat8: np.ndarray,
    scaler: RobustFeatureScaler,
    sibling_specs: Optional[Sequence[Tuple[np.ndarray, np.ndarray, float]]] = None,
    max_peaks: int = 128,
    min_peak_rel_int: float = 0.002,
    min_keep_peaks: int = 8,
) -> Dict[str, Any]:
    """Prepares GyroCascade inputs PLUS 44-d global & 10-d per-peak cleavage-bridge + F1-F4 physics tensors."""
    feat_scaled = scaler.transform(np.asarray(raw_feat8[:8], dtype=np.float32))
    ion_pos = float(raw_feat8[0]) > 0.5
    prec_mz = float(raw_feat8[1])
    ce_ev = float(raw_feat8[2]) if np.isfinite(raw_feat8[2]) and raw_feat8[2] > 0 else 30.0
    neutral_mass = float(raw_feat8[7]) if (len(raw_feat8) >= 8 and np.isfinite(raw_feat8[7]) and raw_feat8[7] > 10.0) else max(prec_mz - (1.007276 if ion_pos else -1.007276), 12.0)
    carrier_shift = prec_mz - neutral_mass

    mz_a = np.asarray(raw_mz, dtype=np.float64)
    it_a = np.asarray(raw_int, dtype=np.float64)
    v = np.isfinite(mz_a) & np.isfinite(it_a) & (it_a > 0.0)
    mz_c = mz_a[v]
    it_c = it_a[v]
    if len(mz_c) > 1:
        o = np.argsort(mz_c)
        mz_c, it_c = mz_c[o], it_c[o]

    sp_clean = prepare_clean_f1234_spectrum(
        mz_c, it_c, prec_mz=prec_mz, ce_ev=ce_ev, sibling_specs=sibling_specs, max_peaks=max_peaks
    )

    k = len(mz_c)
    if k > 0:
        imax = float(it_c.max())
        it_norm = (it_c / imax) if imax > 0.0 else it_c
        if min_peak_rel_int > 0.0 and k > min_keep_peaks:
            km = it_norm >= min_peak_rel_int
            if int(km.sum()) >= min_keep_peaks:
                mz_s, it_s = mz_c[km], it_norm[km]
            else:
                ti = np.argpartition(-it_norm, min_keep_peaks)[:min_keep_peaks]
                ti = ti[np.argsort(mz_c[ti])]
                mz_s, it_s = mz_c[ti], it_norm[ti]
        else:
            mz_s, it_s = mz_c, it_norm
        if len(mz_s) > max_peaks:
            ti = np.argpartition(-it_s, max_peaks)[:max_peaks]
            ti = ti[np.argsort(mz_s[ti])]
            mz_s, it_s = mz_s[ti], it_s[ti]
    else:
        mz_s = np.array([100.0], dtype=np.float64)
        it_s = np.array([1.0], dtype=np.float64)

    K = len(mz_s)
    peak_b5 = np.zeros((K, B5_PEAK_DIM), dtype=np.float32)
    cmz = sp_clean["obs_mz"]
    if len(cmz) > 0 and K > 0:
        idx_r = np.clip(np.searchsorted(cmz, mz_s), 0, len(cmz) - 1)
        idx_l = np.clip(idx_r - 1, 0, len(cmz) - 1)
        use_l = np.abs(cmz[idx_l] - mz_s) < np.abs(cmz[idx_r] - mz_s)
        bp = np.where(use_l, idx_l, idx_r)
        matched = np.abs(cmz[bp] - mz_s) <= 0.008
        if np.any(matched):
            m_pos = bp[matched]
            r1 = sp_clean["obs_r_m1"][m_pos]
            r2 = sp_clean["obs_r_m2"][m_pos]
            peak_b5[matched, 0] = sp_clean["obs_ce_slope"][m_pos] / 3.0
            peak_b5[matched, 1] = (r1 >= 0.0).astype(np.float32)
            peak_b5[matched, 2] = np.maximum(r1, 0.0)
            peak_b5[matched, 3] = (r2 >= 0.0).astype(np.float32)
            peak_b5[matched, 4] = np.maximum(r2, 0.0)
            peak_b5[matched, 5] = np.sqrt(np.maximum(sp_clean["obs_p"][m_pos], 0.0))

    # Cleavage-bridge per-peak & global physics features
    nl_da = prec_mz - mz_s  # [K]
    peak_b5[:, 6] = np.clip(nl_da / max(neutral_mass, 1.0), -0.05, 1.05).astype(np.float32)

    # B/Y complementary ion pair resonance: m_i + m_j ≈ M_neutral + 2 * carrier_shift (±15 mDa)
    target_pair_sum = neutral_mass + 2.0 * carrier_shift
    comp_mz_target = target_pair_sum - mz_s
    idx_cr = np.clip(np.searchsorted(mz_s, comp_mz_target), 0, K - 1)
    idx_cl = np.clip(idx_cr - 1, 0, K - 1)
    best_c = np.where(np.abs(mz_s[idx_cl] - comp_mz_target) < np.abs(mz_s[idx_cr] - comp_mz_target), idx_cl, idx_cr)
    comp_hit = (np.abs(mz_s[best_c] - comp_mz_target) <= 0.015) & (mz_s < prec_mz - 12.0)
    comp_partner_sqrt = np.where(comp_hit, np.sqrt(np.maximum(it_s[best_c], 0.0)), 0.0)
    peak_b5[:, 7] = comp_partner_sqrt.astype(np.float32)

    # Glycosidic neutral-loss match (from precursor OR intense fragment step)
    glyco_dist = np.min(np.abs(nl_da[:, None] - _GLYCO_NLS[None, :]), axis=1)
    glyco_hit = (glyco_dist <= 0.012).astype(np.float32)
    peak_b5[:, 8] = glyco_hit

    # Fragment Nitrogen-rule parity (odd vs even neutral fragment nominal mass)
    frag_neut_nom = np.rint(np.maximum(mz_s - carrier_shift, 0.0)).astype(np.int64)
    peak_b5[:, 9] = np.where((frag_neut_nom % 2) == 1, 1.0, -1.0).astype(np.float32)

    # Global 8-d anchor & cleavage summary
    nom_m = int(round(neutral_mass))
    n_rule_odd = 1.0 if (nom_m % 2 == 1) else -1.0
    mass_defect_norm = float(np.clip((neutral_mass - nom_m) / 0.25, -2.0, 2.0))
    max_comp_pair = float(np.max(np.sqrt(np.maximum(it_s, 0.0)) * comp_partner_sqrt)) if K > 0 else 0.0
    max_glyco_int = float(np.max(np.sqrt(np.maximum(it_s, 0.0)) * glyco_hit)) if K > 0 else 0.0
    acyl_dist = np.min(np.abs(nl_da[:, None] - _ACYL_NLS[None, :]), axis=1)
    acyl_hit = (acyl_dist <= 0.012).astype(np.float64)
    max_acyl_int = float(np.max(np.sqrt(np.maximum(it_s, 0.0)) * acyl_hit)) if K > 0 else 0.0
    non_prec_mask = mz_s < (prec_mz - 1.5)
    if np.any(non_prec_mask):
        sub_m = mz_s[non_prec_mask]
        sub_i = it_s[non_prec_mask]
        base_frag_ratio = float(sub_m[int(np.argmax(sub_i))] / max(prec_mz, 1.0))
    else:
        base_frag_ratio = float(mz_s[int(np.argmax(it_s))] / max(prec_mz, 1.0))

    extra_glob = np.array(
        [
            float(np.clip((neutral_mass - 300.0) / 150.0, -2.0, 3.0)),
            n_rule_odd,
            mass_defect_norm,
            1.0 if ion_pos else -1.0,
            max_comp_pair,
            max_glyco_int,
            max_acyl_int,
            float(np.clip(base_frag_ratio, 0.0, 1.2)),
        ],
        dtype=np.float32,
    )
    spec_glob_b5 = np.concatenate([sp_clean["spec_glob"].astype(np.float32), extra_glob], axis=0)

    return {
        "feat": feat_scaled.astype(np.float32),
        "mzs": mz_s.astype(np.float32),
        "ints": it_s.astype(np.float32),
        "spec_glob": spec_glob_b5,
        "peak_b5": peak_b5,
        "clean_spec": sp_clean,
    }


# ==============================================================================
# 3. AnchorBridgeGyroMemoryRefiner & Backbone5AnchorRootedNet
# ==============================================================================
class AnchorBridgeGyroMemoryRefiner(nn.Module):
    """Zero-init physics memory adapter injecting CLEAN/2D-COS + cleavage-bridge/N-rule + optional 8-base KMD vernier."""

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
            nn.Linear(B5_GLOB_TOTAL_DIM, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, n_prec_tokens * d_model),
        )
        nn.init.zeros_(self.glob_proj[2].weight)
        nn.init.zeros_(self.glob_proj[2].bias)

        self.glob_film = nn.Sequential(
            nn.Linear(B5_GLOB_TOTAL_DIM, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 2 * d_model),
        )
        nn.init.zeros_(self.glob_film[2].weight)
        nn.init.zeros_(self.glob_film[2].bias)

        self.peak_b5_proj = nn.Sequential(
            nn.Linear(B5_PEAK_DIM, d_model // 4),
            nn.SiLU(),
            nn.Linear(d_model // 4, d_model),
        )
        nn.init.zeros_(self.peak_b5_proj[2].weight)
        nn.init.zeros_(self.peak_b5_proj[2].bias)

        self.refiner_block = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.refiner_gate = nn.Parameter(torch.tensor(0.01))
        self.kmd_vernier: Optional[MultiBaseKMDVernier] = (
            MultiBaseKMDVernier(d_model=d_model, n_prec_tokens=n_prec_tokens, with_delta_mass=False)
            if use_kmd_vernier
            else None
        )

    def enable_kmd_vernier(self, enabled: bool) -> None:
        if enabled and self.kmd_vernier is None:
            dev = self.refiner_gate.device
            dt = self.refiner_gate.dtype
            self.kmd_vernier = MultiBaseKMDVernier(
                d_model=self.d_model, n_prec_tokens=self.n_prec_tokens, with_delta_mass=False
            ).to(device=dev, dtype=dt)
        elif (not enabled) and self.kmd_vernier is not None:
            self.kmd_vernier = None

    def forward(
        self,
        base_memory: torch.Tensor,
        src_key_padding_mask: torch.Tensor,
        spec_glob: torch.Tensor,
        peak_b5: torch.Tensor,
        feat_scaled: Optional[torch.Tensor] = None,
        mzs: Optional[torch.Tensor] = None,
        feat_median: Optional[torch.Tensor] = None,
        feat_scale: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, _, d = base_memory.shape
        n_p = self.n_prec_tokens
        dt = base_memory.dtype

        sg = spec_glob.to(dt)
        pf = peak_b5.to(dt)

        prec_delta = self.glob_proj(sg).view(bsz, n_p, d)
        peak_delta = self.peak_b5_proj(pf)
        valid_pk = (~src_key_padding_mask[:, n_p:]).unsqueeze(-1).to(dt)
        peak_delta = peak_delta * valid_pk

        if self.kmd_vernier is not None and feat_scaled is not None and mzs is not None and feat_median is not None and feat_scale is not None:
            kmd_p, kmd_pk = self.kmd_vernier(feat_scaled, mzs, valid_pk, feat_median, feat_scale, dt)
            prec_delta = prec_delta + kmd_p
            peak_delta = peak_delta + kmd_pk

        mem = torch.cat([base_memory[:, :n_p, :] + prec_delta, base_memory[:, n_p:, :] + peak_delta], dim=1)
        gamma, beta = self.glob_film(sg).chunk(2, dim=-1)
        mem = mem * (1.0 + 0.25 * torch.tanh(gamma).unsqueeze(1)) + 0.25 * beta.unsqueeze(1)

        ref_out = self.refiner_block(mem, src_key_padding_mask=src_key_padding_mask)
        g = torch.tanh(self.refiner_gate).to(dt)
        out = mem + g * (ref_out - mem)
        out = out * (~src_key_padding_mask).unsqueeze(-1).to(dt)
        return out


def _call_decode_from_memory(
    b3_encoder: SpectralSmilesTransformer,
    decoder: nn.Module,
    mem: torch.Tensor,
    mask: torch.Tensor,
    num_samples: int,
    max_len: int = 156,
    temperature: float = 0.80,
    top_p: float = 0.92,
    use_mt: bool = True,
    rl_stochastic_anchor: bool = False,
    rl_anchor_temp: float = 0.40,
):
    sig_params = inspect.signature(b3_encoder._decode_from_memory).parameters
    kw: Dict[str, Any] = {
        "num_samples": num_samples,
        "max_len": max_len,
        "temperature": temperature,
        "top_p": top_p,
        "return_sampler_probs": False,
    }
    if "use_multi_temp" in sig_params:
        kw["use_multi_temp"] = use_mt
    else:
        kw["use_mt"] = use_mt
    if "rl_stochastic_anchor" in sig_params:
        kw["rl_stochastic_anchor"] = rl_stochastic_anchor
    if "rl_anchor_temp" in sig_params:
        kw["rl_anchor_temp"] = rl_anchor_temp
    return b3_encoder._decode_from_memory(decoder, mem, mask, **kw)


class Backbone5AnchorRootedNet(nn.Module):
    """Wraps frozen GyroCascade encoder + trainable AnchorBridgeGyroMemoryRefiner + Anchor-Rooted SmilesDecoder."""

    def __init__(self, b3_proto: SpectralSmilesTransformer, dropout: float = 0.05, use_kmd_vernier: bool = False):
        super().__init__()
        self.b3_encoder = b3_proto
        for p in self.b3_encoder.parameters():
            p.requires_grad_(False)

        self.mem_refiner = AnchorBridgeGyroMemoryRefiner(
            d_model=b3_proto.d_model,
            nhead=b3_proto.nhead,
            n_prec_tokens=b3_proto.n_prec_tokens,
            dropout=dropout,
            use_kmd_vernier=use_kmd_vernier,
        )
        self.anchor_decoder = copy.deepcopy(b3_proto.smiles_decoder)
        self.anchor_decoder._rope = None
        for m in self.anchor_decoder.modules():
            if isinstance(m, nn.Dropout):
                m.p = float(dropout)
        for p in self.anchor_decoder.parameters():
            p.requires_grad_(True)

    def encode_memory(
        self,
        features: torch.Tensor,
        mzs: torch.Tensor,
        ints: torch.Tensor,
        lengths: torch.Tensor,
        spec_glob: torch.Tensor,
        peak_b5: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            self.b3_encoder.eval()
            base_mem, mask = self.b3_encoder.encode(features, mzs, ints, lengths)
        mem = self.mem_refiner(
            base_mem.detach(),
            mask,
            spec_glob,
            peak_b5,
            feat_scaled=features,
            mzs=mzs,
            feat_median=self.b3_encoder.feat_median,
            feat_scale=self.b3_encoder.feat_scale,
        )
        return mem, mask

    def forward(
        self,
        features: torch.Tensor,
        mzs: torch.Tensor,
        ints: torch.Tensor,
        lengths: torch.Tensor,
        spec_glob: torch.Tensor,
        peak_b5: torch.Tensor,
        tgt_in: torch.Tensor,
    ) -> torch.Tensor:
        mem, mask = self.encode_memory(features, mzs, ints, lengths, spec_glob, peak_b5)
        return self.anchor_decoder(tgt_in, mem=mem, mem_pad=mask)

    def export_compact_fp16_state(self) -> Dict[str, Any]:
        return {
            "use_kmd_vernier": bool(self.mem_refiner.kmd_vernier is not None),
            "mem_refiner": {
                k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
                for k, v in self.mem_refiner.state_dict().items()
            },
            "anchor_decoder": {
                k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
                for k, v in self.anchor_decoder.state_dict().items()
                if not k.startswith("_rope.")
            },
        }

    def load_compact_state(self, payload: Dict[str, Any], keep_kmd_vernier_if_missing: bool = False) -> None:
        mr_sd = {k: (v.float() if v.is_floating_point() else v) for k, v in payload["mem_refiner"].items()}
        ad_sd = {k: (v.float() if v.is_floating_point() else v) for k, v in payload["anchor_decoder"].items()}
        payload_has_kmd = bool(payload.get("use_kmd_vernier", any(k.startswith("kmd_vernier.") for k in mr_sd)))
        want_kmd = payload_has_kmd or (keep_kmd_vernier_if_missing and self.mem_refiner.kmd_vernier is not None)
        self.mem_refiner.enable_kmd_vernier(want_kmd)
        if want_kmd and not payload_has_kmd:
            miss, unexp = self.mem_refiner.load_state_dict(mr_sd, strict=False)
            assert not unexp and all(k.startswith("kmd_vernier.") for k in miss), f"Unexpected B5 warmstart keys: miss={miss}, unexp={unexp}"
        else:
            self.mem_refiner.load_state_dict(mr_sd, strict=True)
        self.anchor_decoder._rope = None
        ad_clean = {k: v for k, v in ad_sd.items() if not k.startswith("_rope.")}
        self.anchor_decoder.load_state_dict(ad_clean, strict=False)


# ==============================================================================
# 4. Datasets & Collation for Heavy-NP Anchor-Rooted SFT & C2MS-v3 RLVR
# ==============================================================================
def _worker_anchor_root_tokens(args: Tuple[str, Dict[str, int], int]) -> Tuple[str, Optional[List[int]], Tuple[int, int, int]]:
    smi, token_to_id, max_tok = args
    try:
        ar = canonical_to_anchor_rooted_smiles(smi)
        tok = SmilesTokenizer(token_to_id)
        toks = tok.tokenize(ar)
        meta = smiles_heavy_np_curriculum_meta(smi)
        if not toks or len(toks) > max_tok or any(t not in token_to_id for t in toks):
            return smi, None, meta
        return smi, [token_to_id[t] for t in toks], meta
    except Exception:
        return smi, None, (0, 0, 0)


class B5AnchorRootedDataset(Dataset):
    def __init__(
        self,
        rows: np.ndarray,
        smiles_arr: np.ndarray,
        key_arr: np.ndarray,
        adduct_arr: np.ndarray,
        prep_cache: Dict[int, Dict[str, Any]],
        anchor_tok_map: Dict[str, List[int]],
        features_mmap: np.ndarray,
        ce_resolved: np.ndarray,
        bos_idx: int,
        eos_idx: int,
        enable_peak_dropout: bool = False,
        peak_drop_prob: float = 0.22,
        peak_drop_frac: float = 0.12,
    ):
        self.rows = np.asarray(
            [
                r for r in rows
                if int(r) in prep_cache
                and (
                    (int(r) < len(smiles_arr) and str(smiles_arr[int(r)]) in anchor_tok_map)
                    or ("synth_meta" in prep_cache[int(r)] and prep_cache[int(r)]["synth_meta"][0] in anchor_tok_map)
                )
            ],
            dtype=np.int64,
        )
        self.smiles_arr = smiles_arr
        self.key_arr = key_arr
        self.adduct_arr = adduct_arr
        self.prep_cache = prep_cache
        self.anchor_tok_map = anchor_tok_map
        self.features = features_mmap
        self.ce_resolved = ce_resolved
        self.bos_idx = bos_idx
        self.eos_idx = eos_idx
        self.enable_peak_dropout = enable_peak_dropout
        self.peak_drop_prob = peak_drop_prob
        self.peak_drop_frac = peak_drop_frac

    def set_rows(self, new_rows: np.ndarray) -> None:
        self.rows = np.asarray(
            [
                r for r in new_rows
                if int(r) in self.prep_cache
                and (
                    (int(r) < len(self.smiles_arr) and str(self.smiles_arr[int(r)]) in self.anchor_tok_map)
                    or ("synth_meta" in self.prep_cache[int(r)] and self.prep_cache[int(r)]["synth_meta"][0] in self.anchor_tok_map)
                )
            ],
            dtype=np.int64,
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        r = int(self.rows[idx])
        sp = self.prep_cache[r]
        if "synth_meta" in sp:
            smi, ik14_s, adduct_s, rf, ce_ev = sp["synth_meta"]
        else:
            smi = str(self.smiles_arr[r])
            ik14_s = str(self.key_arr[r])
            adduct_s = str(self.adduct_arr[r])
            rf = np.asarray(self.features[r], dtype=np.float32)
            ce_ev = float(self.ce_resolved[r]) if np.isfinite(self.ce_resolved[r]) and self.ce_resolved[r] > 0 else 30.0
        tids = self.anchor_tok_map[smi]
        prec_mz = float(rf[1])
        mzs_use = sp["mzs"]
        ints_use = sp["ints"]
        pf_use = sp["peak_b5"]
        if self.enable_peak_dropout and len(mzs_use) >= 10 and random.random() < self.peak_drop_prob:
            K = len(mzs_use)
            frag_idxs = [j for j in range(K) if abs(float(mzs_use[j]) - prec_mz) >= 1.25 and float(ints_use[j]) < 0.65]
            n_drop = min(int(round(len(frag_idxs) * self.peak_drop_frac)), K - 6)
            if n_drop >= 1:
                drop_set = set(random.sample(frag_idxs, n_drop))
                keep_m = np.array([j not in drop_set for j in range(K)], dtype=np.bool_)
                mzs_use = mzs_use[keep_m]
                ints_use = ints_use[keep_m]
                pf_use = pf_use[keep_m]
        return {
            "row": r,
            "smi": smi,
            "ik14": ik14_s,
            "adduct": adduct_s,
            "ion_mode": 1.0 if float(rf[0]) > 0.5 else -1.0,
            "prec_mz": prec_mz,
            "ce_ev": ce_ev,
            "neutral_mass": float(rf[7]),
            "feat": sp["feat"],
            "mzs": mzs_use,
            "ints": ints_use,
            "spec_glob": sp["spec_glob"],
            "peak_b5": pf_use,
            "clean_spec": sp["clean_spec"],
            "tgt_in": [self.bos_idx] + tids,
            "tgt_out": tids + [self.eos_idx],
        }


def collate_b5_records(recs: Sequence[Dict[str, Any]], pad_idx: int = 0) -> Dict[str, Any]:
    bsz = len(recs)
    max_k = max(max(len(r["mzs"]) for r in recs), 1)
    max_t = max(len(r["tgt_in"]) for r in recs)

    feat = np.stack([r["feat"] for r in recs], axis=0)
    mzs = np.zeros((bsz, max_k), dtype=np.float32)
    ints = np.zeros((bsz, max_k), dtype=np.float32)
    lengths = np.zeros(bsz, dtype=np.int64)
    spec_glob = np.stack([r["spec_glob"] for r in recs], axis=0)
    peak_b5 = np.zeros((bsz, max_k, B5_PEAK_DIM), dtype=np.float32)
    tgt_in = np.full((bsz, max_t), pad_idx, dtype=np.int64)
    tgt_out = np.full((bsz, max_t), pad_idx, dtype=np.int64)

    for i, r in enumerate(recs):
        k = len(r["mzs"])
        lengths[i] = k
        if k > 0:
            mzs[i, :k] = r["mzs"]
            ints[i, :k] = r["ints"]
            peak_b5[i, :k] = r["peak_b5"]
        lt = len(r["tgt_in"])
        tgt_in[i, :lt] = r["tgt_in"]
        tgt_out[i, :lt] = r["tgt_out"]

    return {
        "feat": torch.from_numpy(feat),
        "mzs": torch.from_numpy(mzs),
        "ints": torch.from_numpy(ints),
        "lengths": torch.from_numpy(lengths),
        "spec_glob": torch.from_numpy(spec_glob),
        "peak_b5": torch.from_numpy(peak_b5),
        "tgt_in": torch.from_numpy(tgt_in),
        "tgt_out": torch.from_numpy(tgt_out),
        "meta": recs,
    }


def _worker_prep_b5_mol_specs(args) -> List[Tuple[int, Dict[str, Any]]]:
    _, raw_rows, median, scale, clip, max_peaks, min_rel, min_keep = args
    scaler = RobustFeatureScaler(median=median, scale=scale, clip=clip)
    sibs_by_pkey: Dict[Tuple[int, int], List[Tuple[np.ndarray, np.ndarray, float]]] = {}
    for _, mz, it, rf in raw_rows:
        pk = (1 if float(rf[0]) > 0.5 else -1, int(round(float(rf[1]) * 5.0)))
        sibs_by_pkey.setdefault(pk, []).append((mz, it, float(rf[2])))
    out = []
    for r_id, mz, it, rf in raw_rows:
        pk = (1 if float(rf[0]) > 0.5 else -1, int(round(float(rf[1]) * 5.0)))
        sibs = sibs_by_pkey[pk]
        sp = prepare_b5_spectrum_and_bridge_phys(
            mz, it, rf, scaler,
            sibling_specs=sibs if len(sibs) >= 2 else None,
            max_peaks=max_peaks,
            min_peak_rel_int=min_rel,
            min_keep_peaks=min_keep,
        )
        out.append((r_id, sp))
    return out


# ==============================================================================
# 5. Pool Augmentation & Bidirectional Anchor-Rooted Teacher-Forced Scoring
# ==============================================================================
@torch.no_grad()
def score_and_augment_pools_with_backbone5(
    b5_net: Backbone5AnchorRootedNet,
    tok: SmilesTokenizer,
    scaler: RobustFeatureScaler,
    pools: Dict[Any, Dict[str, dict]],
    spec_by_mol: Dict[Any, List[dict]],
    neutral_by_mol: Dict[Any, float],
    device: torch.device,
    num_samples_per_spec: int = 32,
    num_merged_samples: int = 16,
    tf_top_k: int = 72,
    max_peaks: int = 128,
    include_merged_for_tf: bool = False,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Generates new Anchor-Rooted candidates AND computes Anchor-Rooted TF scores (`b5_tf_prob`, `b5_tf_mlp`, `b5_votes`)."""
    b5_net.eval()
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(device)[0] >= 8) else torch.float16

    mol_list = list(pools.keys())
    spec_entries_by_mol: Dict[Any, Tuple[List[Dict[str, Any]], np.ndarray]] = {}
    all_spec_jobs: List[Tuple[Any, int, Dict[str, Any]]] = []

    for mk in mol_list:
        raw_sps = spec_by_mol.get(mk, [])
        if not raw_sps:
            continue
        sibs_by_pkey: Dict[Tuple[int, int], List[Tuple[np.ndarray, np.ndarray, float]]] = {}
        rows_by_pkey: Dict[Tuple[int, int], List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
        clean_raw = []
        for sp in raw_sps:
            mz_a = np.asarray(sp["mz"], dtype=np.float64)
            it_a = np.asarray(sp["it"], dtype=np.float64)
            v = np.isfinite(mz_a) & np.isfinite(it_a) & (it_a > 0)
            mz_c, it_c = mz_a[v], it_a[v]
            if len(mz_c) > 1:
                o = np.argsort(mz_c)
                mz_c, it_c = mz_c[o], it_c[o]
            ce_v = float(sp.get("ce_resolved", sp["feat"][2] if "feat" in sp else 30.0))
            if not np.isfinite(ce_v) or ce_v <= 0:
                ce_v = 30.0
            im = 1.0 if float(sp.get("ion_mode", sp["feat"][0] if "feat" in sp else 1.0)) > 0.0 else -1.0
            if "feat" in sp and len(sp["feat"]) >= 8:
                rf = np.asarray(sp["feat"][:8], dtype=np.float32).copy()
                rf[2] = ce_v
            else:
                nm_m = float(neutral_by_mol.get(mk, 300.0))
                pr_m = float(sp.get("prec", nm_m + (1.007276 if im > 0 else -1.007276)))
                rf = np.array([1.0 if im > 0 else 0.0, pr_m, ce_v, float(len(mz_c)), 0.0, 0.0, pr_m - nm_m, nm_m], dtype=np.float32)
            pk = (1 if im > 0 else -1, int(round(float(rf[1]) * 5.0)))
            clean_raw.append((mz_c, it_c, rf, pk, ce_v))
            sibs_by_pkey.setdefault(pk, []).append((mz_c, it_c, ce_v))
            if len(mz_c) > 0:
                rows_by_pkey.setdefault(pk, []).append((mz_c, it_c, rf))

        items = []
        weights = []
        for mz_c, it_c, rf, pk, _ in clean_raw:
            sibs = sibs_by_pkey[pk]
            p_sp = prepare_b5_spectrum_and_bridge_phys(
                mz_c, it_c, rf, scaler,
                sibling_specs=sibs if len(sibs) >= 2 else None,
                max_peaks=max_peaks,
            )
            items.append(p_sp)
            weights.append(1.0)

        if len(clean_raw) >= 2 and (num_merged_samples > 0 or include_merged_for_tf):
            ranked_grps = sorted(
                [(pk, grp) for pk, grp in rows_by_pkey.items() if len(grp) >= 2],
                key=lambda x: (-len(x[1]), -x[0][0]),
            )[:2]
            for pk, hom_rows in ranked_grps:
                m_mer, i_mer = merge_molecule_peaks(
                    [x[0] for x in hom_rows], [x[1] for x in hom_rows],
                    merge_tol_da=0.005, max_peaks=max_peaks, min_rel_int=0.002,
                )
                if len(m_mer) >= 4:
                    rf_mer = np.mean(np.stack([x[2] for x in hom_rows], axis=0), axis=0).astype(np.float32)
                    sibs = sibs_by_pkey[pk]
                    p_mer = prepare_b5_spectrum_and_bridge_phys(m_mer, i_mer, rf_mer, scaler, sibling_specs=sibs, max_peaks=max_peaks)
                    p_mer["is_merged"] = True
                    items.append(p_mer)
                    weights.append(0.30)

        w_arr = np.asarray(weights, dtype=np.float64)
        w_arr /= max(w_arr.sum(), 1e-9)
        spec_entries_by_mol[mk] = (items, w_arr)
        for s_idx, it_d in enumerate(items):
            all_spec_jobs.append((mk, s_idx, it_d))

    mem_by_job: Dict[Tuple[Any, int], Tuple[torch.Tensor, torch.Tensor]] = {}
    out_mol_data: Dict[str, Dict[str, Dict[str, float]]] = {str(mk): {} for mk in mol_list}

    bs_enc = 32
    for st in range(0, len(all_spec_jobs), bs_enc):
        chunk = all_spec_jobs[st:st + bs_enc]
        max_k = max(len(x[2]["mzs"]) for x in chunk)
        B = len(chunk)
        feat_t = torch.from_numpy(np.stack([x[2]["feat"] for x in chunk])).to(device)
        sg_t = torch.from_numpy(np.stack([x[2]["spec_glob"] for x in chunk])).to(device)
        mzs_np = np.zeros((B, max_k), dtype=np.float32)
        ints_np = np.zeros((B, max_k), dtype=np.float32)
        pf_np = np.zeros((B, max_k, B5_PEAK_DIM), dtype=np.float32)
        lens_np = np.zeros(B, dtype=np.int64)
        for bi, (_, _, it_d) in enumerate(chunk):
            k = len(it_d["mzs"])
            lens_np[bi] = k
            mzs_np[bi, :k] = it_d["mzs"]
            ints_np[bi, :k] = it_d["ints"]
            pf_np[bi, :k] = it_d["peak_b5"]
        mzs_t = torch.from_numpy(mzs_np).to(device)
        ints_t = torch.from_numpy(ints_np).to(device)
        lens_t = torch.from_numpy(lens_np).to(device)
        pf_t = torch.from_numpy(pf_np).to(device)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            mem_b, mask_b = b5_net.encode_memory(feat_t, mzs_t, ints_t, lens_t, sg_t, pf_t)
            n_samp = max(num_samples_per_spec, num_merged_samples)
            if n_samp > 0:
                dec_out = _call_decode_from_memory(
                    b5_net.b3_encoder,
                    b5_net.anchor_decoder,
                    mem_b,
                    mask_b,
                    num_samples=n_samp,
                    max_len=156,
                    temperature=0.80,
                    top_p=0.92,
                    use_mt=True,
                )
                gen_ids = dec_out[0].reshape(-1, dec_out[0].shape[-1])
                gen_lp = dec_out[1].reshape(-1)
            else:
                gen_ids, gen_lp = None, None

        for bi, (mk, s_idx, it_d) in enumerate(chunk):
            k_i = int(lens_np[bi])
            n_pr = b5_net.b3_encoder.n_prec_tokens
            mem_by_job[(mk, s_idx)] = (
                mem_b[bi:bi + 1, :n_pr + k_i, :].detach().cpu(),
                mask_b[bi:bi + 1, :n_pr + k_i].detach().cpu(),
            )
            if gen_ids is not None:
                is_mer = bool(it_d.get("is_merged", False))
                keep_ns = num_merged_samples if is_mer else num_samples_per_spec
                v_w = 0.30 if is_mer else 1.0
                nm_target = float(neutral_by_mol.get(mk, 0.0))
                row_s = gen_ids[bi * n_samp : bi * n_samp + keep_ns].cpu().tolist()
                row_lp = gen_lp[bi * n_samp : bi * n_samp + keep_ns].cpu().tolist()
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
                        "b5_votes": 0.0,
                        "b5_best_prob": 0.0,
                        "b5_tf_prob": 0.0,
                        "b5_tf_mlp": -20.0,
                        "is_new_from_b5": int(ik14 not in pools[mk]),
                    })
                    rec["b5_votes"] += v_w
                    rec["b5_best_prob"] = max(rec["b5_best_prob"], float(math.exp(max(lp_v, -40.0))))

    anchor_smi_cache: Dict[str, Optional[Tuple[List[int], List[int]]]] = {}

    def _get_anchor_pair(c_smi: str) -> Optional[Tuple[List[int], List[int]]]:
        if c_smi in anchor_smi_cache:
            return anchor_smi_cache[c_smi]
        try:
            ar = canonical_to_anchor_rooted_smiles(c_smi)
            tks = tok.tokenize(ar)
            if not tks or len(tks) > 158 or any(t not in tok.token_to_id for t in tks):
                anchor_smi_cache[c_smi] = None
                return None
            ids = [tok.token_to_id[t] for t in tks]
            pair = ([tok.bos_idx] + ids, ids + [tok.eos_idx])
            anchor_smi_cache[c_smi] = pair
            return pair
        except Exception:
            anchor_smi_cache[c_smi] = None
            return None

    for mk in mol_list:
        if mk not in spec_entries_by_mol:
            continue
        items, sp_weights = spec_entries_by_mol[mk]
        nm_t = float(neutral_by_mol.get(mk, 0.0))
        pool = pools[mk]
        m_dict = out_mol_data[str(mk)]

        cand_items: List[Tuple[str, str, float]] = []
        for ik, e in pool.items():
            mw = float(e.get("mass", 0.0))
            if nm_t > 0.0 and abs(mw - nm_t) <= 0.05:
                prio = float(e.get("votes", 0.0)) + 5.0 * float(e.get("tf_prob_mean", 0.0)) + float(e.get("c2ms_combo", 0.0))
                cand_items.append((str(ik), str(e.get("smiles", "")), prio))
        cand_items.sort(key=lambda x: -x[2])
        cand_items = cand_items[:tf_top_k]
        seen_iks = {x[0] for x in cand_items}
        for ik_b5, r_b5 in m_dict.items():
            if ik_b5 not in seen_iks:
                cand_items.append((ik_b5, str(r_b5["smiles"]), 0.0))

        valid_cands = []
        for ik_s, c_smi, _ in cand_items:
            pair = _get_anchor_pair(c_smi)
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
        valid_tgt = (tout_gpu != tok.pad_idx)

        prob_acc = np.zeros(C, dtype=np.float64)
        mlp_acc = np.zeros(C, dtype=np.float64)

        for s_idx, w_sp in enumerate(sp_weights):
            mem_cpu, mask_cpu = mem_by_job[(mk, s_idx)]
            mem_s = mem_cpu.to(device).expand(C, -1, -1)
            mask_s = mask_cpu.to(device).expand(C, -1)
            seq_lps = np.zeros(C, dtype=np.float64)
            for c0 in range(0, C, 64):
                c1 = min(C, c0 + 64)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    logits = b5_net.anchor_decoder(tin_gpu[c0:c1], mem=mem_s[c0:c1], mem_pad=mask_s[c0:c1])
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
                "b5_votes": 0.0,
                "b5_best_prob": 0.0,
                "b5_tf_prob": 0.0,
                "b5_tf_mlp": -20.0,
                "is_new_from_b5": int(ik_s not in pool),
            })
            rec["b5_tf_prob"] = float(prob_acc[ci])
            rec["b5_tf_mlp"] = float(mlp_acc[ci])

    return out_mol_data


# ==============================================================================
# 6. Two-Stage Trainer: Molecule-Balanced Heavy-NP Anchor-Rooted SFT+SWA + Unseen-Val Checkpointed C2MS-v3 RLVR
# ==============================================================================
def train_backbone5_pipeline(
    data_dir: Path,
    out_dir: Path,
    b3_ckpt_path: Path,
    c2ms_v3_ckpt_path: Optional[Path] = None,
    forbidden_eval_keys: Optional[set] = None,
    sft_epochs: int = 3,
    rlvr_steps: int = 300,
    batch_size: int = 160,
    lr_sft: float = 1.6e-4,
    lr_rlvr: float = 1.4e-5,
    dropout: float = 0.08,
    weight_decay: float = 1.5e-2,
    label_smoothing: float = 0.02,
    use_kmd_vernier: bool = True,
    max_specs_per_ik_ion: int = 2,
    e180_mol_cap: int = 26000,
    enveda180_cap: int = 45000,
    full_corpus_curriculum: bool = False,
    warmstart_sft_ckpt_path: Optional[Path] = None,
    warmstart_rlvr_ckpt_path: Optional[Path] = None,
    enable_stepped_ce_synth: bool = False,
    lp_ft_mode: bool = False,
    lp_freeze_frac: float = 0.30,
    lr_kmd: float = 3.0e-4,
    lr_refiner: float = 3.0e-5,
    seed: int = 52,
) -> Tuple[Path, Path]:
    import pyarrow.parquet as pq

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16

    b3_proto, tok, scaler, mc = load_frozen_b3_prototype(b3_ckpt_path, device)
    model = Backbone5AnchorRootedNet(b3_proto, dropout=dropout, use_kmd_vernier=use_kmd_vernier).to(device)
    if warmstart_sft_ckpt_path is not None and Path(warmstart_sft_ckpt_path).exists():
        ws_payload = torch.load(warmstart_sft_ckpt_path, map_location="cpu", weights_only=False)
        model.load_compact_state(ws_payload, keep_kmd_vernier_if_missing=use_kmd_vernier)
        model.to(device)
        log(f"[Backbone-5 v5] Warm-started SFT weights from {Path(warmstart_sft_ckpt_path).name} (zero-init KMD={use_kmd_vernier})")
    n_train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(
        f"[Backbone-5 v5] Loaded frozen GyroCascade B3 + trainable AnchorBridge+KMD({use_kmd_vernier}) Refiner+AnchorDecoder "
        f"({n_train_p / 1e6:.2f}M params, dropout={dropout:.2f}, ls={label_smoothing:.3f})"
    )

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

    # Exact zero-leakage alignment:
    # In `lp_ft_mode=True` (warm-starting from B5-v1), keep ALL non-forbidden `splits["train_idx"]` molecules in training
    # (preserving 100% of v1's Heavy-NP scaffold coverage!) and build UNMEMORIZED `val_np` + `val_tims` strictly from
    # held-out MD5<0.02 `val_novel` molecules excluded from `splits["train_idx"]` AND `forb_eval` (`0%` B3/v1 overlap, `0%` 950 overlap!).
    forb_eval = set(str(k) for k in (forbidden_eval_keys or set()))
    raw_train_idx = np.asarray(splits["train_idx"], dtype=np.int64)
    rng_np = np.random.default_rng(42 + 101)
    if lp_ft_mode:
        in_forb = pd.Series(key_arr[raw_train_idx]).astype(str).isin(forb_eval).to_numpy()
        pure_train_pool = raw_train_idx[~in_forb]
        train_key_set = set(pd.unique(key_arr[raw_train_idx]).astype(str).tolist())
        excl_keys = train_key_set | forb_eval
        all_uniq_k = pd.unique(key_arr[pd.notna(key_arr)])
        novel_hash_keys = {
            str(k) for k in all_uniq_k
            if str(k) not in excl_keys and (int(hashlib.md5(str(k).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF) < 0.02
        }
        prec_col = np.asarray(features[:, 1], dtype=np.float64)
        ok_unseen = (
            pd.notna(smiles_arr)
            & pd.notna(key_arr)
            & (lib_arr != "enveda-np-examples")
            & (np.asarray(lengths) >= 3)
            & (prec_col >= 100.0)
            & (prec_col <= 1000.0)
            & pd.Series(key_arr).astype(str).isin(novel_hash_keys).to_numpy()
        )
        unseen_all = np.flatnonzero(ok_unseen)
        df_u = pd.DataFrame({"r": unseen_all, "k": key_arr[unseen_all], "e180": lib_arr[unseen_all] == "enveda-180"})
        df_u = df_u.sample(frac=1.0, random_state=seed + 77).groupby("k", sort=False).head(2)
        u_np = np.sort(df_u.loc[~df_u["e180"], "r"].to_numpy(dtype=np.int64))
        u_tims = np.sort(df_u.loc[df_u["e180"], "r"].to_numpy(dtype=np.int64))
        if len(u_np) > 2000:
            u_np = np.sort(rng_np.choice(u_np, size=2000, replace=False))
        if len(u_tims) > 1200:
            u_tims = np.sort(rng_np.choice(u_tims, size=1200, replace=False))
        cand_val_rows = u_np
        cand_val_tims_rows = u_tims
        forb_all = forb_eval | set(key_arr[cand_val_rows].astype(str)) | set(key_arr[cand_val_tims_rows].astype(str))
        assert not (set(key_arr[pure_train_pool].astype(str)) & forb_all), "LEAK IN B5 LP-FT PURE_TRAIN_POOL!"
        log(
            f"[Backbone-5 v5 LP-FT] Unmemorized held-out val (MD5<0.02): "
            f"val_np={len(cand_val_rows):,} rows | val_tims={len(cand_val_tims_rows):,} rows (0% B3/v1 overlap, 0% 950 overlap!)"
        )
    else:
        non_e180_mask = lib_arr[raw_train_idx] != "enveda-180"
        all_np_keys = list(pd.unique(key_arr[raw_train_idx[non_e180_mask]]))
        rng_np.shuffle(all_np_keys)
        internal_val_keys = set([str(k) for k in all_np_keys if str(k) not in forb_eval][:1200])

        forb_all = forb_eval | internal_val_keys
        in_forb = pd.Series(key_arr[raw_train_idx]).astype(str).isin(forb_all).to_numpy()
        pure_train_pool = raw_train_idx[~in_forb]
        cand_val_rows = raw_train_idx[pd.Series(key_arr[raw_train_idx]).astype(str).isin(internal_val_keys).to_numpy()]
        if len(cand_val_rows) > 3200:
            cand_val_rows = np.sort(rng_np.choice(cand_val_rows, size=3200, replace=False))
        cand_val_tims_rows = np.zeros(0, dtype=np.int64)
        assert not (set(key_arr[pure_train_pool].astype(str)) & forb_all), "LEAK IN B5 PURE_TRAIN_POOL!"

    ion_col = np.asarray(features[:, 0], dtype=np.float32)
    np_by_iki: Dict[Tuple[str, int], List[int]] = defaultdict(list)
    e180_by_iki: Dict[Tuple[str, int], List[int]] = defaultdict(list)
    for r in pure_train_pool.tolist():
        ik = str(key_arr[r])
        isign = 1 if ion_col[r] > 0.5 else -1
        if str(lib_arr[r]) != "enveda-180":
            np_by_iki[(ik, isign)].append(int(r))
        else:
            e180_by_iki[(ik, isign)].append(int(r))

    def _cap_diverse_pool(r_list: List[int], cap_n: int = 6) -> List[int]:
        if len(r_list) <= cap_n:
            return r_list
        r_sorted = sorted(r_list, key=lambda x: float(ce_resolved[x]) if np.isfinite(ce_resolved[x]) else 30.0)
        idxs = np.linspace(0, len(r_sorted) - 1, cap_n).round().astype(int).tolist()
        return [r_sorted[i] for i in sorted(set(idxs))]

    e180_keys_all = sorted(e180_by_iki.keys())
    rng_sel = np.random.default_rng(seed)
    if full_corpus_curriculum:
        np_pool_by_iki = {k: list(v) for k, v in np_by_iki.items()}
        e180_first = [_cap_diverse_pool(e180_by_iki[k], 2) for k in e180_keys_all]
        e180_primary = [rows_k[0] for rows_k in e180_first if rows_k]
        e180_secondary = [rows_k[1] for rows_k in e180_first if len(rows_k) >= 2]
        if enveda180_cap > 0 and len(e180_primary) > enveda180_cap:
            pick_p = rng_sel.choice(len(e180_primary), size=enveda180_cap, replace=False)
            e180_sel_rows = [e180_primary[int(i)] for i in sorted(pick_p.tolist())]
        else:
            rem_cap = max(0, enveda180_cap - len(e180_primary)) if enveda180_cap > 0 else len(e180_secondary)
            if len(e180_secondary) > rem_cap > 0:
                pick_s = rng_sel.choice(len(e180_secondary), size=rem_cap, replace=False)
                extra_s = [e180_secondary[int(i)] for i in sorted(pick_s.tolist())]
            else:
                extra_s = e180_secondary[:rem_cap] if enveda180_cap > 0 else e180_secondary
            e180_sel_rows = sorted(set(e180_primary) | set(extra_s))
        e180_pool_by_iki = {(str(key_arr[r]), 1 if ion_col[r] > 0.5 else -1): [int(r)] for r in e180_sel_rows}
        candidate_fit_union = sorted({r for v in np_pool_by_iki.values() for r in v} | set(e180_sel_rows))
    else:
        if len(e180_keys_all) > e180_mol_cap:
            e_pick = rng_sel.choice(len(e180_keys_all), size=e180_mol_cap, replace=False)
            e180_keys_sel = [e180_keys_all[int(i)] for i in sorted(e_pick.tolist())]
        else:
            e180_keys_sel = e180_keys_all

        np_pool_by_iki = {k: _cap_diverse_pool(v, 6) for k, v in np_by_iki.items()}
        e180_pool_by_iki = {k: _cap_diverse_pool(e180_by_iki[k], 2) for k in e180_keys_sel}
        candidate_fit_union = sorted({r for v in np_pool_by_iki.values() for r in v} | {r for v in e180_pool_by_iki.values() for r in v})
    selected_fit_rows = np.asarray(candidate_fit_union, dtype=np.int64)

    val_all_rows = np.concatenate([cand_val_rows, cand_val_tims_rows]) if len(cand_val_tims_rows) > 0 else cand_val_rows
    active_smis = sorted(set(pd.unique(smiles_arr[selected_fit_rows]).tolist()) | set(pd.unique(smiles_arr[val_all_rows]).tolist()))
    n_workers = max(1, min(12, os.cpu_count() or 4))

    # 1. Precompute deterministic Anchor-Rooted token sequences + Heavy-NP topology metadata in parallel
    t0 = time.time()
    anchor_tok_map: Dict[str, List[int]] = {}
    smi_topo_map: Dict[str, Tuple[int, int, int]] = {}
    w_tok_args = [(s, tok.token_to_id, 156) for s in active_smis]
    with Pool(n_workers) as p_cpu:
        for s, tids, meta in p_cpu.imap_unordered(_worker_anchor_root_tokens, w_tok_args, chunksize=500):
            smi_topo_map[s] = meta
            if tids is not None:
                anchor_tok_map[s] = tids
    log(f"[Backbone-5 v5] Anchor-Rooted tokenized {len(anchor_tok_map):,}/{len(active_smis):,} unique molecules in {time.time() - t0:.1f}s")

    swa_ckpt_path = out_dir / "backbone5_anchor_sft_swa_fp16.pt"
    rlvr_ckpt_path = out_dir / "backbone5_anchor_rlvr_fp16.pt"
    resume_from_sft = swa_ckpt_path.exists()

    # 2. Precompute Bridge-Physics + F1-F4 GyroCascade spectra in parallel
    t_sp = time.time()
    active_rows_for_prep = np.concatenate([selected_fit_rows, val_all_rows])
    target_rows = set(active_rows_for_prep.tolist())
    active_keys = set(key_arr[active_rows_for_prep].astype(str).tolist())
    val_key_set = set(key_arr[val_all_rows].astype(str).tolist())
    if lp_ft_mode and len(val_key_set) > 0:
        prec_all = np.asarray(features[:, 1], dtype=np.float64)
        val_sib_pool = np.flatnonzero(
            pd.Series(key_arr).astype(str).isin(val_key_set).to_numpy()
            & (np.asarray(lengths) >= 3)
            & (prec_all >= 80.0)
            & (prec_all <= 1200.0)
        )
        pool_for_sibs = np.unique(np.concatenate([raw_train_idx, val_all_rows, val_sib_pool]))
    else:
        pool_for_sibs = raw_train_idx
    sibling_rows = pool_for_sibs[pd.Series(key_arr[pool_for_sibs]).astype(str).isin(active_keys).to_numpy()]

    mol_groups: Dict[str, List[int]] = defaultdict(list)
    for r in sibling_rows.tolist():
        if str(smiles_arr[r]) in anchor_tok_map and (r in target_rows or len(mol_groups[str(key_arr[r])]) < 8):
            mol_groups[str(key_arr[r])].append(int(r))

    max_peaks = int(mc.get("max_peaks", 128))
    min_rel = float(mc.get("min_peak_rel_int", 0.002))
    min_keep = int(mc.get("min_keep_peaks", 8))

    spec_tasks = []
    for _, r_list in mol_groups.items():
        raw_rows = []
        for r in r_list:
            off = int(offsets[r])
            ln = int(lengths[r])
            mz_r = np.asarray(mzs[off:off + ln], dtype=np.float32)
            it_r = np.asarray(ints[off:off + ln], dtype=np.float32)
            rf = np.nan_to_num(np.asarray(features[r, :8], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0).copy()
            rf[2] = float(ce_resolved[r]) if np.isfinite(ce_resolved[r]) and ce_resolved[r] > 0 else 30.0
            raw_rows.append((r, mz_r, it_r, rf))
        spec_tasks.append((r_list, raw_rows, scaler.median, scaler.scale, scaler.clip, max_peaks, min_rel, min_keep))

    prep_cache: Dict[int, Dict[str, Any]] = {}
    with Pool(n_workers) as p_cpu:
        for res_list in p_cpu.imap_unordered(_worker_prep_b5_mol_specs, spec_tasks, chunksize=250):
            for r_id, sp_d in res_list:
                if r_id in target_rows:
                    prep_cache[r_id] = sp_d
    log(f"[Backbone-5 v5] Precomputed {len(prep_cache):,} Bridge-Physics GyroCascade spectra in {time.time() - t_sp:.1f}s")

    synth_stepped_rows: List[int] = []
    synth_np_rows: List[int] = []
    synth_e180_rows: List[int] = []
    if enable_stepped_ce_synth:
        t_syn = time.time()
        fit_set = set(selected_fit_rows.tolist())
        next_syn_id = int(len(smiles_arr)) + 1000
        cap_syn_np = 35000 if full_corpus_curriculum else 8000
        cap_syn_e180 = 30000 if full_corpus_curriculum else 5000
        rng_syn = np.random.default_rng(seed + 5150)
        mol_group_items = list(mol_groups.items())
        rng_syn.shuffle(mol_group_items)
        for ik_m, r_list in mol_group_items:
            fit_rs = [r for r in r_list if r in fit_set and r in prep_cache]
            if len(fit_rs) < 2:
                continue
            is_e180_mol = (str(lib_arr[fit_rs[0]]) == "enveda-180")
            if is_e180_mol and len(synth_e180_rows) >= cap_syn_e180:
                continue
            if (not is_e180_mol) and len(synth_np_rows) >= cap_syn_np:
                continue
            by_pk: Dict[Tuple[int, int], List[int]] = defaultdict(list)
            for r in fit_rs:
                rf_r = features[r]
                pk = (1 if float(rf_r[0]) > 0.5 else -1, int(round(float(rf_r[1]) * 5.0)))
                by_pk[pk].append(r)
            for pk, grp_rs in by_pk.items():
                if len(grp_rs) < 2:
                    continue
                if is_e180_mol and len(synth_e180_rows) >= cap_syn_e180:
                    break
                if (not is_e180_mol) and len(synth_np_rows) >= cap_syn_np:
                    break
                ces = [float(ce_resolved[r]) if np.isfinite(ce_resolved[r]) and ce_resolved[r] > 0 else 30.0 for r in grp_rs]
                if max(ces) - min(ces) < 12.0:
                    continue
                mzs_l, ints_l, rfs_l, sibs_l = [], [], [], []
                for r, cv in zip(grp_rs, ces):
                    off, ln = int(offsets[r]), int(lengths[r])
                    mz_r = np.asarray(mzs[off:off + ln], dtype=np.float32)
                    it_r = np.asarray(ints[off:off + ln], dtype=np.float32)
                    rf_c = np.nan_to_num(np.asarray(features[r, :8], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0).copy()
                    rf_c[2] = cv
                    mzs_l.append(mz_r)
                    ints_l.append(it_r)
                    rfs_l.append(rf_c)
                    sibs_l.append((mz_r, it_r, cv))
                m_mer, i_mer = merge_molecule_peaks(mzs_l, ints_l, merge_tol_da=0.005, max_peaks=max_peaks, min_rel_int=min_rel)
                if len(m_mer) >= 6:
                    rf_mer = np.mean(np.stack(rfs_l, axis=0), axis=0).astype(np.float32)
                    sp_mer = prepare_b5_spectrum_and_bridge_phys(m_mer, i_mer, rf_mer, scaler, sibling_specs=sibs_l, max_peaks=max_peaks, min_peak_rel_int=min_rel, min_keep_peaks=min_keep)
                    r0 = grp_rs[0]
                    sp_mer["synth_meta"] = (str(smiles_arr[r0]), str(key_arr[r0]), str(adduct_arr[r0]), rf_mer, float(rf_mer[2]))
                    prep_cache[next_syn_id] = sp_mer
                    synth_stepped_rows.append(next_syn_id)
                    if is_e180_mol:
                        synth_e180_rows.append(next_syn_id)
                    else:
                        synth_np_rows.append(next_syn_id)
                    next_syn_id += 1
            if len(synth_np_rows) >= cap_syn_np and len(synth_e180_rows) >= cap_syn_e180:
                break
        log(
            f"[Backbone-5 v5] Synthesized {len(synth_stepped_rows):,} domain-balanced stepped-CE spectra "
            f"(NP={len(synth_np_rows):,}, timsTOF={len(synth_e180_rows):,}) in {time.time() - t_syn:.1f}s"
        )

    heavy_bridge_fit_rows: List[int] = []
    ultra_heavy_np_fit_rows: List[int] = []
    for r in selected_fit_rows.tolist():
        ri = int(r)
        if ri not in prep_cache or str(lib_arr[ri]) == "enveda-180" or str(smiles_arr[ri]) not in anchor_tok_map:
            continue
        mw_r = float(features[ri, 7])
        n_rg, has_exo, has_n = smi_topo_map.get(str(smiles_arr[ri]), (0, 0, 0))
        if mw_r >= 300.0 and (n_rg >= 2 or has_exo == 1 or has_n == 1):
            heavy_bridge_fit_rows.append(ri)
        if mw_r >= 360.0 and n_rg >= 2 and (has_exo == 1 or has_n == 1):
            ultra_heavy_np_fit_rows.append(ri)
    rng_h5 = np.random.default_rng(seed + 42424)
    hb_perm = np.array(heavy_bridge_fit_rows, dtype=np.int64)
    uh_perm = np.array(ultra_heavy_np_fit_rows, dtype=np.int64)
    rng_h5.shuffle(hb_perm)
    rng_h5.shuffle(uh_perm)
    syn_np_arr = np.asarray(synth_np_rows, dtype=np.int64)
    syn_e180_arr = np.asarray(synth_e180_rows, dtype=np.int64)

    # Dynamic per-epoch Heavy-NP curriculum sampling
    def _sample_epoch_rows(ep_idx: int) -> np.ndarray:
        rng_ep = np.random.default_rng(seed + 1009 * ep_idx)
        if full_corpus_curriculum:
            base_valid = [
                int(r) for r in selected_fit_rows.tolist()
                if int(r) in prep_cache and str(smiles_arr[int(r)]) in anchor_tok_map
            ]
            extra_hb = (
                (hb_perm[:len(hb_perm) // 2].tolist() if (ep_idx % 2 == 1) else hb_perm[len(hb_perm) // 2:].tolist())
                if len(hb_perm) >= 2 else hb_perm.tolist()
            )
            extra_uh = (
                (uh_perm[:len(uh_perm) // 2].tolist() if (ep_idx % 2 == 0) else uh_perm[len(uh_perm) // 2:].tolist())
                if len(uh_perm) >= 2 else uh_perm.tolist()
            )
            all_ep = base_valid + extra_hb + extra_uh + synth_stepped_rows
            rng_ep.shuffle(all_ep)
            return np.asarray(all_ep, dtype=np.int64)
        ep_rows: List[int] = []
        for r_list in np_pool_by_iki.values():
            valid_r = [r for r in r_list if r in prep_cache and str(smiles_arr[r]) in anchor_tok_map]
            if not valid_r:
                continue
            r0 = valid_r[0]
            mw_r = float(features[r0, 7])
            n_rg, has_exo, has_n = smi_topo_map.get(str(smiles_arr[r0]), (0, 0, 0))
            is_heavy_np = mw_r >= 300.0 and (n_rg >= 2 or has_exo == 1 or has_n == 1)
            cap_k = max_specs_per_ik_ion + (1 if is_heavy_np else 0)
            if len(valid_r) <= cap_k:
                ep_rows.extend(valid_r)
            else:
                ep_rows.extend(rng_ep.choice(valid_r, size=cap_k, replace=False).tolist())
        for r_list in e180_pool_by_iki.values():
            valid_r = [r for r in r_list if r in prep_cache and str(smiles_arr[r]) in anchor_tok_map]
            if valid_r:
                ep_rows.append(int(rng_ep.choice(valid_r)))
        if enable_stepped_ce_synth:
            if len(syn_np_arr) > 0:
                n_sn = max(1, len(syn_np_arr) // 2)
                ep_rows.extend(rng_ep.choice(syn_np_arr, size=n_sn, replace=False).tolist())
            if len(syn_e180_arr) > 0:
                n_se = max(1, len(syn_e180_arr) // 2)
                ep_rows.extend(rng_ep.choice(syn_e180_arr, size=n_se, replace=False).tolist())
        return np.asarray(sorted(ep_rows), dtype=np.int64)

    collate_fn = lambda recs: collate_b5_records(recs, pad_idx=tok.pad_idx)
    val_ds = B5AnchorRootedDataset(
        cand_val_rows, smiles_arr, key_arr, adduct_arr, prep_cache, anchor_tok_map,
        features, ce_resolved, tok.bos_idx, tok.eos_idx, enable_peak_dropout=False,
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=use_amp, collate_fn=collate_fn)
    val_tims_loader = None
    if len(cand_val_tims_rows) > 0:
        val_tims_ds = B5AnchorRootedDataset(
            cand_val_tims_rows, smiles_arr, key_arr, adduct_arr, prep_cache, anchor_tok_map,
            features, ce_resolved, tok.bos_idx, tok.eos_idx, enable_peak_dropout=False,
        )
        if len(val_tims_ds) > 0:
            val_tims_loader = DataLoader(val_tims_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=use_amp, collate_fn=collate_fn)

    trainable_params = [p for p in model.parameters() if p.requires_grad]

    @torch.no_grad()
    def _eval_sft_loader(ldr: DataLoader) -> Tuple[float, float]:
        model.eval()
        loss_sum = 0.0
        tok_sum = 0
        tok_acc = 0
        for b in ldr:
            ft = b["feat"].to(device, non_blocking=True)
            mz = b["mzs"].to(device, non_blocking=True)
            it = b["ints"].to(device, non_blocking=True)
            ln = b["lengths"].to(device, non_blocking=True)
            sg = b["spec_glob"].to(device, non_blocking=True)
            pf = b["peak_b5"].to(device, non_blocking=True)
            ti = b["tgt_in"].to(device, non_blocking=True)
            to = b["tgt_out"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(ft, mz, it, ln, sg, pf, ti)
                ce = F.cross_entropy(logits.float().view(-1, logits.shape[-1]), to.view(-1), ignore_index=tok.pad_idx, reduction="sum")
            valid_m = (to != tok.pad_idx)
            n_t = int(valid_m.sum().item())
            loss_sum += float(ce.item())
            tok_sum += n_t
            tok_acc += int(((logits.argmax(dim=-1) == to) & valid_m).sum().item())
        return loss_sum / max(tok_sum, 1), tok_acc / max(tok_sum, 1)

    @torch.no_grad()
    def _eval_sft_dual() -> Tuple[float, float, float, float, float, float]:
        vl_np, va_np = _eval_sft_loader(val_loader)
        if val_tims_loader is not None:
            vl_tm, va_tm = _eval_sft_loader(val_tims_loader)
            va_comp = 0.75 * va_np + 0.25 * va_tm
            vl_comp = 0.75 * vl_np + 0.25 * vl_tm
        else:
            vl_tm, va_tm = vl_np, va_np
            va_comp, vl_comp = va_np, vl_np
        return vl_np, va_np, vl_tm, va_tm, vl_comp, va_comp

    if resume_from_sft:
        loaded_swa = torch.load(swa_ckpt_path, map_location="cpu", weights_only=False)
        best_sft_state = {
            "use_kmd_vernier": bool(loaded_swa.get("use_kmd_vernier", False)),
            "mem_refiner": loaded_swa["mem_refiner"],
            "anchor_decoder": loaded_swa["anchor_decoder"],
        }
        history = list(loaded_swa.get("history", []))
        model.load_compact_state(best_sft_state)
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        swa_l, swa_a, swa_lt, swa_at, _, _ = _eval_sft_dual()
        log(f"[Backbone-5 v5 Resume] Loaded saved Stage-1 SFT-SWA ({swa_ckpt_path.name}): np_nll={swa_l:.4f} np_acc={100.0 * swa_a:.2f}% | tims_acc={100.0 * swa_at:.2f}%")
        torch.save({**best_sft_state, "history": history}, rlvr_ckpt_path)
    else:
        ep1_rows = _sample_epoch_rows(1)
        train_ds = B5AnchorRootedDataset(
            ep1_rows, smiles_arr, key_arr, adduct_arr, prep_cache, anchor_tok_map,
            features, ce_resolved, tok.bos_idx, tok.eos_idx, enable_peak_dropout=True,
        )
        steps_per_ep = max(1, math.ceil(len(train_ds) / batch_size))
        log(
            f"[Backbone-5 v5] Molecule-Balanced Heavy-NP SFT rows/ep~{len(train_ds):,} ({steps_per_ep:,} steps/ep, lp_ft={lp_ft_mode}) | "
            f"unseen_val_np={len(val_ds):,} | unseen_val_tims={len(val_tims_loader.dataset) if val_tims_loader is not None else 0:,}"
        )

        total_steps = max(1, sft_epochs * steps_per_ep)
        warmup_steps = max(25, int(0.06 * total_steps))
        if lp_ft_mode and model.mem_refiner.kmd_vernier is not None:
            kmd_params = [p for p in model.mem_refiner.kmd_vernier.parameters() if p.requires_grad]
            ref_base_params = [p for n, p in model.mem_refiner.named_parameters() if (not n.startswith("kmd_vernier.")) and p.requires_grad]
            dec_params = [p for p in model.anchor_decoder.parameters() if p.requires_grad]
            assert len(kmd_params) + len(ref_base_params) + len(dec_params) == len(trainable_params), "Param group mismatch in B5 LP-FT!"
            opt_sft = torch.optim.AdamW(
                [
                    {"params": kmd_params, "lr": lr_kmd},
                    {"params": ref_base_params, "lr": lr_refiner},
                    {"params": dec_params, "lr": lr_sft},
                ],
                betas=(0.9, 0.95),
                weight_decay=weight_decay,
            )
            lp_freeze_steps = max(30, int(round(lp_freeze_frac * steps_per_ep)))
            dec_warm_steps = max(25, int(round(0.10 * steps_per_ep)))

            def _ref_mult(st: int) -> float:
                if st < warmup_steps:
                    return (st + 1) / warmup_steps
                return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(st - warmup_steps, total_steps - warmup_steps) / max(1, total_steps - warmup_steps)))

            def _dec_mult(st: int) -> float:
                if st < lp_freeze_steps:
                    return 0.0
                u = st - lp_freeze_steps
                rem_tot = max(1, total_steps - lp_freeze_steps)
                if u < dec_warm_steps:
                    return (u + 1) / dec_warm_steps
                return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(u - dec_warm_steps, rem_tot - dec_warm_steps) / max(1, rem_tot - dec_warm_steps)))

            sched_sft = torch.optim.lr_scheduler.LambdaLR(opt_sft, [_ref_mult, _ref_mult, _dec_mult])
            log(f"[Backbone-5 v5 LP-FT] 3-Group AdamW: lr_kmd={lr_kmd:.1e}, lr_ref={lr_refiner:.1e}, lr_dec={lr_sft:.1e} (decoder frozen first {lp_freeze_steps} steps!)")
        else:
            opt_sft = torch.optim.AdamW(
                [
                    {"params": list(model.mem_refiner.parameters()), "lr": lr_sft * 1.5},
                    {"params": list(model.anchor_decoder.parameters()), "lr": lr_sft},
                ],
                betas=(0.9, 0.95),
                weight_decay=weight_decay,
            )
            sched_sft = torch.optim.lr_scheduler.LambdaLR(
                opt_sft,
                lambda st: (st + 1) / warmup_steps if st < warmup_steps else 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(st - warmup_steps, total_steps - warmup_steps) / max(1, total_steps - warmup_steps))),
            )
        scaler_amp = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

        val_l0, val_a0, val_lt0, val_at0, val_lc0, val_ac0 = _eval_sft_dual()
        log(
            f"[Backbone-5 v5 Step-0 Warmstart] np_nll={val_l0:.4f} np_acc={100.0 * val_a0:.2f}% | "
            f"tims_nll={val_lt0:.4f} tims_acc={100.0 * val_at0:.2f}% | comp_acc={100.0 * val_ac0:.2f}%"
        )
        history = [{
            "stage": "0_warmstart",
            "val_nll": round(val_l0, 5), "val_tok_acc": round(val_a0, 5),
            "val_tims_nll": round(val_lt0, 5), "val_tims_tok_acc": round(val_at0, 5),
            "val_comp_acc": round(val_ac0, 5),
        }]

        step0_state = model.export_compact_fp16_state()
        scored_snaps: List[Tuple[float, float, float, float, Dict[str, Any]]] = [(-val_ac0, val_lc0, val_a0, 0.0, step0_state)]
        best_val_comp = val_ac0
        best_val_nll = val_lc0
        best_sft_state = step0_state

        # -------------------- STAGE 1: Molecule-Balanced Heavy-NP Anchor-Rooted LP-FT + Top-3 TokAcc SWA + WiSE-FT --------------------
        for ep in range(1, sft_epochs + 1):
            if ep > 1:
                train_ds.set_rows(_sample_epoch_rows(ep))
            train_loader = DataLoader(
                train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=use_amp, collate_fn=collate_fn
            )
            model.train()
            model.b3_encoder.eval()
            t_ep = time.time()
            loss_run = 0.0
            n_run = 0
            n_loader = len(train_loader)
            eval_fracs = (lp_freeze_frac, 0.65) if (lp_ft_mode and ep == 1) else ((0.33, 0.67) if lp_ft_mode else ((0.25, 0.50, 0.75) if sft_epochs == 1 else ((0.50, 0.75) if ep == 1 else (0.25, 0.50, 0.75))))
            quarter_steps = {max(1, int(round(n_loader * frac))): frac for frac in eval_fracs}

            for step_i, b in enumerate(train_loader, 1):
                ft = b["feat"].to(device, non_blocking=True)
                mz = b["mzs"].to(device, non_blocking=True)
                it = b["ints"].to(device, non_blocking=True)
                ln = b["lengths"].to(device, non_blocking=True)
                sg = b["spec_glob"].to(device, non_blocking=True)
                pf = b["peak_b5"].to(device, non_blocking=True)
                ti = b["tgt_in"].to(device, non_blocking=True)
                to = b["tgt_out"].to(device, non_blocking=True)

                opt_sft.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    logits = model(ft, mz, it, ln, sg, pf, ti)
                    loss = F.cross_entropy(
                        logits.float().view(-1, logits.shape[-1]),
                        to.view(-1),
                        ignore_index=tok.pad_idx,
                        label_smoothing=label_smoothing,
                    )

                if scaler_amp.is_enabled():
                    scaler_amp.scale(loss).backward()
                    scaler_amp.unscale_(opt_sft)
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    scaler_amp.step(opt_sft)
                    scaler_amp.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    opt_sft.step()
                sched_sft.step()

                loss_run += float(loss.item())
                n_run += 1
                if step_i % 300 == 0:
                    log(f"  [Backbone-5 SFT Ep {ep}/{sft_epochs} step {step_i}/{n_loader}] train_loss={loss_run / n_run:.4f} | {time.time() - t_ep:.1f}s")

                if step_i in quarter_steps and step_i < n_loader:
                    ep_f = round((ep - 1.0) + quarter_steps[step_i], 2)
                    vl_h, va_h, vlt_h, vat_h, vlc_h, vac_h = _eval_sft_dual()
                    st_h = model.export_compact_fp16_state()
                    scored_snaps.append((-vac_h, vlc_h, va_h, ep_f, st_h))
                    log(
                        f"[Backbone-5 SFT Ep {ep_f:.2f}/{sft_epochs}] np_nll={vl_h:.4f} np_acc={100.0 * va_h:.2f}% | "
                        f"tims_acc={100.0 * vat_h:.2f}% | comp={100.0 * vac_h:.2f}%"
                    )
                    history.append({
                        "stage": "sft", "epoch": ep_f, "train_loss": round(loss_run / max(n_run, 1), 5),
                        "val_nll": round(vl_h, 5), "val_tok_acc": round(va_h, 5),
                        "val_tims_nll": round(vlt_h, 5), "val_tims_tok_acc": round(vat_h, 5),
                        "val_comp_acc": round(vac_h, 5),
                    })
                    if va_h >= val_a0 - 0.0005 and (vac_h > best_val_comp or (abs(vac_h - best_val_comp) < 1e-6 and vlc_h < best_val_nll)):
                        best_val_comp = vac_h
                        best_val_nll = vlc_h
                        best_sft_state = st_h
                    model.train()
                    model.b3_encoder.eval()

            val_l, val_a, val_lt, val_at, val_lc, val_ac = _eval_sft_dual()
            cur_state = model.export_compact_fp16_state()
            scored_snaps.append((-val_ac, val_lc, val_a, float(ep), cur_state))
            log(
                f"[Backbone-5 v5 SFT Ep {ep:.1f}/{sft_epochs}] np_nll={val_l:.4f} (s0={val_l0:.4f}) np_acc={100.0 * val_a:.2f}% (s0={100.0 * val_a0:.2f}%) | "
                f"tims_acc={100.0 * val_at:.2f}% (s0={100.0 * val_at0:.2f}%) | comp={100.0 * val_ac:.2f}% | {time.time() - t_ep:.1f}s"
            )
            history.append({
                "stage": "sft", "epoch": float(ep), "train_loss": round(loss_run / max(n_run, 1), 5),
                "val_nll": round(val_l, 5), "val_tok_acc": round(val_a, 5),
                "val_tims_nll": round(val_lt, 5), "val_tims_tok_acc": round(val_at, 5),
                "val_comp_acc": round(val_ac, 5), "sec": round(time.time() - t_ep, 1),
            })
            if val_a >= val_a0 - 0.0005 and (val_ac > best_val_comp or (abs(val_ac - best_val_comp) < 1e-6 and val_lc < best_val_nll)):
                best_val_comp = val_ac
                best_val_nll = val_lc
                best_sft_state = cur_state

        min_swa_ep = 0.50 if lp_ft_mode else 0.01
        elig_snaps = [x for x in scored_snaps if x[3] >= min_swa_ep and x[2] >= val_a0 - 0.0010]
        if len(elig_snaps) < 2:
            elig_snaps = [x for x in scored_snaps if x[3] > 0.0]
        top_snaps = sorted(elig_snaps if len(elig_snaps) >= 2 else scored_snaps, key=lambda x: (x[0], x[1]))[:3]
        if len(top_snaps) >= 2:
            swa_states = [x[4] for x in top_snaps]
            avg_state: Dict[str, Any] = {
                "use_kmd_vernier": bool(use_kmd_vernier),
                "mem_refiner": {},
                "anchor_decoder": {},
            }
            for sec_k in ("mem_refiner", "anchor_decoder"):
                for pk in swa_states[0][sec_k]:
                    t0_p = swa_states[0][sec_k][pk]
                    if t0_p.is_floating_point():
                        acc_p = sum(st[sec_k][pk].float() for st in swa_states) / float(len(swa_states))
                        avg_state[sec_k][pk] = acc_p.half()
                    else:
                        avg_state[sec_k][pk] = t0_p
            model.load_compact_state(avg_state)
            swa_l, swa_a, swa_lt, swa_at, swa_lc, swa_ac = _eval_sft_dual()
            snap_eps = [x[3] for x in top_snaps]
            log(
                f"[Backbone-5 v5 Top-3 SWA {snap_eps}] np_nll={swa_l:.4f} np_acc={100.0 * swa_a:.2f}% | "
                f"tims_acc={100.0 * swa_at:.2f}% | comp={100.0 * swa_ac:.2f}% (best={100.0 * best_val_comp:.2f}%)"
            )
            history.append({
                "stage": "sft_swa", "snap_epochs": snap_eps,
                "val_nll": round(swa_l, 5), "val_tok_acc": round(swa_a, 5),
                "val_tims_nll": round(swa_lt, 5), "val_tims_tok_acc": round(swa_at, 5),
                "val_comp_acc": round(swa_ac, 5),
            })
            if swa_a >= val_a0 - 0.0005 and swa_ac >= best_val_comp - 0.0003:
                best_val_comp = max(best_val_comp, swa_ac)
                best_sft_state = avg_state

        if lp_ft_mode and best_sft_state is not step0_state:
            sft_base_cand = best_sft_state
            for alpha_sft in (0.65, 0.85):
                w_cand: Dict[str, Any] = {"use_kmd_vernier": bool(use_kmd_vernier), "mem_refiner": {}, "anchor_decoder": {}}
                for sec_k in ("mem_refiner", "anchor_decoder"):
                    for pk, t_n in sft_base_cand[sec_k].items():
                        if not t_n.is_floating_point():
                            w_cand[sec_k][pk] = t_n
                        elif pk.startswith("kmd_vernier."):
                            if (".glob_proj.2." in pk) or (".pk_proj.2." in pk):
                                w_cand[sec_k][pk] = (alpha_sft * t_n.float()).half()
                            else:
                                w_cand[sec_k][pk] = t_n
                        else:
                            w_cand[sec_k][pk] = (alpha_sft * t_n.float() + (1.0 - alpha_sft) * step0_state[sec_k][pk].float()).half()
                model.load_compact_state(w_cand)
                wl, wa, wlt, wat, wlc, wac = _eval_sft_dual()
                history.append({"stage": "sft_wise_ft", "alpha": alpha_sft, "val_nll": round(wl, 5), "val_tok_acc": round(wa, 5), "val_tims_tok_acc": round(wat, 5), "val_comp_acc": round(wac, 5)})
                log(f"[Backbone-5 v5 SFT WiSE-FT alpha={alpha_sft:.2f}] np_acc={100.0 * wa:.2f}% | tims_acc={100.0 * wat:.2f}% | comp={100.0 * wac:.2f}%")
                if wa >= val_a0 - 0.0005 and wac > best_val_comp + 1e-5:
                    best_val_comp = wac
                    best_sft_state = w_cand

        assert best_sft_state is not None
        model.load_compact_state(best_sft_state)
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        torch.save({**best_sft_state, "history": history}, swa_ckpt_path)
        torch.save({**best_sft_state, "history": history}, rlvr_ckpt_path)

    # -------------------- STAGE 2: Unseen-Val Checkpointed Heavy-NP C2MS-v3 RLVR (300 steps) + SFT Anchor + WiSE-FT --------------------
    if rlvr_steps > 0:
        c2ms_v3_net: Optional[DualLineGraphC2MSNetV3] = None
        if c2ms_v3_ckpt_path is not None and c2ms_v3_ckpt_path.exists():
            c2ms_v3_net = load_c2ms_v3_checkpoint(c2ms_v3_ckpt_path, device)
            for p in c2ms_v3_net.parameters():
                p.requires_grad_(False)
            log(f"[Backbone-5 v2 RLVR] Loaded frozen C2MS-v3 physics reward model from {c2ms_v3_ckpt_path.name}")

        # Fixed 320-molecule UNSEEN internal-val RLVR benchmark (MW >= 260 Da, 1 spectrum per molecule)
        val_rl_rows_list: List[int] = []
        seen_val_ik = set()
        for r in cand_val_rows.tolist():
            ik_v = str(key_arr[r])
            if r in prep_cache and str(smiles_arr[r]) in anchor_tok_map and float(features[r, 7]) >= 260.0 and ik_v not in seen_val_ik:
                seen_val_ik.add(ik_v)
                val_rl_rows_list.append(int(r))
                if len(val_rl_rows_list) >= 320:
                    break
        val_rl_ds = B5AnchorRootedDataset(
            np.asarray(val_rl_rows_list, dtype=np.int64), smiles_arr, key_arr, adduct_arr, prep_cache, anchor_tok_map,
            features, ce_resolved, tok.bos_idx, tok.eos_idx, enable_peak_dropout=False,
        )
        val_rl_loader = DataLoader(val_rl_ds, batch_size=32, shuffle=False, num_workers=0, collate_fn=collate_fn)
        gt_fp_cache: Dict[str, Any] = {}

        @torch.no_grad()
        def _eval_unseen_rl_val() -> Dict[str, float]:
            model.eval()
            G_v = 12
            py_st = random.getstate()
            np_st = np.random.get_state()
            cpu_st = torch.get_rng_state()
            cuda_st = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            random.seed(7777)
            np.random.seed(7777)
            torch.manual_seed(7777)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(7777)
            try:
                tot_n, val_c, om_c, hit_c, tan_sum = 0, 0, 0, 0, 0.0
                mol_hit = 0
                tot_mols = 0
                for bv in val_rl_loader:
                    Bp = bv["feat"].shape[0]
                    tot_mols += Bp
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        mv, mkv = model.encode_memory(
                            bv["feat"].to(device), bv["mzs"].to(device), bv["ints"].to(device),
                            bv["lengths"].to(device), bv["spec_glob"].to(device), bv["peak_b5"].to(device),
                        )
                        dec_v = _call_decode_from_memory(
                            model.b3_encoder, model.anchor_decoder, mv, mkv, num_samples=G_v, max_len=156, temperature=0.80, top_p=0.92, use_mt=True
                        )
                    g_cpu = dec_v[0].reshape(Bp * G_v, -1).cpu().tolist()
                    for pi, m_rec in enumerate(bv["meta"]):
                        gt_s = m_rec["smi"]
                        gt_ik = m_rec["ik14"]
                        nm_t = float(m_rec["neutral_mass"])
                        if gt_s not in gt_fp_cache:
                            gm = Chem.MolFromSmiles(gt_s)
                            gt_fp_cache[gt_s] = AllChem.GetMorganFingerprintAsBitVect(gm, 2, nBits=1024) if gm is not None else None
                        gfp = gt_fp_cache[gt_s]
                        any_h = False
                        for gi in range(G_v):
                            tot_n += 1
                            pr = parse_valid_generated_smiles(tok.decode(g_cpu[pi * G_v + gi]))
                            if pr is None:
                                continue
                            val_c += 1
                            _, ik14, mw, mg = pr
                            if abs(mw - nm_t) <= 0.050:
                                om_c += 1
                                if ik14 == gt_ik:
                                    hit_c += 1
                                    any_h = True
                                    tan_sum += 1.0
                                elif gfp is not None:
                                    tan_sum += float(DataStructs.TanimotoSimilarity(gfp, AllChem.GetMorganFingerprintAsBitVect(mg, 2, nBits=1024)))
                        if any_h:
                            mol_hit += 1
            finally:
                random.setstate(py_st)
                np.random.set_state(np_st)
                torch.set_rng_state(cpu_st)
                if cuda_st is not None:
                    torch.cuda.set_rng_state_all(cuda_st)
            om_r = om_c / max(tot_n, 1)
            hit_r = hit_c / max(tot_n, 1)
            mol_r = mol_hit / max(tot_mols, 1)
            tan_r = tan_sum / max(tot_n, 1)
            comp = 0.40 * om_r + 0.35 * hit_r + 0.25 * tan_r
            return {
                "val_valid": round(val_c / max(tot_n, 1), 5),
                "val_on_mass": round(om_r, 5),
                "val_gt_hit": round(hit_r, 5),
                "val_mol_hit_at_4": round(mol_r, 5),
                "val_onmass_tan": round(tan_r, 5),
                "val_rl_score": round(comp, 5),
            }

        ws_sw_payload = None
        ws_rl_payload = None
        if (
            warmstart_sft_ckpt_path is not None and Path(warmstart_sft_ckpt_path).exists()
            and warmstart_rlvr_ckpt_path is not None and Path(warmstart_rlvr_ckpt_path).exists()
        ):
            ws_sw_payload = torch.load(warmstart_sft_ckpt_path, map_location="cpu", weights_only=False)
            ws_rl_payload = torch.load(warmstart_rlvr_ckpt_path, map_location="cpu", weights_only=False)

        def _graft_rlvr_task_vector(beta_g: float) -> Dict[str, Any]:
            if beta_g <= 0.0 or ws_sw_payload is None or ws_rl_payload is None:
                return copy.deepcopy(best_sft_state)
            cand_g: Dict[str, Any] = {"use_kmd_vernier": bool(use_kmd_vernier), "mem_refiner": {}, "anchor_decoder": {}}
            for sec_k in ("mem_refiner", "anchor_decoder"):
                ws_sw_sec = ws_sw_payload[sec_k]
                ws_rl_sec = ws_rl_payload[sec_k]
                for pk, t_base in best_sft_state[sec_k].items():
                    if t_base.is_floating_point() and pk in ws_rl_sec and pk in ws_sw_sec:
                        delta_v1 = ws_rl_sec[pk].float() - ws_sw_sec[pk].float()
                        cand_g[sec_k][pk] = (t_base.float() + beta_g * delta_v1).half()
                    else:
                        cand_g[sec_k][pk] = t_base
            return cand_g

        v0_sft_rl = _eval_unseen_rl_val()
        log(f"[Backbone-5 v5 RLVR Step-0 Base SFT-SWA ({len(val_rl_ds)} unseen mols)] {v0_sft_rl}")
        history.append({"stage": "rlvr_val_graft", "beta_graft": 0.0, **v0_sft_rl})
        best_graft_beta = 0.0
        rl_init_state = copy.deepcopy(best_sft_state)
        best_rl_score = float(v0_sft_rl["val_rl_score"])
        if ws_sw_payload is not None and ws_rl_payload is not None:
            for beta_g in (0.50, 0.85, 1.00):
                st_g = _graft_rlvr_task_vector(beta_g)
                model.load_compact_state(st_g)
                vg = _eval_unseen_rl_val()
                log(f"[Backbone-5 v5 RLVR Task-Vector Graft beta={beta_g:.2f}] {vg}")
                history.append({"stage": "rlvr_val_graft", "beta_graft": beta_g, **vg})
                sc_g = float(vg["val_rl_score"])
                if sc_g > best_rl_score or (best_graft_beta == 0.0 and sc_g >= best_rl_score - 0.0002):
                    best_rl_score = sc_g
                    best_graft_beta = beta_g
                    rl_init_state = st_g
            log(f"[Backbone-5 v5 RLVR Seed] Selected beta_graft={best_graft_beta:.2f} (val_rl_score={best_rl_score:.4f})")

        model.load_compact_state(rl_init_state)
        trainable_params = [p for p in model.parameters() if p.requires_grad]
        ref_decoder = copy.deepcopy(model.anchor_decoder).eval()
        for p in ref_decoder.parameters():
            p.requires_grad_(False)

        best_rl_step = 0
        best_rl_state = copy.deepcopy(rl_init_state)
        best_pos_rl_score = -1.0
        best_pos_rl_step = 0
        best_pos_rl_state: Optional[Dict[str, Any]] = None

        rl_base_rows = [
            int(r) for r in selected_fit_rows
            if int(r) in prep_cache and str(lib_arr[int(r)]) != "enveda-180"
            and str(smiles_arr[int(r)]) in anchor_tok_map and float(features[int(r), 7]) >= 280.0
        ]
        if full_corpus_curriculum:
            rl_heavy_extra = [
                r for r in rl_base_rows
                if float(features[r, 7]) >= 340.0 and (smi_topo_map.get(str(smiles_arr[r]), (0, 0, 0))[0] >= 2 or smi_topo_map.get(str(smiles_arr[r]), (0, 0, 0))[1] == 1)
            ]
            rl_cand_rows = np.array(rl_base_rows + rl_heavy_extra, dtype=np.int64)
        else:
            rl_cand_rows = np.array(rl_base_rows, dtype=np.int64)
        rl_ds = B5AnchorRootedDataset(rl_cand_rows, smiles_arr, key_arr, adduct_arr, prep_cache, anchor_tok_map, features, ce_resolved, tok.bos_idx, tok.eos_idx)
        rl_loader = DataLoader(rl_ds, batch_size=12, shuffle=True, num_workers=2, collate_fn=collate_fn, drop_last=True)
        rl_iter = iter(rl_loader)

        opt_rl = torch.optim.AdamW(
            [
                {"params": [p for p in model.mem_refiner.parameters() if p.requires_grad], "lr": lr_rlvr},
                {"params": [p for p in model.anchor_decoder.parameters() if p.requires_grad], "lr": lr_rlvr * 0.5 if lp_ft_mode else lr_rlvr},
            ],
            betas=(0.9, 0.95),
            weight_decay=1e-2,
        )
        sched_rl = torch.optim.lr_scheduler.CosineAnnealingLR(opt_rl, T_max=rlvr_steps, eta_min=1.5e-6)
        rl_v3_graph_cache: Dict[str, Optional[Dict[str, Any]]] = {}

        G = 8
        beta_kl = 0.045 if lp_ft_mode else 0.040
        sft_anchor_coef = 0.12 if lp_ft_mode else 0.10
        eval_every = max(30, rlvr_steps // 4) if lp_ft_mode else 60
        t_rl = time.time()
        rew_hist, valid_hist, onmass_hist, hit_hist = [], [], [], []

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
            sg = b["spec_glob"].to(device)
            pf = b["peak_b5"].to(device)
            ti_gt = b["tgt_in"].to(device)
            to_gt = b["tgt_out"].to(device)
            metas = b["meta"]

            model.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                mem_eval, mask_eval = model.encode_memory(ft, mz, it, ln, sg, pf)
                dec_out = _call_decode_from_memory(
                    model.b3_encoder,
                    model.anchor_decoder,
                    mem_eval,
                    mask_eval,
                    num_samples=G,
                    max_len=156,
                    temperature=0.80,
                    top_p=0.92,
                    use_mt=True,
                    rl_stochastic_anchor=False,
                    rl_anchor_temp=0.40,
                )
                gen_seqs = dec_out[0]

            gen_seqs = gen_seqs.reshape(B_p * G, -1)
            gen_cpu = gen_seqs.cpu().tolist()
            rewards = np.full((B_p, G), -0.25, dtype=np.float32)
            c2ms_jobs = []
            c2ms_pos = []
            n_val_cnt, n_om_cnt, n_hit_cnt = 0, 0, 0

            for pi in range(B_p):
                m_rec = metas[pi]
                gt_smi = m_rec["smi"]
                gt_ik = m_rec["ik14"]
                nm_true = float(m_rec["neutral_mass"])
                if gt_smi not in gt_fp_cache:
                    gm = Chem.MolFromSmiles(gt_smi)
                    gt_fp_cache[gt_smi] = AllChem.GetMorganFingerprintAsBitVect(gm, 2, nBits=1024) if gm is not None else None
                gt_fp = gt_fp_cache[gt_smi]

                for gi in range(G):
                    raw_s = tok.decode(gen_cpu[pi * G + gi])
                    parsed = parse_valid_generated_smiles(raw_s)
                    if parsed is None:
                        continue
                    n_val_cnt += 1
                    c_smi, ik14, mw, mol_g = parsed
                    dm = abs(mw - nm_true)
                    r_val = 0.08 + 0.35 * math.exp(-0.5 * (dm / 0.015) ** 2)
                    if dm <= 0.005:
                        r_val += 0.22
                    if dm <= 0.050:
                        n_om_cnt += 1
                        r_val += 0.14
                        if ik14 == gt_ik:
                            n_hit_cnt += 1
                            r_val += 0.55
                        elif gt_fp is not None:
                            fp_g = AllChem.GetMorganFingerprintAsBitVect(mol_g, 2, nBits=1024)
                            r_val += 0.25 * float(DataStructs.TanimotoSimilarity(gt_fp, fp_g))

                    rewards[pi, gi] = float(r_val)
                    if c2ms_v3_net is not None and dm <= 0.050:
                        if c_smi not in rl_v3_graph_cache:
                            rl_v3_graph_cache[c_smi] = extract_c2ms_v3_graph(c_smi)
                        g_v3 = rl_v3_graph_cache[c_smi]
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
                    bg_v3 = collate_c2ms_v3_records(c2ms_jobs)
                    bg_v3 = {k: v.to(device, non_blocking=True) for k, v in bg_v3.items()}
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        lq_v3, sl_v3 = c2ms_v3_net(bg_v3)
                    c_sc = compute_c2ms_v3_metrics(lq_v3, sl_v3, bg_v3)["combo_score"].cpu().numpy()
                for (pi, gi), cv in zip(c2ms_pos, c_sc):
                    rewards[pi, gi] += 0.35 * float(cv)

            rew_hist.append(float(rewards.mean()))
            valid_hist.append(n_val_cnt / float(B_p * G))
            onmass_hist.append(n_om_cnt / float(B_p * G))
            hit_hist.append(n_hit_cnt / float(B_p * G))

            r_t = torch.from_numpy(rewards).to(device)
            r_mean = r_t.mean(dim=1, keepdim=True)
            r_std = r_t.std(dim=1, keepdim=True)
            active_grp = (r_std.squeeze(1) > 1e-3)
            if not bool(active_grp.any()):
                sched_rl.step()
                continue
            adv = ((r_t - r_mean) / (r_std + 0.05)).clamp(-2.5, 2.5).reshape(-1)

            seq_in_list, seq_out_list = [], []
            for seq in gen_cpu:
                body = []
                for tid in seq[1:]:
                    if tid in (tok.eos_idx, tok.pad_idx):
                        break
                    body.append(int(tid))
                if not body:
                    body = [tok.unk_idx]
                seq_in_list.append([tok.bos_idx] + body)
                seq_out_list.append(body + [tok.eos_idx])

            max_rl_t = max(len(x) for x in seq_in_list)
            rl_in = torch.full((B_p * G, max_rl_t), tok.pad_idx, dtype=torch.long, device=device)
            rl_out = torch.full((B_p * G, max_rl_t), tok.pad_idx, dtype=torch.long, device=device)
            for idx_s, (si, so) in enumerate(zip(seq_in_list, seq_out_list)):
                rl_in[idx_s, :len(si)] = torch.tensor(si, dtype=torch.long, device=device)
                rl_out[idx_s, :len(so)] = torch.tensor(so, dtype=torch.long, device=device)
            tok_mask = (rl_out != tok.pad_idx).float()
            seq_lens = tok_mask.sum(dim=1).clamp(min=1.0)

            model.train()
            model.b3_encoder.eval()
            opt_rl.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                mem_tr, mask_tr = model.encode_memory(ft, mz, it, ln, sg, pf)
                logits_gt = model.anchor_decoder(ti_gt, mem=mem_tr, mem_pad=mask_tr)
                ce_gt = F.cross_entropy(logits_gt.float().view(-1, logits_gt.shape[-1]), to_gt.view(-1), ignore_index=tok.pad_idx)

                mem_rep = mem_tr.repeat_interleave(G, dim=0)
                mask_rep = mask_tr.repeat_interleave(G, dim=0)
                logits_pi = model.anchor_decoder(rl_in, mem=mem_rep, mem_pad=mask_rep)
                with torch.no_grad():
                    logits_ref = ref_decoder(rl_in, mem=mem_rep.detach(), mem_pad=mask_rep)

            logp_pi = F.log_softmax(logits_pi.float(), dim=-1)
            logp_ref = F.log_softmax(logits_ref.float(), dim=-1)
            tok_lp_pi = logp_pi.gather(2, rl_out.unsqueeze(-1)).squeeze(-1) * tok_mask
            tok_lp_ref = logp_ref.gather(2, rl_out.unsqueeze(-1)).squeeze(-1) * tok_mask

            diff_lp = (tok_lp_ref - tok_lp_pi).clamp(-8.0, 8.0)
            kl_tok = (torch.exp(diff_lp) - diff_lp - 1.0) * tok_mask

            grp_active_flat = active_grp.repeat_interleave(G).float()
            pg_loss_per_seq = -(adv.detach() * (tok_lp_pi.sum(dim=1) / seq_lens) - beta_kl * (kl_tok.sum(dim=1) / seq_lens))
            loss_rl = (pg_loss_per_seq * grp_active_flat).sum() / grp_active_flat.sum().clamp(min=1.0) + sft_anchor_coef * ce_gt

            loss_rl.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 0.8)
            opt_rl.step()
            sched_rl.step()

            if step_rl % eval_every == 0 or step_rl == rlvr_steps:
                v_rl = _eval_unseen_rl_val()
                log(
                    f"[Backbone-5 v2 RLVR step {step_rl}/{rlvr_steps}] "
                    f"train_R={np.mean(rew_hist[-eval_every:]):.4f} | train_om={100.0 * np.mean(onmass_hist[-eval_every:]):.1f}% | "
                    f"UNSEEN_VAL om={100.0 * v_rl['val_on_mass']:.1f}% mol_hit@4={100.0 * v_rl['val_mol_hit_at_4']:.1f}% score={v_rl['val_rl_score']:.4f} | "
                    f"{time.time() - t_rl:.1f}s"
                )
                history.append({
                    "stage": "rlvr",
                    "step": step_rl,
                    "mean_reward": round(float(np.mean(rew_hist[-eval_every:])), 5),
                    "valid_rate": round(float(np.mean(valid_hist[-eval_every:])), 5),
                    "on_mass_rate": round(float(np.mean(onmass_hist[-eval_every:])), 5),
                    "gt_hit_rate": round(float(np.mean(hit_hist[-eval_every:])), 5),
                    **v_rl,
                })
                cur_rl_exp = model.export_compact_fp16_state()
                if float(v_rl["val_rl_score"]) >= best_pos_rl_score:
                    best_pos_rl_score = float(v_rl["val_rl_score"])
                    best_pos_rl_step = step_rl
                    best_pos_rl_state = cur_rl_exp
                if float(v_rl["val_rl_score"]) >= best_rl_score:
                    best_rl_score = float(v_rl["val_rl_score"])
                    best_rl_step = step_rl
                    best_rl_state = cur_rl_exp

        best_wise_state = best_rl_state
        best_wise_alpha = 1.0 if best_rl_step > 0 else best_graft_beta
        best_wise_score = best_rl_score
        if best_rl_step > 0:
            for alpha in (0.50, 0.75):
                cand_w: Dict[str, Any] = {"use_kmd_vernier": bool(use_kmd_vernier), "mem_refiner": {}, "anchor_decoder": {}}
                for sec_k in ("mem_refiner", "anchor_decoder"):
                    for pk in best_rl_state[sec_k]:
                        t_r = best_rl_state[sec_k][pk]
                        if t_r.is_floating_point():
                            cand_w[sec_k][pk] = (alpha * t_r.float() + (1.0 - alpha) * rl_init_state[sec_k][pk].float()).half()
                        else:
                            cand_w[sec_k][pk] = t_r
                model.load_compact_state(cand_w)
                vw = _eval_unseen_rl_val()
                history.append({"stage": "rlvr_wise_ft", "best_rl_step": best_rl_step, "alpha": alpha, **vw})
                if float(vw["val_rl_score"]) >= best_wise_score:
                    best_wise_score = float(vw["val_rl_score"])
                    best_wise_alpha = alpha
                    best_wise_state = cand_w
        elif best_graft_beta <= 0.0:
            div_cands: List[Tuple[str, Dict[str, Any]]] = []
            if ws_sw_payload is not None and ws_rl_payload is not None:
                div_cands.append(("graft_0.50", _graft_rlvr_task_vector(0.50)))
            if best_pos_rl_state is not None:
                cand_p: Dict[str, Any] = {"use_kmd_vernier": bool(use_kmd_vernier), "mem_refiner": {}, "anchor_decoder": {}}
                for sec_k in ("mem_refiner", "anchor_decoder"):
                    for pk, t_r in best_pos_rl_state[sec_k].items():
                        if t_r.is_floating_point():
                            cand_p[sec_k][pk] = (0.50 * t_r.float() + 0.50 * best_sft_state[sec_k][pk].float()).half()
                        else:
                            cand_p[sec_k][pk] = t_r
                div_cands.append((f"pos_step{best_pos_rl_step}_0.50", cand_p))
            best_div_sc = -1.0
            for d_lbl, d_st in div_cands:
                model.load_compact_state(d_st)
                vd = _eval_unseen_rl_val()
                history.append({"stage": "rlvr_div_fallback", "tag": d_lbl, **vd})
                if float(vd["val_rl_score"]) > best_div_sc:
                    best_div_sc = float(vd["val_rl_score"])
                    best_wise_state = d_st
                    best_wise_score = best_div_sc
                    best_wise_alpha = 0.50
        log(
            f"[Backbone-5 v5 RLVR Selected] seed_graft={best_graft_beta:.2f} | best_step={best_rl_step}/{rlvr_steps} | "
            f"wise_alpha={best_wise_alpha:.2f} | unseen_val_rl_score={best_wise_score:.4f}"
        )
        torch.save({**best_wise_state, "history": history}, rlvr_ckpt_path)

    json.dump(history, open(out_dir / "backbone5_history.json", "w"), indent=2)
    log(f"[Backbone-5 v5] Saved SFT-SWA ({swa_ckpt_path.stat().st_size / 1e6:.1f} MB) & RLVR ({rlvr_ckpt_path.stat().st_size / 1e6:.1f} MB)")
    return swa_ckpt_path, rlvr_ckpt_path


def _self_test():
    t0 = time.time()
    b3_local = Path("results/kaggle_substructure_fpnet/spec2smiles_b3_gyro_swa_fp16.pt")
    if not b3_local.exists():
        b3_local = Path("/content/models/spec2smiles_b3_gyro_swa_fp16.pt")
    assert b3_local.exists(), f"Missing {b3_local}"
    dev = torch.device("cpu")
    b3_proto, tok, scaler, _ = load_frozen_b3_prototype(b3_local, dev)
    b5 = Backbone5AnchorRootedNet(b3_proto, dropout=0.08, use_kmd_vernier=True)

    rutin = "CC1OC(OCC2OC(Oc3c(-c4ccc(O)c(O)c4)oc4cc(O)cc(O)c4c3=O)C(O)C(O)C2O)C(O)C(O)C1O"
    piperine = "O=C(/C=C/C=C/c1ccc2c(c1)OCO2)N1CCCCC1"
    for name, smi, exp_prefix in [("Rutin", rutin, "O("), ("Piperine", piperine, "N1")]:
        ar = canonical_to_anchor_rooted_smiles(smi)
        assert ar.startswith(exp_prefix), f"Expected {name} Anchor-Rooted SMILES to start with {exp_prefix!r}, got {ar[:16]!r}"
        m_orig = Chem.MolFromSmiles(smi)
        ik_orig = Chem.MolToInchiKey(m_orig)
        assert Chem.MolToInchiKey(Chem.MolFromSmiles(ar)) == ik_orig
        for _ in range(15):
            rnd_s = Chem.MolToSmiles(m_orig, doRandom=True)
            assert canonical_to_anchor_rooted_smiles(rnd_s) == ar, f"Permutation invariance failed on {name}!"

    tids = [tok.token_to_id[t] for t in tok.tokenize(canonical_to_anchor_rooted_smiles(rutin))]
    mz1 = np.array([150.055, 151.05835, 303.050, 304.05335, 309.118, 465.103, 611.161], dtype=np.float32)
    it1 = np.array([0.25, 0.021, 0.95, 0.145, 0.40, 0.50, 1.00], dtype=np.float32)
    rf1 = np.array([1.0, 611.161, 25.0, 7.0, 0.0, 0.0, 1.0073, 610.1534], dtype=np.float32)
    sp = prepare_b5_spectrum_and_bridge_phys(mz1, it1, rf1, scaler)
    assert sp["spec_glob"].shape == (B5_GLOB_TOTAL_DIM,)
    assert sp["peak_b5"].shape == (len(mz1), B5_PEAK_DIM)
    assert sp["spec_glob"][V3_SPEC_GLOB_DIM + 5] > 0.5, "Expected glycosidic 146/162/308 NL flag > 0.5 on Rutin!"

    rec = {**sp, "tgt_in": [tok.bos_idx] + tids, "tgt_out": tids + [tok.eos_idx]}
    b = collate_b5_records([rec], pad_idx=tok.pad_idx)
    logits = b5(b["feat"], b["mzs"], b["ints"], b["lengths"], b["spec_glob"], b["peak_b5"], b["tgt_in"])
    loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), b["tgt_out"].view(-1), ignore_index=tok.pad_idx)
    loss.backward()
    assert b5.mem_refiner.glob_proj[2].weight.grad is not None
    assert b5.mem_refiner.kmd_vernier is not None and b5.mem_refiner.kmd_vernier.glob_proj[2].weight.grad is not None

    st_exp = b5.export_compact_fp16_state()
    b5_re = Backbone5AnchorRootedNet(b3_proto, use_kmd_vernier=False)
    b5_re.load_compact_state(st_exp)
    assert b5_re.mem_refiner.kmd_vernier is not None

    dummy_pools = {"m1": {"IK_RUT": {"smiles": rutin, "mass": 610.1534, "votes": 8.0, "tf_prob_mean": 0.15, "c2ms_combo": 0.65}}}
    dummy_specs = {"m1": [{"mz": mz1, "it": it1, "feat": rf1, "prec": 611.161, "ce_resolved": 25.0, "ion_mode": 1.0, "adduct": "[M+H]+"}]}
    res = score_and_augment_pools_with_backbone5(
        b5, tok, scaler, dummy_pools, dummy_specs, {"m1": 610.1534}, dev,
        num_samples_per_spec=2, num_merged_samples=1, tf_top_k=8,
    )
    assert "IK_RUT" in res["m1"] and res["m1"]["IK_RUT"]["b5_tf_mlp"] > -5.0
    print(f"  Backbone5AnchorRootedNet v2 (KMD+AntiOverfit) self-test OK in {time.time() - t0:.2f}s | step0_rutin_anchor_nll={float(loss.item()):.4f} | b5_tf_mlp={res['m1']['IK_RUT']['b5_tf_mlp']:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--data", type=Path, default=Path("/content/ws/s2s_data"))
    ap.add_argument("--out", type=Path, default=Path("/content/results/backbone5_v2_exp"))
    ap.add_argument("--b3_ckpt", type=Path, default=Path("/content/models/spec2smiles_b3_gyro_swa_fp16.pt"))
    ap.add_argument("--c2ms_v3_ckpt", type=Path, default=Path("/content/results/c2ms_v3_exp/c2ms_v3_swa_fp16.pt"))
    ap.add_argument("--sft_epochs", type=int, default=3)
    ap.add_argument("--rlvr_steps", type=int, default=300)
    ap.add_argument("--batch_size", type=int, default=160)
    ap.add_argument("--seed", type=int, default=52)
    args = ap.parse_args()
    if args.self_test:
        _self_test()
    elif args.train:
        train_backbone5_pipeline(
            data_dir=args.data,
            out_dir=args.out,
            b3_ckpt_path=args.b3_ckpt,
            c2ms_v3_ckpt_path=args.c2ms_v3_ckpt if args.c2ms_v3_ckpt.exists() else None,
            sft_epochs=args.sft_epochs,
            rlvr_steps=args.rlvr_steps,
            batch_size=args.batch_size,
            seed=args.seed,
        )
    else:
        ap.print_help()
