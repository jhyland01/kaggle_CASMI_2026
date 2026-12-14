"""Phase 14 Todo 2 (exp23): Peak-Spacing & Peak-Ratio Cross-Modal Spectrum-Graph Isomer Reranker (`SpecGraphCrossReranker`).

Directly implements the four 2025-2026 tandem MS/MS attention breakthroughs missing from
single-spectrum / forward-only simulators:
  1. Continuous-m/z Rotary Position Embedding (`GyroNovo`, arXiv:2609.30542):
       q_tilde_i = R(m_i) q_i,  k_tilde_j = R(m_j) k_j  =>  a_ij = (1/sqrt(d_h)) q_i^T R(m_j - m_i) k_j
     combining log-spaced wavelengths [1.0, 2000.0] Da with exact chemical neutral-loss wavelengths
     for content-dependent SIGNED mass-spacing selectivity at O(N) cost.
  2. Signed Directional Peak Spacing (dm_ij = m_i - m_j) + Pairwise Log-Intensity Ratio
     (rho_ij = log(I_i / I_j)) Edge Bias AND Edge-Value Message Updates (`DreaMS`, `DiffMS/MIST`):
       y_i = sum_j alpha_ij * (v_j + W_EV * E_ij)
     explicitly separating parent->daughter losses (+dm_ij) from daughter->parent (+|-dm_ij|) and
     capturing RRKM unimolecular competitive branching ratios between regioisomer cleavage pathways.
  3. 3-Body Fragmentation-Cascade Triangle Gating (`MBGen`, arXiv:2602.01643) + Multi-Collision-Energy
     Kinetic Branching Ratios (`MultiCE`):
       - Updates pairwise edge embeddings across top-K_tri intense peaks via 3-body axial attention
         capturing sequential/concerted 2-step losses (m_i -> m_k -> m_j, dm_ik + dm_kj = dm_ij).
       - Natively aggregates all M spectra of a molecule across collision energies, computing per-peak
         cross-CE appearance/survival log-slopes log(I(m, CE_hi) / I(m, CE_lo)) / dCE within +-10 mDa.
  4. Mass-Aligned Bidirectional `(Peaks <-> Candidate 0/1/2-Bond Cleaved Subgraphs & Dual Line-Graph)`
     Cross-Attention + Candidate-Set Margin-Clamped Listwise InfoNCE (`MSAlign` Lemma 0, `GLACIER` App. E):
       - Cross-attends observed peaks directly against the candidate isomer's exact float64 cleaved
         subgraph ion channels (3, 8, 22 mDa Gaussian mass-match kernels + signed mass offset +
         complementary neutral-loss match), producing an orthogonal cross-modal isomer score `sgr_score`.
       - Strictly purely generative (`LIB_WEIGHT = 0.0`): trained 100% on leak-free competition
         `train.parquet` molecule bags + synthetic formula-preserving isomer decoys.

Local self-test (verifies peak-permutation invariance, zero batch-padding leakage, gradients & pool scoring):
  .venv/bin/python -m lm.spec_graph_reranker --self_test

Colab training:
  python -m lm.spec_graph_reranker --train \
      --data /content/ws/s2s_data \
      --out /content/results/sgr_exp23 \
      --steps 3000
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import pickle
import random
import time
from dataclasses import asdict, dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.inchi import MolToInchiKey

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from lm.c2ms_linegraph import (
    ATOM_FEAT_DIM,
    BOND_FEAT_DIM,
    C2MS_ADDUCT_VOCAB,
    C2MS_H_SHIFTS,
    FRAG_META_DIM,
    MAX_CARRIERS,
    N_H_SHIFTS,
    _H_MASS,
    DualLineGraphLayer,
    SwiGLUFFN,
    build_leak_free_c2ms_splits,
    extract_c2ms_graph,
    get_c2ms_adduct_info,
    log,
    synthesize_isomer_decoys,
)
from lm.foam_opt import generate_foam_mutations

RDLogger.DisableLog("rdApp.*")

# Exact monoisotopic chemical neutral-loss / isotope / homologous wavelengths (Da)
SGR_CHEM_WAVELENGTHS_DA: Tuple[float, ...] = (
    1.00335484,   # 13C - 12C isotope spacing
    1.00782503,   # H radical
    2.01565006,   # H2 / unsaturation spacing
    14.01565006,  # CH2 homologous series
    15.02347510,  # CH3 radical loss
    15.99491462,  # O / CH4 ambiguity band
    17.02654910,  # NH3 loss
    18.01056468,  # H2O loss
    27.99491462,  # CO loss
    28.03130013,  # C2H4 retro-cleavage
    31.97207100,  # S / CH3OH band
    42.01056468,  # C2H2O ketene loss (flavonoids / acetamides)
    43.98982924,  # CO2 loss
    56.02621475,  # C3H4O / 2CO loss
)

PEAK_FEAT_DIM = 18  # per-peak intensity, survival, isotope, multi-CE kinetic slope & CE context


@dataclass
class SGRConfig:
    d_model: int = 256
    n_heads: int = 8
    d_edge: int = 48
    n_spec_layers: int = 3
    n_graph_layers: int = 3
    n_cross_layers: int = 2
    n_tri_peaks: int = 24       # precursor + top-23 peaks participate in O(K^3) 3-body triangle update
    max_bag_peaks: int = 80     # precursor tokens + multi-CE peaks per molecule bag
    max_spectra_per_mol: int = 4
    max_atoms: int = 112
    max_bonds: int = 128
    max_frags: int = 256
    dropout: float = 0.06
    homog_adduct_bags: bool = False


# ==============================================================================
# 1. Multi-Collision-Energy Molecule-Bag Spectrum Extractor (Kinetic Ratios!)
# ==============================================================================
def extract_multice_molecule_bag(
    spec_list: Sequence[Dict[str, Any]],
    max_bag_peaks: int = 80,
    max_spectra: int = 4,
    match_tol_da: float = 0.012,
) -> Dict[str, Any]:
    """Packs 1..M spectra of a molecule into an unordered set of precursor + multi-CE peak tokens
    enriched with exact cross-CE kinetic branching / survival log-ratios!

    Every token has:
      - mz_f64:   exact float64 m/z (for Continuous-m/z RoPE, signed dm_ij, and float64 subgraph matching)
      - log_int:  log(relative_intensity) in [-9.2, 0.05] (for pairwise log(I_i / I_j) ratios)
      - spec_idx: which spectrum 0..M-1 in the bag it came from (0 for master precursor tokens)
      - feat:     [PEAK_FEAT_DIM] vector encoding intensity, entropy weight, precursor loss, local
                  M+1/M+2 isotope ratios, collision energy (CE, NCE), AND cross-CE kinetic log-slope
                  log(I(m, CE_hi) / I(m, CE_lo)) / dCE!
    """
    chosen_specs = list(spec_list)[:max_spectra]
    if not chosen_specs:
        return {
            "mz_f64": np.array([300.0], dtype=np.float64),
            "log_int": np.array([0.0], dtype=np.float32),
            "spec_id": np.array([0], dtype=np.int16),
            "is_prec": np.array([True], dtype=np.bool_),
            "feat": np.zeros((1, PEAK_FEAT_DIM), dtype=np.float32),
            "adduct": "[M+H]+",
            "ion_mode": 1.0,
            "mean_ce": 30.0,
            "prec_mz": 300.0,
        }

    # Parse & clean each spectrum, sorted by resolved collision energy ascending (CE_lo -> CE_hi)
    parsed = []
    for sp in chosen_specs:
        mz = np.asarray(sp["mz"], dtype=np.float64)
        it = np.asarray(sp["it"], dtype=np.float64)
        mask = np.isfinite(mz) & np.isfinite(it) & (mz >= 25.0) & (mz <= 1500.0) & (it > 0.0)
        mz, it = mz[mask], it[mask]
        if len(mz) > 0:
            mx = float(it.max())
            rel = it / max(mx, 1e-12)
            keep = rel >= 1e-3
            mz, rel = mz[keep], rel[keep]
        else:
            rel = it
        ce = float(sp.get("ce_resolved", sp["feat"][2] if "feat" in sp else 30.0))
        if not np.isfinite(ce) or ce <= 0.0:
            ce = 30.0
        prec = float(sp.get("prec", sp["feat"][1] if "feat" in sp else 300.0))
        ion_m = 1.0 if float(sp.get("ion_mode", sp["feat"][0] if "feat" in sp else 1.0)) > 0.0 else -1.0
        adduct = str(sp.get("adduct", "[M+H]+"))
        parsed.append({"mz": mz, "rel": rel, "ce": ce, "prec": prec, "ion_mode": ion_m, "adduct": adduct})

    parsed.sort(key=lambda d: d["ce"])
    n_sp = len(parsed)
    ce_lo = parsed[0]["ce"]
    ce_hi = parsed[-1]["ce"]
    d_ce = max(ce_hi - ce_lo, 5.0)

    # Dominant adduct/polarity/precursor for candidate ion channel enumeration
    dom = parsed[0]
    prec_mz0 = dom["prec"]
    ion_mode0 = dom["ion_mode"]
    adduct0 = dom["adduct"]
    mean_ce = float(np.mean([p["ce"] for p in parsed]))

    # Helper to look up matched peak intensity in another spectrum within +-match_tol_da
    def _lookup_rel(sp_d: dict, target_m: float) -> float:
        m_arr = sp_d["mz"]
        if len(m_arr) == 0:
            return 0.0
        diffs = np.abs(m_arr - target_m)
        j = int(np.argmin(diffs))
        if diffs[j] <= match_tol_da:
            return float(sp_d["rel"][j])
        return 0.0

    # Precursor survival at low vs high CE
    surv_lo = _lookup_rel(parsed[0], prec_mz0)
    surv_hi = _lookup_rel(parsed[-1], prec_mz0)
    prec_surv_log_ratio = float(np.clip(math.log((surv_hi + 1e-3) / (surv_lo + 1e-3)), -6.0, 6.0))

    # Token 0: Master Precursor Token (m_0 = prec_mz0, I_0 = 1.0 -> log_int = 0.0)
    tok_mzs: List[float] = [prec_mz0]
    tok_log_int: List[float] = [0.0]
    tok_spec_id: List[int] = [0]
    tok_is_prec: List[bool] = [True]
    f0 = np.zeros(PEAK_FEAT_DIM, dtype=np.float32)
    f0[0] = 1.0  # is_precursor_token
    f0[1] = 1.0  # rel_int = 1.0
    f0[2] = float(mean_ce / 60.0)
    f0[3] = float((mean_ce * 500.0 / max(prec_mz0, 80.0)) / 60.0)
    f0[4] = float(ion_mode0)
    f0[5] = float(min(n_sp, 4) / 4.0)
    f0[6] = float((ce_hi - ce_lo) / 50.0)
    f0[7] = float(surv_lo)
    f0[8] = float(surv_hi)
    f0[9] = float(prec_surv_log_ratio / 6.0)
    tok_feats: List[np.ndarray] = [f0]

    # Allocate peak budget across the M spectra, prioritizing intense diagnostic peaks
    cand_peaks = []
    for s_idx, sp_d in enumerate(parsed):
        mz_a, rel_a = sp_d["mz"], sp_d["rel"]
        if len(mz_a) == 0:
            continue
        p_sum = float(rel_a.sum())
        p_norm = rel_a / max(p_sum, 1e-12)
        s_ent = float(-np.sum(p_norm * np.log(np.maximum(p_norm, 1e-12))))
        w_pow = 0.25 + 0.5 * s_ent if s_ent < 3.0 else 1.0
        p_ent = np.power(p_norm, w_pow)
        p_ent = p_ent / max(float(p_ent.sum()), 1e-12)

        ce_s = sp_d["ce"]
        prec_s = sp_d["prec"]
        nce_s = (ce_s * 500.0 / max(prec_s, 80.0)) / 60.0
        surv_s = _lookup_rel(sp_d, prec_s)

        for k in range(len(mz_a)):
            mk_val = float(mz_a[k])
            rk_val = float(rel_a[k])
            ek_val = float(p_ent[k])
            log_rk = float(math.log(max(rk_val, 1e-4)))

            # Local M+1 (13C) and M+2 (Cl/Br/S) isotope ratios within the same spectrum
            r_m1 = _lookup_rel(sp_d, mk_val + 1.003355)
            r_p1 = _lookup_rel(sp_d, mk_val - 1.003355)
            r_m2 = _lookup_rel(sp_d, mk_val + 1.99705)
            iso_daughter_m1 = min(2.0, r_m1 / max(rk_val, 1e-3))
            is_c13_satellite = 1.0 if (r_p1 > rk_val * 1.3) else 0.0
            iso_daughter_m2 = min(2.0, r_m2 / max(rk_val, 1e-3))

            # Cross-CE kinetic branching / appearance slope across low vs high CE spectra!
            if n_sp >= 2:
                r_at_lo = _lookup_rel(parsed[0], mk_val)
                r_at_hi = _lookup_rel(parsed[-1], mk_val)
                kin_log_ratio = float(np.clip(math.log((r_at_hi + 1e-3) / (r_at_lo + 1e-3)), -6.0, 6.0))
                kin_slope = float(np.clip(kin_log_ratio / (d_ce / 20.0), -4.0, 4.0))
                spec_presence = sum(1.0 for sp_o in parsed if _lookup_rel(sp_o, mk_val) >= 2e-3) / float(n_sp)
            else:
                kin_log_ratio = 0.0
                kin_slope = 0.0
                spec_presence = 1.0

            is_near_prec = 1.0 if abs(mk_val - prec_s) <= 1.5 else 0.0
            log_to_surv = float(np.clip(math.log((rk_val + 1e-3) / (surv_s + 1e-3)), -6.0, 6.0))

            fv = np.zeros(PEAK_FEAT_DIM, dtype=np.float32)
            fv[0] = 0.0
            fv[1] = float(rk_val)
            fv[2] = float(ce_s / 60.0)
            fv[3] = float(nce_s)
            fv[4] = float(ion_mode0)
            fv[5] = float(math.sqrt(rk_val))
            fv[6] = float(ek_val)
            fv[7] = float((log_rk + 9.21) / 9.21)
            fv[8] = float(np.clip((prec_s - mk_val) / max(prec_s, 100.0), -0.2, 1.0))
            fv[9] = float(log_to_surv / 6.0)
            fv[10] = float(is_near_prec)
            fv[11] = float(iso_daughter_m1 * 0.5)
            fv[12] = float(is_c13_satellite)
            fv[13] = float(iso_daughter_m2 * 0.5)
            fv[14] = float(kin_log_ratio / 6.0)
            fv[15] = float(kin_slope / 4.0)
            fv[16] = float(spec_presence)
            fv[17] = float((s_idx / max(n_sp - 1, 1)) if n_sp > 1 else 0.5)

            # Priority keeps diagnostic product ions across all CEs
            prio = ek_val * (0.65 if is_near_prec > 0.5 else 1.0) * (1.0 + 0.15 * abs(kin_log_ratio))
            cand_peaks.append((prio, mk_val, log_rk, s_idx, fv))

    # Sort by priority ONLY to truncate if > max_bag_peaks - 1 (all attention layers are 100% permutation-equivariant!)
    if len(cand_peaks) > max_bag_peaks - 1:
        cand_peaks.sort(key=lambda t: -t[0])
        cand_peaks = cand_peaks[: max_bag_peaks - 1]
    else:
        # Sort by decreasing intensity so top-K_tri 3-body subset deterministically selects the K_tri strongest peaks regardless of input order!
        cand_peaks.sort(key=lambda t: (-t[2], t[1]))

    if len(cand_peaks) > 1:
        cand_peaks.sort(key=lambda t: (-t[2], t[1]))

    for _pr, mk_v, lrk_v, s_i, fv in cand_peaks:
        tok_mzs.append(mk_v)
        tok_log_int.append(lrk_v)
        tok_spec_id.append(s_i)
        tok_is_prec.append(False)
        tok_feats.append(fv)

    return {
        "mz_f64": np.asarray(tok_mzs, dtype=np.float64),
        "log_int": np.asarray(tok_log_int, dtype=np.float32),
        "spec_id": np.asarray(tok_spec_id, dtype=np.int16),
        "is_prec": np.asarray(tok_is_prec, dtype=np.bool_),
        "feat": np.stack(tok_feats, axis=0),
        "adduct": adduct0,
        "ion_mode": float(ion_mode0),
        "mean_ce": float(mean_ce),
        "prec_mz": float(prec_mz0),
    }


# ==============================================================================
# 2. Continuous-m/z RoPE + Signed-Spacing + Peak-Ratio + 3-Body Spectral Encoder
# ==============================================================================
class SplitMassDefectFourier(nn.Module):
    """DreaMS-inspired split integer/coarse + decimal mass-defect + exact chemical neutral-loss Fourier basis."""

    def __init__(self, n_coarse: int = 24, n_fine: int = 24, max_mz: float = 1200.0):
        super().__init__()
        self.max_mz = max_mz
        coarse_wl = torch.exp(torch.linspace(math.log(max_mz), math.log(1.0), n_coarse))
        fine_wl = torch.exp(torch.linspace(math.log(1.0), math.log(0.002), n_fine))
        chem_wl = torch.tensor(SGR_CHEM_WAVELENGTHS_DA, dtype=torch.float32)
        all_wl = torch.cat([coarse_wl, fine_wl, chem_wl], dim=0)
        self.register_buffer("inv_wl", (2.0 * math.pi) / all_wl, persistent=False)
        self.out_dim = 2 * len(all_wl) + 3

    def forward(self, m_f64: torch.Tensor) -> torch.Tensor:
        # Compute phases in float64 before sin/cos so sub-mDa mass defects at m/z 800 retain full precision!
        phases = (m_f64.unsqueeze(-1) * self.inv_wl.to(torch.float64)).float()
        sc = torch.cat([torch.sin(phases), torch.cos(phases)], dim=-1)
        md = (m_f64 - torch.round(m_f64)).float()
        mk = m_f64 * (14.00000000 / 14.01565006)
        kmd_ch2 = (mk - torch.round(mk)).float()
        mo = m_f64 * (16.00000000 / 15.99491462)
        kmd_o = (mo - torch.round(mo)).float()
        return torch.cat([sc, torch.stack([md, kmd_ch2, kmd_o], dim=-1)], dim=-1)


class ContinuousMzRoPE(nn.Module):
    """GyroNovo Continuous-m/z Rotary Position Embedding: q_tilde = R(m_i)q_i, k_tilde = R(m_j)k_j."""

    def __init__(self, head_dim: int):
        super().__init__()
        assert head_dim % 2 == 0
        half = head_dim // 2
        chem = torch.tensor(SGR_CHEM_WAVELENGTHS_DA[: min(len(SGR_CHEM_WAVELENGTHS_DA), half // 2)], dtype=torch.float64)
        n_log = half - len(chem)
        log_wl = torch.exp(torch.linspace(math.log(2000.0), math.log(0.25), n_log, dtype=torch.float64))
        wl = torch.cat([log_wl, chem], dim=0)
        self.register_buffer("inv_wl_f64", (2.0 * math.pi) / wl, persistent=False)

    def get_cos_sin(self, mz_f64: torch.Tensor, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        # mz_f64: [B, P] -> phases [B, 1, P, head_dim//2]
        phi = (mz_f64.unsqueeze(-1) * self.inv_wl_f64.view(1, 1, -1)).float()
        cos = torch.cos(phi).unsqueeze(1).to(dtype)
        sin = torch.sin(phi).unsqueeze(1).to(dtype)
        return cos, sin

    @staticmethod
    def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x: [B, H, P, Dh]
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        rx1 = x1 * cos - x2 * sin
        rx2 = x1 * sin + x2 * cos
        return torch.stack([rx1, rx2], dim=-1).flatten(-2)


class ThreeBodyCascadeEdgeUpdater(nn.Module):
    """MBGen Many-Body Attention Module over ALL pairwise (spacing, intensity-ratio) edges E_ij.

    Evaluates 2-step sequential/concerted fragmentation cascades (peak i -> intermediate peak k -> daughter peak j)
    with 100% peak-order permutation equivariance and strict padding isolation.
    """

    def __init__(self, d_edge: int, n_tri_peaks: int = 80, dropout: float = 0.05):
        super().__init__()
        self.n_tri = n_tri_peaks
        self.norm = nn.LayerNorm(d_edge)
        self.wq = nn.Linear(d_edge, d_edge, bias=False)
        self.wk = nn.Linear(d_edge, d_edge, bias=False)
        self.wv = nn.Linear(d_edge, d_edge, bias=False)
        self.wb = nn.Linear(d_edge, 2)
        self.wg = nn.Linear(d_edge, d_edge)
        self.out = nn.Linear(d_edge, d_edge)
        self.drop = nn.Dropout(dropout)

    def forward(self, edge_emb: torch.Tensor, peak_valid: torch.Tensor) -> torch.Tensor:
        # edge_emb: [B, P, P, De], peak_valid: [B, P] bool
        bsz, n_p, _, d_e = edge_emb.shape
        if n_p < 3:
            return edge_emb

        e_norm = self.norm(edge_emb)                    # [B, P, P, De]
        q_ik = self.wq(e_norm)                          # [B, i, k, d]
        k_kj = self.wk(e_norm)                          # [B, k, j, d]
        v_kj = self.wv(e_norm)                          # [B, k, j, d]
        b_2 = self.wb(e_norm)                           # [B, P, P, 2]
        b_ik = b_2[..., 0]                              # [B, i, k]
        b_kj = b_2[..., 1]                              # [B, k, j]

        # Score intermediate cascade node k for pair (i, j):
        # peak i loses dm_{ik} to intermediate peak k, which loses dm_{kj} to daughter peak j!
        scale = d_e ** -0.5
        s_ijk = (
            torch.einsum("bikd,bkjd->bijk", q_ik, k_kj) * scale
            + b_ik.unsqueeze(2)
            + b_kj.transpose(1, 2).unsqueeze(1)
        )
        # Mask invalid intermediate peak k (strictly avoiding padded peaks!)
        k_mask = peak_valid.view(bsz, 1, 1, n_p)
        s_ijk = s_ijk.masked_fill(~k_mask, -1e4)
        alpha = torch.softmax(s_ijk.float(), dim=-1).to(edge_emb.dtype)
        alpha = alpha * k_mask.to(edge_emb.dtype)

        # Weighted message over intermediate cascades k, gated by direct pair gate g_{i,j}
        z_ij = torch.einsum("bijk,bkjd->bijd", alpha, v_kj) * torch.sigmoid(self.wg(e_norm))
        pair_valid = (peak_valid.unsqueeze(2) & peak_valid.unsqueeze(1)).unsqueeze(-1).to(edge_emb.dtype)
        delta = self.drop(self.out(z_ij)) * pair_valid
        return edge_emb + delta


class PeakSpacingRatioAttentionLayer(nn.Module):
    """Self-attention combining Continuous-m/z RoPE + Signed Spacing/Ratio Logit Bias + Edge-Value Message Updates."""

    def __init__(self, d_model: int, n_heads: int, d_edge: int, dropout: float = 0.06):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        assert self.head_dim * n_heads == d_model

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.edge_bias = nn.Sequential(
            nn.LayerNorm(d_edge),
            nn.Linear(d_edge, n_heads),
        )
        # Edge-into-value projection (DreaMS / MIST): injects signed dm_ij & log(I_i/I_j) directly into value updates!
        self.edge_val = nn.Sequential(
            nn.LayerNorm(d_edge),
            nn.Linear(d_edge, n_heads * self.head_dim, bias=False),
        )
        self.edge_val_scale = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.25))
        self.out_proj = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        edge_emb: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        peak_valid: torch.Tensor,
    ) -> torch.Tensor:
        bsz, n_p, d = x.shape
        v_f = peak_valid.unsqueeze(-1).to(x.dtype)
        h = self.norm1(x)
        q, k, v = self.qkv(h).view(bsz, n_p, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)

        # Apply Continuous-m/z RoPE to q and k -> q_i^T R(m_j - m_i) k_j
        q_rot = ContinuousMzRoPE.apply_rotary(q, rope_cos, rope_sin)
        k_rot = ContinuousMzRoPE.apply_rotary(k, rope_cos, rope_sin)

        e_bias = 4.0 * torch.tanh(self.edge_bias(edge_emb)).permute(0, 3, 1, 2)  # [B, H, P, P]
        logits = torch.matmul(q_rot, k_rot.transpose(-2, -1)) * (self.head_dim ** -0.5) + e_bias
        logits = logits.masked_fill(~peak_valid.view(bsz, 1, 1, n_p), -1e4)

        probs = torch.softmax(logits.float(), dim=-1).to(x.dtype)
        probs = probs * peak_valid.view(bsz, 1, 1, n_p).to(x.dtype)

        # Standard node value sum + Edge-Value message sum: sum_j probs_{h,i,j} * (v_{h,j} + scale * E_val_{h,i,j})
        y_node = torch.matmul(probs, v)  # [B, H, P, Dh]
        e_v = self.edge_val(edge_emb).view(bsz, n_p, n_p, self.n_heads, self.head_dim)
        y_edge = torch.einsum("bhij,bijhd->bhid", probs, e_v)
        y = (y_node + self.edge_val_scale.to(x.dtype) * y_edge).transpose(1, 2).reshape(bsz, n_p, d)

        x = (x + self.drop(self.out_proj(y))) * v_f
        x = (x + self.ffn(self.norm2(x))) * v_f
        return x


# ==============================================================================
# 3. Mass-Aligned Bidirectional `(Peaks <-> Candidate Cleaved Subgraphs)` Cross-Attention
# ==============================================================================
class MassAlignedCrossAttentionLayer(nn.Module):
    """Bidirectional Cross-Attention between Observed Multi-CE Peaks and Candidate Cleaved Subgraphs."""

    def __init__(self, d_model: int, n_heads: int, d_align: int = 16, dropout: float = 0.06):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # 1. Peaks attending to Candidate Cleaved Subgraphs
        self.norm_p1 = nn.LayerNorm(d_model)
        self.norm_f1 = nn.LayerNorm(d_model)
        self.qp = nn.Linear(d_model, d_model, bias=False)
        self.kf = nn.Linear(d_model, d_model, bias=False)
        self.vf = nn.Linear(d_model, d_model, bias=False)
        self.align_bias_pf = nn.Sequential(nn.Linear(d_align, n_heads * 2), nn.SiLU(), nn.Linear(n_heads * 2, n_heads))
        self.align_val_pf = nn.Linear(d_align, d_model, bias=False)
        self.out_p = nn.Linear(d_model, d_model)
        self.ffn_p = SwiGLUFFN(d_model, dropout=dropout)
        self.norm_p2 = nn.LayerNorm(d_model)

        # 2. Candidate Cleaved Subgraphs attending back to Observed Peaks
        self.norm_f2 = nn.LayerNorm(d_model)
        self.qf = nn.Linear(d_model, d_model, bias=False)
        self.kp = nn.Linear(d_model, d_model, bias=False)
        self.vp = nn.Linear(d_model, d_model, bias=False)
        self.align_bias_fp = nn.Sequential(nn.Linear(d_align, n_heads * 2), nn.SiLU(), nn.Linear(n_heads * 2, n_heads))
        self.out_f = nn.Linear(d_model, d_model)
        self.ffn_f = SwiGLUFFN(d_model, dropout=dropout)
        self.norm_f3 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        h_peak: torch.Tensor,
        h_frag: torch.Tensor,
        align_feat: torch.Tensor,
        peak_valid: torch.Tensor,
        frag_valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # h_peak: [B, P, D], h_frag: [B, F, D], align_feat: [B, P, F, Da]
        bsz, n_p, d = h_peak.shape
        n_f = h_frag.shape[1]
        pv_f = peak_valid.unsqueeze(-1).to(h_peak.dtype)
        fv_f = frag_valid.unsqueeze(-1).to(h_frag.dtype)
        scale = self.head_dim ** -0.5

        # A. Peaks -> Candidate Subgraphs (does every intense peak find a chemically labile subgraph at exact m/z?)
        hp = self.norm_p1(h_peak)
        hf = self.norm_f1(h_frag)
        q_p = self.qp(hp).view(bsz, n_p, self.n_heads, self.head_dim).transpose(1, 2)
        k_f = self.kf(hf).view(bsz, n_f, self.n_heads, self.head_dim).transpose(1, 2)
        v_f = self.vf(hf).view(bsz, n_f, self.n_heads, self.head_dim).transpose(1, 2)

        b_pf = 5.0 * torch.tanh(self.align_bias_pf(align_feat)).permute(0, 3, 1, 2)  # [B, H, P, F]
        s_pf = torch.matmul(q_p, k_f.transpose(-2, -1)) * scale + b_pf
        s_pf = s_pf.masked_fill(~frag_valid.view(bsz, 1, 1, n_f), -1e4)
        a_pf = torch.softmax(s_pf.float(), dim=-1).to(h_peak.dtype) * frag_valid.view(bsz, 1, 1, n_f).to(h_peak.dtype)

        yp_node = torch.matmul(a_pf, v_f).transpose(1, 2).reshape(bsz, n_p, d)
        # Inject exact mass-alignment edge summary into peak update
        a_pf_mean = a_pf.mean(dim=1)  # [B, P, F]
        yp_align = self.align_val_pf(torch.einsum("bpf,bpfd->bpd", a_pf_mean, align_feat))
        h_peak = (h_peak + self.drop(self.out_p(yp_node + 0.30 * yp_align))) * pv_f
        h_peak = (h_peak + self.ffn_p(self.norm_p2(h_peak))) * pv_f

        # B. Candidate Subgraphs -> Observed Peaks (do the candidate's most labile cleavages actually appear in S?)
        hf2 = self.norm_f2(h_frag)
        hp2 = self.norm_p1(h_peak)
        q_f = self.qf(hf2).view(bsz, n_f, self.n_heads, self.head_dim).transpose(1, 2)
        k_p = self.kp(hp2).view(bsz, n_p, self.n_heads, self.head_dim).transpose(1, 2)
        v_p = self.vp(hp2).view(bsz, n_p, self.n_heads, self.head_dim).transpose(1, 2)

        b_fp = 5.0 * torch.tanh(self.align_bias_fp(align_feat)).permute(0, 3, 2, 1)  # [B, H, F, P]
        s_fp = torch.matmul(q_f, k_p.transpose(-2, -1)) * scale + b_fp
        s_fp = s_fp.masked_fill(~peak_valid.view(bsz, 1, 1, n_p), -1e4)
        a_fp = torch.softmax(s_fp.float(), dim=-1).to(h_frag.dtype) * peak_valid.view(bsz, 1, 1, n_p).to(h_frag.dtype)

        yf_node = torch.matmul(a_fp, v_p).transpose(1, 2).reshape(bsz, n_f, d)
        h_frag = (h_frag + self.drop(self.out_f(yf_node))) * fv_f
        h_frag = (h_frag + self.ffn_f(self.norm_f3(h_frag))) * fv_f
        return h_peak, h_frag


# ==============================================================================
# 4. Full SpecGraphCrossReranker Model
# ==============================================================================
class SpecGraphCrossReranker(nn.Module):
    """Cross-modal isomer discriminator pairing Peak-Spacing/Peak-Ratio Spectral Attention with Dual Line-Graph Subgraphs."""

    def __init__(self, cfg: Optional[SGRConfig] = None):
        super().__init__()
        self.cfg = cfg or SGRConfig()
        d = self.cfg.d_model
        de = self.cfg.d_edge

        # --- A. Spectral Peak / Spacing / Ratio Stream ---
        self.mz_fourier = SplitMassDefectFourier(n_coarse=24, n_fine=24, max_mz=1200.0)
        self.rope = ContinuousMzRoPE(head_dim=d // self.cfg.n_heads)
        # Peak input: Fourier(m_i) + Fourier(prec_mz - m_i) + PEAK_FEAT_DIM
        peak_in_dim = 2 * self.mz_fourier.out_dim + PEAK_FEAT_DIM
        self.peak_in = nn.Sequential(
            nn.Linear(peak_in_dim, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )

        # Pairwise Signed Spacing + Log-Intensity-Ratio Edge Encoder:
        # signed Fourier(|dm|) + sign(dm) * sin_harmonics + [dm/500, sign(dm), dm_md, log(I_i/I_j)/6, tanh(log(I_i/I_j)/2), sqrt(I_i*I_j), same_spec, involves_prec]
        chem_wl = torch.tensor(SGR_CHEM_WAVELENGTHS_DA, dtype=torch.float64)
        log_wl = torch.exp(torch.linspace(math.log(600.0), math.log(0.5), 14, dtype=torch.float64))
        pair_wl = torch.cat([log_wl, chem_wl], dim=0)
        self.register_buffer("pair_inv_wl_f64", (2.0 * math.pi) / pair_wl, persistent=False)
        pair_in_dim = 2 * len(pair_wl) + 9
        self.edge_in = nn.Sequential(
            nn.Linear(pair_in_dim, de * 2),
            nn.SiLU(),
            nn.Linear(de * 2, de),
            nn.LayerNorm(de),
        )
        self.tri_updater = ThreeBodyCascadeEdgeUpdater(de, n_tri_peaks=self.cfg.n_tri_peaks, dropout=self.cfg.dropout)
        self.spec_layers = nn.ModuleList([
            PeakSpacingRatioAttentionLayer(d, self.cfg.n_heads, de, dropout=self.cfg.dropout)
            for _ in range(self.cfg.n_spec_layers)
        ])

        # --- B. Candidate Primal-Atom + Bond Line-Graph + Cleaved-Subgraph Stream ---
        self.atom_in = nn.Sequential(nn.Linear(ATOM_FEAT_DIM, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.bond_in = nn.Sequential(nn.Linear(BOND_FEAT_DIM, d), nn.LayerNorm(d), nn.SiLU(), nn.Linear(d, d))
        self.adduct_emb = nn.Embedding(len(C2MS_ADDUCT_VOCAB), 32)
        self.cond_in = nn.Sequential(nn.Linear(32 + 5, d), nn.SiLU(), nn.Linear(d, d), nn.LayerNorm(d))
        self.graph_layers = nn.ModuleList([
            DualLineGraphLayer(d_model=d, n_heads=self.cfg.n_heads, dropout=self.cfg.dropout)
            for _ in range(self.cfg.n_graph_layers)
        ])
        self.nl_emb = nn.Embedding(8, 24)
        self.meta_proj = nn.Linear(FRAG_META_DIM, 24)
        self.frag_proj = nn.Sequential(
            nn.Linear(5 * d + 48, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )

        # --- C. Exact Sub-mDa Mass-Aligned Bidirectional Cross-Attention & Compatibility Readout ---
        self.d_align = 16
        self.cross_layers = nn.ModuleList([
            MassAlignedCrossAttentionLayer(d, self.cfg.n_heads, d_align=self.d_align, dropout=self.cfg.dropout)
            for _ in range(self.cfg.n_cross_layers)
        ])
        self.peak_gate = nn.Linear(d, 1)
        self.frag_gate = nn.Linear(d, 1)
        self.score_head = nn.Sequential(
            nn.Linear(4 * d + 4, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 1, bias=False),
        )

    def encode_spectrum_bags(self, spec_batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encodes M-spectrum molecule bags once (shared across all K candidate isomers of that molecule!)."""
        mz_f64 = spec_batch["peak_mz_f64"]       # [G, P] float64
        log_int = spec_batch["peak_log_int"]     # [G, P] float32
        spec_id = spec_batch["peak_spec_id"]     # [G, P] int16
        is_prec = spec_batch["peak_is_prec"]     # [G, P] bool
        p_feat = spec_batch["peak_feat"]         # [G, P, PEAK_FEAT_DIM]
        p_valid = spec_batch["peak_valid"]       # [G, P] bool
        prec_mz_f64 = spec_batch["bag_prec_mz_f64"].unsqueeze(1)  # [G, 1]

        with torch.amp.autocast("cuda", enabled=False):
            loss_f64 = (prec_mz_f64 - mz_f64).clamp(min=-50.0, max=1200.0)
            f_mz = self.mz_fourier(mz_f64)
            f_nl = self.mz_fourier(loss_f64.abs()) * torch.where(loss_f64 >= 0.0, 1.0, -0.5).float().unsqueeze(-1)
            x_in = torch.cat([f_mz, f_nl, p_feat.float()], dim=-1)

            # Signed directional spacing dm_ij = m_i - m_j (>0: i is parent losing +dm_ij to daughter j!)
            dm_f64 = mz_f64.unsqueeze(2) - mz_f64.unsqueeze(1)  # [G, P, P]
            phases = (dm_f64.unsqueeze(-1) * self.pair_inv_wl_f64.view(1, 1, 1, -1)).float()
            # Note: sin(2*pi*dm/wl) is naturally ODD in dm_ij (preserves exact parent->daughter sign!), cos is EVEN!
            dm_f = dm_f64.float()
            dm_sign = torch.tanh(dm_f / 0.05)  # smooth exact sign transition across 50 mDa
            dm_md = (dm_f64 - torch.round(dm_f64)).float()

            # Pairwise log-intensity ratio rho_ij = log(I_i) - log(I_j) = log(I_i / I_j)
            li = log_int.float()
            rho_ij = (li.unsqueeze(2) - li.unsqueeze(1)).clamp(-9.0, 9.0)
            int_i = torch.exp(li).clamp(0.0, 1.0)
            geom_int = torch.sqrt(int_i.unsqueeze(2) * int_i.unsqueeze(1))
            same_sp = (spec_id.unsqueeze(2) == spec_id.unsqueeze(1)).float()
            inv_prec = (is_prec.unsqueeze(2) | is_prec.unsqueeze(1)).float()
            same_mz_cross_ce = ((dm_f64.abs() <= 0.012) & (spec_id.unsqueeze(2) != spec_id.unsqueeze(1))).float()

            pair_raw = torch.cat([
                torch.sin(phases),
                torch.cos(phases),
                (dm_f / 600.0).unsqueeze(-1),
                (dm_f.abs() / 600.0).unsqueeze(-1),
                dm_sign.unsqueeze(-1),
                dm_md.unsqueeze(-1),
                (rho_ij / 6.0).unsqueeze(-1),
                torch.tanh(rho_ij * 0.5).unsqueeze(-1),
                geom_int.unsqueeze(-1),
                same_sp.unsqueeze(-1),
                (0.5 * inv_prec + 0.5 * same_mz_cross_ce).unsqueeze(-1),
            ], dim=-1)

        param_dt = self.peak_in[0].weight.dtype
        h_peak = self.peak_in(x_in.to(param_dt)) * p_valid.unsqueeze(-1).to(param_dt)
        pair_valid = (p_valid.unsqueeze(2) & p_valid.unsqueeze(1)).unsqueeze(-1).to(param_dt)
        edge_emb = self.edge_in(pair_raw.to(param_dt)) * pair_valid
        edge_emb = self.tri_updater(edge_emb, p_valid)

        rope_cos, rope_sin = self.rope.get_cos_sin(mz_f64, h_peak.dtype)
        for layer in self.spec_layers:
            h_peak = layer(h_peak, edge_emb, rope_cos, rope_sin, p_valid)
        return h_peak, p_valid

    def encode_candidate_graphs(self, graph_batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encodes candidate primal-atom + bond line-graph + 0/1/2-bond cleaved subgraphs."""
        af = graph_batch["atom_feat"]
        bf = graph_batch["bond_feat"]
        av = graph_batch["atom_valid"]
        bv = graph_batch["bond_valid"]
        fv = graph_batch["frag_valid"]
        fmask = graph_batch["frag_atom_mask"]  # [B, F, N]

        h_atom = self.atom_in(af) * av.unsqueeze(-1).to(af.dtype)
        z_bond = self.bond_in(bf) * bv.unsqueeze(-1).to(bf.dtype)

        ce_n = (graph_batch["ce_ev"].clamp(2.0, 180.0) / 50.0).to(af.dtype)
        nce_n = ((graph_batch["ce_ev"].clamp(2.0, 180.0) * 500.0 / graph_batch["prec_mz"].clamp(min=80.0)) / 50.0).to(af.dtype)
        m_n = torch.log(graph_batch["total_mass"].clamp(min=50.0) / 300.0).to(af.dtype)
        cond_x = torch.cat([
            self.adduct_emb(graph_batch["adduct_id"]),
            torch.stack([graph_batch["ion_mode"].to(af.dtype), ce_n, nce_n, m_n, graph_batch["c1_valid"].to(af.dtype)], dim=-1),
        ], dim=-1)
        y_glob = self.cond_in(cond_x)

        for layer in self.graph_layers:
            h_atom, z_bond, y_glob = layer(
                h_atom, z_bond, y_glob,
                graph_batch["atom_dist"], graph_batch["bond_motif"],
                graph_batch["ea"], graph_batch["eb"], graph_batch["inc_mask"],
                av, bv,
            )

        n_f = fmask.shape[1]
        d = h_atom.shape[-1]
        fm_f = fmask.to(h_atom.dtype)
        in_sum = torch.bmm(fm_f, h_atom)
        h_in_mean = in_sum / fm_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        tot_cnt = av.to(h_atom.dtype).sum(dim=1, keepdim=True).unsqueeze(-1)
        out_cnt = (tot_cnt - fm_f.sum(dim=-1, keepdim=True)).clamp(min=1.0)
        h_out_mean = (h_atom.sum(dim=1, keepdim=True) - in_sum) / out_cnt

        neg_inf = torch.tensor(-1e4, dtype=h_atom.dtype, device=h_atom.device)
        max_chunks = []
        for f0 in range(0, n_f, 96):
            fc = fmask[:, f0:f0 + 96, :].unsqueeze(-1)
            hm = torch.where(fc, h_atom.unsqueeze(1), neg_inf).max(dim=2).values
            hm = torch.where(fc.any(dim=2), hm, torch.zeros_like(hm))
            max_chunks.append(hm)
        h_in_max = torch.cat(max_chunks, dim=1)

        cb1 = graph_batch["cut_b1"]
        cb2 = graph_batch["cut_b2"]
        z1 = torch.gather(z_bond, 1, cb1.clamp(min=0).unsqueeze(-1).expand(-1, -1, d)) * (cb1 >= 0).unsqueeze(-1).to(z_bond.dtype)
        z2 = torch.gather(z_bond, 1, cb2.clamp(min=0).unsqueeze(-1).expand(-1, -1, d)) * (cb2 >= 0).unsqueeze(-1).to(z_bond.dtype)
        z_cut = z1 + z2

        y_exp = y_glob.unsqueeze(1).expand(-1, n_f, -1)
        f_in = torch.cat([
            h_in_mean, h_in_max, h_out_mean, z_cut, y_exp,
            self.nl_emb(graph_batch["nl_type"].clamp(0, 7)),
            self.meta_proj(graph_batch["frag_meta"]),
        ], dim=-1)
        h_frag = self.frag_proj(f_in) * fv.unsqueeze(-1).to(h_atom.dtype)
        return h_frag, y_glob

    def _compute_mass_alignment_features(
        self,
        peak_mz_f64: torch.Tensor,
        peak_log_int: torch.Tensor,
        peak_is_prec: torch.Tensor,
        frag_mass_f64: torch.Tensor,
        channel_valid: torch.Tensor,
        c0_mass_f64: torch.Tensor,
        c1_mass_f64: torch.Tensor,
        prec_mz_f64: torch.Tensor,
        frag_meta: torch.Tensor,
        peak_valid: torch.Tensor,
        frag_valid: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Exact float64 sub-mDa mass alignment between every observed peak p and candidate subgraph f."""
        with torch.amp.autocast("cuda", enabled=False):
            bsz, n_p = peak_mz_f64.shape
            n_f = frag_mass_f64.shape[1]
            shifts_f64 = torch.tensor(C2MS_H_SHIFTS, dtype=torch.float64, device=peak_mz_f64.device).view(1, 1, 1, N_H_SHIFTS) * _H_MASS
            carriers_f64 = torch.stack([c0_mass_f64, c1_mass_f64], dim=-1).view(bsz, 1, MAX_CARRIERS, 1)
            # Theoretical ion masses [B, F, 2, 7]
            theo_mz = frag_mass_f64.unsqueeze(-1).unsqueeze(-1) + carriers_f64 + shifts_f64
            theo_flat = theo_mz.view(bsz, n_f, MAX_CARRIERS * N_H_SHIFTS)        # [B, F, 14]
            cval_flat = channel_valid.view(bsz, n_f, MAX_CARRIERS * N_H_SHIFTS)  # [B, F, 14]

            # Mask invalid (carrier, H-shift) channels with huge mass offset so min selects strictly physically feasible ions!
            theo_masked = torch.where(cval_flat, theo_flat, torch.full_like(theo_flat, 1e6))

            # Signed difference to closest feasible channel: [B, P, F, 14] -> reduce over 14 channels in chunks if large
            signed_min = torch.empty((bsz, n_p, n_f), dtype=torch.float32, device=peak_mz_f64.device)
            abs_min = torch.empty((bsz, n_p, n_f), dtype=torch.float32, device=peak_mz_f64.device)
            zero_shift_hit = torch.empty((bsz, n_p, n_f), dtype=torch.float32, device=peak_mz_f64.device)

            for p0 in range(0, n_p, 32):
                pm = peak_mz_f64[:, p0:p0 + 32].unsqueeze(2).unsqueeze(3)  # [B, Pc, 1, 1]
                diff = pm - theo_masked.unsqueeze(1)                       # [B, Pc, F, 14]
                adiff = diff.abs()
                min_vals, min_idx = adiff.min(dim=-1)                      # [B, Pc, F]
                s_vals = torch.gather(diff, -1, min_idx.unsqueeze(-1)).squeeze(-1)
                # Direct H-shift=0 (idx 3 for carrier 0, idx 10 for carrier 1) match indicator
                d0 = torch.minimum(adiff[..., 3], adiff[..., 10])
                abs_min[:, p0:p0 + 32, :] = min_vals.float()
                signed_min[:, p0:p0 + 32, :] = s_vals.clamp(-50.0, 50.0).float()
                zero_shift_hit[:, p0:p0 + 32, :] = torch.exp(-0.5 * (d0.float() / 0.006) ** 2)

            # Gaussian sub-mDa resonance kernels at 3 mDa, 8 mDa, 22 mDa, and 60 mDa
            g_3m = torch.exp(-0.5 * (abs_min / 0.0035) ** 2)
            g_8m = torch.exp(-0.5 * (abs_min / 0.0085) ** 2)
            g_22m = torch.exp(-0.5 * (abs_min / 0.0220) ** 2)
            g_60m = torch.exp(-0.5 * (abs_min / 0.0600) ** 2)

            # Complementary neutral-loss match: |(prec_mz - peak_mz) - frag_mass_neutral|
            obs_nl = (prec_mz_f64.unsqueeze(1) - peak_mz_f64).clamp(min=0.0).unsqueeze(2)  # [B, P, 1]
            nl_diff = (obs_nl - frag_mass_f64.unsqueeze(1)).abs().float()
            g_nl_10m = torch.exp(-0.5 * (nl_diff / 0.010) ** 2)

            p_int = torch.exp(peak_log_int.float()).clamp(0.0, 1.0).unsqueeze(2).expand(-1, -1, n_f)
            is_pr = peak_is_prec.float().unsqueeze(2).expand(-1, -1, n_f)
            is_k0 = frag_meta[:, :, 0].float().unsqueeze(1).expand(-1, n_p, -1)
            is_k1 = frag_meta[:, :, 1].float().unsqueeze(1).expand(-1, n_p, -1)
            is_k2 = frag_meta[:, :, 2].float().unsqueeze(1).expand(-1, n_p, -1)
            is_rc = frag_meta[:, :, 3].float().unsqueeze(1).expand(-1, n_p, -1)

            pair_mask = (peak_valid.unsqueeze(2) & frag_valid.unsqueeze(1)).float()
            align = torch.stack([
                g_3m,
                g_8m,
                g_22m,
                g_60m,
                zero_shift_hit,
                g_nl_10m,
                torch.tanh(signed_min / 0.010),
                (signed_min / 50.0),
                (abs_min.clamp(max=50.0) / 50.0),
                g_8m * p_int,
                g_nl_10m * p_int,
                is_pr * is_k0,
                g_8m * is_k1,
                g_8m * is_k2,
                g_8m * is_rc,
                pair_mask,
            ], dim=-1) * pair_mask.unsqueeze(-1)

            # Global scalar physics summary features [B, 4]:
            # (1) intensity-weighted non-precursor peak explanation rate at 8 mDa
            diag_p = (peak_valid & (~peak_is_prec)).float() * torch.exp(peak_log_int.float()).clamp(0.0, 1.0)
            diag_f_best = (g_8m * (1.0 - is_k0) * frag_valid.unsqueeze(1).float()).max(dim=2).values  # [B, P]
            explained_int = (diag_p * diag_f_best).sum(dim=1) / diag_p.sum(dim=1).clamp(min=1e-4)
            explained_3m = (diag_p * (g_3m * (1.0 - is_k0) * frag_valid.unsqueeze(1).float()).max(dim=2).values).sum(dim=1) / diag_p.sum(dim=1).clamp(min=1e-4)
            nl_explained = (diag_p * (g_nl_10m * (1.0 - is_k0) * frag_valid.unsqueeze(1).float()).max(dim=2).values).sum(dim=1) / diag_p.sum(dim=1).clamp(min=1e-4)
            # Fraction of candidate k=1 bridge subgraphs matched by an observed peak
            k1_mask = frag_valid.float() * frag_meta[:, :, 1].float()
            k1_hit = (g_8m * (~peak_is_prec).float().unsqueeze(2)).max(dim=1).values
            k1_prec = (k1_mask * k1_hit).sum(dim=1) / k1_mask.sum(dim=1).clamp(min=1.0)
            phys_summary = torch.stack([explained_int, explained_3m, nl_explained, k1_prec], dim=-1)

        return align.to(out_dtype), phys_summary.to(out_dtype)

    def score_paired(
        self,
        h_peak_init: torch.Tensor,
        spec_exp: Dict[str, torch.Tensor],
        graph_batch: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Scores B aligned (spectrum_bag, candidate_graph) pairs -> raw compatibility logit [B]."""
        h_frag, y_glob = self.encode_candidate_graphs(graph_batch)
        p_valid = spec_exp["peak_valid"]
        f_valid = graph_batch["frag_valid"]
        h_peak = h_peak_init

        align_feat, phys_sum = self._compute_mass_alignment_features(
            spec_exp["peak_mz_f64"],
            spec_exp["peak_log_int"],
            spec_exp["peak_is_prec"],
            graph_batch["frag_mass_f64"],
            graph_batch["channel_valid"],
            graph_batch["c0_mass_f64"],
            graph_batch["c1_mass_f64"],
            spec_exp["bag_prec_mz_f64"],
            graph_batch["frag_meta"],
            p_valid,
            f_valid,
            out_dtype=h_peak.dtype,
        )

        for clayer in self.cross_layers:
            h_peak, h_frag = clayer(h_peak, h_frag, align_feat, p_valid, f_valid)

        # Attentive pooling strictly masked to valid tokens (zero batch-padding leakage & 100% permutation invariant!)
        pg = self.peak_gate(h_peak).squeeze(-1).masked_fill(~p_valid, -1e4)
        pw = torch.softmax(pg.float(), dim=-1).to(h_peak.dtype) * p_valid.to(h_peak.dtype)
        p_pool = torch.einsum("bp,bpd->bd", pw, h_peak)
        pr_mask = (spec_exp["peak_is_prec"] & p_valid).to(h_peak.dtype).unsqueeze(-1)
        p_prec = (h_peak * pr_mask).sum(dim=1) / pr_mask.sum(dim=1).clamp(min=1.0)

        fg = self.frag_gate(h_frag).squeeze(-1).masked_fill(~f_valid, -1e4)
        fw = torch.softmax(fg.float(), dim=-1).to(h_frag.dtype) * f_valid.to(h_frag.dtype)
        f_pool = torch.einsum("bf,bfd->bd", fw, h_frag)

        readout_in = torch.cat([p_prec, p_pool, f_pool, p_pool * f_pool, phys_sum], dim=-1)
        return self.score_head(readout_in).squeeze(-1).float()

    def forward_groups(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Encodes G unique multi-CE molecule bags ONCE, expands across K+1 isomers, and returns [G, K+1] scores."""
        gsz = int(batch["group_size"].item())
        h_peak_u, _ = self.encode_spectrum_bags(batch)  # [G, P, D]
        # Repeat each molecule bag's encoded peak states gsz times along batch dim
        h_peak_exp = h_peak_u.repeat_interleave(gsz, dim=0)
        spec_exp = {
            k: batch[k].repeat_interleave(gsz, dim=0)
            for k in ("peak_mz_f64", "peak_log_int", "peak_is_prec", "peak_valid", "bag_prec_mz_f64")
        }
        scores = self.score_paired(h_peak_exp, spec_exp, batch)
        return scores.view(-1, gsz)


# ==============================================================================
# 5. Collation, Pool Scoring & Leak-Free Multi-CE Colab Training Pipeline
# ==============================================================================
def collate_sgr_groups(
    items: Sequence[Tuple[Dict[str, Any], List[Dict[str, Any]], List[bool]]]
) -> Dict[str, torch.Tensor]:
    """Collates G items of `(bag_dict, [g_pos, g_neg_1..g_neg_K], neg_valid_mask)`."""
    n_g = len(items)
    gsz = len(items[0][1])
    bsz = n_g * gsz

    max_p = max(len(it[0]["mz_f64"]) for it in items)
    peak_mz_f64 = np.zeros((n_g, max_p), dtype=np.float64)
    peak_log_int = np.full((n_g, max_p), -9.21, dtype=np.float32)
    peak_spec_id = np.zeros((n_g, max_p), dtype=np.int16)
    peak_is_prec = np.zeros((n_g, max_p), dtype=np.bool_)
    peak_feat = np.zeros((n_g, max_p, PEAK_FEAT_DIM), dtype=np.float32)
    peak_valid = np.zeros((n_g, max_p), dtype=np.bool_)
    bag_prec_mz_f64 = np.zeros(n_g, dtype=np.float64)

    flat_graphs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
    neg_masks = np.asarray([it[2] for it in items], dtype=np.bool_)

    for gi, (bag, glist, _nm) in enumerate(items):
        npk = len(bag["mz_f64"])
        peak_mz_f64[gi, :npk] = bag["mz_f64"]
        peak_log_int[gi, :npk] = bag["log_int"]
        peak_spec_id[gi, :npk] = bag["spec_id"]
        peak_is_prec[gi, :npk] = bag["is_prec"]
        peak_feat[gi, :npk] = bag["feat"]
        peak_valid[gi, :npk] = True
        bag_prec_mz_f64[gi] = bag["prec_mz"]
        for g in glist:
            flat_graphs.append((g, bag))

    max_a = max(int(g["n_atoms"]) for g, _ in flat_graphs)
    max_b = max(max(int(g["n_bonds"]), 1) for g, _ in flat_graphs)
    max_f = max(int(g["n_frags"]) for g, _ in flat_graphs)

    atom_feat = np.zeros((bsz, max_a, ATOM_FEAT_DIM), dtype=np.float32)
    bond_feat = np.zeros((bsz, max_b, BOND_FEAT_DIM), dtype=np.float32)
    atom_valid = np.zeros((bsz, max_a), dtype=np.bool_)
    bond_valid = np.zeros((bsz, max_b), dtype=np.bool_)
    frag_valid = np.zeros((bsz, max_f), dtype=np.bool_)
    atom_dist = np.full((bsz, max_a, max_a), 9, dtype=np.int64)
    bond_motif = np.full((bsz, max_b, max_b), 5, dtype=np.int64)
    ea = np.zeros((bsz, max_b), dtype=np.int64)
    eb = np.zeros((bsz, max_b), dtype=np.int64)
    inc_mask = np.zeros((bsz, max_a, max_b), dtype=np.bool_)
    frag_atom_mask = np.zeros((bsz, max_f, max_a), dtype=np.bool_)
    cut_b1 = np.full((bsz, max_f), -1, dtype=np.int64)
    cut_b2 = np.full((bsz, max_f), -1, dtype=np.int64)
    nl_type = np.zeros((bsz, max_f), dtype=np.int64)
    frag_meta = np.zeros((bsz, max_f, FRAG_META_DIM), dtype=np.float32)
    frag_mass_f64 = np.zeros((bsz, max_f), dtype=np.float64)
    channel_valid = np.zeros((bsz, max_f, MAX_CARRIERS, N_H_SHIFTS), dtype=np.bool_)

    adduct_id = np.zeros(bsz, dtype=np.int64)
    ion_mode = np.zeros(bsz, dtype=np.float32)
    ce_ev = np.zeros(bsz, dtype=np.float32)
    prec_mz = np.zeros(bsz, dtype=np.float32)
    total_mass = np.zeros(bsz, dtype=np.float32)
    c0_mass_f64 = np.zeros(bsz, dtype=np.float64)
    c1_mass_f64 = np.zeros(bsz, dtype=np.float64)
    c1_valid = np.zeros(bsz, dtype=np.bool_)

    shifts_i16 = C2MS_H_SHIFTS[None, :]
    shifts_mass = C2MS_H_SHIFTS.astype(np.float64)[None, :] * _H_MASS

    for i, (g, bag) in enumerate(flat_graphs):
        na, nb, nf = int(g["n_atoms"]), int(g["n_bonds"]), int(g["n_frags"])
        atom_feat[i, :na] = g["atom_feat"]
        atom_valid[i, :na] = True
        atom_dist[i, :na, :na] = g["atom_dist"]
        if nb > 0:
            bond_feat[i, :nb] = g["bond_feat"][:nb]
            bond_valid[i, :nb] = True
            bond_motif[i, :nb, :nb] = g["bond_motif"][:nb, :nb]
            ea_i = g["ea"][:nb].astype(np.int64)
            eb_i = g["eb"][:nb].astype(np.int64)
            ea[i, :nb] = ea_i
            eb[i, :nb] = eb_i
            b_idx = np.arange(nb)
            inc_mask[i, ea_i, b_idx] = True
            inc_mask[i, eb_i, b_idx] = True

        frag_atom_mask[i, :nf, :na] = np.unpackbits(g["packed_masks"], axis=1)[:, :na].astype(np.bool_)
        frag_valid[i, :nf] = True
        cut_b1[i, :nf] = g["cut_b1"]
        cut_b2[i, :nf] = g["cut_b2"]
        nl_type[i, :nf] = g["nl_type"]
        frag_meta[i, :nf] = g["frag_meta"]
        f_mass = g["frag_mass"]
        f_hs = g["frag_hs"][:, None]
        frag_mass_f64[i, :nf] = f_mass

        aid, (cm0, cm1), (hd0, hd1), (cv0, cv1) = get_c2ms_adduct_info(bag["adduct"], bag["ion_mode"])
        adduct_id[i] = aid
        ion_mode[i] = bag["ion_mode"]
        ce_ev[i] = bag["mean_ce"]
        prec_mz[i] = bag["prec_mz"]
        total_mass[i] = float(g["total_mass"])
        c0_mass_f64[i] = cm0
        c1_mass_f64[i] = cm1
        c1_valid[i] = cv1

        if cv0:
            channel_valid[i, :nf, 0, :] = ((f_hs + hd0 + shifts_i16) >= 0) & ((f_mass[:, None] + cm0 + shifts_mass) >= 25.0)
        if cv1:
            channel_valid[i, :nf, 1, :] = ((f_hs + hd1 + shifts_i16) >= 0) & ((f_mass[:, None] + cm1 + shifts_mass) >= 25.0)

    return {
        "group_size": torch.tensor(gsz, dtype=torch.long),
        "neg_valid_mask": torch.from_numpy(neg_masks),
        "peak_mz_f64": torch.from_numpy(peak_mz_f64),
        "peak_log_int": torch.from_numpy(peak_log_int),
        "peak_spec_id": torch.from_numpy(peak_spec_id),
        "peak_is_prec": torch.from_numpy(peak_is_prec),
        "peak_feat": torch.from_numpy(peak_feat),
        "peak_valid": torch.from_numpy(peak_valid),
        "bag_prec_mz_f64": torch.from_numpy(bag_prec_mz_f64),
        "atom_feat": torch.from_numpy(atom_feat),
        "bond_feat": torch.from_numpy(bond_feat),
        "atom_valid": torch.from_numpy(atom_valid),
        "bond_valid": torch.from_numpy(bond_valid),
        "frag_valid": torch.from_numpy(frag_valid),
        "atom_dist": torch.from_numpy(atom_dist),
        "bond_motif": torch.from_numpy(bond_motif),
        "ea": torch.from_numpy(ea),
        "eb": torch.from_numpy(eb),
        "inc_mask": torch.from_numpy(inc_mask),
        "frag_atom_mask": torch.from_numpy(frag_atom_mask),
        "cut_b1": torch.from_numpy(cut_b1),
        "cut_b2": torch.from_numpy(cut_b2),
        "nl_type": torch.from_numpy(nl_type),
        "frag_meta": torch.from_numpy(frag_meta),
        "frag_mass_f64": torch.from_numpy(frag_mass_f64),
        "channel_valid": torch.from_numpy(channel_valid),
        "adduct_id": torch.from_numpy(adduct_id),
        "ion_mode": torch.from_numpy(ion_mode),
        "ce_ev": torch.from_numpy(ce_ev),
        "prec_mz": torch.from_numpy(prec_mz),
        "total_mass": torch.from_numpy(total_mass),
        "c0_mass_f64": torch.from_numpy(c0_mass_f64),
        "c1_mass_f64": torch.from_numpy(c1_mass_f64),
        "c1_valid": torch.from_numpy(c1_valid),
    }


@torch.no_grad()
def score_pools_with_spec_graph_reranker(
    sgr_net: SpecGraphCrossReranker,
    pools: Dict[Any, Dict[str, dict]],
    spec_by_mol: Dict[Any, List[dict]],
    device: torch.device,
    batch_cands: int = 64,
    graph_cache: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
    neutral_by_mol: Optional[Dict[Any, float]] = None,
    on_mass_tol_da: float = 0.05,
    top_fallback: int = 32,
) -> Dict[str, Optional[Dict[str, Any]]]:
    """Scores candidate pools with `SpecGraphCrossReranker` without mutating any existing pool keys!

    Populates orthogonal `sgr_*` keys on each candidate dict `e`:
      - sgr_raw:      raw cross-modal compatibility logit
      - sgr_prob:     sigmoid(sgr_raw) in (0, 1)
      - sgr_iso_gap:  gap vs best direct same-formula rival in pool
      - sgr_iso_z:    within-formula z-score (clipped [-2.5, 2.5])
      - sgr_score:    uncertainty-gated cross-modal isomer score
    """
    sgr_net.eval()
    cfg = sgr_net.cfg
    if graph_cache is None:
        graph_cache = {}

    keep_by_mol: Dict[Any, List[str]] = {}
    unique_smis = set()
    for mk, pool in pools.items():
        nm = neutral_by_mol.get(mk) if neutral_by_mol is not None else None
        have_m = nm is not None and np.isfinite(nm) and float(nm) > 0.0
        if have_m and on_mass_tol_da > 0.0:
            nm_f = float(nm)
            direct_v = sorted(
                [(ik, e) for ik, e in pool.items() if not e.get("is_repaired", False) and float(e.get("votes", 0.0)) > 0.0],
                key=lambda kv: -float(kv[1].get("votes", 0.0)),
            )
            keep_set = {ik for ik, _ in direct_v[: max(int(top_fallback), 0)]}
            for ik, e in pool.items():
                if abs(float(e.get("mass", 0.0)) - nm_f) <= on_mass_tol_da:
                    keep_set.add(ik)
        else:
            keep_set = set(pool.keys())
        keep_by_mol[mk] = sorted(keep_set)
        for ik in keep_set:
            s = pool[ik].get("smiles")
            if s and s not in graph_cache:
                unique_smis.add(s)

    for s in unique_smis:
        graph_cache[s] = extract_c2ms_graph(
            s, max_atoms=cfg.max_atoms, max_bonds=cfg.max_bonds, max_frags=cfg.max_frags
        )

    use_amp = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    amp_dtype = torch.bfloat16 if use_amp else torch.float32

    for mk, pool in pools.items():
        for e in pool.values():
            for kz in ("sgr_raw", "sgr_prob", "sgr_iso_gap", "sgr_iso_z", "sgr_score", "sgr_pool_z", "sgr_ref_gap"):
                e[kz] = 0.0

        sp_list = spec_by_mol.get(mk, [])
        if not sp_list:
            continue

        valid_iks = []
        valid_graphs = []
        for ik in keep_by_mol[mk]:
            e = pool[ik]
            g = graph_cache.get(e.get("smiles", ""))
            if g is not None:
                if not e.get("c2ms_formula"):
                    e["c2ms_formula"] = g["formula"]
                valid_iks.append(ik)
                valid_graphs.append(g)
        if not valid_graphs:
            continue

        if getattr(cfg, "homog_adduct_bags", False) and len(sp_list) > 1:
            by_add: Dict[Tuple[str, int], List[dict]] = {}
            for s_d in sp_list:
                im_k = 1 if float(s_d.get("ion_mode", s_d["feat"][0] if "feat" in s_d else 1.0)) > 0.0 else -1
                by_add.setdefault((str(s_d.get("adduct", "[M+H]+")), im_k), []).append(s_d)
            sub_bags = [
                (float(len(sub_sl)), extract_multice_molecule_bag(sub_sl, max_bag_peaks=cfg.max_bag_peaks, max_spectra=cfg.max_spectra_per_mol))
                for sub_sl in by_add.values()
            ]
        else:
            sub_bags = [
                (1.0, extract_multice_molecule_bag(sp_list, max_bag_peaks=cfg.max_bag_peaks, max_spectra=cfg.max_spectra_per_mol))
            ]

        acc_scores = np.zeros(len(valid_graphs), dtype=np.float64)
        w_bag_tot = 0.0
        for w_sub, bag in sub_bags:
            # Encode each homogeneous multi-CE spectrum bag ONCE, then score all candidate isomers in chunks!
            dummy_item = [(bag, [valid_graphs[0]], [])]
            bag_batch = collate_sgr_groups(dummy_item)
            bag_gpu = {
                k: bag_batch[k].to(device)
                for k in ("peak_mz_f64", "peak_log_int", "peak_spec_id", "peak_is_prec", "peak_feat", "peak_valid", "bag_prec_mz_f64")
            }
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                h_peak_1, _ = sgr_net.encode_spectrum_bags(bag_gpu)  # [1, P, D]

            sub_raw: List[float] = []
            for st in range(0, len(valid_graphs), batch_cands):
                chunk_g = valid_graphs[st:st + batch_cands]
                nc = len(chunk_g)
                gb = collate_sgr_groups([(bag, chunk_g, [True] * max(nc - 1, 0))])
                gb_gpu = {k: v.to(device) for k, v in gb.items() if k not in ("neg_valid_mask", "group_size")}
                h_p_exp = h_peak_1.expand(nc, -1, -1)
                sp_exp = {
                    k: bag_gpu[k].expand(nc, *([-1] * (bag_gpu[k].dim() - 1)))
                    for k in ("peak_mz_f64", "peak_log_int", "peak_is_prec", "peak_valid", "bag_prec_mz_f64")
                }
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    sc_c = sgr_net.score_paired(h_p_exp, sp_exp, gb_gpu)
                sub_raw.extend(sc_c.cpu().tolist())
            acc_scores += w_sub * np.asarray(sub_raw, dtype=np.float64)
            w_bag_tot += w_sub

        raw_scores = (acc_scores / max(w_bag_tot, 1e-6)).tolist()

        direct_by_form: Dict[str, List[dict]] = {}
        all_by_form: Dict[str, List[dict]] = {}
        for ik, r_val in zip(valid_iks, raw_scores):
            e = pool[ik]
            e["sgr_raw"] = float(r_val)
            e["sgr_prob"] = float(1.0 / (1.0 + math.exp(-max(min(r_val, 20.0), -20.0))))
            fs = e.get("c2ms_formula", "")
            if fs:
                all_by_form.setdefault(fs, []).append(e)
                if not e.get("is_repaired", False) and float(e.get("votes", 0.0)) > 0.0:
                    direct_by_form.setdefault(fs, []).append(e)

        for fs, grp_all in all_by_form.items():
            ref_grp = direct_by_form.get(fs) or grp_all
            # 1) Shift-invariant raw listwise logit pool-std z-score & direct-anchor gap (Out-of-Loop Auditor features!)
            all_sg = np.array([float(x["sgr_raw"]) for x in grp_all], dtype=np.float64)
            ref_sg = np.array([float(x["sgr_raw"]) for x in ref_grp], dtype=np.float64)
            amu_sg = float(all_sg.mean()) if len(all_sg) > 0 else 0.0
            asd_sg = max(float(all_sg.std()), 2.25) if len(grp_all) >= 3 else 3.00
            rmax_sg = float(ref_sg.max()) if len(ref_sg) > 0 else 0.0

            # 2) Legacy bounded probability [0, 1] gap & z-score
            ref_sc = np.array([float(x["sgr_prob"]) for x in ref_grp], dtype=np.float64)
            ref_max = float(ref_sc.max()) if len(ref_sc) > 0 else 0.0
            ref_mu = float(ref_sc.mean()) if len(ref_sc) > 0 else 0.0
            ref_sd = max(float(ref_sc.std()), 0.035) if len(ref_sc) >= 2 else 0.050
            for x in grp_all:
                rx = float(x["sgr_raw"])
                x["sgr_pool_z"] = 0.0 if len(grp_all) <= 1 else float(np.clip((rx - amu_sg) / asd_sg, -2.5, 2.5))
                if not x.get("is_repaired", False) and len(ref_grp) == 1:
                    x["sgr_ref_gap"] = 0.0
                else:
                    x["sgr_ref_gap"] = float(np.clip((rx - rmax_sg) / (2.5 * asd_sg), -0.60, 0.60))

                px = float(x["sgr_prob"])
                if not x.get("is_repaired", False) and len(ref_grp) == 1:
                    x["sgr_iso_gap"] = 0.0
                    x["sgr_iso_z"] = 0.0
                else:
                    x["sgr_iso_gap"] = float(px - ref_max)
                    x["sgr_iso_z"] = float(np.clip((px - ref_mu) / ref_sd, -2.5, 2.5))
                ug = float(x.get("unc_gate", 1.0))
                x["sgr_score"] = ug * (0.50 * float(x["sgr_iso_gap"]) + 0.50 * float(x["sgr_iso_z"]))

    return graph_cache


def _fast_1hop_decoys_worker(args: Tuple[Any, ...]) -> Tuple[str, Optional[Dict[str, Any]], List[str]]:
    """Fast 1-hop regioisomer + 10-op decoy extractor (~20 ms/mol -> 45k molecules in ~75s on 12 cores!)."""
    smi, max_a, max_b, max_f, make_decs = args[:5]
    max_decs = int(args[5]) if len(args) >= 6 else 7
    g = extract_c2ms_graph(smi, max_atoms=max_a, max_bonds=max_b, max_frags=max_f)
    if g is None or not make_decs or max_decs <= 0:
        return smi, g, []
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return smi, g, []
        ik0 = MolToInchiKey(mol)[:14]
        formula = g["formula"]
    except Exception:
        return smi, g, []

    seen_iks = {ik0}
    out: List[str] = []
    for ds in synthesize_isomer_decoys(smi, max_out=min(5, max_decs)):
        dm = Chem.MolFromSmiles(ds)
        if dm is not None:
            dik = MolToInchiKey(dm)[:14]
            if dik not in seen_iks and rdMolDescriptors.CalcMolFormula(dm) == formula:
                seen_iks.add(dik)
                out.append(Chem.MolToSmiles(dm, canonical=True))
            if len(out) >= max_decs:
                return smi, g, out
    if len(out) < max_decs:
        rng = random.Random(hash(smi) & 0x7FFFFFFF)
        for m_smi, m_ik, _sa, _mm in generate_foam_mutations(mol, formula, max_per_parent=max_decs + 2, rng=rng, seen_iks=seen_iks):
            if m_smi not in out:
                out.append(m_smi)
            if len(out) >= max_decs:
                break
    return smi, g, out


class MultiCEMoleculeIsomerDataset(Dataset):
    """Groups multiple spectra of each training molecule into Multi-CE bags paired with K hard isomer decoys."""

    def __init__(
        self,
        mol_entries: List[Tuple[str, List[int]]],
        decoys_by_smi: Dict[str, List[str]],
        graph_dict: Dict[str, Dict[str, Any]],
        splits: Dict[str, Any],
        cfg: SGRConfig,
        n_decoys: int = 7,
    ):
        self.entries = mol_entries
        self.decoys = decoys_by_smi
        self.graphs = graph_dict
        self.features = splits["features"]
        self.offsets = splits["offsets"]
        self.lengths = splits["lengths"]
        self.mzs = splits["mzs"]
        self.ints = splits["ints"]
        self.adducts = splits["adduct_arr"]
        self.ces = splits["ce_resolved"]
        self.cfg = cfg
        self.n_decoys = n_decoys

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> Tuple[Dict[str, Any], List[Dict[str, Any]], List[bool]]:
        smi, rows = self.entries[idx]
        if len(rows) > self.cfg.max_spectra_per_mol:
            use_rows = random.sample(rows, self.cfg.max_spectra_per_mol)
        else:
            use_rows = list(rows)
        # 25% single-spectrum dropout augmentation when M >= 2 so single-spectrum test molecules are calibrated too!
        if len(use_rows) >= 2 and random.random() < 0.25:
            use_rows = [random.choice(use_rows)]

        sp_list = []
        for r in use_rows:
            off, ln = int(self.offsets[r]), int(self.lengths[r])
            feat = self.features[r]
            sp_list.append({
                "mz": self.mzs[off:off + ln],
                "it": self.ints[off:off + ln],
                "adduct": str(self.adducts[r]),
                "ion_mode": 1.0 if float(feat[0]) > 0.5 else -1.0,
                "prec": float(feat[1]),
                "ce_resolved": float(self.ces[r]),
            })
        bag = extract_multice_molecule_bag(
            sp_list, max_bag_peaks=self.cfg.max_bag_peaks, max_spectra=self.cfg.max_spectra_per_mol
        )

        pool = self.decoys[smi]
        if len(pool) >= self.n_decoys:
            chosen = random.sample(pool, self.n_decoys)
            vmask = [True] * self.n_decoys
        else:
            chosen = list(pool)
            vmask = [True] * len(chosen)
            while len(chosen) < self.n_decoys:
                chosen.append(pool[0])
                vmask.append(False)

        glist = [self.graphs[smi]] + [self.graphs[ds] for ds in chosen]
        return bag, glist, vmask


def train_sgr_pipeline(
    data_dir: Path,
    out_dir: Path,
    steps: int = 3000,
    batch_groups: int = 20,
    grad_accum: int = 2,
    n_decoys: int = 7,
    max_train_mols: int = 48000,
    lr: float = 2.5e-4,
    seed: int = 42,
    homog_adduct_bags: bool = False,
    init_sgr: Optional[Path] = None,
    synth_decoys_per_mol: int = 7,
) -> Path:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    log(f"[SGR-exp23] device={device} ({torch.cuda.get_device_name(0) if use_amp else 'cpu'}) | amp={amp_dtype} | homog_adduct_bags={homog_adduct_bags}")

    cfg = SGRConfig(homog_adduct_bags=bool(homog_adduct_bags))
    splits = build_leak_free_c2ms_splits(data_dir, out_dir, seed=seed)
    smiles_arr = splits["smiles_arr"]
    key_arr = splits["key_arr"]
    adduct_arr = splits["adduct_arr"]

    rng = random.Random(seed)
    if homog_adduct_bags:
        # Group strictly by homogeneous (smiles, adduct) so every Multi-CE bag shares identical precursor ion & carrier masses!
        bags_by_smi: Dict[str, List[List[int]]] = {}
        tmp_sa: Dict[Tuple[str, str], List[int]] = {}
        for r in splits["train_idx"]:
            tmp_sa.setdefault((str(smiles_arr[r]), str(adduct_arr[r])), []).append(int(r))
        for (s, _ad), rs in tmp_sa.items():
            bags_by_smi.setdefault(s, []).append(rs)

        val_sa: Dict[Tuple[str, str], List[int]] = {}
        for r in splits["val_idx"]:
            val_sa.setdefault((str(smiles_arr[r]), str(adduct_arr[r])), []).append(int(r))
        val_rows_list: List[Tuple[str, List[int]]] = list(
            ((vs, vrs) for (vs, _vad), vrs in val_sa.items())
        )
        val_unique_smis = {vs for vs, _ in val_rows_list}

        multi_ce_smis = [s for s, bl in bags_by_smi.items() if any(len(b) >= 2 for b in bl)]
        single_ce_smis = [s for s, bl in bags_by_smi.items() if all(len(b) == 1 for b in bl)]
        rng.shuffle(multi_ce_smis)
        rng.shuffle(single_ce_smis)
        # Stratified 65% homogeneous Multi-CE molecules + 35% Single-CE molecules (covering enveda-180 + natural products!)
        n_multi_keep = min(len(multi_ce_smis), int(round(0.65 * max_train_mols)))
        n_single_keep = min(len(single_ce_smis), max(0, max_train_mols - n_multi_keep))
        if n_multi_keep + n_single_keep < max_train_mols:
            n_multi_keep = min(len(multi_ce_smis), max_train_mols - n_single_keep)
        chosen_train_smis = multi_ce_smis[:n_multi_keep] + single_ce_smis[:n_single_keep]
        rng.shuffle(chosen_train_smis)
        log(f"[SGR-exp23] stratified homogeneous-adduct molecules: multi_ce={n_multi_keep:,} + single_ce={n_single_keep:,} = {len(chosen_train_smis):,}")
    else:
        rows_by_smi: Dict[str, List[int]] = {}
        for r in splits["train_idx"]:
            rows_by_smi.setdefault(str(smiles_arr[r]), []).append(int(r))
        val_rows_by_smi: Dict[str, List[int]] = {}
        for r in splits["val_idx"]:
            val_rows_by_smi.setdefault(str(smiles_arr[r]), []).append(int(r))
        val_rows_list = list(val_rows_by_smi.items())
        val_unique_smis = set(val_rows_by_smi.keys())

        multi_ce_smis = [s for s, rs in rows_by_smi.items() if len(rs) >= 2]
        single_ce_smis = [s for s, rs in rows_by_smi.items() if len(rs) == 1]
        rng.shuffle(multi_ce_smis)
        rng.shuffle(single_ce_smis)
        chosen_train_smis = (multi_ce_smis + single_ce_smis)[:max_train_mols]

    active_train_set = set(chosen_train_smis)
    target_smis = sorted(active_train_set | val_unique_smis)

    log(f"[SGR-exp23] extracting graphs & fast 1-hop 10-op decoys (max={synth_decoys_per_mol}/mol) for {len(target_smis):,} molecules (LIB_WEIGHT=0.0) ...")
    t_g = time.time()
    n_workers = max(1, min(12, os.cpu_count() or 4))
    w_args = [
        (s, cfg.max_atoms, cfg.max_bonds, cfg.max_frags, True, (n_decoys if s in val_unique_smis else synth_decoys_per_mol))
        for s in target_smis
    ]
    graph_dict: Dict[str, Dict[str, Any]] = {}
    synth_decoys: Dict[str, List[str]] = {}
    extra_smis = set()

    with Pool(n_workers) as pool:
        for smi, g, decs in pool.imap_unordered(_fast_1hop_decoys_worker, w_args, chunksize=250):
            if g is not None:
                graph_dict[smi] = g
                if decs:
                    synth_decoys[smi] = decs
                    for ds in decs:
                        if ds not in graph_dict:
                            extra_smis.add(ds)

    extra_list = [s for s in sorted(extra_smis) if s not in graph_dict]
    if extra_list:
        e_args = [(s, cfg.max_atoms, cfg.max_bonds, cfg.max_frags, False, 0) for s in extra_list]
        with Pool(n_workers) as pool:
            for smi, g, _ in pool.imap_unordered(_fast_1hop_decoys_worker, e_args, chunksize=300):
                if g is not None:
                    graph_dict[smi] = g
    log(f"[SGR-exp23] precomputed {len(graph_dict):,} graphs in {time.time() - t_g:.1f}s")

    # Supplement with same-formula distinct-InChIKey14 training molecules strictly inside train_idx
    form_to_train: Dict[str, List[Tuple[str, str]]] = {}
    smi_to_ik: Dict[str, str] = {}
    for r in splits["train_idx"]:
        s = str(smiles_arr[r])
        if s in graph_dict and s not in smi_to_ik:
            ik = str(key_arr[r])
            smi_to_ik[s] = ik
            form_to_train.setdefault(graph_dict[s]["formula"], []).append((s, ik))

    decoys_by_smi: Dict[str, List[str]] = {}
    for s in active_train_set:
        if s not in graph_dict:
            continue
        ik_t = smi_to_ik.get(s, "")
        fs = graph_dict[s]["formula"]
        cands = [ds for ds in synth_decoys.get(s, ()) if ds in graph_dict and ds != s]
        for ts, tik in form_to_train.get(fs, ())[:12]:
            if ts != s and tik != ik_t and ts not in cands:
                cands.append(ts)
            if len(cands) >= n_decoys + 2:
                break
        if len(cands) >= 2:
            decoys_by_smi[s] = cands

    # Build training bag entries (oversampling homogeneous multi-CE bags 2x)
    train_entries: List[Tuple[str, List[int]]] = []
    if homog_adduct_bags:
        for s in chosen_train_smis:
            if s in decoys_by_smi:
                for rs in bags_by_smi.get(s, ()):
                    train_entries.append((s, rs))
                    if len(rs) >= 2:
                        train_entries.append((s, rs))
    else:
        for s in chosen_train_smis:
            if s in decoys_by_smi:
                rs = rows_by_smi[s]
                train_entries.append((s, rs))
                if len(rs) >= 2:
                    train_entries.append((s, rs))

    train_ds = MultiCEMoleculeIsomerDataset(train_entries, decoys_by_smi, graph_dict, splits, cfg, n_decoys=n_decoys)
    train_loader = DataLoader(
        train_ds, batch_size=batch_groups, shuffle=True, num_workers=4,
        pin_memory=use_amp, collate_fn=collate_sgr_groups, drop_last=True, persistent_workers=True,
    )

    # Held-out val_novel multi-CE 8-way hard-isomer benchmark
    val_items = []
    for vsmi, vrows in val_rows_list:
        if vsmi not in graph_dict:
            continue
        vdecs = [d for d in synth_decoys.get(vsmi, ()) if d in graph_dict and d != vsmi]
        if len(vdecs) < 3:
            continue
        sp_l = []
        for r in vrows[: cfg.max_spectra_per_mol]:
            off, ln = int(splits["offsets"][r]), int(splits["lengths"][r])
            feat = splits["features"][r]
            sp_l.append({
                "mz": splits["mzs"][off:off + ln],
                "it": splits["ints"][off:off + ln],
                "adduct": str(splits["adduct_arr"][r]),
                "ion_mode": 1.0 if float(feat[0]) > 0.5 else -1.0,
                "prec": float(feat[1]),
                "ce_resolved": float(splits["ce_resolved"][r]),
            })
        bag = extract_multice_molecule_bag(sp_l, cfg.max_bag_peaks, cfg.max_spectra_per_mol)
        chosen = vdecs[:n_decoys]
        vmask = [True] * len(chosen)
        while len(chosen) < n_decoys:
            chosen.append(vdecs[0])
            vmask.append(False)
        val_items.append((bag, [graph_dict[vsmi]] + [graph_dict[d] for d in chosen], vmask))
        if len(val_items) >= 500:
            break

    model = SpecGraphCrossReranker(cfg).to(device)
    if init_sgr is not None and init_sgr.exists():
        init_payload = torch.load(init_sgr, map_location="cpu", weights_only=False)
        init_sd = {k: (v.float() if v.is_floating_point() else v) for k, v in init_payload["state_dict"].items()}
        model.load_state_dict(init_sd, strict=True)
        log(f"[SGR-exp23] warm-started all parameters cleanly from {init_sgr}")
    n_params = sum(p.numel() for p in model.parameters())
    log(f"[SGR-exp23] SpecGraphCrossReranker ({n_params / 1e6:.2f}M params) | train_bags={len(train_ds):,} | val_8way_groups={len(val_items)}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=1e-2)
    warmup = max(100, int(0.08 * steps))

    def _lr_fn(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        p = min(1.0, float(st - warmup) / float(max(1, steps - warmup)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * p))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_fn)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    ema_state = {k: v.detach().float().cpu().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def _eval_val(net: SpecGraphCrossReranker) -> Dict[str, float]:
        net.eval()
        hits = 0
        mrr_s = 0.0
        margs = []
        for st in range(0, len(val_items), 16):
            cb = collate_sgr_groups(val_items[st:st + 16])
            nm = cb.pop("neg_valid_mask").to(device)
            cb = {k: (v.to(device) if isinstance(v, torch.Tensor) and k != "group_size" else v) for k, v in cb.items()}
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                sc = net.forward_groups(cb)  # [G, 1+K] logits
            sp = sc[:, 0]
            sn = sc[:, 1:].masked_fill(~nm, -1e4)
            ranks = 1 + (sn >= sp.unsqueeze(1)).sum(dim=1)
            hits += int((ranks == 1).sum().item())
            mrr_s += float((1.0 / ranks.float()).sum().item())
            margs.extend((torch.sigmoid(sp) - torch.sigmoid(sn.max(dim=1).values)).cpu().tolist())
        dn = max(len(val_items), 1)
        return {"top1": hits / dn, "mrr": mrr_s / dn, "prob_margin": float(np.mean(margs)) if margs else 0.0}

    best_crit = -1.0
    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    history = []
    tr_iter = iter(train_loader)
    t0 = time.time()
    loss_acc, acc_acc, n_acc = 0.0, 0.0, 0

    for step in range(1, steps + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        s_loss, s_acc = 0.0, 0.0

        for _ in range(grad_accum):
            try:
                b = next(tr_iter)
            except StopIteration:
                tr_iter = iter(train_loader)
                b = next(tr_iter)
            nm = b.pop("neg_valid_mask").to(device, non_blocking=True)
            bg = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) and k != "group_size" else v) for k, v in b.items()}
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits_grp = model.forward_groups(bg)  # [G, 1+K]

            # Candidate-based Listwise InfoNCE (MSAlign Lemma 0) + GLACIER easy-group offset clamp + mild logit L2
            s_pos = logits_grp[:, :1]
            s_neg = logits_grp[:, 1:]
            hard_m = s_pos.squeeze(1) - s_neg.masked_fill(~nm, -1e4).max(dim=1).values
            u = ((s_neg - s_pos) + 0.35).masked_fill(~nm, -1e9)
            list_l = F.softplus(torch.logsumexp(u, dim=1))
            clamped_w = torch.where(hard_m >= 2.25, 0.05, 1.0)
            reg_l = 1e-3 * (logits_grp ** 2).mean()
            loss = ((list_l * clamped_w).mean() + reg_l) / float(grad_accum)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            s_loss += float(loss.item())
            s_acc += float((hard_m > 0.0).float().mean().item()) / float(grad_accum)

        if scaler.is_enabled():
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        scheduler.step()

        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.is_floating_point():
                    ema_state[k].mul_(0.996).add_(v.detach().float().cpu(), alpha=0.004)
                else:
                    ema_state[k].copy_(v.detach().cpu())

        loss_acc += s_loss
        acc_acc += s_acc
        n_acc += 1

        if step % 200 == 0 or step == steps:
            vm = _eval_val(model)
            crit = vm["mrr"] + 0.30 * vm["top1"] + 0.25 * vm["prob_margin"]
            is_b = crit > best_crit
            if is_b:
                best_crit = crit
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            rec = {
                "step": step,
                "train_loss": round(loss_acc / n_acc, 5),
                "train_top1": round(acc_acc / n_acc, 5),
                **{f"val_{k}": round(v, 5) for k, v in vm.items()},
                "best": bool(is_b),
                "sec": round(time.time() - t0, 1),
            }
            history.append(rec)
            log(
                f"[SGR step {step}/{steps}] loss={rec['train_loss']:.4f} | tr_top1={100*rec['train_top1']:.1f}% || "
                f"val_8way Top1={100*vm['top1']:.2f}% | MRR={vm['mrr']:.4f} | p_marg={vm['prob_margin']:+.4f} "
                f"{'*BEST*' if is_b else ''} ({rec['sec']:.1f}s)"
            )
            loss_acc, acc_acc, n_acc = 0.0, 0.0, 0

    # Compare best_raw vs EMA on held-out val_novel 8-way benchmark
    ema_typed = {k: v.to(best_state[k].dtype) for k, v in ema_state.items()}
    model.load_state_dict(ema_typed, strict=True)
    m_ema = _eval_val(model)
    c_ema = m_ema["mrr"] + 0.30 * m_ema["top1"] + 0.25 * m_ema["prob_margin"]
    log(f"[SGR EMA Check] Top1={100*m_ema['top1']:.2f}% | MRR={m_ema['mrr']:.4f} | p_marg={m_ema['prob_margin']:+.4f}")
    winner_tag = "ema" if c_ema > best_crit else "best_raw"
    winner_state = ema_typed if c_ema > best_crit else best_state

    fp16_state = {k: (v.half() if v.is_floating_point() else v) for k, v in winner_state.items()}
    ckpt_out = out_dir / "spec_graph_reranker.pt"
    torch.save({"cfg": asdict(cfg), "state_dict": fp16_state, "winner_tag": winner_tag, "history": history}, ckpt_out)
    json.dump(history, open(out_dir / "sgr_history.json", "w"), indent=2)
    log(f"[SGR-exp23] DONE ({winner_tag}) -> saved {ckpt_out} ({ckpt_out.stat().st_size / 1e6:.2f} MB)")
    return ckpt_out


def load_sgr_checkpoint(ckpt_path: Path, device: torch.device) -> SpecGraphCrossReranker:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = SGRConfig(**payload.get("cfg", {}))
    net = SpecGraphCrossReranker(cfg)
    sd = {k: (v.float() if v.is_floating_point() else v) for k, v in payload["state_dict"].items()}
    net.load_state_dict(sd, strict=True)
    net.to(device)
    net.eval()
    return net


# ==============================================================================
# 6. Strict Self-Test (Peak-Permutation Invariance, Batch-Padding Invariance & Gradients)
# ==============================================================================
def run_self_test() -> None:
    log("[SelfTest-SGR] testing Continuous-m/z RoPE, Signed-Spacing/Peak-Ratio Attention, 3-Body Cascade & Mass-Aligned Cross-Attn ...")
    bundle_path = Path("results/plan_s2s_rlvr/exp17_score_centered_rlvr_v8/val_bundle_val_np.pkl")
    assert bundle_path.exists(), f"Missing {bundle_path}"
    b = pickle.load(open(bundle_path, "rb"))
    mols = list(b["mols"])[:4]

    device = torch.device("cpu")
    net = SpecGraphCrossReranker(SGRConfig()).to(device)
    net.eval()
    n_p = sum(p.numel() for p in net.parameters())
    log(f"[SelfTest-SGR] params={n_p:,} ({n_p / 1e6:.2f}M)")

    # 1. Exact Full-Set Peak-Order Permutation Invariance Test (permute ALL tokens 0..P-1 including precursor!)
    bag0 = extract_multice_molecule_bag(b["spec_by_mol"][mols[0]])
    g0 = extract_c2ms_graph(b["truth"][mols[0]])
    assert g0 is not None and len(bag0["mz_f64"]) >= 6

    perm = np.random.RandomState(7).permutation(len(bag0["mz_f64"]))
    bag_perm = dict(bag0)
    for k in ("mz_f64", "log_int", "spec_id", "is_prec", "feat"):
        bag_perm[k] = bag0[k][perm]

    with torch.no_grad():
        s_orig = net.forward_groups(collate_sgr_groups([(bag0, [g0], [])])).item()
        s_perm = net.forward_groups(collate_sgr_groups([(bag_perm, [g0], [])])).item()
    perm_diff = abs(s_orig - s_perm)
    log(f"  Peak-permutation invariance check: |{s_orig:.6f} - {s_perm:.6f}| = {perm_diff:.2e}")
    assert perm_diff < 1e-5, f"Permutation invariance violated: {perm_diff}"

    # 2. FRIGID Appendix A.3 Zero Batch-Padding Leakage Test (batch=1 unpadded vs batch=2 heavily padded!)
    bag_big = extract_multice_molecule_bag(b["spec_by_mol"][mols[1]])
    g_big = extract_c2ms_graph(b["truth"][mols[1]])
    with torch.no_grad():
        s_batched = net.forward_groups(collate_sgr_groups([(bag0, [g0], []), (bag_big, [g_big], [])]))[0, 0].item()
    pad_diff = abs(s_orig - s_batched)
    log(f"  Zero batch-padding leakage check:  |{s_orig:.6f} - {s_batched:.6f}| = {pad_diff:.2e}")
    assert pad_diff < 1e-4, f"Batch-padding leak detected: {pad_diff}"

    # 3. Signed Spacing & Peak-Ratio Sensitivity + Full Backward Gradient Check
    _, _, decs0 = _fast_1hop_decoys_worker((b["truth"][mols[0]], 112, 128, 256, True))
    _, _, decs1 = _fast_1hop_decoys_worker((b["truth"][mols[1]], 112, 128, 256, True))
    g_d0 = [extract_c2ms_graph(d) for d in decs0[:3]]
    g_d1 = [extract_c2ms_graph(d) for d in decs1[:3]]
    net.train()
    cb = collate_sgr_groups([
        (bag0, [g0] + g_d0, [True] * len(g_d0)),
        (bag_big, [g_big] + g_d1, [True] * len(g_d1)),
    ])
    nm = cb.pop("neg_valid_mask")
    logits = net.forward_groups(cb)
    loss = F.softplus(torch.logsumexp((logits[:, 1:] - logits[:, :1] + 0.35).masked_fill(~nm, -1e9), dim=1)).mean()
    loss.backward()
    missing_grads = [n for n, p in net.named_parameters() if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())]
    zero_grads = [n for n, p in net.named_parameters() if p.requires_grad and p.grad is not None and p.grad.norm().item() == 0.0]
    assert not missing_grads, f"Missing or non-finite gradients: {missing_grads}"
    assert not zero_grads, f"Dead zero-gradient parameters: {zero_grads}"
    log(f"  Full parameter gradient check:     {sum(1 for _ in net.parameters())}/{sum(1 for _ in net.parameters())} params have non-zero finite gradients!")

    # 4. Non-mutating Pool Scorer Test
    net.eval()
    sub_pools = {mk: {ik: dict(e, c2ms_combo=0.888) for ik, e in list(b["pools"][mk].items())[:8]} for mk in mols[:2]}
    sub_specs = {mk: b["spec_by_mol"][mk] for mk in mols[:2]}
    score_pools_with_spec_graph_reranker(net, sub_pools, sub_specs, device=device, batch_cands=16)
    se = next(iter(sub_pools[mols[0]].values()))
    assert se["c2ms_combo"] == 0.888, "Mutated existing pool key!"
    assert "sgr_score" in se and math.isfinite(se["sgr_score"])
    log(f"[SelfTest-SGR] PASSED 100%! loss={loss.item():.4f} | sample sgr_prob={se['sgr_prob']:.4f}, sgr_score={se['sgr_score']:+.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--data", type=Path, default=Path("/content/ws/s2s_data"))
    ap.add_argument("--out", type=Path, default=Path("/content/results/sgr_exp23"))
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch_groups", type=int, default=20)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--n_decoys", type=int, default=7)
    ap.add_argument("--max_train_mols", type=int, default=48000)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--homog_adduct_bags", action="store_true")
    ap.add_argument("--init_sgr", type=Path, default=None)
    ap.add_argument("--synth_decoys_per_mol", type=int, default=7)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
    elif args.train:
        train_sgr_pipeline(
            data_dir=args.data,
            out_dir=args.out,
            steps=args.steps,
            batch_groups=args.batch_groups,
            grad_accum=args.grad_accum,
            n_decoys=args.n_decoys,
            max_train_mols=args.max_train_mols,
            lr=args.lr,
            seed=args.seed,
            homog_adduct_bags=args.homog_adduct_bags,
            init_sgr=args.init_sgr,
            synth_decoys_per_mol=args.synth_decoys_per_mol,
        )
    else:
        ap.print_help()
