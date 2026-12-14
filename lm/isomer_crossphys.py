#!/usr/bin/env python3
"""100% MIT `IsomerCrossPhys-OptA` (`ICPhys-OptA`): Discriminative Molecular-Graph x Observed-Peak
Cross-Attention + Listwise Same-Formula Isomer Transformer.

Targets the #1 proven bottleneck of CASMI-2026 (`88.6%` of all remaining lost MRR on `valNP150`
post-`v129`: `56/62` errors are same-formula regioisomers inside Top-25!):
  - Reuses the exact `extract_c2ms_v3_graph` (1/2/3-cut topological subgraphs + cut-bond indices +
    neutral-loss fragments + atom/bond chemical features) already computed in Cell 47.
  - Computes exact adduct-invariant (protonated/deprotonated + adduct-retained neutral loss)
    subgraph-to-observed-peak physics alignment tensors:
      * `frag_obs_feat (N_f, 12)`: per-subgraph observed intensity across H-shifts `{-2..+2}`,
        tight 5 mDa match, neutral-loss match, sub-mDa precision, and total spectrum share.
      * `peak_exp_feat (P, 12)`: per-observed-peak candidate explainability by cut depth (`k=0,1,2,3`),
        neutral loss, ring cleavage, min `|dh|`, sub-mDa precision, and explicit unexplained penalty.
  - 3-layer GINE molecular graph encoder -> subgraph chemical representation (pooled atoms + cut bonds
    + `frag_meta`) fused with `frag_obs_feat`.
  - Observed-peak encoder (Fourier m/z + Fourier neutral-loss + intensity + polarity/CE/adduct) fused
    with `peak_exp_feat`.
  - 2-layer Bidirectional Cross-Attention (`Subgraphs <-> Observed Peaks`) -> candidate match vector `h_c`.
  - 2-layer Listwise Same-Formula Isomer SetTransformer across competing isomers `{h_1, ..., h_K}` ->
    direct cross-isomer comparison score `s_pair + s_list`!

License: MIT (original code — Team Molecool bois).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PROTON = 1.007276466812
H_MASS = 1.00782503223
DH_SHIFTS = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float64) * H_MASS

ATOM_DIM = 44
BOND_DIM = 20
FRAG_META_DIM = 16
FRAG_OBS_DIM = 12
PEAK_EXP_DIM = 12
MAX_PEAKS = 48
MAX_FRAGS_CP = 256


@dataclass
class CrossPhysConfig:
    d_model: int = 192
    n_heads: int = 4
    n_gnn_layers: int = 3
    n_xattn_layers: int = 2
    n_list_layers: int = 2
    dropout: float = 0.12
    n_adduct: int = 64
    max_peaks: int = MAX_PEAKS
    max_frags: int = MAX_FRAGS_CP
    use_peak_diff_attn: bool = False


def prep_observed_peaks(
    mz: np.ndarray,
    it: np.ndarray,
    prec: float,
    max_peaks: int = MAX_PEAKS,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return top-`max_peaks` fragment peaks (`mz < prec + 1.5`) sorted by intensity descending."""
    mz = np.asarray(mz, dtype=np.float64)
    it = np.asarray(it, dtype=np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (mz > 10.0) & (it > 0.0) & (mz <= prec + 1.5)
    if not ok.any():
        return np.zeros((0,), np.float64), np.zeros((0,), np.float64), np.zeros((0,), np.float64)
    mz = mz[ok]
    it = it[ok]
    mx = float(it.max())
    rel = it / max(mx, 1e-12)
    sq = np.sqrt(rel)
    if len(mz) > max_peaks:
        sel = np.argsort(-sq, kind="stable")[:max_peaks]
        mz, rel, sq = mz[sel], rel[sel], sq[sel]
    else:
        sel = np.argsort(-sq, kind="stable")
        mz, rel, sq = mz[sel], rel[sel], sq[sel]
    return mz, rel, sq


def compute_crossphys_alignment(
    graph: Dict[str, Any],
    peak_mz: np.ndarray,
    peak_rel: np.ndarray,
    peak_sq: np.ndarray,
    prec: float,
    ion_mode: float,
    max_frags: int = MAX_FRAGS_CP,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact adduct-invariant physics tensors `(frag_obs, peak_exp, global_stats, frag_keep_idx)`.

    `frag_obs`: `(N_f_kept, 12)` float32 — per-subgraph observed match across H-shifts & tolerances.
    `peak_exp`: `(P, 12)` float32 — per-peak candidate explainability (k=0/1/2/3, NL, ring, min_err, unexplained).
    `global_stats`: `(12,)` float32 — summary explained/unexplained intensity ratios.
    `frag_keep_idx`: `(N_f_kept,)` int32 — indices into `graph` fragments (capped cleanly at `max_frags`).
    """
    n_f_raw = int(graph["n_frags"])
    fm_all = np.asarray(graph["frag_mass"], dtype=np.float64)
    fmeta_all = np.asarray(graph["frag_meta"], dtype=np.float32)
    nl_all = np.asarray(graph["nl_type"], dtype=np.int32)
    total_mass = float(graph["total_mass"])

    # Keep all k=0, k=1, NL, and k=2/3 up to max_frags (preferring lower cut order!)
    if n_f_raw > max_frags:
        # Priority: k0/NL/k1 first, then k2, then k3
        prio = (
            fmeta_all[:, 0] * 4.0
            + fmeta_all[:, 4] * 3.5
            + fmeta_all[:, 1] * 3.0
            + fmeta_all[:, 2] * 2.0
            + fmeta_all[:, 8] * 1.0
        )
        keep_idx = np.sort(np.argsort(-prio, kind="stable")[:max_frags]).astype(np.int32)
    else:
        keep_idx = np.arange(n_f_raw, dtype=np.int32)

    fm = fm_all[keep_idx]
    fmeta = fmeta_all[keep_idx]
    nl_t = nl_all[keep_idx]
    N_f = len(keep_idx)
    P = len(peak_mz)

    frag_obs = np.zeros((N_f, FRAG_OBS_DIM), dtype=np.float32)
    peak_exp = np.zeros((P, PEAK_EXP_DIM), dtype=np.float32)
    g_stats = np.zeros((12,), dtype=np.float32)

    if N_f == 0 or P == 0:
        if P > 0:
            peak_exp[:, 6] = 1.0
            peak_exp[:, 7] = 1.0
            peak_exp[:, 10] = 1.0
            peak_exp[:, 11] = peak_sq.astype(np.float32)
        return frag_obs, peak_exp, g_stats, keep_idx

    # Two adduct-invariant neutral-mass hypotheses for each observed peak:
    # (1) Protonated/deprotonated fragment: m_p1 = mz - mode * PROTON
    # (2) Adduct-retained neutral loss from [M+X]: m_p2 = total_mass - (prec - mz)
    m_p1 = peak_mz - (PROTON if ion_mode > 0 else -PROTON)
    m_p2 = total_mass - (prec - peak_mz)
    tol_loose = np.maximum(0.012, peak_mz * 15e-6)  # (P,)
    tol_tight = np.maximum(0.005, peak_mz * 8e-6)   # (P,)
    sq_sum = float(peak_sq.sum()) + 1e-12
    rel_sum = float(peak_rel.sum()) + 1e-12

    # Compute exact error matrix across 5 H-shifts: (N_f, P)
    # diff1[f, p] = m_p1[p] - fm[f]
    diff1 = m_p1[None, :] - fm[:, None]  # (N_f, P)
    diff2 = m_p2[None, :] - fm[:, None]  # (N_f, P)

    best_err = np.full((N_f, P), 1e6, dtype=np.float64)
    best_abs_dh = np.full((N_f, P), 3.0, dtype=np.float64)
    matched_any_fp = np.zeros((N_f, P), dtype=bool)
    matched_tight_fp = np.zeros((N_f, P), dtype=bool)
    matched_nlpath_fp = np.zeros((N_f, P), dtype=bool)

    for di, sh in enumerate(DH_SHIFTS):
        abs_dh = abs(di - 2.0)
        e1 = np.abs(diff1 - sh)
        e2 = np.abs(diff2 - sh)
        e_min = np.minimum(e1, e2)
        hit = e_min <= tol_loose[None, :]
        if hit.any():
            # Per-subgraph max sqrt intensity for this H-shift
            sq_mat = np.where(hit, peak_sq[None, :], 0.0)
            frag_obs[:, di] = sq_mat.max(axis=1).astype(np.float32)
            matched_any_fp |= hit
            matched_tight_fp |= (e_min <= tol_tight[None, :])
            matched_nlpath_fp |= (e2 <= tol_loose[None, :])
            better = hit & (e_min < best_err)
            best_err = np.where(better, e_min, best_err)
            best_abs_dh = np.where(better, abs_dh, best_abs_dh)

    # Fill remaining frag_obs columns (5..11)
    if matched_any_fp.any():
        sq_all = np.where(matched_any_fp, peak_sq[None, :], 0.0)
        sq_t = np.where(matched_tight_fp, peak_sq[None, :], 0.0)
        sq_nl = np.where(matched_nlpath_fp, peak_sq[None, :], 0.0)
        best_p = np.argmax(sq_all, axis=1)
        has_m = matched_any_fp.any(axis=1)
        f_min_err = best_err.min(axis=1)
        frag_obs[:, 5] = sq_t.max(axis=1).astype(np.float32)
        frag_obs[:, 6] = sq_nl.max(axis=1).astype(np.float32)
        frag_obs[:, 7] = has_m.astype(np.float32)
        frag_obs[:, 8] = np.where(has_m, np.exp(-f_min_err / 0.005), 0.0).astype(np.float32)
        frag_obs[:, 9] = np.where(has_m, peak_mz[best_p] / max(prec, 1.0), 0.0).astype(np.float32)
        frag_obs[:, 10] = np.log1p(matched_any_fp.sum(axis=1)).astype(np.float32) / 3.0
        frag_obs[:, 11] = (sq_all.max(axis=1) / sq_sum).astype(np.float32)

    # Fill peak_exp columns (0..11)
    is_k0 = (fmeta[:, 0] > 0.5)[:, None]
    is_k1 = (fmeta[:, 1] > 0.5)[:, None]
    is_k2 = (fmeta[:, 2] > 0.5)[:, None]
    is_k3 = (fmeta[:, 8] > 0.5)[:, None]
    is_nl = (nl_t > 0)[:, None]
    is_rc = (fmeta[:, 3] > 0.5)[:, None]

    pk_k0 = (matched_any_fp & is_k0).any(axis=0)
    pk_k1 = (matched_any_fp & is_k1).any(axis=0)
    pk_k2 = (matched_any_fp & is_k2).any(axis=0)
    pk_k3 = (matched_any_fp & is_k3).any(axis=0)
    pk_nl = (matched_any_fp & is_nl).any(axis=0)
    pk_rc = (matched_any_fp & is_rc).any(axis=0)
    pk_any = matched_any_fp.any(axis=0)
    pk_tight = matched_tight_fp.any(axis=0)

    min_k = np.where(pk_k0 | pk_nl, 0.0, np.where(pk_k1, 1.0, np.where(pk_k2, 2.0, np.where(pk_k3, 3.0, 3.0))))
    pk_min_err = best_err.min(axis=0)
    pk_min_dh = best_abs_dh.min(axis=0)
    n_exp = matched_any_fp.sum(axis=0)

    peak_exp[:, 0] = pk_k0.astype(np.float32)
    peak_exp[:, 1] = pk_k1.astype(np.float32)
    peak_exp[:, 2] = pk_k2.astype(np.float32)
    peak_exp[:, 3] = pk_k3.astype(np.float32)
    peak_exp[:, 4] = pk_nl.astype(np.float32)
    peak_exp[:, 5] = pk_rc.astype(np.float32)
    peak_exp[:, 6] = (min_k / 3.0).astype(np.float32)
    peak_exp[:, 7] = np.where(pk_any, pk_min_dh / 2.0, 1.0).astype(np.float32)
    peak_exp[:, 8] = np.where(pk_any, np.exp(-pk_min_err / 0.005), 0.0).astype(np.float32)
    peak_exp[:, 9] = (np.log1p(n_exp) / 4.0).astype(np.float32)
    peak_exp[:, 10] = (~pk_any).astype(np.float32)
    peak_exp[:, 11] = np.where(~pk_any, peak_sq, 0.0).astype(np.float32)

    # Global candidate-spectrum physics summary (12-d)
    non_prec = peak_mz < (prec - 1.5)
    np_sq = np.where(non_prec, peak_sq, 0.0)
    np_sq_sum = float(np_sq.sum()) + 1e-12
    top5_mask = np.zeros(P, dtype=bool)
    top5_mask[: min(5, P)] = True
    g_stats[0] = float(peak_sq[pk_any].sum() / sq_sum)
    g_stats[1] = float(peak_rel[pk_any].sum() / rel_sum)
    g_stats[2] = float(peak_sq[pk_tight].sum() / sq_sum)
    g_stats[3] = float(np_sq[pk_k1].sum() / np_sq_sum)
    g_stats[4] = float(np_sq[pk_k1 | pk_k2].sum() / np_sq_sum)
    g_stats[5] = float(np_sq[pk_k1 | pk_k2 | pk_k3].sum() / np_sq_sum)
    g_stats[6] = float(np_sq[pk_nl].sum() / np_sq_sum)
    g_stats[7] = float(np_sq[pk_rc].sum() / np_sq_sum)
    g_stats[8] = float(peak_sq[top5_mask & pk_any].sum() / (peak_sq[top5_mask].sum() + 1e-12))
    g_stats[9] = float(peak_sq[top5_mask & (pk_k1 | pk_nl)].sum() / (peak_sq[top5_mask].sum() + 1e-12))
    g_stats[10] = float(np_sq[~pk_any].sum() / np_sq_sum)  # unexplained fragment intensity
    g_stats[11] = float(np.log1p(N_f) / 6.0)

    return frag_obs, peak_exp, g_stats, keep_idx


def build_cand_spec_item(
    graph: Dict[str, Any],
    peak_mz: np.ndarray,
    peak_rel: np.ndarray,
    peak_sq: np.ndarray,
    prec: float,
    adduct_ix: int,
    ce: float,
    ion_mode: float,
    max_frags: int = MAX_FRAGS_CP,
) -> Dict[str, Any]:
    """Build compact single-(candidate, spectrum) numpy dict ready for GPU collation."""
    frag_obs, peak_exp, g_stats, keep_idx = compute_crossphys_alignment(
        graph, peak_mz, peak_rel, peak_sq, prec, ion_mode, max_frags=max_frags
    )
    n_atoms = int(graph["n_atoms"])
    n_bonds = int(graph["n_bonds"])
    masks_u8 = graph["packed_masks"][keep_idx]
    masks_bool = np.unpackbits(masks_u8, axis=1)[:, :n_atoms].astype(np.float32)  # (N_f, N_a)
    cut_b = np.stack(
        [graph["cut_b1"][keep_idx], graph["cut_b2"][keep_idx], graph["cut_b3"][keep_idx]],
        axis=1,
    ).astype(np.int16)  # (N_f, 3), -1 = no bond

    # Peak base features (P, 6): mz/1000, nl/1000, mz/prec, nl/prec, sqrt(int), log1p(10*rel)/2.5
    P = len(peak_mz)
    pk_base = np.zeros((P, 6), dtype=np.float32)
    if P > 0:
        nl = np.maximum(0.0, prec - peak_mz)
        pk_base[:, 0] = (peak_mz / 1000.0).astype(np.float32)
        pk_base[:, 1] = (nl / 1000.0).astype(np.float32)
        pk_base[:, 2] = (peak_mz / max(prec, 1.0)).astype(np.float32)
        pk_base[:, 3] = (nl / max(prec, 1.0)).astype(np.float32)
        pk_base[:, 4] = peak_sq.astype(np.float32)
        pk_base[:, 5] = (np.log1p(10.0 * peak_rel) / 2.5).astype(np.float32)

    return dict(
        atom_feat=np.asarray(graph["atom_feat"], dtype=np.float32),
        bond_feat=np.asarray(graph["bond_feat"], dtype=np.float32),
        ea=np.asarray(graph["ea"], dtype=np.int64),
        eb=np.asarray(graph["eb"], dtype=np.int64),
        n_bonds=n_bonds,
        frag_masks=masks_bool,
        cut_b=cut_b,
        frag_meta=np.asarray(graph["frag_meta"][keep_idx], dtype=np.float32),
        frag_obs=frag_obs,
        pk_base=pk_base,
        pk_mz=peak_mz.astype(np.float32),
        pk_nl=np.maximum(0.0, prec - peak_mz).astype(np.float32),
        pk_exp=peak_exp,
        g_stats=g_stats,
        adduct_ix=int(adduct_ix),
        ce=float(ce),
        ion_mode=float(ion_mode),
        prec=float(prec),
    )


def collate_crossphys_groups(groups: Sequence[Sequence[Dict[str, Any]]], device: torch.device) -> Dict[str, torch.Tensor]:
    """Collate `G` isomer groups (each with `K_g` candidate-spectrum items) into padded GPU tensors."""
    G = len(groups)
    K_max = max(len(g) for g in groups)
    flat: List[Dict[str, Any]] = []
    group_map = np.full((G, K_max), -1, dtype=np.int64)
    group_mask = np.zeros((G, K_max), dtype=np.bool_)
    for gi, grp in enumerate(groups):
        for ki, item in enumerate(grp):
            group_map[gi, ki] = len(flat)
            group_mask[gi, ki] = True
            flat.append(item)

    N = len(flat)
    A_max = max(it["atom_feat"].shape[0] for it in flat)
    B_max = max(max(it["n_bonds"], 1) for it in flat)
    F_max = max(max(it["frag_meta"].shape[0], 1) for it in flat)
    P_max = max(max(it["pk_base"].shape[0], 1) for it in flat)

    atom_feat = np.zeros((N, A_max, ATOM_DIM), np.float32)
    atom_mask = np.zeros((N, A_max), np.bool_)
    bond_feat = np.zeros((N, B_max, BOND_DIM), np.float32)
    ea = np.zeros((N, B_max), np.int64)
    eb = np.zeros((N, B_max), np.int64)
    bond_mask = np.zeros((N, B_max), np.bool_)

    frag_masks = np.zeros((N, F_max, A_max), np.float32)
    cut_b = np.full((N, F_max, 3), -1, np.int64)
    frag_meta = np.zeros((N, F_max, FRAG_META_DIM), np.float32)
    frag_obs = np.zeros((N, F_max, FRAG_OBS_DIM), np.float32)
    frag_mask = np.zeros((N, F_max), np.bool_)

    pk_base = np.zeros((N, P_max, 6), np.float32)
    pk_mz = np.zeros((N, P_max), np.float32)
    pk_nl = np.zeros((N, P_max), np.float32)
    pk_exp = np.zeros((N, P_max, PEAK_EXP_DIM), np.float32)
    pk_mask = np.zeros((N, P_max), np.bool_)

    g_stats = np.zeros((N, 12), np.float32)
    adduct_ix = np.zeros((N,), np.int64)
    ce = np.zeros((N,), np.float32)
    ion_mode = np.zeros((N,), np.float32)
    prec = np.zeros((N,), np.float32)

    for i, it in enumerate(flat):
        na = it["atom_feat"].shape[0]
        nb = it["n_bonds"]
        nf = it["frag_meta"].shape[0]
        npk = it["pk_base"].shape[0]

        atom_feat[i, :na] = it["atom_feat"]
        atom_mask[i, :na] = True
        if nb > 0:
            bond_feat[i, :nb] = it["bond_feat"][:nb]
            ea[i, :nb] = it["ea"][:nb]
            eb[i, :nb] = it["eb"][:nb]
            bond_mask[i, :nb] = True
        if nf > 0:
            frag_masks[i, :nf, :na] = it["frag_masks"]
            cut_b[i, :nf] = it["cut_b"]
            frag_meta[i, :nf] = it["frag_meta"]
            frag_obs[i, :nf] = it["frag_obs"]
            frag_mask[i, :nf] = True
        if npk > 0:
            pk_base[i, :npk] = it["pk_base"]
            pk_mz[i, :npk] = it["pk_mz"]
            pk_nl[i, :npk] = it["pk_nl"]
            pk_exp[i, :npk] = it["pk_exp"]
            pk_mask[i, :npk] = True

        g_stats[i] = it["g_stats"]
        adduct_ix[i] = it["adduct_ix"]
        ce[i] = it["ce"]
        ion_mode[i] = it["ion_mode"]
        prec[i] = it["prec"]

    def _t(a):
        return torch.from_numpy(a).to(device)

    return dict(
        atom_feat=_t(atom_feat),
        atom_mask=_t(atom_mask),
        bond_feat=_t(bond_feat),
        ea=_t(ea),
        eb=_t(eb),
        bond_mask=_t(bond_mask),
        frag_masks=_t(frag_masks),
        cut_b=_t(cut_b),
        frag_meta=_t(frag_meta),
        frag_obs=_t(frag_obs),
        frag_mask=_t(frag_mask),
        pk_base=_t(pk_base),
        pk_mz=_t(pk_mz),
        pk_nl=_t(pk_nl),
        pk_exp=_t(pk_exp),
        pk_mask=_t(pk_mask),
        g_stats=_t(g_stats),
        adduct_ix=_t(adduct_ix),
        ce=_t(ce),
        ion_mode=_t(ion_mode),
        prec=_t(prec),
        group_map=_t(group_map),
        group_mask=_t(group_mask),
    )


class MassFourier(nn.Module):
    def __init__(self, n_freq: int = 16):
        super().__init__()
        freqs = torch.pow(10.0, torch.linspace(-2.5, 0.8, n_freq))
        self.register_buffer("freqs", freqs * (2.0 * math.pi))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = x.unsqueeze(-1) * self.freqs
        return torch.cat([torch.sin(a), torch.cos(a)], dim=-1)  # (..., 2*n_freq)


class DenseGINEBlock(nn.Module):
    """Fast batched dense GINE message passing over padded `(N, A, D)` and `(N, B, D)` tensors."""

    def __init__(self, d: int, dropout: float = 0.12):
        super().__init__()
        self.norm_a = nn.LayerNorm(d)
        self.norm_b = nn.LayerNorm(d)
        self.msg_mlp = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d))
        self.upd_a = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d))
        self.upd_b = nn.Sequential(nn.Linear(3 * d, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d))

    def forward(
        self,
        h_a: torch.Tensor,
        h_b: torch.Tensor,
        ea: torch.Tensor,
        eb: torch.Tensor,
        bond_mask: torch.Tensor,
        atom_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        N, A, D = h_a.shape
        B = h_b.shape[1]
        ha_n = self.norm_a(h_a)
        hb_n = self.norm_b(h_b)
        idx_a = ea.unsqueeze(-1).expand(N, B, D)
        idx_b = eb.unsqueeze(-1).expand(N, B, D)
        hu = ha_n.gather(1, idx_a)
        hv = ha_n.gather(1, idx_b)
        bm = bond_mask.unsqueeze(-1).to(h_a.dtype)

        m_u2v = self.msg_mlp(F.gelu(hu + hb_n)) * bm
        m_v2u = self.msg_mlp(F.gelu(hv + hb_n)) * bm
        agg = torch.zeros_like(h_a)
        agg.scatter_add_(1, idx_b, m_u2v)
        agg.scatter_add_(1, idx_a, m_v2u)

        h_a_new = h_a + self.upd_a(torch.cat([ha_n, agg], dim=-1)) * atom_mask.unsqueeze(-1).to(h_a.dtype)
        h_b_new = h_b + self.upd_b(torch.cat([hb_n, hu + hv, (hu - hv).abs()], dim=-1)) * bm
        return h_a_new, h_b_new


class PeakDiffSelfAttn(nn.Module):
    """DreaMS-style Peak-to-Peak Self-Attention with continuous `|mz_i - mz_j|` mass-difference bias.

    Directly detects MS/MS fragmentation ladders (e.g. H2O 18.011 Da, CO 27.995 Da, CO2 43.990 Da,
    CH3 15.023 Da, hexose 162.053 Da) across observed peaks `P <= 48` before & between cross-attention!
    """

    def __init__(self, d: int, n_heads: int = 4, dropout: float = 0.12):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d // n_heads
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.diff_fourier = MassFourier(12)  # 24-d exact mass-diff features
        self.diff_bias = nn.Sequential(nn.Linear(25, 32), nn.GELU(), nn.Linear(32, n_heads))
        self.drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d * 2, d), nn.Dropout(dropout))

    def forward(self, p_tok: torch.Tensor, pk_mz: torch.Tensor, p_pad: torch.Tensor) -> torch.Tensor:
        N, P, D = p_tok.shape
        x = self.norm1(p_tok)
        qkv = self.qkv(x).view(N, P, 3, self.n_heads, self.d_head)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        att = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)  # (N, H, P, P)

        dmz = (pk_mz.unsqueeze(2) - pk_mz.unsqueeze(1)).abs()  # (N, P, P)
        df = torch.cat([self.diff_fourier(dmz), (dmz / 500.0).unsqueeze(-1)], dim=-1)  # (N, P, P, 25)
        bias = self.diff_bias(df).permute(0, 3, 1, 2)  # (N, H, P, P)
        att = att + bias

        all_pad = p_pad.all(dim=1)
        p_pad_safe = p_pad.clone()
        if all_pad.any():
            p_pad_safe[all_pad, 0] = False
        att = att.masked_fill(p_pad_safe[:, None, None, :], -1e4)
        w = self.drop(torch.softmax(att, dim=-1))
        out = torch.matmul(w, v).transpose(1, 2).contiguous().view(N, P, D)
        out = self.drop(self.proj(out)).masked_fill(all_pad[:, None, None] | p_pad[:, :, None], 0.0)
        p_tok = p_tok + out
        p_tok = p_tok + self.ff(self.norm2(p_tok)).masked_fill(p_pad[:, :, None], 0.0)
        return p_tok


class BiCrossAttnLayer(nn.Module):
    """Bidirectional Pre-LN Multi-Head Cross-Attention (`Subgraphs <-> Observed Peaks`)."""

    def __init__(self, d: int, n_heads: int = 4, dropout: float = 0.12):
        super().__init__()
        self.n_f1 = nn.LayerNorm(d)
        self.n_p1 = nn.LayerNorm(d)
        self.attn_f2p = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.attn_p2f = nn.MultiheadAttention(d, n_heads, dropout=dropout, batch_first=True)
        self.n_f2 = nn.LayerNorm(d)
        self.n_p2 = nn.LayerNorm(d)
        self.ff_f = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d * 2, d), nn.Dropout(dropout))
        self.ff_p = nn.Sequential(nn.Linear(d, d * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d * 2, d), nn.Dropout(dropout))

    def forward(
        self,
        f_tok: torch.Tensor,
        p_tok: torch.Tensor,
        f_pad: torch.Tensor,
        p_pad: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        fn, pn = self.n_f1(f_tok), self.n_p1(p_tok)
        # Guard all-padded rows cleanly
        p_all_pad = p_pad.all(dim=1)
        f_all_pad = f_pad.all(dim=1)
        p_pad_safe = p_pad.clone()
        f_pad_safe = f_pad.clone()
        if p_all_pad.any():
            p_pad_safe[p_all_pad, 0] = False
        if f_all_pad.any():
            f_pad_safe[f_all_pad, 0] = False

        df, _ = self.attn_f2p(fn, pn, pn, key_padding_mask=p_pad_safe, need_weights=False)
        dp, _ = self.attn_p2f(pn, fn, fn, key_padding_mask=f_pad_safe, need_weights=False)
        df = df.masked_fill(p_all_pad[:, None, None] | f_pad[:, :, None], 0.0)
        dp = dp.masked_fill(f_all_pad[:, None, None] | p_pad[:, :, None], 0.0)

        f_tok = f_tok + df
        p_tok = p_tok + dp
        f_tok = f_tok + self.ff_f(self.n_f2(f_tok)).masked_fill(f_pad[:, :, None], 0.0)
        p_tok = p_tok + self.ff_p(self.n_p2(p_tok)).masked_fill(p_pad[:, :, None], 0.0)
        return f_tok, p_tok


class AttnPool(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.gate = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        w = self.gate(x).squeeze(-1)
        w = w.masked_fill(~valid_mask, -1e4)
        a = torch.softmax(w, dim=-1)
        a = a * valid_mask.to(a.dtype)
        return (x * a.unsqueeze(-1)).sum(dim=1)


class IsomerCrossPhysNet(nn.Module):
    """Discriminative Molecular-Graph x Observed-Peak Cross-Attention + Listwise Isomer SetTransformer."""

    def __init__(self, cfg: Optional[CrossPhysConfig] = None):
        super().__init__()
        self.cfg = cfg = cfg or CrossPhysConfig()
        d = cfg.d_model

        self.atom_in = nn.Sequential(nn.Linear(ATOM_DIM, d), nn.LayerNorm(d), nn.GELU())
        self.bond_in = nn.Sequential(nn.Linear(BOND_DIM, d), nn.LayerNorm(d), nn.GELU())
        self.gnn_layers = nn.ModuleList([DenseGINEBlock(d, cfg.dropout) for _ in range(cfg.n_gnn_layers)])

        self.ad_emb = nn.Embedding(cfg.n_adduct, 32)
        self.cond_mlp = nn.Sequential(nn.Linear(32 + 3, d), nn.LayerNorm(d), nn.GELU(), nn.Linear(d, d))

        self.frag_proj = nn.Sequential(
            nn.Linear(2 * d + FRAG_META_DIM + FRAG_OBS_DIM, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )
        self.mz_fourier = MassFourier(16)
        self.nl_fourier = MassFourier(16)
        self.peak_proj = nn.Sequential(
            nn.Linear(64 + 6 + PEAK_EXP_DIM, d),
            nn.LayerNorm(d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
        )

        self.xattn_layers = nn.ModuleList([BiCrossAttnLayer(d, cfg.n_heads, cfg.dropout) for _ in range(cfg.n_xattn_layers)])
        self.peak_diff_layers = (
            nn.ModuleList([PeakDiffSelfAttn(d, cfg.n_heads, cfg.dropout) for _ in range(cfg.n_xattn_layers)])
            if cfg.use_peak_diff_attn
            else None
        )
        self.pool_f = AttnPool(d)
        self.pool_p = AttnPool(d)

        self.cand_mlp = nn.Sequential(
            nn.LayerNorm(2 * d + 12),
            nn.Linear(2 * d + 12, d),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(d, d),
        )
        self.pair_head = nn.Linear(d, 1)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=cfg.n_heads,
            dim_feedforward=d * 2,
            dropout=cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.list_encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.n_list_layers, enable_nested_tensor=False)
        self.list_head = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, d // 2), nn.GELU(), nn.Linear(d // 2, 1))

    def encode_candidates(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode all flattened `(candidate, spectrum)` pairs -> `(h_cand (N, D), s_pair (N,))`."""
        h_a = self.atom_in(batch["atom_feat"])
        h_b = self.bond_in(batch["bond_feat"])
        for gnn in self.gnn_layers:
            h_a, h_b = gnn(h_a, h_b, batch["ea"], batch["eb"], batch["bond_mask"], batch["atom_mask"])

        ad = batch["adduct_ix"].clamp(0, self.cfg.n_adduct - 1)
        c_in = torch.cat(
            [
                self.ad_emb(ad),
                (batch["ce"].clamp(0.0, 200.0) / 100.0).unsqueeze(-1),
                batch["ion_mode"].unsqueeze(-1),
                (batch["prec"].clamp(0.0, 1500.0) / 1000.0).unsqueeze(-1),
            ],
            dim=-1,
        )
        cond = self.cond_mlp(c_in)  # (N, D)

        # Pool atom embeddings per subgraph via frag_masks (N, F, A) @ (N, A, D)
        fm_w = batch["frag_masks"]
        fm_den = fm_w.sum(dim=-1, keepdim=True).clamp(min=1.0)
        h_f_atom = torch.bmm(fm_w, h_a) / fm_den  # (N, F, D)

        # Pool cut-bond embeddings per subgraph via cut_b (N, F, 3)
        N, F_n, _ = batch["cut_b"].shape
        D = h_b.shape[-1]
        cb = batch["cut_b"]  # (N, F, 3)
        cb_valid = cb >= 0
        cb_safe = cb.clamp(min=0, max=max(h_b.shape[1] - 1, 0))
        hb_pad = h_b  # (N, B, D)
        cb_flat = cb_safe.view(N, F_n * 3).unsqueeze(-1).expand(N, F_n * 3, D)
        h_cb = hb_pad.gather(1, cb_flat).view(N, F_n, 3, D)
        h_cb = h_cb * cb_valid.unsqueeze(-1).to(h_cb.dtype)
        h_f_bond = h_cb.sum(dim=2) / cb_valid.sum(dim=2, keepdim=True).clamp(min=1).to(h_cb.dtype)

        f_in = torch.cat([h_f_atom, h_f_bond, batch["frag_meta"], batch["frag_obs"]], dim=-1)
        f_tok = self.frag_proj(f_in) + cond.unsqueeze(1)

        p_in = torch.cat(
            [self.mz_fourier(batch["pk_mz"]), self.nl_fourier(batch["pk_nl"]), batch["pk_base"], batch["pk_exp"]],
            dim=-1,
        )
        p_tok = self.peak_proj(p_in) + cond.unsqueeze(1)

        f_pad = ~batch["frag_mask"]
        p_pad = ~batch["pk_mask"]
        for li, xa in enumerate(self.xattn_layers):
            if self.peak_diff_layers is not None:
                p_tok = self.peak_diff_layers[li](p_tok, batch["pk_mz"], p_pad)
            f_tok, p_tok = xa(f_tok, p_tok, f_pad, p_pad)

        pf = self.pool_f(f_tok, batch["frag_mask"])
        pp = self.pool_p(p_tok, batch["pk_mask"])
        h_cand = self.cand_mlp(torch.cat([pf, pp, batch["g_stats"]], dim=-1))
        s_pair = self.pair_head(h_cand).squeeze(-1)
        return h_cand, s_pair

    def score_listwise(
        self,
        h_group: torch.Tensor,
        s_pair_group: torch.Tensor,
        group_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run 2-layer Listwise Isomer SetTransformer across `(G, K, D)` competing same-formula isomers."""
        gm = group_mask
        # Mean-center candidate representations inside each isomer group to sharpen contrasts!
        cnt = gm.sum(dim=1, keepdim=True).clamp(min=1).to(h_group.dtype).unsqueeze(-1)
        mu = (h_group * gm.unsqueeze(-1).to(h_group.dtype)).sum(dim=1, keepdim=True) / cnt
        h_rel = h_group - mu
        h_ctx = self.list_encoder(h_rel, src_key_padding_mask=~gm)
        s_list = self.list_head(torch.cat([h_ctx, h_rel], dim=-1)).squeeze(-1)
        s_total = s_pair_group + s_list
        s_pair_out = s_pair_group.masked_fill(~gm, -1e4)
        s_total_out = s_total.masked_fill(~gm, -1e4)
        return s_pair_out, s_total_out

    def forward(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        h_cand, s_pair = self.encode_candidates(batch)
        gmap = batch["group_map"]  # (G, K)
        gmask = batch["group_mask"]  # (G, K)
        G, K = gmap.shape
        D = h_cand.shape[-1]
        safe_idx = gmap.clamp(min=0)
        h_grp = h_cand[safe_idx.view(-1)].view(G, K, D) * gmask.unsqueeze(-1).to(h_cand.dtype)
        sp_grp = s_pair[safe_idx.view(-1)].view(G, K) * gmask.to(s_pair.dtype)
        return self.score_listwise(h_grp, sp_grp, gmask)


def save_crossphys_ckpt(model: IsomerCrossPhysNet, out_path: Path, extra: Optional[dict] = None) -> None:
    sd = {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in model.state_dict().items()}
    payload = dict(arch="isomer_crossphys_optA", cfg=asdict(model.cfg), state_dict=sd)
    if extra:
        payload.update(extra)
    torch.save(payload, out_path)


def load_crossphys_ckpt(path: Path, device: torch.device) -> IsomerCrossPhysNet:
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    cfg = CrossPhysConfig(**ck["cfg"])
    net = IsomerCrossPhysNet(cfg)
    sd = {k: v.float() if v.is_floating_point() else v for k, v in ck["state_dict"].items()}
    net.load_state_dict(sd, strict=True)
    return net.to(device).eval()


if __name__ == "__main__":
    # Fast self-test on synthetic real-RDKit same-formula isomers
    from lm.c2ms_v3_physics import extract_c2ms_v3_graph

    smis = [
        "COc1ccc2c(=O)cc(-c3ccccc3)oc2c1",
        "COc1cccc2c(=O)cc(-c3ccccc3)oc12",
        "O=c1cc(-c2ccc(OC)cc2)oc2ccccc12",
    ]
    gs = [extract_c2ms_v3_graph(s) for s in smis]
    pmz = np.array([151.039, 167.034, 211.075, 237.055, 253.086], dtype=np.float64)
    prel = np.array([0.4, 1.0, 0.25, 0.6, 0.8], dtype=np.float64)
    psq = np.sqrt(prel)
    grp = [build_cand_spec_item(g, pmz, prel, psq, 253.086, 1, 30.0, 1.0) for g in gs]
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    batch = collate_crossphys_groups([grp], dev)
    net = IsomerCrossPhysNet().to(dev)
    sp, st = net(batch)
    n_p = sum(p.numel() for p in net.parameters())
    print(f"[SELF-TEST OK] params={n_p/1e6:.2f}M ({n_p*2/1e6:.1f} MB fp16) sp={sp.shape} st={st.shape} vals={st[0].detach().cpu().tolist()}")
