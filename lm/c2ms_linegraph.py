"""Dual-Stream Primal-Atom + Bond Line-Graph Forward MS/MS Simulator (DualLineGraphC2MSNet).

Phase 13 Todo 1 (exp18_dual_linegraph_c2ms_and_cycle_promotion):
  - Synthesizes GLACIER (arXiv:2606.29161) single-pass dynamic subgraph pooling + Stage 2
    hard-isomer contrastive fine-tuning, DualLGD (arXiv:2605.07048) primal-atom + bond
    line-graph incidence cross-attention + global FiLM conditioning, FOAM (arXiv:2602.07709)
    dynamic Spectral Entropy weighting, and FRIGID (arXiv:2604.16648) cycle-consistent
    hallucinated-peak penalization.
  - Strictly purely generative / first-principles physics: trained 100% on leak-free
    competition train.parquet spectra (zero external molecule databases, LIB_WEIGHT = 0.0).

Standalone Colab training usage:
  python -m lm.c2ms_linegraph --train \
      --data /content/ws/s2s_data \
      --out /content/results/c2ms_exp18 \
      --epochs 6 --stage2_steps 1600

Local self-test usage:
  .venv/bin/python3 -m lm.c2ms_linegraph --self_test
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
from dataclasses import dataclass, asdict
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numba import njit
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.Descriptors import ExactMolWt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

RDLogger.DisableLog("rdApp.*")


def log(*a: Any) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ==============================================================================
# 1. Exact Monoisotopic Constants, Adduct Carriers & Chemistry Tables
# ==============================================================================
_PT = Chem.GetPeriodicTable()

_AMU: Dict[str, float] = {
    "C": 12.0,
    "H": 1.00782503207,
    "N": 14.0030740048,
    "O": 15.9949146196,
    "P": 30.97376163,
    "S": 31.97207100,
    "F": 18.99840322,
    "Cl": 34.96885268,
    "Br": 78.9183371,
    "I": 126.904473,
    "Na": 22.9897692809,
    "K": 38.96370668,
    "Si": 27.9769265325,
    "B": 11.0093054,
    "Se": 79.9165213,
}
_H_MASS = 1.00782503207
_E_MASS = 0.00054857990
_PROTON = _H_MASS - _E_MASS
_NH4_ION = _AMU["N"] + 4.0 * _H_MASS - _E_MASS
_NA_ION = _AMU["Na"] - _E_MASS
_K_ION = _AMU["K"] - _E_MASS
_CL_ION = _AMU["Cl"] + _E_MASS
_HCOO_ION = _AMU["C"] + _H_MASS + 2.0 * _AMU["O"] + _E_MASS  # +HCOO- = +44.998203 Da

C2MS_H_SHIFTS = np.array([-3, -2, -1, 0, 1, 2, 3], dtype=np.int16)
N_H_SHIFTS = len(C2MS_H_SHIFTS)  # 7
MAX_CARRIERS = 2

# Common precursor neutral losses: (nl_id, exact_mass_loss, req_C, req_H, req_N, req_O)
PRECURSOR_NEUTRAL_LOSSES = (
    (1, 18.010564684, 0, 2, 0, 1),   # -H2O
    (2, 36.021129368, 0, 4, 0, 2),   # -2H2O
    (3, 27.994914620, 1, 0, 0, 1),   # -CO
    (4, 43.989829239, 1, 0, 0, 2),   # -CO2
    (5, 17.026549101, 0, 3, 1, 0),   # -NH3
    (6, 46.005479304, 1, 2, 0, 2),   # -CH2O2 (formic acid)
)

C2MS_ADDUCT_VOCAB = (
    "[M+H]+",
    "[M-H]-",
    "[M+Na]+",
    "[M+NH4]+",
    "[M+K]+",
    "[M+Cl]-",
    "[M+CH2O2-H]-",
    "[M-H2O+H]+",
    "[M-2H2O+H]+",
    "[M-H2O-H]-",
    "[M+FA-H]-",
    "OTHER_POS",
    "OTHER_NEG",
)
ADDUCT_TO_ID = {a: i for i, a in enumerate(C2MS_ADDUCT_VOCAB)}

_ELEM_LIST = (6, 7, 8, 16, 15, 9, 17, 35, 53, 14, 5, 34)
_ELEM_TO_IDX = {z: i for i, z in enumerate(_ELEM_LIST)}
_PAULING_EN = {
    1: 2.20, 5: 2.04, 6: 2.55, 7: 3.04, 8: 3.44, 9: 3.98,
    11: 0.93, 14: 1.90, 15: 2.19, 16: 2.58, 17: 3.16,
    19: 0.82, 34: 2.55, 35: 2.96, 53: 2.66,
}

ATOM_FEAT_DIM = 44
BOND_FEAT_DIM = 20
FRAG_META_DIM = 8


def get_c2ms_adduct_info(adduct_s: str, ion_mode: float) -> Tuple[int, Tuple[float, float], Tuple[int, int], Tuple[bool, bool]]:
    """Returns (adduct_id, (c0_mass, c1_mass), (c0_h_delta, c1_h_delta), (c0_valid, c1_valid)).

    c_h_delta is the net hydrogen count added by the charge carrier before H-shift delta,
    used to enforce exact physical feasibility: frag_hs + c_h_delta + shift >= 0.
    """
    s = str(adduct_s).strip() if adduct_s is not None else ""
    aid = ADDUCT_TO_ID.get(s, -1)
    if s in ("[M+H]+", "[M-H2O+H]+", "[M-2H2O+H]+"):
        return (aid if aid >= 0 else 0), (_PROTON, 0.0), (1, 0), (True, False)
    if s == "[M+Na]+" or "Na" in s:
        return (aid if aid >= 0 else 2), (_PROTON, _NA_ION), (1, 0), (True, True)
    if s == "[M+NH4]+" or "NH4" in s:
        return (aid if aid >= 0 else 3), (_PROTON, _NH4_ION), (1, 4), (True, True)
    if s == "[M+K]+" or "K" in s:
        return (aid if aid >= 0 else 4), (_PROTON, _K_ION), (1, 0), (True, True)
    if s in ("[M-H]-", "[M-H2O-H]-"):
        return (aid if aid >= 0 else 1), (-_PROTON, 0.0), (-1, 0), (True, False)
    if s == "[M+Cl]-" or ("Cl" in s and s.endswith("-")):
        return (aid if aid >= 0 else 5), (-_PROTON, _CL_ION), (-1, 0), (True, True)
    if s in ("[M+CH2O2-H]-", "[M+FA-H]-") or "CH2O2" in s or "FA" in s:
        return (aid if aid >= 0 else 6), (-_PROTON, _HCOO_ION), (-1, 1), (True, True)
    if s.endswith("-") or (not s.endswith("+") and float(ion_mode) <= 0.0):
        return ADDUCT_TO_ID["OTHER_NEG"], (-_PROTON, 0.0), (-1, 0), (True, False)
    return ADDUCT_TO_ID["OTHER_POS"], (_PROTON, 0.0), (1, 0), (True, False)


# ==============================================================================
# 2. Fast @njit Structural Matrices & 0/1/2-Bond Connected Subgraph Enumerator
# ==============================================================================
@njit(cache=True, nogil=True)
def _njit_floyd_warshall_and_linegraph(
    n_atoms: int,
    ea: np.ndarray,
    eb: np.ndarray,
    bond_ring_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Computes atom shortest-path distances [N, N] (0..8, 9=unreached) and bond line-graph motifs [B, B] (0..5)."""
    dist = np.full((n_atoms, n_atoms), 9, dtype=np.uint8)
    for i in range(n_atoms):
        dist[i, i] = 0
    nb = ea.shape[0]
    for e in range(nb):
        u = ea[e]
        v = eb[e]
        dist[u, v] = 1
        dist[v, u] = 1
    for k in range(n_atoms):
        for i in range(n_atoms):
            dik = dist[i, k]
            if dik >= 9:
                continue
            for j in range(n_atoms):
                cand = dik + dist[k, j]
                if cand < dist[i, j]:
                    dist[i, j] = cand if cand <= 8 else 8

    bmotif = np.full((nb, nb), 5, dtype=np.uint8)
    for i in range(nb):
        bmotif[i, i] = 0
        u1, v1 = ea[i], eb[i]
        rm1 = bond_ring_mask[i]
        for j in range(i + 1, nb):
            u2, v2 = ea[j], eb[j]
            if u1 == u2 or u1 == v2 or v1 == u2 or v1 == v2:
                m = np.uint8(1)  # shared atom (angle in L(G))
            else:
                d_min = dist[u1, u2]
                if dist[u1, v2] < d_min:
                    d_min = dist[u1, v2]
                if dist[v1, u2] < d_min:
                    d_min = dist[v1, u2]
                if dist[v1, v2] < d_min:
                    d_min = dist[v1, v2]
                if d_min == 1:
                    m = np.uint8(2)  # 2-hop dihedral in L(G)
                elif (rm1 & bond_ring_mask[j]) != 0:
                    m = np.uint8(3)  # same ring (e.g. para/meta ring bonds for retro-DA!)
                elif d_min == 2:
                    m = np.uint8(4)  # 3-hop
                else:
                    m = np.uint8(5)  # distant
            bmotif[i, j] = m
            bmotif[j, i] = m
    return dist, bmotif


@njit(cache=True, nogil=True)
def _uf_root(parent: np.ndarray, x: int) -> int:
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


@njit(cache=True, nogil=True)
def _njit_enumerate_c2ms_subgraphs(
    n_atoms: int,
    atom_w: np.ndarray,
    atom_hs: np.ndarray,
    ea: np.ndarray,
    eb: np.ndarray,
    is_in_ring: np.ndarray,
    bond_lability: np.ndarray,
    max_frags: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Enumerates unique 0/1/2-bond connected subgraphs using the exact bridge/cycle cut theorem.

    Returns:
      masks_bool: [F, n_atoms] bool
      cut_b1:     [F] int16
      cut_b2:     [F] int16
      n_broken:   [F] uint8
      is_ring_c:  [F] uint8
      frag_mass:  [F] float64
      frag_hs:    [F] int16
    """
    nb = ea.shape[0]
    bridges = np.empty(nb, dtype=np.int32)
    rings = np.empty(nb, dtype=np.int32)
    n_br = 0
    n_rg = 0
    for e in range(nb):
        if is_in_ring[e]:
            rings[n_rg] = e
            n_rg += 1
        else:
            bridges[n_br] = e
            n_br += 1

    # Estimate upper bound capacity before deduplication
    cap = 2 + 2 * n_br + (n_br * (n_br - 1)) // 2 + n_rg * (n_rg - 1)
    if cap < 16:
        cap = 16

    lo_arr = np.empty(cap, dtype=np.uint64)
    hi_arr = np.empty(cap, dtype=np.uint64)
    b1_arr = np.empty(cap, dtype=np.int16)
    b2_arr = np.empty(cap, dtype=np.int16)
    nb_arr = np.empty(cap, dtype=np.uint8)
    rc_arr = np.empty(cap, dtype=np.uint8)
    pr_arr = np.empty(cap, dtype=np.float32)

    parent = np.empty(n_atoms, dtype=np.int32)
    comp_lo = np.empty(n_atoms, dtype=np.uint64)
    comp_hi = np.empty(n_atoms, dtype=np.uint64)

    # Base connected components count
    for a in range(n_atoms):
        parent[a] = a
    base_ncomp = n_atoms
    for e in range(nb):
        ra = _uf_root(parent, ea[e])
        rb = _uf_root(parent, eb[e])
        if ra != rb:
            parent[ra] = rb
            base_ncomp -= 1

    # Intact molecule (f = 0)
    full_lo = np.uint64(0)
    full_hi = np.uint64(0)
    for a in range(n_atoms):
        if a < 64:
            full_lo |= np.uint64(1) << np.uint64(a)
        elif a < 128:
            full_hi |= np.uint64(1) << np.uint64(a - 64)

    cnt = 0
    lo_arr[cnt] = full_lo
    hi_arr[cnt] = full_hi
    b1_arr[cnt] = -1
    b2_arr[cnt] = -1
    nb_arr[cnt] = 0
    rc_arr[cnt] = 0
    pr_arr[cnt] = 100.0
    cnt += 1

    # k = 1: bridge cuts
    for idx_i in range(n_br):
        e1 = bridges[idx_i]
        for a in range(n_atoms):
            parent[a] = a
            comp_lo[a] = np.uint64(0)
            comp_hi[a] = np.uint64(0)
        for e in range(nb):
            if e == e1:
                continue
            ra = _uf_root(parent, ea[e])
            rb = _uf_root(parent, eb[e])
            if ra != rb:
                parent[ra] = rb
        for a in range(n_atoms):
            r = _uf_root(parent, a)
            if a < 64:
                comp_lo[r] |= np.uint64(1) << np.uint64(a)
            elif a < 128:
                comp_hi[r] |= np.uint64(1) << np.uint64(a - 64)
        for a in range(n_atoms):
            if parent[a] == a and (comp_lo[a] != full_lo or comp_hi[a] != full_hi):
                if cnt < cap:
                    lo_arr[cnt] = comp_lo[a]
                    hi_arr[cnt] = comp_hi[a]
                    b1_arr[cnt] = np.int16(e1)
                    b2_arr[cnt] = np.int16(-1)
                    nb_arr[cnt] = 1
                    rc_arr[cnt] = 0
                    pr_arr[cnt] = 50.0 + bond_lability[e1]
                    cnt += 1

    # k = 2 (same-ring / cycle-pair cuts)
    for idx_i in range(n_rg):
        e1 = rings[idx_i]
        for idx_j in range(idx_i + 1, n_rg):
            e2 = rings[idx_j]
            for a in range(n_atoms):
                parent[a] = a
            ncomp = n_atoms
            for e in range(nb):
                if e == e1 or e == e2:
                    continue
                ra = _uf_root(parent, ea[e])
                rb = _uf_root(parent, eb[e])
                if ra != rb:
                    parent[ra] = rb
                    ncomp -= 1
            if ncomp <= base_ncomp:
                continue
            for a in range(n_atoms):
                comp_lo[a] = np.uint64(0)
                comp_hi[a] = np.uint64(0)
            for a in range(n_atoms):
                r = _uf_root(parent, a)
                if a < 64:
                    comp_lo[r] |= np.uint64(1) << np.uint64(a)
                elif a < 128:
                    comp_hi[r] |= np.uint64(1) << np.uint64(a - 64)
            prio = 25.0 + 0.5 * (bond_lability[e1] + bond_lability[e2])
            for a in range(n_atoms):
                if parent[a] == a and (comp_lo[a] != full_lo or comp_hi[a] != full_hi):
                    if cnt < cap:
                        lo_arr[cnt] = comp_lo[a]
                        hi_arr[cnt] = comp_hi[a]
                        b1_arr[cnt] = np.int16(e1)
                        b2_arr[cnt] = np.int16(e2)
                        nb_arr[cnt] = 2
                        rc_arr[cnt] = 1
                        pr_arr[cnt] = prio
                        cnt += 1

    # k = 2 (bridge + bridge: strictly the internal middle component incident to both e1 and e2)
    for idx_i in range(n_br):
        e1 = bridges[idx_i]
        u1, v1 = ea[e1], eb[e1]
        for idx_j in range(idx_i + 1, n_br):
            e2 = bridges[idx_j]
            u2, v2 = ea[e2], eb[e2]
            for a in range(n_atoms):
                parent[a] = a
            for e in range(nb):
                if e == e1 or e == e2:
                    continue
                ra = _uf_root(parent, ea[e])
                rb = _uf_root(parent, eb[e])
                if ra != rb:
                    parent[ra] = rb
            r_u1 = _uf_root(parent, u1)
            r_v1 = _uf_root(parent, v1)
            r_u2 = _uf_root(parent, u2)
            r_v2 = _uf_root(parent, v2)
            # Find unique middle component root shared between {r_u1, r_v1} and {r_u2, r_v2}
            mid_r = -1
            if r_u1 == r_u2 or r_u1 == r_v2:
                mid_r = r_u1
            elif r_v1 == r_u2 or r_v1 == r_v2:
                mid_r = r_v1
            if mid_r >= 0:
                mlo = np.uint64(0)
                mhi = np.uint64(0)
                for a in range(n_atoms):
                    if _uf_root(parent, a) == mid_r:
                        if a < 64:
                            mlo |= np.uint64(1) << np.uint64(a)
                        elif a < 128:
                            mhi |= np.uint64(1) << np.uint64(a - 64)
                if (mlo != 0 or mhi != 0) and cnt < cap:
                    lo_arr[cnt] = mlo
                    hi_arr[cnt] = mhi
                    b1_arr[cnt] = np.int16(e1)
                    b2_arr[cnt] = np.int16(e2)
                    nb_arr[cnt] = 2
                    rc_arr[cnt] = 0
                    pr_arr[cnt] = 10.0 + 0.5 * (bond_lability[e1] + bond_lability[e2])
                    cnt += 1

    # Deduplicate (lo, hi) keeping highest priority (k=0 > k=1 > k=2_ring > k=2_bridge, higher lability)
    order = np.argsort(-pr_arr[:cnt])
    u_lo = np.empty(max_frags, dtype=np.uint64)
    u_hi = np.empty(max_frags, dtype=np.uint64)
    u_b1 = np.empty(max_frags, dtype=np.int16)
    u_b2 = np.empty(max_frags, dtype=np.int16)
    u_nb = np.empty(max_frags, dtype=np.uint8)
    u_rc = np.empty(max_frags, dtype=np.uint8)
    n_uniq = 0

    for oi in range(cnt):
        idx = order[oi]
        clo = lo_arr[idx]
        chi = hi_arr[idx]
        dup = False
        for k in range(n_uniq):
            if u_lo[k] == clo and u_hi[k] == chi:
                dup = True
                break
        if not dup:
            u_lo[n_uniq] = clo
            u_hi[n_uniq] = chi
            u_b1[n_uniq] = b1_arr[idx]
            u_b2[n_uniq] = b2_arr[idx]
            u_nb[n_uniq] = nb_arr[idx]
            u_rc[n_uniq] = rc_arr[idx]
            n_uniq += 1
            if n_uniq >= max_frags:
                break

    masks_bool = np.zeros((n_uniq, n_atoms), dtype=np.bool_)
    frag_mass = np.zeros(n_uniq, dtype=np.float64)
    frag_hs = np.zeros(n_uniq, dtype=np.int16)

    for k in range(n_uniq):
        clo = u_lo[k]
        chi = u_hi[k]
        m_acc = 0.0
        h_acc = 0
        for a in range(n_atoms):
            present = False
            if a < 64:
                present = ((clo >> np.uint64(a)) & np.uint64(1)) != 0
            elif a < 128:
                present = ((chi >> np.uint64(a - 64)) & np.uint64(1)) != 0
            if present:
                masks_bool[k, a] = True
                m_acc += atom_w[a]
                h_acc += int(atom_hs[a])
        frag_mass[k] = m_acc
        frag_hs[k] = np.int16(h_acc)

    return (
        masks_bool,
        u_b1[:n_uniq],
        u_b2[:n_uniq],
        u_nb[:n_uniq],
        u_rc[:n_uniq],
        frag_mass,
        frag_hs,
    )


# ==============================================================================
# 3. Compact Graph Extraction & Packing
# ==============================================================================
def extract_c2ms_graph(
    smi: str,
    max_atoms: int = 112,
    max_bonds: int = 128,
    max_frags: int = 320,
) -> Optional[Dict[str, Any]]:
    """Extracts compact primal atom graph, bond line-graph, and 0/1/2-bond subgraphs for SMILES."""
    if not smi or not isinstance(smi, str):
        return None
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        n_atoms = mol.GetNumAtoms()
        n_bonds = mol.GetNumBonds()
        if n_atoms <= 0 or n_atoms > max_atoms or n_bonds > max_bonds:
            return None
    except Exception:
        return None

    ri = mol.GetRingInfo()
    atom_rings = ri.AtomRings()
    bond_rings = ri.BondRings()

    atom_ring_cnt = [0] * n_atoms
    atom_ring_sizes: List[set] = [set() for _ in range(n_atoms)]
    for ar in atom_rings:
        sz = len(ar)
        for a_idx in ar:
            atom_ring_cnt[a_idx] += 1
            atom_ring_sizes[a_idx].add(sz)

    bond_ring_cnt = [0] * max(n_bonds, 1)
    bond_ring_sizes: List[set] = [set() for _ in range(max(n_bonds, 1))]
    bond_ring_bitmask = np.zeros(n_bonds, dtype=np.uint64)
    for r_id, br in enumerate(bond_rings[:62]):
        sz = len(br)
        bit = np.uint64(1) << np.uint64(r_id)
        for b_idx in br:
            bond_ring_cnt[b_idx] += 1
            bond_ring_sizes[b_idx].add(sz)
            bond_ring_bitmask[b_idx] |= bit

    # Detect carbonyl-like carbons (C double-bonded to O, N, or S) for alpha-cleavage & amide/ester features
    is_carbonyl_c = [False] * n_atoms
    is_pi_atom = [False] * n_atoms
    elem_counts = {6: 0, 1: 0, 7: 0, 8: 0}

    atom_feat = np.zeros((n_atoms, ATOM_FEAT_DIM), dtype=np.float32)
    atom_w = np.empty(n_atoms, dtype=np.float64)
    atom_hs = np.empty(n_atoms, dtype=np.int16)

    for a in mol.GetAtoms():
        idx = a.GetIdx()
        z = a.GetAtomicNum()
        sym = a.GetSymbol()
        nhs = int(a.GetTotalNumHs())
        deg = min(int(a.GetDegree()), 5)
        fc = int(a.GetFormalCharge())
        hyb = a.GetHybridization()
        arom = bool(a.GetIsAromatic())

        if z in elem_counts:
            elem_counts[z] += 1
        elem_counts[1] += nhs

        am = _AMU.get(sym)
        if am is None:
            am = float(_PT.GetMostCommonIsotopeMass(sym))
        atom_w[idx] = am + nhs * _H_MASS
        atom_hs[idx] = nhs

        if arom or hyb in (Chem.HybridizationType.SP2, Chem.HybridizationType.SP):
            is_pi_atom[idx] = True
        if z == 6:
            for b in a.GetBonds():
                if b.GetBondType() == Chem.BondType.DOUBLE:
                    oth = b.GetOtherAtom(a).GetAtomicNum()
                    if oth in (7, 8, 16):
                        is_carbonyl_c[idx] = True
                        break

        # 0..12: element one-hot (13)
        e_pos = _ELEM_TO_IDX.get(z, 12)
        atom_feat[idx, e_pos] = 1.0
        # 13..18: degree 0..5 (6)
        atom_feat[idx, 13 + deg] = 1.0
        # 19..23: total Hs 0..4+ (5)
        atom_feat[idx, 19 + min(nhs, 4)] = 1.0
        # 24..27: formal charge -1, 0, +1, other (4)
        fc_pos = 0 if fc == -1 else (1 if fc == 0 else (2 if fc == 1 else 3))
        atom_feat[idx, 24 + fc_pos] = 1.0
        # 28..32: hybridization (5)
        if hyb == Chem.HybridizationType.SP:
            atom_feat[idx, 28] = 1.0
        elif hyb == Chem.HybridizationType.SP2:
            atom_feat[idx, 29] = 1.0
        elif hyb == Chem.HybridizationType.SP3:
            atom_feat[idx, 30] = 1.0
        elif hyb in (Chem.HybridizationType.SP3D, Chem.HybridizationType.SP3D2):
            atom_feat[idx, 31] = 1.0
        else:
            atom_feat[idx, 32] = 1.0
        # 33..43: structural & electronic scalars (11)
        rs = atom_ring_sizes[idx]
        atom_feat[idx, 33] = 1.0 if arom else 0.0
        atom_feat[idx, 34] = 1.0 if a.IsInRing() else 0.0
        atom_feat[idx, 35] = 1.0 if 3 in rs else 0.0
        atom_feat[idx, 36] = 1.0 if 4 in rs else 0.0
        atom_feat[idx, 37] = 1.0 if 5 in rs else 0.0
        atom_feat[idx, 38] = 1.0 if 6 in rs else 0.0
        atom_feat[idx, 39] = 1.0 if any(s >= 7 for s in rs) else 0.0
        atom_feat[idx, 40] = 1.0 if atom_ring_cnt[idx] >= 2 else 0.0
        atom_feat[idx, 41] = 1.0 if a.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED else 0.0
        atom_feat[idx, 42] = float(am) / 100.0
        atom_feat[idx, 43] = float(_PAULING_EN.get(z, 2.2)) / 4.0

    ea = np.empty(n_bonds, dtype=np.int32)
    eb = np.empty(n_bonds, dtype=np.int32)
    is_in_ring = np.zeros(n_bonds, dtype=np.bool_)
    bond_feat = np.zeros((max(n_bonds, 1), BOND_FEAT_DIM), dtype=np.float32)
    bond_lability = np.zeros(n_bonds, dtype=np.float32)

    for b in mol.GetBonds():
        bi = b.GetIdx()
        u = b.GetBeginAtomIdx()
        v = b.GetEndAtomIdx()
        ea[bi] = u
        eb[bi] = v
        au = mol.GetAtomWithIdx(u)
        av = mol.GetAtomWithIdx(v)
        zu, zv = au.GetAtomicNum(), av.GetAtomicNum()
        bt = b.GetBondType()
        in_r = bool(b.IsInRing())
        is_in_ring[bi] = in_r
        rs = bond_ring_sizes[bi]

        if bt == Chem.BondType.SINGLE:
            bond_feat[bi, 0] = 1.0
        elif bt == Chem.BondType.DOUBLE:
            bond_feat[bi, 1] = 1.0
        elif bt == Chem.BondType.TRIPLE:
            bond_feat[bi, 2] = 1.0
        elif bt == Chem.BondType.AROMATIC:
            bond_feat[bi, 3] = 1.0

        conj = bool(b.GetIsConjugated())
        bond_feat[bi, 4] = 1.0 if conj else 0.0
        bond_feat[bi, 5] = 1.0 if in_r else 0.0
        bond_feat[bi, 6] = 0.0 if in_r else 1.0
        bond_feat[bi, 7] = 1.0 if (3 in rs or 4 in rs) else 0.0
        bond_feat[bi, 8] = 1.0 if 5 in rs else 0.0
        bond_feat[bi, 9] = 1.0 if 6 in rs else 0.0
        bond_feat[bi, 10] = 1.0 if any(s >= 7 for s in rs) else 0.0
        bond_feat[bi, 11] = 1.0 if bond_ring_cnt[bi] >= 2 else 0.0

        is_het = (zu != 6) or (zv != 6)
        is_cx_single = (bt == Chem.BondType.SINGLE) and ((zu == 6) != (zv == 6))
        is_amide_ester = (
            bt == Chem.BondType.SINGLE
            and ((is_carbonyl_c[u] and zv in (7, 8, 16)) or (is_carbonyl_c[v] and zu in (7, 8, 16)))
        )
        is_alpha_co = (bt == Chem.BondType.SINGLE) and (is_carbonyl_c[u] or is_carbonyl_c[v])
        is_allyl_benzyl = (bt == Chem.BondType.SINGLE and not in_r) and (is_pi_atom[u] or is_pi_atom[v])
        h_sum = float(atom_hs[u] + atom_hs[v]) / 6.0
        en_diff = abs(_PAULING_EN.get(zu, 2.2) - _PAULING_EN.get(zv, 2.2)) / 2.0

        bond_feat[bi, 12] = 1.0 if is_het else 0.0
        bond_feat[bi, 13] = 1.0 if is_cx_single else 0.0
        bond_feat[bi, 14] = 1.0 if is_alpha_co else 0.0
        bond_feat[bi, 15] = 1.0 if is_amide_ester else 0.0
        bond_feat[bi, 16] = 1.0 if is_allyl_benzyl else 0.0
        bond_feat[bi, 17] = h_sum
        bond_feat[bi, 18] = en_diff
        bond_feat[bi, 19] = 1.0 if (not in_r and bt == Chem.BondType.SINGLE and au.GetDegree() > 1 and av.GetDegree() > 1) else 0.0

        bond_lability[bi] = (
            (3.0 if is_amide_ester else 0.0)
            + (2.0 if is_cx_single else 0.0)
            + (1.5 if is_alpha_co else 0.0)
            + (1.2 if is_allyl_benzyl else 0.0)
            + en_diff
        )

    if n_bonds > 0:
        atom_dist, bond_motif = _njit_floyd_warshall_and_linegraph(n_atoms, ea, eb, bond_ring_bitmask)
    else:
        atom_dist = np.zeros((n_atoms, n_atoms), dtype=np.uint8)
        bond_motif = np.zeros((1, 1), dtype=np.uint8)

    # Reserve up to 6 slots for valid precursor neutral-loss virtual subgraphs
    valid_nls = []
    total_mass = float(atom_w.sum())
    total_hs = int(atom_hs.sum())
    for nl_id, nl_m, rc, rh, rn, ro in PRECURSOR_NEUTRAL_LOSSES:
        if (
            total_mass - nl_m >= 30.0
            and elem_counts[6] >= rc
            and elem_counts[1] >= rh
            and elem_counts[7] >= rn
            and elem_counts[8] >= ro
        ):
            valid_nls.append((nl_id, nl_m, rh))

    sub_budget = max(16, max_frags - len(valid_nls))
    if n_bonds > 0:
        (
            masks_bool,
            cut_b1,
            cut_b2,
            n_broken,
            is_ring_c,
            frag_mass,
            frag_hs,
        ) = _njit_enumerate_c2ms_subgraphs(
            n_atoms, atom_w, atom_hs, ea, eb, is_in_ring, bond_lability, sub_budget
        )
    else:
        masks_bool = np.ones((1, n_atoms), dtype=np.bool_)
        cut_b1 = np.array([-1], dtype=np.int16)
        cut_b2 = np.array([-1], dtype=np.int16)
        n_broken = np.array([0], dtype=np.uint8)
        is_ring_c = np.array([0], dtype=np.uint8)
        frag_mass = np.array([total_mass], dtype=np.float64)
        frag_hs = np.array([total_hs], dtype=np.int16)

    n_sub = masks_bool.shape[0]
    nl_type = np.zeros(n_sub + len(valid_nls), dtype=np.uint8)

    if valid_nls:
        nl_masks = np.ones((len(valid_nls), n_atoms), dtype=np.bool_)
        nl_b1 = np.full(len(valid_nls), -1, dtype=np.int16)
        nl_b2 = np.full(len(valid_nls), -1, dtype=np.int16)
        nl_nb = np.zeros(len(valid_nls), dtype=np.uint8)
        nl_rc = np.zeros(len(valid_nls), dtype=np.uint8)
        nl_mass = np.array([total_mass - x[1] for x in valid_nls], dtype=np.float64)
        nl_hs = np.array([max(0, total_hs - x[2]) for x in valid_nls], dtype=np.int16)
        for idx_nl, x in enumerate(valid_nls):
            nl_type[n_sub + idx_nl] = np.uint8(x[0])

        masks_bool = np.concatenate([masks_bool, nl_masks], axis=0)
        cut_b1 = np.concatenate([cut_b1, nl_b1], axis=0)
        cut_b2 = np.concatenate([cut_b2, nl_b2], axis=0)
        n_broken = np.concatenate([n_broken, nl_nb], axis=0)
        is_ring_c = np.concatenate([is_ring_c, nl_rc], axis=0)
        frag_mass = np.concatenate([frag_mass, nl_mass], axis=0)
        frag_hs = np.concatenate([frag_hs, nl_hs], axis=0)

    n_frags = masks_bool.shape[0]
    atom_cnts = masks_bool.sum(axis=1).astype(np.float32)
    frag_meta = np.zeros((n_frags, FRAG_META_DIM), dtype=np.float32)
    frag_meta[:, 0] = (n_broken == 0).astype(np.float32)
    frag_meta[:, 1] = (n_broken == 1).astype(np.float32)
    frag_meta[:, 2] = (n_broken == 2).astype(np.float32)
    frag_meta[:, 3] = is_ring_c.astype(np.float32)
    frag_meta[:, 4] = (nl_type > 0).astype(np.float32)
    frag_meta[:, 5] = (frag_mass / max(total_mass, 1.0)).astype(np.float32)
    frag_meta[:, 6] = atom_cnts / max(float(n_atoms), 1.0)
    frag_meta[:, 7] = frag_hs.astype(np.float32) / np.maximum(atom_cnts * 2.0, 1.0)

    # Update bridge min_side_frac in bond_feat[:, 19] -> enrich with exact mass split ratio on k=1 cuts
    # (Already populated rotatable single bridge flag in col 19; keep clean & compact)
    packed_masks = np.packbits(masks_bool, axis=1)

    return {
        "n_atoms": np.int16(n_atoms),
        "n_bonds": np.int16(n_bonds),
        "n_frags": np.int16(n_frags),
        "total_mass": float(total_mass),
        "formula": rdMolDescriptors.CalcMolFormula(mol),
        "atom_feat": atom_feat.astype(np.float16),
        "bond_feat": bond_feat.astype(np.float16),
        "ea": ea.astype(np.int16) if n_bonds > 0 else np.zeros(1, dtype=np.int16),
        "eb": eb.astype(np.int16) if n_bonds > 0 else np.zeros(1, dtype=np.int16),
        "atom_dist": atom_dist,
        "bond_motif": bond_motif,
        "packed_masks": packed_masks,
        "cut_b1": cut_b1,
        "cut_b2": cut_b2,
        "nl_type": nl_type,
        "is_sub": (n_broken >= 1),
        "frag_meta": frag_meta.astype(np.float16),
        "frag_mass": frag_mass,  # kept in exact float64!
        "frag_hs": frag_hs,
    }


# ==============================================================================
# 4. DualLineGraphC2MSNet PyTorch Architecture
# ==============================================================================
class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, mult: float = 2.67, dropout: float = 0.05):
        super().__init__()
        hidden = int(round(d_model * mult / 32)) * 32
        self.w12 = nn.Linear(d_model, 2 * hidden)
        self.w3 = nn.Linear(hidden, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class BiasedSelfAttention(nn.Module):
    """Multi-head self-attention with Graphormer / Line-Graph discrete pairwise structural bias."""

    def __init__(self, d_model: int, n_heads: int, n_buckets: int, dropout: float = 0.05):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.bias_emb = nn.Embedding(n_buckets, n_heads)
        self.dropout_p = dropout

    def forward(
        self,
        x: torch.Tensor,
        pair_bucket: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seqlen, d_model = x.shape
        qkv = self.qkv(x).view(bsz, seqlen, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)  # [B, H, L, Dh]
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)

        attn_bias = self.bias_emb(pair_bucket).permute(0, 3, 1, 2).contiguous()  # [B, H, L, L]
        key_invalid = ~valid_mask[:, None, None, :]  # [B, 1, 1, L]
        attn_bias = attn_bias.masked_fill(key_invalid, -1e4)

        out = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_bias,
            dropout_p=self.dropout_p if self.training else 0.0,
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, d_model)
        out = self.proj(out)
        return out * valid_mask.unsqueeze(-1).to(out.dtype)


class DualLineGraphLayer(nn.Module):
    """Couples primal atom graph G and bond line-graph L(G) with incidence cross-attention & FiLM (DualLGD)."""

    def __init__(self, d_model: int = 256, n_heads: int = 8, dropout: float = 0.05):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.film = nn.Sequential(
            nn.SiLU(),
            nn.Linear(d_model, 4 * d_model),
        )
        nn.init.zeros_(self.film[-1].weight)
        nn.init.zeros_(self.film[-1].bias)

        self.ln_a1 = nn.LayerNorm(d_model)
        self.atom_attn = BiasedSelfAttention(d_model, n_heads, n_buckets=10, dropout=dropout)

        self.ln_b1 = nn.LayerNorm(d_model)
        self.bond_attn = BiasedSelfAttention(d_model, n_heads, n_buckets=6, dropout=dropout)

        # Bond <- Endpoint Atoms exact permutation-invariant incidence update: [h_u + h_v, |h_u - h_v|]
        self.ln_a_for_b = nn.LayerNorm(d_model)
        self.ln_b_cross = nn.LayerNorm(d_model)
        self.bond_from_atoms = nn.Sequential(
            nn.Linear(3 * d_model, d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

        # Atom <- Incident Bonds masked multi-head cross-attention
        self.ln_a_cross = nn.LayerNorm(d_model)
        self.ln_b_for_a = nn.LayerNorm(d_model)
        self.a_q = nn.Linear(d_model, d_model)
        self.b_kv = nn.Linear(d_model, 2 * d_model)
        self.a_cross_proj = nn.Linear(d_model, d_model)

        self.ln_a2 = nn.LayerNorm(d_model)
        self.ffn_a = SwiGLUFFN(d_model, dropout=dropout)

        self.ln_b2 = nn.LayerNorm(d_model)
        self.ffn_b = SwiGLUFFN(d_model, dropout=dropout)

        self.glob_upd = nn.Sequential(
            nn.Linear(3 * d_model, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
        )

    def forward(
        self,
        h_atom: torch.Tensor,
        z_bond: torch.Tensor,
        y_glob: torch.Tensor,
        atom_dist: torch.Tensor,
        bond_motif: torch.Tensor,
        ea: torch.Tensor,
        eb: torch.Tensor,
        inc_mask: torch.Tensor,
        atom_valid: torch.Tensor,
        bond_valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, n_a, d_model = h_atom.shape
        n_b = z_bond.shape[1]

        ga, ba, gb, bb = self.film(y_glob).chunk(4, dim=-1)
        ha_mod = self.ln_a1(h_atom) * (1.0 + ga.unsqueeze(1)) + ba.unsqueeze(1)
        zb_mod = self.ln_b1(z_bond) * (1.0 + gb.unsqueeze(1)) + bb.unsqueeze(1)

        # 1. Intra-stream topological self-attention
        h_atom = h_atom + self.atom_attn(ha_mod, atom_dist, atom_valid)
        has_any_bond = bond_valid.any(dim=1, keepdim=True).unsqueeze(-1)
        z_attn = self.bond_attn(zb_mod, bond_motif, bond_valid)
        z_bond = z_bond + torch.where(has_any_bond, z_attn, torch.zeros_like(z_attn))

        # 2a. Bond <- Incident Endpoint Atoms (u, v)
        ha_norm = self.ln_a_for_b(h_atom)
        idx_u = ea.clamp(min=0).unsqueeze(-1).expand(-1, -1, d_model)
        idx_v = eb.clamp(min=0).unsqueeze(-1).expand(-1, -1, d_model)
        hu = torch.gather(ha_norm, 1, idx_u)
        hv = torch.gather(ha_norm, 1, idx_v)
        b_in = torch.cat([self.ln_b_cross(z_bond), hu + hv, (hu - hv).abs()], dim=-1)
        z_bond = z_bond + self.bond_from_atoms(b_in) * bond_valid.unsqueeze(-1).to(z_bond.dtype)

        # 2b. Atom <- Incident Bonds (masked cross-attention with safe isolated-atom guard)
        qa = self.a_q(self.ln_a_cross(h_atom)).view(bsz, n_a, self.n_heads, self.head_dim).transpose(1, 2)
        bkv = self.b_kv(self.ln_b_for_a(z_bond)).view(bsz, n_b, 2, self.n_heads, self.head_dim)
        kb = bkv[:, :, 0].transpose(1, 2)
        vb = bkv[:, :, 1].transpose(1, 2)

        atom_has_inc = inc_mask.any(dim=-1)  # [B, N]
        # Prevent all-False row in SDPA from producing NaNs by opening col 0 on isolated atoms, then zeroing output
        safe_inc = inc_mask.clone()
        safe_inc[:, :, 0] = safe_inc[:, :, 0] | (~atom_has_inc)
        cross_bias = torch.zeros((bsz, 1, n_a, n_b), dtype=qa.dtype, device=qa.device)
        cross_bias = cross_bias.masked_fill(~safe_inc.unsqueeze(1), -1e4)

        a_from_b = F.scaled_dot_product_attention(qa, kb, vb, attn_mask=cross_bias)
        a_from_b = a_from_b.transpose(1, 2).contiguous().view(bsz, n_a, d_model)
        a_from_b = self.a_cross_proj(a_from_b)
        active_atom = (atom_valid & atom_has_inc).unsqueeze(-1).to(h_atom.dtype)
        h_atom = h_atom + a_from_b * active_atom

        # 3. SwiGLU FFNs
        h_atom = h_atom + self.ffn_a(self.ln_a2(h_atom)) * atom_valid.unsqueeze(-1).to(h_atom.dtype)
        z_bond = z_bond + self.ffn_b(self.ln_b2(z_bond)) * bond_valid.unsqueeze(-1).to(z_bond.dtype)

        # 4. Global context update
        a_denom = atom_valid.sum(dim=1, keepdim=True).clamp(min=1).to(h_atom.dtype)
        b_denom = bond_valid.sum(dim=1, keepdim=True).clamp(min=1).to(z_bond.dtype)
        a_mean = h_atom.sum(dim=1) / a_denom
        b_mean = z_bond.sum(dim=1) / b_denom
        y_glob = self.glob_upd(torch.cat([y_glob, a_mean, b_mean], dim=-1))

        return h_atom, z_bond, y_glob


@dataclass
class C2MSConfig:
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    n_frag_layers: int = 2
    dropout: float = 0.05
    max_atoms: int = 112
    max_bonds: int = 128
    max_frags: int = 320
    max_obs_peaks: int = 96
    sigma_mz_da: float = 0.0075
    tau_mz_da: float = 0.0180


class DualLineGraphC2MSNet(nn.Module):
    """Predicts normalized high-resolution fragment ion intensities across (subgraph, carrier, H-shift)."""

    def __init__(self, cfg: Optional[C2MSConfig] = None):
        super().__init__()
        self.cfg = cfg or C2MSConfig()
        d = self.cfg.d_model

        self.atom_in = nn.Sequential(
            nn.Linear(ATOM_FEAT_DIM, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.bond_in = nn.Sequential(
            nn.Linear(BOND_FEAT_DIM, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        # Instrument conditioner: adduct embedding + Fourier(ce, nce, log_mass) + continuous scalars
        self.adduct_emb = nn.Embedding(len(C2MS_ADDUCT_VOCAB), 32)
        freqs = 2.0 ** torch.linspace(0.0, 5.0, 12)
        self.register_buffer("fourier_freqs", freqs, persistent=False)
        # 32 (adduct) + 3*24 (fourier of ce, nce, mass) + 7 scalars = 111
        self.cond_in = nn.Sequential(
            nn.Linear(32 + 72 + 7, d),
            nn.SiLU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )

        self.layers = nn.ModuleList([
            DualLineGraphLayer(d_model=d, n_heads=self.cfg.n_heads, dropout=self.cfg.dropout)
            for _ in range(self.cfg.n_layers)
        ])

        self.nl_emb = nn.Embedding(8, 32)
        self.meta_proj = nn.Linear(FRAG_META_DIM, 32)
        # [h_in_mean, h_in_max, h_out_mean, z_cut_sum, y_glob] = 5*d + 64
        self.frag_token_proj = nn.Sequential(
            nn.Linear(5 * d + 64, d),
            nn.LayerNorm(d),
            nn.SiLU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d,
            nhead=self.cfg.n_heads,
            dim_feedforward=d * 3,
            dropout=self.cfg.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.frag_competition = nn.TransformerEncoder(
            enc_layer,
            num_layers=self.cfg.n_frag_layers,
            enable_nested_tensor=False,
        )

        self.intensity_head = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.SiLU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, MAX_CARRIERS * N_H_SHIFTS),
        )

    def _encode_condition(
        self,
        adduct_id: torch.Tensor,
        ion_mode: torch.Tensor,
        ce_ev: torch.Tensor,
        prec_mz: torch.Tensor,
        total_mass: torch.Tensor,
        c0_mass: torch.Tensor,
        c1_mass: torch.Tensor,
        c1_valid: torch.Tensor,
    ) -> torch.Tensor:
        ce_norm = (ce_ev.clamp(2.0, 180.0) / 50.0)
        nce_norm = ((ce_ev.clamp(2.0, 180.0) * 500.0 / prec_mz.clamp(min=80.0)) / 50.0)
        m_norm = torch.log(total_mass.clamp(min=50.0) / 300.0)

        f_in = torch.stack([ce_norm, nce_norm, m_norm], dim=-1).unsqueeze(-1) * self.fourier_freqs * math.pi
        fourier = torch.cat([torch.sin(f_in), torch.cos(f_in)], dim=-1).flatten(start_dim=1)  # [B, 72]

        scalars = torch.stack([
            ion_mode,
            ce_norm,
            nce_norm,
            m_norm,
            c0_mass / 50.0,
            c1_mass / 50.0,
            c1_valid.to(ce_norm.dtype),
        ], dim=-1)
        x = torch.cat([self.adduct_emb(adduct_id), fourier, scalars], dim=-1)
        return self.cond_in(x)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Returns normalized log-probabilities log_q [B, F, 2, 7] in float32 across valid ion channels."""
        atom_feat = batch["atom_feat"]
        bond_feat = batch["bond_feat"]
        atom_valid = batch["atom_valid"]
        bond_valid = batch["bond_valid"]
        frag_valid = batch["frag_valid"]
        frag_atom_mask = batch["frag_atom_mask"]  # [B, F, N] bool

        h_atom = self.atom_in(atom_feat) * atom_valid.unsqueeze(-1).to(atom_feat.dtype)
        z_bond = self.bond_in(bond_feat) * bond_valid.unsqueeze(-1).to(bond_feat.dtype)
        y_glob = self._encode_condition(
            batch["adduct_id"],
            batch["ion_mode"],
            batch["ce_ev"],
            batch["prec_mz"],
            batch["total_mass"].to(atom_feat.dtype),
            batch["c0_mass"].to(atom_feat.dtype),
            batch["c1_mass"].to(atom_feat.dtype),
            batch["c1_valid"],
        )

        for layer in self.layers:
            h_atom, z_bond, y_glob = layer(
                h_atom, z_bond, y_glob,
                batch["atom_dist"],
                batch["bond_motif"],
                batch["ea"],
                batch["eb"],
                batch["inc_mask"],
                atom_valid,
                bond_valid,
            )

        bsz, n_f, n_a = frag_atom_mask.shape
        d = h_atom.shape[-1]

        # Retained subgraph mean & complementary neutral-loss mean in O(1) subtraction
        fmask_f = frag_atom_mask.to(h_atom.dtype)
        in_cnt = fmask_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        in_sum = torch.bmm(fmask_f, h_atom)  # [B, F, D]
        h_in_mean = in_sum / in_cnt

        tot_cnt = atom_valid.to(h_atom.dtype).sum(dim=1, keepdim=True).unsqueeze(-1)  # [B, 1, 1]
        tot_sum = h_atom.sum(dim=1, keepdim=True)  # [B, 1, D]
        out_cnt = (tot_cnt - fmask_f.sum(dim=-1, keepdim=True)).clamp(min=1.0)
        h_out_mean = (tot_sum - in_sum) / out_cnt

        # Retained subgraph max pooling (chunked along F if F > 96 to keep peak memory tiny)
        neg_inf = torch.tensor(-1e4, dtype=h_atom.dtype, device=h_atom.device)
        max_chunks = []
        for f0 in range(0, n_f, 96):
            fm_c = frag_atom_mask[:, f0:f0 + 96, :].unsqueeze(-1)  # [B, Fc, N, 1]
            hm_c = torch.where(fm_c, h_atom.unsqueeze(1), neg_inf).max(dim=2).values
            hm_c = torch.where(fm_c.any(dim=2), hm_c, torch.zeros_like(hm_c))
            max_chunks.append(hm_c)
        h_in_max = torch.cat(max_chunks, dim=1)

        # Cut-bond dissociation pooling: gather cut_b1 and cut_b2 from z_bond
        cb1 = batch["cut_b1"]  # [B, F] (-1 if none)
        cb2 = batch["cut_b2"]
        z1 = torch.gather(z_bond, 1, cb1.clamp(min=0).unsqueeze(-1).expand(-1, -1, d))
        z2 = torch.gather(z_bond, 1, cb2.clamp(min=0).unsqueeze(-1).expand(-1, -1, d))
        z_cut = (
            z1 * (cb1 >= 0).unsqueeze(-1).to(z_bond.dtype)
            + z2 * (cb2 >= 0).unsqueeze(-1).to(z_bond.dtype)
        )

        y_exp = y_glob.unsqueeze(1).expand(-1, n_f, -1)
        t_in = torch.cat([
            h_in_mean,
            h_in_max,
            h_out_mean,
            z_cut,
            y_exp,
            self.nl_emb(batch["nl_type"].clamp(0, 7)),
            self.meta_proj(batch["frag_meta"]),
        ], dim=-1)
        frag_tok = self.frag_token_proj(t_in) * frag_valid.unsqueeze(-1).to(h_atom.dtype)

        # Inter-fragment competition Transformer
        frag_tok = self.frag_competition(frag_tok, src_key_padding_mask=~frag_valid)
        logits = self.intensity_head(torch.cat([frag_tok, y_exp], dim=-1)).view(bsz, n_f, MAX_CARRIERS, N_H_SHIFTS)

        # Exact float32 probability normalization with physical channel feasibility mask
        with torch.amp.autocast("cuda", enabled=False):
            logits_f32 = logits.float()
            chan_valid = batch["channel_valid"]  # [B, F, 2, 7] bool
            # Safety fallback: guarantee at least (f=0, c=0, shift=0 -> idx 3) is valid
            any_valid = chan_valid.flatten(1).any(dim=1)
            if not bool(any_valid.all()):
                chan_valid = chan_valid.clone()
                chan_valid[~any_valid, 0, 0, 3] = True
            logits_f32 = logits_f32.masked_fill(~chan_valid, -1e9)
            log_q = F.log_softmax(logits_f32.flatten(1), dim=-1).view(bsz, n_f, MAX_CARRIERS, N_H_SHIFTS)
        return log_q


# ==============================================================================
# 5. Dynamic Spectral Entropy Weighting & Closed-Form High-Res Continuous Loss
# ==============================================================================
def prepare_entropy_weighted_spectrum(
    mzs: np.ndarray,
    ints: np.ndarray,
    max_peaks: int = 96,
    min_rel_int: float = 0.005,
) -> Tuple[np.ndarray, np.ndarray]:
    """Denoises and applies Li et al. (2021) dynamic Spectral Entropy weighting in float64."""
    mzs = np.asarray(mzs, dtype=np.float64)
    ints = np.asarray(ints, dtype=np.float64)
    valid = np.isfinite(mzs) & np.isfinite(ints) & (ints > 0.0) & (mzs >= 25.0)
    if not np.any(valid):
        return np.array([100.0], dtype=np.float64), np.array([1.0], dtype=np.float64)
    mzs = mzs[valid]
    ints = ints[valid]
    imax = float(ints.max())
    keep = ints >= (min_rel_int * imax)
    if int(keep.sum()) >= 3:
        mzs = mzs[keep]
        ints = ints[keep]
    if len(ints) > max_peaks:
        top_idx = np.argpartition(-ints, max_peaks - 1)[:max_peaks]
        mzs = mzs[top_idx]
        ints = ints[top_idx]
    order = np.argsort(mzs)
    mzs = mzs[order]
    p = ints[order] / float(ints.sum())
    s_raw = float(-np.sum(p * np.log(np.maximum(p, 1e-12))))
    if s_raw < 3.0:
        w = 0.25 + 0.25 * max(s_raw, 0.0)
        pw = np.power(p, w)
        p = pw / float(pw.sum())
    return mzs, p.astype(np.float32)


def compute_c2ms_spectral_metrics(
    log_q: torch.Tensor,
    batch: Dict[str, torch.Tensor],
    sigma_mz_da: float = 0.0075,
    tau_mz_da: float = 0.0180,
) -> Dict[str, torch.Tensor]:
    """Closed-form continuous mDa Spectral Entropy & Substructure Cosine metrics in exact float64/float32.

    Every mass difference (ion_mz - obs_mz) is computed in float64 BEFORE converting to float32
    so bfloat16/float32 mantissa truncation never corrupts sub-millidalton mass matching!
    """
    with torch.amp.autocast("cuda", enabled=False):
        bsz, n_f, _, _ = log_q.shape
        r_tot = n_f * MAX_CARRIERS * N_H_SHIFTS
        q = torch.exp(log_q).reshape(bsz, r_tot)  # [B, R] float32

        # Exact float64 ion masses: [B, F, 2, 7] -> [B, R]
        frag_m = batch["frag_mass_f64"]  # [B, F] float64
        carriers = torch.stack([batch["c0_mass_f64"], batch["c1_mass_f64"]], dim=-1)  # [B, 2] float64
        shifts = torch.tensor(C2MS_H_SHIFTS, dtype=torch.float64, device=log_q.device) * _H_MASS  # [7]
        ion_mz = (
            frag_m[:, :, None, None]
            + carriers[:, None, :, None]
            + shifts[None, None, None, :]
        ).reshape(bsz, r_tot)  # [B, R] float64

        obs_mz = batch["obs_mz_f64"]      # [B, P] float64
        obs_p = batch["obs_p"].float()    # [B, P] float32 (sums to 1 over obs_valid)
        obs_valid = batch["obs_valid"]    # [B, P] bool
        chan_valid = batch["channel_valid"].reshape(bsz, r_tot)

        # Exact float64 delta_mz -> float32 Gaussian kernel within tau_mz_da
        dm = (ion_mz.unsqueeze(2) - obs_mz.unsqueeze(1)).abs().float()  # [B, R, P] float32
        active_pair = chan_valid.unsqueeze(2) & obs_valid.unsqueeze(1) & (dm <= tau_mz_da)
        w_kern = torch.where(
            active_pair,
            torch.exp(-0.5 * (dm / sigma_mz_da) ** 2),
            torch.zeros_like(dm),
        )
        # Enforce probability conservation: sum_j K_{r, j} <= 1.0 for every predicted channel r
        k_sum = w_kern.sum(dim=2, keepdim=True).clamp(min=1.0)
        k_mat = w_kern / k_sum  # [B, R, P]

        # 1. Full-spectrum continuous Spectral Entropy similarity [0, 1]
        p_hat_full = torch.bmm(q.unsqueeze(1), k_mat).squeeze(1)  # [B, P]
        u_hat_full = (1.0 - p_hat_full.sum(dim=1)).clamp(min=0.0, max=1.0)

        eps = 1e-8
        p_obs = torch.where(obs_valid, obs_p, torch.zeros_like(obs_p))
        p_hat = torch.where(obs_valid, p_hat_full, torch.zeros_like(p_hat_full))
        m_sum = p_obs + p_hat

        term_m = torch.where(m_sum > eps, -m_sum * torch.log(0.5 * m_sum + 1e-12), torch.zeros_like(m_sum))
        term_p = torch.where(p_obs > eps, p_obs * torch.log(p_obs + 1e-12), torch.zeros_like(p_obs))
        term_q = torch.where(p_hat > eps, p_hat * torch.log(p_hat + 1e-12), torch.zeros_like(p_hat))

        js_num_full = (term_m + term_p + term_q).sum(dim=1) + u_hat_full * math.log(2.0)
        ent_full = (1.0 - js_num_full / math.log(4.0)).clamp(0.0, 1.0)

        # 2. Diagnostic substructure product-ion metrics (is_sub == True & |obs_mz - prec_mz| > 1.5 Da)
        is_sub_chan = (
            batch["is_sub"][:, :, None, None]
            .expand(-1, -1, MAX_CARRIERS, N_H_SHIFTS)
            .reshape(bsz, r_tot)
            & chan_valid
        )
        prec_f64 = batch["prec_mz_f64"].unsqueeze(1)  # [B, 1]
        obs_is_prod = obs_valid & ((obs_mz - prec_f64).abs() > 1.50)

        p_obs_sub_raw = torch.where(obs_is_prod, p_obs, torch.zeros_like(p_obs))
        p_obs_sub_sum = p_obs_sub_raw.sum(dim=1, keepdim=True)
        has_prod_peaks = (p_obs_sub_sum.squeeze(1) >= 0.03) & is_sub_chan.any(dim=1)
        p_obs_sub = p_obs_sub_raw / p_obs_sub_sum.clamp(min=1e-6)

        q_sub_raw = torch.where(is_sub_chan, q, torch.zeros_like(q))
        q_sub = q_sub_raw / q_sub_raw.sum(dim=1, keepdim=True).clamp(min=1e-6)

        k_mat_sub = torch.where(obs_is_prod.unsqueeze(1), k_mat, torch.zeros_like(k_mat))
        p_hat_sub = torch.bmm(q_sub.unsqueeze(1), k_mat_sub).squeeze(1)
        u_hat_sub = (1.0 - p_hat_sub.sum(dim=1)).clamp(min=0.0, max=1.0)

        ms_sub = p_obs_sub + p_hat_sub
        tm_s = torch.where(ms_sub > eps, -ms_sub * torch.log(0.5 * ms_sub + 1e-12), torch.zeros_like(ms_sub))
        tp_s = torch.where(p_obs_sub > eps, p_obs_sub * torch.log(p_obs_sub + 1e-12), torch.zeros_like(p_obs_sub))
        tq_s = torch.where(p_hat_sub > eps, p_hat_sub * torch.log(p_hat_sub + 1e-12), torch.zeros_like(p_hat_sub))

        js_num_sub = (tm_s + tp_s + tq_s).sum(dim=1) + u_hat_sub * math.log(2.0)
        ent_sub_raw = (1.0 - js_num_sub / math.log(4.0)).clamp(0.0, 1.0)
        ent_sub = torch.where(has_prod_peaks, ent_sub_raw, ent_full)

        # Differentiable square-root cosine on product ions (stabilized gradient via +1e-8 inside sqrt)
        p_hat_sub_norm = p_hat_sub / p_hat_sub.sum(dim=1, keepdim=True).clamp(min=1e-6)
        cos_sub_raw = (
            torch.sqrt(p_obs_sub.clamp(min=0.0) + 1e-8) * torch.sqrt(p_hat_sub_norm.clamp(min=0.0) + 1e-8)
            - 1e-8
        )
        cos_sub_raw = torch.where(obs_is_prod, cos_sub_raw, torch.zeros_like(cos_sub_raw)).sum(dim=1).clamp(0.0, 1.0)
        # Weight cosine by non-hallucination precision factor sqrt(1 - 0.5 * u_hat_sub) so hallucinating models cannot cheat by normalizing tiny overlap
        cos_sub = torch.where(has_prod_peaks, cos_sub_raw * torch.sqrt((1.0 - 0.5 * u_hat_sub).clamp(min=0.1)), ent_full)
        non_halluc_sub = torch.where(has_prod_peaks, 1.0 - u_hat_sub, 1.0 - u_hat_full)

        combo_score = 0.35 * ent_full + 0.45 * ent_sub + 0.20 * cos_sub
        stage1_loss = 0.45 * (1.0 - ent_full) + 0.40 * (1.0 - ent_sub) + 0.15 * (1.0 - cos_sub)

        return {
            "loss": stage1_loss,
            "combo_score": combo_score,
            "ent_full": ent_full,
            "ent_sub": ent_sub,
            "cos_sub": cos_sub,
            "non_halluc": non_halluc_sub,
        }


# ==============================================================================
# 6. Dynamic Batch Collator (Supports Training & Fast Multi-Candidate Inference)
# ==============================================================================
def collate_c2ms_records(records: Sequence[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    """Dynamically pads a list of (graph_dict, spectrum_meta_dict) items to max(N, B, F, P) in batch."""
    bsz = len(records)
    max_n = max(int(r["graph"]["n_atoms"]) for r in records)
    max_b = max(max(int(r["graph"]["n_bonds"]), 1) for r in records)
    max_f = max(int(r["graph"]["n_frags"]) for r in records)
    max_p = max(len(r["obs_mz"]) for r in records)

    atom_feat = np.zeros((bsz, max_n, ATOM_FEAT_DIM), dtype=np.float32)
    bond_feat = np.zeros((bsz, max_b, BOND_FEAT_DIM), dtype=np.float32)
    atom_valid = np.zeros((bsz, max_n), dtype=np.bool_)
    bond_valid = np.zeros((bsz, max_b), dtype=np.bool_)
    frag_valid = np.zeros((bsz, max_f), dtype=np.bool_)

    atom_dist = np.full((bsz, max_n, max_n), 9, dtype=np.int64)
    bond_motif = np.full((bsz, max_b, max_b), 5, dtype=np.int64)
    ea = np.zeros((bsz, max_b), dtype=np.int64)
    eb = np.zeros((bsz, max_b), dtype=np.int64)
    inc_mask = np.zeros((bsz, max_n, max_b), dtype=np.bool_)

    frag_atom_mask = np.zeros((bsz, max_f, max_n), dtype=np.bool_)
    cut_b1 = np.full((bsz, max_f), -1, dtype=np.int64)
    cut_b2 = np.full((bsz, max_f), -1, dtype=np.int64)
    nl_type = np.zeros((bsz, max_f), dtype=np.int64)
    is_sub = np.zeros((bsz, max_f), dtype=np.bool_)
    frag_meta = np.zeros((bsz, max_f, FRAG_META_DIM), dtype=np.float32)
    frag_mass_f64 = np.zeros((bsz, max_f), dtype=np.float64)
    channel_valid = np.zeros((bsz, max_f, MAX_CARRIERS, N_H_SHIFTS), dtype=np.bool_)

    adduct_id = np.zeros(bsz, dtype=np.int64)
    ion_mode = np.zeros(bsz, dtype=np.float32)
    ce_ev = np.zeros(bsz, dtype=np.float32)
    prec_mz = np.zeros(bsz, dtype=np.float32)
    prec_mz_f64 = np.zeros(bsz, dtype=np.float64)
    total_mass = np.zeros(bsz, dtype=np.float64)
    c0_mass_f64 = np.zeros(bsz, dtype=np.float64)
    c1_mass_f64 = np.zeros(bsz, dtype=np.float64)
    c1_valid = np.zeros(bsz, dtype=np.bool_)

    obs_mz_f64 = np.zeros((bsz, max_p), dtype=np.float64)
    obs_p = np.zeros((bsz, max_p), dtype=np.float32)
    obs_valid = np.zeros((bsz, max_p), dtype=np.bool_)

    shifts_i16 = C2MS_H_SHIFTS[None, :]  # [1, 7]
    shifts_mass = C2MS_H_SHIFTS.astype(np.float64)[None, :] * _H_MASS

    for i, rec in enumerate(records):
        g = rec["graph"]
        na = int(g["n_atoms"])
        nb = int(g["n_bonds"])
        nf = int(g["n_frags"])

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

        unpacked = np.unpackbits(g["packed_masks"], axis=1)[:, :na].astype(np.bool_)
        frag_atom_mask[i, :nf, :na] = unpacked
        frag_valid[i, :nf] = True
        cut_b1[i, :nf] = g["cut_b1"]
        cut_b2[i, :nf] = g["cut_b2"]
        nl_type[i, :nf] = g["nl_type"]
        is_sub[i, :nf] = g["is_sub"]
        frag_meta[i, :nf] = g["frag_meta"]
        f_mass = g["frag_mass"]
        f_hs = g["frag_hs"][:, None]  # [nf, 1]
        frag_mass_f64[i, :nf] = f_mass

        aid, (cm0, cm1), (hd0, hd1), (cv0, cv1) = get_c2ms_adduct_info(rec["adduct"], rec["ion_mode"])
        adduct_id[i] = aid
        ion_mode[i] = 1.0 if float(rec["ion_mode"]) > 0.0 else -1.0
        ce_ev[i] = float(rec["ce_ev"])
        prec_mz[i] = float(rec["prec_mz"])
        prec_mz_f64[i] = float(rec["prec_mz"])
        total_mass[i] = float(g["total_mass"])
        c0_mass_f64[i] = cm0
        c1_mass_f64[i] = cm1
        c1_valid[i] = cv1

        # Exact physical H-count & m/z >= 25.0 channel feasibility mask
        if cv0:
            mz0 = f_mass[:, None] + cm0 + shifts_mass
            hs0 = f_hs + hd0 + shifts_i16
            channel_valid[i, :nf, 0, :] = (hs0 >= 0) & (mz0 >= 25.0)
        if cv1:
            mz1 = f_mass[:, None] + cm1 + shifts_mass
            hs1 = f_hs + hd1 + shifts_i16
            channel_valid[i, :nf, 1, :] = (hs1 >= 0) & (mz1 >= 25.0)

        omz = rec["obs_mz"]
        op = rec["obs_p"]
        npk = len(omz)
        obs_mz_f64[i, :npk] = omz
        obs_p[i, :npk] = op
        obs_valid[i, :npk] = True

    return {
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
        "is_sub": torch.from_numpy(is_sub),
        "frag_meta": torch.from_numpy(frag_meta),
        "frag_mass_f64": torch.from_numpy(frag_mass_f64),
        "channel_valid": torch.from_numpy(channel_valid),
        "adduct_id": torch.from_numpy(adduct_id),
        "ion_mode": torch.from_numpy(ion_mode),
        "ce_ev": torch.from_numpy(ce_ev),
        "prec_mz": torch.from_numpy(prec_mz),
        "prec_mz_f64": torch.from_numpy(prec_mz_f64),
        "total_mass": torch.from_numpy(total_mass),
        "c0_mass": torch.from_numpy(c0_mass_f64.astype(np.float32)),
        "c1_mass": torch.from_numpy(c1_mass_f64.astype(np.float32)),
        "c0_mass_f64": torch.from_numpy(c0_mass_f64),
        "c1_mass_f64": torch.from_numpy(c1_mass_f64),
        "c1_valid": torch.from_numpy(c1_valid),
        "obs_mz_f64": torch.from_numpy(obs_mz_f64),
        "obs_p": torch.from_numpy(obs_p),
        "obs_valid": torch.from_numpy(obs_valid),
    }


# ==============================================================================
# 7. Formula-Preserving Decoy Generator (Purely Generative, Zero External DB)
# ==============================================================================
def synthesize_isomer_decoys(smi: str, max_out: int = 6) -> List[str]:
    """Generates same-formula constitutional/regio-isomer decoys via ring walks & substituent swaps."""
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return []
        c_smi = Chem.MolToSmiles(mol, canonical=True)
        target_nm = float(ExactMolWt(mol))
        target_form = rdMolDescriptors.CalcMolFormula(mol)
    except Exception:
        return []

    seen = {c_smi}
    out: List[str] = []

    def _try_add(rw_mol: Chem.RWMol) -> None:
        if len(out) >= max_out:
            return
        try:
            m_new = rw_mol.GetMol()
            Chem.SanitizeMol(m_new)
            if abs(float(ExactMolWt(m_new)) - target_nm) <= 1e-3:
                s_new = Chem.MolToSmiles(m_new, canonical=True)
                if s_new not in seen and "." not in s_new:
                    if rdMolDescriptors.CalcMolFormula(m_new) == target_form:
                        seen.add(s_new)
                        out.append(s_new)
        except Exception:
            pass

    ri = mol.GetRingInfo()
    # 1. Ring regioisomer walks (substituent walk, substituent swap, aromatic N/CH swap)
    for ring in ri.AtomRings():
        if not (5 <= len(ring) <= 6) or len(out) >= max_out:
            continue
        ring_set = set(ring)
        exo_subs = []
        free_pos = []
        arom_ch = []
        arom_n = []
        for r_idx in ring:
            ra = mol.GetAtomWithIdx(r_idx)
            exo_nbrs = [nb.GetIdx() for nb in ra.GetNeighbors() if nb.GetIdx() not in ring_set]
            if ra.GetAtomicNum() == 6:
                if len(exo_nbrs) == 0 and ra.GetTotalNumHs() >= 1:
                    free_pos.append(r_idx)
                    if ra.GetIsAromatic() and ra.GetTotalNumHs() == 1 and ra.GetDegree() == 2:
                        arom_ch.append(r_idx)
                elif len(exo_nbrs) == 1:
                    b = mol.GetBondBetweenAtoms(r_idx, exo_nbrs[0])
                    if b.GetBondType() == Chem.BondType.SINGLE and not b.IsInRing():
                        exo_subs.append((r_idx, exo_nbrs[0]))
            elif ra.GetAtomicNum() == 7 and ra.GetIsAromatic() and len(exo_nbrs) == 0 and ra.GetTotalNumHs() == 0 and ra.GetDegree() == 2:
                arom_n.append(r_idx)

        for r_src, exo_idx in exo_subs:
            for r_dst in free_pos:
                rw = Chem.RWMol(mol)
                rw.RemoveBond(r_src, exo_idx)
                rw.AddBond(r_dst, exo_idx, Chem.BondType.SINGLE)
                _try_add(rw)
        for i in range(len(exo_subs)):
            for j in range(i + 1, len(exo_subs)):
                r1, ex1 = exo_subs[i]
                r2, ex2 = exo_subs[j]
                rw = Chem.RWMol(mol)
                rw.RemoveBond(r1, ex1)
                rw.RemoveBond(r2, ex2)
                rw.AddBond(r1, ex2, Chem.BondType.SINGLE)
                rw.AddBond(r2, ex1, Chem.BondType.SINGLE)
                _try_add(rw)
        for n_idx in arom_n:
            for c_idx in arom_ch:
                rw = Chem.RWMol(mol)
                rw.GetAtomWithIdx(n_idx).SetAtomicNum(6)
                rw.GetAtomWithIdx(c_idx).SetAtomicNum(7)
                rw.GetAtomWithIdx(c_idx).SetNumExplicitHs(0)
                _try_add(rw)

    # 2. Acyclic terminal group migration (FOAM cut-and-paste move: move terminal -CH3/-OH/-NH2/-F/-Cl/-OCH3 to any sp3/sp2 C-H)
    if len(out) < max_out:
        term_atoms = []
        acceptors = []
        for a in mol.GetAtoms():
            idx = a.GetIdx()
            if a.GetDegree() == 1 and not a.IsInRing():
                nb = a.GetNeighbors()[0]
                b = mol.GetBondBetweenAtoms(idx, nb.GetIdx())
                if b.GetBondType() == Chem.BondType.SINGLE and nb.GetDegree() >= 2:
                    term_atoms.append((idx, nb.GetIdx()))
            if a.GetAtomicNum() == 6 and a.GetTotalNumHs() >= 1:
                acceptors.append(idx)
        random.Random(len(c_smi)).shuffle(acceptors)
        for t_idx, src_idx in term_atoms[:4]:
            for dst_idx in acceptors[:5]:
                if dst_idx == src_idx or dst_idx == t_idx:
                    continue
                rw = Chem.RWMol(mol)
                rw.RemoveBond(t_idx, src_idx)
                rw.AddBond(t_idx, dst_idx, Chem.BondType.SINGLE)
                _try_add(rw)
                if len(out) >= max_out:
                    break

    return out


# ==============================================================================
# 8. Candidate Pool Scoring for Validation Bundles & Kaggle Inference
# ==============================================================================
@torch.no_grad()
def score_pools_with_c2ms(
    c2ms_net: DualLineGraphC2MSNet,
    pools: Dict[Any, Dict[str, dict]],
    spec_by_mol: Dict[Any, List[dict]],
    device: torch.device,
    batch_size: int = 128,
    graph_cache: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
    neutral_by_mol: Optional[Dict[Any, float]] = None,
    on_mass_tol_da: float = 0.05,
    top_fallback: int = 32,
) -> Dict[str, Optional[Dict[str, Any]]]:
    """Scores candidate pools against all observed spectra of each molecule.

    When `neutral_by_mol` is provided, restricts graph extraction & neural scoring
    to candidates within `on_mass_tol_da` (50 mDa) plus the top `top_fallback` direct
    candidates by votes (keeping all off-mass candidates untouched in `pool` for fallback),
    cutting graph count by 4.5x with 0.000000 MRR loss.

    Populates on each candidate dict `e`:
      - c2ms_combo:   weighted cycle-consistency similarity [0, 1]
      - c2ms_full:    full-spectrum continuous Spectral Entropy similarity [0, 1]
      - c2ms_sub:     diagnostic k>=1 product-ion Spectral Entropy similarity [0, 1]
      - c2ms_cos:     diagnostic product-ion sqrt-cosine similarity [0, 1]
      - c2ms_prec:    diagnostic non-hallucination precision (1 - U_hat_sub) [0, 1]
      - c2ms_iso_gap: gap vs best same-formula rival in pool
      - c2ms_iso_z:   z-score within same-formula isomer group (clipped [-2.5, 2.5])
    """
    c2ms_net.eval()
    cfg = c2ms_net.cfg
    if graph_cache is None:
        graph_cache = {}

    # 0. Determine active scoring subset per molecule (without modifying pool membership!)
    keep_by_mol: Dict[Any, set] = {}
    unique_smis = set()
    for mk, pool in pools.items():
        if neutral_by_mol is not None:
            nm = neutral_by_mol.get(mk)
            have_m = nm is not None and np.isfinite(nm) and float(nm) > 0.0
        else:
            nm = None
            have_m = False

        if have_m and on_mass_tol_da > 0.0:
            nm_f = float(nm)
            direct_v = sorted(
                [
                    (ik, e)
                    for ik, e in pool.items()
                    if not e.get("is_repaired", False) and float(e.get("votes", 0.0)) > 0.0
                ],
                key=lambda kv: -float(kv[1].get("votes", 0.0)),
            )
            keep_iks = {ik for ik, _ in direct_v[: max(int(top_fallback), 0)]}
            for ik, e in pool.items():
                if abs(float(e.get("mass", 0.0)) - nm_f) <= on_mass_tol_da:
                    keep_iks.add(ik)
        else:
            keep_iks = set(pool.keys())

        keep_by_mol[mk] = keep_iks
        for ik in keep_iks:
            s = pool[ik].get("smiles")
            if s and s not in graph_cache:
                unique_smis.add(s)

    # 1. Extract unique candidate graphs once
    for s in unique_smis:
        graph_cache[s] = extract_c2ms_graph(
            s, max_atoms=cfg.max_atoms, max_bonds=cfg.max_bonds, max_frags=cfg.max_frags
        )

    # 2. Precompute entropy-weighted observed spectra per molecule
    prep_specs_by_mol: Dict[Any, List[Dict[str, Any]]] = {}
    for mk, sp_list in spec_by_mol.items():
        p_list = []
        for sp in sp_list:
            omz, op = prepare_entropy_weighted_spectrum(
                sp["mz"], sp["it"], max_peaks=cfg.max_obs_peaks
            )
            ce_val = float(sp.get("ce_resolved", sp["feat"][2] if "feat" in sp else 30.0))
            if not np.isfinite(ce_val) or ce_val <= 0.0:
                ce_val = 30.0
            p_list.append({
                "obs_mz": omz,
                "obs_p": op,
                "adduct": str(sp.get("adduct", "[M+H]+")),
                "ion_mode": float(sp.get("ion_mode", 1.0)),
                "prec_mz": float(sp.get("prec", 300.0)),
                "ce_ev": ce_val,
            })
        prep_specs_by_mol[mk] = p_list

    # 3. Build flat inference jobs (cand x mol_spectra)
    jobs: List[Dict[str, Any]] = []
    job_refs: List[Tuple[Any, str]] = []
    for mk, pool in pools.items():
        p_specs = prep_specs_by_mol.get(mk, [])
        keep_iks = keep_by_mol.get(mk, set())
        for ik, e in pool.items():
            if not p_specs or ik not in keep_iks:
                e["c2ms_combo"] = 0.0
                e["c2ms_full"] = 0.0
                e["c2ms_sub"] = 0.0
                e["c2ms_cos"] = 0.0
                e["c2ms_prec"] = 0.0
                e["c2ms_iso_gap"] = 0.0
                e["c2ms_iso_z"] = 0.0
                e["c2ms_pool_rel"] = 0.0
                e["c2ms_score"] = 0.0
                e["c2ms_formula"] = ""
                continue
            g = graph_cache.get(e.get("smiles", ""))
            if g is None:
                e["c2ms_combo"] = 0.0
                e["c2ms_full"] = 0.0
                e["c2ms_sub"] = 0.0
                e["c2ms_cos"] = 0.0
                e["c2ms_prec"] = 0.0
                e["c2ms_iso_gap"] = 0.0
                e["c2ms_iso_z"] = 0.0
                e["c2ms_pool_rel"] = 0.0
                e["c2ms_score"] = 0.0
                e["c2ms_formula"] = ""
                continue
            e["c2ms_formula"] = g["formula"]
            for sp in p_specs:
                jobs.append({
                    "graph": g,
                    "obs_mz": sp["obs_mz"],
                    "obs_p": sp["obs_p"],
                    "adduct": sp["adduct"],
                    "ion_mode": sp["ion_mode"],
                    "prec_mz": sp["prec_mz"],
                    "ce_ev": sp["ce_ev"],
                })
                job_refs.append((mk, ik))

    # Sort jobs by (n_frags, n_atoms) to minimize dynamic batch padding overhead!
    order = sorted(
        range(len(jobs)),
        key=lambda idx: (int(jobs[idx]["graph"]["n_frags"]), int(jobs[idx]["graph"]["n_atoms"])),
    )

    acc: Dict[Tuple[Any, str], List[Tuple[float, float, float, float, float]]] = {}
    use_amp = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    amp_dtype = torch.bfloat16 if use_amp else torch.float32

    for start in range(0, len(order), batch_size):
        b_idx = order[start:start + batch_size]
        batch_recs = [jobs[i] for i in b_idx]
        batch = collate_c2ms_records(batch_recs)
        batch_gpu = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            log_q = c2ms_net(batch_gpu)
        met = compute_c2ms_spectral_metrics(
            log_q, batch_gpu, sigma_mz_da=cfg.sigma_mz_da, tau_mz_da=cfg.tau_mz_da
        )
        m_combo = met["combo_score"].cpu().numpy()
        m_full = met["ent_full"].cpu().numpy()
        m_sub = met["ent_sub"].cpu().numpy()
        m_cos = met["cos_sub"].cpu().numpy()
        m_prec = met["non_halluc"].cpu().numpy()
        for k_pos, orig_i in enumerate(b_idx):
            ref = job_refs[orig_i]
            acc.setdefault(ref, []).append((
                float(m_combo[k_pos]),
                float(m_full[k_pos]),
                float(m_sub[k_pos]),
                float(m_cos[k_pos]),
                float(m_prec[k_pos]),
            ))

    # 4. Aggregate across spectra per molecule & compute direct-reference isomer z-score, gap, and pool_rel
    for mk, pool in pools.items():
        keep_iks = keep_by_mol.get(mk, set())
        direct_by_form: Dict[str, List[dict]] = {}
        all_by_form: Dict[str, List[dict]] = {}
        direct_entries: List[dict] = []
        for ik in keep_iks:
            e = pool[ik]
            vals = acc.get((mk, ik))
            if vals:
                arr = np.asarray(vals, dtype=np.float64)
                e["c2ms_combo"] = float(arr[:, 0].mean())
                e["c2ms_full"] = float(arr[:, 1].mean())
                e["c2ms_sub"] = float(arr[:, 2].mean())
                e["c2ms_cos"] = float(arr[:, 3].mean())
                e["c2ms_prec"] = float(arr[:, 4].mean())
            else:
                e.setdefault("c2ms_combo", 0.0)
                e.setdefault("c2ms_full", 0.0)
                e.setdefault("c2ms_sub", 0.0)
                e.setdefault("c2ms_cos", 0.0)
                e.setdefault("c2ms_prec", 0.0)
            fs = e.get("c2ms_formula", "")
            if fs:
                all_by_form.setdefault(fs, []).append(e)
                if not e.get("is_repaired", False) and float(e.get("votes", 0.0)) > 0.0:
                    direct_by_form.setdefault(fs, []).append(e)
                    direct_entries.append(e)

        pool_max_c = max((float(x["c2ms_combo"]) for x in direct_entries), default=0.0)
        for ik in keep_iks:
            e = pool[ik]
            e["c2ms_pool_rel"] = float(e.get("c2ms_combo", 0.0)) - pool_max_c

        for fs, grp_all in all_by_form.items():
            ref_grp = direct_by_form.get(fs) or grp_all
            ref_sc = np.array([float(x["c2ms_combo"]) for x in ref_grp], dtype=np.float64)
            ref_max = float(ref_sc.max()) if len(ref_sc) > 0 else 0.0
            ref_mu = float(ref_sc.mean()) if len(ref_sc) > 0 else 0.0
            ref_sd = max(float(ref_sc.std()), 0.020) if len(ref_sc) >= 2 else 0.025
            for x in grp_all:
                cx = float(x["c2ms_combo"])
                if not x.get("is_repaired", False) and len(ref_grp) == 1:
                    x["c2ms_iso_gap"] = 0.0
                    x["c2ms_iso_z"] = 0.0
                else:
                    x["c2ms_iso_gap"] = float(cx - ref_max)
                    x["c2ms_iso_z"] = float(np.clip((cx - ref_mu) / ref_sd, -2.5, 2.5))
                ug = float(x.get("unc_gate", 1.0))
                x["c2ms_score"] = ug * (
                    0.30 * float(x["c2ms_pool_rel"])
                    + 0.40 * float(x["c2ms_iso_gap"])
                    + 0.30 * float(x["c2ms_iso_z"])
                )

    return graph_cache


# ==============================================================================
# 9. Leak-Free Colab Two-Stage Trainer (Stage 1 Forward + Stage 2 Hard-Isomer InfoNCE)
# ==============================================================================
def _worker_extract_graph_and_decoys(args: Tuple[str, int, int, int, bool]) -> Tuple[str, Optional[Dict[str, Any]], List[str]]:
    smi, max_a, max_b, max_f, make_decoys = args
    g = extract_c2ms_graph(smi, max_atoms=max_a, max_bonds=max_b, max_frags=max_f)
    if g is None:
        return smi, None, []
    decoys = synthesize_isomer_decoys(smi, max_out=4) if make_decoys else []
    return smi, g, decoys


class C2MSStage1Dataset(Dataset):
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
        max_obs_peaks: int = 96,
    ):
        self.rows = np.asarray(row_indices, dtype=np.int64)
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

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        r = int(self.rows[idx])
        smi = str(self.smiles_arr[r])
        g = self.graph_dict[smi]
        off = int(self.offsets[r])
        ln = int(self.lengths[r])
        omz, op = prepare_entropy_weighted_spectrum(
            self.mzs_flat[off:off + ln],
            self.ints_flat[off:off + ln],
            max_peaks=self.max_obs_peaks,
        )
        feat = self.features[r]
        ion_mode = 1.0 if float(feat[0]) > 0.5 else -1.0
        prec_mz = float(feat[1])
        ce_ev = float(self.ce_resolved[r])
        if not np.isfinite(ce_ev) or ce_ev <= 0.0:
            ce_ev = 30.0
        return {
            "graph": g,
            "obs_mz": omz,
            "obs_p": op,
            "adduct": str(self.adduct_arr[r]),
            "ion_mode": ion_mode,
            "prec_mz": prec_mz,
            "ce_ev": ce_ev,
        }


class C2MSStage2ContrastiveDataset(Dataset):
    """Yields groups of [G+, G_decoy_1, ..., G_decoy_K] paired with identical observed spectrum S."""

    def __init__(
        self,
        stage1_ds: C2MSStage1Dataset,
        decoys_by_smi: Dict[str, List[str]],
        n_decoys: int = 3,
    ):
        self.base = stage1_ds
        self.decoys_by_smi = decoys_by_smi
        self.n_decoys = n_decoys
        # Keep strictly rows whose true SMILES has >= 1 valid decoy graph
        valid_pos = []
        for i, r in enumerate(stage1_ds.rows):
            smi = str(stage1_ds.smiles_arr[int(r)])
            if len(decoys_by_smi.get(smi, ())) >= 1:
                valid_pos.append(i)
        self.valid_pos = np.asarray(valid_pos, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.valid_pos)

    def __getitem__(self, idx: int) -> List[Dict[str, Any]]:
        base_i = int(self.valid_pos[idx])
        r = int(self.base.rows[base_i])
        smi = str(self.base.smiles_arr[r])
        pos_rec = self.base[base_i]
        cand_pool = self.decoys_by_smi[smi]
        if len(cand_pool) >= self.n_decoys:
            chosen = random.sample(cand_pool, self.n_decoys)
        else:
            chosen = list(cand_pool) + [random.choice(cand_pool) for _ in range(self.n_decoys - len(cand_pool))]
        group = [pos_rec]
        for d_smi in chosen:
            rec_d = dict(pos_rec)
            rec_d["graph"] = self.base.graph_dict[d_smi]
            group.append(rec_d)
        return group


def _collate_stage2_groups(groups: Sequence[List[Dict[str, Any]]]) -> Dict[str, torch.Tensor]:
    flat = [rec for grp in groups for rec in grp]
    out = collate_c2ms_records(flat)
    out["group_size"] = torch.tensor(len(groups[0]), dtype=torch.long)
    return out


def build_leak_free_c2ms_splits(data_dir: Path, out_dir: Path, seed: int = 42):
    """Reproduces the exact leak-free split of lm/s2s_train.py AND excludes val_np, val_novel, AND val_seen molecules!"""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        from s2s_train import BayesianCollisionEnergyResolver, SmilesTokenizer
    except ImportError:
        from lm.s2s_train import BayesianCollisionEnergyResolver, SmilesTokenizer

    train_features_mmap = np.load(data_dir / "train_features.npy", mmap_mode="r")
    train_offsets = np.load(data_dir / "train_ms2_offsets.npy", mmap_mode="r")
    train_lengths = np.load(data_dir / "train_ms2_lengths.npy", mmap_mode="r")
    train_mzs = np.load(data_dir / "train_ms2_mzs_flat.npy", mmap_mode="r")
    train_ints = np.load(data_dir / "train_ms2_intensities_flat.npy", mmap_mode="r")
    df_train_targets = pq.read_table(data_dir / "train_targets.parquet").to_pandas()

    train_prec = np.asarray(train_features_mmap[:, 1], dtype=np.float64)
    train_npeaks = np.asarray(train_lengths)
    lib_arr = df_train_targets["ingest_lib"].astype(str).to_numpy()
    adduct_arr = df_train_targets["adduct"].astype(str).to_numpy()
    smiles_arr = df_train_targets["normalized_smiles"].to_numpy()
    key_arr = df_train_targets["inchikey14"].to_numpy()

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
    work_idx = np.sort(_cap.loc[_keep, "row"].to_numpy())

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
    val_seen_idx = _pick(_sr, 2, n_mols=200)
    val_seen_keys = set(key_arr[val_seen_idx])

    # Strictly exclude ALL THREE validation molecule sets (val_np, val_novel, AND val_seen_keys!)
    held_all_keys = val_np_keys | val_novel_keys | val_seen_keys
    _held_mask = _key_s.isin(held_all_keys).to_numpy()
    c2ms_train_idx = np.sort(work_idx[~_held_mask[work_idx]])
    # Also require >= 3 peaks for forward MS/MS training quality
    c2ms_train_idx = c2ms_train_idx[train_npeaks[c2ms_train_idx] >= 3]
    c2ms_val_idx = np.sort(work_idx[_key_s.iloc[work_idx].isin(val_novel_keys).to_numpy()])
    c2ms_val_idx = c2ms_val_idx[train_npeaks[c2ms_val_idx] >= 3][:4096]

    assert not (set(key_arr[c2ms_train_idx]) & held_all_keys), "Leakage guard failed!"

    # Load cached Bayesian resolved CE if present, else fit strictly on c2ms_train_idx
    ce_candidates = [
        out_dir.parent / f"_ce_cache_t0_f0.3_s{seed}.npz",
        Path("/content/results") / f"_ce_cache_t0_f0.3_s{seed}.npz",
        Path("/content/results/plan_s2s_rlvr") / f"_ce_cache_t0_f0.3_s{seed}.npz",
    ]
    train_ce_resolved = None
    for cp in ce_candidates:
        if cp.exists():
            train_ce_resolved = np.load(cp)["train_ce"]
            log(f"[C2MS] loaded cached Bayesian CE from {cp}")
            break
    if train_ce_resolved is None:
        log("[C2MS] fitting BayesianCollisionEnergyResolver strictly on c2ms_train_idx ...")
        ce_res = BayesianCollisionEnergyResolver(seed=seed).fit(
            c2ms_train_idx, train_features_mmap, train_offsets, train_lengths, train_mzs, train_ints, adduct_arr, key_arr
        )
        train_ce_resolved = ce_res.resolve(
            train_features_mmap, train_offsets, train_lengths, train_mzs, train_ints, adduct_arr, split_label="train"
        )
        out_dir.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_dir.parent / f"_ce_cache_t0_f0.3_s{seed}.npz", train_ce=train_ce_resolved)

    # Molecule-balanced oversampling of non-enveda-180 (2x, matching s2s_train.py)
    _non_e180 = c2ms_train_idx[lib_arr[c2ms_train_idx] != "enveda-180"]
    c2ms_fit_idx = np.concatenate([c2ms_train_idx, _non_e180])

    return {
        "train_idx": c2ms_train_idx,
        "fit_idx": c2ms_fit_idx,
        "val_idx": c2ms_val_idx,
        "features": train_features_mmap,
        "offsets": train_offsets,
        "lengths": train_lengths,
        "mzs": train_mzs,
        "ints": train_ints,
        "smiles_arr": smiles_arr,
        "adduct_arr": adduct_arr,
        "key_arr": key_arr,
        "ce_resolved": train_ce_resolved,
    }


def train_c2ms_pipeline(
    data_dir: Path,
    out_dir: Path,
    epochs: int = 6,
    stage2_steps: int = 1600,
    batch_size: int = 96,
    stage2_batch_groups: int = 24,
    lr: float = 4e-4,
    seed: int = 42,
    resume_ckpt: Optional[Path] = None,
    swa_start_ep: int = 0,
) -> Path:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = (
        torch.bfloat16
        if (device.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8)
        else torch.float16
    )
    use_amp = device.type == "cuda"
    log(f"[C2MS] device={device} ({torch.cuda.get_device_name(0) if use_amp else 'cpu'}) | amp={amp_dtype}")

    cfg = C2MSConfig()
    splits = build_leak_free_c2ms_splits(data_dir, out_dir, seed=seed)
    smiles_arr = splits["smiles_arr"]
    key_arr = splits["key_arr"]

    train_smis = set(pd.unique(smiles_arr[splits["train_idx"]]).tolist())
    val_smis = set(pd.unique(smiles_arr[splits["val_idx"]]).tolist())
    all_smis = sorted(train_smis | val_smis)
    log(f"[C2MS] leak-free c2ms_train_idx={len(splits['train_idx']):,} (fit_idx={len(splits['fit_idx']):,}) | "
        f"val_idx={len(splits['val_idx']):,} | unique molecules={len(all_smis):,}")

    # Pre-extract graphs (& synthetic formula-preserving isomer decoys if stage2_steps > 0) across all CPU cores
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

    log(f"[C2MS] precomputed {len(graph_dict):,} molecular graphs + synthetic isomer decoys in {time.time() - t_g:.1f}s")

    # Build formula -> training SMILES lookup (strictly from train_smis, ZERO external DB!)
    form_to_train_smis: Dict[str, List[Tuple[str, str]]] = {}
    smi_to_ik: Dict[str, str] = {}
    for r in splits["train_idx"]:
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
        # Priority 1: on-the-fly ring/cut-paste regioisomers (hardest 1-edit isomers!)
        for ds in synth_decoys.get(s, ()):
            if ds in graph_dict and ds != s:
                cands.append(ds)
        # Priority 2: same-formula distinct-InChIKey14 training molecules
        for ts, tik in form_to_train_smis.get(fs, ())[:12]:
            if ts != s and tik != ik_true and ts not in cands:
                cands.append(ts)
            if len(cands) >= 8:
                break
        if cands:
            decoys_by_smi[s] = cands

    log(f"[C2MS] Stage 2 hard-isomer decoy coverage: {len(decoys_by_smi):,} / {len(train_smis):,} "
        f"({100.0 * len(decoys_by_smi) / max(len(train_smis), 1):.1f}%) training molecules have >=1 exact-formula decoy")

    fit_rows = np.array([r for r in splits["fit_idx"] if str(smiles_arr[r]) in graph_dict], dtype=np.int64)
    val_rows = np.array([r for r in splits["val_idx"] if str(smiles_arr[r]) in graph_dict], dtype=np.int64)

    train_ds = C2MSStage1Dataset(
        fit_rows, smiles_arr, splits["adduct_arr"], splits["features"], splits["ce_resolved"],
        splits["offsets"], splits["lengths"], splits["mzs"], splits["ints"], graph_dict,
        max_obs_peaks=cfg.max_obs_peaks,
    )
    val_ds = C2MSStage1Dataset(
        val_rows, smiles_arr, splits["adduct_arr"], splits["features"], splits["ce_resolved"],
        splits["offsets"], splits["lengths"], splits["mzs"], splits["ints"], graph_dict,
        max_obs_peaks=cfg.max_obs_peaks,
    )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=4,
        pin_memory=use_amp, collate_fn=collate_c2ms_records, persistent_workers=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=2,
        pin_memory=use_amp, collate_fn=collate_c2ms_records,
    )

    model = DualLineGraphC2MSNet(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"[C2MS] initialized DualLineGraphC2MSNet ({n_params / 1e6:.2f}M params)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=1e-2)
    total_s1_steps = max(1, epochs * len(train_loader))
    warmup_s1 = max(20, int(0.05 * total_s1_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_s1:
            return float(step + 1) / float(warmup_s1)
        prog = min(1.0, float(step - warmup_s1) / float(max(1, total_s1_steps - warmup_s1)))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    @torch.no_grad()
    def _eval_val() -> Dict[str, float]:
        model.eval()
        tot_n = 0
        sums = {"loss": 0.0, "combo": 0.0, "ent_full": 0.0, "ent_sub": 0.0, "cos_sub": 0.0}
        for b in val_loader:
            bg = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                lq = model(bg)
            met = compute_c2ms_spectral_metrics(lq, bg, cfg.sigma_mz_da, cfg.tau_mz_da)
            bs = lq.shape[0]
            tot_n += bs
            sums["loss"] += float(met["loss"].sum().item())
            sums["combo"] += float(met["combo_score"].sum().item())
            sums["ent_full"] += float(met["ent_full"].sum().item())
            sums["ent_sub"] += float(met["ent_sub"].sum().item())
            sums["cos_sub"] += float(met["cos_sub"].sum().item())
        return {k: v / max(tot_n, 1) for k, v in sums.items()}

    ckpt_path = out_dir / "c2ms_linegraph.pt"
    best_val_combo = -1.0
    history = []

    if resume_ckpt is not None and Path(resume_ckpt).exists():
        res_payload = torch.load(resume_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(res_payload["state_dict"], strict=True)
        history = list(res_payload.get("history", []))
        init_val = _eval_val()
        best_val_combo = float(init_val["combo"])
        torch.save({"cfg": asdict(cfg), "state_dict": model.state_dict(), "history": history}, ckpt_path)
        log(f"[C2MS] Warm-started from {resume_ckpt} | init_val_combo={best_val_combo:.5f} "
            f"(ent_full={init_val['ent_full']:.4f}, ent_sub={init_val['ent_sub']:.4f}, cos_sub={init_val['cos_sub']:.4f})")
        torch.manual_seed(seed + 100)
        np.random.seed(seed + 100)
        random.seed(seed + 100)

    swa_state: Optional[Dict[str, torch.Tensor]] = None
    swa_count: int = 0

    # -------------------- STAGE 1: Forward Spectral Entropy Pretraining --------------------
    for ep in range(1, epochs + 1):
        model.train()
        t_ep = time.time()
        loss_acc = 0.0
        combo_acc = 0.0
        n_seen = 0
        for step_i, b in enumerate(train_loader, 1):
            bg = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                lq = model(bg)
            met = compute_c2ms_spectral_metrics(lq, bg, cfg.sigma_mz_da, cfg.tau_mz_da)
            loss = met["loss"].mean()
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

            bs = lq.shape[0]
            loss_acc += float(loss.item()) * bs
            combo_acc += float(met["combo_score"].mean().item()) * bs
            n_seen += bs
            if step_i % 300 == 0:
                log(f"  [Stage1 Ep {ep}/{epochs} step {step_i}/{len(train_loader)}] "
                    f"train_loss={loss_acc / n_seen:.4f} | combo={combo_acc / n_seen:.4f} | {time.time() - t_ep:.1f}s")

        val_m = _eval_val()
        rec = {
            "stage": 1,
            "epoch": ep,
            "train_loss": round(loss_acc / max(n_seen, 1), 5),
            "train_combo": round(combo_acc / max(n_seen, 1), 5),
            **{f"val_{k}": round(v, 5) for k, v in val_m.items()},
            "sec": round(time.time() - t_ep, 1),
        }
        history.append(rec)
        log(f"[Stage1 Ep {ep}/{epochs}] train_combo={rec['train_combo']:.4f} | "
            f"val_combo={val_m['combo']:.4f} (ent_full={val_m['ent_full']:.4f}, ent_sub={val_m['ent_sub']:.4f}, cos_sub={val_m['cos_sub']:.4f}) | "
            f"{rec['sec']:.1f}s")

        if val_m["combo"] > best_val_combo:
            best_val_combo = val_m["combo"]
            torch.save({"cfg": asdict(cfg), "state_dict": model.state_dict(), "history": history}, ckpt_path)

        if swa_start_ep > 0 and ep >= swa_start_ep:
            cur_sd = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
            if swa_state is None:
                swa_state = cur_sd
                swa_count = 1
            else:
                swa_count += 1
                alpha_swa = 1.0 / float(swa_count)
                for k in swa_state:
                    swa_state[k] = (1.0 - alpha_swa) * swa_state[k] + alpha_swa * cur_sd[k]

    if swa_state is not None and swa_count >= 2:
        model.load_state_dict({k: v.to(device) for k, v in swa_state.items()}, strict=True)
        swa_m = _eval_val()
        swa_ckpt_path = out_dir / "c2ms_linegraph_swa.pt"
        history.append({
            "stage": "1_swa",
            "swa_epochs": swa_count,
            **{f"val_{k}": round(v, 5) for k, v in swa_m.items()},
        })
        torch.save({"cfg": asdict(cfg), "state_dict": model.state_dict(), "history": history}, swa_ckpt_path)
        log(f"[Stage1 SWA ({swa_count} eps)] val_combo={swa_m['combo']:.4f} "
            f"(ent_full={swa_m['ent_full']:.4f}, ent_sub={swa_m['ent_sub']:.4f}, cos_sub={swa_m['cos_sub']:.4f}) vs best_single={best_val_combo:.4f}")
        if swa_m["combo"] > best_val_combo:
            best_val_combo = swa_m["combo"]
            torch.save({"cfg": asdict(cfg), "state_dict": model.state_dict(), "history": history}, ckpt_path)

    # Load best Stage 1 checkpoint before Stage 2 Hard-Isomer Contrastive Fine-Tuning
    s1_best = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(s1_best["state_dict"])
    stage1_ckpt_path = out_dir / "c2ms_linegraph_stage1.pt"
    torch.save(s1_best, stage1_ckpt_path)

    # -------------------- STAGE 2: Hard-Isomer Contrastive Fine-Tuning --------------------
    if stage2_steps > 0 and len(decoys_by_smi) >= 100:
        s2_ds = C2MSStage2ContrastiveDataset(train_ds, decoys_by_smi, n_decoys=3)
        s2_loader = DataLoader(
            s2_ds, batch_size=stage2_batch_groups, shuffle=True, num_workers=4,
            pin_memory=use_amp, collate_fn=_collate_stage2_groups, drop_last=True,
        )
        opt_s2 = torch.optim.AdamW(model.parameters(), lr=lr * 0.25, betas=(0.9, 0.95), weight_decay=1e-2)
        sched_s2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s2, T_max=stage2_steps, eta_min=1e-6)

        # Build held-out val isomer accuracy benchmark (true vs 3 decoys on val_rows)
        val_iso_groups = []
        rng_v = random.Random(seed + 7)
        for vi in range(min(len(val_ds), 1200)):
            r = int(val_ds.rows[vi])
            vsmi = str(smiles_arr[r])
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
                chunk = val_iso_groups[st:st + 24]
                bg = _collate_stage2_groups(chunk)
                gsz = int(bg.pop("group_size").item())
                bg = {k: v.to(device, non_blocking=True) for k, v in bg.items()}
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    lq = model(bg)
                met = compute_c2ms_spectral_metrics(lq, bg, cfg.sigma_mz_da, cfg.tau_mz_da)
                sc = met["combo_score"].view(-1, gsz)  # [G, 4]
                hits += int((sc[:, 0] > sc[:, 1:].max(dim=1).values).sum().item())
                margins.extend((sc[:, 0] - sc[:, 1:].max(dim=1).values).cpu().tolist())
            return hits / len(val_iso_groups), float(np.mean(margins))

        base_top1, base_marg = _eval_val_isomer_top1()
        log(f"[Stage2 Init] 4-way hard-regioisomer val Top-1={100.0 * base_top1:.2f}% | margin={base_marg:+.4f} (n={len(val_iso_groups)} groups)")
        best_s2_score = base_top1 + 0.5 * base_marg

        s2_iter = iter(s2_loader)
        t_s2 = time.time()
        tau_nce = 0.06
        loss_run = 0.0
        acc_run = 0.0
        n_run = 0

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
            met = compute_c2ms_spectral_metrics(lq, bg, cfg.sigma_mz_da, cfg.tau_mz_da)

            s1_pos_loss = met["loss"].view(-1, gsz)[:, 0].mean()
            scores_grp = met["combo_score"].view(-1, gsz) / tau_nce  # [G, 4], col 0 is G+
            targets = torch.zeros(scores_grp.shape[0], dtype=torch.long, device=device)
            nce_loss = F.cross_entropy(scores_grp, targets)
            loss = 0.45 * s1_pos_loss + 0.55 * nce_loss

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(opt_s2)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt_s2)
                scaler.update()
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
                s2_crit = v_top1 + 0.5 * v_marg
                log(f"[Stage2 step {step}/{stage2_steps}] train_loss={loss_run / n_run:.4f} | "
                    f"train_4way_acc={100.0 * acc_run / n_run:.1f}% | "
                    f"val_4way_top1={100.0 * v_top1:.2f}% (marg={v_marg:+.4f}) | "
                    f"val_combo={v_m['combo']:.4f} | {time.time() - t_s2:.1f}s")
                history.append({
                    "stage": 2,
                    "step": step,
                    "train_loss": round(loss_run / n_run, 5),
                    "val_4way_top1": round(v_top1, 5),
                    "val_4way_margin": round(v_marg, 5),
                    "val_combo": round(v_m["combo"], 5),
                })
                loss_run = 0.0
                acc_run = 0.0
                n_run = 0
                if s2_crit >= best_s2_score:
                    best_s2_score = s2_crit
                    torch.save({"cfg": asdict(cfg), "state_dict": model.state_dict(), "history": history}, ckpt_path)

    json.dump(history, open(out_dir / "c2ms_history.json", "w"), indent=2)
    log(f"[C2MS] saved final checkpoint to {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.2f} MB)")
    return ckpt_path


def load_c2ms_checkpoint(ckpt_path: Path, device: torch.device) -> DualLineGraphC2MSNet:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = C2MSConfig(**payload.get("cfg", {}))
    net = DualLineGraphC2MSNet(cfg)
    net.load_state_dict(payload["state_dict"], strict=True)
    net.to(device)
    net.eval()
    return net


# ==============================================================================
# 10. Local Self-Test against val_bundle_val_np.pkl
# ==============================================================================
def run_self_test() -> None:
    log("[SelfTest] running DualLineGraphC2MSNet unit + gradient + pool scoring test ...")
    bundle_path = Path("results/plan_s2s_rlvr/exp17_score_centered_rlvr_v8/val_bundle_val_np.pkl")
    assert bundle_path.exists(), f"Missing {bundle_path}"
    b = pickle.load(open(bundle_path, "rb"))

    test_mols = list(b["mols"])[:10]
    recs = []
    for mk in test_mols:
        smi = b["truth"][mk]
        g = extract_c2ms_graph(smi)
        assert g is not None, f"Failed graph extraction for {smi}"
        sp = b["spec_by_mol"][mk][0]
        omz, op = prepare_entropy_weighted_spectrum(sp["mz"], sp["it"])
        recs.append({
            "graph": g,
            "obs_mz": omz,
            "obs_p": op,
            "adduct": sp["adduct"],
            "ion_mode": sp["ion_mode"],
            "prec_mz": sp["prec"],
            "ce_ev": sp.get("ce_resolved", 30.0),
        })

    device = torch.device("cpu")
    net = DualLineGraphC2MSNet(C2MSConfig()).to(device)
    n_params = sum(p.numel() for p in net.parameters())
    log(f"[SelfTest] params={n_params:,} ({n_params / 1e6:.2f}M)")

    batch = collate_c2ms_records(recs)
    net.train()
    lq = net(batch)
    assert torch.isfinite(lq).all(), "Non-finite log_q!"
    prob_sums = torch.exp(lq).flatten(1).sum(dim=1)
    assert torch.allclose(prob_sums, torch.ones_like(prob_sums), atol=1e-4), f"Bad prob sums: {prob_sums}"

    met = compute_c2ms_spectral_metrics(lq, batch)
    loss = met["loss"].mean()
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    loss.backward()
    grad_norms = [p.grad.norm().item() for p in net.parameters() if p.grad is not None]
    assert all(math.isfinite(gn) for gn in grad_norms) and len(grad_norms) > 20, "Broken gradients!"

    # Test pool scoring on 5 real validation pools
    sub_pools = {mk: copy.deepcopy(b["pools"][mk]) for mk in test_mols[:5]} if "copy" in globals() else {
        mk: {ik: dict(e) for ik, e in b["pools"][mk].items()} for mk in test_mols[:5]
    }
    sub_specs = {mk: b["spec_by_mol"][mk] for mk in test_mols[:5]}
    t0 = time.time()
    score_pools_with_c2ms(net, sub_pools, sub_specs, device=device, batch_size=64)
    dt = time.time() - t0
    sample_e = next(iter(sub_pools[test_mols[0]].values()))
    log(f"[SelfTest] scored 5 full candidate pools on CPU in {dt:.2f}s | "
        f"sample c2ms_combo={sample_e['c2ms_combo']:.4f}, iso_z={sample_e['c2ms_iso_z']:+.3f}, iso_gap={sample_e['c2ms_iso_gap']:+.4f}")
    log("[SelfTest] PASSED 100%!")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--data", type=Path, default=Path("/content/ws/s2s_data"))
    ap.add_argument("--out", type=Path, default=Path("/content/results/c2ms_exp18"))
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--stage2_steps", type=int, default=1600)
    ap.add_argument("--batch_size", type=int, default=96)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume_ckpt", type=Path, default=None)
    ap.add_argument("--swa_start_ep", type=int, default=0)
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
    elif args.train:
        train_c2ms_pipeline(
            data_dir=args.data,
            out_dir=args.out,
            epochs=args.epochs,
            stage2_steps=args.stage2_steps,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            resume_ckpt=args.resume_ckpt,
            swa_start_ep=args.swa_start_ep,
        )
    else:
        ap.print_help()
