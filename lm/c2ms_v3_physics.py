"""DualLineGraphC2MSNet v3: Physics-Augmented Forward MS/MS Simulator for Natural Products.

Integrates four first-principles upgrades over DualLineGraphC2MSNet v1/v2 (lm/c2ms_linegraph.py):
  1. F3 Astrophysical Högbom CLEAN Isotope Folding & Fragment Isotope Envelope Gate:
     - Detects pure 13C (+1.003355 Da, separated from +1H +1.007825 Da) and M+2 (37Cl/81Br/34S)
       isotopic satellites on the raw spectrum, folds pure satellite intensity onto its monoisotopic
       parent peak (eliminating false JS divergence on C25-C50 and Cl/Br/S natural products), and
       verifies per-peak observed (n_C_hat, r_M2_hat) against each subgraph's exact (N_C, N_Cl, N_Br, N_S).
  2. F1 Noda 2D-COS Multi-Energy Breakdown Kinetics + F2 OS-CFAR Signal-to-Clutter + F4 Cepstrum:
     - Computes per-peak collision-energy breakdown slope d(log I)/d(CE) across sibling spectra of the
       same molecule (primary k=0,1 ions decay with CE; secondary k=2,3 ions grow with CE), OS-CFAR
       local background clutter prominence, and homomorphic CH2/O/H2O cepstral harmonics.
  3. Hetero-Bridge Triggered k=3 Natural-Product Cascade Subgraphs + 14 Canonical NP Neutral Losses:
     - Extends @njit union-find subgraph enumeration to k=3 cuts triggered by labile hetero-bridges
       (glycosidic C-O, ester, amide + 2-bond ring retro-Diels-Alder or 3-bridge internal cores)
       plus hexose (-162.0528), deoxyhexose (-146.0579), pentose (-132.0423), glucuronide (-176.0321),
       cross-ring 0,3X (-90.0317), 0,2X/HOAc (-60.0211), ketene (-42.0106), and MeOH (-32.0262).
  4. Scaled 5-Layer DualLineGraph + 3-Layer Fragment Competition (d_model=320) with 3-Bond Gathering
     (cut_b1, cut_b2, cut_b3), Subgraph DBE/Elemental Metadata, and Stage-1 SWA + Stage-2 Hard-Isomer InfoNCE.

Strictly 100% de-novo / first-principles (LIB_WEIGHT = 0.0, zero external compound databases).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import random
import sys
import time
from dataclasses import asdict, dataclass
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from numba import njit
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lm.c2ms_linegraph import (
    ATOM_FEAT_DIM,
    BOND_FEAT_DIM,
    C2MS_ADDUCT_VOCAB,
    C2MS_H_SHIFTS,
    MAX_CARRIERS,
    N_H_SHIFTS,
     DualLineGraphLayer,
    SwiGLUFFN,
    _AMU,
    _ELEM_TO_IDX,
    _H_MASS,
    _PAULING_EN,
    _PT,
    _njit_floyd_warshall_and_linegraph,
    _uf_root,
    build_leak_free_c2ms_splits,
    get_c2ms_adduct_info,
    log,
    synthesize_isomer_decoys,
)

RDLogger.DisableLog("rdApp.*")

C13_STEP_DA = 1.003354835
H1_STEP_DA = 1.007825032
M2_STEP_DA = 1.99750  # Covers 37Cl (+1.99705), 81Br (+1.99795), 34S (+1.99580)

# Expanded 14 canonical precursor neutral losses: (nl_id, exact_mass_loss, req_C, req_H, req_N, req_O)
NP_PRECURSOR_NEUTRAL_LOSSES = (
    (1, 18.010564684, 0, 2, 0, 1),    # -H2O
    (2, 36.021129368, 0, 4, 0, 2),    # -2H2O
    (3, 27.994914620, 1, 0, 0, 1),    # -CO
    (4, 43.989829239, 1, 0, 0, 2),    # -CO2
    (5, 17.026549101, 0, 3, 1, 0),    # -NH3
    (6, 46.005479304, 1, 2, 0, 2),    # -CH2O2 (formic acid)
    (7, 32.026214748, 1, 4, 0, 1),    # -CH3OH (methanol)
    (8, 42.010564684, 2, 2, 0, 1),    # -C2H2O (ketene)
    (9, 60.021129368, 2, 4, 0, 2),    # -C2H4O2 (HOAc / 0,2X sugar cross-ring)
    (10, 90.031694052, 3, 6, 0, 3),   # -C3H6O3 (0,3X glycoside cross-ring)
    (11, 132.042258736, 5, 8, 0, 4),  # -C5H8O4 (pentoside: xylose/arabinose)
    (12, 146.057908800, 6, 10, 0, 4), # -C6H10O4 (deoxyhexoside: rhamnose/fucose)
    (13, 162.052823419, 6, 10, 0, 5), # -C6H10O5 (hexoside: glucose/galactose)
    (14, 176.032087988, 6, 8, 0, 6),  # -C6H8O6 (glucuronide)
)

V3_FRAG_META_DIM = 16
V3_SPEC_GLOB_DIM = 16


# ==============================================================================
# 1. @njit 0/1/2/3-Bond Hetero-Cascade Subgraph Enumerator
# ==============================================================================
@njit(cache=True, nogil=True)
def _njit_enumerate_c2ms_v3_subgraphs(
    n_atoms: int,
    atom_w: np.ndarray,
    atom_hs: np.ndarray,
    ea: np.ndarray,
    eb: np.ndarray,
    is_in_ring: np.ndarray,
    is_labile_het: np.ndarray,
    bond_lability: np.ndarray,
    max_frags: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Enumerates unique 0/1/2-bond subgraphs PLUS chemically triggered k=3 hetero-cascade subgraphs:
      - k=3a: 1 labile hetero-bridge cut (e.g. glycosidic/ester/amide) + 2 same-ring cuts (aglycone RDA!)
      - k=3b: top labile hetero-bridge triples isolating multi-substituted cores
    """
    nb = ea.shape[0]
    bridges = np.empty(nb, dtype=np.int32)
    het_bridges = np.empty(nb, dtype=np.int32)
    rings = np.empty(nb, dtype=np.int32)
    n_br = 0
    n_hbr = 0
    n_rg = 0
    for e in range(nb):
        if is_in_ring[e]:
            rings[n_rg] = e
            n_rg += 1
        else:
            bridges[n_br] = e
            n_br += 1
            if is_labile_het[e]:
                het_bridges[n_hbr] = e
                n_hbr += 1

    # Sort het_bridges by descending lability and cap at top 8 to bound k=3 runtime strictly
    if n_hbr > 1:
        for i in range(n_hbr - 1):
            best_j = i
            for j in range(i + 1, n_hbr):
                if bond_lability[het_bridges[j]] > bond_lability[het_bridges[best_j]]:
                    best_j = j
            if best_j != i:
                tmp = het_bridges[i]
                het_bridges[i] = het_bridges[best_j]
                het_bridges[best_j] = tmp
    n_hbr_cap = n_hbr if n_hbr <= 6 else 6

    cap = (
        4
        + 2 * n_br
        + (n_br * (n_br - 1)) // 2
        + n_rg * (n_rg - 1)
        + n_hbr_cap * min(n_rg * (n_rg - 1), 96)
        + (n_hbr_cap * (n_hbr_cap - 1) * (n_hbr_cap - 2)) // 2
    )
    if cap < 32:
        cap = 32
    if cap > 2400:
        cap = 2400

    lo_arr = np.empty(cap, dtype=np.uint64)
    hi_arr = np.empty(cap, dtype=np.uint64)
    b1_arr = np.empty(cap, dtype=np.int16)
    b2_arr = np.empty(cap, dtype=np.int16)
    b3_arr = np.empty(cap, dtype=np.int16)
    nb_arr = np.empty(cap, dtype=np.uint8)
    rc_arr = np.empty(cap, dtype=np.uint8)
    pr_arr = np.empty(cap, dtype=np.float32)

    parent = np.empty(n_atoms, dtype=np.int32)
    comp_lo = np.empty(n_atoms, dtype=np.uint64)
    comp_hi = np.empty(n_atoms, dtype=np.uint64)

    for a in range(n_atoms):
        parent[a] = a
    base_ncomp = n_atoms
    for e in range(nb):
        ra = _uf_root(parent, ea[e])
        rb = _uf_root(parent, eb[e])
        if ra != rb:
            parent[ra] = rb
            base_ncomp -= 1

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
    b3_arr[cnt] = -1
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
                    b3_arr[cnt] = np.int16(-1)
                    nb_arr[cnt] = 1
                    rc_arr[cnt] = 0
                    pr_arr[cnt] = 55.0 + bond_lability[e1]
                    cnt += 1

    # Track valid disconnecting ring-pairs so k=3a (het_bridge + ring_pair) reuses them in O(1)!
    valid_rp_1 = np.empty(min(max(1, (n_rg * (n_rg - 1)) // 2), 128), dtype=np.int16)
    valid_rp_2 = np.empty(min(max(1, (n_rg * (n_rg - 1)) // 2), 128), dtype=np.int16)
    n_vrp = 0

    # k = 2a: cycle-pair cuts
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
            if n_vrp < valid_rp_1.shape[0]:
                valid_rp_1[n_vrp] = np.int16(e1)
                valid_rp_2[n_vrp] = np.int16(e2)
                n_vrp += 1
            for a in range(n_atoms):
                comp_lo[a] = np.uint64(0)
                comp_hi[a] = np.uint64(0)
            for a in range(n_atoms):
                r = _uf_root(parent, a)
                if a < 64:
                    comp_lo[r] |= np.uint64(1) << np.uint64(a)
                elif a < 128:
                    comp_hi[r] |= np.uint64(1) << np.uint64(a - 64)
            prio = 28.0 + 0.5 * (bond_lability[e1] + bond_lability[e2])
            for a in range(n_atoms):
                if parent[a] == a and (comp_lo[a] != full_lo or comp_hi[a] != full_hi):
                    if cnt < cap:
                        lo_arr[cnt] = comp_lo[a]
                        hi_arr[cnt] = comp_hi[a]
                        b1_arr[cnt] = np.int16(e1)
                        b2_arr[cnt] = np.int16(e2)
                        b3_arr[cnt] = np.int16(-1)
                        nb_arr[cnt] = 2
                        rc_arr[cnt] = 1
                        pr_arr[cnt] = prio
                        cnt += 1

    # k = 2b: bridge + bridge internal component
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
                    b3_arr[cnt] = np.int16(-1)
                    nb_arr[cnt] = 2
                    rc_arr[cnt] = 0
                    pr_arr[cnt] = 14.0 + 0.5 * (bond_lability[e1] + bond_lability[e2])
                    cnt += 1

    # k = 3a: Hetero-Bridge (glycoside/ester/amide cleavage) + Disconnecting Ring-Pair (aglycone RDA!)
    max_rp_use = n_vrp if n_vrp <= 32 else 32
    for hi_i in range(n_hbr_cap):
        eb_h = het_bridges[hi_i]
        uh, vh = ea[eb_h], eb[eb_h]
        for rp_i in range(max_rp_use):
            if cnt >= cap:
                break
            er1 = int(valid_rp_1[rp_i])
            er2 = int(valid_rp_2[rp_i])
            for a in range(n_atoms):
                parent[a] = a
            for e in range(nb):
                if e == eb_h or e == er1 or e == er2:
                    continue
                ra = _uf_root(parent, ea[e])
                rb = _uf_root(parent, eb[e])
                if ra != rb:
                    parent[ra] = rb
            # Keep strictly the component(s) incident to BOTH eb_h AND {er1, er2} (true 3-bond product!)
            rh1, rh2 = _uf_root(parent, uh), _uf_root(parent, vh)
            rr1a, rr1b = _uf_root(parent, ea[er1]), _uf_root(parent, eb[er1])
            rr2a, rr2b = _uf_root(parent, ea[er2]), _uf_root(parent, eb[er2])
            for cand_r in (rh1, rh2):
                touches_ring = (cand_r == rr1a) or (cand_r == rr1b) or (cand_r == rr2a) or (cand_r == rr2b)
                if touches_ring and cnt < cap:
                    mlo = np.uint64(0)
                    mhi = np.uint64(0)
                    acnt = 0
                    for a in range(n_atoms):
                        if _uf_root(parent, a) == cand_r:
                            acnt += 1
                            if a < 64:
                                mlo |= np.uint64(1) << np.uint64(a)
                            elif a < 128:
                                mhi |= np.uint64(1) << np.uint64(a - 64)
                    if acnt >= 3 and (mlo != full_lo or mhi != full_hi):
                        lo_arr[cnt] = mlo
                        hi_arr[cnt] = mhi
                        b1_arr[cnt] = np.int16(eb_h)
                        b2_arr[cnt] = np.int16(er1)
                        b3_arr[cnt] = np.int16(er2)
                        nb_arr[cnt] = 3
                        rc_arr[cnt] = 1
                        pr_arr[cnt] = 8.0 + 0.4 * bond_lability[eb_h] + 0.3 * (bond_lability[er1] + bond_lability[er2])
                        cnt += 1

    # k = 3b: Triple Labile Hetero-Bridge Core (e.g. di-glycosides / tri-esters losing 3 side groups)
    for i1 in range(n_hbr_cap):
        e1 = het_bridges[i1]
        for i2 in range(i1 + 1, n_hbr_cap):
            e2 = het_bridges[i2]
            for i3 in range(i2 + 1, n_hbr_cap):
                if cnt >= cap:
                    break
                e3 = het_bridges[i3]
                for a in range(n_atoms):
                    parent[a] = a
                for e in range(nb):
                    if e == e1 or e == e2 or e == e3:
                        continue
                    ra = _uf_root(parent, ea[e])
                    rb = _uf_root(parent, eb[e])
                    if ra != rb:
                        parent[ra] = rb
                s1a, s1b = _uf_root(parent, ea[e1]), _uf_root(parent, eb[e1])
                s2a, s2b = _uf_root(parent, ea[e2]), _uf_root(parent, eb[e2])
                s3a, s3b = _uf_root(parent, ea[e3]), _uf_root(parent, eb[e3])
                for cr in (s1a, s1b):
                    if (cr == s2a or cr == s2b) and (cr == s3a or cr == s3b) and cnt < cap:
                        mlo = np.uint64(0)
                        mhi = np.uint64(0)
                        acnt = 0
                        for a in range(n_atoms):
                            if _uf_root(parent, a) == cr:
                                acnt += 1
                                if a < 64:
                                    mlo |= np.uint64(1) << np.uint64(a)
                                elif a < 128:
                                    mhi |= np.uint64(1) << np.uint64(a - 64)
                        if acnt >= 4:
                            lo_arr[cnt] = mlo
                            hi_arr[cnt] = mhi
                            b1_arr[cnt] = np.int16(e1)
                            b2_arr[cnt] = np.int16(e2)
                            b3_arr[cnt] = np.int16(e3)
                            nb_arr[cnt] = 3
                            rc_arr[cnt] = 0
                            pr_arr[cnt] = 7.5 + 0.33 * (bond_lability[e1] + bond_lability[e2] + bond_lability[e3])
                            cnt += 1

    order = np.argsort(-pr_arr[:cnt])
    u_lo = np.empty(max_frags, dtype=np.uint64)
    u_hi = np.empty(max_frags, dtype=np.uint64)
    u_b1 = np.empty(max_frags, dtype=np.int16)
    u_b2 = np.empty(max_frags, dtype=np.int16)
    u_b3 = np.empty(max_frags, dtype=np.int16)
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
            u_b3[n_uniq] = b3_arr[idx]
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
        u_b3[:n_uniq],
        u_nb[:n_uniq],
        u_rc[:n_uniq],
        frag_mass,
        frag_hs,
    )


# ==============================================================================
# 2. V3 Graph Extraction (With Exact Per-Subgraph Elemental & Isotope Ratios)
# ==============================================================================
def extract_c2ms_v3_graph(
    smi: str,
    max_atoms: int = 112,
    max_bonds: int = 128,
    max_frags: int = 384,
) -> Optional[Dict[str, Any]]:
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

    is_carbonyl_c = [False] * n_atoms
    is_pi_atom = [False] * n_atoms
    elem_counts = {6: 0, 1: 0, 7: 0, 8: 0, 16: 0, 17: 0, 35: 0}

    atom_feat = np.zeros((n_atoms, ATOM_FEAT_DIM), dtype=np.float32)
    atom_w = np.empty(n_atoms, dtype=np.float64)
    atom_hs = np.empty(n_atoms, dtype=np.int16)
    atom_z = np.empty(n_atoms, dtype=np.int16)

    for a in mol.GetAtoms():
        idx = a.GetIdx()
        z = a.GetAtomicNum()
        atom_z[idx] = z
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
                    if b.GetOtherAtom(a).GetAtomicNum() in (7, 8, 16):
                        is_carbonyl_c[idx] = True
                        break

        e_pos = _ELEM_TO_IDX.get(z, 12)
        atom_feat[idx, e_pos] = 1.0
        atom_feat[idx, 13 + deg] = 1.0
        atom_feat[idx, 19 + min(nhs, 4)] = 1.0
        fc_pos = 0 if fc == -1 else (1 if fc == 0 else (2 if fc == 1 else 3))
        atom_feat[idx, 24 + fc_pos] = 1.0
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
    is_labile_het = np.zeros(n_bonds, dtype=np.bool_)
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

        # Trigger k=3 cascades on non-terminal exocyclic hetero/ester/amide/glycosidic bridges
        if (not in_r) and bt == Chem.BondType.SINGLE and au.GetDegree() > 1 and av.GetDegree() > 1:
            if is_cx_single or is_amide_ester or is_alpha_co:
                is_labile_het[bi] = True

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
            + (2.2 if is_cx_single else 0.0)
            + (1.5 if is_alpha_co else 0.0)
            + (1.2 if is_allyl_benzyl else 0.0)
            + en_diff
        )

    if n_bonds > 0:
        atom_dist, bond_motif = _njit_floyd_warshall_and_linegraph(n_atoms, ea, eb, bond_ring_bitmask)
    else:
        atom_dist = np.zeros((n_atoms, n_atoms), dtype=np.uint8)
        bond_motif = np.zeros((1, 1), dtype=np.uint8)

    valid_nls = []
    total_mass = float(atom_w.sum())
    total_hs = int(atom_hs.sum())
    for nl_id, nl_m, rc, rh, rn, ro in NP_PRECURSOR_NEUTRAL_LOSSES:
        if (
            total_mass - nl_m >= 45.0
            and elem_counts[6] >= rc
            and elem_counts[1] >= rh
            and elem_counts[7] >= rn
            and elem_counts[8] >= ro
        ):
            valid_nls.append((nl_id, nl_m, rc, rh, rn, ro))

    sub_budget = max(16, max_frags - len(valid_nls))
    if n_bonds > 0:
        (
            masks_bool,
            cut_b1,
            cut_b2,
            cut_b3,
            n_broken,
            is_ring_c,
            frag_mass,
            frag_hs,
        ) = _njit_enumerate_c2ms_v3_subgraphs(
            n_atoms, atom_w, atom_hs, ea, eb, is_in_ring, is_labile_het, bond_lability, sub_budget
        )
    else:
        masks_bool = np.ones((1, n_atoms), dtype=np.bool_)
        cut_b1 = np.array([-1], dtype=np.int16)
        cut_b2 = np.array([-1], dtype=np.int16)
        cut_b3 = np.array([-1], dtype=np.int16)
        n_broken = np.array([0], dtype=np.uint8)
        is_ring_c = np.array([0], dtype=np.uint8)
        frag_mass = np.array([total_mass], dtype=np.float64)
        frag_hs = np.array([total_hs], dtype=np.int16)

    n_sub = masks_bool.shape[0]
    nl_type = np.zeros(n_sub + len(valid_nls), dtype=np.uint8)

    # Exact elemental counts on topological subgraphs
    is_c = (atom_z == 6).astype(np.int16)
    is_n = (atom_z == 7).astype(np.int16)
    is_o = (atom_z == 8).astype(np.int16)
    is_s = (atom_z == 16).astype(np.int16)
    is_cl = (atom_z == 17).astype(np.int16)
    is_br = (atom_z == 35).astype(np.int16)

    frag_nc = masks_bool.dot(is_c).astype(np.int16)
    frag_nn = masks_bool.dot(is_n).astype(np.int16)
    frag_no = masks_bool.dot(is_o).astype(np.int16)
    frag_ns = masks_bool.dot(is_s).astype(np.int16)
    frag_ncl = masks_bool.dot(is_cl).astype(np.int16)
    frag_nbr = masks_bool.dot(is_br).astype(np.int16)

    if valid_nls:
        n_vnl = len(valid_nls)
        nl_masks = np.ones((n_vnl, n_atoms), dtype=np.bool_)
        nl_b = np.full(n_vnl, -1, dtype=np.int16)
        nl_nb = np.zeros(n_vnl, dtype=np.uint8)
        nl_rc = np.zeros(n_vnl, dtype=np.uint8)
        nl_mass = np.array([total_mass - x[1] for x in valid_nls], dtype=np.float64)
        nl_hs = np.array([max(0, total_hs - x[3]) for x in valid_nls], dtype=np.int16)
        nl_nc = np.array([max(0, elem_counts[6] - x[2]) for x in valid_nls], dtype=np.int16)
        nl_nn = np.array([max(0, elem_counts[7] - x[4]) for x in valid_nls], dtype=np.int16)
        nl_no = np.array([max(0, elem_counts[8] - x[5]) for x in valid_nls], dtype=np.int16)
        nl_ns = np.full(n_vnl, elem_counts[16], dtype=np.int16)
        nl_ncl = np.full(n_vnl, elem_counts[17], dtype=np.int16)
        nl_nbr = np.full(n_vnl, elem_counts[35], dtype=np.int16)
        for idx_nl, x in enumerate(valid_nls):
            nl_type[n_sub + idx_nl] = np.uint8(x[0])

        masks_bool = np.concatenate([masks_bool, nl_masks], axis=0)
        cut_b1 = np.concatenate([cut_b1, nl_b], axis=0)
        cut_b2 = np.concatenate([cut_b2, nl_b], axis=0)
        cut_b3 = np.concatenate([cut_b3, nl_b], axis=0)
        n_broken = np.concatenate([n_broken, nl_nb], axis=0)
        is_ring_c = np.concatenate([is_ring_c, nl_rc], axis=0)
        frag_mass = np.concatenate([frag_mass, nl_mass], axis=0)
        frag_hs = np.concatenate([frag_hs, nl_hs], axis=0)
        frag_nc = np.concatenate([frag_nc, nl_nc], axis=0)
        frag_nn = np.concatenate([frag_nn, nl_nn], axis=0)
        frag_no = np.concatenate([frag_no, nl_no], axis=0)
        frag_ns = np.concatenate([frag_ns, nl_ns], axis=0)
        frag_ncl = np.concatenate([frag_ncl, nl_ncl], axis=0)
        frag_nbr = np.concatenate([frag_nbr, nl_nbr], axis=0)

    n_frags = masks_bool.shape[0]
    atom_cnts = masks_bool.sum(axis=1).astype(np.float32)

    # Theoretical M+1 and M+2 intensity ratios per fragment (used in neural meta + isotope compatibility!)
    frag_r_m1 = (0.010816 * frag_nc.astype(np.float32) + 0.00368 * frag_nn.astype(np.float32))
    frag_r_m2 = (
        0.3196 * frag_ncl.astype(np.float32)
        + 0.9728 * frag_nbr.astype(np.float32)
        + 0.0452 * frag_ns.astype(np.float32)
        + 0.5 * (0.010816 * frag_nc.astype(np.float32)) ** 2
    )
    # Double-bond equivalent / Ring-plus-double-bond index (RDB = C - (H+Cl+Br)/2 + N/2 + 1)
    frag_rdb = np.maximum(
        0.0,
        frag_nc.astype(np.float32)
        - 0.5 * (frag_hs.astype(np.float32) + frag_ncl.astype(np.float32) + frag_nbr.astype(np.float32))
        + 0.5 * frag_nn.astype(np.float32)
        + 1.0,
    )

    frag_meta = np.zeros((n_frags, V3_FRAG_META_DIM), dtype=np.float32)
    # Cols 0..7 match FRAG_META_DIM=8 of c2ms_linegraph.py 1-to-1 for exact Net2Deeper warm-start!
    frag_meta[:, 0] = (n_broken == 0).astype(np.float32)
    frag_meta[:, 1] = (n_broken == 1).astype(np.float32)
    frag_meta[:, 2] = (n_broken == 2).astype(np.float32)
    frag_meta[:, 3] = is_ring_c.astype(np.float32)
    frag_meta[:, 4] = (nl_type > 0).astype(np.float32)
    frag_meta[:, 5] = (frag_mass / max(total_mass, 1.0)).astype(np.float32)
    frag_meta[:, 6] = atom_cnts / max(float(n_atoms), 1.0)
    frag_meta[:, 7] = frag_hs.astype(np.float32) / np.maximum(atom_cnts * 2.0, 1.0)
    # Cols 8..15: V3 k=3 hetero-cascade, elemental stoichiometry, RDB, and exact M+1/M+2 isotope ratios
    frag_meta[:, 8] = (n_broken == 3).astype(np.float32)
    frag_meta[:, 9] = frag_nc.astype(np.float32) / 50.0
    frag_meta[:, 10] = frag_no.astype(np.float32) / 20.0
    frag_meta[:, 11] = frag_nn.astype(np.float32) / 10.0
    frag_meta[:, 12] = (frag_ncl + frag_nbr + frag_ns).astype(np.float32) / 4.0
    frag_meta[:, 13] = frag_rdb / 20.0
    frag_meta[:, 14] = frag_r_m1
    frag_meta[:, 15] = np.minimum(frag_r_m2, 2.5)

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
        "cut_b3": cut_b3,
        "nl_type": nl_type,
        "is_sub": (n_broken >= 1) | (nl_type >= 11),  # Glycoside cleavages (>=132 Da) count as diagnostic subfragments!
        "frag_meta": frag_meta.astype(np.float16),
        "frag_r_m1": frag_r_m1.astype(np.float16),
        "frag_r_m2": frag_r_m2.astype(np.float16),
        "frag_mass": frag_mass,
        "frag_hs": frag_hs,
    }


# ==============================================================================
# 3. Cross-Disciplinary Spectrum Preparation (F1 2D-COS + F2 OS-CFAR + F3 CLEAN + F4 Cepstrum)
# ==============================================================================
def prepare_clean_f1234_spectrum(
    mzs_raw: np.ndarray,
    ints_raw: np.ndarray,
    prec_mz: float,
    ce_ev: float,
    sibling_specs: Optional[Sequence[Tuple[np.ndarray, np.ndarray, float]]] = None,
    max_peaks: int = 96,
    min_rel_int: float = 0.004,
) -> Dict[str, Any]:
    """Applies:
      - F3 Högbom CLEAN: detects pure 13C (+1.003355 Da) and M+2 (+1.9975 Da) satellites, folds pure
        satellite energy back into the monoisotopic parent peak, and records per-peak (r_m1_obs, r_m2_obs).
      - F2 Radar OS-CFAR: estimates local grass clutter floor in +-15 Da window, suppresses pure clutter spikes.
      - F1 Noda 2D-COS Breakdown Kinetics: computes per-peak CE slope d(log p)/d(CE) across sibling spectra.
      - F4 Cepstrum: extracts 6 canonical mass-difference harmonic energies (14.016 CH2, 15.995 O, 18.011 H2O,
        27.995 CO, 42.011 C2H2O, 162.053 Hexose) into global spectral regime conditioning.
    """
    mzs = np.asarray(mzs_raw, dtype=np.float64)
    ints = np.asarray(ints_raw, dtype=np.float64)
    valid = np.isfinite(mzs) & np.isfinite(ints) & (ints > 0.0) & (mzs >= 25.0)
    if not np.any(valid):
        return {
            "obs_mz": np.array([100.0], dtype=np.float64),
            "obs_p": np.array([1.0], dtype=np.float32),
            "obs_r_m1": np.array([-1.0], dtype=np.float32),
            "obs_r_m2": np.array([-1.0], dtype=np.float32),
            "obs_ce_slope": np.array([0.0], dtype=np.float32),
            "spec_glob": np.zeros(V3_SPEC_GLOB_DIM, dtype=np.float32),
        }

    mzs = mzs[valid]
    ints = ints[valid]
    ord_m = np.argsort(mzs)
    mzs = mzs[ord_m]
    ints = ints[ord_m]
    imax = float(ints.max())
    ints = ints / max(imax, 1e-12)
    N = len(mzs)

    # --- F3: Högbom CLEAN Isotope Detection & Satellite Folding ---
    folded_ints = ints.copy()
    is_pure_sat = np.zeros(N, dtype=np.bool_)
    obs_r_m1_full = np.full(N, -1.0, dtype=np.float32)
    obs_r_m2_full = np.full(N, -1.0, dtype=np.float32)

    desc_i = np.argsort(-ints)
    for idx_p in desc_i:
        if is_pure_sat[idx_p] or ints[idx_p] < 0.008:
            continue
        mi = mzs[idx_p]
        ii = ints[idx_p]
        max_c = max(2.0, mi / 12.0 + 1.5)

        # Check 13C satellite (+1.003355 Da, strictly closer than +1H +1.007825 Da)
        t_c13 = mi + C13_STEP_DA
        pos = int(np.searchsorted(mzs, t_c13))
        best_j, best_d = -1, 0.0022
        for cj in (pos - 1, pos, pos + 1):
            if 0 <= cj < N and cj != idx_p and not is_pure_sat[cj]:
                d13 = abs(mzs[cj] - t_c13)
                dh1 = abs(mzs[cj] - (mi + H1_STEP_DA))
                if d13 <= best_d and d13 < 0.42 * dh1:
                    best_d = d13
                    best_j = cj
        if best_j >= 0:
            r13 = ints[best_j] / max(ii, 1e-9)
            if 0.006 <= r13 <= 0.0120 * max_c:
                obs_r_m1_full[idx_p] = float(r13)
                # Fold pure 13C satellite energy back into monoisotopic parent
                if r13 <= 0.0112 * max_c and ints[best_j] < 0.55 * ii:
                    folded_ints[idx_p] += 0.85 * ints[best_j]
                    folded_ints[best_j] *= 0.10
                    is_pure_sat[best_j] = True

        # Check M+2 satellite (37Cl / 81Br / 34S at +1.9975 Da, strictly below +2H +2.01565 Da)
        t_m2 = mi + M2_STEP_DA
        pos2 = int(np.searchsorted(mzs, t_m2))
        best_k, best_dk = -1, 0.0060
        for ck in (pos2 - 1, pos2, pos2 + 1):
            if 0 <= ck < N and ck != idx_p and not is_pure_sat[ck]:
                dk = abs(mzs[ck] - t_m2)
                dh2 = abs(mzs[ck] - (mi + 2.0 * H1_STEP_DA))
                if dk <= best_dk and dk < 0.35 * dh2:
                    best_dk = dk
                    best_k = ck
        if best_k >= 0:
            rm2 = ints[best_k] / max(ii, 1e-9)
            if 0.025 <= rm2 <= 1.85:
                obs_r_m2_full[idx_p] = float(rm2)
                # Only fold clear Cl/Br M+2 satellites when M+1 or precursor confirms halogen regime
                if 0.24 <= rm2 <= 1.35 and abs(mzs[best_k] - (mi + 1.9975)) <= 0.0035:
                    folded_ints[idx_p] += 0.80 * ints[best_k]
                    folded_ints[best_k] *= 0.15
                    is_pure_sat[best_k] = True

    # --- F2: Fast Vectorized OS-CFAR Local Clutter Estimation (+-15 Da sliding window) ---
    left_w = np.searchsorted(mzs, mzs - 15.0, side="left")
    right_w = np.searchsorted(mzs, mzs + 15.0, side="right")
    win_cnt = np.maximum(right_w - left_w, 1)
    clutter_boost = np.ones(N, dtype=np.float64)
    if N >= 12:
        for i_pk in range(N):
            lw, rw = int(left_w[i_pk]), int(right_w[i_pk])
            if rw - lw >= 6:
                local_q = float(np.partition(ints[lw:rw], (rw - lw) // 2)[(rw - lw) // 2])
                snr_loc = folded_ints[i_pk] / max(local_q, 5e-4)
                if snr_loc < 1.8 and folded_ints[i_pk] < 0.02:
                    clutter_boost[i_pk] = 0.35

    eff_ints = folded_ints * clutter_boost
    keep = (~is_pure_sat) & (eff_ints >= min_rel_int * float(eff_ints.max()))
    if int(keep.sum()) < 3:
        keep = eff_ints > 0.0

    sel_idx = np.flatnonzero(keep)
    if len(sel_idx) > max_peaks:
        top_sub = np.argpartition(-eff_ints[sel_idx], max_peaks - 1)[:max_peaks]
        sel_idx = np.sort(sel_idx[top_sub])

    omz = mzs[sel_idx]
    raw_sel = eff_ints[sel_idx]
    p = raw_sel / max(float(raw_sel.sum()), 1e-12)
    s_raw = float(-np.sum(p * np.log(np.maximum(p, 1e-12))))
    if s_raw < 3.0:
        w = 0.25 + 0.25 * max(s_raw, 0.0)
        pw = np.power(p, w)
        p = pw / float(pw.sum())

    obs_r_m1 = obs_r_m1_full[sel_idx]
    obs_r_m2 = obs_r_m2_full[sel_idx]

    # --- F1: Multi-Energy Noda 2D-COS Breakdown Slope across Sibling Spectra ---
    K = len(omz)
    ce_slope = np.zeros(K, dtype=np.float32)
    ce_span_ev = 0.0
    ce_rel_pos = 0.5
    n_sib = 1
    if sibling_specs is not None and len(sibling_specs) >= 2:
        sib_ces = np.array([float(s[2]) for s in sibling_specs], dtype=np.float64)
        ce_min, ce_max = float(sib_ces.min()), float(sib_ces.max())
        ce_span_ev = ce_max - ce_min
        n_sib = len(sibling_specs)
        if ce_span_ev >= 4.0:
            ce_rel_pos = float(np.clip((ce_ev - ce_min) / max(ce_span_ev, 1e-3), 0.0, 1.0))
            mat_logp = np.full((n_sib, K), -7.5, dtype=np.float64)
            for s_i, (smz, sit, _) in enumerate(sibling_specs):
                if len(smz) == 0:
                    continue
                sit_n = sit / max(float(sit.sum()), 1e-12)
                idx_r = np.clip(np.searchsorted(smz, omz), 0, len(smz) - 1)
                idx_l = np.clip(idx_r - 1, 0, len(smz) - 1)
                use_l = np.abs(smz[idx_l] - omz) < np.abs(smz[idx_r] - omz)
                best_pos = np.where(use_l, idx_l, idx_r)
                dm_s = np.abs(smz[best_pos] - omz)
                hit_s = dm_s <= 0.015
                mat_logp[s_i, hit_s] = np.log(np.maximum(sit_n[best_pos[hit_s]], 5e-4))
            ce_centered = (sib_ces - sib_ces.mean()) / 25.0
            denom_ce = float(np.sum(ce_centered ** 2))
            if denom_ce > 1e-5:
                slopes = (ce_centered[:, None] * (mat_logp - mat_logp.mean(axis=0, keepdims=True))).sum(axis=0) / denom_ce
                ce_slope = np.clip(slopes, -3.0, 3.0).astype(np.float32)

    # --- F4: Pairwise Neutral-Loss / Cepstral Harmonic Summary & Precursor Isotope Summary ---
    spec_glob = np.zeros(V3_SPEC_GLOB_DIM, dtype=np.float32)
    prec_surv = float(p[np.abs(omz - prec_mz) <= 1.5].sum())
    prod_mask = omz < (prec_mz - 3.5)
    prod_frac = float(p[prod_mask].sum())
    # Highest-m/z intense ion isotope estimates (proxy for molecular C & Cl/Br count!)
    prec_like = np.flatnonzero((np.abs(omz - prec_mz) <= 0.5) & (obs_r_m1 >= 0.0))
    if len(prec_like) > 0:
        spec_glob[0] = float(obs_r_m1[prec_like[0]] / 0.010816) / 50.0  # Estimated precursor n_C / 50
        spec_glob[1] = 1.0
    max_m2 = float(obs_r_m2.max()) if K > 0 else -1.0
    spec_glob[2] = max(0.0, max_m2)
    spec_glob[3] = 1.0 if max_m2 >= 0.22 else 0.0  # Halogen signature flag!
    spec_glob[4] = float(s_raw) / 5.0
    spec_glob[5] = prec_surv
    spec_glob[6] = prod_frac
    spec_glob[7] = float(min(K, max_peaks)) / float(max_peaks)
    spec_glob[8] = float(min(n_sib, 8)) / 8.0
    spec_glob[9] = float(min(ce_span_ev, 80.0)) / 80.0
    spec_glob[10] = float(ce_rel_pos)

    # 5 canonical Neutral-Loss / Cepstral lag energies: CH2 (14.0157), H2O (18.0106), CO (27.9949), C2H2O (42.0106), Hexose (162.0528)
    if K >= 2:
        top_k_cep = min(K, 32)
        tk_idx = np.argsort(-p)[:top_k_cep]
        mz_c = omz[tk_idx]
        w_c = np.sqrt(p[tk_idx])
        dm_mat = np.abs(mz_c[:, None] - mz_c[None, :])
        ww_mat = w_c[:, None] * w_c[None, :]
        lags = (14.01565, 18.01056, 27.99491, 42.01056, 162.05282)
        for li, lag_da in enumerate(lags):
            # Include direct precursor neutral loss too!
            nl_prec_hit = float(np.sum(p[np.abs((prec_mz - omz) - lag_da) <= 0.012]))
            pair_hit = float(np.sum(ww_mat[np.abs(dm_mat - lag_da) <= 0.010])) * 0.5
            spec_glob[11 + li] = float(np.tanh(2.5 * (nl_prec_hit + pair_hit)))

    return {
        "obs_mz": omz,
        "obs_p": p.astype(np.float32),
        "obs_r_m1": obs_r_m1,
        "obs_r_m2": obs_r_m2,
        "obs_ce_slope": ce_slope,
        "spec_glob": spec_glob,
    }


# ==============================================================================
# 4. DualLineGraphC2MSNetV3 Architecture
# ==============================================================================
@dataclass
class C2MSV3Config:
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 4
    n_extra_layers: int = 1
    n_frag_layers: int = 2
    n_extra_frag_layers: int = 1
    dropout: float = 0.05
    max_atoms: int = 112
    max_bonds: int = 128
    max_frags: int = 384
    max_obs_peaks: int = 96
    sigma_mz_da: float = 0.0070
    tau_mz_da: float = 0.0180


class DualLineGraphC2MSNetV3(nn.Module):
    """Physics-augmented primal-atom + bond line-graph MS/MS simulator (v3) with Net2Deeper warm-start."""

    def __init__(self, cfg: Optional[C2MSV3Config] = None):
        super().__init__()
        self.cfg = cfg or C2MSV3Config()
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

        self.adduct_emb = nn.Embedding(len(C2MS_ADDUCT_VOCAB), 32)
        freqs = 2.0 ** torch.linspace(0.0, 5.0, 12)
        self.register_buffer("fourier_freqs", freqs, persistent=False)
        # 32 (adduct) + 72 (fourier) + 7 (scalars) + 16 (F1-F4 spec_glob) = 127
        self.cond_in = nn.Sequential(
            nn.Linear(32 + 72 + 7 + V3_SPEC_GLOB_DIM, d),
            nn.SiLU(),
            nn.Linear(d, d),
            nn.LayerNorm(d),
        )

        self.layers = nn.ModuleList([
            DualLineGraphLayer(d_model=d, n_heads=self.cfg.n_heads, dropout=self.cfg.dropout)
            for _ in range(self.cfg.n_layers)
        ])
        self.extra_layers = nn.ModuleList([
            DualLineGraphLayer(d_model=d, n_heads=self.cfg.n_heads, dropout=self.cfg.dropout)
            for _ in range(self.cfg.n_extra_layers)
        ])
        # Zero-init residual gates on Net2Deeper extra DualLineGraph layers so Step 0 is exact v2 SWA!
        self.extra_layer_gates = nn.Parameter(torch.zeros(max(self.cfg.n_extra_layers, 1), 3))

        self.nl_emb = nn.Embedding(16, 32)
        self.meta_proj = nn.Linear(V3_FRAG_META_DIM, 32)
        self.z_cut3_gate = nn.Parameter(torch.tensor(0.0))
        # [h_in_mean, h_in_max, h_out_mean, z_cut_sum, y_glob, nl_emb(32), meta(32)] = 5*d + 64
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
        self.extra_frag_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d,
                nhead=self.cfg.n_heads,
                dim_feedforward=d * 3,
                dropout=self.cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(self.cfg.n_extra_frag_layers)
        ])
        self.extra_frag_gates = nn.Parameter(torch.zeros(max(self.cfg.n_extra_frag_layers, 1)))

        self.intensity_head = nn.Sequential(
            nn.Linear(2 * d, d),
            nn.SiLU(),
            nn.Dropout(self.cfg.dropout),
            nn.Linear(d, MAX_CARRIERS * N_H_SHIFTS),
        )
        # Predicts expected CE breakdown slope per fragment (primary k=0,1 < 0, cascade k=2,3 > 0)
        self.ce_slope_head = nn.Sequential(
            nn.Linear(2 * d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 1),
        )
        nn.init.zeros_(self.ce_slope_head[2].weight)
        nn.init.zeros_(self.ce_slope_head[2].bias)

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
        spec_glob: torch.Tensor,
    ) -> torch.Tensor:
        ce_norm = ce_ev.clamp(2.0, 180.0) / 50.0
        nce_norm = (ce_ev.clamp(2.0, 180.0) * 500.0 / prec_mz.clamp(min=80.0)) / 50.0
        m_norm = torch.log(total_mass.clamp(min=50.0) / 300.0)

        f_in = torch.stack([ce_norm, nce_norm, m_norm], dim=-1).unsqueeze(-1) * self.fourier_freqs * math.pi
        fourier = torch.cat([torch.sin(f_in), torch.cos(f_in)], dim=-1).flatten(start_dim=1)

        scalars = torch.stack([
            ion_mode,
            ce_norm,
            nce_norm,
            m_norm,
            c0_mass / 50.0,
            c1_mass / 50.0,
            c1_valid.to(ce_norm.dtype),
        ], dim=-1)
        x = torch.cat([self.adduct_emb(adduct_id), fourier, scalars, spec_glob.to(ce_norm.dtype)], dim=-1)
        return self.cond_in(x)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (log_q [B, F, 2, 7] float32, pred_ce_slope [B, F] float32)."""
        atom_feat = batch["atom_feat"]
        bond_feat = batch["bond_feat"]
        atom_valid = batch["atom_valid"]
        bond_valid = batch["bond_valid"]
        frag_valid = batch["frag_valid"]
        frag_atom_mask = batch["frag_atom_mask"]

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
            batch["spec_glob"],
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
        for li, ex_layer in enumerate(self.extra_layers):
            h_new, z_new, y_new = ex_layer(
                h_atom, z_bond, y_glob,
                batch["atom_dist"],
                batch["bond_motif"],
                batch["ea"],
                batch["eb"],
                batch["inc_mask"],
                atom_valid,
                bond_valid,
            )
            gates = torch.tanh(self.extra_layer_gates[li]).to(h_atom.dtype)
            h_atom = h_atom + gates[0] * (h_new - h_atom)
            z_bond = z_bond + gates[1] * (z_new - z_bond)
            y_glob = y_glob + gates[2] * (y_new - y_glob)

        bsz, n_f, _ = frag_atom_mask.shape
        d = h_atom.shape[-1]

        fmask_f = frag_atom_mask.to(h_atom.dtype)
        in_cnt = fmask_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        in_sum = torch.bmm(fmask_f, h_atom)
        h_in_mean = in_sum / in_cnt

        tot_cnt = atom_valid.to(h_atom.dtype).sum(dim=1, keepdim=True).unsqueeze(-1)
        tot_sum = h_atom.sum(dim=1, keepdim=True)
        out_cnt = (tot_cnt - fmask_f.sum(dim=-1, keepdim=True)).clamp(min=1.0)
        h_out_mean = (tot_sum - in_sum) / out_cnt

        neg_inf = torch.tensor(-1e4, dtype=h_atom.dtype, device=h_atom.device)
        max_chunks = []
        for f0 in range(0, n_f, 96):
            fm_c = frag_atom_mask[:, f0:f0 + 96, :].unsqueeze(-1)
            hm_c = torch.where(fm_c, h_atom.unsqueeze(1), neg_inf).max(dim=2).values
            hm_c = torch.where(fm_c.any(dim=2), hm_c, torch.zeros_like(hm_c))
            max_chunks.append(hm_c)
        h_in_max = torch.cat(max_chunks, dim=1)

        cb1 = batch["cut_b1"]
        cb2 = batch["cut_b2"]
        cb3 = batch["cut_b3"]
        z1 = torch.gather(z_bond, 1, cb1.clamp(min=0).unsqueeze(-1).expand(-1, -1, d))
        z2 = torch.gather(z_bond, 1, cb2.clamp(min=0).unsqueeze(-1).expand(-1, -1, d))
        z3 = torch.gather(z_bond, 1, cb3.clamp(min=0).unsqueeze(-1).expand(-1, -1, d))
        g_c3 = torch.sigmoid(self.z_cut3_gate).to(z_bond.dtype)
        z_cut = (
            z1 * (cb1 >= 0).unsqueeze(-1).to(z_bond.dtype)
            + z2 * (cb2 >= 0).unsqueeze(-1).to(z_bond.dtype)
            + g_c3 * z3 * (cb3 >= 0).unsqueeze(-1).to(z_bond.dtype)
        )

        y_exp = y_glob.unsqueeze(1).expand(-1, n_f, -1)
        t_in = torch.cat([
            h_in_mean,
            h_in_max,
            h_out_mean,
            z_cut,
            y_exp,
            self.nl_emb(batch["nl_type"].clamp(0, 15)),
            self.meta_proj(batch["frag_meta"]),
        ], dim=-1)
        frag_tok = self.frag_token_proj(t_in) * frag_valid.unsqueeze(-1).to(h_atom.dtype)
        frag_tok = self.frag_competition(frag_tok, src_key_padding_mask=~frag_valid)
        for fi, ex_flayer in enumerate(self.extra_frag_layers):
            ft_new = ex_flayer(frag_tok, src_key_padding_mask=~frag_valid)
            fg = torch.tanh(self.extra_frag_gates[fi]).to(frag_tok.dtype)
            frag_tok = frag_tok + fg * (ft_new - frag_tok)
        frag_tok = frag_tok * frag_valid.unsqueeze(-1).to(h_atom.dtype)

        cat_out = torch.cat([frag_tok, y_exp], dim=-1)
        logits = self.intensity_head(cat_out).view(bsz, n_f, MAX_CARRIERS, N_H_SHIFTS)
        pred_slope = torch.tanh(self.ce_slope_head(cat_out).squeeze(-1)) * 3.0

        with torch.amp.autocast("cuda", enabled=False):
            logits_f32 = logits.float()
            chan_valid = batch["channel_valid"]
            any_valid = chan_valid.flatten(1).any(dim=1)
            if not bool(any_valid.all()):
                chan_valid = chan_valid.clone()
                chan_valid[~any_valid, 0, 0, 3] = True
            logits_f32 = logits_f32.masked_fill(~chan_valid, -1e9)
            log_q = F.log_softmax(logits_f32.flatten(1), dim=-1).view(bsz, n_f, MAX_CARRIERS, N_H_SHIFTS)
        return log_q, pred_slope.float()


# ==============================================================================
# 5. Physics-Consistent V3 Spectral Metrics (Isotope Envelope + 2D-COS Kinetics)
# ==============================================================================
def compute_c2ms_v3_metrics(
    log_q: torch.Tensor,
    pred_slope: torch.Tensor,
    batch: Dict[str, torch.Tensor],
    sigma_mz_da: float = 0.0065,
    tau_mz_da: float = 0.0180,
) -> Dict[str, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=False):
        bsz, n_f, _, _ = log_q.shape
        r_tot = n_f * MAX_CARRIERS * N_H_SHIFTS
        q = torch.exp(log_q).reshape(bsz, r_tot)

        frag_m = batch["frag_mass_f64"]
        carriers = torch.stack([batch["c0_mass_f64"], batch["c1_mass_f64"]], dim=-1)
        shifts = torch.tensor(C2MS_H_SHIFTS, dtype=torch.float64, device=log_q.device) * _H_MASS
        ion_mz = (
            frag_m[:, :, None, None]
            + carriers[:, None, :, None]
            + shifts[None, None, None, :]
        ).reshape(bsz, r_tot)

        obs_mz = batch["obs_mz_f64"]
        obs_p = batch["obs_p"].float()
        obs_valid = batch["obs_valid"]
        chan_valid = batch["channel_valid"].reshape(bsz, r_tot)

        dm = (ion_mz.unsqueeze(2) - obs_mz.unsqueeze(1)).abs().float()
        active_pair = chan_valid.unsqueeze(2) & obs_valid.unsqueeze(1) & (dm <= tau_mz_da)
        w_kern = torch.where(
            active_pair,
            0.75 * torch.exp(-0.5 * (dm / sigma_mz_da) ** 2) + 0.25 * torch.exp(-0.5 * (dm / (1.8 * sigma_mz_da)) ** 2),
            torch.zeros_like(dm),
        )

        # Isotope compatibility modulation on matched (fragment, peak) pairs when M+1 or M+2 is observed!
        # Prevents false mass collisions where candidate fragment lacks Cl/Br or has wrong C count.
        th_m1 = batch["frag_r_m1"].float()[:, :, None, None].expand(-1, -1, MAX_CARRIERS, N_H_SHIFTS).reshape(bsz, r_tot)
        th_m2 = batch["frag_r_m2"].float()[:, :, None, None].expand(-1, -1, MAX_CARRIERS, N_H_SHIFTS).reshape(bsz, r_tot)
        ob_m1 = batch["obs_r_m1"].float()  # [B, P], -1 if unobserved
        ob_m2 = batch["obs_r_m2"].float()  # [B, P], -1 if unobserved

        has_m1 = (ob_m1 >= 0.0).unsqueeze(1) & active_pair
        err_m1 = (th_m1.unsqueeze(2) - ob_m1.unsqueeze(1)).abs()
        iso_mod_1 = torch.where(has_m1, 0.55 + 0.45 * torch.exp(-0.5 * (err_m1 / 0.055) ** 2), torch.ones_like(w_kern))

        has_m2 = (ob_m2 >= 0.0).unsqueeze(1) & active_pair
        err_m2 = (th_m2.unsqueeze(2) - ob_m2.unsqueeze(1)).abs()
        iso_mod_2 = torch.where(has_m2, 0.40 + 0.60 * torch.exp(-0.5 * (err_m2 / 0.18) ** 2), torch.ones_like(w_kern))

        # Also penalize candidate fragments predicting strong Cl/Br M+2 (>=0.30) on intense peaks (>12% base) where NO M+2 was seen!
        intense_no_m2 = (ob_m2 < 0.0).unsqueeze(1) & (obs_p > 0.12).unsqueeze(1) & (th_m2.unsqueeze(2) >= 0.30) & active_pair
        iso_mod_3 = torch.where(intense_no_m2, torch.full_like(w_kern, 0.55), torch.ones_like(w_kern))

        w_kern = w_kern * iso_mod_1 * iso_mod_2 * iso_mod_3
        k_sum = w_kern.sum(dim=2, keepdim=True).clamp(min=1.0)
        k_mat = w_kern / k_sum

        p_hat_full = torch.bmm(q.unsqueeze(1), k_mat).squeeze(1)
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

        is_sub_chan = (
            batch["is_sub"][:, :, None, None]
            .expand(-1, -1, MAX_CARRIERS, N_H_SHIFTS)
            .reshape(bsz, r_tot)
            & chan_valid
        )
        prec_f64 = batch["prec_mz_f64"].unsqueeze(1)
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

        p_hat_sub_norm = p_hat_sub / p_hat_sub.sum(dim=1, keepdim=True).clamp(min=1e-6)
        cos_sub_raw = (
            torch.sqrt(p_obs_sub.clamp(min=0.0) + 1e-8) * torch.sqrt(p_hat_sub_norm.clamp(min=0.0) + 1e-8)
            - 1e-8
        )
        cos_sub_raw = torch.where(obs_is_prod, cos_sub_raw, torch.zeros_like(cos_sub_raw)).sum(dim=1).clamp(0.0, 1.0)
        cos_sub = torch.where(has_prod_peaks, cos_sub_raw * torch.sqrt((1.0 - 0.5 * u_hat_sub).clamp(min=0.1)), ent_full)
        non_halluc_sub = torch.where(has_prod_peaks, 1.0 - u_hat_sub, 1.0 - u_hat_full)

        # F1 2D-COS Kinetic Breakdown Alignment: compare predicted peak slope vs observed multi-CE slope
        frag_slope_exp = pred_slope[:, :, None, None].expand(-1, -1, MAX_CARRIERS, N_H_SHIFTS).reshape(bsz, r_tot)
        pred_peak_slope = torch.bmm((q * frag_slope_exp).unsqueeze(1), k_mat).squeeze(1) / p_hat_full.clamp(min=1e-5)  # [B, P]
        obs_slope = batch["obs_ce_slope"].float()
        has_kinetics = (obs_slope.abs().max(dim=1).values > 0.05)
        slope_mse_per_b = (
            ((pred_peak_slope - obs_slope) ** 2 * p_obs).sum(dim=1)
        )
        slope_loss = torch.where(has_kinetics, slope_mse_per_b, torch.zeros_like(slope_mse_per_b))
        kin_bonus = torch.where(
            has_kinetics,
            0.025 * torch.tanh((pred_peak_slope * obs_slope * p_obs).sum(dim=1) * 2.0),
            torch.zeros_like(ent_full),
        )

        combo_score = (0.30 * ent_full + 0.45 * ent_sub + 0.25 * cos_sub + kin_bonus).clamp(0.0, 1.0)
        stage1_loss = (
            0.40 * (1.0 - ent_full)
            + 0.42 * (1.0 - ent_sub)
            + 0.18 * (1.0 - cos_sub)
            + 0.04 * slope_loss
        )

        return {
            "loss": stage1_loss,
            "combo_score": combo_score,
            "ent_full": ent_full,
            "ent_sub": ent_sub,
            "cos_sub": cos_sub,
            "non_halluc": non_halluc_sub,
        }


def collate_c2ms_v3_records(records: Sequence[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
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
    cut_b3 = np.full((bsz, max_f), -1, dtype=np.int64)
    nl_type = np.zeros((bsz, max_f), dtype=np.int64)
    is_sub = np.zeros((bsz, max_f), dtype=np.bool_)
    frag_meta = np.zeros((bsz, max_f, V3_FRAG_META_DIM), dtype=np.float32)
    frag_r_m1 = np.zeros((bsz, max_f), dtype=np.float32)
    frag_r_m2 = np.zeros((bsz, max_f), dtype=np.float32)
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
    spec_glob = np.zeros((bsz, V3_SPEC_GLOB_DIM), dtype=np.float32)

    obs_mz_f64 = np.zeros((bsz, max_p), dtype=np.float64)
    obs_p = np.zeros((bsz, max_p), dtype=np.float32)
    obs_r_m1 = np.full((bsz, max_p), -1.0, dtype=np.float32)
    obs_r_m2 = np.full((bsz, max_p), -1.0, dtype=np.float32)
    obs_ce_slope = np.zeros((bsz, max_p), dtype=np.float32)
    obs_valid = np.zeros((bsz, max_p), dtype=np.bool_)

    shifts_i16 = C2MS_H_SHIFTS[None, :]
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
        cut_b3[i, :nf] = g["cut_b3"]
        nl_type[i, :nf] = g["nl_type"]
        is_sub[i, :nf] = g["is_sub"]
        frag_meta[i, :nf] = g["frag_meta"]
        frag_r_m1[i, :nf] = g["frag_r_m1"]
        frag_r_m2[i, :nf] = g["frag_r_m2"]
        f_mass = g["frag_mass"]
        f_hs = g["frag_hs"][:, None]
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
        spec_glob[i] = rec["spec_glob"]

        if cv0:
            mz0 = f_mass[:, None] + cm0 + shifts_mass
            hs0 = f_hs + hd0 + shifts_i16
            channel_valid[i, :nf, 0, :] = (hs0 >= 0) & (mz0 >= 25.0)
        if cv1:
            mz1 = f_mass[:, None] + cm1 + shifts_mass
            hs1 = f_hs + hd1 + shifts_i16
            channel_valid[i, :nf, 1, :] = (hs1 >= 0) & (mz1 >= 25.0)

        omz = rec["obs_mz"]
        npk = len(omz)
        obs_mz_f64[i, :npk] = omz
        obs_p[i, :npk] = rec["obs_p"]
        obs_r_m1[i, :npk] = rec["obs_r_m1"]
        obs_r_m2[i, :npk] = rec["obs_r_m2"]
        obs_ce_slope[i, :npk] = rec["obs_ce_slope"]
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
        "cut_b3": torch.from_numpy(cut_b3),
        "nl_type": torch.from_numpy(nl_type),
        "is_sub": torch.from_numpy(is_sub),
        "frag_meta": torch.from_numpy(frag_meta),
        "frag_r_m1": torch.from_numpy(frag_r_m1),
        "frag_r_m2": torch.from_numpy(frag_r_m2),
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
        "spec_glob": torch.from_numpy(spec_glob),
        "obs_mz_f64": torch.from_numpy(obs_mz_f64),
        "obs_p": torch.from_numpy(obs_p),
        "obs_r_m1": torch.from_numpy(obs_r_m1),
        "obs_r_m2": torch.from_numpy(obs_r_m2),
        "obs_ce_slope": torch.from_numpy(obs_ce_slope),
        "obs_valid": torch.from_numpy(obs_valid),
    }


# ==============================================================================
# 6. Multi-Core Pool Scoring for All-450, Hard-NP-500 & Kaggle Test Inference
# ==============================================================================
def _worker_v3_graph_only(args: Tuple[str, int, int, int]) -> Tuple[str, Optional[Dict[str, Any]]]:
    smi, ma, mb, mf = args
    return smi, extract_c2ms_v3_graph(smi, max_atoms=ma, max_bonds=mb, max_frags=mf)


def _worker_v3_graph_and_decoys(args: Tuple[str, int, int, int, bool]) -> Tuple[str, Optional[Dict[str, Any]], List[str]]:
    smi, ma, mb, mf, make_dec = args
    g = extract_c2ms_v3_graph(smi, max_atoms=ma, max_bonds=mb, max_frags=mf)
    if g is None:
        return smi, None, []
    decs = synthesize_isomer_decoys(smi, max_out=6) if make_dec else []
    return smi, g, decs


def _worker_prep_v3_mol_specs(
    args: Tuple[int, List[Tuple[int, np.ndarray, np.ndarray, float, float]], int]
) -> List[Tuple[int, Dict[str, Any]]]:
    _, rows_data, max_peaks = args
    # Group sibling spectra by ion_mode sign so 2D-COS slopes compare positive-to-positive and negative-to-negative
    pos_sibs = [(mz, it, ce) for (_, mz, it, _, ce, im) in rows_data if im > 0.0]
    neg_sibs = [(mz, it, ce) for (_, mz, it, _, ce, im) in rows_data if im <= 0.0]
    out = []
    for r_id, mz, it, prec, ce, im in rows_data:
        sibs = pos_sibs if im > 0.0 else neg_sibs
        sp_prep = prepare_clean_f1234_spectrum(
            mz, it, prec_mz=prec, ce_ev=ce,
            sibling_specs=sibs if len(sibs) >= 2 else None,
            max_peaks=max_peaks,
        )
        out.append((r_id, sp_prep))
    return out


@torch.no_grad()
def score_pools_with_c2ms_v3(
    c2ms_net: DualLineGraphC2MSNetV3,
    pools: Dict[Any, Dict[str, dict]],
    spec_by_mol: Dict[Any, List[dict]],
    device: torch.device,
    batch_size: int = 128,
    graph_cache: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
    neutral_by_mol: Optional[Dict[Any, float]] = None,
    on_mass_tol_da: float = 0.05,
    top_fallback: int = 32,
    prefix: str = "c2ms_v3",
    n_cpu_workers: int = 0,
) -> Dict[str, Optional[Dict[str, Any]]]:
    """Scores candidate pools with DualLineGraphC2MSNetV3 (multi-spectrum F1-F4 + CLEAN + k=3 cascades).

    Populates `{prefix}_combo`, `{prefix}_full`, `{prefix}_sub`, `{prefix}_cos`, `{prefix}_prec`,
    `{prefix}_iso_gap`, `{prefix}_iso_z`, `{prefix}_pool_rel`, `{prefix}_score`, and `c2ms_formula`.
    """
    c2ms_net.eval()
    cfg = c2ms_net.cfg
    if graph_cache is None:
        graph_cache = {}

    keep_by_mol: Dict[Any, set] = {}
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

    smi_list = sorted(unique_smis)
    if smi_list:
        if n_cpu_workers > 1 and len(smi_list) >= 200:
            w_args = [(s, cfg.max_atoms, cfg.max_bonds, cfg.max_frags) for s in smi_list]
            with Pool(n_cpu_workers) as p_cpu:
                for smi, g in p_cpu.imap_unordered(_worker_v3_graph_only, w_args, chunksize=128):
                    graph_cache[smi] = g
        else:
            for s in smi_list:
                graph_cache[s] = extract_c2ms_v3_graph(s, cfg.max_atoms, cfg.max_bonds, cfg.max_frags)

    prep_specs_by_mol: Dict[Any, List[Dict[str, Any]]] = {}
    for mk, sp_list in spec_by_mol.items():
        parsed_raw = []
        for sp in sp_list:
            ce_val = float(sp.get("ce_resolved", sp["feat"][2] if "feat" in sp else 30.0))
            if not np.isfinite(ce_val) or ce_val <= 0.0:
                ce_val = 30.0
            im = 1.0 if float(sp.get("ion_mode", 1.0)) > 0.0 else -1.0
            mz_a = np.asarray(sp["mz"], dtype=np.float64)
            it_a = np.asarray(sp["it"], dtype=np.float64)
            v = np.isfinite(mz_a) & np.isfinite(it_a) & (it_a > 0) & (mz_a >= 25.0)
            mz_c = mz_a[v]
            it_c = it_a[v]
            if len(mz_c) > 1:
                o = np.argsort(mz_c)
                mz_c, it_c = mz_c[o], it_c[o]
            parsed_raw.append((sp, mz_c, it_c, float(sp.get("prec", 300.0)), ce_val, im))

        pos_sibs = [(m, i, c) for (_, m, i, _, c, im) in parsed_raw if im > 0.0 and len(m) > 0]
        neg_sibs = [(m, i, c) for (_, m, i, _, c, im) in parsed_raw if im <= 0.0 and len(m) > 0]

        p_list = []
        for sp, mz_c, it_c, pr_v, ce_v, im_v in parsed_raw:
            sibs = pos_sibs if im_v > 0.0 else neg_sibs
            sp_d = prepare_clean_f1234_spectrum(
                mz_c, it_c, prec_mz=pr_v, ce_ev=ce_v,
                sibling_specs=sibs if len(sibs) >= 2 else None,
                max_peaks=cfg.max_obs_peaks,
            )
            p_list.append({
                **sp_d,
                "adduct": str(sp.get("adduct", "[M+H]+")),
                "ion_mode": im_v,
                "prec_mz": pr_v,
                "ce_ev": ce_v,
            })
        prep_specs_by_mol[mk] = p_list

    jobs: List[Dict[str, Any]] = []
    job_refs: List[Tuple[Any, str]] = []
    zero_keys = ("combo", "full", "sub", "cos", "prec", "iso_gap", "iso_z", "pool_rel", "score")
    for mk, pool in pools.items():
        p_specs = prep_specs_by_mol.get(mk, [])
        keep_iks = keep_by_mol.get(mk, set())
        for ik, e in pool.items():
            if not p_specs or ik not in keep_iks:
                for zk in zero_keys:
                    e[f"{prefix}_{zk}"] = 0.0
                e.setdefault("c2ms_formula", "")
                continue
            g = graph_cache.get(e.get("smiles", ""))
            if g is None:
                for zk in zero_keys:
                    e[f"{prefix}_{zk}"] = 0.0
                e.setdefault("c2ms_formula", "")
                continue
            e["c2ms_formula"] = g["formula"]
            for sp in p_specs:
                jobs.append({"graph": g, **sp})
                job_refs.append((mk, ik))

    order = sorted(
        range(len(jobs)),
        key=lambda idx: (int(jobs[idx]["graph"]["n_frags"]), int(jobs[idx]["graph"]["n_atoms"])),
    )

    acc: Dict[Tuple[Any, str], List[Tuple[float, float, float, float, float]]] = {}
    use_amp = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    amp_dtype = torch.bfloat16 if use_amp else torch.float32

    for start in range(0, len(order), batch_size):
        b_idx = order[start:start + batch_size]
        batch = collate_c2ms_v3_records([jobs[i] for i in b_idx])
        batch_gpu = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            log_q, pred_sl = c2ms_net(batch_gpu)
        met = compute_c2ms_v3_metrics(log_q, pred_sl, batch_gpu, sigma_mz_da=cfg.sigma_mz_da, tau_mz_da=cfg.tau_mz_da)
        m_combo = met["combo_score"].cpu().numpy()
        m_full = met["ent_full"].cpu().numpy()
        m_sub = met["ent_sub"].cpu().numpy()
        m_cos = met["cos_sub"].cpu().numpy()
        m_prec = met["non_halluc"].cpu().numpy()
        for k_pos, orig_i in enumerate(b_idx):
            acc.setdefault(job_refs[orig_i], []).append((
                float(m_combo[k_pos]),
                float(m_full[k_pos]),
                float(m_sub[k_pos]),
                float(m_cos[k_pos]),
                float(m_prec[k_pos]),
            ))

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
                e[f"{prefix}_combo"] = float(arr[:, 0].mean())
                e[f"{prefix}_full"] = float(arr[:, 1].mean())
                e[f"{prefix}_sub"] = float(arr[:, 2].mean())
                e[f"{prefix}_cos"] = float(arr[:, 3].mean())
                e[f"{prefix}_prec"] = float(arr[:, 4].mean())
            else:
                for zk in ("combo", "full", "sub", "cos", "prec"):
                    e.setdefault(f"{prefix}_{zk}", 0.0)
            fs = e.get("c2ms_formula", "")
            if fs:
                all_by_form.setdefault(fs, []).append(e)
                if not e.get("is_repaired", False) and float(e.get("votes", 0.0)) > 0.0:
                    direct_by_form.setdefault(fs, []).append(e)
                    direct_entries.append(e)

        pool_max_c = max((float(x[f"{prefix}_combo"]) for x in direct_entries), default=0.0)
        for ik in keep_iks:
            e = pool[ik]
            e[f"{prefix}_pool_rel"] = float(e.get(f"{prefix}_combo", 0.0)) - pool_max_c

        for fs, grp_all in all_by_form.items():
            ref_grp = direct_by_form.get(fs) or grp_all
            ref_sc = np.array([float(x[f"{prefix}_combo"]) for x in ref_grp], dtype=np.float64)
            ref_max = float(ref_sc.max()) if len(ref_sc) > 0 else 0.0
            ref_mu = float(ref_sc.mean()) if len(ref_sc) > 0 else 0.0
            ref_sd = max(float(ref_sc.std()), 0.020) if len(ref_sc) >= 2 else 0.025
            for x in grp_all:
                cx = float(x[f"{prefix}_combo"])
                if not x.get("is_repaired", False) and len(ref_grp) == 1:
                    x[f"{prefix}_iso_gap"] = 0.0
                    x[f"{prefix}_iso_z"] = 0.0
                else:
                    x[f"{prefix}_iso_gap"] = float(cx - ref_max)
                    x[f"{prefix}_iso_z"] = float(np.clip((cx - ref_mu) / ref_sd, -2.5, 2.5))
                ug = float(x.get("unc_gate", 1.0))
                x[f"{prefix}_score"] = ug * (
                    0.30 * float(x[f"{prefix}_pool_rel"])
                    + 0.40 * float(x[f"{prefix}_iso_gap"])
                    + 0.30 * float(x[f"{prefix}_iso_z"])
                )

    return graph_cache


# ==============================================================================
# 7. Leak-Free Two-Stage Trainer (Stage 1 SWA + Stage 2 6-Way Hard-Isomer InfoNCE)
# ==============================================================================
class C2MSV3Stage1Dataset(Dataset):
    def __init__(
        self,
        row_indices: np.ndarray,
        smiles_arr: np.ndarray,
        adduct_arr: np.ndarray,
        features_mmap: np.ndarray,
        ce_resolved: np.ndarray,
        prep_spec_cache: Dict[int, Dict[str, Any]],
        graph_dict: Dict[str, Dict[str, Any]],
    ):
        self.rows = np.asarray(row_indices, dtype=np.int64)
        self.smiles_arr = smiles_arr
        self.adduct_arr = adduct_arr
        self.features = features_mmap
        self.ce_resolved = ce_resolved
        self.prep_spec_cache = prep_spec_cache
        self.graph_dict = graph_dict

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        r = int(self.rows[idx])
        smi = str(self.smiles_arr[r])
        sp = self.prep_spec_cache[r]
        feat = self.features[r]
        ion_mode = 1.0 if float(feat[0]) > 0.5 else -1.0
        prec_mz = float(feat[1])
        ce_ev = float(self.ce_resolved[r])
        if not np.isfinite(ce_ev) or ce_ev <= 0.0:
            ce_ev = 30.0
        return {
            "graph": self.graph_dict[smi],
            **sp,
            "adduct": str(self.adduct_arr[r]),
            "ion_mode": ion_mode,
            "prec_mz": prec_mz,
            "ce_ev": ce_ev,
        }


class C2MSV3Stage2ContrastiveDataset(Dataset):
    def __init__(self, stage1_ds: C2MSV3Stage1Dataset, decoys_by_smi: Dict[str, List[str]], n_decoys: int = 5):
        self.base = stage1_ds
        self.decoys_by_smi = decoys_by_smi
        self.n_decoys = n_decoys
        valid_pos = [
            i for i, r in enumerate(stage1_ds.rows)
            if len(decoys_by_smi.get(str(stage1_ds.smiles_arr[int(r)]), ())) >= 1
        ]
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
        grp = [pos_rec]
        for ds in chosen:
            rd = dict(pos_rec)
            rd["graph"] = self.base.graph_dict[ds]
            grp.append(rd)
        return grp


def _collate_v3_stage2_groups(groups: Sequence[List[Dict[str, Any]]]) -> Dict[str, torch.Tensor]:
    flat = [rec for grp in groups for rec in grp]
    out = collate_c2ms_v3_records(flat)
    out["group_size"] = torch.tensor(len(groups[0]), dtype=torch.long)
    return out


def save_fp16_c2ms_v3_ckpt(cfg: C2MSV3Config, state_dict: Dict[str, torch.Tensor], out_path: Path, history: list) -> None:
    fp16_sd = {
        k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
        for k, v in state_dict.items()
    }
    torch.save({"cfg": asdict(cfg), "state_dict": fp16_sd, "history": history, "dtype": "float16"}, out_path)


def load_c2ms_v3_checkpoint(ckpt_path: Path, device: torch.device) -> DualLineGraphC2MSNetV3:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = C2MSV3Config(**payload.get("cfg", {}))
    net = DualLineGraphC2MSNetV3(cfg)
    sd = {k: (v.float() if v.is_floating_point() else v) for k, v in payload["state_dict"].items()}
    net.load_state_dict(sd, strict=True)
    net.to(device)
    net.eval()
    return net


@torch.no_grad()
def warmstart_c2ms_v3_from_v2(model: DualLineGraphC2MSNetV3, v2_ckpt_path: Path) -> Dict[str, Any]:
    """Function-preserving Net2Deeper warm-start of DualLineGraphC2MSNetV3 from 11-epoch c2ms_linegraph_swa.pt."""
    payload = torch.load(v2_ckpt_path, map_location="cpu", weights_only=False)
    v2_sd = {k: (v.float() if v.is_floating_point() else v) for k, v in payload["state_dict"].items()}
    v3_sd = model.state_dict()
    copied_exact = 0
    copied_expanded = 0

    for k, v2_t in v2_sd.items():
        if k in v3_sd and v3_sd[k].shape == v2_t.shape:
            v3_sd[k].copy_(v2_t)
            copied_exact += 1

    # 1. cond_in.0.weight: (256, 111) -> (256, 127) with zero-init on 16 new F1-F4 spec_glob dims
    if "cond_in.0.weight" in v2_sd:
        w2 = v2_sd["cond_in.0.weight"]
        v3_sd["cond_in.0.weight"].zero_()
        v3_sd["cond_in.0.weight"][:, :w2.shape[1]].copy_(w2)
        copied_expanded += 1

    # 2. nl_emb.weight: (8, 32) -> (16, 32); IDs 0..6 match v2 verbatim; 7..15 warm-start from oxygenated NL mean
    if "nl_emb.weight" in v2_sd:
        nl2 = v2_sd["nl_emb.weight"]
        v3_sd["nl_emb.weight"][:7].copy_(nl2[:7])
        oxy_anchor = nl2[[1, 2, 4, 6]].mean(dim=0, keepdim=True)
        gen = torch.Generator().manual_seed(2026)
        jitter = 0.01 * torch.randn((9, nl2.shape[1]), generator=gen)
        v3_sd["nl_emb.weight"][7:16].copy_(oxy_anchor + jitter)
        copied_expanded += 1

    # 3. meta_proj.weight: (32, 8) -> (32, 16) with zero-init on 8 new DBE/element/isotope subgraph dims
    if "meta_proj.weight" in v2_sd:
        mp2 = v2_sd["meta_proj.weight"]
        v3_sd["meta_proj.weight"].zero_()
        v3_sd["meta_proj.weight"][:, :mp2.shape[1]].copy_(mp2)
        copied_expanded += 1

    # 4. Net2Deeper extra DualLineGraph layers: warm-start from deepest v2 layer (layers.3) + 0.01 residual gate
    for li in range(len(model.extra_layers)):
        src_prefix = f"layers.{model.cfg.n_layers - 1}."
        dst_prefix = f"extra_layers.{li}."
        for k, v2_t in v2_sd.items():
            if k.startswith(src_prefix):
                dst_k = dst_prefix + k[len(src_prefix):]
                if dst_k in v3_sd and v3_sd[dst_k].shape == v2_t.shape:
                    v3_sd[dst_k].copy_(v2_t)
    v3_sd["extra_layer_gates"].fill_(0.01)

    # 5. Net2Deeper extra Fragment Competition Transformer layers: warm-start from frag_competition.layers.1 + 0.01 gate
    for fi in range(len(model.extra_frag_layers)):
        src_prefix = f"frag_competition.layers.{model.cfg.n_frag_layers - 1}."
        dst_prefix = f"extra_frag_layers.{fi}."
        for k, v2_t in v2_sd.items():
            if k.startswith(src_prefix):
                dst_k = dst_prefix + k[len(src_prefix):]
                if dst_k in v3_sd and v3_sd[dst_k].shape == v2_t.shape:
                    v3_sd[dst_k].copy_(v2_t)
    v3_sd["extra_frag_gates"].fill_(0.01)

    model.load_state_dict(v3_sd, strict=True)
    return {"copied_exact": copied_exact, "copied_expanded": copied_expanded, "v2_total": len(v2_sd)}


def train_c2ms_v3_pipeline(
    data_dir: Path,
    out_dir: Path,
    epochs: int = 3,
    stage2_steps: int = 1000,
    batch_size: int = 128,
    stage2_batch_groups: int = 16,
    lr: float = 1.8e-4,
    seed: int = 42,
    swa_start_ep: int = 1,
    warmstart_v2_ckpt: Optional[Path] = None,
    enveda180_cap: int = 90000,
) -> Tuple[Path, Path]:
    """Trains DualLineGraphC2MSNetV3 strictly on leak-free c2ms_train_idx (zero overlap with All-450 OR Hard-NP-500)."""
    import pyarrow.parquet as pq

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16
    log(f"[C2MS-v3] device={device} ({torch.cuda.get_device_name(0) if use_amp else 'cpu'}) | amp={amp_dtype}")

    cfg = C2MSV3Config()
    splits = build_leak_free_c2ms_splits(data_dir, out_dir, seed=seed)
    smiles_arr = splits["smiles_arr"]
    key_arr = splits["key_arr"]
    features = splits["features"]
    offsets = splits["offsets"]
    lengths = splits["lengths"]
    mzs = splits["mzs"]
    ints = splits["ints"]
    ce_resolved = splits["ce_resolved"]
    lib_arr = pq.read_table(data_dir / "train_targets.parquet", columns=["ingest_lib"])["ingest_lib"].to_pandas().astype(str).to_numpy()

    # Carve internal_val_idx STRICTLY out of splits['train_idx'] grouped by inchikey14!
    # Guarantees 0.000% overlap with val_np_keys | val_novel_keys | val_seen_keys (All-450 AND Hard-NP-500)
    # even for validation checkpoint selection!
    raw_train_idx = np.asarray(splits["train_idx"], dtype=np.int64)
    rng_np = np.random.default_rng(seed + 101)
    non_e180_mask = lib_arr[raw_train_idx] != "enveda-180"
    np_train_keys = pd.unique(key_arr[raw_train_idx[non_e180_mask]])
    rng_np.shuffle(np_train_keys)
    internal_val_keys = set(np_train_keys[:1400].tolist())

    in_int_val = pd.Series(key_arr[raw_train_idx]).isin(internal_val_keys).to_numpy()
    cand_val_rows = raw_train_idx[in_int_val]
    if len(cand_val_rows) > 4096:
        cand_val_rows = np.sort(rng_np.choice(cand_val_rows, size=4096, replace=False))
    pure_train_pool = raw_train_idx[~in_int_val]
    assert not (set(key_arr[pure_train_pool]) & set(key_arr[cand_val_rows])), "Internal val key leak!"

    # NP-enriched training pool: 100% of leak-free non-enveda-180 rows + deterministic anchor subsample of enveda-180
    pure_non_e180 = pure_train_pool[lib_arr[pure_train_pool] != "enveda-180"]
    pure_e180 = pure_train_pool[lib_arr[pure_train_pool] == "enveda-180"]
    if enveda180_cap > 0 and len(pure_e180) > enveda180_cap:
        pure_e180 = np.sort(rng_np.choice(pure_e180, size=enveda180_cap, replace=False))
    selected_fit_rows = np.sort(np.concatenate([pure_non_e180, pure_e180]))

    train_smis = set(pd.unique(smiles_arr[selected_fit_rows]).tolist())
    val_smis = set(pd.unique(smiles_arr[cand_val_rows]).tolist())
    all_smis = sorted(train_smis | val_smis)
    n_workers = max(1, min(12, os.cpu_count() or 4))
    log(f"[C2MS-v3] NP-enriched fit_rows={len(selected_fit_rows):,} (non-e180={len(pure_non_e180):,} [{100.0*len(pure_non_e180)/max(len(selected_fit_rows),1):.1f}%], e180_anchor={len(pure_e180):,}) | "
        f"internal_val={len(cand_val_rows):,} | unique_mols={len(all_smis):,} | cpu_workers={n_workers}")

    # 1. Pre-extract V3 molecular graphs (with k=3 hetero-cascades & exact isotope ratios) + isomer decoys
    t0 = time.time()
    need_decoys = bool(stage2_steps > 0)
    w_args = [(s, cfg.max_atoms, cfg.max_bonds, cfg.max_frags, need_decoys and (s in train_smis)) for s in all_smis]
    graph_dict: Dict[str, Dict[str, Any]] = {}
    synth_decoys: Dict[str, List[str]] = {}
    extra_decoy_smis = set()

    with Pool(n_workers) as pool:
        for smi, g, decs in pool.imap_unordered(_worker_v3_graph_and_decoys, w_args, chunksize=250):
            if g is not None:
                graph_dict[smi] = g
                if decs:
                    synth_decoys[smi] = decs
                    for ds in decs:
                        if ds not in graph_dict:
                            extra_decoy_smis.add(ds)

    extra_list = [s for s in sorted(extra_decoy_smis) if s not in graph_dict]
    if extra_list:
        with Pool(n_workers) as pool:
            for smi, g in pool.imap_unordered(
                _worker_v3_graph_only,
                [(s, cfg.max_atoms, cfg.max_bonds, cfg.max_frags) for s in extra_list],
                chunksize=250,
            ):
                if g is not None:
                    graph_dict[smi] = g
    log(f"[C2MS-v3] extracted {len(graph_dict):,} V3 graphs + synthetic isomer decoys in {time.time() - t0:.1f}s")

    # 2. Precompute F1-F4 CLEAN + Multi-CE 2D-COS + OS-CFAR + Cepstrum spectra grouped by molecule!
    # Include ALL rows of active training/val molecules in sibling grouping so 2D-COS kinetic slopes see full CE ramps!
    t_sp = time.time()
    active_keys = set(key_arr[selected_fit_rows].tolist()) | set(key_arr[cand_val_rows].tolist())
    sibling_rows = raw_train_idx[pd.Series(key_arr[raw_train_idx]).isin(active_keys).to_numpy()]
    target_row_set = set(selected_fit_rows.tolist()) | set(cand_val_rows.tolist())
    mol_groups: Dict[str, List[int]] = {}
    for r in sibling_rows:
        if str(smiles_arr[r]) in graph_dict:
            mol_groups.setdefault(str(key_arr[r]), []).append(int(r))

    spec_tasks = []
    for gi, (_, r_list) in enumerate(mol_groups.items()):
        rows_data = []
        for r in r_list:
            off = int(offsets[r])
            ln = int(lengths[r])
            mz_r = np.asarray(mzs[off:off + ln], dtype=np.float64)
            it_r = np.asarray(ints[off:off + ln], dtype=np.float64)
            v = np.isfinite(mz_r) & np.isfinite(it_r) & (it_r > 0) & (mz_r >= 25.0)
            mz_c, it_c = mz_r[v], it_r[v]
            if len(mz_c) > 1:
                o = np.argsort(mz_c)
                mz_c, it_c = mz_c[o], it_c[o]
            ce_v = float(ce_resolved[r])
            if not np.isfinite(ce_v) or ce_v <= 0.0:
                ce_v = 30.0
            im_v = 1.0 if float(features[r, 0]) > 0.5 else -1.0
            rows_data.append((r, mz_c, it_c, float(features[r, 1]), ce_v, im_v))
        spec_tasks.append((gi, rows_data, cfg.max_obs_peaks))

    prep_spec_cache: Dict[int, Dict[str, Any]] = {}
    with Pool(n_workers) as pool:
        for res_list in pool.imap_unordered(_worker_prep_v3_mol_specs, spec_tasks, chunksize=250):
            for r_id, sp_d in res_list:
                if r_id in target_row_set:
                    prep_spec_cache[r_id] = sp_d
    log(f"[C2MS-v3] precomputed {len(prep_spec_cache):,} multi-CE F1-F4 CLEAN spectra across {len(mol_groups):,} molecules in {time.time() - t_sp:.1f}s")

    # 3. Build formula-preserving decoy pools strictly from pure_train_pool molecules
    form_to_train_smis: Dict[str, List[Tuple[str, str]]] = {}
    smi_to_ik: Dict[str, str] = {}
    for r in selected_fit_rows:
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
        cands = [ds for ds in synth_decoys.get(s, ()) if ds in graph_dict and ds != s]
        for ts, tik in form_to_train_smis.get(fs, ())[:14]:
            if ts != s and tik != ik_true and ts not in cands:
                cands.append(ts)
            if len(cands) >= 10:
                break
        if cands:
            decoys_by_smi[s] = cands

    fit_rows = np.array([r for r in selected_fit_rows if int(r) in prep_spec_cache], dtype=np.int64)
    val_rows = np.array([r for r in cand_val_rows if int(r) in prep_spec_cache], dtype=np.int64)

    train_ds = C2MSV3Stage1Dataset(fit_rows, smiles_arr, splits["adduct_arr"], features, ce_resolved, prep_spec_cache, graph_dict)
    val_ds = C2MSV3Stage1Dataset(val_rows, smiles_arr, splits["adduct_arr"], features, ce_resolved, prep_spec_cache, graph_dict)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=4,
        pin_memory=use_amp, collate_fn=collate_c2ms_v3_records, persistent_workers=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=2,
        pin_memory=use_amp, collate_fn=collate_c2ms_v3_records,
    )

    model = DualLineGraphC2MSNetV3(cfg)
    ws_step0_sd: Optional[Dict[str, torch.Tensor]] = None
    if warmstart_v2_ckpt is not None and warmstart_v2_ckpt.exists():
        ws_info = warmstart_c2ms_v3_from_v2(model, warmstart_v2_ckpt)
        ws_step0_sd = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()}
        log(f"[C2MS-v3] Net2Deeper warm-started from {warmstart_v2_ckpt.name}: "
            f"exact={ws_info['copied_exact']}/{ws_info['v2_total']}, expanded={ws_info['copied_expanded']}")
    model = model.to(device)
    log(f"[C2MS-v3] initialized DualLineGraphC2MSNetV3 ({sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params)")

    # Differential LR when warm-started: protect 11-epoch SWA base representation while rapidly adapting v3 physics heads/layers
    new_prefixes = ("extra_layers.", "extra_layer_gates", "extra_frag_layers.", "extra_frag_gates",
                    "z_cut3_gate", "ce_slope_head.", "cond_in.0.", "nl_emb.", "meta_proj.", "frag_token_proj.", "intensity_head.")
    base_params, new_params = [], []
    for pname, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if pname.startswith(new_prefixes):
            new_params.append(p)
        else:
            base_params.append(p)
    base_lr_mult = 0.45 if ws_step0_sd is not None else 1.0
    optimizer = torch.optim.AdamW(
        [{"params": base_params, "lr": lr * base_lr_mult}, {"params": new_params, "lr": lr}],
        betas=(0.9, 0.95),
        weight_decay=1e-2,
    )
    total_s1_steps = max(1, epochs * len(train_loader))
    warmup_s1 = max(20, int(0.05 * total_s1_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_s1:
            return float(step + 1) / float(warmup_s1)
        prog = min(1.0, float(step - warmup_s1) / float(max(1, total_s1_steps - warmup_s1)))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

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
                lq, sl = model(bg)
            met = compute_c2ms_v3_metrics(lq, sl, bg, cfg.sigma_mz_da, cfg.tau_mz_da)
            bs = lq.shape[0]
            tot_n += bs
            sums["loss"] += float(met["loss"].sum().item())
            sums["combo"] += float(met["combo_score"].sum().item())
            sums["ent_full"] += float(met["ent_full"].sum().item())
            sums["ent_sub"] += float(met["ent_sub"].sum().item())
            sums["cos_sub"] += float(met["cos_sub"].sum().item())
        return {k: v / max(tot_n, 1) for k, v in sums.items()}

    swa_ckpt_path = out_dir / "c2ms_v3_swa_fp16.pt"
    s2_ckpt_path = out_dir / "c2ms_v3_stage2_fp16.pt"
    best_s1_sd: Optional[Dict[str, torch.Tensor]] = None
    best_val_combo = -1.0
    swa_state: Optional[Dict[str, torch.Tensor]] = None
    swa_count = 0
    history = []

    if ws_step0_sd is not None:
        val_m0 = _eval_val()
        history.append({"stage": "0_warmstart", **{f"val_{k}": round(v, 5) for k, v in val_m0.items()}})
        log(f"[C2MS-v3 Step-0 Warmstart] val_combo={val_m0['combo']:.4f} "
            f"(full={val_m0['ent_full']:.4f}, sub={val_m0['ent_sub']:.4f}, cos={val_m0['cos_sub']:.4f})")
        best_val_combo = val_m0["combo"]
        best_s1_sd = {k: v.clone() for k, v in ws_step0_sd.items()}
        save_fp16_c2ms_v3_ckpt(cfg, best_s1_sd, swa_ckpt_path, history)

    # -------------------- STAGE 1: Forward CLEAN + Multi-CE Spectral Entropy --------------------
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
                lq, sl = model(bg)
            met = compute_c2ms_v3_metrics(lq, sl, bg, cfg.sigma_mz_da, cfg.tau_mz_da)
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
            if step_i % 400 == 0:
                log(f"  [C2MS-v3 S1 Ep {ep}/{epochs} step {step_i}/{len(train_loader)}] "
                    f"loss={loss_acc / n_seen:.4f} | combo={combo_acc / n_seen:.4f} | {time.time() - t_ep:.1f}s")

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
        log(f"[C2MS-v3 S1 Ep {ep}/{epochs}] train_combo={rec['train_combo']:.4f} | "
            f"val_combo={val_m['combo']:.4f} (full={val_m['ent_full']:.4f}, sub={val_m['ent_sub']:.4f}, cos={val_m['cos_sub']:.4f}) | {rec['sec']:.1f}s")

        if val_m["combo"] > best_val_combo:
            best_val_combo = val_m["combo"]
            best_s1_sd = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
            save_fp16_c2ms_v3_ckpt(cfg, best_s1_sd, swa_ckpt_path, history)

        if swa_start_ep > 0 and ep >= swa_start_ep:
            cur_sd = {k: v.detach().cpu().float() for k, v in model.state_dict().items()}
            if swa_state is None:
                swa_state = cur_sd
                swa_count = 1
            else:
                swa_count += 1
                a_s = 1.0 / float(swa_count)
                for k in swa_state:
                    swa_state[k] = (1.0 - a_s) * swa_state[k] + a_s * cur_sd[k]

    if swa_state is not None and swa_count >= 2:
        model.load_state_dict({k: v.to(device) for k, v in swa_state.items()}, strict=True)
        swa_m = _eval_val()
        history.append({"stage": "1_swa", "swa_epochs": swa_count, **{f"val_{k}": round(v, 5) for k, v in swa_m.items()}})
        log(f"[C2MS-v3 SWA ({swa_count} eps)] val_combo={swa_m['combo']:.4f} vs best_single={best_val_combo:.4f}")
        if swa_m["combo"] >= best_val_combo - 0.0005:
            best_s1_sd = swa_state
            save_fp16_c2ms_v3_ckpt(cfg, best_s1_sd, swa_ckpt_path, history)

    assert best_s1_sd is not None
    model.load_state_dict({k: v.to(device) for k, v in best_s1_sd.items()}, strict=True)
    save_fp16_c2ms_v3_ckpt(cfg, best_s1_sd, s2_ckpt_path, history)

    # -------------------- STAGE 2: 6-Way Hard-Isomer InfoNCE Contrastive Fine-Tuning --------------------
    if stage2_steps > 0 and len(decoys_by_smi) >= 100:
        s2_ds = C2MSV3Stage2ContrastiveDataset(train_ds, decoys_by_smi, n_decoys=5)
        s2_loader = DataLoader(
            s2_ds, batch_size=stage2_batch_groups, shuffle=True, num_workers=4,
            pin_memory=use_amp, collate_fn=_collate_v3_stage2_groups, drop_last=True,
        )
        opt_s2 = torch.optim.AdamW(model.parameters(), lr=lr * 0.22, betas=(0.9, 0.95), weight_decay=1e-2)
        sched_s2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_s2, T_max=stage2_steps, eta_min=1e-6)

        val_iso_groups = []
        rng_v = random.Random(seed + 11)
        for vi in range(min(len(val_ds), 1400)):
            r = int(val_ds.rows[vi])
            vsmi = str(smiles_arr[r])
            vdecs = [d for d in synthesize_isomer_decoys(vsmi, max_out=5) if d != vsmi]
            for ds in vdecs:
                if ds not in graph_dict:
                    gd = extract_c2ms_v3_graph(ds, cfg.max_atoms, cfg.max_bonds, cfg.max_frags)
                    if gd is not None:
                        graph_dict[ds] = gd
            vdecs = [d for d in vdecs if d in graph_dict]
            if len(vdecs) >= 2:
                while len(vdecs) < 5:
                    vdecs.append(rng_v.choice(vdecs))
                pos_rec = val_ds[vi]
                grp = [pos_rec] + [{**pos_rec, "graph": graph_dict[ds]} for ds in vdecs[:5]]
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
            for st in range(0, len(val_iso_groups), 16):
                chunk = val_iso_groups[st:st + 16]
                bg = _collate_v3_stage2_groups(chunk)
                gsz = int(bg.pop("group_size").item())
                bg = {k: v.to(device, non_blocking=True) for k, v in bg.items()}
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    lq, sl = model(bg)
                met = compute_c2ms_v3_metrics(lq, sl, bg, cfg.sigma_mz_da, cfg.tau_mz_da)
                sc = met["combo_score"].view(-1, gsz)
                hits += int((sc[:, 0] > sc[:, 1:].max(dim=1).values).sum().item())
                margins.extend((sc[:, 0] - sc[:, 1:].max(dim=1).values).cpu().tolist())
            return hits / len(val_iso_groups), float(np.mean(margins))

        base_t1, base_mg = _eval_val_isomer_top1()
        log(f"[C2MS-v3 S2 Init] 6-way hard-isomer val Top-1={100.0 * base_t1:.2f}% | margin={base_mg:+.4f} (n={len(val_iso_groups)})")
        best_s2_crit = base_t1 + 0.5 * base_mg

        s2_iter = iter(s2_loader)
        t_s2 = time.time()
        tau_nce = 0.055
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
                lq, sl = model(bg)
            met = compute_c2ms_v3_metrics(lq, sl, bg, cfg.sigma_mz_da, cfg.tau_mz_da)

            s1_pos_loss = met["loss"].view(-1, gsz)[:, 0].mean()
            scores_grp = met["combo_score"].view(-1, gsz) / tau_nce
            targets = torch.zeros(scores_grp.shape[0], dtype=torch.long, device=device)
            nce_loss = F.cross_entropy(scores_grp, targets)
            loss = 0.42 * s1_pos_loss + 0.58 * nce_loss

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

            if step % 250 == 0 or step == stage2_steps:
                v_t1, v_mg = _eval_val_isomer_top1()
                v_m = _eval_val()
                crit = v_t1 + 0.5 * v_mg
                log(f"[C2MS-v3 S2 step {step}/{stage2_steps}] loss={loss_run / n_run:.4f} | "
                    f"train_6way={100.0 * acc_run / n_run:.1f}% | val_6way={100.0 * v_t1:.2f}% (marg={v_mg:+.4f}) | "
                    f"val_combo={v_m['combo']:.4f} | {time.time() - t_s2:.1f}s")
                history.append({
                    "stage": 2,
                    "step": step,
                    "train_loss": round(loss_run / n_run, 5),
                    "val_6way_top1": round(v_t1, 5),
                    "val_6way_margin": round(v_mg, 5),
                    "val_combo": round(v_m["combo"], 5),
                })
                loss_run = 0.0
                acc_run = 0.0
                n_run = 0
                if crit >= best_s2_crit:
                    best_s2_crit = crit
                    save_fp16_c2ms_v3_ckpt(cfg, model.state_dict(), s2_ckpt_path, history)

        # WiSE-FT weight-space interpolation check between Stage-2 fine-tuned weights and Step-0/SWA anchor
        if ws_step0_sd is not None and s2_ckpt_path.exists():
            s2_loaded = torch.load(s2_ckpt_path, map_location="cpu", weights_only=False)["state_dict"]
            anchor_sd = best_s1_sd if best_s1_sd is not None else ws_step0_sd
            wise_sd = {
                k: (0.78 * s2_loaded[k].float() + 0.22 * anchor_sd[k].float()) if s2_loaded[k].is_floating_point() else s2_loaded[k]
                for k in s2_loaded
            }
            model.load_state_dict({k: v.to(device) for k, v in wise_sd.items()}, strict=True)
            w_t1, w_mg = _eval_val_isomer_top1()
            w_m = _eval_val()
            w_crit = w_t1 + 0.5 * w_mg
            log(f"[C2MS-v3 WiSE-FT 0.78/0.22] val_6way={100.0 * w_t1:.2f}% (marg={w_mg:+.4f}) | val_combo={w_m['combo']:.4f}")
            history.append({
                "stage": "2_wiseft",
                "val_6way_top1": round(w_t1, 5),
                "val_6way_margin": round(w_mg, 5),
                "val_combo": round(w_m["combo"], 5),
            })
            save_fp16_c2ms_v3_ckpt(cfg, wise_sd, out_dir / "c2ms_v3_wiseft_fp16.pt", history)
            if w_crit >= best_s2_crit:
                best_s2_crit = w_crit
                save_fp16_c2ms_v3_ckpt(cfg, wise_sd, s2_ckpt_path, history)

    json.dump(history, open(out_dir / "c2ms_v3_history.json", "w"), indent=2)
    log(f"[C2MS-v3] saved SWA ({swa_ckpt_path.stat().st_size / 1e6:.1f} MB) & Stage2 ({s2_ckpt_path.stat().st_size / 1e6:.1f} MB)")
    return swa_ckpt_path, s2_ckpt_path


def _self_test():
    t0 = time.time()
    smis = [
        "CC1OC(OCC2OC(Oc3c(-c4ccc(O)c(O)c4)oc4cc(O)cc(O)c4c3=O)C(O)C(O)C2O)C(O)C(O)C1O",  # Rutin
        "COc1cc(Br)c(O)c(Br)c1CC(=O)NCCc1c[nH]c2ccccc12",  # Dibromo-indole alkaloid
        "CC(=O)Oc1ccccc1C(=O)O",  # Aspirin
    ]
    graphs = [extract_c2ms_v3_graph(s) for s in smis]
    for s, g in zip(smis, graphs):
        assert g is not None, f"Failed graph for {s}"
        k3 = int(((g["cut_b3"] >= 0)).sum())
        nls = int((g["nl_type"] > 0).sum())
        print(f"  Graph OK: atoms={g['n_atoms']} bonds={g['n_bonds']} frags={g['n_frags']} (k=3 cascades={k3}, NLs={nls}) mass={g['total_mass']:.4f}")

    mz1 = np.array([150.055, 151.05835, 303.050, 304.05335, 465.103, 611.161, 612.16435])
    it1 = np.array([0.25, 0.25 * 0.085, 0.90, 0.90 * 0.162, 0.50, 1.00, 0.29])
    mz2 = np.array([150.055, 303.050, 465.103, 611.161])
    it2 = np.array([0.85, 1.00, 0.15, 0.10])
    sp = prepare_clean_f1234_spectrum(mz1, it1, prec_mz=611.161, ce_ev=20.0, sibling_specs=[(mz1, it1, 20.0), (mz2, it2, 45.0)])
    print("  CLEAN+2DCOS OK: kept_peaks=", len(sp["obs_mz"]), "slopes=", np.round(sp["obs_ce_slope"], 3), "glob[:4]=", np.round(sp["spec_glob"][:4], 3))

    recs = [{"graph": g, **sp, "adduct": "[M+H]+", "ion_mode": 1.0, "prec_mz": 611.161, "ce_ev": 20.0} for g in graphs]
    batch = collate_c2ms_v3_records(recs)
    net = DualLineGraphC2MSNetV3()
    local_v2 = Path("results/c2ms_exp28_v2/c2ms_linegraph_swa.pt")
    if local_v2.exists():
        ws = warmstart_c2ms_v3_from_v2(net, local_v2)
        print("  Net2Deeper Warmstart OK:", ws)
    n_p = sum(p.numel() for p in net.parameters())
    lq, sl = net(batch)
    met = compute_c2ms_v3_metrics(lq, sl, batch)
    loss = met["loss"].mean()
    loss.backward()
    assert net.extra_layers[0].film[1].weight.grad is not None and float(net.extra_layers[0].film[1].weight.grad.abs().sum()) > 0.0
    assert net.ce_slope_head[2].weight.grad is not None and float(net.ce_slope_head[2].weight.grad.abs().sum()) > 0.0

    # Verify score_pools_with_c2ms_v3 end-to-end
    dummy_pools = {
        "m1": {
            "IK1": {"smiles": smis[0], "mass": 610.1534, "votes": 10.0, "is_repaired": False},
            "IK2": {"smiles": smis[1], "mass": 610.1534, "votes": 4.0, "is_repaired": False},
        }
    }
    dummy_specs = {
        "m1": [
            {"mz": mz1, "it": it1, "prec": 611.161, "ce_resolved": 20.0, "ion_mode": 1.0, "adduct": "[M+H]+"},
            {"mz": mz2, "it": it2, "prec": 611.161, "ce_resolved": 45.0, "ion_mode": 1.0, "adduct": "[M+H]+"},
        ]
    }
    score_pools_with_c2ms_v3(net, dummy_pools, dummy_specs, torch.device("cpu"), neutral_by_mol={"m1": 610.1534})
    assert "c2ms_v3_score" in dummy_pools["m1"]["IK1"]
    print(f"  DualLineGraphC2MSNetV3 ({n_p/1e6:.2f}M params) forward+backward+pool_scoring OK in {time.time()-t0:.2f}s | combo={met['combo_score'].detach().numpy().round(4)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self_test", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--data", type=Path, default=Path("/content/ws/s2s_data"))
    ap.add_argument("--out", type=Path, default=Path("/content/results/c2ms_v3_exp"))
    ap.add_argument("--warmstart", type=Path, default=Path("/content/models/c2ms_linegraph_swa.pt"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--stage2_steps", type=int, default=1000)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.8e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--swa_start_ep", type=int, default=1)
    ap.add_argument("--enveda180_cap", type=int, default=90000)
    args = ap.parse_args()
    if args.self_test:
        _self_test()
    elif args.train:
        train_c2ms_v3_pipeline(
            data_dir=args.data,
            out_dir=args.out,
            epochs=args.epochs,
            stage2_steps=args.stage2_steps,
            batch_size=args.batch_size,
            lr=args.lr,
            seed=args.seed,
            swa_start_ep=args.swa_start_ep,
            warmstart_v2_ckpt=args.warmstart if args.warmstart.exists() else None,
            enveda180_cap=args.enveda180_cap,
        )
    else:
        ap.print_help()
