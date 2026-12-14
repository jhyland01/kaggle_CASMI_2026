"""FOAM Formula-Constrained Subgraph Crossover & 7-Operator Isomer Optimization (exp19).

Phase 13 Todo 2 (exp19_foam_crossover_and_c2ms_graph_opt):
  - Purely generative formula-constrained graph genetic optimization seeded strictly from
    our 5-policy Spec2Smiles candidate pools (ZERO external database lookups, LIB_WEIGHT = 0.0).
  - Implements:
      1. Hash-indexed exact-subformula non-ring (1-bond) & ring (2-bond) subgraph crossover
         across multi-policy on-mass parents (FOAM, arXiv:2602.07709, Section S1.2).
      2. All 7 FOAM formula-preserving graph mutation operators (Supplementary Table S1):
           (1) Bond-order upgrade + downgrade (p=0.14)
           (2) Bond-order downgrade + ring formation (p=0.07)
           (3) Bond-order upgrade + ring break (p=0.07)
           (4) Ring break + ring formation / ring expansion-contraction (p=0.16)
           (5) General cut-and-paste branch/functional-group migration (p=0.28)
           (6) Isovalent heteroatom migration in rings & chains (p=0.14)
           (7) Ring-fusion / bicyclic perimeter shift (p=0.14)
      3. RDKit normalized SAScore S = (10 - SAScore) / 9 + NSGA-II non-dominated Pareto
         sorting + crowding distance guided by DualLineGraphC2MSNet (+ SubstructureFPNet /
         2-bond fragment physics when present).

Local self-test usage:
  .venv/bin/python3 -m lm.foam_opt --self_test
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import pickle
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import torch
from rdkit import Chem, DataStructs, RDConfig, RDLogger
from rdkit.Chem import AllChem, rdMolDescriptors
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")

_SA_DIR = os.path.join(RDConfig.RDContribDir, "SA_Score")
if _SA_DIR not in sys.path and os.path.isdir(_SA_DIR):
    sys.path.append(_SA_DIR)
try:
    import sascorer as _sascorer  # type: ignore
except Exception:
    _sascorer = None

_TAUT_CANON = rdMolStandardize.TautomerEnumerator()
_TAUT_CANON.SetMaxTautomers(24)
_TAUT_CANON.SetMaxTransforms(48)
_FOAM_SMI_CACHE: Dict[str, Optional[Tuple[str, str, float, Chem.Mol]]] = {}


def compute_norm_sascore(mol: Chem.Mol) -> float:
    """FOAM Eq. (Methods): S = (10 - SAScore) / 9 in [0, 1], higher = more synthetically accessible."""
    if _sascorer is None or mol is None:
        return 0.65
    try:
        sa = float(_sascorer.calculateScore(mol))
        return float(np.clip((10.0 - sa) / 9.0, 0.0, 1.0))
    except Exception:
        return 0.50


def foam_metric_key(
    mol_or_smi: Any,
    check_reasonable: bool = False,
) -> Optional[Tuple[str, str, float, Chem.Mol]]:
    """Returns cached (canonical_smiles, ik14_tautomer, exact_mass, sanitized_mol) or None."""
    try:
        if isinstance(mol_or_smi, str):
            if mol_or_smi in _FOAM_SMI_CACHE:
                res_cached = _FOAM_SMI_CACHE[mol_or_smi]
                if res_cached is None:
                    return None
                if check_reasonable and not is_chemically_reasonable(res_cached[3]):
                    return None
                return res_cached
            mol = Chem.MolFromSmiles(mol_or_smi)
        else:
            mol = Chem.Mol(mol_or_smi)
        if mol is None or mol.GetNumAtoms() == 0:
            return None
        Chem.RemoveStereochemistry(mol)
        c_smi = Chem.MolToSmiles(mol, canonical=True)
        if not c_smi or "." in c_smi:
            return None
        if c_smi in _FOAM_SMI_CACHE:
            res_cached = _FOAM_SMI_CACHE[c_smi]
            if res_cached is None:
                return None
            if check_reasonable and not is_chemically_reasonable(res_cached[3]):
                return None
            return res_cached
        mol_c = Chem.MolFromSmiles(c_smi)
        if mol_c is None:
            _FOAM_SMI_CACHE[c_smi] = None
            return None
        if check_reasonable and not is_chemically_reasonable(mol_c):
            return None
        tmol = _TAUT_CANON.Canonicalize(mol_c)
        ik14 = Chem.MolToInchiKey(tmol)[:14]
        if not ik14:
            _FOAM_SMI_CACHE[c_smi] = None
            return None
        mass = float(ExactMolWt(mol_c))
        res = (c_smi, ik14, mass, mol_c)
        if len(_FOAM_SMI_CACHE) > 120_000:
            _FOAM_SMI_CACHE.clear()
        _FOAM_SMI_CACHE[c_smi] = res
        return res
    except Exception:
        return None


def is_chemically_reasonable(mol: Chem.Mol, max_sa: float = 6.8) -> bool:
    """Filters unrealistic strained / unstable valence-valid graph-GA decoys."""
    if mol is None:
        return False
    ri = mol.GetRingInfo()
    atom_rings = ri.AtomRings()
    # Reject 3-membered rings with double bonds/fused strain or >2 rings sharing >=2 atoms with size <=4
    small_rings = [set(r) for r in atom_rings if len(r) <= 4]
    for r in small_rings:
        if len(r) == 3:
            for idx in r:
                a = mol.GetAtomWithIdx(idx)
                if a.GetIsAromatic() or a.GetHybridization() == Chem.HybridizationType.SP2:
                    return False
    for i in range(len(small_rings)):
        for j in range(i + 1, len(small_rings)):
            if len(small_rings[i] & small_rings[j]) >= 2:
                return False
    # Reject allenes / cumulated double bonds in rings <= 8
    for a in mol.GetAtoms():
        if a.IsInRing() and a.GetHybridization() == Chem.HybridizationType.SP:
            # Allow nitrile/alkyne exocyclic, forbid ring sp atoms in rings < 8
            for r in atom_rings:
                if a.GetIdx() in r and len(r) < 8:
                    return False
    if _sascorer is not None:
        try:
            if float(_sascorer.calculateScore(mol)) > max_sa:
                return False
        except Exception:
            return False
    return True


def _atom_elem_h_signature(mol: Chem.Mol, atom_indices: Sequence[int]) -> Tuple[Tuple[int, int], ...]:
    """Exact element + total-attached-H count tuple on a subset of atoms in `mol`."""
    counts: Dict[int, int] = defaultdict(int)
    h_tot = 0
    for idx in atom_indices:
        a = mol.GetAtomWithIdx(int(idx))
        counts[a.GetAtomicNum()] += 1
        h_tot += int(a.GetTotalNumHs())
    if h_tot > 0:
        counts[1] += h_tot
    return tuple(sorted(counts.items()))


def _connected_components_after_cuts(mol: Chem.Mol, cut_bond_indices: Set[int]) -> List[List[int]]:
    n = mol.GetNumAtoms()
    visited = [False] * n
    comps: List[List[int]] = []
    adj: List[List[int]] = [[] for _ in range(n)]
    for b in mol.GetBonds():
        if b.GetIdx() in cut_bond_indices:
            continue
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        adj[u].append(v)
        adj[v].append(u)
    for start in range(n):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        comp = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nxt in adj[cur]:
                if not visited[nxt]:
                    visited[nxt] = True
                    stack.append(nxt)
        comps.append(comp)
    return comps


def _extract_submol_with_anchors(
    mol: Chem.Mol,
    keep_atoms: Sequence[int],
    anchors: Sequence[int],
) -> Tuple[Chem.Mol, List[int], str]:
    """Extracts induced submolecule on `keep_atoms` (kekulized copy) and returns (submol, mapped_anchors, tagged_canon_smi)."""
    m_kek = Chem.Mol(mol)
    try:
        Chem.Kekulize(m_kek, clearAromaticFlags=True)
    except Exception:
        pass

    keep_set = set(int(x) for x in keep_atoms)
    old_to_new: Dict[int, int] = {}
    rw = Chem.RWMol()
    for old_idx in keep_atoms:
        oi = int(old_idx)
        a_orig = m_kek.GetAtomWithIdx(oi)
        a_new = Chem.Atom(a_orig.GetAtomicNum())
        a_new.SetFormalCharge(a_orig.GetFormalCharge())
        a_new.SetNumExplicitHs(a_orig.GetTotalNumHs())
        a_new.SetNoImplicit(True)
        old_to_new[oi] = rw.AddAtom(a_new)

    for b in m_kek.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if u in keep_set and v in keep_set:
            bt = b.GetBondType()
            if bt == Chem.BondType.AROMATIC:
                bt = Chem.BondType.SINGLE
            rw.AddBond(old_to_new[u], old_to_new[v], bt)

    sub_mol = rw.GetMol()
    mapped_anchors = [old_to_new[int(a)] for a in anchors]

    # Build tagged canonical SMILES to detect structurally distinct sub-fragments
    rw_tag = Chem.RWMol(sub_mol)
    for k, anc in enumerate(mapped_anchors):
        d_atom = Chem.Atom(0)
        d_atom.SetIsotope(k + 1)
        d_idx = rw_tag.AddAtom(d_atom)
        rw_tag.AddBond(anc, d_idx, Chem.BondType.SINGLE)
    try:
        tag_smi = Chem.MolToSmiles(rw_tag.GetMol(), canonical=True)
    except Exception:
        tag_smi = f"raw_{len(keep_atoms)}_{mapped_anchors}"

    return sub_mol, mapped_anchors, tag_smi


def _splice_two_submols(
    sub1: Chem.Mol,
    anc1: Sequence[int],
    sub2: Chem.Mol,
    anc2: Sequence[int],
    bond_types: Sequence[Chem.BondType],
    target_formula: str,
) -> Optional[Tuple[str, str, float, Chem.Mol]]:
    """Splices `sub1` and `sub2` by adding `bond_types` between `anc1` and `anc2`, verifying exact formula."""
    try:
        comb = Chem.CombineMols(sub1, sub2)
        rw = Chem.RWMol(comb)
        offset = sub1.GetNumAtoms()
        for a1, a2, bt in zip(anc1, anc2, bond_types):
            rw.AddBond(int(a1), int(a2) + offset, bt)
        # Allow normal RDKit valence check after releasing NoImplicit only if needed,
        # Actually keeping explicit Hs fixed guarantees exact H-count preservation!
        m_out = rw.GetMol()
        for a in m_out.GetAtoms():
            nhs = a.GetNumExplicitHs()
            a.SetNoImplicit(False)
            a.SetNumExplicitHs(nhs)
        Chem.SanitizeMol(m_out)
        if rdMolDescriptors.CalcMolFormula(m_out) != target_formula:
            return None
        res = foam_metric_key(m_out, check_reasonable=True)
        if res is None:
            return None
        if rdMolDescriptors.CalcMolFormula(res[3]) != target_formula:
            return None
        return res
    except Exception:
        return None


# ==============================================================================
# 1. Hash-Indexed Exact-Subformula Non-Ring & Ring Crossover (FOAM Section S1.2)
# ==============================================================================
def generate_foam_crossovers(
    parent_mols: Sequence[Tuple[str, Chem.Mol, float]],
    target_formula: str,
    max_offspring: int = 80,
    rng: Optional[random.Random] = None,
    seen_iks: Optional[Set[str]] = None,
) -> List[Tuple[str, str, float, Chem.Mol]]:
    """Generates exact-formula crossover offspring across a population of `(ik, mol, weight)` parents.

    Indexes both 1-bond non-ring cuts and 2-bond same-ring cuts by `(bond_orders, sub_formula)`,
    then pairs structurally distinct fragments across distinct parents prioritized by parent weight.
    """
    if len(parent_mols) < 2:
        return []
    rng = rng or random.Random(42)
    seen = set(seen_iks) if seen_iks is not None else {ik for ik, _, _ in parent_mols}

    # Index 1-bond bridge fragments: key = (bt_int, sub_sig) -> list of (p_idx, weight, sub_mol, [anc], tag_smi)
    bridge_buckets: Dict[Any, List[Tuple[int, float, Chem.Mol, List[int], str]]] = defaultdict(list)
    # Index 2-bond ring fragments: key = ((bt1_int, bt2_int), sub_sig)
    ring_buckets: Dict[Any, List[Tuple[int, float, Chem.Mol, List[int], str]]] = defaultdict(list)

    bt_to_int = {
        Chem.BondType.SINGLE: 1,
        Chem.BondType.DOUBLE: 2,
        Chem.BondType.TRIPLE: 3,
    }
    int_to_bt = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE}

    for p_idx, (_, mol_orig, pw) in enumerate(parent_mols):
        m_kek = Chem.Mol(mol_orig)
        try:
            Chem.Kekulize(m_kek, clearAromaticFlags=True)
        except Exception:
            continue
        n_atoms = m_kek.GetNumAtoms()
        if n_atoms < 4:
            continue

        # 1a. Non-ring 1-bond cuts
        for b in m_kek.GetBonds():
            if b.IsInRing():
                continue
            bt_i = bt_to_int.get(b.GetBondType(), 0)
            if bt_i == 0:
                continue
            comps = _connected_components_after_cuts(m_kek, {b.GetIdx()})
            if len(comps) != 2:
                continue
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            c0, c1 = comps[0], comps[1]
            if len(c0) < 2 or len(c1) < 2:
                continue
            anc0 = u if u in c0 else v
            anc1 = v if anc0 == u else u
            for comp_atoms, anc in ((c0, anc0), (c1, anc1)):
                sig = _atom_elem_h_signature(m_kek, comp_atoms)
                sub_m, m_anc, tag_s = _extract_submol_with_anchors(m_kek, comp_atoms, [anc])
                bridge_buckets[(bt_i, sig)].append((p_idx, pw, sub_m, m_anc, tag_s))

        # 1b. Ring 2-bond cuts (within 5/6/7-membered rings)
        ri = m_kek.GetRingInfo()
        for b_ring in ri.BondRings():
            if not (5 <= len(b_ring) <= 7):
                continue
            rb_list = list(b_ring)
            for i in range(len(rb_list)):
                b1 = m_kek.GetBondWithIdx(rb_list[i])
                bt1 = bt_to_int.get(b1.GetBondType(), 0)
                if bt1 == 0:
                    continue
                u1, v1 = b1.GetBeginAtomIdx(), b1.GetEndAtomIdx()
                for j in range(i + 1, len(rb_list)):
                    b2 = m_kek.GetBondWithIdx(rb_list[j])
                    # Skip adjacent ring bonds if tiny 1-atom piece
                    u2, v2 = b2.GetBeginAtomIdx(), b2.GetEndAtomIdx()
                    if len({u1, v1, u2, v2}) < 4:
                        continue
                    bt2 = bt_to_int.get(b2.GetBondType(), 0)
                    if bt2 == 0:
                        continue
                    comps = _connected_components_after_cuts(m_kek, {b1.GetIdx(), b2.GetIdx()})
                    if len(comps) != 2:
                        continue
                    c0, c1 = comps[0], comps[1]
                    if len(c0) < 2 or len(c1) < 2:
                        continue
                    c0_set = set(c0)
                    a0_1 = u1 if u1 in c0_set else v1
                    a1_1 = v1 if a0_1 == u1 else u1
                    a0_2 = u2 if u2 in c0_set else v2
                    a1_2 = v2 if a0_2 == u2 else u2
                    for comp_atoms, ancs, bts in (
                        (c0, [a0_1, a0_2], (bt1, bt2)),
                        (c1, [a1_1, a1_2], (bt1, bt2)),
                    ):
                        sig = _atom_elem_h_signature(m_kek, comp_atoms)
                        sub_m, m_anc, tag_s = _extract_submol_with_anchors(m_kek, comp_atoms, ancs)
                        if bts[0] <= bts[1]:
                            ring_buckets[(bts, sig)].append((p_idx, pw, sub_m, m_anc, tag_s))
                        else:
                            ring_buckets[((bts[1], bts[0]), sig)].append(
                                (p_idx, pw, sub_m, [m_anc[1], m_anc[0]], tag_s)
                            )

    total_sig = _atom_elem_h_signature(parent_mols[0][1], list(range(parent_mols[0][1].GetNumAtoms())))
    tot_dict = dict(total_sig)

    def _comp_sig(sig: Tuple[Tuple[int, int], ...]) -> Tuple[Tuple[int, int], ...]:
        rem = dict(tot_dict)
        for z, cnt in sig:
            rem[z] = rem.get(z, 0) - cnt
        return tuple(sorted((z, c) for z, c in rem.items() if c > 0))

    # Build candidate splice pairs scored by pw1 + pw2
    splice_jobs: List[Tuple[float, Any]] = []

    for (bt_i, sig_a), list_a in bridge_buckets.items():
        sig_b = _comp_sig(sig_a)
        if sig_a > sig_b:
            continue
        list_b = bridge_buckets.get((bt_i, sig_b))
        if not list_b:
            continue
        # Deduplicate each side by tag_smi keeping highest-weight parent
        best_a: Dict[str, Tuple[int, float, Chem.Mol, List[int]]] = {}
        for p_i, pw, sm, anc, ts in list_a:
            if ts not in best_a or pw > best_a[ts][1]:
                best_a[ts] = (p_i, pw, sm, anc)
        best_b: Dict[str, Tuple[int, float, Chem.Mol, List[int]]] = {}
        for p_i, pw, sm, anc, ts in list_b:
            if ts not in best_b or pw > best_b[ts][1]:
                best_b[ts] = (p_i, pw, sm, anc)
        for ts_a, (pa, wa, sma, anca) in best_a.items():
            for ts_b, (pb, wb, smb, ancb) in best_b.items():
                if pa == pb:
                    continue
                splice_jobs.append((
                    wa + wb + rng.uniform(0.0, 0.05),
                    ("bridge", sma, anca, smb, ancb, [int_to_bt[bt_i]]),
                ))

    for (bts, sig_a), list_a in ring_buckets.items():
        sig_b = _comp_sig(sig_a)
        if sig_a > sig_b:
            continue
        list_b = ring_buckets.get((bts, sig_b))
        if not list_b:
            continue
        best_a = {}
        for p_i, pw, sm, anc, ts in list_a:
            if ts not in best_a or pw > best_a[ts][1]:
                best_a[ts] = (p_i, pw, sm, anc)
        best_b = {}
        for p_i, pw, sm, anc, ts in list_b:
            if ts not in best_b or pw > best_b[ts][1]:
                best_b[ts] = (p_i, pw, sm, anc)
        bt_objs = [int_to_bt[bts[0]], int_to_bt[bts[1]]]
        for ts_a, (pa, wa, sma, anca) in best_a.items():
            for ts_b, (pb, wb, smb, ancb) in best_b.items():
                if pa == pb:
                    continue
                splice_jobs.append((
                    wa + wb + 0.05 + rng.uniform(0.0, 0.05),
                    ("ring", sma, anca, smb, ancb, bt_objs),
                ))

    splice_jobs.sort(key=lambda x: -x[0])
    out: List[Tuple[str, str, float, Chem.Mol]] = []
    max_attempts = max(max_offspring * 5, 120)

    for _, job in splice_jobs[:max_attempts]:
        if len(out) >= max_offspring:
            break
        kind, sma, anca, smb, ancb, bt_objs = job
        if kind == "bridge":
            res = _splice_two_submols(sma, anca, smb, ancb, bt_objs, target_formula)
            if res is not None and res[1] not in seen:
                seen.add(res[1])
                out.append(res)
        else:
            # Try both ring-attachment orientations (parallel & antiparallel)!
            orientations = [ancb]
            if bt_objs[0] == bt_objs[1]:
                orientations.append([ancb[1], ancb[0]])
            for anc_b_try in orientations:
                res = _splice_two_submols(sma, anca, smb, anc_b_try, bt_objs, target_formula)
                if res is not None and res[1] not in seen:
                    seen.add(res[1])
                    out.append(res)
                    if len(out) >= max_offspring:
                        break

    return out


# ==============================================================================
# 2. FOAM 7 Formula-Preserving Graph Mutation Operators (Supplementary Table S1)
# ==============================================================================
def _kekulized_copy(mol: Chem.Mol) -> Optional[Chem.Mol]:
    m = Chem.Mol(mol)
    try:
        Chem.Kekulize(m, clearAromaticFlags=True)
        return m
    except Exception:
        return None


def _finalize_mutant(rw: Chem.RWMol, target_formula: str) -> Optional[Tuple[str, str, float, Chem.Mol]]:
    try:
        m = rw.GetMol()
        for a in m.GetAtoms():
            a.SetNoImplicit(False)
            a.SetNumExplicitHs(0)
        Chem.SanitizeMol(m)
        if rdMolDescriptors.CalcMolFormula(m) != target_formula:
            return None
        res = foam_metric_key(m, check_reasonable=True)
        if res is None:
            return None
        if rdMolDescriptors.CalcMolFormula(res[3]) != target_formula:
            return None
        return res
    except Exception:
        return None


def _mut_op1_bond_upgrade_downgrade(m_kek: Chem.Mol, target_formula: str, rng: random.Random, limit: int = 4):
    """Op 1 (p=0.14): Upgrade one bond (+1 order, -2H) and downgrade another bond (-1 order, +2H)."""
    up_bonds = []
    dn_bonds = []
    for b in m_kek.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        au, av = m_kek.GetAtomWithIdx(u), m_kek.GetAtomWithIdx(v)
        bt = b.GetBondType()
        if bt in (Chem.BondType.SINGLE, Chem.BondType.DOUBLE) and au.GetTotalNumHs() >= 1 and av.GetTotalNumHs() >= 1:
            if not (b.IsInRing() and bt == Chem.BondType.DOUBLE):
                up_bonds.append(b.GetIdx())
        if bt in (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE):
            dn_bonds.append(b.GetIdx())
    if not up_bonds or not dn_bonds:
        return []
    rng.shuffle(up_bonds)
    rng.shuffle(dn_bonds)
    out = []
    for bi_u in up_bonds[:5]:
        bu = m_kek.GetBondWithIdx(bi_u)
        atoms_u = {bu.GetBeginAtomIdx(), bu.GetEndAtomIdx()}
        for bi_d in dn_bonds[:5]:
            if bi_u == bi_d:
                continue
            bd = m_kek.GetBondWithIdx(bi_d)
            if atoms_u & {bd.GetBeginAtomIdx(), bd.GetEndAtomIdx()}:
                continue
            rw = Chem.RWMol(m_kek)
            rw.GetBondWithIdx(bi_u).SetBondType(
                Chem.BondType.DOUBLE if bu.GetBondType() == Chem.BondType.SINGLE else Chem.BondType.TRIPLE
            )
            rw.GetBondWithIdx(bi_d).SetBondType(
                Chem.BondType.SINGLE if bd.GetBondType() == Chem.BondType.DOUBLE else Chem.BondType.DOUBLE
            )
            res = _finalize_mutant(rw, target_formula)
            if res is not None:
                out.append(res)
                if len(out) >= limit:
                    return out
    return out


def _mut_op2_downgrade_and_ring_form(m_kek: Chem.Mol, target_formula: str, rng: random.Random, limit: int = 4):
    """Op 2 (p=0.07): Downgrade a double/triple bond (+2H) and form a new 5/6-membered single-bond ring (-2H)."""
    dn_bonds = [b.GetIdx() for b in m_kek.GetBonds() if b.GetBondType() in (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE)]
    if not dn_bonds:
        return []
    dmat = Chem.GetDistanceMatrix(m_kek)
    n = m_kek.GetNumAtoms()
    h_atoms = [i for i in range(n) if m_kek.GetAtomWithIdx(i).GetTotalNumHs() >= 1]
    close_pairs = []
    for idx_i in range(len(h_atoms)):
        u = h_atoms[idx_i]
        for idx_j in range(idx_i + 1, len(h_atoms)):
            v = h_atoms[idx_j]
            if int(dmat[u, v]) in (4, 5):  # forms 5- or 6-membered ring!
                close_pairs.append((u, v))
    if not close_pairs:
        return []
    rng.shuffle(dn_bonds)
    rng.shuffle(close_pairs)
    out = []
    for bi_d in dn_bonds[:4]:
        bd = m_kek.GetBondWithIdx(bi_d)
        for u, v in close_pairs[:6]:
            rw = Chem.RWMol(m_kek)
            rw.GetBondWithIdx(bi_d).SetBondType(
                Chem.BondType.SINGLE if bd.GetBondType() == Chem.BondType.DOUBLE else Chem.BondType.DOUBLE
            )
            if rw.GetBondBetweenAtoms(u, v) is None:
                rw.AddBond(u, v, Chem.BondType.SINGLE)
                res = _finalize_mutant(rw, target_formula)
                if res is not None:
                    out.append(res)
                    if len(out) >= limit:
                        return out
    return out


def _mut_op3_upgrade_and_ring_break(m_kek: Chem.Mol, target_formula: str, rng: random.Random, limit: int = 4):
    """Op 3 (p=0.07): Break a single ring bond (+2H) and upgrade another bond (-2H)."""
    ring_singles = [
        b.GetIdx() for b in m_kek.GetBonds()
        if b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE
    ]
    if not ring_singles:
        return []
    up_bonds = []
    for b in m_kek.GetBonds():
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if b.GetBondType() in (Chem.BondType.SINGLE, Chem.BondType.DOUBLE):
            if m_kek.GetAtomWithIdx(u).GetTotalNumHs() >= 1 and m_kek.GetAtomWithIdx(v).GetTotalNumHs() >= 1:
                up_bonds.append((b.GetIdx(), u, v, b.GetBondType()))
    if not up_bonds:
        return []
    rng.shuffle(ring_singles)
    rng.shuffle(up_bonds)
    out = []
    for bi_r in ring_singles[:5]:
        br = m_kek.GetBondWithIdx(bi_r)
        ru, rv = br.GetBeginAtomIdx(), br.GetEndAtomIdx()
        for bi_u, uu, uv, bt_u in up_bonds[:5]:
            if bi_r == bi_u:
                continue
            rw = Chem.RWMol(m_kek)
            rw.GetBondBetweenAtoms(uu, uv).SetBondType(
                Chem.BondType.DOUBLE if bt_u == Chem.BondType.SINGLE else Chem.BondType.TRIPLE
            )
            rw.RemoveBond(ru, rv)
            res = _finalize_mutant(rw, target_formula)
            if res is not None:
                out.append(res)
                if len(out) >= limit:
                    return out
    return out


def _mut_op4_ring_break_and_form(m_kek: Chem.Mol, target_formula: str, rng: random.Random, limit: int = 5):
    """Op 4 (p=0.16): Break a single ring bond (+2H) and form a new 5/6-membered single ring bond (-2H)."""
    ring_singles = [
        (b.GetIdx(), b.GetBeginAtomIdx(), b.GetEndAtomIdx())
        for b in m_kek.GetBonds()
        if b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE
    ]
    if not ring_singles:
        return []
    rng.shuffle(ring_singles)
    out = []
    for bi_r, ru, rv in ring_singles[:5]:
        # Remove bond (ru, rv) first, check connectivity & distances in broken graph
        rw_base = Chem.RWMol(m_kek)
        rw_base.RemoveBond(ru, rv)
        try:
            m_tmp = rw_base.GetMol()
            for a in m_tmp.GetAtoms():
                a.SetNoImplicit(False)
                a.SetNumExplicitHs(0)
            Chem.SanitizeMol(m_tmp)
        except Exception:
            continue
        dmat = Chem.GetDistanceMatrix(m_tmp)
        n = m_tmp.GetNumAtoms()
        # Either reconnect one of {ru, rv} to a new H-bearing atom (ring expansion/contraction/spiro shift)
        # or connect any two d in {4, 5} H-bearing atoms
        h_atoms = [i for i in range(n) if m_tmp.GetAtomWithIdx(i).GetTotalNumHs() >= 1]
        cand_pairs = []
        for anchor in (ru, rv):
            if m_tmp.GetAtomWithIdx(anchor).GetTotalNumHs() >= 1:
                for z in h_atoms:
                    if z not in (ru, rv) and int(dmat[anchor, z]) in (4, 5):
                        cand_pairs.append((anchor, z))
        rng.shuffle(cand_pairs)
        for u_new, v_new in cand_pairs[:4]:
            rw = Chem.RWMol(m_tmp)
            if rw.GetBondBetweenAtoms(u_new, v_new) is None:
                rw.AddBond(u_new, v_new, Chem.BondType.SINGLE)
                res = _finalize_mutant(rw, target_formula)
                if res is not None:
                    out.append(res)
                    if len(out) >= limit:
                        return out
    return out


def _mut_op5_cut_and_paste(m_kek: Chem.Mol, target_formula: str, rng: random.Random, limit: int = 8):
    """Op 5 (p=0.28): Move ANY acyclic branch / functional group / ring substituent across single bonds."""
    single_bridges = []
    for b in m_kek.GetBonds():
        if not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE:
            single_bridges.append((b.GetIdx(), b.GetBeginAtomIdx(), b.GetEndAtomIdx()))
    if not single_bridges:
        return []
    rng.shuffle(single_bridges)
    out = []
    for b_idx, u, v in single_bridges[:8]:
        comps = _connected_components_after_cuts(m_kek, {b_idx})
        if len(comps) != 2:
            continue
        c0, c1 = comps[0], comps[1]
        # Treat smaller component as moving substituent/branch `sub`, larger as scaffold `scaf`
        if len(c0) <= len(c1):
            sub_atoms, scaf_atoms = set(c0), c1
            sub_root = u if u in sub_atoms else v
            old_scaf_attach = v if sub_root == u else u
        else:
            sub_atoms, scaf_atoms = set(c1), c0
            sub_root = u if u in sub_atoms else v
            old_scaf_attach = v if sub_root == u else u
        acceptors = [
            z for z in scaf_atoms
            if z != old_scaf_attach and m_kek.GetAtomWithIdx(z).GetTotalNumHs() >= 1
        ]
        if not acceptors:
            continue
        old_z = m_kek.GetAtomWithIdx(old_scaf_attach).GetAtomicNum()
        old_ring = m_kek.GetAtomWithIdx(old_scaf_attach).IsInRing()
        rng.shuffle(acceptors)
        # Prioritize biosynthetically conserved transfers (e.g. O-Me <-> O-H, ring-C <-> ring-C, heteroatom <-> heteroatom)
        acceptors.sort(
            key=lambda z: (
                0 if m_kek.GetAtomWithIdx(z).GetAtomicNum() == old_z else (1 if m_kek.GetAtomWithIdx(z).GetAtomicNum() != 6 else 2),
                0 if m_kek.GetAtomWithIdx(z).IsInRing() == old_ring else 1,
            )
        )
        for z_dst in acceptors[:5]:
            rw = Chem.RWMol(m_kek)
            rw.RemoveBond(sub_root, old_scaf_attach)
            rw.AddBond(sub_root, z_dst, Chem.BondType.SINGLE)
            res = _finalize_mutant(rw, target_formula)
            if res is not None:
                out.append(res)
                if len(out) >= limit:
                    return out
    return out


def _mut_op8_linker_inversion(m_kek: Chem.Mol, target_formula: str, rng: random.Random, limit: int = 4):
    """Op 8 (Generalized 2-bond divalent linker flip): R1-A-B-R2 <-> R1-B-A-R2 (ester, amide, sulfonamide, -CH2O-, enone)."""
    out = []
    bonds = list(m_kek.GetBonds())
    rng.shuffle(bonds)
    for b_ab in bonds:
        if b_ab.IsInRing():
            continue
        a_idx, b_idx = b_ab.GetBeginAtomIdx(), b_ab.GetEndAtomIdx()
        aa, ab = m_kek.GetAtomWithIdx(a_idx), m_kek.GetAtomWithIdx(b_idx)
        # Skip symmetric atom pairs with identical atomic num & degree & H count
        if (aa.GetAtomicNum(), aa.GetDegree(), aa.GetTotalNumHs()) == (ab.GetAtomicNum(), ab.GetDegree(), ab.GetTotalNumHs()):
            continue
        # Find non-ring single bonds (r1 - a_idx) and (b_idx - r2) whose removal splits molecule into 3 pieces (R1, linker, R2)
        r1_cands = [
            nb.GetIdx() for nb in aa.GetNeighbors()
            if nb.GetIdx() != b_idx
            and not m_kek.GetBondBetweenAtoms(a_idx, nb.GetIdx()).IsInRing()
            and m_kek.GetBondBetweenAtoms(a_idx, nb.GetIdx()).GetBondType() == Chem.BondType.SINGLE
        ]
        r2_cands = [
            nb.GetIdx() for nb in ab.GetNeighbors()
            if nb.GetIdx() != a_idx
            and not m_kek.GetBondBetweenAtoms(b_idx, nb.GetIdx()).IsInRing()
            and m_kek.GetBondBetweenAtoms(b_idx, nb.GetIdx()).GetBondType() == Chem.BondType.SINGLE
        ]
        for r1 in r1_cands[:2]:
            b1 = m_kek.GetBondBetweenAtoms(r1, a_idx).GetIdx()
            for r2 in r2_cands[:2]:
                if r1 == r2:
                    continue
                b2 = m_kek.GetBondBetweenAtoms(b_idx, r2).GetIdx()
                if len(_connected_components_after_cuts(m_kek, {b1, b2})) != 3:
                    continue
                rw = Chem.RWMol(m_kek)
                rw.RemoveBond(r1, a_idx)
                rw.RemoveBond(b_idx, r2)
                rw.AddBond(r1, b_idx, Chem.BondType.SINGLE)
                rw.AddBond(a_idx, r2, Chem.BondType.SINGLE)
                res = _finalize_mutant(rw, target_formula)
                if res is not None:
                    out.append(res)
                    if len(out) >= limit:
                        return out
    return out


def _mut_op6_heteroatom_migration(mol_orig: Chem.Mol, target_formula: str, rng: random.Random, limit: int = 6):
    """Op 6 (p=0.14): Swap divalent -O-/-S-/-NH- with -CH2-, or trivalent >N-/arom-n with >CH-/arom-cH."""
    m_kek = _kekulized_copy(mol_orig)
    if m_kek is None:
        return []
    div_het = []   # -O-, -S-, -NH- (2 single bonds)
    ch2_sites = [] # -CH2- (C with 2 single bonds and 2 Hs)
    triv_n = []    # N with 0 Hs, formal charge 0, total bond order 3 (e.g. pyridine-like or tertiary amine)
    ch_sites = []  # C with 1 H, formal charge 0, total bond order 3 (matched bond-order multiset!)

    for a in m_kek.GetAtoms():
        idx = a.GetIdx()
        z = a.GetAtomicNum()
        fc = a.GetFormalCharge()
        if fc != 0:
            continue
        nhs = a.GetTotalNumHs()
        btypes = tuple(sorted(int(b.GetBondTypeAsDouble()) for b in a.GetBonds()))
        if btypes == (1, 1):
            if z in (8, 16) and nhs == 0:
                div_het.append((idx, z))
            elif z == 7 and nhs == 1:
                div_het.append((idx, 7))
            elif z == 6 and nhs == 2:
                ch2_sites.append(idx)
        elif sum(btypes) == 3:
            if z == 7 and nhs == 0:
                triv_n.append((idx, btypes))
            elif z == 6 and nhs == 1:
                ch_sites.append((idx, btypes))

    out = []
    if div_het and ch2_sites:
        rng.shuffle(div_het)
        rng.shuffle(ch2_sites)
        for h_idx, z_het in div_het[:4]:
            for c_idx in ch2_sites[:4]:
                # Avoid creating unstable O-O / O-N / S-O peroxides unless valid
                c_nbr_zs = [nb.GetAtomicNum() for nb in m_kek.GetAtomWithIdx(c_idx).GetNeighbors() if nb.GetIdx() != h_idx]
                if z_het in (8, 16) and any(nz in (7, 8, 16) for nz in c_nbr_zs):
                    continue
                rw = Chem.RWMol(m_kek)
                rw.GetAtomWithIdx(h_idx).SetAtomicNum(6)
                rw.GetAtomWithIdx(c_idx).SetAtomicNum(z_het)
                res = _finalize_mutant(rw, target_formula)
                if res is not None:
                    out.append(res)
                    if len(out) >= limit:
                        return out

    if triv_n and ch_sites and len(out) < limit:
        rng.shuffle(triv_n)
        rng.shuffle(ch_sites)
        for n_idx, bt_n in triv_n[:4]:
            for c_idx, bt_c in ch_sites[:5]:
                if bt_n != bt_c:
                    continue
                rw = Chem.RWMol(m_kek)
                rw.GetAtomWithIdx(n_idx).SetAtomicNum(6)
                rw.GetAtomWithIdx(c_idx).SetAtomicNum(7)
                res = _finalize_mutant(rw, target_formula)
                if res is not None:
                    out.append(res)
                    if len(out) >= limit:
                        return out
    return out


def _mut_op7_ring_fusion_shift(m_kek: Chem.Mol, target_formula: str, rng: random.Random, limit: int = 4):
    """Op 7 (p=0.14): Shift fused-ring junction or walk biaryl/bicyclic inter-ring bond along perimeter."""
    ri = m_kek.GetRingInfo()
    atom_rings = [set(r) for r in ri.AtomRings() if 5 <= len(r) <= 7]
    if len(atom_rings) < 2:
        return []
    out = []
    # Case A: Two rings linked by an exocyclic single bond (r1_u - r2_v) -> walk attachment or fuse if unsaturated!
    for i in range(len(atom_rings)):
        for j in range(i + 1, len(atom_rings)):
            r1, r2 = atom_rings[i], atom_rings[j]
            shared = r1 & r2
            if len(shared) == 0:
                # Look for single bond linking r1 and r2
                for u in r1:
                    for nb in m_kek.GetAtomWithIdx(u).GetNeighbors():
                        v = nb.GetIdx()
                        if v in r2:
                            b = m_kek.GetBondBetweenAtoms(u, v)
                            if b is not None and not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE:
                                # Walk v to another H-bearing atom on r2, or u to another H-bearing atom on r1
                                for r_dst in [z for z in r2 if z != v and m_kek.GetAtomWithIdx(z).GetTotalNumHs() >= 1][:3]:
                                    rw = Chem.RWMol(m_kek)
                                    rw.RemoveBond(u, v)
                                    rw.AddBond(u, r_dst, Chem.BondType.SINGLE)
                                    res = _finalize_mutant(rw, target_formula)
                                    if res is not None:
                                        out.append(res)
                                        if len(out) >= limit:
                                            return out
            elif len(shared) == 2:
                # Fused ring junction (j1, j2): shift one non-shared perimeter bond of r2 to an adjacent H-bearing atom of r1!
                j1, j2 = tuple(shared)
                for j_anc, j_oth in ((j1, j2), (j2, j1)):
                    r2_nbrs = [
                        nb.GetIdx() for nb in m_kek.GetAtomWithIdx(j_anc).GetNeighbors()
                        if nb.GetIdx() in (r2 - r1)
                    ]
                    r1_cands = [
                        nb.GetIdx() for nb in m_kek.GetAtomWithIdx(j_anc).GetNeighbors()
                        if nb.GetIdx() in (r1 - r2) and m_kek.GetAtomWithIdx(nb.GetIdx()).GetTotalNumHs() >= 1
                    ]
                    for w_r2 in r2_nbrs:
                        b_w = m_kek.GetBondBetweenAtoms(j_anc, w_r2)
                        if b_w is not None and b_w.GetBondType() == Chem.BondType.SINGLE:
                            for dst_r1 in r1_cands:
                                rw = Chem.RWMol(m_kek)
                                rw.RemoveBond(j_anc, w_r2)
                                rw.AddBond(dst_r1, w_r2, Chem.BondType.SINGLE)
                                res = _finalize_mutant(rw, target_formula)
                                if res is not None:
                                    out.append(res)
                                    if len(out) >= limit:
                                        return out
    return out


def _mut_op9_two_substituent_swap(m_kek: Chem.Mol, target_formula: str, rng: random.Random, limit: int = 4):
    """Op 9: Direct 2-substituent exchange (A-X + B-Y <-> A-Y + B-X) across ring/amide/scaffold anchors with 0 free Hs."""
    bridges = [
        (b.GetIdx(), b.GetBeginAtomIdx(), b.GetEndAtomIdx())
        for b in m_kek.GetBonds()
        if not b.IsInRing() and b.GetBondType() == Chem.BondType.SINGLE
    ]
    if len(bridges) < 2:
        return []
    rng.shuffle(bridges)
    bridges = bridges[:14]
    out = []
    for i in range(len(bridges)):
        bi1, u1, v1 = bridges[i]
        for j in range(i + 1, len(bridges)):
            bi2, u2, v2 = bridges[j]
            if len({u1, v1, u2, v2}) < 4:
                continue
            comps = _connected_components_after_cuts(m_kek, {bi1, bi2})
            if len(comps) != 3:
                continue
            # Identify the central scaffold component containing one endpoint from bi1 and one from bi2
            scaf_set = None
            for c in comps:
                cs = set(c)
                if ((u1 in cs) ^ (v1 in cs)) and ((u2 in cs) ^ (v2 in cs)):
                    scaf_set = cs
                    break
            if scaf_set is None:
                continue
            a1, x1 = (u1, v1) if u1 in scaf_set else (v1, u1)
            a2, x2 = (u2, v2) if u2 in scaf_set else (v2, u2)
            rw = Chem.RWMol(m_kek)
            rw.RemoveBond(a1, x1)
            rw.RemoveBond(a2, x2)
            rw.AddBond(a1, x2, Chem.BondType.SINGLE)
            rw.AddBond(a2, x1, Chem.BondType.SINGLE)
            res = _finalize_mutant(rw, target_formula)
            if res is not None:
                out.append(res)
                if len(out) >= limit:
                    return out
    return out


def _mut_op10_ch2_chain_insertion(m_kek: Chem.Mol, target_formula: str, rng: random.Random, limit: int = 3):
    """Op 10: Homologation methyl-to-methylene transfer (Src-CH3 + U-V <-> Src-H + U-CH2-V)."""
    methyls = []
    bridges = []
    for b in m_kek.GetBonds():
        if b.IsInRing() or b.GetBondType() != Chem.BondType.SINGLE:
            continue
        u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        au, av = m_kek.GetAtomWithIdx(u), m_kek.GetAtomWithIdx(v)
        if au.GetAtomicNum() == 6 and au.GetDegree() == 1 and au.GetTotalNumHs() == 3:
            methyls.append((u, v))
        elif av.GetAtomicNum() == 6 and av.GetDegree() == 1 and av.GetTotalNumHs() == 3:
            methyls.append((v, u))
        else:
            bridges.append((u, v))
    if not methyls or not bridges:
        return []
    rng.shuffle(methyls)
    rng.shuffle(bridges)
    out = []
    for me_idx, src_idx in methyls[:4]:
        for u, v in bridges[:5]:
            if me_idx in (u, v):
                continue
            # Avoid O-CH2-O / N-CH2-O unstable hemiacetals/aminals unless C-bonded
            zu = m_kek.GetAtomWithIdx(u).GetAtomicNum()
            zv = m_kek.GetAtomWithIdx(v).GetAtomicNum()
            if zu != 6 and zv != 6:
                continue
            rw = Chem.RWMol(m_kek)
            rw.RemoveBond(me_idx, src_idx)
            rw.RemoveBond(u, v)
            rw.AddBond(u, me_idx, Chem.BondType.SINGLE)
            rw.AddBond(me_idx, v, Chem.BondType.SINGLE)
            res = _finalize_mutant(rw, target_formula)
            if res is not None:
                out.append(res)
                if len(out) >= limit:
                    return out
    return out


def generate_foam_mutations(
    mol: Chem.Mol,
    target_formula: str,
    max_per_parent: int = 16,
    rng: Optional[random.Random] = None,
    seen_iks: Optional[Set[str]] = None,
) -> List[Tuple[str, str, float, Chem.Mol]]:
    """Applies FOAM Table S1 + MS/MS constitutional isomer mutation operators to `mol`."""
    rng = rng or random.Random(42)
    seen = set(seen_iks) if seen_iks is not None else set()
    m_kek = _kekulized_copy(mol)
    if m_kek is None:
        return []

    has_rings = m_kek.GetRingInfo().NumRings() > 0
    ops_results: List[Tuple[str, str, float, Chem.Mol]] = []
    ops_results.extend(_mut_op5_cut_and_paste(m_kek, target_formula, rng, limit=5))
    ops_results.extend(_mut_op9_two_substituent_swap(m_kek, target_formula, rng, limit=4))
    ops_results.extend(_mut_op8_linker_inversion(m_kek, target_formula, rng, limit=3))
    ops_results.extend(_mut_op6_heteroatom_migration(mol, target_formula, rng, limit=4))
    ops_results.extend(_mut_op10_ch2_chain_insertion(m_kek, target_formula, rng, limit=3))
    if has_rings:
        ops_results.extend(_mut_op4_ring_break_and_form(m_kek, target_formula, rng, limit=3))
        ops_results.extend(_mut_op7_ring_fusion_shift(m_kek, target_formula, rng, limit=3))
    ops_results.extend(_mut_op1_bond_upgrade_downgrade(m_kek, target_formula, rng, limit=2))
    if has_rings:
        ops_results.extend(_mut_op2_downgrade_and_ring_form(m_kek, target_formula, rng, limit=2))
        ops_results.extend(_mut_op3_upgrade_and_ring_break(m_kek, target_formula, rng, limit=2))

    dedup: List[Tuple[str, str, float, Chem.Mol]] = []
    for item in ops_results:
        if item[1] not in seen:
            seen.add(item[1])
            dedup.append(item)
            if len(dedup) >= max_per_parent:
                break
    return dedup


# ==============================================================================
# 3. NSGA-II Non-Dominated Pareto Sorting & Crowding Distance (FOAM Methods)
# ==============================================================================
def nsga2_select(
    items: Sequence[Tuple[Any, float, float]],
    k: int,
) -> List[Any]:
    """Selects top `k` items by 2-objective maximization `(sim, norm_sa)` using NSGA-II fronts + crowding distance."""
    n = len(items)
    if n <= k:
        return [x[0] for x in sorted(items, key=lambda t: (-t[1], -t[2]))]

    sims = np.array([float(x[1]) for x in items], dtype=np.float64)
    sas = np.array([float(x[2]) for x in items], dtype=np.float64)

    # Dominance matrix: i dominates j iff (sim_i >= sim_j & sa_i >= sa_j) and at least one >
    dom_cnt = np.zeros(n, dtype=np.int32)
    dominates: List[List[int]] = [[] for _ in range(n)]
    for i in range(n):
        ge = (sims[i] >= sims) & (sas[i] >= sas)
        gt = (sims[i] > sims) | (sas[i] > sas)
        d_mask = ge & gt
        d_mask[i] = False
        js = np.flatnonzero(d_mask)
        dominates[i] = js.tolist()
        dom_cnt[js] += 1

    fronts: List[List[int]] = []
    cur = np.flatnonzero(dom_cnt == 0).tolist()
    while cur:
        fronts.append(cur)
        nxt = []
        for i in cur:
            for j in dominates[i]:
                dom_cnt[j] -= 1
                if dom_cnt[j] == 0:
                    nxt.append(j)
        cur = nxt

    selected: List[Any] = []
    for front in fronts:
        if len(selected) + len(front) <= k:
            # Sort inside accepted front by spectral similarity descending
            front_sorted = sorted(front, key=lambda idx: (-sims[idx], -sas[idx]))
            selected.extend(items[idx][0] for idx in front_sorted)
            if len(selected) == k:
                break
        else:
            rem = k - len(selected)
            m_f = len(front)
            crowd = np.zeros(m_f, dtype=np.float64)
            for arr in (sims[front], sas[front]):
                order = np.argsort(arr)
                span = float(arr[order[-1]] - arr[order[0]])
                crowd[order[0]] = 1e9
                crowd[order[-1]] = 1e9
                if span > 1e-9 and m_f > 2:
                    for pos in range(1, m_f - 1):
                        crowd[order[pos]] += float(arr[order[pos + 1]] - arr[order[pos - 1]]) / span
            pick = sorted(range(m_f), key=lambda pos: (-crowd[pos], -sims[front[pos]]))[:rem]
            selected.extend(items[front[pos]][0] for pos in pick)
            break
    return selected


# ==============================================================================
# 4. Multi-Round FOAM Pool Augmentation Guided by DualLineGraphC2MSNet
# ==============================================================================
@torch.no_grad()
def run_foam_pool_optimization(
    c2ms_net: Any,
    pools: Dict[Any, Dict[str, dict]],
    spec_by_mol: Dict[Any, List[dict]],
    neutral_by_mol: Dict[Any, float],
    device: torch.device,
    n_generations: int = 2,
    mating_pool_size: int = 16,
    max_crossover_per_gen: int = 48,
    max_mut_per_parent: int = 6,
    keep_top_offspring: int = 24,
    mass_tol_da: float = 0.0050,
    batch_size: int = 128,
    graph_cache: Optional[Dict[str, Optional[Dict[str, Any]]]] = None,
    extra_scorer_fn: Optional[Callable[[Any, Dict[str, dict]], None]] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Runs `n_generations` of FOAM formula-constrained crossover + 7 mutations across `pools`.

    Seeds strictly from on-mass candidates already present in each molecule's generative `pool`
    (zero external database lookups!). Scores novel offspring in batched GPU passes using
    `DualLineGraphC2MSNet` (`score_pools_with_c2ms`), filters via NSGA-II `(c2ms_combo, norm_sa)`,
    populates MBR & parent-inheritance metadata on surviving `is_repaired=True` offspring,
    and re-normalizes `c2ms_iso_gap` / `c2ms_iso_z` on the augmented pools.
    """
    from lm.c2ms_linegraph import score_pools_with_c2ms

    if graph_cache is None:
        graph_cache = {}
    rng = random.Random(seed)

    # Track per-molecule evolutionary state
    mol_states: Dict[Any, Dict[str, Any]] = {}
    for mk, pool in pools.items():
        nm = neutral_by_mol.get(mk)
        if nm is None or not np.isfinite(nm) or float(nm) <= 0.0 or not pool:
            continue
        nm_f = float(nm)
        # Group on-mass seeds by exact chemical formula
        by_form: Dict[str, List[Tuple[str, dict, Chem.Mol, float]]] = defaultdict(list)
        vmax = max(
            max((float(e.get("votes", 0.0)) for e in pool.values() if not e.get("is_repaired", False)), default=1.0),
            1e-6,
        )
        direct_fps_scafs = []
        w_sum_d = 0.0
        for ik, e in pool.items():
            smi = e.get("smiles", "")
            if not smi:
                continue
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                continue
            if not e.get("is_repaired", False) and float(e.get("votes", 0.0)) > 0.0:
                wd = float(e["votes"]) / vmax
                fp_d = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
                try:
                    sc_d = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol), canonical=True)
                except Exception:
                    sc_d = ""
                direct_fps_scafs.append((fp_d, sc_d, wd))
                w_sum_d += wd
            if abs(float(e.get("mass", 0.0)) - nm_f) <= mass_tol_da:
                fs = e.get("c2ms_formula") or rdMolDescriptors.CalcMolFormula(mol)
                sa_n = compute_norm_sascore(mol)
                e["norm_sa"] = sa_n
                by_form[fs].append((ik, e, mol, sa_n))

        if not by_form:
            continue

        # Pick dominant formula(s): top formula by max(votes + c2ms_combo), plus 2nd formula if within 2.5 mDa & competitive
        scored_forms = []
        for fs, grp in by_form.items():
            best_w = max(
                (0.55 * (float(x[1].get("votes", 0.0)) / vmax if not x[1].get("is_repaired", False) else 0.25)
                 + float(x[1].get("c2ms_combo", 0.0))
                 + 0.35 * float(x[1].get("fp_comb_raw", 0.0)))
                for x in grp
            )
            scored_forms.append((best_w, fs, grp))
        scored_forms.sort(key=lambda t: -t[0])
        active_forms = [scored_forms[0]]
        if len(scored_forms) >= 2 and scored_forms[1][0] >= scored_forms[0][0] - 0.15:
            active_forms.append(scored_forms[1])

        mbr_max_d = max((float(e.get("mbr_tan_rel", 0.5)) for e in pool.values() if not e.get("is_repaired", False)), default=0.65)
        best_direct_unc = next(
            (float(e.get("unc_gate", 1.0)) for e in sorted(pool.values(), key=lambda x: -float(x.get("votes", 0.0))) if not e.get("is_repaired", False)),
            1.0,
        )

        mol_states[mk] = {
            "nm": nm_f,
            "vmax": vmax,
            "active_forms": active_forms,
            "seen_iks": set(pool.keys()),
            "direct_fps_scafs": direct_fps_scafs,
            "w_sum_d": w_sum_d,
            "mbr_max_d": mbr_max_d,
            "unc_gate": best_direct_unc,
            "all_offspring": {},  # ik -> dict
            "form_pops": {
                fs: [(ik, e, mol, sa_n) for (ik, e, mol, sa_n) in grp]
                for _, fs, grp in active_forms
            },
        }

    total_evaluated = 0
    for gen in range(n_generations):
        gen_offspring_pools: Dict[Any, Dict[str, dict]] = {}
        gen_mols_ref: Dict[Tuple[Any, str], Tuple[str, Chem.Mol, float, float]] = {}

        for mk, st in mol_states.items():
            vmax = st["vmax"]
            for _, fs, _ in st["active_forms"]:
                pop = st["form_pops"][fs]
                if not pop:
                    continue
                # NSGA-II selection of mating pool on (spectral_objective, norm_sa)
                nsga_in = [
                    (
                        (ik, e, mol, sa_n),
                        float(e.get("c2ms_combo", 0.0)) + 0.35 * float(e.get("fp_comb_raw", 0.0)),
                        sa_n,
                    )
                    for (ik, e, mol, sa_n) in pop
                ]
                mates = nsga2_select(nsga_in, k=min(mating_pool_size, len(pop)))

                parent_tuples = []
                for ik_p, e_p, mol_p, sa_p in mates:
                    pw = (
                        float(e_p.get("c2ms_combo", 0.0))
                        + 0.35 * float(e_p.get("fp_comb_raw", 0.0))
                        + 0.25 * (float(e_p.get("votes", 0.0)) / vmax if not e_p.get("is_repaired", False) else float(e_p.get("parent_strength", 0.3)))
                    )
                    parent_tuples.append((ik_p, mol_p, pw))

                best_parent_strength = max(
                    (
                        min(1.0, float(e_p.get("votes", 0.0)) / vmax + 0.5 * float(e_p.get("tf_prob_mean", 0.0)))
                        if not e_p.get("is_repaired", False)
                        else float(e_p.get("parent_strength", 0.35))
                    )
                    for _, e_p, _, _ in mates
                )

                # 1. FOAM formula-matched subgraph crossover
                xo_children = generate_foam_crossovers(
                    parent_tuples,
                    target_formula=fs,
                    max_offspring=max_crossover_per_gen,
                    rng=rng,
                    seen_iks=st["seen_iks"],
                )

                # 2. FOAM 7-operator mutations on top mates + 20% of crossover offspring
                mut_children = []
                for _, _, mol_p, _ in mates[:8]:
                    mut_children.extend(
                        generate_foam_mutations(
                            mol_p,
                            target_formula=fs,
                            max_per_parent=max_mut_per_parent,
                            rng=rng,
                            seen_iks=st["seen_iks"],
                        )
                    )
                for _, _, _, mol_xo in xo_children[:10]:
                    if rng.random() < 0.35:
                        mut_children.extend(
                            generate_foam_mutations(
                                mol_xo,
                                target_formula=fs,
                                max_per_parent=2,
                                rng=rng,
                                seen_iks=st["seen_iks"],
                            )
                        )

                for c_smi, ik_new, mass_new, mol_new in (xo_children + mut_children):
                    if abs(mass_new - st["nm"]) > mass_tol_da:
                        continue
                    sa_new = compute_norm_sascore(mol_new)
                    cand_dict = {
                        "smiles": c_smi,
                        "mass": mass_new,
                        "votes": 0.05,
                        "lp": -6.0,
                        "best_lp": -6.0,
                        "lps": [-6.0],
                        "is_repaired": True,
                        "from_foam": True,
                        "foam_gen": gen + 1,
                        "c2ms_formula": fs,
                        "mol_formula": fs,
                        "norm_sa": sa_new,
                        "parent_strength": 0.85 * best_parent_strength,
                        "unc_gate": st["unc_gate"],
                    }
                    gen_offspring_pools.setdefault(mk, {})[ik_new] = cand_dict
                    gen_mols_ref[(mk, ik_new)] = (fs, mol_new, sa_new, best_parent_strength)

        if not gen_offspring_pools:
            break

        # Batched GPU/CPU scoring of all generation offspring with DualLineGraphC2MSNet!
        total_evaluated += sum(len(p) for p in gen_offspring_pools.values())
        sub_specs = {mk: spec_by_mol[mk] for mk in gen_offspring_pools if mk in spec_by_mol}
        score_pools_with_c2ms(
            c2ms_net,
            gen_offspring_pools,
            sub_specs,
            device=device,
            batch_size=batch_size,
            graph_cache=graph_cache,
            neutral_by_mol=None,  # already exact on-mass <= 5 mDa!
        )

        if extra_scorer_fn is not None:
            for mk, o_pool in gen_offspring_pools.items():
                extra_scorer_fn(mk, o_pool)

        # Update each molecule's formula population & offspring buffer
        for mk, o_pool in gen_offspring_pools.items():
            st = mol_states[mk]
            for ik_new, cand_dict in o_pool.items():
                fs, mol_new, sa_new, _ = gen_mols_ref[(mk, ik_new)]
                st["all_offspring"][ik_new] = (cand_dict, mol_new, sa_new)
                st["form_pops"][fs].append((ik_new, cand_dict, mol_new, sa_new))

    # Select top `keep_top_offspring` Pareto/spectral offspring per molecule, compute MBR features, and merge into `pools`
    n_added_total = 0
    for mk, st in mol_states.items():
        off_map = st["all_offspring"]
        if not off_map:
            continue
        pool = pools[mk]
        # Rank discovered offspring by NSGA-II + C2MS spectral similarity
        ranked_off = sorted(
            off_map.items(),
            key=lambda kv: -(
                float(kv[1][0].get("c2ms_combo", 0.0))
                + 0.35 * float(kv[1][0].get("fp_comb_raw", 0.0))
                + 0.12 * float(kv[1][2])
            ),
        )[:keep_top_offspring]

        direct_fps_scafs = st["direct_fps_scafs"]
        w_sum_d = st["w_sum_d"]
        mbr_max_d = max(st["mbr_max_d"], 0.35)

        # Fallback baseline fp_comb_raw / frag_v2_sub from same-formula parents if extra_scorer_fn wasn't provided
        seed_fp_vals = [float(e.get("fp_comb_raw", 0.0)) for e in pool.values() if abs(float(e.get("mass", 0.0)) - st["nm"]) <= mass_tol_da and "fp_comb_raw" in e]
        seed_fr_vals = [float(e.get("frag_v2_sub", 0.0)) for e in pool.values() if abs(float(e.get("mass", 0.0)) - st["nm"]) <= mass_tol_da and "frag_v2_sub" in e]
        med_fp = float(np.median(seed_fp_vals)) if seed_fp_vals else 0.0
        med_fr = float(np.median(seed_fr_vals)) if seed_fr_vals else 0.0

        for ik_new, (cand, mol_new, sa_new) in ranked_off:
            if ik_new in pool:
                continue
            cand.setdefault("fp_comb_raw", med_fp)
            cand.setdefault("frag_v2_sub", med_fr)
            if direct_fps_scafs and w_sum_d > 0.0:
                fp_n = AllChem.GetMorganFingerprintAsBitVect(mol_new, 2, nBits=2048)
                try:
                    sc_n = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol_new), canonical=True)
                except Exception:
                    sc_n = ""
                t_acc = sum(wd * DataStructs.TanimotoSimilarity(fp_n, fp_d) for fp_d, _, wd in direct_fps_scafs) / w_sum_d
                s_acc = sum(wd for _, sc_d, wd in direct_fps_scafs if sc_n and sc_n == sc_d) / w_sum_d
                cand["mbr_tan_rel"] = min(1.0, t_acc / mbr_max_d)
                cand["mbr_scaf"] = s_acc
            else:
                cand["mbr_tan_rel"] = 0.5
                cand["mbr_scaf"] = 0.0
            # Map NormSAScore [0, 1] onto LM chemical-plausibility relative scale [-0.4, 0.0]
            cand.setdefault("lm_mean_rel", float(np.clip(-0.45 * (1.0 - sa_new), -1.5, 0.0)))
            cand.setdefault("lm_min_rel", float(np.clip(-0.30 * (1.0 - sa_new), -1.5, 0.0)))
            pool[ik_new] = cand
            n_added_total += 1

        # Recompute direct-reference isomer z-score, gap, and pool_rel across the augmented pool!
        direct_by_form: Dict[str, List[dict]] = defaultdict(list)
        all_by_form: Dict[str, List[dict]] = defaultdict(list)
        direct_entries: List[dict] = []
        for _, e in pool.items():
            fs = e.get("c2ms_formula", "")
            if fs:
                all_by_form[fs].append(e)
                if not e.get("is_repaired", False) and float(e.get("votes", 0.0)) > 0.0:
                    direct_by_form[fs].append(e)
                    direct_entries.append(e)
        pool_max_c = max((float(x.get("c2ms_combo", 0.0)) for x in direct_entries), default=0.0)
        for _, e in pool.items():
            if e.get("c2ms_formula", ""):
                e["c2ms_pool_rel"] = float(e.get("c2ms_combo", 0.0)) - pool_max_c
        for fs, grp_all in all_by_form.items():
            ref_grp = direct_by_form.get(fs) or grp_all
            ref_sc = np.array([float(x.get("c2ms_combo", 0.0)) for x in ref_grp], dtype=np.float64)
            ref_max = float(ref_sc.max()) if len(ref_sc) > 0 else 0.0
            ref_mu = float(ref_sc.mean()) if len(ref_sc) > 0 else 0.0
            ref_sd = max(float(ref_sc.std()), 0.020) if len(ref_sc) >= 2 else 0.025
            for x in grp_all:
                cx = float(x.get("c2ms_combo", 0.0))
                if not x.get("is_repaired", False) and len(ref_grp) == 1:
                    x["c2ms_iso_gap"] = 0.0
                    x["c2ms_iso_z"] = 0.0
                else:
                    x["c2ms_iso_gap"] = float(cx - ref_max)
                    x["c2ms_iso_z"] = float(np.clip((cx - ref_mu) / ref_sd, -2.5, 2.5))

    return {
        "n_molecules_optimized": len(mol_states),
        "n_offspring_evaluated": total_evaluated,
        "n_offspring_added": n_added_total,
    }


def _eval_frag_scores_single(
    smi: str,
    mw: float,
    specs: List[dict],
    clean_peaks_fn: Callable,
    compute_neutral_subfrag_fn: Callable,
    compute_frag_levels_v2_fn: Callable,
    get_adduct_carriers_fn: Callable,
    frag_h: float,
    frag_h_shifts: Sequence[int],
) -> Tuple[float, float, float]:
    """Computes exact v1 + v2 2-bond cleavage scores for a single candidate SMILES against a molecule's spectra."""
    tol_v1 = 0.012
    inv_2sig2_v1 = 1.0 / max(2.0 * ((0.55 * tol_v1) ** 2), 1e-8)
    tol_v2 = 0.005
    w1_v2, w2_v2 = 1.0, 0.6

    obs_v1 = []
    obs_v2_all = []
    obs_v2_sub = []
    for sp in specs:
        prec = float(sp["prec"])
        ion_mode = float(sp["ion_mode"])
        adduct_s = str(sp.get("adduct", "[M+H]+"))
        qm, qp = clean_peaks_fn(sp["mz"], sp["it"], max_peaks=80, rel_floor=0.005)
        frag_mask = (qm >= 30.0) & (qm < prec - 12.0)
        if int(frag_mask.sum()) >= 2:
            fq_m = qm[frag_mask]
            fq_w = np.sqrt(qp[frag_mask])
            fq_w = fq_w / max(float(fq_w.sum()), 1e-8)
            obs_v1.append((fq_m, fq_w, ion_mode, adduct_s, max(prec, 100.0)))
        raw_mz = np.asarray(sp["mz"], dtype=np.float64).ravel()
        raw_it = np.asarray(sp["it"], dtype=np.float64).ravel()
        ok = np.isfinite(raw_mz) & np.isfinite(raw_it) & (raw_it > 0.0)
        mz_v2, it_v2 = raw_mz[ok], raw_it[ok]
        if len(mz_v2) > 0:
            carriers = get_adduct_carriers_fn(adduct_s, ion_mode)
            shifts_v2 = np.array([car + dh * frag_h for car in carriers for dh in frag_h_shifts], dtype=np.float64)
            ns = len(shifts_v2)
            tot_all = float(it_v2.sum())
            if tot_all > 0.0:
                obs_v2_all.append((it_v2 / tot_all, (mz_v2[None, :] - shifts_v2[:, None]).ravel(), ns, len(mz_v2)))
            sub_mask = (mz_v2 >= 25.0) & (mz_v2 < prec - 3.5)
            if int(sub_mask.sum()) >= 1:
                mz_sub, it_sub = mz_v2[sub_mask], it_v2[sub_mask]
                tot_sub = float(it_sub.sum())
                if tot_sub > 0.0:
                    obs_v2_sub.append((it_sub / tot_sub, (mz_sub[None, :] - shifts_v2[:, None]).ravel(), ns, len(mz_sub)))

    s_v1 = 0.0
    sub_m = compute_neutral_subfrag_fn(smi)
    if len(sub_m) > 0 and obs_v1:
        spec_scores = []
        losses = mw - sub_m
        losses = losses[(losses >= 14.0) & (losses <= 0.65 * mw)]
        for fq_m, fq_w, ion_mode, adduct_s, prec_mz in obs_v1:
            if ion_mode > 0.5:
                shifts = [1.007276, -0.000549, -1.008374, 2.015101, 1.007276 - 18.010565]
                if "Na" in adduct_s:
                    shifts.append(22.989221)
            else:
                shifts = [-1.007276, 0.000549, -2.015101, -1.007276 - 18.010565]
            ion_frags = [sub_m + sh for sh in shifts]
            if len(losses) > 0:
                for dl in (-1.007825, 0.0, 1.007825):
                    ion_frags.append(prec_mz - (losses + dl))
            theo = np.unique(np.round(np.concatenate(ion_frags), 4))
            theo = theo[(theo >= 25.0) & (theo < prec_mz - 10.0)]
            if len(theo) == 0:
                continue
            idx = np.searchsorted(theo, fq_m)
            idx_r = np.clip(idx, 0, len(theo) - 1)
            idx_l = np.clip(idx - 1, 0, len(theo) - 1)
            dm_f = np.minimum(np.abs(fq_m - theo[idx_r]), np.abs(fq_m - theo[idx_l]))
            hit = np.where(dm_f <= tol_v1, np.exp(-dm_f * dm_f * inv_2sig2_v1), 0.0)
            explained = float(np.sum(fq_w * hit))
            expected_bg = min(0.30, len(theo) * (1.2 * tol_v1) / max(prec_mz, 150.0))
            spec_scores.append(explained - expected_bg)
        if spec_scores:
            s_v1 = float(np.mean(spec_scores))

    s_v2_all, s_v2_sub = 0.0, 0.0
    lv_info = compute_frag_levels_v2_fn(smi)
    if lv_info is not None:
        k0_arr, k1_arr, k2_arr, _ = lv_info
        if obs_v2_all:
            sc_all = []
            for iw, q, ns, npk in obs_v2_all:
                best = np.zeros(npk, dtype=np.float64)
                for arr, wt in zip((k0_arr, k1_arr, k2_arr), (1.0, w1_v2, w2_v2)):
                    if len(arr) == 0 or wt <= 0.0:
                        continue
                    a_idx = np.searchsorted(arr, q - tol_v2, "left")
                    b_idx = np.searchsorted(arr, q + tol_v2, "right")
                    hit = (b_idx > a_idx).reshape(ns, npk).any(axis=0)
                    best = np.where(hit & (wt > best), wt, best)
                sc_all.append(float(iw @ best))
            s_v2_all = float(np.mean(sc_all))
        if obs_v2_sub:
            sc_sub = []
            for iw, q, ns, npk in obs_v2_sub:
                best = np.zeros(npk, dtype=np.float64)
                for arr, wt in zip((k1_arr, k2_arr), (w1_v2, w2_v2)):
                    if len(arr) == 0 or wt <= 0.0:
                        continue
                    a_idx = np.searchsorted(arr, q - tol_v2, "left")
                    b_idx = np.searchsorted(arr, q + tol_v2, "right")
                    hit = (b_idx > a_idx).reshape(ns, npk).any(axis=0)
                    best = np.where(hit & (wt > best), wt, best)
                sc_sub.append(float(iw @ best))
            s_v2_sub = float(np.mean(sc_sub))
    return s_v1, s_v2_all, s_v2_sub


@torch.no_grad()
def run_posterior_gated_foam_pipeline(
    pools: Dict[Any, Dict[str, dict]],
    neutral_by_mol: Dict[Any, float],
    spec_by_mol: Dict[Any, List[dict]],
    gen_model: Any,
    fp_net: Any,
    lm_dec: Any,
    c2ms_net: Any,
    tokenizer: Any,
    scaler: Any,
    device: torch.device,
    *,
    c2ms_score_fn: Optional[Callable] = None,
    policy_weights: Sequence[float] = (0.32, 0.22, 0.13, 0.13, 0.20),
    n_generations: int = 2,
    gen1_c2ms_cap: int = 72,
    gen2_c2ms_cap: int = 36,
    tf_rescore_top_k: int = 12,
    min_tf_lp: float = -13.0,
    min_lm_rel: float = -0.60,
    min_norm_sa: float = 0.62,
    max_foam_k: int = 6,
    c2ms_batch_size: int = 128,
    seed: int = 42,
) -> Dict[str, int]:
    """Zero-mutation Bayesian Posterior-Gated 2-Generation FOAM Crossover & 10-Operator Isomer Optimization.

    - Strictly purely generative (`LIB_WEIGHT = 0.0`, zero external database lookups).
    - Never mutates `c2ms_iso_gap`, `c2ms_iso_z`, `frag_score`, `fp_score`, or `votes` of existing `pools` entries!
    - Pre-filters each generation's novel exact-formula offspring by fast `(0.75 * fp_comb_raw + 0.25 * norm_sa)`
      before `DualLineGraphC2MSNet` + 2-bond fragment scoring, then rescores top `tf_rescore_top_k` (`12`) per
      molecule with 5-policy teacher-forced posterior + `smiles_lm.pt` prior, admitting at most `max_foam_k` (`6`)
      posterior-gated (`tf_mean_lp >= -13.0`, `lm_mean_rel >= -0.60`, `norm_sa >= 0.62`) candidates per molecule.
    """
    import lm.s2s_train as _s2s
    if c2ms_score_fn is None:
        from lm.c2ms_linegraph import score_pools_with_c2ms as _default_c2ms_fn
        c2ms_score_fn = lambda sub_pools, g_cache: _default_c2ms_fn(
            c2ms_net, sub_pools, spec_by_mol, device=device, batch_size=c2ms_batch_size, graph_cache=g_cache
        )

    active_idx_np = fp_net.active_bit_idx.detach().cpu().numpy()
    prior_logits_np = fp_net.prior_logits.detach().cpu().numpy()
    pos_weights_np = fp_net.pos_weights.detach().cpu().numpy()
    log_pos_w_np = np.log(np.maximum(pos_weights_np, 1.0))

    # 1. Precompute per-molecule SubstructureFPNet calibrated vectors & spectrum tensors (batched GPU)
    mol_spec_tensors: Dict[Any, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    mol_fp_vecs: Dict[Any, Tuple[np.ndarray, np.ndarray, float, float]] = {}
    for mk, specs in spec_by_mol.items():
        if mk not in pools or not specs:
            continue
        spec_items, mzs_l, ints_l, raw_f_l = [], [], [], []
        for s_d in specs:
            rf = np.nan_to_num(np.array(s_d["feat"], dtype=np.float32, copy=True), nan=0.0, posinf=0.0, neginf=0.0)
            if not math.isfinite(float(rf[2])) or float(rf[2]) <= 0.0:
                rf[2] = 35.0
            f_sc = scaler.transform(rf)
            m_a, i_a = _s2s.clean_peaks(s_d["mz"], s_d["it"], max_peaks=128, rel_floor=0.001)
            if len(m_a) > 0:
                spec_items.append((f_sc, m_a, i_a))
                mzs_l.append(s_d["mz"])
                ints_l.append(s_d["it"])
                raw_f_l.append(rf)
        if not spec_items:
            continue
        B_s = len(spec_items)
        max_K = max(len(x[1]) for x in spec_items)
        feats_s = torch.zeros(B_s, 8, dtype=torch.float32, device=device)
        mzs_s = torch.zeros(B_s, max_K, dtype=torch.float32, device=device)
        ints_s = torch.zeros(B_s, max_K, dtype=torch.float32, device=device)
        lens_s = torch.zeros(B_s, dtype=torch.long, device=device)
        for idx_s, (f_s, m_s, i_s) in enumerate(spec_items):
            kl = len(m_s)
            feats_s[idx_s] = torch.from_numpy(np.asarray(f_s, dtype=np.float32)).to(device)
            mzs_s[idx_s, :kl] = torch.from_numpy(np.asarray(m_s, dtype=np.float32)).to(device)
            ints_s[idx_s, :kl] = torch.from_numpy(np.asarray(i_s, dtype=np.float32)).to(device)
            lens_s[idx_s] = kl
        mol_spec_tensors[mk] = (feats_s, mzs_s, ints_s, lens_s)

        fp_items = list(spec_items)
        has_mer = False
        if len(mzs_l) >= 2:
            m_mer, i_mer = _s2s.merge_molecule_peaks(mzs_l, ints_l, merge_tol_da=0.005, max_peaks=128)
            if len(m_mer) >= 4:
                mean_rf = np.mean(np.stack(raw_f_l, axis=0), axis=0)
                fp_items.append((scaler.transform(mean_rf), m_mer, i_mer))
                has_mer = True
        B_fp = len(fp_items)
        max_K_fp = max(len(x[1]) for x in fp_items)
        feats_fp = torch.zeros(B_fp, 8, dtype=torch.float32, device=device)
        mzs_fp = torch.zeros(B_fp, max_K_fp, dtype=torch.float32, device=device)
        ints_fp = torch.zeros(B_fp, max_K_fp, dtype=torch.float32, device=device)
        lens_fp = torch.zeros(B_fp, dtype=torch.long, device=device)
        for idx_s, (f_s, m_s, i_s) in enumerate(fp_items):
            kl = len(m_s)
            feats_fp[idx_s] = torch.from_numpy(np.asarray(f_s, dtype=np.float32)).to(device)
            mzs_fp[idx_s, :kl] = torch.from_numpy(np.asarray(m_s, dtype=np.float32)).to(device)
            ints_fp[idx_s, :kl] = torch.from_numpy(np.asarray(i_s, dtype=np.float32)).to(device)
            lens_fp[idx_s] = kl
        logits_all = fp_net(feats_fp, mzs_fp, ints_fp, lens_fp).float().cpu().numpy()
        z_mol = (
            0.60 * logits_all[:-1].mean(axis=0) + 0.40 * logits_all[-1]
            if (has_mer and len(logits_all) >= 2)
            else logits_all.mean(axis=0)
        )
        z_cal = z_mol - log_pos_w_np
        p_cal = 1.0 / (1.0 + np.exp(-np.clip(z_cal, -20.0, 20.0)))
        pmi_vec = np.clip(z_cal - prior_logits_np, -6.0, 6.0)
        mol_fp_vecs[mk] = (pmi_vec, p_cal, float(np.sum(p_cal * p_cal)), float(np.sum(p_cal)))

    def _fast_fp_score(mk: Any, c_smi: str) -> float:
        info = mol_fp_vecs.get(mk)
        if info is None:
            return 0.0
        pmi_vec, p_cal, p_norm2, p_sum1 = info
        packed = _s2s.compute_packed_fp_6311(c_smi)
        bits_c = np.unpackbits(packed)[:_s2s._FP6311_DIM][active_idx_np].astype(np.float32)
        n_on = float(bits_c.sum())
        if n_on <= 0.0:
            return 0.0
        dot_z = float(np.dot(bits_c, pmi_vec)) / math.sqrt(n_on + 4.0)
        dot_p = float(np.dot(bits_c, p_cal))
        cos_p = dot_p / math.sqrt(max(n_on * p_norm2, 1e-6))
        tan_p = dot_p / max(n_on + p_sum1 - dot_p, 1e-6)
        return 0.45 * cos_p + 0.35 * tan_p + 0.20 * math.tanh(0.5 * (dot_z / 0.35))

    # Warm up Numba JIT once
    _s2s.compute_fragment_levels_v2("CCOC(=O)c1ccccc1O")

    # 2. Generation 1 FOAM Crossover + 10-Operator Mutations
    all_offspring_by_mol: Dict[Any, Dict[str, dict]] = defaultdict(dict)
    gen1_pools: Dict[Any, Dict[str, dict]] = {}
    g_cache: Dict[str, Any] = {}
    n_gen1_raw = 0

    for mk, pool in pools.items():
        nm = neutral_by_mol.get(mk)
        specs = spec_by_mol.get(mk)
        if nm is None or not np.isfinite(nm) or nm <= 0 or not specs or not pool:
            continue
        nm_f = float(nm)
        direct_items = [e for e in pool.values() if not e.get("is_repaired", False) and float(e.get("votes", 0.0)) > 0.0]
        vmax_d = max(max((float(e["votes"]) for e in direct_items), default=1.0), 1e-6)
        tf_pmax_d = max(max((float(e.get("tf_prob_mean", 0.0)) for e in direct_items), default=1e-6), 1e-6)

        by_form: Dict[str, List[tuple]] = defaultdict(list)
        seen_iks = set(pool.keys())
        for ik, e in pool.items():
            if abs(float(e.get("mass", 0.0)) - nm_f) <= 0.0050:
                mol = Chem.MolFromSmiles(e["smiles"])
                if mol is None:
                    continue
                fs = str(e.get("c2ms_formula") or e.get("mol_formula") or rdMolDescriptors.CalcMolFormula(mol))
                ps = (
                    0.50 * (float(e.get("votes", 0.0)) / vmax_d) + 0.50 * (float(e.get("tf_prob_mean", 0.0)) / tf_pmax_d)
                    if not e.get("is_repaired", False)
                    else float(e.get("parent_strength", 0.3))
                )
                obj = float(e.get("c2ms_combo", 0.0)) + 0.35 * float(e.get("fp_comb_raw", 0.0)) + 0.20 * ps
                sa_n = compute_norm_sascore(mol)
                by_form[fs].append((obj, ps, float(e.get("votes", 0.0)), float(e.get("unc_gate", 0.75)), ik, mol, sa_n))

        if not by_form:
            continue
        scored_forms = sorted([(max(t[0] for t in grp), fs, grp) for fs, grp in by_form.items()], key=lambda t: -t[0])
        active_forms = [scored_forms[0]]
        if len(scored_forms) >= 2 and scored_forms[1][0] >= scored_forms[0][0] - 0.18:
            active_forms.append(scored_forms[1])

        rng1 = random.Random(seed)
        cand1_raw: List[dict] = []
        for _, fs, grp in active_forms:
            nsga_in = [(t, t[0], t[6]) for t in grp]
            mates = nsga2_select(nsga_in, k=min(16, len(grp)))
            mates.sort(key=lambda t: -t[0])
            parents = [(t[4], t[5], t[0]) for t in mates]
            best_ps = max(t[1] for t in mates)
            best_votes = max(t[2] for t in mates)
            best_ug = mates[0][3]

            xo_all = generate_foam_crossovers(parents, target_formula=fs, max_offspring=56, rng=rng1, seen_iks=seen_iks)
            for c_smi, ik_new, mw_new, mol_new in xo_all:
                if abs(mw_new - nm_f) > 0.0050:
                    continue
                sa_n = compute_norm_sascore(mol_new)
                fp_raw = _fast_fp_score(mk, c_smi)
                cand1_raw.append({
                    "ik": ik_new, "smiles": c_smi, "mass": mw_new, "formula": fs, "c2ms_formula": fs,
                    "norm_sa": sa_n, "parent_strength": 0.85 * best_ps, "p_votes": 0.25 * best_votes,
                    "unc_gate": best_ug, "fp_comb_raw": fp_raw, "gen": 1, "src": "foam_xo1",
                })

            for t_p in mates[:10]:
                _, ps_p, v_p, ug_p, _, mol_p, _ = t_p
                mc_all = generate_foam_mutations(mol_p, target_formula=fs, max_per_parent=18, rng=rng1, seen_iks=seen_iks)
                for c_smi, ik_new, mw_new, mol_new in mc_all:
                    if abs(mw_new - nm_f) > 0.0050:
                        continue
                    sa_n = compute_norm_sascore(mol_new)
                    fp_raw = _fast_fp_score(mk, c_smi)
                    cand1_raw.append({
                        "ik": ik_new, "smiles": c_smi, "mass": mw_new, "formula": fs, "c2ms_formula": fs,
                        "norm_sa": sa_n, "parent_strength": 0.80 * ps_p, "p_votes": 0.20 * v_p,
                        "unc_gate": ug_p, "fp_comb_raw": fp_raw, "gen": 1, "src": "foam_mut1",
                    })

        n_gen1_raw += len(cand1_raw)
        if not cand1_raw:
            continue
        if gen1_c2ms_cap > 0 and len(cand1_raw) > gen1_c2ms_cap:
            cand1_raw.sort(key=lambda o: -(0.75 * o["fp_comb_raw"] + 0.25 * o["norm_sa"]))
            cand1_raw = cand1_raw[:gen1_c2ms_cap]
        sub_p1: Dict[str, dict] = {}
        for o in cand1_raw:
            sv1, sv2a, sv2s = _eval_frag_scores_single(
                o["smiles"], o["mass"], specs,
                _s2s.clean_peaks, _s2s.compute_neutral_subfragment_masses,
                _s2s.compute_fragment_levels_v2, _s2s._get_adduct_carriers,
                _s2s._FRAG_H, _s2s._FRAG_H_SHIFTS,
            )
            o["frag_score_v1"] = sv1
            o["frag_v2_all"] = sv2a
            o["frag_v2_sub"] = sv2s
            sub_p1[o["ik"]] = o
        gen1_pools[mk] = sub_p1

    if gen1_pools:
        c2ms_score_fn(gen1_pools, g_cache)
        for mk, d1 in gen1_pools.items():
            all_offspring_by_mol[mk].update(d1)

    # 3. Generation 2 FOAM Crossover + Mutations guided by Gen 1 C2MS + FPNet + Frag + NormSA
    n_gen2_raw = 0
    if n_generations >= 2 and gen1_pools:
        gen2_pools: Dict[Any, Dict[str, dict]] = {}
        for mk, off1_map in gen1_pools.items():
            if not off1_map:
                continue
            pool = pools[mk]
            nm_f = float(neutral_by_mol[mk])
            specs = spec_by_mol[mk]
            direct_items = [e for e in pool.values() if not e.get("is_repaired", False) and float(e.get("votes", 0.0)) > 0.0]
            vmax_d = max(max((float(e["votes"]) for e in direct_items), default=1.0), 1e-6)
            tf_pmax_d = max(max((float(e.get("tf_prob_mean", 0.0)) for e in direct_items), default=1e-6), 1e-6)

            active_forms_set = set(o["formula"] for o in off1_map.values())
            form_pops: Dict[str, List[dict]] = defaultdict(list)
            for ik, e in pool.items():
                if abs(float(e.get("mass", 0.0)) - nm_f) <= 0.0050:
                    fs = str(e.get("c2ms_formula") or e.get("mol_formula") or "")
                    if fs in active_forms_set:
                        ps = (
                            0.50 * (float(e.get("votes", 0.0)) / vmax_d) + 0.50 * (float(e.get("tf_prob_mean", 0.0)) / tf_pmax_d)
                            if not e.get("is_repaired", False)
                            else float(e.get("parent_strength", 0.3))
                        )
                        mol_e = Chem.MolFromSmiles(e["smiles"])
                        sa_e = compute_norm_sascore(mol_e) if mol_e is not None else 0.65
                        obj = 0.50 * float(e.get("c2ms_combo", 0.0)) + 0.35 * float(e.get("fp_comb_raw", 0.0)) + 0.15 * float(e.get("frag_v2_sub", 0.0)) + 0.12 * ps
                        form_pops[fs].append({
                            "ik": ik, "smiles": e["smiles"], "obj": obj, "norm_sa": sa_e,
                            "ps": ps, "votes": float(e.get("votes", 0.1)), "unc_gate": float(e.get("unc_gate", 0.75)),
                            "is_gen1": False,
                        })
            for ik, o in off1_map.items():
                obj = 0.50 * float(o.get("c2ms_combo", 0.0)) + 0.35 * float(o.get("fp_comb_raw", 0.0)) + 0.15 * float(o.get("frag_v2_sub", 0.0)) + 0.10 * float(o["parent_strength"])
                form_pops[o["formula"]].append({
                    "ik": ik, "smiles": o["smiles"], "obj": obj, "norm_sa": o["norm_sa"],
                    "ps": o["parent_strength"], "votes": max(0.05, o["p_votes"]), "unc_gate": o["unc_gate"],
                    "is_gen1": True,
                })

            seen_all = set(pool.keys()) | set(off1_map.keys())
            rng2 = random.Random(1000 + seed)
            cand2_raw: List[dict] = []
            for fs, pop_items in form_pops.items():
                if len(pop_items) < 2:
                    continue
                nsga_in = [(it, it["obj"], it["norm_sa"]) for it in pop_items]
                mates = nsga2_select(nsga_in, k=min(14, len(pop_items)))
                mates.sort(key=lambda x: -x["obj"])
                parent_mols = []
                for it in mates:
                    mol_p = Chem.MolFromSmiles(it["smiles"])
                    if mol_p is not None:
                        parent_mols.append((it["ik"], mol_p, it["obj"], it))
                if len(parent_mols) < 2:
                    continue
                xo_in = [(ik_p, mol_p, obj_p) for ik_p, mol_p, obj_p, _ in parent_mols]
                best_ps = max(it["ps"] for _, _, _, it in parent_mols)
                best_v = max(it["votes"] for _, _, _, it in parent_mols)
                best_ug = parent_mols[0][3]["unc_gate"]

                xo2 = generate_foam_crossovers(xo_in, target_formula=fs, max_offspring=36, rng=rng2, seen_iks=seen_all)
                for c_smi, ik_new, mw_new, mol_new in xo2:
                    if abs(mw_new - nm_f) > 0.0050:
                        continue
                    sa_n = compute_norm_sascore(mol_new)
                    fp_raw = _fast_fp_score(mk, c_smi)
                    cand2_raw.append({
                        "ik": ik_new, "smiles": c_smi, "mass": mw_new, "formula": fs, "c2ms_formula": fs,
                        "norm_sa": sa_n, "parent_strength": 0.72 * best_ps, "p_votes": 0.18 * best_v,
                        "unc_gate": best_ug, "fp_comb_raw": fp_raw, "gen": 2, "src": "foam_xo2",
                    })

                gen1_mates = [(ik_p, mol_p, it_p) for ik_p, mol_p, _, it_p in parent_mols if it_p["is_gen1"]][:8]
                for _, mol_c, it_c in gen1_mates:
                    mc2 = generate_foam_mutations(mol_c, target_formula=fs, max_per_parent=10, rng=rng2, seen_iks=seen_all)
                    for c_smi, ik_new, mw_new, mol_new in mc2:
                        if abs(mw_new - nm_f) > 0.0050:
                            continue
                        sa_n = compute_norm_sascore(mol_new)
                        fp_raw = _fast_fp_score(mk, c_smi)
                        cand2_raw.append({
                            "ik": ik_new, "smiles": c_smi, "mass": mw_new, "formula": fs, "c2ms_formula": fs,
                            "norm_sa": sa_n, "parent_strength": 0.68 * it_c["ps"], "p_votes": 0.15 * it_c["votes"],
                            "unc_gate": it_c["unc_gate"], "fp_comb_raw": fp_raw, "gen": 2, "src": "foam_mut2",
                        })

            n_gen2_raw += len(cand2_raw)
            if not cand2_raw:
                continue
            if gen2_c2ms_cap > 0 and len(cand2_raw) > gen2_c2ms_cap:
                cand2_raw.sort(key=lambda o: -(0.75 * o["fp_comb_raw"] + 0.25 * o["norm_sa"]))
                cand2_raw = cand2_raw[:gen2_c2ms_cap]
            sub_p2: Dict[str, dict] = {}
            for o in cand2_raw:
                sv1, sv2a, sv2s = _eval_frag_scores_single(
                    o["smiles"], o["mass"], specs,
                    _s2s.clean_peaks, _s2s.compute_neutral_subfragment_masses,
                    _s2s.compute_fragment_levels_v2, _s2s._get_adduct_carriers,
                    _s2s._FRAG_H, _s2s._FRAG_H_SHIFTS,
                )
                o["frag_score_v1"] = sv1
                o["frag_v2_all"] = sv2a
                o["frag_v2_sub"] = sv2s
                sub_p2[o["ik"]] = o
            gen2_pools[mk] = sub_p2

        if gen2_pools:
            c2ms_score_fn(gen2_pools, g_cache)
            for mk, d2 in gen2_pools.items():
                all_offspring_by_mol[mk].update(d2)

    # 4. Top-`tf_rescore_top_k` 5-Policy TF + LM Prior + MBR + Zero-Mutation Posterior-Gated Insertion
    tw = tuple(float(w) for w in policy_weights)
    n_tf_scored = 0
    n_admitted = 0

    for mk, off_map in all_offspring_by_mol.items():
        if not off_map:
            continue
        pool = pools[mk]
        nm_f = float(neutral_by_mol[mk])

        # Capture exact ZERO-MUTATION reference statistics from `pool` BEFORE inserting any FOAM candidates!
        form_c2ms0: Dict[str, List[float]] = defaultdict(list)
        form_dir_cnt: Dict[str, int] = defaultdict(int)
        on_mass_direct = []
        for ik_e, e0 in pool.items():
            if float(e0.get("votes", 1.0)) <= 0.0:
                continue
            fs0 = str(e0.get("c2ms_formula") or e0.get("mol_formula") or "")
            if fs0 and "c2ms_combo" in e0:
                form_c2ms0[fs0].append(float(e0.get("c2ms_combo", 0.0)))
                if not e0.get("is_repaired", False):
                    form_dir_cnt[fs0] += 1
            if not e0.get("is_repaired", False) and abs(float(e0.get("mass", 0.0)) - nm_f) <= 0.0050:
                on_mass_direct.append((ik_e, e0))

        # Pre-filter by norm_sa >= min_norm_sa before spending TF GPU compute
        eligible = [
            (ik_n, nc) for ik_n, nc in off_map.items()
            if ik_n not in pool and float(nc.get("norm_sa", 0.0)) >= min_norm_sa
        ]
        if not eligible:
            continue
        eligible.sort(
            key=lambda kv: -(
                0.45 * float(kv[1].get("c2ms_combo", 0.0))
                + 0.30 * float(kv[1].get("fp_comb_raw", 0.0))
                + 0.15 * float(kv[1].get("frag_v2_sub", 0.0))
                + 0.08 * float(kv[1].get("norm_sa", 0.65))
            )
        )
        ranked_off = eligible[:tf_rescore_top_k]

        st_tensors = mol_spec_tensors.get(mk)
        if st_tensors is None:
            continue
        valid_new, dec_rows, tgt_rows, tok_lens = [], [], [], []
        for ik_n, nc in ranked_off:
            toks = tokenizer.tokenize(nc["smiles"])
            if not toks or len(toks) > 159:
                continue
            tids = [tokenizer.token_to_id.get(t, tokenizer.unk_idx) for t in toks]
            valid_new.append((ik_n, nc))
            dec_rows.append([tokenizer.bos_idx] + tids)
            tgt_rows.append(tids + [tokenizer.eos_idx])
            tok_lens.append(len(tids) + 1)
        if not valid_new:
            continue

        feats_s, mzs_s, ints_s, lens_s = st_tensors
        K_n = len(valid_new)
        n_tf_scored += K_n
        max_L = max(len(r) for r in dec_rows)
        dec_t = torch.full((K_n, max_L), tokenizer.pad_idx, dtype=torch.long, device=device)
        tgt_t = torch.full((K_n, max_L), tokenizer.pad_idx, dtype=torch.long, device=device)
        for k_i, (dr, tr) in enumerate(zip(dec_rows, tgt_rows)):
            dec_t[k_i, :len(dr)] = torch.tensor(dr, dtype=torch.long, device=device)
            tgt_t[k_i, :len(tr)] = torch.tensor(tr, dtype=torch.long, device=device)

        all_seq_lps = gen_model.score_candidates_all_policies(feats_s, mzs_s, ints_s, lens_s, dec_t, tgt_t)
        lm_logits = lm_dec(dec_t, mem=None)
        lm_log_p = torch.log_softmax(lm_logits.float(), dim=-1)
        lm_tok_lp = lm_log_p.gather(-1, tgt_t.unsqueeze(-1)).squeeze(-1).cpu().numpy()

        for _, nc in valid_new:
            nc["pol_tf_prob"] = {}
            nc["pol_tf_mean_lp"] = {}
            nc["pol_tf_max_lp"] = {}
        for p_i, seq_lp_p in enumerate(all_seq_lps):
            seq_lp_np = seq_lp_p.float().cpu().numpy()
            probs_np = np.exp(np.clip(seq_lp_np, -30.0, 0.0))
            mean_probs = probs_np.mean(axis=0)
            lme_lps = np.log(np.clip(mean_probs, 1e-13, 1.0))
            mean_lps = 0.70 * lme_lps + 0.30 * np.clip(seq_lp_np, -18.0, 0.0).mean(axis=0)
            max_lps = seq_lp_np.max(axis=0)
            for k_i, (_, nc) in enumerate(valid_new):
                nc["pol_tf_prob"][p_i] = float(mean_probs[k_i])
                nc["pol_tf_mean_lp"][p_i] = float(mean_lps[k_i])
                nc["pol_tf_max_lp"][p_i] = float(max_lps[k_i])

        gated_survivors = []
        for k_i, (ik_n, nc) in enumerate(valid_new):
            ptf, ptf_m, ptf_x = nc["pol_tf_prob"], nc["pol_tf_mean_lp"], nc["pol_tf_max_lp"]
            tw_sum = max(sum(tw[p] for p in range(min(len(tw), len(all_seq_lps))) if p in ptf), 1e-8)
            tf_p = sum(tw[p] * ptf[p] for p in range(min(len(tw), len(all_seq_lps))) if p in ptf) / tw_sum
            tf_mlp = sum(tw[p] * ptf_m[p] for p in range(min(len(tw), len(all_seq_lps))) if p in ptf_m) / tw_sum
            tf_xlp = sum(tw[p] * ptf_x[p] for p in range(min(len(tw), len(all_seq_lps))) if p in ptf_x) / tw_sum
            L_k = tok_lens[k_i]
            vlp = lm_tok_lp[k_i, :L_k]
            lm_rm = float(vlp.mean()) if L_k > 0 else -2.0
            lm_rn = max(float(vlp.min()), -8.0) / 8.0 if L_k > 0 else -1.0
            lm_mean_rel = float(np.clip(lm_rm + 0.35, -3.0, 0.0))
            lm_min_rel = float(np.clip(lm_rn + 0.15, -3.0, 0.0))

            # Bayesian Posterior Gate: eliminate out-of-distribution C2MS oracle-exploitation decoys!
            if tf_mlp < min_tf_lp or lm_mean_rel < min_lm_rel or float(nc["norm_sa"]) < min_norm_sa:
                continue

            nc["tf_prob_mean"] = float(tf_p)
            nc["tf_geom_prob"] = float(math.exp(max(min(tf_mlp, 0.0), -30.0)))
            nc["tf_mean_lp"] = float(tf_mlp)
            nc["tf_max_lp"] = float(tf_xlp)
            nc["best_lp"] = float(tf_xlp)
            nc["lm_mean_rel"] = lm_mean_rel
            nc["lm_min_rel"] = lm_min_rel

            post_q = (
                0.45 * float(nc.get("c2ms_combo", 0.0))
                + 0.30 * float(nc.get("fp_comb_raw", 0.0))
                + 0.15 * float(nc.get("frag_v2_sub", 0.0))
                + 0.12 * ((max(tf_mlp, -16.0) + 16.0) / 16.0)
                + 0.12 * max(lm_mean_rel + 0.5, 0.0)
            )
            gated_survivors.append((post_q, ik_n, nc))

        if not gated_survivors:
            continue
        gated_survivors.sort(key=lambda t: -t[0])
        gated_survivors = gated_survivors[:max_foam_k]

        # Compute direct-reference frag/fp/MBR/C2MS features WITHOUT mutating any existing pool entry!
        vmax_d = max(max((float(e_d["votes"]) for e_d in pool.values() if not e_d.get("is_repaired", False)), default=1.0), 1e-6)
        tf_pmax_d = max(max((float(e_d.get("tf_prob_mean", 0.0)) for e_d in pool.values() if not e_d.get("is_repaired", False)), default=1e-6), 1e-6)
        direct_form_frag: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
        direct_form_fp: Dict[str, List[float]] = defaultdict(list)
        direct_fp_combs = [float(e_d.get("fp_comb_raw", 0.0)) for _, e_d in on_mass_direct]
        direct_fps_scafs = []
        w_sum_d = 0.0
        for _, e_d in on_mass_direct:
            fs_d = str(e_d.get("c2ms_formula") or e_d.get("mol_formula") or "")
            direct_form_frag[fs_d].append((float(e_d.get("frag_v2_all", 0.0)), float(e_d.get("frag_v2_sub", 0.0))))
            direct_form_fp[fs_d].append(float(e_d.get("fp_comb_raw", 0.0)))
            mol_d = Chem.MolFromSmiles(e_d["smiles"])
            if mol_d is not None:
                fp_d = AllChem.GetMorganFingerprintAsBitVect(mol_d, 2, nBits=2048)
                try:
                    sc_d = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol_d), canonical=True)
                except Exception:
                    sc_d = ""
                wd = max(1e-4, 0.50 * (float(e_d["votes"]) / vmax_d) + 0.50 * (float(e_d.get("tf_prob_mean", 0.0)) / tf_pmax_d))
                direct_fps_scafs.append((fp_d, sc_d, wd))
                w_sum_d += wd
        mbr_tan_max_d = max((float(e_d.get("mbr_tan_rel", 1.0)) for _, e_d in on_mass_direct), default=1.0)

        for _, ik_n, nc in gated_survivors:
            fs = nc["formula"]
            ug = float(nc["unc_gate"])
            ref_fr = direct_form_frag.get(fs, [])
            if ref_fr:
                all_a = [x[0] for x in ref_fr] + [nc["frag_v2_all"]]
                all_s = [x[1] for x in ref_fr] + [nc["frag_v2_sub"]]
                sub_gap = nc["frag_v2_sub"] - max(all_s)
                iso_z = float(np.clip((nc["frag_v2_all"] - float(np.mean(all_a))) / max(float(np.std(all_a)), 0.03), -2.5, 2.5))
            else:
                sub_gap, iso_z = 0.0, 0.0

            ref_fp = direct_form_fp.get(fs, []) or direct_fp_combs
            if ref_fp:
                all_fc = list(ref_fp) + [nc["fp_comb_raw"]]
                fp_gap = nc["fp_comb_raw"] - max(all_fc)
                fp_z = float(np.clip((nc["fp_comb_raw"] - float(np.mean(all_fc))) / max(float(np.std(all_fc)), 0.015), -2.5, 2.5))
            else:
                fp_gap, fp_z = 0.0, 0.0

            ref_c2 = form_c2ms0.get(fs, [])
            cx = float(nc.get("c2ms_combo", 0.0))
            if ref_c2:
                rmax = max(ref_c2)
                rmu = float(np.mean(ref_c2))
                rsd = max(float(np.std(ref_c2)), 0.025 if form_dir_cnt[fs] >= 2 else 0.050)
                c2_gap = cx - rmax
                c2_z = float(np.clip((cx - rmu) / rsd, -2.5, 1.5 if form_dir_cnt[fs] <= 1 else 2.5))
            else:
                c2_gap, c2_z = 0.0, 0.0

            mol_n = Chem.MolFromSmiles(nc["smiles"])
            if mol_n is not None and direct_fps_scafs and w_sum_d > 0.0:
                fp_n = AllChem.GetMorganFingerprintAsBitVect(mol_n, 2, nBits=2048)
                try:
                    sc_n = Chem.MolToSmiles(MurckoScaffold.GetScaffoldForMol(mol_n), canonical=True)
                except Exception:
                    sc_n = ""
                t_acc = sum(wd * DataStructs.TanimotoSimilarity(fp_n, fp_d) for fp_d, _, wd in direct_fps_scafs) / w_sum_d
                s_acc = sum(wd for _, sc_d, wd in direct_fps_scafs if sc_n and sc_n == sc_d) / w_sum_d
                mbr_t = min(1.0, t_acc / max(mbr_tan_max_d, 0.35))
                mbr_s = s_acc
            else:
                mbr_t, mbr_s = 0.5, 0.0

            votes_n = max(0.05, float(nc["p_votes"]))
            blp_n = float(nc["best_lp"])
            pool[ik_n] = {
                "smiles": nc["smiles"],
                "mass": float(nc["mass"]),
                "votes": votes_n,
                "lp": blp_n * votes_n,
                "best_lp": blp_n,
                "max_lp": blp_n,
                "lps": [blp_n],
                "pol_agree_score": 0.0,
                "unc_gate": ug,
                "is_repaired": True,
                "from_foam": True,
                "foam_gen": int(nc["gen"]),
                "source_type": nc["src"],
                "mol_formula": fs,
                "c2ms_formula": fs,
                "norm_sa": float(nc["norm_sa"]),
                "parent_strength": float(nc["parent_strength"]),
                "repair_support_votes": 0.0,
                "regio_support_votes": 0.0,
                "frag_score_v1": float(nc["frag_score_v1"]),
                "frag_v2_all": float(nc["frag_v2_all"]),
                "frag_v2_sub": float(nc["frag_v2_sub"]),
                "frag_v2_sub_gap": sub_gap,
                "frag_v2_iso_z": iso_z,
                "frag_score": 0.22 * float(nc["frag_score_v1"]) + ug * (0.28 * sub_gap + 0.28 * iso_z),
                "fp_comb_raw": float(nc["fp_comb_raw"]),
                "fp_iso_gap": fp_gap,
                "fp_iso_z": fp_z,
                "fp_score": ug * (0.50 * fp_gap + 0.50 * fp_z),
                "c2ms_cos": float(nc.get("c2ms_cos", 0.0)),
                "c2ms_ent": float(nc.get("c2ms_ent", 0.0)),
                "c2ms_combo": cx,
                "c2ms_iso_gap": c2_gap,
                "c2ms_iso_z": c2_z,
                "tf_prob_mean": float(nc["tf_prob_mean"]),
                "tf_geom_prob": float(nc["tf_geom_prob"]),
                "tf_mean_lp": float(nc["tf_mean_lp"]),
                "tf_max_lp": float(nc["tf_max_lp"]),
                "mbr_tan_rel": mbr_t,
                "mbr_scaf": mbr_s,
                "lm_mean_rel": float(nc["lm_mean_rel"]),
                "lm_min_rel": float(nc["lm_min_rel"]),
            }
            n_admitted += 1

    return {
        "n_gen1_raw": n_gen1_raw,
        "n_gen2_raw": n_gen2_raw,
        "n_tf_scored": n_tf_scored,
        "n_admitted": n_admitted,
    }


def run_self_test() -> None:
    print("[FOAM SelfTest] testing exact-subformula crossover, 7 mutation operators, and NSGA-II ...")
    # Two constitutional isomers of C15H12O3 where crossover recombines left & right halves into target!
    p1 = Chem.MolFromSmiles("COc1ccc(C(=O)c2ccccc2)cc1O")   # 4-methoxy-3-hydroxybenzophenone (C14H12O3)
    p2 = Chem.MolFromSmiles("COc1ccccc1C(=O)c1ccc(O)cc1")   # 2-methoxy-4'-hydroxybenzophenone (C14H12O3)
    tf = rdMolDescriptors.CalcMolFormula(p1)
    assert tf == rdMolDescriptors.CalcMolFormula(p2) == "C14H12O3"

    xo = generate_foam_crossovers([("P1", p1, 1.0), ("P2", p2, 0.9)], target_formula=tf, max_offspring=40)
    print(f"[FOAM SelfTest] generated {len(xo)} exact-formula crossover children for {tf}")
    assert len(xo) >= 2, "Expected crossover children!"
    for smi, ik, m_wt, mol in xo:
        assert rdMolDescriptors.CalcMolFormula(mol) == tf, f"Formula mismatch: {smi}"

    # Verify target hybrid "COc1ccccc1C(=O)c1ccc(O)c(O)c1" wouldn't match formula,
    # whereas "COc1ccc(C(=O)c2ccc(O)cc2)cc1" + "COc1ccccc1C(=O)c1ccccc1" wouldn't match;
    # Here C7H7O2 + C7H5O <-> C8H7O2 + C6H5: check COc1ccc(O)cc1-C(=O)-...
    p3 = Chem.MolFromSmiles("Cc1ccc(CC(=O)Nc2cccc(Cl)c2)cc1")
    p4 = Chem.MolFromSmiles("Cc1cccc(CC(=O)Nc2ccc(Cl)cc2)c1")
    tf34 = rdMolDescriptors.CalcMolFormula(p3)
    xo34 = generate_foam_crossovers([("P3", p3, 1.0), ("P4", p4, 1.0)], target_formula=tf34, max_offspring=40)
    target_hybrid_ik = foam_metric_key("Cc1ccc(CC(=O)Nc2ccc(Cl)cc2)cc1")[1]
    assert any(x[1] == target_hybrid_ik for x in xo34), "Failed to recover exact para+para hybrid via crossover!"
    print("[FOAM SelfTest] verified exact recovery of para+para hybrid from para+meta & meta+para parents!")

    muts = generate_foam_mutations(p3, target_formula=tf34, max_per_parent=20)
    print(f"[FOAM SelfTest] generated {len(muts)} exact-formula 7-operator mutants for {tf34}")
    assert len(muts) >= 5
    for smi, ik, m_wt, mol in muts:
        assert rdMolDescriptors.CalcMolFormula(mol) == tf34

    sel = nsga2_select([("A", 0.80, 0.70), ("B", 0.75, 0.92), ("C", 0.60, 0.60), ("D", 0.78, 0.82)], k=2)
    assert "A" in sel and ("B" in sel or "D" in sel) and "C" not in sel
    print("[FOAM SelfTest] PASSED 100%!")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self_test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
    else:
        ap.print_help()

