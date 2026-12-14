"""Route-2 100% MIT Biosynthetic Analog Channel & VT x Analog Agreement Engine.

Original MIT-licensed implementation inspired by mass-shifted spectral analog discovery
and `VT x Analog Agreement` (josepedrosolano / casmi26-v66ag, dennis6886, kozykappa, banany338).

100% Option-A Competition-Rule Spotless:
  - Spectral library built EXCLUSIVELY from competition `train.parquet` (excluding `enveda-180`).
  - ZERO external databases, ZERO banned datasets, ZERO `vt_lp_e1`.
  - Generates 1-step, 2-step, and positional-isomer natural-product biotransformations
    (hydroxylation, O/N/C-methylation, methoxylation, O/C-glycosylation, acylation,
    prenylation, sulfation, hydrogenation, hydration, carbonyl redox, chain homologation).
  - Ranks analog candidates with a 100% MIT LightGBM LambdaRank model combining:
      * Multi-neighbor modified-cosine spectral evidence
      * MetFrag-lite bond-cleavage fragmentation scores (`frag_rescore`)
      * FPNet A+B & fold-0 fingerprint agreement
      * Optional OUR MIT `scorer_x1_optA_v2` neural spectrum-structure score
  - Re-scores `vt0` virtual-tier candidates corroborated by the analog channel (`VT x Analog
    Agreement`, strictly excluding direct library hits >= 0.80) and re-applies `vt_core.merge`.
"""
from __future__ import annotations

import collections
import itertools
import json
import math
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numba
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, MACCSkeys, rdFingerprintGenerator
from rdkit.Chem.inchi import MolToInchiKey

RDLogger.DisableLog("rdApp.*")

# =============================================================================
# 1. Natural-Product Biotransformation Graph Engine (1-Step, 2-Step, Shifts)
# =============================================================================
ADDUCT_DELTA: Dict[str, float] = {
    "[M+H]+": 1.007276,
    "[M+NH4]+": 18.033823,
    "[M-H2O+H]+": -17.003289,
    "[M-2H2O+H]+": -35.013854,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M-H]-": -1.007276,
    "[M-H2O-H]-": -19.017840,
    "[M+CH2O2-H]-": 44.998201,
    "[M+HCOO]-": 44.998201,
    "[M+Cl]-": 34.969402,
}

_H_MASS = 1.007825032
MAX_PRODS_PER_STEP = 400

_HEX = "C1OC(CO)C(O)C(O)C1O"
_PEN = "C1OCC(O)C(O)C1O"
_DHEX = "C1OC(C)C(O)C(O)C1O"
_GLCA = "C1OC(C(=O)O)C(O)C(O)C1O"

ADD_SPECS: List[Tuple[str, str, str]] = [
    ("+OH", "O", "[#6;!H0;!$([#6]=O);!$([#6]O)]"),
    ("+Me(O)", "C", "[OX2H1]"),
    ("+Me(N)", "C", "[NX3;!H0]"),
    ("+Me(c)", "C", "[c;H1]"),
    ("+OMe", "OC", "[c;H1]"),
    ("+Me(C)", "C", "[CX4;!H0]"),
    ("+Hex", _HEX, "[OX2H1]"),
    ("+Pen", _PEN, "[OX2H1]"),
    ("+dHex", _DHEX, "[OX2H1]"),
    ("+GlcA", _GLCA, "[OX2H1]"),
    ("+C-Hex", _HEX, "[c;H1]"),
    ("+Ac", "C(C)=O", "[OX2H1]"),
    ("+Mal", "C(=O)CC(=O)O", "[OX2H1]"),
    ("+Coum", "C(=O)C=Cc1ccc(O)cc1", "[OX2H1]"),
    ("+Caff", "C(=O)C=Cc1ccc(O)c(O)c1", "[OX2H1]"),
    ("+Fer", "C(=O)C=Cc1ccc(O)c(OC)c1", "[OX2H1]"),
    ("+Gall", "C(=O)c1cc(O)c(O)c(O)c1", "[OX2H1]"),
    ("+Prenyl", "CC=C(C)C", "[c;H1]"),
    ("+O-Prenyl", "CC=C(C)C", "[OX2H1]"),
    ("+SO3", "S(=O)(=O)O", "[OX2H1]"),
]

REM_SPECS: List[Tuple[str, str]] = [
    ("-OH", "[#6][OX2H1]"),
    ("-Me(O)", "[OX2][CH3]"),
    ("-Me(N)", "[NX3][CH3]"),
    ("-Me(c)", "c[CH3]"),
    ("-OMe", "[#6][OX2][CH3]"),
    ("-Me(C)", "[CX4][CH3]"),
    ("-Hex", "[OX2,c]-[CH1;R1]1O[CH1;R1]([CH2][OH])[CH1;R1]([OH])[CH1;R1]([OH])[CH1;R1]1[OH]"),
    ("-Pen", "[OX2]-[CH1;R1]1O[CH2;R1][CH1;R1]([OH])[CH1;R1]([OH])[CH1;R1]1[OH]"),
    ("-dHex", "[OX2]-[CH1;R1]1O[CH1;R1]([CH3])[CH1;R1]([OH])[CH1;R1]([OH])[CH1;R1]1[OH]"),
    ("-GlcA", "[OX2]-[CH1;R1]1O[CH1;R1](C(=O)[OH])[CH1;R1]([OH])[CH1;R1]([OH])[CH1;R1]1[OH]"),
    ("-Ac", "[OX2][CX3](=O)[CH3]"),
    ("-Mal", "[OX2][CX3](=O)[CH2][CX3](=O)[OH]"),
    ("-Coum", "[OX2][CX3](=O)C=Cc1ccc([OH])cc1"),
    ("-Caff", "[OX2][CX3](=O)C=Cc1ccc([OH])c([OH])c1"),
    ("-Fer", "[OX2][CX3](=O)C=Cc1ccc([OH])c(O[CH3])c1"),
    ("-Gall", "[OX2][CX3](=O)c1cc([OH])c([OH])c([OH])c1"),
    ("-Prenyl", "[c,O][CH2][CH]=C([CH3])[CH3]"),
    ("-SO3", "[OX2]S(=O)(=O)[OH]"),
]

_ADD_MAP = {n: (Chem.MolFromSmiles(f), Chem.MolFromSmarts(s)) for n, f, s in ADD_SPECS}
_REM_MAP = {n: Chem.MolFromSmarts(s) for n, s in REM_SPECS}
_BOND_OPS = {"+H2", "-H2", "+H2O", "-H2O"}
_SPEC_OPS = {"+H2(CO)", "-H2(CO)", "+CH2(ch)", "-CH2(ch)"}
_SHIFT_GROUPS = {
    "OH", "Me(O)", "Me(c)", "Me(C)", "OMe", "Hex", "Pen", "dHex", "GlcA",
    "Ac", "Mal", "Coum", "Caff", "Fer", "Gall", "Prenyl", "SO3",
}

EDIT_MASS: Dict[str, float] = {
    n: Descriptors.ExactMolWt(Chem.MolFromSmiles(f)) - 2.0 * _H_MASS for n, f, _ in ADD_SPECS
}
for _rn, _ in REM_SPECS:
    EDIT_MASS[_rn] = -EDIT_MASS["+" + _rn[1:]]
EDIT_MASS.update({
    "+H2": 2.015650064,
    "-H2": -2.015650064,
    "+H2O": 18.010564684,
    "-H2O": -18.010564684,
    "+H2(CO)": 2.015650064,
    "-H2(CO)": -2.015650064,
    "+CH2(ch)": 14.015650064,
    "-CH2(ch)": -14.015650064,
})
ALL_EDIT_NAMES: List[str] = list(EDIT_MASS.keys())

PATH_CATEGORIES: List[str] = [
    "+Ac", "+C-Hex", "+Caff", "+Coum", "+Fer", "+Gall", "+GlcA", "+H2", "+H2O", "+Hex",
    "+Mal", "+Me", "+O-Prenyl", "+OH", "+OMe", "+Pen", "+Prenyl", "+SO3", "+dHex",
    "-Ac", "-Caff", "-Coum", "-Fer", "-Gall", "-GlcA", "-H2", "-H2O", "-Hex",
    "-Mal", "-Me", "-OH", "-OMe", "-Pen", "-Prenyl", "-SO3", "-dHex", "+CH2", "-CH2",
]


def _sanitize_smiles(rw: Chem.RWMol) -> Optional[str]:
    try:
        m = rw.GetMol()
        Chem.SanitizeMol(m)
        s = Chem.MolToSmiles(m)
        return s if ("." not in s and s) else None
    except Exception:
        return None


def apply_single_edit(smi: str, op_name: str) -> set:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return set()
    out = set()
    if op_name in _ADD_MAP:
        frag, pat = _ADD_MAP[op_name]
        n_at = mol.GetNumAtoms()
        for (a_idx,) in mol.GetSubstructMatches(pat, uniquify=True, maxMatches=200):
            rw = Chem.RWMol(Chem.CombineMols(mol, frag))
            anc = rw.GetAtomWithIdx(a_idx)
            anc.SetNoImplicit(False)
            if anc.GetNumExplicitHs() > 0:
                anc.SetNumExplicitHs(anc.GetNumExplicitHs() - 1)
            rw.AddBond(a_idx, n_at, Chem.BondType.SINGLE)
            s = _sanitize_smiles(rw)
            if s:
                out.add(s)
    elif op_name in _REM_MAP:
        for match in mol.GetSubstructMatches(_REM_MAP[op_name], uniquify=True, maxMatches=200):
            rw = Chem.RWMol(mol)
            anc = rw.GetAtomWithIdx(match[0])
            if anc.GetIsAromatic() and anc.GetSymbol() == "N":
                anc.SetNumExplicitHs(anc.GetNumExplicitHs() + 1)
            for idx in sorted(match[1:], reverse=True):
                rw.RemoveAtom(idx)
            s = _sanitize_smiles(rw)
            if s:
                out.add(s)
    elif op_name in _BOND_OPS:
        for b in mol.GetBonds():
            a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
            if b.GetIsAromatic() or a1.GetSymbol() != "C" or a2.GetSymbol() != "C":
                continue
            bt = b.GetBondType()
            rw = None
            if op_name == "+H2" and bt == Chem.BondType.DOUBLE:
                rw = Chem.RWMol(mol)
                rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.SINGLE)
            elif op_name == "-H2" and bt == Chem.BondType.SINGLE and a1.GetTotalNumHs() and a2.GetTotalNumHs():
                rw = Chem.RWMol(mol)
                rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
            elif op_name == "+H2O" and bt == Chem.BondType.DOUBLE:
                rw = Chem.RWMol(mol)
                rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                o = rw.AddAtom(Chem.Atom(8))
                rw.AddBond(a1.GetIdx(), o, Chem.BondType.SINGLE)
            elif op_name == "-H2O" and bt == Chem.BondType.SINGLE and a2.GetTotalNumHs():
                ohs = [n for n in a1.GetNeighbors() if n.GetSymbol() == "O" and n.GetTotalNumHs() == 1]
                if ohs:
                    rw = Chem.RWMol(mol)
                    rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
                    rw.RemoveAtom(ohs[0].GetIdx())
            if rw is not None:
                for at in rw.GetAtoms():
                    at.SetNoImplicit(False)
                    if not at.GetIsAromatic():
                        at.SetNumExplicitHs(0)
                s = _sanitize_smiles(rw)
                if s:
                    out.add(s)
    elif op_name in _SPEC_OPS:
        if op_name in ("+H2(CO)", "-H2(CO)"):
            for b in mol.GetBonds():
                a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
                if a1.GetSymbol() == "O":
                    a1, a2 = a2, a1
                if a1.GetSymbol() != "C" or a2.GetSymbol() != "O" or b.GetIsAromatic():
                    continue
                rw = None
                if (
                    op_name == "+H2(CO)"
                    and b.GetBondType() == Chem.BondType.DOUBLE
                    and a2.GetDegree() == 1
                    and not any(n.GetSymbol() in "ON" and n.GetIdx() != a2.GetIdx() for n in a1.GetNeighbors())
                ):
                    rw = Chem.RWMol(mol)
                    rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                elif (
                    op_name == "-H2(CO)"
                    and b.GetBondType() == Chem.BondType.SINGLE
                    and a2.GetTotalNumHs() == 1
                    and a2.GetDegree() == 1
                    and a1.GetTotalNumHs() >= 1
                    and not a1.GetIsAromatic()
                ):
                    rw = Chem.RWMol(mol)
                    rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
                if rw is not None:
                    for at in (rw.GetAtomWithIdx(a1.GetIdx()), rw.GetAtomWithIdx(a2.GetIdx())):
                        at.SetNoImplicit(False)
                        at.SetNumExplicitHs(0)
                    s = _sanitize_smiles(rw)
                    if s:
                        out.add(s)
        elif op_name == "+CH2(ch)":
            for b in mol.GetBonds():
                a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
                if (
                    b.GetBondType() != Chem.BondType.SINGLE
                    or b.IsInRing()
                    or a1.GetSymbol() != "C"
                    or a2.GetSymbol() != "C"
                    or a1.GetIsAromatic()
                    or a2.GetIsAromatic()
                ):
                    continue
                rw = Chem.RWMol(mol)
                rw.RemoveBond(a1.GetIdx(), a2.GetIdx())
                c = rw.AddAtom(Chem.Atom(6))
                rw.AddBond(a1.GetIdx(), c, Chem.BondType.SINGLE)
                rw.AddBond(c, a2.GetIdx(), Chem.BondType.SINGLE)
                s = _sanitize_smiles(rw)
                if s:
                    out.add(s)
        elif op_name == "-CH2(ch)":
            for at in mol.GetAtoms():
                if at.GetSymbol() != "C" or at.IsInRing() or at.GetDegree() != 2 or at.GetTotalNumHs() != 2:
                    continue
                nbs = [n.GetIdx() for n in at.GetNeighbors()]
                if any(mol.GetAtomWithIdx(n).GetSymbol() != "C" for n in nbs):
                    continue
                rw = Chem.RWMol(mol)
                rw.AddBond(nbs[0], nbs[1], Chem.BondType.SINGLE)
                rw.RemoveAtom(at.GetIdx())
                s = _sanitize_smiles(rw)
                if s:
                    out.add(s)
    if len(out) > MAX_PRODS_PER_STEP:
        out = set(sorted(out)[:MAX_PRODS_PER_STEP])
    return out


def match_edit_paths(delta: float, tol: float = 0.006, max_steps: int = 2) -> List[Tuple[str, ...]]:
    paths = []
    for k in range(1, max_steps + 1):
        for combo in itertools.combinations_with_replacement(ALL_EDIT_NAMES, k):
            if abs(sum(EDIT_MASS[c] for c in combo) - delta) <= tol:
                bases = {c[1:] for c in combo}
                inv = [b for b in bases if ("+" + b in combo and "-" + b in combo)]
                if inv and not (k == 2 and inv[0] in _SHIFT_GROUPS):
                    continue
                paths.append(combo)
    return paths


def generate_path_products(smi: str, path: Tuple[str, ...]) -> set:
    cur = {smi}
    for op in path:
        nxt = set()
        for s in cur:
            nxt |= apply_single_edit(s, op)
        cur = nxt
        if not cur:
            break
    return cur


def all_edit_deltas(max_steps: int = 2) -> List[float]:
    vals = []
    for k in range(1, max_steps + 1):
        for combo in itertools.combinations_with_replacement(ALL_EDIT_NAMES, k):
            vals.append(sum(EDIT_MASS[c] for c in combo))
    return sorted(set(round(v, 5) for v in vals))


ALL_DELTAS: List[float] = all_edit_deltas(max_steps=2)


# =============================================================================
# 2. Fast Numba-JIT Modified Cosine Spectral Index (Competition train.parquet)
# =============================================================================
TOPK_PEAKS = 30
FRAG_TOL = 0.02
PREC_TOL = 0.012
MIN_MODCOS = 0.50
MIN_PEAKS = 4
TOP_NEIGHBORS = 8
MAX_QSPECS = 6


def prep_peaks(mzs, its, prec: float) -> Tuple[np.ndarray, np.ndarray]:
    mz = np.asarray(mzs, dtype=np.float64)
    it = np.asarray(its, dtype=np.float64)
    keep = (mz < prec - 0.5) & (mz > 0.0) & (it > 0.0) & np.isfinite(mz) & np.isfinite(it)
    mz, it = mz[keep], it[keep]
    if len(mz) > TOPK_PEAKS:
        ix = np.argpartition(-it, TOPK_PEAKS)[:TOPK_PEAKS]
        mz, it = mz[ix], it[ix]
    o = np.argsort(mz)
    mz = mz[o]
    w = np.sqrt(it[o])
    n = np.linalg.norm(w)
    if n > 0:
        w = w / n
    return mz.astype(np.float32), w.astype(np.float32)


@numba.njit(cache=True)
def greedy_modcos(mz1, w1, mz2, w2, shift, tol):
    n1, n2 = len(mz1), len(mz2)
    sc = np.empty(n1 * n2, np.float64)
    ii = np.empty(n1 * n2, np.int64)
    jj = np.empty(n1 * n2, np.int64)
    k = 0
    for i in range(n1):
        for j in range(n2):
            d = mz1[i] - mz2[j]
            if abs(d) <= tol or abs(d - shift) <= tol:
                sc[k] = w1[i] * w2[j]
                ii[k] = i
                jj[k] = j
                k += 1
    if k == 0:
        return 0.0, 0
    order = np.argsort(-sc[:k])
    u1 = np.zeros(n1, np.bool_)
    u2 = np.zeros(n2, np.bool_)
    tot = 0.0
    nm = 0
    for o in order:
        a = ii[o]
        b = jj[o]
        if not u1[a] and not u2[b]:
            u1[a] = True
            u2[b] = True
            tot += sc[o]
            nm += 1
    return tot, nm


@dataclass
class SpectralIndex:
    prec: np.ndarray
    struct: np.ndarray
    adduct: np.ndarray
    off: np.ndarray
    mz: np.ndarray
    it: np.ndarray
    structs: pd.DataFrame
    add_codes: Dict[str, int]
    by_adduct: Dict[int, Tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)

    def __post_init__(self):
        for a in np.unique(self.adduct):
            rows = np.where(self.adduct == a)[0]
            rows = rows[np.argsort(self.prec[rows])]
            self.by_adduct[int(a)] = (rows, self.prec[rows])

    def peaks(self, r: int) -> Tuple[np.ndarray, np.ndarray]:
        return self.mz[self.off[r]:self.off[r + 1]], self.it[self.off[r]:self.off[r + 1]]


def build_train_spectral_index(
    parquet_path: str,
    skip_libs: Tuple[str, ...] = ("enveda-180",),
    exclude_ik14s: Optional[set] = None,
) -> SpectralIndex:
    import pyarrow.parquet as pq

    cols = [
        "ingest_lib", "inchikey14", "normalized_smiles", "adduct",
        "precursor_mz", "ms2_mzs", "ms2_normalized_intensities",
    ]
    pf = pq.ParquetFile(parquet_path)
    sidx: Dict[str, int] = {}
    aidx: Dict[str, int] = {}
    smiles: List[str] = []
    prec, struct, add, offs, mzl, itl = [], [], [], [0], [], []
    skip_set = set(skip_libs)
    for g in range(pf.num_row_groups):
        df = pf.read_row_group(g, columns=cols).to_pandas()
        df = df[~df["ingest_lib"].isin(skip_set)]
        if exclude_ik14s:
            df = df[~df["inchikey14"].isin(exclude_ik14s)]
        for r in df.itertuples(index=False):
            m, w = prep_peaks(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz))
            if len(m) < 3:
                continue
            s = sidx.get(r.inchikey14)
            if s is None:
                s = sidx[r.inchikey14] = len(sidx)
                smiles.append(str(r.normalized_smiles))
            prec.append(float(r.precursor_mz))
            struct.append(s)
            add.append(aidx.setdefault(str(r.adduct), len(aidx)))
            mzl.append(m)
            itl.append(w)
            offs.append(offs[-1] + len(m))
        del df
    masses = np.full(len(smiles), np.nan, dtype=np.float64)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            masses[i] = Descriptors.ExactMolWt(mol)
    structs = pd.DataFrame({"ik14": list(sidx.keys()), "smiles": smiles, "mass": masses})
    return SpectralIndex(
        np.asarray(prec, dtype=np.float64),
        np.asarray(struct, dtype=np.int32),
        np.asarray(add, dtype=np.int16),
        np.asarray(offs, dtype=np.int64),
        np.concatenate(mzl) if mzl else np.zeros(0, np.float32),
        np.concatenate(itl) if itl else np.zeros(0, np.float32),
        structs,
        aidx,
    )


def find_shifted_neighbors(
    lib: SpectralIndex,
    qspecs: Sequence[Tuple[str, float, np.ndarray, np.ndarray]],
    exclude_struct: int = -1,
    deltas: Optional[Sequence[float]] = None,
) -> List[Tuple[int, float, int, float]]:
    dlist = ALL_DELTAS if deltas is None else deltas
    smass = lib.structs["mass"].to_numpy()
    best: Dict[int, Tuple[float, int, float]] = {}
    for adduct, p, qm, qw in qspecs[:MAX_QSPECS]:
        a = lib.add_codes.get(adduct)
        if adduct not in ADDUCT_DELTA or a not in lib.by_adduct:
            continue
        mt = p - ADDUCT_DELTA[adduct]
        rows, precs = lib.by_adduct[a]
        for d in dlist:
            lo = int(np.searchsorted(precs, p - d - PREC_TOL, "left"))
            hi = int(np.searchsorted(precs, p - d + PREC_TOL, "right"))
            for r in rows[lo:hi]:
                s = int(lib.struct[r])
                if s == exclude_struct or abs((mt - smass[s]) - d) > max(0.006, 1e-5 * mt):
                    continue
                lm, lw = lib.peaks(int(r))
                sc, nm = greedy_modcos(qm, qw, lm, lw, p - lib.prec[r], FRAG_TOL)
                if nm >= MIN_PEAKS and sc >= MIN_MODCOS and sc > best.get(s, (0.0, 0, 0.0))[0]:
                    best[s] = (float(sc), int(nm), float(mt - smass[s]))
    return [(s, *v) for s, v in sorted(best.items(), key=lambda kv: -kv[1][0])[:TOP_NEIGHBORS]]


def find_direct_match(lib: SpectralIndex, qspecs, exclude_struct: int = -1) -> Tuple[float, int]:
    nb = find_shifted_neighbors(lib, qspecs, exclude_struct=exclude_struct, deltas=(0.0,))
    return (nb[0][1], nb[0][0]) if nb else (0.0, -1)


def _smi_to_ik14(smi: str) -> Optional[str]:
    m = Chem.MolFromSmiles(smi)
    return MolToInchiKey(m)[:14] if m is not None else None


def generate_neighbor_analogs(lib: SpectralIndex, nb: Sequence[Tuple[int, float, int, float]]) -> pd.DataFrame:
    rows = []
    cache: Dict[str, Optional[str]] = {}
    for rank, (ns, sc, nm, d) in enumerate(nb):
        ns_smi = str(lib.structs["smiles"].iloc[ns])
        ns_ik = str(lib.structs["ik14"].iloc[ns])
        for path in match_edit_paths(d, tol=0.006, max_steps=2):
            for smi in generate_path_products(ns_smi, path):
                if smi not in cache:
                    cache[smi] = _smi_to_ik14(smi)
                ik = cache[smi]
                if ik is not None and ik != ns_ik:
                    rows.append((ik, smi, rank, sc, nm, int(ns), "/".join(path), len(path)))
    return pd.DataFrame(rows, columns=["ik14", "smiles", "nb_rank", "nb_sc", "nb_nm", "nb", "path", "steps"])


# =============================================================================
# 3. Feature Builder (19 Core + Optional 3 Neural x1_optA_v2 Features)
# =============================================================================
CORE_FEATS: List[str] = [
    "n_nb", "max_sc", "sum_sc", "min_rank", "max_nm", "min_steps", "n_alt",
    "frag", "frag_rank", "frag_gap", "n_cands", "path_code", "q_best_sc", "sc_gap", "atoms",
]
FP_FEATS: List[str] = ["fp_ab_z", "fp_ab_rank", "fp_f0_z", "fp_f0_rank"]
X1_FEATS: List[str] = ["x1_z", "x1_rank", "x1_gap"]

_FP_GENS = None


def compute_fp_bits(smi: str, bits: np.ndarray) -> Optional[np.ndarray]:
    global _FP_GENS
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    if _FP_GENS is None:
        g = rdFingerprintGenerator
        _FP_GENS = (
            g.GetMorganGenerator(radius=2, fpSize=4096),
            g.GetMorganGenerator(radius=3, fpSize=4096),
            g.GetMorganGenerator(radius=2, fpSize=2048, atomInvariantsGenerator=g.GetMorganFeatureAtomInvGen()),
            g.GetRDKitFPGenerator(fpSize=2048, maxPath=6),
            g.GetAtomPairGenerator(fpSize=2048),
            g.GetTopologicalTorsionGenerator(fpSize=2048),
        )
    parts = [gen.GetFingerprintAsNumPy(m).astype(np.uint8) for gen in _FP_GENS]
    parts.append(np.array(list(MACCSkeys.GenMACCSKeys(m)), dtype=np.uint8))
    return np.concatenate(parts)[bits]


def compute_morgan2048(smiles_list: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    from rdkit.Chem.MolStandardize import rdMolStandardize
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    taut = rdMolStandardize.TautomerEnumerator()
    fps = np.zeros((len(smiles_list), 2048), dtype=np.float32)
    ok = np.zeros(len(smiles_list), dtype=bool)
    for i, smi in enumerate(smiles_list):
        try:
            m = Chem.MolFromSmiles(str(smi))
            if m is None:
                continue
            Chem.RemoveStereochemistry(m)
            m = taut.Canonicalize(m)
            fps[i] = gen.GetFingerprintAsNumPy(m)
            ok[i] = True
        except Exception:
            continue
    return fps, ok


def featurize_analogs(
    cands: pd.DataFrame,
    qspecs: Sequence[Tuple[str, float, np.ndarray, np.ndarray]],
    frag_mod=None,
    frag_cache=None,
    z_ab: Optional[np.ndarray] = None,
    z_f0: Optional[np.ndarray] = None,
    bits: Optional[np.ndarray] = None,
    x1_scores: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    g = cands.groupby("ik14", sort=False)
    f = g.agg(
        smiles=("smiles", "first"),
        n_nb=("nb", "nunique"),
        max_sc=("nb_sc", "max"),
        sum_sc=("nb_sc", "sum"),
        min_rank=("nb_rank", "min"),
        max_nm=("nb_nm", "max"),
        min_steps=("steps", "min"),
        path=("path", "first"),
    ).reset_index()
    alt = cands.groupby(["nb", "path"]).ik14.transform("nunique")
    f = f.merge(cands.assign(alt=alt).groupby("ik14").alt.min().rename("n_alt").reset_index(), on="ik14")
    if frag_mod is not None:
        fspecs = [
            dict(mz=m.astype(float), it=(w.astype(float) ** 2), adduct=a, prec=float(p), mode=(1 if a.endswith("+") else -1))
            for a, p, m, w in qspecs[:MAX_QSPECS]
        ]
        sc = frag_mod.score_molecule(fspecs, list(f["smiles"]), cache=frag_cache)
        f["frag"] = [np.nan if v is None else float(v) for v in sc]
    else:
        f["frag"] = np.nan
    f["frag_rank"] = f["frag"].rank(ascending=False)
    f["frag_gap"] = f["frag"] - f["frag"].max()
    f["n_cands"] = len(f)
    f["q_best_sc"] = f["max_sc"].max()
    f["sc_gap"] = f["max_sc"] - f["q_best_sc"]
    f["atoms"] = [Chem.MolFromSmiles(s).GetNumHeavyAtoms() if Chem.MolFromSmiles(s) else 0 for s in f["smiles"]]
    p0 = f["path"].str.split("/").str[0].str.replace(r"\(.*\)", "", regex=True)
    f["path_code"] = pd.Categorical(p0, categories=PATH_CATEGORIES)

    if z_ab is not None and z_f0 is not None and bits is not None:
        vecs = [compute_fp_bits(s, bits) for s in f["smiles"]]
        for nm, z in (("ab", z_ab), ("f0", z_f0)):
            zz = np.asarray(z, dtype=np.float32)
            raw = pd.Series([np.nan if v is None else float(v.astype(np.float32) @ zz) for v in vecs], index=f.index)
            f[f"fp_{nm}_z"] = (raw - raw.mean()) / (raw.std() + 1e-6)
            f[f"fp_{nm}_rank"] = raw.rank(ascending=False)
    else:
        for c in FP_FEATS:
            f[c] = np.nan

    if x1_scores is not None and len(x1_scores) == len(f):
        raw_x1 = pd.Series(x1_scores, index=f.index, dtype=float)
        f["x1_z"] = (raw_x1 - raw_x1.mean()) / (raw_x1.std() + 1e-6)
        f["x1_rank"] = raw_x1.rank(ascending=False)
        f["x1_gap"] = raw_x1 - raw_x1.max()
    return f


# =============================================================================
# 4. Production Overlay: Dump Analogs + VT x MIT-Analog Agreement
# =============================================================================
def run_vt_analog_agreement(
    work: Path,
    vt_rule: dict,
    is_rerun: bool,
    agree_w: float = 0.50,
    min_pred: float = -1.0,
    direct_tau: float = 0.80,
    agree_tower: bool = False,
) -> dict:
    """Apply `VT x MIT-Analog Agreement` on `vt0`'s exact stratum (re-running `vt_core.merge`)."""
    import sys

    t0 = time.time()
    work = Path(work)
    vdir = work / "vt_channel"
    vt_json = work / "vt_lists.json"
    ana_json = work / "mit_analog_cands.json"
    before_csv = work / "submission_before_vt.csv"
    sub_path = work / "submission.csv"

    if not (vt_json.is_file() and ana_json.is_file() and before_csv.is_file() and sub_path.is_file()):
        rep = dict(version="mit-analog-agree-1.0", status="skipped_missing_inputs")
        print("[mit-analog-agree]", json.dumps(rep), flush=True)
        return rep

    if str(vdir) not in sys.path:
        sys.path.insert(0, str(vdir))
    import vt_core

    R = json.loads(vt_json.read_text(encoding="utf-8"))
    A = json.loads(ana_json.read_text(encoding="utf-8"))
    before = dict(pd.read_csv(before_csv, dtype=str, keep_default_na=False).values)
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    audit = collections.Counter()
    new_smis: List[str] = []

    for mid, cur in zip(sub["molecule_id"].astype(str), sub["smiles"].astype(str)):
        d, a, b = R.get(mid), A.get(mid), before.get(mid)
        if d is None or a is None or b is None or float(a.get("direct", 0.0)) >= direct_tau or not d.get("smiles"):
            new_smis.append(cur)
            continue
        try:
            L = [t for t in b.split(";") if t][:25]
            if ";".join(vt_core.merge(L, d, vt_rule)) != cur:
                audit["outside"] += 1
                new_smis.append(cur)
                continue

            cands_map = a.get("cands") or {}

            def _bonus(k: str) -> float:
                p = cands_map.get(k)
                if p is None or float(p) < min_pred:
                    return 0.0
                return float(agree_w) * (1.0 + max(-3.0, min(3.0, float(p))) / 3.0)

            bonus = [_bonus(k) for k in d["keys"]]
            tb = [_bonus(k) if k else 0.0 for k in (d.get("tower_keys") or [])] if agree_tower else []
            if not any(bonus) and not any(tb):
                audit["no_overlap"] += 1
                new_smis.append(cur)
                continue

            s2 = [float(s) + float(x) for s, x in zip(d["s"], bonus)]
            order = sorted(range(len(s2)), key=lambda i: -s2[i])
            d2 = dict(
                d,
                smiles=[d["smiles"][i] for i in order],
                keys=[d["keys"][i] for i in order],
                s=[s2[i] for i in order],
            )
            if any(tb):
                sd = float(d.get("fz_sd") or 1.0)
                d2["tower_fz"] = [(f + x * sd) if f is not None else f for f, x in zip(d["tower_fz"], tb)]
            M = vt_core.merge(L, d2, vt_rule)
            assert 1 <= len(M) <= 25 and all(isinstance(t, str) and t and ";" not in t for t in M)
            out = ";".join(M)
            audit["agree"] += 1
            audit["changed"] += int(out != cur)
            audit["top1"] += int(M[0] != cur.split(";")[0])
            new_smis.append(out)
        except Exception:
            if not is_rerun:
                raise
            audit["error"] += 1
            new_smis.append(cur)

    res = sub.assign(smiles=new_smis)
    assert len(res) == len(sub)
    sub.to_csv(work / "submission_before_mit_agree.csv", index=False)
    tmp = work / "submission.mit_agree.tmp.csv"
    res.to_csv(tmp, index=False)
    assert pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(res)
    os.replace(tmp, sub_path)
    rep = dict(
        version="mit-analog-agree-1.0",
        status="applied",
        agree_w=float(agree_w),
        min_pred=float(min_pred),
        direct_tau=float(direct_tau),
        seconds=round(time.time() - t0, 1),
        **{k: int(v) for k, v in audit.items()},
    )
    (work / "mit_analog_agree_audit.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("[mit-analog-agree]", json.dumps(rep), flush=True)
    return rep


# =============================================================================
# 5. Production Inference Subprocess Engine (Zero CUDA+Fork Risk on Kaggle!)
# =============================================================================
_INF_LIB = None
_INF_FRAG = None
_INF_BITS = None
_INF_DIRECT_TAU = 0.80


def _smi_to_taut_ik14(smi: str, te) -> Optional[str]:
    try:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return None
        cm = te.Canonicalize(m)
        ik = MolToInchiKey(cm)
        return ik[:14] if ik else None
    except Exception:
        return None


def _inf_worker(task):
    mid, qspecs, z_ab, z_f0 = task
    try:
        direct_sc, _ = find_direct_match(_INF_LIB, qspecs)
        if direct_sc >= _INF_DIRECT_TAU:
            return mid, float(direct_sc), None
        nb = find_shifted_neighbors(_INF_LIB, qspecs)
        if not nb:
            return mid, float(direct_sc), None
        cands = generate_neighbor_analogs(_INF_LIB, nb)
        if cands.empty:
            return mid, float(direct_sc), None
        f = featurize_analogs(
            cands, qspecs, frag_mod=_INF_FRAG, frag_cache={},
            z_ab=z_ab, z_f0=z_f0, bits=_INF_BITS,
        )
        from rdkit.Chem.MolStandardize import rdMolStandardize
        te = rdMolStandardize.TautomerEnumerator()
        f["taut_ik14"] = [_smi_to_taut_ik14(s, te) or k for s, k in zip(f["smiles"], f["ik14"])]
        return mid, float(direct_sc), f
    except Exception:
        return mid, 0.0, None


def _cli_fpnet(args) -> None:
    import sys
    import torch

    t0 = time.time()
    if args.v3_code not in sys.path:
        sys.path.insert(0, args.v3_code)
    from casmi import chem, fpnet
    from casmi.spectra import merge_spectra

    target_mids = set(json.loads(Path(args.mids_json).read_text(encoding="utf-8"))) if args.mids_json else None
    df = pd.read_parquet(
        args.test_parquet,
        columns=[
            "molecule_id", "adduct", "ionization_mode", "precursor_mz",
            "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev",
        ],
    )
    if target_mids is not None:
        df = df[df["molecule_id"].astype(str).isin(target_mids)].copy()

    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    ab_pts = sorted(str(p) for p in Path(args.v3_models).glob("fpnet_[01].pt"))
    if not ab_pts:
        ab_pts = sorted(str(p) for p in Path(args.v3_models).glob("fpnet_*.pt"))
    assert len(ab_pts) >= 1, f"Expected fpnet_*.pt in {args.v3_models}, got {ab_pts}"
    bank_ab = fpnet.ModelBank(ab_pts, device=dev)
    bank_f0 = fpnet.ModelBank([args.fold0_pt], device=dev)

    all_s, all_m, slices = [], [], []
    for mid, grp in df.groupby("molecule_id", sort=False):
        specs = []
        for r in grp.itertuples(index=False):
            ce = r.collision_energy_ev
            ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
            specs.append(dict(
                mz=np.asarray(r.ms2_mzs, np.float64),
                it=np.asarray(r.ms2_normalized_intensities, np.float64),
                mode=1 if str(r.ionization_mode).lower().startswith("pos") else -1,
                adduct=str(r.adduct),
                prec=float(r.precursor_mz),
                ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,
                ce_n=int(len(ce_arr)) if len(ce_arr) else 1,
            ))
        specs = specs[:16]
        s0 = len(all_s)
        for s in specs:
            pm, pi = fpnet.prep_peaks(s["mz"], s["it"], s["prec"])
            ok = s["ce"] is not None and not np.isnan(s["ce"])
            all_s.append(dict(
                mz=pm, it=pi, prec=float(s["prec"]), adduct_ix=chem.adduct_index(s["adduct"]),
                ce=float(s["ce"]) if ok else 0.0, ce_known=1.0 if ok else 0.0,
                n_merged=min(int(s.get("ce_n", 1)), 8), mode=float(s["mode"]),
            ))
        s1 = len(all_s)
        m0 = len(all_m)
        for md in (1, -1):
            gm = [s for s in specs if s["mode"] == md]
            if not gm:
                continue
            mm, ii = merge_spectra([(s["mz"], s["it"]) for s in gm])
            prec = float(np.median([s["prec"] for s in gm]))
            pm, pi = fpnet.prep_peaks(mm, ii, prec)
            ces = [s["ce"] for s in gm if s["ce"] is not None and not np.isnan(s["ce"])]
            adducts = [s["adduct"] for s in gm]
            ad = max(adducts, key=adducts.count)
            all_m.append(dict(
                mz=pm, it=pi, prec=prec, adduct_ix=chem.adduct_index(ad),
                ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0,
                n_merged=min(sum(max(1, int(s.get("ce_n", 1))) for s in gm), 8), mode=float(md),
            ))
        m1 = len(all_m)
        if s1 > s0 and m1 > m0:
            slices.append((str(mid), s0, s1, m0, m1))

    mids_out, ab_out, f0_out = [], [], []
    if slices:
        zs_ab, _ = bank_ab.logits_el(all_s, bs=128)
        zm_ab, _ = bank_ab.logits_el(all_m, bs=128)
        zs_f0, _ = bank_f0.logits_el(all_s, bs=128)
        zm_f0, _ = bank_f0.logits_el(all_m, bs=128)
        for mid, s0, s1, m0, m1 in slices:
            mids_out.append(mid)
            ab_out.append((0.5 * (zs_ab[s0:s1].mean(0) + zm_ab[m0:m1].mean(0))).astype(np.float16))
            f0_out.append((0.5 * (zs_f0[s0:s1].mean(0) + zm_f0[m0:m1].mean(0))).astype(np.float16))
        np.savez(args.logits_npz, mids=np.array(mids_out), ab=np.stack(ab_out), f0=np.stack(f0_out))
    else:
        np.savez(args.logits_npz, mids=np.array([]), ab=np.zeros((0, 10226), np.float16), f0=np.zeros((0, 10226), np.float16))
    print(f"[mit-analog-fpnet] {len(mids_out)} mols on {dev} in {time.time()-t0:.1f}s", flush=True)


def _cli_dump(args) -> None:
    import multiprocessing as mp
    import sys
    from concurrent.futures import ProcessPoolExecutor

    t0 = time.time()
    target_mids = set(json.loads(Path(args.mids_json).read_text(encoding="utf-8"))) if args.mids_json else None
    zdat = np.load(args.logits_npz, allow_pickle=False)
    mids_l = [str(m) for m in zdat["mids"].tolist()]
    ab_arr = zdat["ab"].astype(np.float32)
    f0_arr = zdat["f0"].astype(np.float32)
    logits = {m: (ab_arr[i], f0_arr[i]) for i, m in enumerate(mids_l)}

    lib = build_train_spectral_index(args.train_parquet, skip_libs=("enveda-180",))
    print(f"[mit-analog] library {len(lib.prec):,} spectra / {len(lib.structs):,} structures in {time.time()-t0:.1f}s", flush=True)

    df = pd.read_parquet(
        args.test_parquet,
        columns=[
            "molecule_id", "adduct", "precursor_mz",
            "ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity",
        ],
    )
    if target_mids is not None:
        df = df[df["molecule_id"].astype(str).isin(target_mids)].copy()
    df = df.sort_values("base_peak_intensity", ascending=False)

    tasks = []
    for mid, grp in df.groupby("molecule_id", sort=False):
        mid = str(mid)
        qs = []
        for r in grp.itertuples(index=False):
            m, w = prep_peaks(r.ms2_mzs, r.ms2_normalized_intensities, float(r.precursor_mz))
            if len(m) >= 3:
                qs.append((str(r.adduct), float(r.precursor_mz), m, w))
        if not qs:
            continue
        z_ab, z_f0 = logits.get(mid, (None, None))
        tasks.append((mid, qs, z_ab, z_f0))

    if args.frag_dir not in sys.path:
        sys.path.insert(0, args.frag_dir)
    import frag_rescore as fr_mod
    # Warm up Numba JIT before fork!
    _ = greedy_modcos(np.array([100.0], np.float32), np.array([1.0], np.float32), np.array([100.0], np.float32), np.array([1.0], np.float32), 0.0, 0.02)
    _ = fr_mod.score_molecule([dict(mz=np.array([100.0]), it=np.array([1.0]), adduct="[M+H]+", prec=150.0, mode=1)], ["CCO"], cache={})

    global _INF_LIB, _INF_FRAG, _INF_BITS, _INF_DIRECT_TAU
    _INF_LIB = lib
    _INF_FRAG = fr_mod
    _INF_BITS = np.load(args.fp_bits)
    _INF_DIRECT_TAU = float(args.direct_tau)

    raw_results = []
    n_workers = max(1, min(int(args.workers), len(tasks))) if tasks else 1
    if n_workers > 1 and len(tasks) >= 4:
        ctx = mp.get_context("fork")
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx) as ex:
            for item in ex.map(_inf_worker, tasks, chunksize=2):
                raw_results.append(item)
    else:
        for t in tasks:
            raw_results.append(_inf_worker(t))

    import lightgbm as lgb
    bst = lgb.Booster(model_file=args.model_txt)
    flist = CORE_FEATS + FP_FEATS

    out_map = {}
    n_direct_skip = n_with_cands = tot_cands = 0
    for mid, direct_sc, fdf in raw_results:
        if direct_sc >= float(args.direct_tau):
            n_direct_skip += 1
            out_map[mid] = {"direct": round(float(direct_sc), 4), "cands": {}, "smiles": {}}
            continue
        if fdf is None or fdf.empty:
            out_map[mid] = {"direct": round(float(direct_sc), 4), "cands": {}, "smiles": {}}
            continue
        fdf["path_code"] = pd.Categorical(fdf["path_code"], categories=PATH_CATEGORIES)
        preds = bst.predict(fdf[flist])
        cmap: Dict[str, float] = {}
        smap: Dict[str, str] = {}
        for k_raw, k_taut, smi_v, p in zip(
            fdf["ik14"].astype(str), fdf["taut_ik14"].astype(str), fdf["smiles"].astype(str), preds
        ):
            if not np.isfinite(p):
                continue
            pv = round(float(p), 4)
            for k in (k_raw, k_taut):
                if k and (k not in cmap or pv > cmap[k]):
                    cmap[k] = pv
                    smap[k] = smi_v
        if cmap:
            n_with_cands += 1
            tot_cands += len(cmap)
        out_map[mid] = {"direct": round(float(direct_sc), 4), "cands": cmap, "smiles": smap}

    Path(args.out_json).write_text(json.dumps(out_map), encoding="utf-8")
    print(
        f"[mit-analog] dumped {len(out_map)} mols (direct_skip={n_direct_skip}, with_cands={n_with_cands}, "
        f"tot_cand_keys={tot_cands}) in {time.time()-t0:.1f}s -> {args.out_json}",
        flush=True,
    )


def run_full_mit_analog_overlay(
    work: Path,
    comp_dir: Path,
    model_txt: Path,
    vt_rule: dict,
    is_rerun: bool,
    v3_code: Path,
    v3_models: Path,
    fold0_pt: Path,
    fp_bits: Path,
    agree_w: float = 0.50,
    min_pred: float = -1.0,
    direct_tau: float = 0.80,
    agree_tower: bool = False,
    workers: int = 4,
    target_only_vt: bool = True,
) -> dict:
    """End-to-end 100% MIT Biosynthetic Analog Channel + VT x MIT-Analog Agreement overlay."""
    import subprocess
    import sys

    work = Path(work)
    comp_dir = Path(comp_dir)
    vt_json = work / "vt_lists.json"
    if not vt_json.is_file():
        rep = dict(version="mit-analog-agree-1.0", status="skipped_no_vt_lists")
        print("[mit-analog-agree]", json.dumps(rep), flush=True)
        return rep

    mids_json = work / "mit_analog_target_mids.json"
    if target_only_vt:
        R = json.loads(vt_json.read_text(encoding="utf-8"))
        mids = sorted(str(m) for m, d in R.items() if d and d.get("smiles"))
        mids_json.write_text(json.dumps(mids), encoding="utf-8")
        if not mids:
            rep = dict(version="mit-analog-agree-1.0", status="skipped_empty_vt_lists")
            print("[mit-analog-agree]", json.dumps(rep), flush=True)
            return rep

    logits_npz = work / "mit_analog_fpnet.npz"
    out_json = work / "mit_analog_cands.json"
    self_py = str(Path(__file__).resolve())
    mids_arg = ["--mids-json", str(mids_json)] if target_only_vt else []

    subprocess.run(
        [
            sys.executable, self_py, "--mode", "fpnet",
            "--test-parquet", str(comp_dir / "test.parquet"),
            "--v3-code", str(v3_code),
            "--v3-models", str(v3_models),
            "--fold0-pt", str(fold0_pt),
            "--logits-npz", str(logits_npz),
            *mids_arg,
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable, self_py, "--mode", "dump",
            "--train-parquet", str(comp_dir / "train.parquet"),
            "--test-parquet", str(comp_dir / "test.parquet"),
            "--fp-bits", str(fp_bits),
            "--frag-dir", str(work),
            "--logits-npz", str(logits_npz),
            "--model-txt", str(model_txt),
            "--out-json", str(out_json),
            "--direct-tau", str(direct_tau),
            "--workers", str(workers),
            *mids_arg,
        ],
        check=True,
    )
    return run_vt_analog_agreement(
        work=work,
        vt_rule=vt_rule,
        is_rerun=is_rerun,
        agree_w=agree_w,
        min_pred=min_pred,
        direct_tau=direct_tau,
        agree_tower=agree_tower,
    )


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["fpnet", "dump"], required=True)
    ap.add_argument("--train-parquet", default="")
    ap.add_argument("--test-parquet", required=True)
    ap.add_argument("--v3-code", default="")
    ap.add_argument("--v3-models", default="")
    ap.add_argument("--fold0-pt", default="")
    ap.add_argument("--fp-bits", default="")
    ap.add_argument("--frag-dir", default="")
    ap.add_argument("--logits-npz", required=True)
    ap.add_argument("--model-txt", default="")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--mids-json", default="")
    ap.add_argument("--direct-tau", type=float, default=0.80)
    ap.add_argument("--workers", type=int, default=4)
    _args = ap.parse_args()
    if _args.mode == "fpnet":
        _cli_fpnet(_args)
    else:
        _cli_dump(_args)
