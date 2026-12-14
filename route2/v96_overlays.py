"""Route-2 `v96` Modular 100% Option-A Spotless Post-Stage Overlays (MIT License).

Four cleanly isolated, fail-closed, atomic-write overlays keeping the Kaggle notebook
well below the 1024 KB file limit while adding zero banned datasets and <25s CPU total:

  1. `run_nlc` — Neutral-Loss Consistency (Ranks 2-25, Rank 1 locked; adapted from
     kozykappa / dennis6886 / adityaraj0612, 100% analytical RDKit labile-bond chemistry).
  2. `run_vt_congener_agree` — OUR MIT `VT x Biosynthetic Congener Agreement` (inspired by
     josepedrosolano/casmi26-v66ag, powered by OUR 100% MIT 46-SMARTS `route2/v89_congener.py`
     and zero-extra-time `D-L1` mass-shifted spectral anchors from `train.parquet` +
     spotless `open_ms2_clean` + `MassBank` + confident within-test siblings!).
  3. `run_corrob` — Corroborated-Challenger Shortlist Reranker (PubChemLite + LOTUS
     metadata from already-mounted Option-A pools; adapted from dennis6886 / mizeroluckygall /
     adityaraj0612; runs BEFORE ICE+GL v2 H1N1 as in adityaraj0612 exp381 0.516).
  4. `run_sdr` — Dual-OptA Scorer Disagreement Reranking (Ranks 2-25, Rank 1 strictly
     locked; adapted from adityaraj0612 exp381 0.516, upgraded to run across OUR OWN
     `neural_prim_v80_optA.parquet` and `neural_prim_x1_optA_v2.parquet`!).
"""
from __future__ import annotations

import collections
import glob
import importlib.util
import json
import math
import os
import re
import shutil
import sys
import time
import traceback
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


# =============================================================================
# 1. NLC — Neutral-Loss Consistency (Ranks 2-25, Rank 1 locked)
# =============================================================================
_NLC_H = 1.00782503207
_NLC_O = 15.99491461956
_NLC_NH3, _NLC_HCOOH = 17.02654910, 46.00547930
_NLC_CROSS_RING = (120.04226, 90.03169)


def _nlc_array(x):
    if isinstance(x, str):
        try:
            x = json.loads(x)
        except ValueError:
            x = x.replace(",", " ").strip("[]").split()
    return np.asarray(x, dtype=np.float64).reshape(-1)


def _nlc_side_mass(mol, start, cut, iso):
    seen, stack = {start}, [start]
    while stack:
        a = mol.GetAtomWithIdx(stack.pop())
        for n in a.GetNeighbors():
            j = n.GetIdx()
            if j != cut and j not in seen:
                seen.add(j)
                stack.append(j)
    mass = 0.0
    for j in seen:
        a = mol.GetAtomWithIdx(j)
        mass += iso(a.GetSymbol()) + _NLC_H * (a.GetTotalNumHs() + (1 if a.GetFormalCharge() < 0 else 0))
    return mass, frozenset(seen)


def _nlc_anomeric(mol, c, other):
    if c.GetSymbol() != "C" or c.GetIsAromatic() or not c.IsInRing():
        return False
    for n in c.GetNeighbors():
        if n.GetIdx() != other and n.GetSymbol() == "O" and n.IsInRing():
            if mol.GetBondBetweenAtoms(c.GetIdx(), n.GetIdx()).IsInRing():
                return True
    return False


def _nlc_losses(smiles: str, cache: dict, max_groups: int = 12):
    if smiles in cache:
        return cache[smiles]
    from rdkit import Chem
    out = None
    mol = Chem.MolFromSmiles(smiles)
    if mol is not None:
        pt = Chem.GetPeriodicTable()
        iso = lambda s: pt.GetMostCommonIsotopeMass(s)
        groups = []
        for b in mol.GetBonds():
            if b.GetBondType() != Chem.BondType.SINGLE or b.IsInRing():
                continue
            a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
            for o, x in ((a1, a2), (a2, a1)):
                if o.GetSymbol() == "O" and o.GetDegree() == 2:
                    if _nlc_anomeric(mol, x, o.GetIdx()):
                        m, side = _nlc_side_mass(mol, x.GetIdx(), o.GetIdx(), iso)
                        groups.append(((m - _NLC_H,), side))
                    elif x.GetSymbol() == "C" and any(
                        nb.GetBondType() == Chem.BondType.DOUBLE and nb.GetOtherAtom(x).GetSymbol() == "O"
                        for nb in x.GetBonds()
                    ):
                        m, side = _nlc_side_mass(mol, x.GetIdx(), o.GetIdx(), iso)
                        groups.append(((m - _NLC_H, m + _NLC_O + _NLC_H), side))
                    elif x.GetSymbol() == "S":
                        m, side = _nlc_side_mass(mol, x.GetIdx(), o.GetIdx(), iso)
                        groups.append(((m - _NLC_H,), side))
                    elif x.GetSymbol() == "P":
                        m, side = _nlc_side_mass(mol, x.GetIdx(), o.GetIdx(), iso)
                        groups.append(((m - _NLC_H, m + _NLC_O + _NLC_H), side))
                elif o.GetIsAromatic() and o.GetSymbol() == "C" and _nlc_anomeric(mol, x, o.GetIdx()):
                    groups.append((_NLC_CROSS_RING, frozenset()))
        groups = groups[:max_groups]
        losses = [d for g, _ in groups for d in g]
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                if groups[i][1] and groups[j][1] and not (groups[i][1] & groups[j][1]):
                    losses.append(groups[i][0][0] + groups[j][0][0])
        out = np.unique(np.round(np.asarray(losses, dtype=np.float64), 5))
    cache[smiles] = out
    return out


def _nlc_spectra(sub, min_loss=75.0, min_int=0.02, tol_da=0.004, tol_ppm=8.0):
    specs = []
    for r in sub.itertuples():
        adduct = str(r.adduct)
        if adduct.endswith(("2+", "2-")):
            continue
        prec = float(r.precursor_mz)
        mz, it = _nlc_array(r.ms2_mzs), _nlc_array(r.ms2_normalized_intensities)
        if len(mz) != len(it) or not len(mz) or not np.isfinite(prec):
            continue
        ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
        mz, it = mz[ok], it[ok]
        if not len(it):
            continue
        it = it / it.max()
        loss = prec - mz
        keep = (it >= min_int) & (loss >= min_loss)
        if not keep.any():
            continue
        shifts = [0.0]
        if "NH4" in adduct:
            shifts.append(_NLC_NH3)
        if "FA" in adduct or "HCOO" in adduct:
            shifts.append(_NLC_HCOOH)
        variants = np.stack([loss[keep] - s for s in shifts], 1)
        specs.append((max(tol_da, tol_ppm * 1e-6 * prec), it[keep], variants))
    return specs


def run_nlc(
    work: Path,
    comp: Path,
    is_rerun: bool,
    w: float = 0.75,
    rank1: bool = False,
    cap_s: float = 900.0,
) -> dict:
    """Apply Neutral-Loss Consistency overlay (Ranks 2-25, Rank 1 locked by default)."""
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    t0 = time.time()
    work = Path(work)
    comp = Path(comp)
    sub_path = work / "submission.csv"
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ["molecule_id", "smiles"], list(sub.columns)

    te = pd.read_parquet(
        comp / "test.parquet",
        columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"],
    )
    groups = {str(m): g for m, g in te.groupby("molecule_id", sort=False)}
    cache: dict = {}
    new: List[str] = []
    rep = dict(
        version="v96-nlc-1.0",
        status="applied",
        lists=len(sub),
        with_losses=0,
        reordered=0,
        rank1_swaps=0,
        unreadable=0,
        timed_out=0,
        w=float(w),
        rank1_rule=bool(rank1),
    )

    for mid, x in zip(sub.molecule_id.astype(str), sub.smiles):
        L = [t for t in str(x).split(";") if t][:25]
        if len(L) < 2 or mid not in groups or (time.time() - t0) > cap_s:
            rep["timed_out"] += int((time.time() - t0) > cap_s)
            new.append(x)
            continue
        specs = _nlc_spectra(groups[mid])
        losses = [_nlc_losses(s, cache) for s in L]
        per = []
        for tol, it, var in specs:
            ex = np.zeros((len(L), len(it)), dtype=bool)
            for k, d in enumerate(losses):
                if d is not None and len(d):
                    ex[k] = (np.abs(var[:, :, None] - d[None, None, :]) <= tol).any(axis=(1, 2))
            diag = ex.any(axis=0)
            total = float(it[diag].sum())
            if total < 0.05:
                continue
            per.append((ex[:, diag] * it[diag]).sum(axis=1) / total)
        if not per:
            new.append(x)
            continue
        score = np.mean(per, axis=0)
        rep["with_losses"] += 1
        rep["unreadable"] += sum(d is None for d in losses)
        keys = [-math.log(i + 1) + float(w) * float(score[i]) for i in range(len(L))]
        order = [0] + sorted(range(1, len(L)), key=lambda i: -keys[i])
        M = [L[i] for i in order]
        assert M[0] == L[0] and sorted(M) == sorted(L), mid
        rep["reordered"] += int(M != L)
        new.append(";".join(M))

    res = sub.copy()
    res["smiles"] = new
    sub.to_csv(work / "submission_pre_nlc.csv", index=False)
    tmp = work / "submission.nlc_tmp.csv"
    res.to_csv(tmp, index=False)
    assert pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(res)
    os.replace(tmp, sub_path)
    rep["seconds"] = round(time.time() - t0, 1)
    (work / "nlc_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("[v96-nlc]", json.dumps(rep), flush=True)
    return rep


# =============================================================================
# 2. OUR MIT `VT x Biosynthetic Congener Agreement` (46-SMARTS `v89_congener`)
# =============================================================================
def run_vt_congener_agree(
    work: Path,
    comp: Path,
    vt_rule: dict,
    is_rerun: bool,
    agree_w: float = 0.55,
    min_modcos: float = 0.60,
    direct_lib_tau: float = 0.80,
) -> dict:
    """Boost `vt0` virtual NP candidates corroborated by OUR MIT 46-SMARTS congeners
    generated from zero-extra-time `D-L1` mass-shifted spectral anchors (`train.parquet`
    + spotless `open_ms2_clean` + `MassBank` + confident within-test siblings), then
    re-apply `vt_core.merge` cleanly on molecules inside VT's stratum!
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem.inchi import MolToInchiKey
    RDLogger.DisableLog("rdApp.*")

    t0 = time.time()
    work = Path(work)
    comp = Path(comp)
    rep = dict(
        version="v96-vt-congener-1.0",
        status="skipped",
        agree_w=float(agree_w),
        min_modcos=float(min_modcos),
    )

    vt_json = work / "vt_lists.json"
    before_vt_csv = work / "submission_before_vt.csv"
    anchors_json = work / "dl1_congener_anchors.json"
    sub_path = work / "submission.csv"
    vdir = work / "vt_channel"

    if not (vt_json.is_file() and before_vt_csv.is_file() and anchors_json.is_file() and sub_path.is_file()):
        rep["status"] = (
            f"missing_inputs(vt={vt_json.is_file()},pre={before_vt_csv.is_file()},"
            f"anc={anchors_json.is_file()},sub={sub_path.is_file()})"
        )
        print("[v96-vt-congener]", json.dumps(rep), flush=True)
        return rep

    if str(vdir) not in sys.path:
        sys.path.insert(0, str(vdir))
    import vt_core
    try:
        from v89_congener import generate_n1c_congeners_for_mol
    except ImportError:
        from route2.v89_congener import generate_n1c_congeners_for_mol

    R = json.loads(vt_json.read_text(encoding="utf-8"))
    anc_raw = json.loads(anchors_json.read_text(encoding="utf-8"))
    before = dict(pd.read_csv(before_vt_csv, dtype=str, keep_default_na=False).values)
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)

    # Protect high-confidence library hits (direct match >= direct_lib_tau)
    lib_max: Dict[str, float] = {}
    ev_p = work / "frozen_candidate_evidence.parquet"
    if ev_p.is_file():
        lib_max = (
            pd.read_parquet(ev_p, columns=["molecule_id", "library_max"])
            .groupby("molecule_id")
            .library_max.max()
            .to_dict()
        )
    ext_protected = set()
    pre_ext = work / "submission_pre_apex_extlib.csv"
    if pre_ext.is_file():
        pe = dict(pd.read_csv(pre_ext, dtype=str, keep_default_na=False).values)
        for m, x in before.items():
            if x.split(";")[0] != pe.get(m, x).split(";")[0]:
                ext_protected.add(str(m))

    # Optional within-test confident sibling anchors from D-L1 test graph (0.00s extra!)
    tg_p = work / "dl1_test_graph.json"
    test_sib_ancs: Dict[str, List[tuple]] = collections.defaultdict(list)
    if tg_p.is_file():
        tg = json.loads(tg_p.read_text(encoding="utf-8"))
        # Build confident rank-1 map from before-VT submission
        conf_r1: Dict[str, tuple] = {}
        for m, x in before.items():
            ms = str(m)
            if (float(lib_max.get(ms, 0.0)) >= 0.825) or (ms in ext_protected):
                s0 = x.split(";")[0] if x else ""
                mol0 = Chem.MolFromSmiles(s0) if s0 else None
                if mol0 is not None:
                    try:
                        conf_r1[ms] = (MolToInchiKey(mol0)[:14], s0)
                    except Exception:
                        pass
        for mid_a, edges in tg.items():
            for mid_b, cos_v, dm_ab in edges:
                if float(cos_v) >= min_modcos and abs(float(dm_ab)) >= 0.5 and str(mid_b) in conf_r1:
                    bk, bs = conf_r1[str(mid_b)]
                    test_sib_ancs[str(mid_a)].append((float(cos_v), bk, bs, float(dm_ab)))

    audit = collections.Counter()
    new_smiles: List[str] = []
    for mid, cur in zip(sub.molecule_id.astype(str), sub.smiles):
        d = R.get(mid)
        b = before.get(mid)
        if (
            d is None
            or b is None
            or not d.get("smiles")
            or float(lib_max.get(mid, 0.0)) >= direct_lib_tau
            or mid in ext_protected
        ):
            new_smiles.append(cur)
            continue
        ancs = [
            (float(c), str(ik), str(smi), float(dm))
            for c, ik, smi, dm in anc_raw.get(mid, [])
            if float(c) >= min_modcos and abs(float(dm)) >= 0.5
        ]
        if mid in test_sib_ancs:
            ancs.extend(test_sib_ancs[mid])
        if not ancs:
            new_smiles.append(cur)
            continue
        ancs.sort(key=lambda t: t[0], reverse=True)
        try:
            L = [t for t in b.split(";") if t][:25]
            if ";".join(vt_core.merge(L, d, vt_rule)) != cur:
                audit["outside_vt_stratum"] += 1
                new_smiles.append(cur)
                continue
            q_nm = float(d.get("target") or 0.0)
            if not (q_nm > 50.0 and math.isfinite(q_nm)):
                new_smiles.append(cur)
                continue
            cands = generate_n1c_congeners_for_mol(
                ancs, q_nm, ppm_tol=20.0, max_anchors=12, max_prods_per_rxn=15, max_total_cands=80
            )
            if not cands:
                audit["no_congeners"] += 1
                new_smiles.append(cur)
                continue
            cmap = {c["k14"]: float(c["anchor_modcos"]) for c in cands}
            # Match vt0 candidates via standard InChIKey14 (vt0 `keys` are tautomer-canon ik14, check both!)
            bonus = []
            for k, smi in zip(d["keys"], d["smiles"]):
                mc = cmap.get(k, 0.0)
                if mc == 0.0:
                    m_vt = Chem.MolFromSmiles(smi)
                    if m_vt is not None:
                        try:
                            mc = cmap.get(MolToInchiKey(m_vt)[:14], 0.0)
                        except Exception:
                            mc = 0.0
                bonus.append(float(agree_w) * min(1.0, mc) if mc >= min_modcos else 0.0)
            if not any(x > 0.0 for x in bonus):
                audit["no_overlap"] += 1
                new_smiles.append(cur)
                continue
            s2 = [float(s) + float(x) for s, x in zip(d["s"], bonus)]
            order = sorted(range(len(s2)), key=lambda i: -s2[i])
            d2 = dict(
                d,
                smiles=[d["smiles"][i] for i in order],
                keys=[d["keys"][i] for i in order],
                s=[s2[i] for i in order],
            )
            M = vt_core.merge(L, d2, vt_rule)
            assert 1 <= len(M) <= 25 and all(isinstance(t, str) and t and ";" not in t for t in M)
            out = ";".join(M)
            audit["agreed"] += 1
            audit["changed"] += int(out != cur)
            audit["top1_changed"] += int(M[0] != cur.split(";")[0])
            new_smiles.append(out)
        except Exception:
            if not is_rerun:
                raise
            audit["error"] += 1
            new_smiles.append(cur)

    res = sub.assign(smiles=new_smiles)
    assert len(res) == len(sub)
    shutil.copyfile(sub_path, work / "submission_before_vt_congener.csv")
    tmp = work / "submission.vt_congener_tmp.csv"
    res.to_csv(tmp, index=False)
    assert pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(res)
    os.replace(tmp, sub_path)
    rep.update(status="applied", seconds=round(time.time() - t0, 1), **{k: int(v) for k, v in audit.items()})
    (work / "vt_congener_audit.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("[v96-vt-congener]", json.dumps(rep), flush=True)
    return rep


# =============================================================================
# 3. Corroborated-Challenger Shortlist Reranker (PubChemLite + LOTUS metadata)
# =============================================================================
_CORR_MASSES = dict(
    C=12.0, H=1.00782503223, N=14.00307400443, O=15.99491461957,
    S=31.9720711744, P=30.97376199842, F=18.99840316273,
    Cl=34.968852682, Br=78.9183376, I=126.9044719, Si=27.976926535,
)


def _formula_mass(formula: str) -> Optional[float]:
    parts = re.findall(r"([A-Z][a-z]?)(\d*)", formula)
    if not parts or "".join(a + b for a, b in parts) != formula or any(a not in _CORR_MASSES for a, b in parts):
        return None
    return sum(_CORR_MASSES[a] * int(b or 1) for a, b in parts)


def _evidence_order(rows, neutral, mode="corroborated_challenger", scale=1.35):
    formulas = Counter()
    for i, row in enumerate(rows[:10]):
        if row[0]:
            formulas[row[0]] += 1 / math.sqrt(1 + i)
    scores, independent = [], []
    for i, (formula, lsid, lpmid, lotus, npflags, src) in enumerate(rows):
        mass = _formula_mass(formula)
        ppm = abs(mass - neutral) / neutral * 1e6 if neutral and mass else None
        mass_score = math.exp(-0.5 * (ppm / 5.0) ** 2) if ppm is not None else 0.5
        citation = min(1.0, float(lpmid) / 3.0)
        origin = min(1.0, math.log1p(float(lotus)) / 2.0)
        breadth = min(1.0, int(src).bit_count() / 4.0)
        docs = 0.46 * citation + 0.31 * origin + 0.13 * min(1.0, float(lsid) / 5.0) + 0.10 * breadth
        agreement = min(citation, max(origin, 0.65 * bool(npflags)))
        consensus = formulas[formula] / sum(formulas.values()) if formulas and formula else 0.0
        independent.append((citation, origin, agreement))
        if mode == "documentation":
            signal = 1.65 * docs + 0.35 * agreement
        elif mode == "formula_consensus":
            signal = 0.75 * mass_score + 0.50 * consensus + 1.10 * docs
        elif mode == "source_agreement":
            signal = 1.10 * docs + 0.85 * agreement + 0.35 * breadth
        else:
            signal = 1.30 * docs + 1.00 * agreement + 0.25 * mass_score
        scores.append(-math.log1p(i) + float(scale) * signal)
    order = sorted(range(len(rows)), key=lambda i: -scores[i])
    if len(order) > 1 and order[0] != 0:
        j = order[0]
        keep = (mode == "source_agreement") or (j > 3)
        if not keep and mode == "corroborated_challenger":
            keep = not (
                j <= 2
                and rows[0][0]
                and rows[0][0] == rows[j][0]
                and independent[j][0] >= 0.55
                and independent[j][1] >= 0.45
                and scores[j] - scores[0] >= 0.15
            )
        if keep:
            order.remove(0)
            order.insert(0, 0)
    return order


def run_corrob(
    work: Path,
    comp: Path,
    assets: Path = Path("/kaggle/input"),
    mode: str = "corroborated_challenger",
    scale: float = 1.35,
) -> dict:
    """Apply PubChemLite + LOTUS Corroborated-Challenger Shortlist Reranker (runs before ICE+GL)."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdMolDescriptors
    RDLogger.DisableLog("rdApp.*")

    t0 = time.time()
    work, comp, assets = Path(work), Path(comp), Path(assets)
    submission = work / "submission.csv"

    pool = sorted(assets.rglob("casmi26-v2-pool/pool_meta.parquet"), key=lambda p: len(str(p)))[0]
    ann_hits = [
        p for p in assets.rglob("pubchemlite_annotations.parquet")
        if "casmi26-pubchem-popularity-prior" in str(p) and (p.parent / "pool_lsid.npy").is_file()
    ]
    if not ann_hits:
        ann_hits = sorted(assets.rglob("pubchemlite_annotations.parquet"), key=lambda p: len(str(p)))
    annotation = ann_hits[0]
    chem_file = sorted(assets.rglob("casmi26-v4b-models/code/casmi/chem.py"), key=lambda p: len(str(p)))[0]

    spec = importlib.util.spec_from_file_location("casmi_mass_conversion", str(chem_file))
    mass_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mass_module)

    spectra = pd.read_parquet(comp / "test.parquet", columns=["molecule_id", "adduct", "precursor_mz"])
    spectra["neutral"] = mass_module.neutral_mass(spectra.precursor_mz, spectra.adduct)
    masses = spectra.groupby("molecule_id").neutral.median().dropna().to_dict()
    sub = pd.read_csv(submission, dtype=str, keep_default_na=False)
    assert sub.molecule_id.is_unique and set(sub.molecule_id) <= set(spectra.molecule_id)
    col = "smiles" if "smiles" in sub else "predicted_smiles"

    @lru_cache(maxsize=None)
    def identify(smiles):
        mol = Chem.MolFromSmiles(smiles) if smiles else None
        if mol is None:
            return "", ""
        key = mass_module.score_key(smiles) or Chem.MolToInchiKey(mol)[:14]
        return key, rdMolDescriptors.CalcMolFormula(mol)

    lists = [s.split(";") if ";" in s else s.split() for s in sub[col]]
    wanted = {identify(s)[0] for lst in lists for s in lst[:25]} - {""}

    # Load PubChemLite + pool metadata
    cols = ["lsid", "lpmid", "lotus_refs", "np", "src_mask"]
    priors: Dict[str, tuple] = {}
    if (annotation.parent / "pool_lsid.npy").is_file():
        pool_df = pd.read_parquet(pool, columns=["key"])
        mask = pool_df.key.isin(wanted).to_numpy()
        ix = np.flatnonzero(mask)
        nums = [np.load(annotation.parent / ("pool_" + c + ".npy"), mmap_mode="r")[ix] for c in cols]
        priors = dict(zip(pool_df.key[mask], zip(*nums)))
    lite = pd.read_parquet(annotation, columns=["ik14", *cols])
    for key, *vals in lite[lite.ik14.isin(wanted)].itertuples(index=False, name=None):
        old = priors.get(key, (0, 0, 0, 0, 0))
        priors[key] = tuple(max(a, b) for a, b in zip(old[:3], vals[:3])) + (
            int(old[3]) | int(vals[3]),
            int(old[4]) | int(vals[4]),
        )

    changed = leaders = 0
    for i, (mid, lst) in enumerate(zip(sub.molecule_id, lists)):
        if len(lst) < 2:
            continue
        rows = [(identify(smiles)[1], *priors.get(identify(smiles)[0], (0, 0, 0, 0, 0))) for smiles in lst[:25]]
        order = _evidence_order(rows, masses.get(mid), mode=mode, scale=scale)
        assert sorted(order) == list(range(len(rows)))
        ranked = [lst[j] for j in order] + lst[25:]
        if ranked != lst:
            changed += 1
            leaders += int(ranked[0] != lst[0])
            sep = ";" if ";" in sub.at[i, col] else " "
            sub.at[i, col] = sep.join(ranked)

    shutil.copyfile(submission, work / "submission_pre_corrob.csv")
    tmp = submission.with_suffix(".corrob_tmp.csv")
    sub.to_csv(tmp, index=False)
    assert pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(sub)
    os.replace(tmp, submission)
    diag = dict(
        version="v96-corrob-1.0",
        status="applied",
        method=mode,
        scale=float(scale),
        rows=len(sub),
        changed_lists=changed,
        changed_leaders=leaders,
        matched_structures=len(priors),
        unique_structures=len(wanted),
        seconds=round(time.time() - t0, 1),
    )
    (work / "corrob_diagnostics.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")
    print("[v96-corrob]", json.dumps(diag), flush=True)
    return diag


# =============================================================================
# 4. SDR — Dual-OptA Scorer Disagreement Reranking (Ranks 2-25, Rank 1 Locked)
# =============================================================================
def _sdr_load_scores(path: Path, score_name: str) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=["molecule_id", "smiles", "neural_score", "neural_ok"])
    df["molecule_id"] = df["molecule_id"].astype(str)
    df["smiles"] = df["smiles"].astype(str)
    df["neural_score"] = pd.to_numeric(df["neural_score"], errors="coerce")
    valid = df["neural_ok"].eq(True) & np.isfinite(df["neural_score"]) & df["smiles"].ne("")
    df = df.loc[valid, ["molecule_id", "smiles", "neural_score"]].copy()
    df = df.groupby(["molecule_id", "smiles"], as_index=False, sort=False)["neural_score"].mean()
    return df.rename(columns={"neural_score": score_name})


def _sdr_zscore(series: pd.Series) -> np.ndarray:
    vals = series.to_numpy(dtype=float)
    sd = float(np.std(vals))
    if sd < 1e-6:
        return np.zeros_like(vals)
    return np.clip((vals - float(np.mean(vals))) / sd, -3.0, 3.0)


def run_sdr(
    work: Path,
    lam: float = 0.10,
    blend: float = 0.25,
    max_shift: int = 3,
    min_covered: int = 3,
) -> dict:
    """Dual-OptA Scorer Disagreement Reranking on Ranks 2-25 (Rank 1 strictly locked!).
    Prefers OUR `neural_prim_v80_optA.parquet` + `neural_prim_x1_optA_v2.parquet`, falling back
    to `neural_prim_x1full.parquet` or `neural_public.parquet` / `neural_ours.parquet` if needed.
    """
    t0 = time.time()
    work = Path(work)
    sub_path = work / "submission.csv"
    candidates_pairs = [
        ("v80_optA+x1_optA_v2", work / "neural_prim_v80_optA.parquet", work / "neural_prim_x1_optA_v2.parquet", 0.45, 0.55),
        ("x1full+x1_optA", work / "neural_prim_x1full.parquet", work / "neural_prim_x1_optA.parquet", 0.40, 0.60),
        ("public+ours", work / "neural_public.parquet", work / "neural_ours.parquet", 0.50, 0.50),
    ]
    chosen = None
    for name, pa, pb, wa, wb in candidates_pairs:
        if pa.is_file() and pb.is_file():
            chosen = (name, pa, pb, wa, wb)
            break
    if not (sub_path.is_file() and chosen is not None):
        rep = dict(version="v96-sdr-1.0", status="skipped_missing_inputs")
        print("[v96-sdr]", json.dumps(rep), flush=True)
        return rep

    pair_name, pa, pb, wa, wb = chosen
    df_a = _sdr_load_scores(pa, "sa")
    df_b = _sdr_load_scores(pb, "sb")
    merged = df_a.merge(df_b, on=["molecule_id", "smiles"], how="inner", validate="one_to_one")
    score_maps: Dict[str, Dict[str, float]] = {}
    for mid, grp in merged.groupby("molecule_id", sort=False):
        if len(grp) < min_covered:
            continue
        za = _sdr_zscore(grp["sa"])
        zb = _sdr_zscore(grp["sb"])
        sc = (wa * za + wb * zb) - float(lam) * np.abs(za - zb)
        score_maps[str(mid)] = dict(zip(grp["smiles"], sc.astype(float)))

    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    col = "smiles" if "smiles" in sub.columns else "predicted_smiles"
    new_preds: List[str] = []
    eligible = changed = moved = r1_changes = 0

    for mid, raw in zip(sub["molecule_id"].astype(str), sub[col]):
        sep = ";" if ";" in raw else " "
        cands = [s for s in raw.split(sep) if s]
        if not cands or mid not in score_maps or len(set(cands)) != len(cands):
            new_preds.append(raw)
            continue
        smap = score_maps[mid]
        stop = min(25, len(cands))
        cov_slots = [i for i in range(1, stop) if cands[i] in smap]
        if len(cov_slots) < min_covered:
            new_preds.append(raw)
            continue
        eligible += 1
        fsc = {cands[i]: -math.log(i + 1) + float(blend) * float(smap[cands[i]]) for i in cov_slots}
        ranked = sorted([cands[i] for i in cov_slots], key=lambda s: -fsc[s])
        reordered = list(cands)
        for i, s in zip(cov_slots, ranked):
            reordered[i] = s
        old_pos = {s: i for i, s in enumerate(cands)}
        if max((abs(i - old_pos[s]) for i, s in enumerate(reordered)), default=0) > max_shift:
            new_preds.append(raw)
            continue
        assert reordered[0] == cands[0] and len(reordered) == len(cands) and Counter(reordered) == Counter(cands)
        assert reordered[25:] == cands[25:]
        if reordered != cands:
            changed += 1
            moved += sum(a != b for a, b in zip(cands, reordered))
            r1_changes += int(cands[0] != reordered[0])
            new_preds.append(sep.join(reordered))
        else:
            new_preds.append(raw)

    assert r1_changes == 0 and len(new_preds) == len(sub)
    shutil.copy2(sub_path, work / "submission_before_sdr.csv")
    if changed > 0:
        sub[col] = new_preds
        tmp = work / "submission_sdr.tmp.csv"
        sub.to_csv(tmp, index=False)
        chk = pd.read_csv(tmp, dtype=str, keep_default_na=False)
        assert chk.equals(sub)
        os.replace(tmp, sub_path)

    audit = dict(
        version="v96-sdr-1.0",
        status="applied",
        pair=pair_name,
        lam=float(lam),
        blend=float(blend),
        max_shift=int(max_shift),
        total_molecules=len(sub),
        scored_molecules=len(score_maps),
        eligible_molecules=eligible,
        reranked_molecules=changed,
        moved_candidates=moved,
        rank1_changes=r1_changes,
        seconds=round(time.time() - t0, 1),
    )
    (work / "sdr_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print("[v96-sdr]", json.dumps(audit), flush=True)
    return audit
