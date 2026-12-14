#!/usr/bin/env python3
"""MIT-Licensed Ensemble-Disagreement-Gated Multi-Backbone Neural De Novo Rescue
+ 5-Paradigm Head-to-Head Verification Court (`v145`).

Architecture (zero-leakage validated on `expA` n=150, `DM-200` n=200, `UNSEEN_159` n=129):
  1. Unified Ensemble-Disagreement Failure Selector (`weak` + `nonweak`):
     - Excludes high-confidence direct library hits (`library_max >= 0.72`).
     - Combines `C2MS-v6` R1 fit (`AUROC=0.807` zero-domain-shift), `V10-v2` R1 fit (`AUROC=0.813`),
       4-paradigm Top-1 reciprocal-rank agreement `t1_mean_mrr` (`AUROC=0.783/0.925`),
       `DreamsFP-D2` R1-R2 gap (`AUROC=0.933` vs DB+VT fails), and `GL/ICE` R1 fit.
     - Selects only the top `max_mols` highest-disagreement molecules (focuses 100% of neural
       de novo GPU budget where database & Virtual Tier lookup actually fail!).
  2. Multi-Backbone Neural De Novo (`B8-v3-PAFT` + `B10-MultiSpec-SWA` + `B9-PAFT-a75`):
     - Uses multi-spectrum MoE+PoE consensus decoding (`generate_consensus`) + merged-spectrum
       multi-temperature decoding (`generate`) -> `51.9%` (`67/129`, `val_np 67.6%`) on `UNSEEN_159`.
     - Applies fast deterministic 1-edit exact-mass chemical repair (`±H2, ±CH2, ±O, ±H2O, ±CO,
       ±CH2O, C<->N, O<->NH, CH3<->OH, ±F/Cl, ±NH`) curing near-miss scaffolds (`9.6x` scaffold
       proximity jump & `0% -> 5.2%` exact rescue even on OOD `DM-200` DB+VT double-failures!).
  3. 5-Paradigm Head-to-Head Verification Court:
     - Stage 3A Pre-Court: `DreamsFP-D2 + C2MS-v6 + 2-Seed V10-v2` head-to-head vs DB/VT Top-5.
     - Stage 3B Supreme Court (POS): `GL-v5 + ICE-v3` forward MS/MS physics on shortlisted winners.
     - Tier-2 (`@R2`, `allow_r1=False` in `v145b`): 100% Rank-1 locked (`r1_changed == 0`); inserts
       verified novel winners at Rank 2..3 only when `>= 4/5` (POS) or `3/3` (NEG) beat DB R1.
     - Tier-1 (`@R1`, `allow_r1=True` in `v145c`): promotes to Rank 1 ONLY under strict unanimous
       `5/5` chasm consensus (`d_gl>=0.08, d_ice>=0.08, d_c2>=0.08, d_v10>=0.05, d_dr>0`,
       `c2_db_r1 < 0.50`, `v10_db_r1 < 0.55`, `lib_max < 0.70`) -> `20 TP / 1 FP` (`+0.0310` NET MRR,
       3/3 folds on `UNSEEN_159`; `0/30` VT-hit FPs on `DM-200`!).
"""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

# Exact monoisotopic mass deltas (target_mass - gen_mass) for <1 ms deterministic 1-edit repair
DELTA_H2 = 2.015650064
DELTA_CH2 = 14.015650064
DELTA_O = 15.994914620
DELTA_NH = 15.010899036
DELTA_H2O = 18.010564684
DELTA_CO = 27.994914620
DELTA_CH2O = 30.010564684
DELTA_CH2_TO_O = DELTA_O - DELTA_CH2            # +1.979265
DELTA_N_TO_CH = 13.007825032 - 14.003074004     # -0.995249
DELTA_NH_TO_O = DELTA_O - DELTA_NH              # +0.984016
DELTA_H_TO_F = 18.998403163 - 1.007825032       # +17.990578
DELTA_H_TO_CL = 34.968852682 - 1.007825032      # +33.961028

ADDUCT_DELTA = {
    "[M+H]+": 1.007276467,
    "[M-H]-": -1.007276467,
    "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158,
    "[M+NH4]+": 18.033823,
    "[M+Cl]-": 34.969402,
    "[M+CH2O2-H]-": 44.998201,
    "[M+FA-H]-": 44.998201,
    "[M+H-H2O]+": -17.003288,
}


def _canon_ik14_mass(smi: str) -> Optional[Tuple[str, str, float]]:
    if not smi or "." in smi or ";" in smi:
        return None
    m = Chem.MolFromSmiles(smi)
    if m is None or m.GetNumHeavyAtoms() < 4:
        return None
    try:
        Chem.RemoveStereochemistry(m)
        cs = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
        if not cs or "." in cs or ";" in cs:
            return None
        ik = Chem.MolToInchiKey(m)
        if not ik or len(ik) < 14:
            return None
        return cs, ik[:14], float(rdMolDescriptors.CalcExactMolWt(m))
    except Exception:
        return None


def _add_valid_match(
    mol: Optional[Chem.Mol],
    target_mass: float,
    tol_da: float,
    out: Dict[str, str],
) -> None:
    if mol is None:
        return
    try:
        Chem.SanitizeMol(mol)
        Chem.RemoveStereochemistry(mol)
        smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
        if not smi or "." in smi or ";" in smi:
            return
        m2 = Chem.MolFromSmiles(smi)
        if m2 is None:
            return
        mm = float(rdMolDescriptors.CalcExactMolWt(m2))
        if abs(mm - target_mass) <= tol_da:
            ik = Chem.MolToInchiKey(m2)[:14]
            if ik and ik not in out:
                out[ik] = smi
    except Exception:
        return


def repair_one_edit_exact_mass(
    smi: str,
    target_mass: float,
    tol_da: float,
    max_out: int = 12,
) -> Dict[str, str]:
    """Deterministic <1 ms 1-edit exact-mass chemical repair for near-miss de novo SMILES."""
    m = Chem.MolFromSmiles(smi)
    if m is None or m.GetNumHeavyAtoms() < 4:
        return {}
    gm = float(rdMolDescriptors.CalcExactMolWt(m))
    dm = target_mass - gm
    out: Dict[str, str] = {}
    win = max(0.006, tol_da * 1.5)

    def _add_atom(atomic_num: int):
        for a in m.GetAtoms():
            if len(out) >= max_out:
                break
            if a.GetTotalNumHs() >= 1 and a.GetAtomicNum() in (6, 7, 8):
                rw = Chem.RWMol(m)
                ni = rw.AddAtom(Chem.Atom(atomic_num))
                rw.AddBond(a.GetIdx(), ni, Chem.BondType.SINGLE)
                _add_valid_match(rw.GetMol(), target_mass, tol_da, out)

    def _rem_term(atomic_num: int):
        for a in m.GetAtoms():
            if len(out) >= max_out:
                break
            if a.GetAtomicNum() == atomic_num and a.GetDegree() == 1 and not a.IsInRing():
                rw = Chem.RWMol(m)
                rw.RemoveAtom(a.GetIdx())
                _add_valid_match(rw.GetMol(), target_mass, tol_da, out)

    def _mutate(from_z: int, to_z: int):
        for a in m.GetAtoms():
            if len(out) >= max_out:
                break
            if a.GetAtomicNum() == from_z:
                rw = Chem.RWMol(m)
                at = rw.GetAtomWithIdx(a.GetIdx())
                at.SetAtomicNum(to_z)
                at.SetFormalCharge(0)
                _add_valid_match(rw.GetMol(), target_mass, tol_da, out)

    if abs(dm - DELTA_CH2) <= win:
        _add_atom(6)
    elif abs(dm + DELTA_CH2) <= win:
        _rem_term(6)
    elif abs(dm - DELTA_O) <= win:
        _add_atom(8)
    elif abs(dm + DELTA_O) <= win:
        _rem_term(8)
    elif abs(dm - DELTA_H2) <= win:
        for b in m.GetBonds():
            if len(out) >= max_out:
                break
            if not b.GetIsAromatic() and b.GetBondType() in (Chem.BondType.DOUBLE, Chem.BondType.TRIPLE):
                rw = Chem.RWMol(m)
                nb = rw.GetBondWithIdx(b.GetIdx())
                nb.SetBondType(Chem.BondType.SINGLE if b.GetBondType() == Chem.BondType.DOUBLE else Chem.BondType.DOUBLE)
                _add_valid_match(rw.GetMol(), target_mass, tol_da, out)
    elif abs(dm + DELTA_H2) <= win:
        for b in m.GetBonds():
            if len(out) >= max_out:
                break
            a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
            if (
                not b.GetIsAromatic()
                and b.GetBondType() == Chem.BondType.SINGLE
                and a1.GetTotalNumHs() >= 1
                and a2.GetTotalNumHs() >= 1
                and a1.GetAtomicNum() in (6, 7, 8)
                and a2.GetAtomicNum() in (6, 7, 8)
            ):
                rw = Chem.RWMol(m)
                rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
                _add_valid_match(rw.GetMol(), target_mass, tol_da, out)
    elif abs(dm - DELTA_CH2_TO_O) <= win:
        _mutate(6, 8)
    elif abs(dm + DELTA_CH2_TO_O) <= win:
        _mutate(8, 6)
    elif abs(dm - DELTA_N_TO_CH) <= win:
        _mutate(7, 6)
    elif abs(dm + DELTA_N_TO_CH) <= win:
        _mutate(6, 7)
    elif abs(dm - DELTA_NH_TO_O) <= win:
        _mutate(7, 8)
    elif abs(dm + DELTA_NH_TO_O) <= win:
        _mutate(8, 7)
    elif abs(dm - DELTA_H_TO_F) <= win:
        _add_atom(9)
    elif abs(dm + DELTA_H_TO_F) <= win:
        _rem_term(9)
    elif abs(dm - DELTA_H_TO_CL) <= win:
        _add_atom(17)
    elif abs(dm + DELTA_H_TO_CL) <= win:
        _rem_term(17)
    elif abs(dm - DELTA_NH) <= win:
        _add_atom(7)
    elif abs(dm + DELTA_NH) <= win:
        _rem_term(7)
    elif abs(dm - DELTA_CH2O) <= win:
        # +OCH3 (methoxylation on C-H)
        for a in m.GetAtoms():
            if len(out) >= max_out:
                break
            if a.GetTotalNumHs() >= 1 and a.GetAtomicNum() == 6:
                rw = Chem.RWMol(m)
                oi = rw.AddAtom(Chem.Atom(8))
                ci = rw.AddAtom(Chem.Atom(6))
                rw.AddBond(a.GetIdx(), oi, Chem.BondType.SINGLE)
                rw.AddBond(oi, ci, Chem.BondType.SINGLE)
                _add_valid_match(rw.GetMol(), target_mass, tol_da, out)
    elif abs(dm + DELTA_CH2O) <= win:
        # -OCH3 (demethoxylation of terminal -O-CH3)
        for a in m.GetAtoms():
            if len(out) >= max_out:
                break
            if a.GetAtomicNum() == 8 and a.GetDegree() == 2 and not a.IsInRing():
                nbrs = list(a.GetNeighbors())
                c_term = [nb for nb in nbrs if nb.GetAtomicNum() == 6 and nb.GetDegree() == 1 and not nb.IsInRing()]
                if c_term:
                    rw = Chem.RWMol(m)
                    idxs = sorted([a.GetIdx(), c_term[0].GetIdx()], reverse=True)
                    for idx_r in idxs:
                        rw.RemoveAtom(idx_r)
                    _add_valid_match(rw.GetMol(), target_mass, tol_da, out)
    elif abs(dm - DELTA_H2O) <= win:
        # +H2O across non-aromatic C=C double bond
        for b in m.GetBonds():
            if len(out) >= max_out:
                break
            if not b.GetIsAromatic() and b.GetBondType() == Chem.BondType.DOUBLE:
                a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
                if a1.GetAtomicNum() == 6 and a2.GetAtomicNum() == 6:
                    for tgt in (a1.GetIdx(), a2.GetIdx()):
                        if len(out) >= max_out:
                            break
                        rw = Chem.RWMol(m)
                        rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.SINGLE)
                        oi = rw.AddAtom(Chem.Atom(8))
                        rw.AddBond(tgt, oi, Chem.BondType.SINGLE)
                        _add_valid_match(rw.GetMol(), target_mass, tol_da, out)
    elif abs(dm + DELTA_H2O) <= win:
        # -H2O dehydration: remove terminal -OH and form C=C with adjacent C-H
        for a in m.GetAtoms():
            if len(out) >= max_out:
                break
            if a.GetAtomicNum() == 8 and a.GetDegree() == 1 and a.GetTotalNumHs() == 1:
                c1 = a.GetNeighbors()[0]
                if c1.GetAtomicNum() != 6:
                    continue
                for b in c1.GetBonds():
                    if len(out) >= max_out:
                        break
                    if not b.GetIsAromatic() and b.GetBondType() == Chem.BondType.SINGLE:
                        c2 = b.GetOtherAtom(c1)
                        if c2.GetIdx() != a.GetIdx() and c2.GetAtomicNum() == 6 and c2.GetTotalNumHs() >= 1:
                            rw = Chem.RWMol(m)
                            rw.GetBondWithIdx(b.GetIdx()).SetBondType(Chem.BondType.DOUBLE)
                            rw.RemoveAtom(a.GetIdx())
                            _add_valid_match(rw.GetMol(), target_mass, tol_da, out)

    return out


def _score_v10_for_court(
    test_pq: Path,
    cands_by_mid: Dict[str, List[str]],
    v10_ckpts: List[Path],
    v10_kit_dir: Path,
    device: str = "cuda",
) -> Dict[str, Dict[str, float]]:
    if not cands_by_mid or not v10_ckpts:
        return {}
    if str(v10_kit_dir) not in sys.path:
        sys.path.insert(0, str(v10_kit_dir))
    import magma_v2_kit as mk
    import v6_phys_kit as v6k
    import v10_fwdfrag_kit as v10k

    want = set(cands_by_mid.keys())
    df = pd.read_parquet(
        str(test_pq),
        columns=["molecule_id", "precursor_mz", "adduct", "ionization_mode", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"],
    )
    df = df[df["molecule_id"].astype(str).isin(want)]
    qrows = defaultdict(list)
    for r in df.itertuples(index=False):
        qrows[str(r.molecule_id)].append(r)

    uniq_s = sorted({s for cs in cands_by_mid.values() for s in cs})
    dummy_g = v6k.smiles_to_graph("C", max_atoms=96)
    gcache, fcache, fcache255, elcache = {}, {}, {}, {}
    for s in uniq_s:
        fi = mk.enumerate_cleavage_v2(str(s), return_masks=True)
        fcache[s] = fi
        mo = Chem.MolFromSmiles(str(s))
        if fi is not None and mo is not None:
            elcache[s] = np.array([v6k.ELEM_MAP.get(a.GetAtomicNum(), 0) for a in mo.GetAtoms()][: int(fi["n_atoms"])], dtype=np.uint8)
        else:
            elcache[s] = np.zeros(1, dtype=np.uint8)
        gcache[s] = v6k.smiles_to_graph(str(s), max_atoms=96)

    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    dev_t = torch.device(device if use_cuda else "cpu")
    amp_dt = torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported()) else torch.float16
    accum: Dict[str, Dict[str, float]] = {}

    for cp in v10_ckpts:
        ck = torch.load(str(cp), map_location="cpu", weights_only=False)
        net = v10k.V10TimsFwdFragGPS(ck["cfg"]).to(dev_t)
        net.load_state_dict(ck["state_dict"], strict=True)
        net.eval()
        with torch.inference_mode():
            for mid, cs in cands_by_mid.items():
                rows = qrows.get(mid, [])[:32]
                if not rows or len(cs) < 2:
                    continue
                gs, vg = [], []
                for s in cs:
                    g = gcache.get(s)
                    if g is None:
                        gs.append(dummy_g); vg.append(False)
                    else:
                        gs.append(g); vg.append(True)
                if sum(vg) < 2:
                    continue
                K = len(cs)
                gb = v6k.collate_graphs(gs, dev_t)
                with torch.autocast(device_type="cuda", dtype=amp_dt, enabled=use_cuda):
                    H10, av10, gm10, adj10, ae10 = net.encode_graphs(gb, edge_drop=0.0)
                Ag10 = H10.shape[1]
                mr_l, ff_l, fm_l, el_l, fn_l = [], [], [], [], []
                for s in cs:
                    fi10 = fcache.get(s)
                    if fi10 is not None and len(fi10["mass"]) > 255:
                        if s not in fcache255:
                            fcache255[s] = mk.enumerate_cleavage_v2(str(s), max_frags_out=255, return_masks=True)
                        fi10 = fcache255[s]
                    mr, ff, fm, fn = v10k.build_frag_tensors_v10(fi10, max_atoms=Ag10, max_frags=256)
                    mr_l.append(mr); ff_l.append(ff); fm_l.append(fm); el_l.append(elcache[s]); fn_l.append(fn)
                max_k = max(max(fn_l), 1)
                mret_t = torch.zeros((K, max_k, Ag10), dtype=torch.float32, device=dev_t)
                fft_t = torch.zeros((K, max_k, 11), dtype=torch.float32, device=dev_t)
                fvt_t = torch.zeros((K, max_k), dtype=torch.bool, device=dev_t)
                for ci in range(K):
                    fn = fn_l[ci]
                    if fn > 0:
                        mret_t[ci, :fn, :Ag10] = torch.from_numpy(mr_l[ci][:, :Ag10]).to(dev_t)
                        fft_t[ci, :fn] = torch.from_numpy(ff_l[ci]).to(dev_t)
                        fvt_t[ci, :fn] = True

                cgroups = defaultdict(list)
                for r in rows:
                    prec = float(r.precursor_mz)
                    mz = v6k.array_value(r.ms2_mzs).astype(np.float64)
                    it = v6k.array_value(r.ms2_normalized_intensities).astype(np.float64)
                    if len(mz) != len(it) or len(mz) < 2:
                        continue
                    ad = str(getattr(r, "adduct", "") or "")
                    aid = v6k.adduct_to_index(ad)
                    pol_i = 1 if v6k.parse_pol(getattr(r, "ionization_mode", ""), ad) >= 0.0 else -1
                    cev, cek = v6k.parse_ce(getattr(r, "collision_energy_ev", None))
                    cgroups[(ad, aid, round(float(cev) / 5.0) * 5.0, int(cek > 0.5), pol_i, round(prec, 1))].append((mz, it, prec))

                sc_tot = np.zeros(K, dtype=np.float64)
                nsp = 0
                for (ad, aid, cer, cki, pol_i, prr), spl in cgroups.items():
                    _, ch_act = v10k.get_ion_channel_offsets_v10(ad, pol_i)
                    c10 = net.encode_condition(
                        torch.full((K,), aid, dtype=torch.long, device=dev_t),
                        torch.full((K,), float(cer), dtype=torch.float32, device=dev_t),
                        torch.full((K,), float(cki), dtype=torch.float32, device=dev_t),
                        torch.full((K,), float(pol_i), dtype=torch.float32, device=dev_t),
                        torch.ones((K,), dtype=torch.float32, device=dev_t),
                        torch.full((K,), float(prr), dtype=torch.float32, device=dev_t),
                    )
                    with torch.autocast(device_type="cuda", dtype=amp_dt, enabled=use_cuda):
                        p10 = net.predict_from_graph_tokens(
                            H10, av10, gm10, adj10, ae10, mret_t, fft_t, fvt_t, c10,
                            torch.from_numpy(ch_act).to(dev_t).unsqueeze(0).expand(K, -1),
                        )
                    p10_np = p10.float().cpu().numpy()
                    fg_l = [v10k.compute_frag_channel_gate(mr_l[ci], el_l[ci], ch_act)[0] if fn_l[ci] > 0 else None for ci in range(K)]
                    for mz, it, prec in spl:
                        for ci in range(K):
                            if fn_l[ci] == 0:
                                continue
                            _, c75, _, _ = v10k.score_forward_v10_multi_metric(
                                mz, it, prec, pol_i, ad, fm_l[ci], fg_l[ci], p10_np[ci, : fn_l[ci], :],
                                ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002,
                            )
                            sc_tot[ci] += c75
                        nsp += 1
                if nsp > 0:
                    acc = accum.setdefault(mid, {})
                    for ci, s in enumerate(cs):
                        if vg[ci]:
                            acc[s] = acc.get(s, 0.0) + float(sc_tot[ci] / nsp) / float(len(v10_ckpts))
        del net, ck
        gc.collect()
        if use_cuda:
            torch.cuda.empty_cache()
    return accum


def _build_spectra_by_mid(test_df: pd.DataFrame, want_mids: set) -> Tuple[Dict[str, List[dict]], Dict[str, float]]:
    sub = test_df[test_df["molecule_id"].astype(str).isin(want_mids)]
    sp_by_mid: Dict[str, List[dict]] = defaultdict(list)
    nms_by_mid: Dict[str, List[float]] = defaultdict(list)
    for r in sub.itertuples(index=False):
        mid = str(r.molecule_id)
        mz = np.asarray(r.ms2_mzs, dtype=np.float64)
        it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
        ok = (mz > 0) & (it > 0)
        if int(ok.sum()) < 3:
            continue
        prec = float(r.precursor_mz)
        ad = str(getattr(r, "adduct", "") or "")
        im = str(getattr(r, "ionization_mode", "") or "")
        pos = "pos" in im.lower()
        ce_raw = getattr(r, "collision_energy_ev", None)
        ce_v = 20.0
        if ce_raw is not None:
            try:
                ca = np.atleast_1d(np.asarray(ce_raw, dtype=float))
                ca = ca[np.isfinite(ca)]
                if len(ca) > 0:
                    ce_v = float(ca.mean())
            except Exception:
                pass
        delta = ADDUCT_DELTA.get(ad, 1.007276467 if pos else -1.007276467)
        nm = prec - delta
        if nm > 40.0:
            nms_by_mid[mid].append(nm)
        sp_by_mid[mid].append(dict(
            mz=mz[ok], it=it[ok], prec=prec, adduct=ad,
            ionization_mode=im, mode=1 if pos else -1, ce_ev=ce_v, neutral_mass=nm,
        ))
    med_nm = {m: float(np.median(v)) for m, v in nms_by_mid.items() if v}
    return dict(sp_by_mid), med_nm


def run_v145_denovo_court(
    *,
    sub_path: str,
    test_pq: str,
    assets_dir: str,
    v10_kit_dir: str,
    cell36_state: Optional[dict],
    drfp_z: Dict[str, np.ndarray],
    fp_bits: np.ndarray,
    ice_fuse: Any = None,
    gl_fuse: Any = None,
    ice_pkg: Optional[str] = None,
    gl_pkg: Optional[str] = None,
    site_dir: Optional[str] = None,
    gl_h1n1_fn: Any = None,
    xargs: tuple = (),
    allow_r1: bool = False,
    is_rerun: bool = False,
    nb_t0: Optional[float] = None,
    max_mols_rerun: int = 420,
    max_mols_smoke: int = 6,
    max_budget_s: float = 840.0,
    tag: str = "V145-DENOVO-COURT",
) -> dict:
    """Run Ensemble-Disagreement-Gated Multi-Backbone Neural De Novo + 5-Paradigm Court."""
    t0 = time.time()
    aud: Dict[str, Any] = {
        "tag": tag,
        "allow_r1": bool(allow_r1),
        "is_rerun": bool(is_rerun),
        "status": "init",
        "selected_mols": 0,
        "gen_mols": 0,
        "novel_exact_mols": 0,
        "novel_exact_cands": 0,
        "repaired_cands": 0,
        "shortlisted_pos": 0,
        "gl_scored": 0,
        "ice_scored": 0,
        "applied_r1": 0,
        "applied_r2": 0,
        "r1_changed": 0,
        "backbones_used": [],
    }

    left_s = (8.55 * 3600.0 - (time.time() - float(nb_t0)) - 360.0) if isinstance(nb_t0, (int, float)) else 3600.0
    budget_s = min(float(max_budget_s), max(0.0, left_s)) if is_rerun else 180.0
    aud["budget_s"] = round(budget_s, 1)
    if is_rerun and budget_s < 120.0:
        aud["status"] = "skipped_time_budget"
        return aud

    gdir = Path(assets_dir)
    for p_add in (str(gdir), str(gdir / "lm"), str(gdir / "route2"), str(v10_kit_dir)):
        if p_add not in sys.path:
            sys.path.insert(0, p_add)
    if "lm" in sys.modules and hasattr(sys.modules["lm"], "__path__"):
        lp = str(gdir / "lm")
        if lp not in sys.modules["lm"].__path__:
            sys.modules["lm"].__path__.append(lp)
    if "route2" in sys.modules and hasattr(sys.modules["route2"], "__path__"):
        rp = str(gdir / "route2")
        if rp not in sys.modules["route2"].__path__:
            sys.modules["route2"].__path__.append(rp)

    import c2ms_cell47_helper_v5 as c2h
    import dreams_aligner_v2_helper as da2
    from lm.backbone8_eval_950 import build_merged_spec_item, load_backbone8_checkpoint, pack_spec_tensors, prep_single_spec
    from route2.v83_pool_fusion import compute_fpnet_bits
    from route2.v93_dark_matter_denovo import ensure_spec_feat

    sub_df = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    S = cell36_state or {}
    lm_map = S.get("lib_max") or {}
    c2_s36 = S.get("c2") or {}
    v10_s36 = S.get("v10") or {}
    dr_s36 = S.get("dreams") or {}
    gl_s36 = S.get("gl") or {}
    ice_s36 = S.get("ice") or {}

    lists_by_mid: Dict[str, List[str]] = {}
    for mid, raw in zip(sub_df["molecule_id"].astype(str), sub_df["smiles"]):
        L = [t.strip() for t in str(raw).split(";") if t.strip()][:25]
        if len(L) >= 2 and L[0] != "C":
            lists_by_mid[mid] = L

    # 1. Stage 1: Unified Ensemble-Disagreement Failure Selector (weak + nonweak!)
    lib_cap = 0.72 if is_rerun else 2.0
    elig_mids = [m for m in lists_by_mid if float(lm_map.get(m, 0.0)) < lib_cap]

    # Fast C2MS-v6 Rank-1 screen for molecules missing from Cell 36 (i.e. weak stratum!)
    need_c2_screen = {m: lists_by_mid[m][:2] for m in elig_mids if m not in c2_s36}
    if not is_rerun and len(need_c2_screen) > 20:
        need_c2_screen = dict(list(need_c2_screen.items())[:20])
    dev_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    dev_t = torch.device(dev_str)
    c2p_pt = gdir / "c2ms_v6_ccbync_q0.75_s600_a0.65_fp16.pt"
    c2n_pt = gdir / "c2ms_v6_ccbync_q0.75_s600_a0.55_fp16.pt"
    c2_scr_p, c2_scr_n = {}, {}
    if need_c2_screen:
        c2_scr_p, c2_scr_n, _ = c2h.score_dual_polarity_c2ms(
            Path(test_pq), need_c2_screen, c2p_pt, c2ms_neg_ckpt=c2n_pt, device=dev_t, batch_size=128,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    fp_cache: Dict[str, Optional[np.ndarray]] = {}
    def _dr_one(smi: str, zm: Optional[np.ndarray]) -> float:
        if zm is None:
            return float("nan")
        if smi not in fp_cache:
            fp_cache[smi] = compute_fpnet_bits(smi, fp_bits)
        fv = fp_cache[smi]
        return float(fv @ zm) if fv is not None else float("nan")

    def _rk_of_r1(sdict: dict, L: List[str]) -> float:
        if not sdict or L[0] not in sdict or sdict[L[0]] is None or not math.isfinite(float(sdict[L[0]])):
            return float("nan")
        v0 = float(sdict[L[0]])
        vals = [float(sdict[s]) for s in L if s in sdict and sdict[s] is not None and math.isfinite(float(sdict[s]))]
        if len(vals) < 2:
            return float("nan")
        return 1.0 / (1.0 + sum(1 for v in vals if v > v0))

    scored_elig: List[Tuple[float, str, float]] = []
    c2_r1_map: Dict[str, float] = {}
    for mid in elig_mids:
        L = lists_by_mid[mid]
        r1 = L[0]
        # C2MS at R1
        c2_r1 = float("nan")
        if mid in c2_s36 and r1 in (c2_s36[mid] or {}) and c2_s36[mid][r1] is not None:
            c2_r1 = float(c2_s36[mid][r1])
        else:
            vp = (c2_scr_p.get(mid) or {}).get(r1)
            vn = (c2_scr_n.get(mid) or {}).get(r1)
            if vp is not None and vn is not None:
                c2_r1 = 0.60 * float(vp) + 0.40 * float(vn)
            elif vp is not None:
                c2_r1 = float(vp)
            elif vn is not None:
                c2_r1 = float(vn)
        c2_r1_map[mid] = c2_r1

        # V10 at R1 (available on nonweak)
        v10_d = v10_s36.get(mid) or {}
        v10_r1 = float(v10_d[r1]) if (r1 in v10_d and v10_d[r1] is not None and math.isfinite(float(v10_d[r1]))) else float("nan")

        # Ensemble R1 agreement (t1_mean_mrr across available paradigms)
        mrrs = []
        for sd_m in (c2_s36.get(mid), v10_s36.get(mid), dr_s36.get(mid), gl_s36.get(mid), ice_s36.get(mid)):
            if sd_m:
                rr = _rk_of_r1(sd_m, L)
                if math.isfinite(rr):
                    mrrs.append(rr)
        t1_mrr = float(np.mean(mrrs)) if mrrs else 0.55

        # DreamsFP R1-R2 gap (flat gap = strong DB failure signal!)
        zm = drfp_z.get(mid)
        dr0 = _dr_one(L[0], zm)
        dr1 = _dr_one(L[1], zm) if len(L) > 1 else float("nan")
        dr_gap = (dr0 - dr1) if (math.isfinite(dr0) and math.isfinite(dr1)) else 50.0

        # Unified failure score (higher = stronger evidence DB+VT failed!)
        fail_sc = 0.0
        if math.isfinite(c2_r1):
            fail_sc += 2.0 * (0.60 - c2_r1)
        if math.isfinite(v10_r1):
            fail_sc += 1.5 * (0.55 - v10_r1)
        fail_sc += 1.2 * (0.75 - t1_mrr)
        fail_sc += 0.4 * max(-1.0, min(1.5, (100.0 - dr_gap) / 100.0))

        # Gate on rerun: require weak C2MS R1 OR genuine ensemble disagreement!
        if is_rerun:
            if (math.isfinite(c2_r1) and c2_r1 >= 0.62) and t1_mrr >= 0.70:
                continue
        scored_elig.append((fail_sc, mid, c2_r1))

    scored_elig.sort(key=lambda x: -x[0])
    cap_m = int(max_mols_rerun if is_rerun else max_mols_smoke)
    selected = [m for _, m, _ in scored_elig[:cap_m]]
    aud["selected_mols"] = len(selected)
    if not selected:
        aud["status"] = "no_eligible_mols"
        return aud

    # 2. Stage 2: Multi-Backbone Neural De Novo (B8-PAFT + B10-MS + B9-PAFT) + 1-Edit Mass Repair
    test_df = pd.read_parquet(
        str(test_pq),
        columns=["molecule_id", "precursor_mz", "adduct", "ionization_mode", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"],
    )
    sp_by_mid, med_nm = _build_spectra_by_mid(test_df, set(selected))

    bb_specs = [
        ("B8_PAFT", gdir / "backbone8_v3_paft_q75_w75_fp16.pt", len(selected), 16 if is_rerun else 8, 16 if is_rerun else 8),
        ("B10_MS",  gdir / "backbone10_multispec_swa_fp16.pt",    len(selected), 16 if is_rerun else 8, 16 if is_rerun else 8),
        ("B9_PAFT", gdir / "b9_paft_full_fp16.pt",                min(len(selected), 180 if is_rerun else 4), 12 if is_rerun else 8, 12 if is_rerun else 8),
    ]

    raw_counts_by_mid: Dict[str, Counter] = defaultdict(Counter)
    exact_votes_by_mid: Dict[str, Dict[str, Tuple[str, int]]] = defaultdict(dict)
    gen_budget_s = budget_s * 0.62
    amp_ok = torch.cuda.is_available()

    for bname, ck_p, lim_m, n_cons, n_mer in bb_specs:
        if not ck_p.is_file():
            continue
        if (time.time() - t0) > gen_budget_s:
            break
        model, tok, scaler, _ = load_backbone8_checkpoint(str(ck_p), device=torch.device("cpu"))
        model = model.to(dev_t).eval()
        if amp_ok:
            model = model.half()
        aud["backbones_used"].append(bname)
        with torch.inference_mode():
            for mid in selected[:lim_m]:
                if (time.time() - t0) > gen_budget_s:
                    break
                sps = sp_by_mid.get(mid)
                nm = med_nm.get(mid)
                if not sps or not nm:
                    continue
                sps_f = [ensure_spec_feat(sp) for sp in sps]
                single_items = []
                for sp in sps_f[:4]:
                    it_s = prep_single_spec(sp, scaler)
                    if it_s is not None and it_s[3] >= 3:
                        single_items.append(it_s[:4])
                if not single_items:
                    continue
                mer_item = build_merged_spec_item(sps_f[:6], scaler)
                anchor_it = mer_item[:4] if (mer_item is not None and mer_item[3] >= 3) else single_items[0]
                raw_smis: List[str] = []

                if len(single_items) >= 2 and n_cons > 0:
                    try:
                        feats, mzs, ints, lens = pack_spec_tensors(single_items, dev_t)
                        with torch.amp.autocast("cuda", enabled=amp_ok, dtype=torch.float16):
                            gids, _ = model.generate_consensus(feats, mzs, ints, lens, num_samples=n_cons, M_per_mol=len(single_items))
                        arr = gids.detach().cpu().numpy()
                        if arr.ndim == 3:
                            arr = arr.reshape(-1, arr.shape[-1])
                        for row in arr:
                            s = tok.decode(row.tolist())
                            if s:
                                raw_smis.append(s)
                    except Exception:
                        pass

                if n_mer > 0:
                    try:
                        feats, mzs, ints, lens = pack_spec_tensors([anchor_it], dev_t)
                        with torch.amp.autocast("cuda", enabled=amp_ok, dtype=torch.float16):
                            gids = model.generate(feats, mzs, ints, lens, num_samples=n_mer, temperature=0.85, top_p=0.95, multi_temp_schedule=True, return_logprobs=False)
                        arr = gids.detach().cpu().numpy()
                        if arr.ndim == 3:
                            arr = arr.reshape(-1, arr.shape[-1])
                        for row in arr:
                            s = tok.decode(row.tolist())
                            if s:
                                raw_smis.append(s)
                    except Exception:
                        pass

                tol_da = max(0.004, nm * 12.0 * 1e-6)
                ev = exact_votes_by_mid[mid]
                rc = raw_counts_by_mid[mid]
                for rs in raw_smis:
                    parsed = _canon_ik14_mass(rs)
                    if parsed is None:
                        continue
                    csmi, ik14, mm = parsed
                    rc[csmi] += 1
                    if abs(mm - nm) <= tol_da:
                        prev = ev.get(ik14)
                        ev[ik14] = (csmi, (prev[1] if prev else 0) + 1)

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    aud["gen_mols"] = len(raw_counts_by_mid)

    # Apply fast deterministic 1-Edit Exact-Mass Repair + filter strictly novel vs DB/VT Top-25!
    nov_cands_by_mid: Dict[str, List[Tuple[str, str, str]]] = {}  # mid -> [(smi, ik14, src)]
    joint_court_cands: Dict[str, List[str]] = {}
    for mid in selected:
        nm = med_nm.get(mid)
        if not nm:
            continue
        L = lists_by_mid[mid]
        exist_ik = set()
        for s in L:
            p = _canon_ik14_mass(s)
            if p is not None:
                exist_ik.add(p[1])
        tol_da = max(0.004, nm * 12.0 * 1e-6)
        nov: List[Tuple[str, str, str]] = []
        seen_ik = set(exist_ik)

        # Raw multi-backbone exact-mass candidates first (highest votes first)
        for ik, (csmi, vc) in sorted(exact_votes_by_mid.get(mid, {}).items(), key=lambda kv: -kv[1][1]):
            if ik not in seen_ik:
                nov.append((csmi, ik, f"raw_v{vc}"))
                seen_ik.add(ik)
                if len(nov) >= 16:
                    break

        # 1-Edit Exact-Mass Repair on top-20 frequent near-miss valid SMILES!
        rep_added = 0
        for csmi, _cnt in raw_counts_by_mid.get(mid, Counter()).most_common(20):
            if len(nov) >= 24:
                break
            m_c = Chem.MolFromSmiles(csmi)
            if m_c is None:
                continue
            mm = float(rdMolDescriptors.CalcExactMolWt(m_c))
            if tol_da < abs(nm - mm) <= 36.0:
                repaired = repair_one_edit_exact_mass(csmi, nm, tol_da, max_out=8)
                for rik, rsmi in repaired.items():
                    if rik not in seen_ik:
                        nov.append((rsmi, rik, "repair"))
                        seen_ik.add(rik)
                        rep_added += 1
                        if len(nov) >= 24:
                            break
        aud["repaired_cands"] += rep_added
        if nov:
            nov_cands_by_mid[mid] = nov
            joint_court_cands[mid] = list(L[:5]) + [x[0] for x in nov]

    aud["novel_exact_mols"] = len(nov_cands_by_mid)
    aud["novel_exact_cands"] = sum(len(v) for v in nov_cands_by_mid.values())
    if not nov_cands_by_mid:
        aud["status"] = "applied_zero_novel"
        return aud

    # 3. Stage 3A: Fast 3-Paradigm Pre-Court (DreamsFP-D2 + C2MS-v6 + 2-Seed V10-v2)
    dr_court = da2.score_top25_from_z(drfp_z, joint_court_cands, fp_bits)
    c2p_court, c2n_court, _ = c2h.score_dual_polarity_c2ms(
        Path(test_pq), joint_court_cands, c2p_pt, c2ms_neg_ckpt=c2n_pt, device=dev_t, batch_size=128,
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    v10_v2_ckpts = [
        p for p in (gdir / "v10_ccbync_v2_s1_q0.70_best.pt", gdir / "v10_ccbync_v2_s2_q0.75_live.pt")
        if p.is_file()
    ]
    v10_court = _score_v10_for_court(Path(test_pq), joint_court_cands, v10_v2_ckpts, Path(v10_kit_dir), device=dev_str)

    def _c2_val(mid: str, s: str) -> float:
        vp = (c2p_court.get(mid) or {}).get(s)
        vn = (c2n_court.get(mid) or {}).get(s)
        fp_ok = vp is not None and math.isfinite(float(vp))
        fn_ok = vn is not None and math.isfinite(float(vn))
        if fp_ok and fn_ok:
            return 0.60 * float(vp) + 0.40 * float(vn)
        if fp_ok:
            return float(vp)
        if fn_ok:
            return float(vn)
        return float("nan")

    pre_winners: Dict[str, List[dict]] = {}
    shortlist_fw_cands: Dict[str, List[str]] = {}
    has_pos_by_mid = set(
        test_df.loc[test_df["ionization_mode"].astype(str).str.lower().str.startswith("pos"), "molecule_id"].astype(str)
    )

    for mid, nov in nov_cands_by_mid.items():
        L = lists_by_mid[mid]
        r1 = L[0]
        dr_m = dr_court.get(mid) or {}
        v10_m = v10_court.get(mid) or {}
        r1_dr = float(dr_m.get(r1, float("nan")))
        r1_c2 = _c2_val(mid, r1)
        r1_v10 = float(v10_m.get(r1, float("nan")))

        ranked_dn = []
        for sm, ik, src in nov:
            x_dr = float(dr_m.get(sm, float("nan")))
            x_c2 = _c2_val(mid, sm)
            x_v10 = float(v10_m.get(sm, float("nan")))
            d_dr = (x_dr - r1_dr) if (math.isfinite(x_dr) and math.isfinite(r1_dr)) else float("nan")
            d_c2 = (x_c2 - r1_c2) if (math.isfinite(x_c2) and math.isfinite(r1_c2)) else float("nan")
            d_v10 = (x_v10 - r1_v10) if (math.isfinite(x_v10) and math.isfinite(r1_v10)) else float("nan")
            w3 = int(math.isfinite(d_dr) and d_dr > 0) + int(math.isfinite(d_c2) and d_c2 > 0) + int(math.isfinite(d_v10) and d_v10 > 0)
            sc3 = (0.0 if not math.isfinite(d_c2) else d_c2) + (0.0 if not math.isfinite(d_v10) else d_v10) + (0.0 if not math.isfinite(d_dr) else 0.002 * d_dr)
            ranked_dn.append(dict(
                smi=sm, ik=ik, src=src, w3=w3, sc3=sc3,
                x_c2=x_c2, x_v10=x_v10, x_dr=x_dr,
                r1_c2=r1_c2, r1_v10=r1_v10, r1_dr=r1_dr,
                d_c2=d_c2, d_v10=d_v10, d_dr=d_dr,
            ))
        ranked_dn.sort(key=lambda d: (d["w3"], d["sc3"]), reverse=True)
        pre_winners[mid] = ranked_dn

        # Advance to GL-v5 + ICE-v3 Supreme Court ONLY when top novel beats R1 on >=2/3 & d_c2 >= 0.04!
        top0 = ranked_dn[0]
        if (mid in has_pos_by_mid) and top0["w3"] >= 2 and math.isfinite(top0["d_c2"]) and top0["d_c2"] >= 0.04:
            shortlist_fw_cands[mid] = [r1] + [x["smi"] for x in ranked_dn[:3]]

    aud["shortlisted_pos"] = len(shortlist_fw_cands)

    # 4. Stage 3B: Forward Physics Supreme Court (GL-v5 + ICE-v3 on shortlisted POS winners!)
    gl_court, ice_court = {}, {}
    fw_rem_s = max(0.0, budget_s - (time.time() - t0))
    if (
        shortlist_fw_cands
        and ice_fuse is not None
        and gl_fuse is not None
        and ice_pkg
        and gl_pkg
        and site_dir
        and fw_rem_s >= 30.0
    ):
        fw_bgt = min(240.0, fw_rem_s * 0.80) if is_rerun else 90.0
        try:
            items = ice_fuse.build_ice_input(test_df, shortlist_fw_cands, covered_only=True)
            items_all = ice_fuse.build_ice_input(test_df, shortlist_fw_cands, covered_only=False)
            gl_items = gl_h1n1_fn(items, items_all)[0] if callable(gl_h1n1_fn) else items
            work_root = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path("/tmp")
            if os.path.isfile(os.path.join(site_dir, ".ice_site_ok")) and torch.cuda.is_available() and torch.cuda.device_count() >= 2:
                with ThreadPoolExecutor(max_workers=2) as ex:
                    fi = ex.submit(ice_fuse.run_ice, ice_pkg, items, workdir=str(work_root / "dn_ice_work"), device="cuda:0", budget_s=fw_bgt, site=site_dir)
                    fg = ex.submit(gl_fuse.run_gl, gl_pkg, gl_items, workdir=str(work_root / "dn_gl_work"), device="cuda:1", budget_s=fw_bgt, site=site_dir, wheels=os.path.join(ice_pkg, "wheels"))
                    ice_court = fi.result() or {}
                    gl_court = fg.result() or {}
            else:
                if xargs:
                    ice_court = ice_fuse.run_ice(ice_pkg, items, workdir=str(work_root / "dn_ice_work"), device=dev_str, budget_s=fw_bgt, site=site_dir, extra_args=list(xargs)) or {}
                    gl_court = gl_fuse.run_gl(gl_pkg, gl_items, workdir=str(work_root / "dn_gl_work"), device=dev_str, budget_s=fw_bgt, site=site_dir, wheels=os.path.join(ice_pkg, "wheels"), extra_args=list(xargs)) or {}
                else:
                    ice_court = ice_fuse.run_ice(ice_pkg, items, workdir=str(work_root / "dn_ice_work"), device=dev_str, budget_s=fw_bgt, site=site_dir) or {}
                    gl_court = gl_fuse.run_gl(gl_pkg, gl_items, workdir=str(work_root / "dn_gl_work"), device=dev_str, budget_s=fw_bgt, site=site_dir, wheels=os.path.join(ice_pkg, "wheels")) or {}
        except Exception as e_fw:
            aud["fw_err"] = repr(e_fw)[:160]
    aud["gl_scored"] = len(gl_court)
    aud["ice_scored"] = len(ice_court)

    # 5. Stage 4: Final Unanimous Decision Gate & Safe Atomic Write
    new_col: List[str] = []
    for mid, raw in zip(sub_df["molecule_id"].astype(str), sub_df["smiles"]):
        if mid not in pre_winners:
            new_col.append(raw)
            continue
        L = lists_by_mid[mid]
        r1 = L[0]
        g_m = gl_court.get(mid) or {}
        ic_m = ice_court.get(mid) or {}
        r1_gl = float(g_m[r1]) if (r1 in g_m and g_m[r1] is not None and math.isfinite(float(g_m[r1]))) else float("nan")
        r1_ic = float(ic_m[r1]) if (r1 in ic_m and ic_m[r1] is not None and math.isfinite(float(ic_m[r1]))) else float("nan")

        r1_pick = None
        r2_picks: List[str] = []
        for cand in pre_winners[mid][:3]:
            sm = cand["smi"]
            x_gl = float(g_m[sm]) if (sm in g_m and g_m[sm] is not None and math.isfinite(float(g_m[sm]))) else float("nan")
            x_ic = float(ic_m[sm]) if (sm in ic_m and ic_m[sm] is not None and math.isfinite(float(ic_m[sm]))) else float("nan")
            d_gl = (x_gl - r1_gl) if (math.isfinite(x_gl) and math.isfinite(r1_gl)) else float("nan")
            d_ic = (x_ic - r1_ic) if (math.isfinite(x_ic) and math.isfinite(r1_ic)) else float("nan")
            has_fw = math.isfinite(d_gl) and math.isfinite(d_ic)
            w5 = cand["w3"] + (int(d_gl > 0) if math.isfinite(d_gl) else 0) + (int(d_ic > 0) if math.isfinite(d_ic) else 0)

            # Tier 1: Unanimous 5/5 Chasm R1 Promotion (ONLY when allow_r1=True & POS GL+ICE both verify!)
            if (
                allow_r1
                and r1_pick is None
                and has_fw
                and w5 == 5
                and float(lm_map.get(mid, 0.0)) < 0.70
                and math.isfinite(cand["r1_c2"]) and cand["r1_c2"] < 0.50
                and math.isfinite(cand["r1_v10"]) and cand["r1_v10"] < 0.55
                and math.isfinite(cand["x_c2"]) and cand["x_c2"] >= 0.45
                and cand["d_c2"] >= 0.08
                and cand["d_v10"] >= 0.05
                and cand["d_dr"] > 0.0
                and d_gl >= 0.08
                and d_ic >= 0.08
            ):
                r1_pick = sm
                continue

            # Tier 2: R1-Locked @R2..R3 (strict multi-paradigm verification!)
            if has_fw:
                if (
                    w5 >= 4
                    and math.isfinite(cand["d_c2"]) and cand["d_c2"] >= 0.05
                    and math.isfinite(cand["d_v10"]) and cand["d_v10"] >= 0.02
                    and (d_gl > 0.0 or d_ic > 0.0)
                ):
                    r2_picks.append(sm)
            else:
                # NEG or non-GL-covered POS: require unanimous 3/3 (C2MS + V10-v2 + DreamsFP-D2)!
                if (
                    cand["w3"] == 3
                    and math.isfinite(cand["d_c2"]) and cand["d_c2"] >= 0.08
                    and math.isfinite(cand["d_v10"]) and cand["d_v10"] >= 0.05
                    and cand["d_dr"] > 0.0
                ):
                    r2_picks.append(sm)

        if r1_pick is None and not r2_picks:
            new_col.append(raw)
            continue

        # Construct deduplicated <=25 list preserving strict invariants!
        out_L: List[str] = []
        seen_k = set()
        def _push(smi_x: str):
            p = _canon_ik14_mass(smi_x)
            k = p[1] if p is not None else smi_x
            if k not in seen_k:
                out_L.append(smi_x)
                seen_k.add(k)

        if r1_pick is not None:
            _push(r1_pick)
            _push(L[0])
            for s in r2_picks[:1]:
                _push(s)
            for s in L[1:]:
                _push(s)
                if len(out_L) >= 25:
                    break
            aud["applied_r1"] += 1
            aud["r1_changed"] += 1
        else:
            _push(L[0])
            for s in r2_picks[:2]:
                _push(s)
            for s in L[1:]:
                _push(s)
                if len(out_L) >= 25:
                    break
            assert out_L[0] == L[0], f"R1-Lock violation on {mid}!"
            aud["applied_r2"] += 1

        out_L = out_L[:25]
        assert 1 <= len(out_L) <= 25 and all(out_L) and all(";" not in t for t in out_L)
        new_col.append(";".join(out_L) if is_rerun else raw)

    if is_rerun and (aud["applied_r1"] + aud["applied_r2"]) > 0:
        res_df = sub_df.assign(smiles=new_col)
        assert len(res_df) == len(sub_df) and (res_df["molecule_id"] == sub_df["molecule_id"]).all()
        tmp_p = sub_path + ".v145dn.tmp"
        res_df.to_csv(tmp_p, index=False)
        assert pd.read_csv(tmp_p, dtype=str, keep_default_na=False).equals(res_df)
        os.replace(tmp_p, sub_path)

    aud["status"] = "applied"
    aud["seconds"] = round(time.time() - t0, 2)
    return aud
