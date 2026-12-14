#!/usr/bin/env python3
"""Train 100% Option-A Spotless `IsomerCrossPhys-OptA` (`ICPhys-OptA`) on Apple Silicon MPS!

Compliance (100% Option-A Spotless — Rule 745072 / 745841 / 750330):
  - Training data: ONLY `fpnet_timstof_cache` (100% strictly competition `train.parquet`, ZERO `extlib2`,
    ZERO `open_ms2`, ZERO external spectral libraries, `0.000%` overlap with `valNP150` / `Fold-0` / `expA`!).
  - License: MIT (original code — Team Molecool bois).

Targets the #1 bottleneck of `v129 (0.7125)` on `valNP150` (`88.6%` of all remaining lost MRR = `0.2547`
is same-formula regioisomer discrimination inside Top-25!):
  - Trains strictly on HARD SAME-FORMULA ISOMER GROUPS (`K=6`: 1 true + 5 same-formula isomers sharing the
    exact same elemental formula from `pool_meta.parquet`, `70% POS / 30% NEG`, single + merged CEs!).
  - Uses Tsallis Commitment Loss (`q=0.75`) on `0.30 * s_pair + 0.70 * (s_pair + s_list)`.
  - Zero-leakage evaluates Solo `SF_MRR` (ALL & NEG-ONLY) + EXACT incremental lift on top of `v129 (0.7125)`
    (`[ICE=0.50, GL=0.50, C2=0.35, DreamsFP=0.25] + RRF W=0.25, R1Lock=True`)!
"""
from __future__ import annotations
import os

import argparse
import copy
import gzip
import importlib
import math
import pickle
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import numpy.core as _nc

sys.modules.setdefault("numpy._core", _nc)
for _sub in ("numeric", "multiarray", "umath", "fromnumeric", "_multiarray_umath", "overrides", "shape_base"):
    sys.modules.setdefault(f"numpy._core.{_sub}", importlib.import_module(f"numpy.core.{_sub}"))

import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
PUB = SCR / "public_datasets"
CACHE = SCR / "fpnet_timstof_cache"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PUB / "glacier"))

import gl_fuse
from lm.c2ms_v3_physics import extract_c2ms_v3_graph
from lm.isomer_crossphys import (
    CrossPhysConfig,
    IsomerCrossPhysNet,
    build_cand_spec_item,
    collate_crossphys_groups,
    prep_observed_peaks,
    save_crossphys_ckpt,
)
from route2.cell47_rawmono_helper import _evidence_scores_formula_consensus, enforce_strict_monotonic
from route2.dreams_model import dreams_fp_from_ckpt, fp_to_dreams_spec
from route2.v83_pool_fusion import FPNET_ADDUCT_IX, _collate_fpnet, _fpnet_prep_peaks, _merge_peaks, compute_fpnet_bits


def _extract_worker(smi: str):
    try:
        g = extract_c2ms_v3_graph(smi, max_atoms=96, max_bonds=112, max_frags=256)
        return smi, g
    except Exception:
        return smi, None


def parallel_extract(smis: List[str], existing: Dict[str, Any], max_workers: int = 8) -> Dict[str, Any]:
    todo = sorted({str(s) for s in smis if s and str(s) not in existing})
    if not todo:
        return existing
    t0 = time.time()
    added = 0
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        for smi, g in ex.map(_extract_worker, todo, chunksize=24):
            if g is not None:
                existing[smi] = g
                added += 1
    print(f"  [Graphs] extracted +{added:,}/{len(todo):,} new graphs in {time.time()-t0:.1f}s (total={len(existing):,})", flush=True)
    return existing


def tsallis_ce(logits: torch.Tensor, target: torch.Tensor, q: float = 0.75) -> torch.Tensor:
    if q >= 0.999:
        return F.cross_entropy(logits, target)
    log_p = F.log_softmax(logits, dim=-1)
    log_p0 = log_p.gather(1, target.unsqueeze(1)).squeeze(1)
    omq = 1.0 - float(q)
    return ((1.0 - torch.exp(omq * log_p0)) / omq).mean()


class CrossPhysTrainSampler:
    """100% `train.parquet`-ONLY Same-Formula Hard Isomer Sampler (0% Fold-0 / valNP150 overlap!)."""

    def __init__(
        self,
        graphs: Dict[str, Any],
        exclude_ks: set,
        seed: int = 3031,
        neg_frac: float = 0.30,
        K: int = 6,
        hard_map: Optional[Dict[int, Tuple[List[int], List[int]]]] = None,
    ):
        self.rng = np.random.default_rng(seed)
        self.graphs = graphs
        self.neg_frac = float(neg_frac)
        self.K = int(K)
        self.hard_map = hard_map

        pool = pd.read_parquet(PUB / "casmi26_v2_pool/pool_meta.parquet", columns=["key", "smiles", "formula", "mass"])
        self.pkeys = pool["key"].astype(str).str[:14].to_numpy()
        self.psmi = pool["smiles"].astype(str).to_numpy()
        self.pform = pool["formula"].fillna("").astype(str).to_numpy()
        self.pmass = pool["mass"].to_numpy(dtype=np.float64)

        # Same-formula buckets (only keeping cached-graph candidates for ultra-fast zero-stall sampling!)
        fm_all = defaultdict(list)
        for i, (fm, smi) in enumerate(zip(self.pform, self.psmi)):
            if fm and smi in self.graphs:
                fm_all[fm].append(i)
        self.fm_cached = {fm: np.asarray(idxs, dtype=np.int32) for fm, idxs in fm_all.items() if len(idxs) >= 2}

        # Load 100% competition train.parquet mmap spectra
        self.off = np.load(CACHE / "spec_off.npy")
        self.mz = np.load(CACHE / "spec_mz.npy", mmap_mode="r")
        self.it = np.load(CACHE / "spec_it.npy", mmap_mode="r")
        meta = np.load(CACHE / "spec_meta.npz")
        self.pid = meta["pid"].astype(np.int64)
        self.adduct = meta["adduct_ix"].astype(np.int64)
        self.mode = meta["mode"].astype(np.int8)
        self.prec = meta["prec"].astype(np.float32)
        self.ce = meta["ce"].astype(np.float32)
        self.is_tims = meta["is_timstof"].astype(np.int8)

        npk = pd.read_parquet(PUB / "np_knowledge/natural_products.parquet", columns=["ik14", "scorer_key"])
        npk_keys = set(npk["ik14"].dropna().astype(str).str[:14]) | set(npk["scorer_key"].dropna().astype(str).str[:14])

        # Group spectra by (pid, adduct, mode) for clean single/merged sampling; require >= 2 cached same-formula isomers!
        valid_pids = set()
        if self.hard_map is not None:
            for p_i in self.hard_map:
                if self.pkeys[p_i] not in exclude_ks and self.psmi[p_i] in self.graphs:
                    valid_pids.add(int(p_i))
        else:
            for p_i in range(len(self.pkeys)):
                k = self.pkeys[p_i]
                if k in exclude_ks:
                    continue
                fm = self.pform[p_i]
                if fm in self.fm_cached and self.psmi[p_i] in self.graphs:
                    valid_pids.add(p_i)

        # Build spectrum groups
        grp_map = defaultdict(list)
        for s_i in range(len(self.pid)):
            p_i = int(self.pid[s_i])
            if p_i in valid_pids:
                grp_map[(p_i, int(self.adduct[s_i]), int(self.mode[s_i]))].append(s_i)

        self.pos_np_grps, self.pos_other_grps, self.neg_np_grps, self.neg_other_grps = [], [], [], []
        seen_train_ks = set()
        for (p_i, ad, md), s_list in grp_map.items():
            k = self.pkeys[p_i]
            seen_train_ks.add(k)
            arr = np.asarray(s_list, dtype=np.int64)
            is_np = (k in npk_keys) or bool(self.is_tims[arr[0]] > 0)
            rec = (p_i, ad, md, arr)
            if md < 0:
                (self.neg_np_grps if is_np else self.neg_other_grps).append(rec)
            else:
                (self.pos_np_grps if is_np else self.pos_other_grps).append(rec)

        assert len(seen_train_ks & exclude_ks) == 0, "LEAKAGE DETECTED!"
        print(
            f"[CrossPhysTrainSampler] 100% train.parquet-ONLY | 0 overlap with eval | cached SF formulas={len(self.fm_cached):,} | "
            f"POS grps: NP/tims={len(self.pos_np_grps):,} other={len(self.pos_other_grps):,} | "
            f"NEG grps: NP/tims={len(self.neg_np_grps):,} other={len(self.neg_other_grps):,}",
            flush=True,
        )

    def _sample_spec_from_grp(self, rec: tuple):
        p_i, ad, md, s_arr = rec
        if len(s_arr) >= 2 and self.rng.random() < 0.50:
            # Merge 2..4 spectra of same (pid, adduct, mode)
            n_m = int(self.rng.integers(2, min(len(s_arr), 4) + 1))
            pick = self.rng.choice(s_arr, size=n_m, replace=False)
            pairs = [(self.mz[self.off[s] : self.off[s + 1]], self.it[self.off[s] : self.off[s + 1]]) for s in pick]
            mmz, mit = _merge_peaks(pairs)
            prec = float(np.median(self.prec[pick]))
            ces = self.ce[pick]
            ces = ces[np.isfinite(ces) & (ces > 0)]
            ce_v = float(ces.mean()) if len(ces) else 30.0
            pmz, prel, psq = prep_observed_peaks(mmz, mit, prec)
        else:
            s = int(s_arr[int(self.rng.integers(0, len(s_arr)))])
            mz = self.mz[self.off[s] : self.off[s + 1]]
            it = self.it[self.off[s] : self.off[s + 1]]
            prec = float(self.prec[s])
            ce_raw = float(self.ce[s])
            ce_v = ce_raw if (math.isfinite(ce_raw) and ce_raw > 0) else 30.0
            pmz, prel, psq = prep_observed_peaks(mz, it, prec)
        return p_i, ad, float(md), prec, ce_v, pmz, prel, psq

    def sample_batch_groups(self, n_groups: int) -> List[List[Dict[str, Any]]]:
        n_neg = int(round(n_groups * self.neg_frac))
        n_pos = n_groups - n_neg
        out_groups: List[List[Dict[str, Any]]] = []
        tries = 0
        while len(out_groups) < n_groups and tries < n_groups * 5:
            tries += 1
            want_neg = len(out_groups) < n_neg
            if want_neg:
                pool_g = self.neg_np_grps if (self.neg_np_grps and (not self.neg_other_grps or self.rng.random() < 0.70)) else self.neg_other_grps
            else:
                pool_g = self.pos_np_grps if (self.pos_np_grps and (not self.pos_other_grps or self.rng.random() < 0.70)) else self.pos_other_grps
            rec = pool_g[int(self.rng.integers(0, len(pool_g)))]
            p_i, ad, md, prec, ce_v, pmz, prel, psq = self._sample_spec_from_grp(rec)
            if len(pmz) < 2:
                continue
            if self.hard_map is not None and p_i in self.hard_map:
                h_ok, r_ok = self.hard_map[p_i]
                need = self.K - 1
                n_hard = min(len(h_ok), max(1, int(round(need * 0.72))))
                pick_h = [h_ok[j] for j in self.rng.choice(len(h_ok), size=n_hard, replace=False)] if len(h_ok) > n_hard else list(h_ok)
                rem = need - len(pick_h)
                pool_r = [x for x in r_ok if x not in pick_h]
                if rem > 0 and pool_r:
                    pick_r = [pool_r[j] for j in self.rng.choice(len(pool_r), size=min(rem, len(pool_r)), replace=False)]
                else:
                    pick_r = []
                # Top up from leftover hard decoys if still under K-1
                decs = pick_h + pick_r
                if len(decs) < need:
                    extra_h = [x for x in h_ok if x not in decs]
                    if extra_h:
                        decs.extend(extra_h[: need - len(decs)])
                if not decs:
                    continue
            else:
                fm = self.pform[p_i]
                k_true = self.pkeys[p_i]
                bkt = self.fm_cached.get(fm)
                if bkt is None or len(bkt) < 2:
                    continue
                # Pick up to K-1 distinct-InChIKey14 hard same-formula decoys!
                decs = [int(x) for x in bkt if self.pkeys[int(x)] != k_true]
                if not decs:
                    continue
                if len(decs) > self.K - 1:
                    decs = [decs[j] for j in self.rng.choice(len(decs), size=self.K - 1, replace=False)]
            pids = [p_i] + decs
            grp_items = [
                build_cand_spec_item(self.graphs[self.psmi[q]], pmz, prel, psq, prec, ad, ce_v, md)
                for q in pids
            ]
            out_groups.append(grp_items)
        return out_groups


class ValNP150CrossPhysEval:
    """Zero-leakage `valNP150 (n=150)` evaluator measuring Solo SF_MRR + Exact Increment over `v129 (0.7125)`!"""

    def __init__(self, dev: torch.device, graphs: Dict[str, Any]):
        self.dev = dev
        pool = pd.read_parquet(PUB / "casmi26_v2_pool/pool_meta.parquet", columns=["key", "mass", "smiles"])
        pmass = pool["mass"].to_numpy(float)
        pkeys = pool["key"].astype(str).str[:14].to_numpy()
        pfp = np.load(PUB / "casmi26_v2_pool/pool_fp.npy", mmap_mode="r")
        fp_bits = np.load(PUB / "casmi26_v2_pool/fp_bits.npy")
        nbits = int(len(fp_bits))
        key_to_row = {}
        for idx, k in enumerate(pkeys):
            if k not in key_to_row:
                key_to_row[k] = idx

        b = pickle.load(gzip.open(SCR / "tj_eval_bundles_ds/valNP150_full_bench.pkl.gz", "rb"))
        meta, unions = b["meta"], b["unions"]
        c3 = pickle.load(open(SCR / "expE_regio_valNP150_3arch_cache.pkl", "rb"))
        self.ice_all, self.gl_all, self.c2_all = c3["ice_scores"], c3["gl_scores"], c3["c2_scores"]
        self.val_ks = {str(m["tkey"])[:14] for m in meta}

        # Ensure all valNP150 Top-25 candidate graphs are extracted
        need_smis = []
        for idx, m in enumerate(meta):
            uni = unions[idx] if isinstance(unions, list) else unions.get(idx, unions.get(str(m["mol"]), {}))
            for _, info in sorted(uni.items(), key=lambda kv: -float(kv[1].get("fp_sc", -1e9)))[:25]:
                need_smis.append(str(info.get("smi", "")))
        parallel_extract(need_smis, graphs, max_workers=8)
        self.graphs = graphs

        tr = pd.read_parquet(
            SCR / "comp_data/train.parquet",
            columns=["inchikey14", "precursor_mz", "adduct", "ionization_mode", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"],
            filters=[("inchikey14", "in", list(self.val_ks))],
        )
        tr["k14"] = tr["inchikey14"].astype(str).str[:14]
        by_k = defaultdict(list)
        for r in tr.itertuples(index=False):
            pol = 1.0 if "pos" in str(r.ionization_mode).lower() else -1.0
            add = str(r.adduct or ("[M+H]+" if pol > 0 else "[M-H]-"))
            mz, it = np.asarray(r.ms2_mzs, float), np.asarray(r.ms2_normalized_intensities, float)
            ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
            if not ok.any():
                continue
            ce = np.asarray(r.collision_energy_ev, float).ravel() if r.collision_energy_ev is not None else np.array([])
            ce = ce[np.isfinite(ce) & (ce > 0)]
            by_k[r.k14].append((mz[ok], it[ok], float(r.precursor_mz), add, float(ce.mean()) if len(ce) else 30.0, pol))

        # Precompute DreamsFP-D2-OptA baseline for exact v129 comparison!
        def build_dr_views(rows):
            vs, by_am, unk = [], defaultdict(list), FPNET_ADDUCT_IX.get("<unk>", 0)
            for mz, it, prec, add, ce_f, pol in rows:
                ad_ix = FPNET_ADDUCT_IX.get(add, unk)
                pm, pi = _fpnet_prep_peaks(mz, it, prec)
                if len(pm):
                    vs.append(dict(mz=pm, it=pi, prec=prec, adduct_ix=ad_ix, ce=ce_f, ce_known=1.0 if ce_f > 0 else 0.0, n_merged=1, mode=pol))
                    by_am[(add, pol, ad_ix)].append((mz, it, prec, ce_f))
            for (add, pol, ad_ix), grp in by_am.items():
                if len(grp) >= 2:
                    mmz, mit = _merge_peaks([(g[0], g[1]) for g in grp])
                    prec_m = float(np.median([g[2] for g in grp]))
                    pm, pi = _fpnet_prep_peaks(mmz, mit, prec_m)
                    if len(pm):
                        ces = [g[3] for g in grp if g[3] > 0]
                        vs.append(dict(mz=pm, it=pi, prec=prec_m, adduct_ix=ad_ix, ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0, n_merged=min(len(grp), 8), mode=pol))
            return vs

        def build_cp_views(rows):
            """Build up to 6 diverse observed spectrum views (merged per adduct+pol + distinct CEs) for CrossPhys."""
            unk = FPNET_ADDUCT_IX.get("<unk>", 0)
            by_am = defaultdict(list)
            for mz, it, prec, add, ce_f, pol in rows:
                by_am[(add, pol, FPNET_ADDUCT_IX.get(add, unk))].append((mz, it, prec, ce_f))
            views = []
            for (add, pol, ad_ix), grp in sorted(by_am.items(), key=lambda kv: -len(kv[1])):
                if len(grp) >= 2:
                    mmz, mit = _merge_peaks([(g[0], g[1]) for g in grp])
                    prec_m = float(np.median([g[2] for g in grp]))
                    pmz, prel, psq = prep_observed_peaks(mmz, mit, prec_m)
                    if len(pmz) >= 2:
                        ces = [g[3] for g in grp if g[3] > 0]
                        views.append((ad_ix, pol, prec_m, float(np.mean(ces)) if ces else 30.0, pmz, prel, psq))
                # Also add lowest & highest CE views if multiple CEs exist
                grp_s = sorted(grp, key=lambda g: g[3])
                picks = [grp_s[0], grp_s[-1]] if len(grp_s) >= 2 else [grp_s[0]]
                for mz, it, prec, ce_f in picks:
                    pmz, prel, psq = prep_observed_peaks(mz, it, prec)
                    if len(pmz) >= 2:
                        views.append((ad_ix, pol, prec, ce_f, pmz, prel, psq))
                if len(views) >= 6:
                    break
            return views[:6]

        self.panel, dr_views, dr_slices, extra_fp = [], [], [], {}
        for idx, m in enumerate(meta):
            tk, nm, mol_id = str(m["tkey"])[:14], float(m["nm"]), str(m["mol"])
            uni = unions[idx] if isinstance(unions, list) else unions.get(idx, unions.get(mol_id, {}))
            items = sorted(uni.items(), key=lambda kv: -float(kv[1].get("fp_sc", -1e9)))[:25]
            smis = [str(info.get("smi", "")) for _, info in items]
            ks = [str(k)[:14] for k, _ in items]
            fms = [str(info.get("formula", "")) for _, info in items]
            raw_rows = by_k.get(tk, [])
            dvs = build_dr_views(raw_rows)
            cp_vs = build_cp_views(raw_rows)
            if not dvs or len(smis) < 2:
                continue
            rows_c46 = [(fm, 0, 0, 0, 0, 0) for fm in fms]
            sc_c46 = _evidence_scores_formula_consensus(rows_c46, nm, scale=1.35)
            ord46 = sorted(range(len(smis)), key=lambda j: -sc_c46[j])
            if ord46[0] > 3:
                ord46 = [0] + [j for j in ord46 if j != 0]
            smis46, ks46, fms46 = [smis[j] for j in ord46], [ks[j] for j in ord46], [fms[j] for j in ord46]
            rm46 = enforce_strict_monotonic([sc_c46[j] for j in ord46])
            for k, s in zip(ks46, smis46):
                if k not in key_to_row and k not in extra_fp:
                    bits = compute_fpnet_bits(s, fp_bits)
                    if bits is not None:
                        extra_fp[k] = bits.astype(np.float32)

            # Prebuild same-formula isomer view groups for ultra-fast evaluation!
            fm_to_smis = defaultdict(list)
            for s, f in zip(smis46, fms46):
                if f and s in self.graphs:
                    fm_to_smis[f].append(s)
            sf_eval_tasks = []
            for f, s_list in fm_to_smis.items():
                if len(s_list) < 2:
                    continue
                for ad_ix, pol, prec, ce_v, pmz, prel, psq in cp_vs:
                    grp = [build_cand_spec_item(self.graphs[s], pmz, prel, psq, prec, ad_ix, ce_v, pol) for s in s_list]
                    sf_eval_tasks.append((s_list, pol, grp))

            a = len(dr_views)
            dr_views.extend(dvs)
            dr_slices.append((a, len(dr_views)))
            tol = nm * 10e-6
            self.panel.append(
                dict(
                    idx=idx, tk=tk, nm=nm, smis46=smis46, ks46=ks46, fms46=fms46, rm46=rm46,
                    lo=int(np.searchsorted(pmass, nm - tol, "left")), hi=int(np.searchsorted(pmass, nm + tol, "right")),
                    sf_tasks=sf_eval_tasks,
                )
            )

        # Compute frozen DreamsFP-D2-OptA baseline ONCE!
        ck_base = torch.load(PUB / "pubchem_meta/dreams/dreamsfp_d2.pt", map_location="cpu", weights_only=False)
        dm = dreams_fp_from_ckpt(ck_base, device=dev)
        ck_d = torch.load(SCR / "optA_dreams_neg/dreamsfp_d2_optA_neg_champ_delta.pt", map_location="cpu", weights_only=False)
        with torch.no_grad():
            for k, v in dm.state_dict().items():
                if k in ck_d["delta"] and v.is_floating_point():
                    v.copy_(ck_d["delta"][k].to(v.device, dtype=v.dtype))
        dm.eval()
        Z = np.zeros((len(dr_views), nbits), np.float32)
        with torch.no_grad():
            for s in range(0, len(dr_views), 64):
                mz, it, pad, prec, ad, ce, ce_k, mer, mode = _collate_fpnet(dr_views[s : s + 64], torch.device("cpu"))
                spec = fp_to_dreams_spec(mz, it, pad, prec, mode, dm.n_peaks, dm.fcfg.neg_shift).to(dev)
                Z[s : s + 64] = dm.forward_spec(spec, ad.to(dev), ce.to(dev), ce_k.to(dev), mer.to(dev), mode.to(dev))[0].float().cpu().numpy()
        del dm
        if dev.type == "mps":
            torch.mps.empty_cache()

        self.dreams_data = []
        for i, rec in enumerate(self.panel):
            a, b_i = dr_slices[i]
            zm = Z[a:b_i].mean(axis=0)
            lo, hi = rec["lo"], rec["hi"]
            F_win = np.unpackbits(np.array(pfp[lo:hi], copy=True), axis=1)[:, :nbits].astype(np.float32) if hi > lo else np.zeros((0, nbits), np.float32)
            wsc = F_win @ zm if hi > lo else np.zeros((0,), np.float32)
            sc_map = {}
            for k, v in zip(pkeys[lo:hi], wsc):
                if float(v) > sc_map.get(k, -1e18):
                    sc_map[k] = float(v)
            dm_smi = {}
            for k, s in zip(rec["ks46"], rec["smis46"]):
                if k not in sc_map:
                    ri = key_to_row.get(k)
                    if ri is not None:
                        sc_map[k] = float(np.unpackbits(np.array(pfp[ri], copy=True))[:nbits].astype(np.float32) @ zm)
                    elif k in extra_fp:
                        sc_map[k] = float(extra_fp[k] @ zm)
                if k in sc_map:
                    dm_smi[s] = sc_map[k]
            win_top = [k for k, _ in sorted(sc_map.items(), key=lambda kv: -kv[1])[:25]]
            self.dreams_data.append(dict(sc_map=sc_map, dm_smi=dm_smi, win_top=win_top))

        # Flatten all sf_eval_tasks for super-fast batched GPU evaluation!
        self.flat_meta = []
        self.flat_groups = []
        for mi, rec in enumerate(self.panel):
            for s_list, pol, grp in rec["sf_tasks"]:
                self.flat_meta.append((mi, s_list, pol))
                self.flat_groups.append(grp)
        print(f"[ValNP150CrossPhysEval] n={len(self.panel)} mols | {len(self.flat_groups)} same-formula isomer view groups prebuilt!", flush=True)

    @torch.no_grad()
    def evaluate(self, net: IsomerCrossPhysNet) -> dict:
        net.eval()
        # Batch evaluate all flat_groups!
        per_mol_all = [defaultdict(list) for _ in range(len(self.panel))]
        per_mol_neg = [defaultdict(list) for _ in range(len(self.panel))]
        bs = 12
        for s in range(0, len(self.flat_groups), bs):
            sub_g = self.flat_groups[s : s + bs]
            sub_m = self.flat_meta[s : s + bs]
            batch = collate_crossphys_groups(sub_g, self.dev)
            _, st = net(batch)
            st_np = st.float().cpu().numpy()
            for j, (mi, s_list, pol) in enumerate(sub_m):
                vals = st_np[j, : len(s_list)]
                # Per-view z-normalize before averaging across views so every view contributes cleanly
                sd = float(vals.std())
                zn = (vals - float(vals.mean())) / max(sd, 1e-6) if len(vals) >= 2 else vals
                for smi, v in zip(s_list, zn):
                    per_mol_all[mi][smi].append(float(v))
                    if pol < 0:
                        per_mol_neg[mi][smi].append(float(v))

        ws_eval = (0.0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65)
        sf_solo_all, sf_solo_neg = [], []
        v129_arrs = {w_icp: [] for w_icp in ws_eval}

        for mi, (rec, dd) in enumerate(zip(self.panel, self.dreams_data)):
            idx = rec["idx"]
            smis46, ks46, fms46, rm46 = rec["smis46"], rec["ks46"], rec["fms46"], rec["rm46"]
            icp_m = {s: float(np.mean(vs)) for s, vs in per_mol_all[mi].items()}
            icp_neg_m = {s: float(np.mean(vs)) for s, vs in per_mol_neg[mi].items()}

            # Solo SF_MRR on true molecule's formula group
            tk = rec["tk"]
            t_fm = next((f for k, f in zip(ks46, fms46) if k == tk), None)
            if t_fm:
                sf_pairs = [(k, s) for k, s, f in zip(ks46, smis46, fms46) if f == t_fm and s in icp_m]
                if len(sf_pairs) >= 2 and any(k == tk for k, _ in sf_pairs):
                    ord_s = sorted(sf_pairs, key=lambda ks_i: -icp_m[ks_i[1]])
                    rk = next((j for j, (k, _) in enumerate(ord_s, 1) if k == tk), 999)
                    sf_solo_all.append(1.0 / rk if rk <= 25 else 0.0)
                sf_neg = [(k, s) for k, s, f in zip(ks46, smis46, fms46) if f == t_fm and s in icp_neg_m]
                if len(sf_neg) >= 2 and any(k == tk for k, _ in sf_neg):
                    ord_n = sorted(sf_neg, key=lambda ks_i: -icp_neg_m[ks_i[1]])
                    rkn = next((j for j, (k, _) in enumerate(ord_n, 1) if k == tk), 999)
                    sf_solo_neg.append(1.0 / rkn if rkn <= 25 else 0.0)

            ice_m = self.ice_all.get(idx, {}) or {}
            gl_m = self.gl_all.get(idx, {}) or {}
            c2_m = {s: float(self.c2_all[(idx, s)]) for s in smis46 if (idx, s) in self.c2_all}

            for w_icp in ws_eval:
                if w_icp > 0 and len(icp_m) >= 2:
                    o47 = gl_fuse.rerank_multi(
                        smis46, None, rm46, fms46,
                        [ice_m, gl_m, c2_m, dd["dm_smi"], icp_m],
                        [0.50, 0.50, 0.35, 0.25, w_icp],
                        top_n=25, min_covered=2,
                    )
                else:
                    o47 = gl_fuse.rerank_multi(
                        smis46, None, rm46, fms46,
                        [ice_m, gl_m, c2_m, dd["dm_smi"]],
                        [0.50, 0.50, 0.35, 0.25],
                        top_n=25, min_covered=2,
                    )
                ks47 = [ks46[j] for j in o47]
                n = len(ks47)
                dc = np.array([dd["sc_map"].get(k, -1e9) for k in ks47], float)
                oc = np.argsort(-dc, kind="stable")
                rk_d = np.empty(n)
                rk_d[oc] = np.arange(1, n + 1)
                rrf = 1.0 / (8.0 + np.arange(1, n + 1)) + 0.25 / (5.0 + rk_d)
                sc_at = {ks47[j]: float(rrf[j]) for j in range(n)}
                for p, k in enumerate(dd["win_top"], 1):
                    if k not in sc_at:
                        sc_at[k] = 0.25 / (5.0 + p)
                r1 = ks47[0]
                fin = [r1] + [k for k, _ in sorted(sc_at.items(), key=lambda kv: -kv[1]) if k != r1][:24]
                rk = next((j for j, k in enumerate(fin, 1) if k == tk), 999)
                v129_arrs[w_icp].append(1.0 / rk if rk <= 25 else 0.0)

        a0 = np.asarray(v129_arrs[0.0])
        best_w, best_mrr = 0.0, float(a0.mean())
        for w in ws_eval[1:]:
            aw = np.asarray(v129_arrs[w])
            if float(aw.mean()) > best_mrr:
                best_mrr, best_w = float(aw.mean()), w
        ab = np.asarray(v129_arrs[best_w])
        diff = ab - a0
        return dict(
            sf_all=float(np.mean(sf_solo_all)) if sf_solo_all else 0.0,
            sf_neg=float(np.mean(sf_solo_neg)) if sf_solo_neg else 0.0,
            v129_base=float(a0.mean()),
            best_w=best_w,
            best_mrr=best_mrr,
            delta=best_mrr - float(a0.mean()),
            h1=float((ab == 1.0).mean()),
            w=int((diff > 1e-9).sum()),
            l=int((diff < -1e-9).sum()),
            f3=[float(ab[j::3].mean()) for j in range(3)],
            by_w={w: float(np.mean(v129_arrs[w])) for w in ws_eval[1:]},
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--groups-per-step", type=int, default=12)
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--n-gnn", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.12)
    ap.add_argument("--neg-frac", type=float, default=0.30)
    ap.add_argument("--tsallis-q", type=float, default=0.75)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--wd", type=float, default=1.5e-2)
    ap.add_argument("--warm", type=int, default=100)
    ap.add_argument("--val-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=3031)
    ap.add_argument("--v2-cache", action="store_true", help="Use Top-Tanimoto hard SF cache (sf_hard_v2_index/graphs.pkl)")
    ap.add_argument("--peak-diff-attn", action="store_true", help="Enable DreaMS-style |mz_i - mz_j| PeakDiffSelfAttn (ICPhys-v3)")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--out-dir", default=str(SCR / "optA_isomer_crossphys"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== IsomerCrossPhys-OptA ({args.tag}, 100% train.parquet-ONLY, d={args.d_model}, gnn={args.n_gnn}, q={args.tsallis_q:.2f}, K={args.K}, G={args.groups_per_step}, steps={args.steps}, dev={dev}) ===", flush=True)

    # Load pre-extracted graphs + build zero-leakage eval exclusion set!
    hard_map = None
    extra_excl = set()
    if args.v2_cache:
        import gc as _gc
        idx_obj = pickle.load(open(out_dir / "sf_hard_v2_index.pkl", "rb"))
        hard_map = idx_obj["hard_map"]
        extra_excl = set(idx_obj["exclude_ks"])
        raw_g = pickle.load(open(out_dir / "sf_hard_v2_graphs.pkl", "rb"))
        # Strip unused C2MS keys (atom_dist, bond_motif, frag_r_m1/m2, frag_hs) -> saves ~60% RAM!
        _keep_g = ("n_atoms", "n_bonds", "n_frags", "total_mass", "atom_feat", "bond_feat", "ea", "eb", "packed_masks", "cut_b1", "cut_b2", "cut_b3", "nl_type", "frag_meta", "frag_mass")
        graphs = {s: {k: g[k] for k in _keep_g if k in g} for s, g in raw_g.items()}
        del raw_g
        _gc.collect()
        print(f"[v2-cache] loaded & slimmed hard_map={len(hard_map):,} pos mols, graphs={len(graphs):,}", flush=True)
    else:
        graphs = pickle.load(open(SCR / "c2ms_v3_np_train_graphs.pkl", "rb"))
    ev = ValNP150CrossPhysEval(dev, graphs)

    # Strictly exclude valNP150 + Fold-0 + expA GNPS!
    exclude_ks = set(ev.val_ks) | extra_excl
    for fn in ("expA_gnps150_3fw_cache.pkl", "tj_eval_bundles_ds/all450_bench.pkl.gz"):
        p = SCR / fn
        if p.is_file():
            obj = pickle.load(gzip.open(p, "rb") if str(p).endswith(".gz") else open(p, "rb"))
            if isinstance(obj, dict):
                for m in obj.get("meta", []):
                    if isinstance(m, dict) and "tkey" in m:
                        exclude_ks.add(str(m["tkey"])[:14])
    print(f"[Exclusion] total strictly excluded inchikey14s = {len(exclude_ks):,}", flush=True)

    sampler = CrossPhysTrainSampler(graphs, exclude_ks=exclude_ks, seed=args.seed, neg_frac=args.neg_frac, K=args.K, hard_map=hard_map)

    cfg = CrossPhysConfig(d_model=args.d_model, n_heads=4, n_gnn_layers=args.n_gnn, n_xattn_layers=2, n_list_layers=2, dropout=args.dropout, use_peak_diff_attn=bool(args.peak_diff_attn))
    net = IsomerCrossPhysNet(cfg).to(dev)
    ema = copy.deepcopy(net).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    n_p = sum(p.numel() for p in net.parameters())
    print(f"[Model] IsomerCrossPhysNet params={n_p/1e6:.2f}M ({n_p*2/1e6:.1f} MB fp16)", flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.98))

    def lr_sc(s: int) -> float:
        if s < args.warm:
            return (s + 1) / max(1, args.warm)
        p = (s - args.warm) / max(1, args.steps - args.warm)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(p, 1.0)))

    best_crit = -1.0
    best_step = 0
    best_path = out_dir / f"isomer_crossphys_optA_{args.tag}_q{args.tsallis_q:.2f}_s{args.seed}_fp16.pt"
    t0 = time.time()
    acc = dict(loss=0.0, top1=0.0, n=0)

    for step in range(args.steps):
        lr_now = args.lr * lr_sc(step)
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        grps = sampler.sample_batch_groups(args.groups_per_step)
        batch = collate_crossphys_groups(grps, dev)
        tgt = torch.zeros(len(grps), dtype=torch.long, device=dev)

        net.train()
        opt.zero_grad(set_to_none=True)
        sp, st = net(batch)
        loss = 0.30 * tsallis_ce(sp, tgt, q=args.tsallis_q) + 0.70 * tsallis_ce(st, tgt, q=args.tsallis_q)
        if not torch.isfinite(loss):
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        del batch, sp, st

        with torch.no_grad():
            dec = min(0.992, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), net.parameters()):
                pe.mul_(dec).add_(pm.detach(), alpha=1.0 - dec)

        acc["loss"] += loss.item()
        acc["n"] += 1
        del loss

        if (step + 1) % 25 == 0 and dev.type == "mps":
            torch.mps.empty_cache()

        if (step + 1) % 50 == 0:
            n = max(acc["n"], 1)
            el_t = time.time() - t0
            print(
                f"step {step+1:4d}/{args.steps} | loss={acc['loss']/n:.4f} "
                f"lr={lr_now:.2e} | {el_t:.0f}s ({(step+1)*args.groups_per_step/max(el_t,1):.1f} grps/s)",
                flush=True,
            )
            acc = dict(loss=0.0, top1=0.0, n=0)

        if (step + 1) % args.val_every == 0 or (step + 1) == args.steps:
            r = ev.evaluate(ema)
            if dev.type == "mps":
                torch.mps.empty_cache()
            crit = 0.15 * r["sf_all"] + 0.85 * r["best_mrr"]
            tag = ""
            if crit > best_crit:
                best_crit = crit
                best_step = step + 1
                tag = " <- BEST!"
                save_crossphys_ckpt(
                    ema,
                    best_path,
                    extra=dict(
                        tsallis_q=float(args.tsallis_q),
                        seed=int(args.seed),
                        step=int(best_step),
                        val=r,
                        provenance="100% Option-A competition train.parquet ONLY (zero extlib2, zero NIST, zero Fold-0 overlap)",
                    ),
                )
            bw_str = " ".join(f"{w:.2f}:{v:.4f}" for w, v in r["by_w"].items())
            print(
                f"  [VAL step {step+1:4d}] SF_ALL={r['sf_all']:.4f} SF_NEG={r['sf_neg']:.4f} | "
                f"v129={r['v129_base']:.4f} -> +ICPhys(w={r['best_w']:.2f})={r['best_mrr']:.4f} ({r['delta']:+.4f}) "
                f"H@1={100*r['h1']:.1f}% {r['w']}W/{r['l']}L f={r['f3'][0]:.3f}/{r['f3'][1]:.3f}/{r['f3'][2]:.3f} [{bw_str}]{tag}",
                flush=True,
            )

    print(f"=== DONE in {time.time()-t0:.1f}s | best_step={best_step} -> {best_path} ({best_path.stat().st_size/1e6:.2f} MB) ===", flush=True)


if __name__ == "__main__":
    main()
