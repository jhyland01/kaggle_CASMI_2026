#!/usr/bin/env python3
"""Train 100% Option-A Spotless, 100% `train.parquet`-Pure Dual-Polarity `C2MS-v4` Forward MS/MS Simulator (MIT).

Upgrades our MIT `C2MS-v3 SWA` (`15.93M` params, 30 MB fp16, positive AND negative `[M-H]-` modes!)
using the EXACT two breakthroughs that gave 4.7x (`+0.0294` MRR) on `GLACIER-OptA-v2` and 8.7x (`+0.0096` MRR)
on `ICEBERG-OptA-v2`, PLUS Google Research Commitment Tuning (Lin & Ie, Dec 2026, Tsallis q-logarithm J_q):

  1. 100% competition `train.parquet`-pure (ZERO `extlib2`, ZERO `open_ms2` domain shift!):
       - 35% Natural Products (`trainNP`, pos + neg)
       - 30% Enveda `timsTOF` Positive (`in_test_mz`)
       - 25% Enveda `timsTOF` + `NP` NEGATIVE MODE (`[M-H]-`, `[M+FA-H]-`, `[M+Cl]-` — where ICE & GL are blind!)
       - 10% Broad `train.parquet` anchor (multi-instrument stability)
  2. `K=5` HARD SAME-FORMULA ISOMER Contrastive Optimization directly on exact test-time `combo_score`:
       - Samples up to 3 hard same-formula isomers from 57,158 multi-isomer formulas in `pool_meta.parquet`
         + 2 close +-15 ppm decoys per group.
  3. Commitment Tuning (`--tsallis-q` in `(0, 1]`):
       - `q = 1.0`: standard InfoNCE `-log(p_0)`
       - `q < 1.0` (e.g. `0.65`): Tsallis q-logarithm loss `(1 - p_0^(1-q)) / (1-q)` in C^inf log-space,
         focusing gradient on borderline solvable isomers while preventing overfitting on noisy/stereoisomer ties.
  4. Strictly Zero-Leakage Triple Benchmark (`0` inchikey14 overlap with `fpnet_timstof_cache`!):
       - `valNP150` Enveda `timsTOF` Positive (`n=150`): MRR, SF_MRR, H@1, CASMI
       - `valNP150` Enveda `timsTOF` NEGATIVE-ONLY (`n=134`): MRR, SF_MRR, H@1, CASMI
       - `expA` Non-Enveda GNPS (`n=150`): Solo MRR/H@1 + exact Cell-47 3-model `[0.65, 0.65, 0.35]` MRR!

License: MIT (original team code — Team Molecool bois).
"""
from __future__ import annotations

import argparse
import copy
import gc
import gzip
import importlib
import json
import math
import os
import pickle
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import numpy.core as _nc

sys.modules.setdefault("numpy._core", _nc)
for _sub in ("numeric", "multiarray", "umath", "fromnumeric", "_multiarray_umath", "overrides", "shape_base"):
    sys.modules.setdefault(f"numpy._core.{_sub}", importlib.import_module(f"numpy.core.{_sub}"))

import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
PUB = SCR / "public_datasets"
CACHE = SCR / "fpnet_timstof_cache"

sys.path.insert(0, str(SCR / "ds_v91_c2ms_code"))
sys.path.insert(0, str(ROOT))

from lm.c2ms_v3_physics import (
    collate_c2ms_v3_records,
    compute_c2ms_v3_metrics,
    extract_c2ms_v3_graph,
    load_c2ms_v3_checkpoint,
    prepare_clean_f1234_spectrum,
    save_fp16_c2ms_v3_ckpt,
)
from route2.v83_pool_fusion import FPNET_ADDUCT_IX

IX_TO_ADDUCT = {v: k for k, v in FPNET_ADDUCT_IX.items()}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _extract_worker(smi: str):
    try:
        g = extract_c2ms_v3_graph(smi, max_atoms=112, max_bonds=128, max_frags=384)
        return smi, g
    except Exception:
        return smi, None


def parallel_extract_graphs(smiles_list: List[str], max_workers: int = 8) -> dict:
    uniq = sorted({str(s) for s in smiles_list if s})
    t0 = time.time()
    out = {}
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        for smi, g in ex.map(_extract_worker, uniq, chunksize=32):
            if g is not None:
                out[smi] = g
    log(f"  [Graphs] extracted {len(out):,}/{len(uniq):,} valid C2MS-v3 graphs in {time.time()-t0:.1f}s")
    return out


def parse_ce(val, units: str = "eV", orig: str = "") -> float:
    import re
    if str(units).strip().upper() == "NCE" and orig:
        nums = [float(x) for x in re.findall(r"[0-9]+\.?[0-9]*", str(orig))]
        if nums:
            return float(max(5.0, float(np.mean(nums))))
    if val is not None:
        if isinstance(val, (int, float, np.number)) and math.isfinite(float(val)) and float(val) > 0:
            return float(max(5.0, float(val)))
        if isinstance(val, (list, tuple, np.ndarray)):
            vs = [float(x) for x in val if x is not None and math.isfinite(float(x)) and float(x) > 0]
            if vs:
                return float(max(5.0, float(np.mean(vs))))
    return 30.0


class C2MSV4TrainData:
    """100% train.parquet-pure dual-polarity (or polarity-specialist) data sampler with K-hard same-formula isomer decoys!"""

    def __init__(self, graph_cache: dict, seed: int = 4041, exclude_ks: Optional[set] = None, mono_filter: bool = True, polarity: str = "dual"):
        self.rng = np.random.default_rng(seed)
        self.graphs = dict(graph_cache)
        self._bad_smis = set()
        self.polarity = str(polarity)

        pool = pd.read_parquet(PUB / "casmi26_v2_pool/pool_meta.parquet", columns=["key", "smiles", "formula", "mass"])
        self.pkeys = pool["key"].astype(str).str[:14].to_numpy()
        self.psmi = pool["smiles"].astype(str).to_numpy()
        self.pform = pool["formula"].fillna("").astype(str).to_numpy()
        self.pmass = pool["mass"].to_numpy(dtype=np.float64)

        # Mass-sorted index for +-15ppm fallback decoys
        self._mass_order = np.argsort(self.pmass)
        self._pmass_s = self.pmass[self._mass_order]

        # Formula -> array of pool indices for HARD SAME-FORMULA ISOMER sampling!
        fm_buckets = defaultdict(list)
        for i, fm in enumerate(self.pform):
            if fm:
                fm_buckets[fm].append(i)
        self.fm_index = {fm: np.asarray(idxs, dtype=np.int32) for fm, idxs in fm_buckets.items() if len(idxs) >= 2}
        del fm_buckets

        npk = pd.read_parquet(PUB / "np_knowledge/natural_products.parquet", columns=["ik14", "scorer_key"])
        npk_keys = set(npk["ik14"].dropna().astype(str).str[:14]) | set(npk["scorer_key"].dropna().astype(str).str[:14])
        p_innpk = np.array([k in npk_keys for k in self.pkeys], dtype=bool)
        p_excl = np.array([k in exclude_ks for k in self.pkeys], dtype=bool) if exclude_ks else np.zeros(len(self.pkeys), dtype=bool)

        # 100% competition train.parquet mmap cache (ZERO external data!)
        self.off = np.load(CACHE / "spec_off.npy")
        self.mz = np.load(CACHE / "spec_mz.npy", mmap_mode="r")
        self.it = np.load(CACHE / "spec_it.npy", mmap_mode="r")
        meta = np.load(CACHE / "spec_meta.npz")
        self.pid = meta["pid"].astype(np.int64)
        self.adduct = meta["adduct_ix"].astype(np.int64)
        self.mode = meta["mode"].astype(np.int8)
        self.prec = meta["prec"].astype(np.float64)
        self.ce = meta["ce"].astype(np.float64)
        self.is_timstof = meta["is_timstof"].astype(np.int8)
        self.in_test_mz = meta["in_test_mz"].astype(np.int8)

        # Filter strictly to monomer single-charge adducts compatible with C2MS physics
        # (removes ~268k [2M+Na]+/[2M+H]+/[2M-H]- dimers and mis-signed polarity rows!)
        if mono_filter:
            pos_mono_ix = {FPNET_ADDUCT_IX[a] for a in ("[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+") if a in FPNET_ADDUCT_IX}
            neg_mono_ix = {FPNET_ADDUCT_IX[a] for a in ("[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M+HCOO]-", "[M+C2H4O2-H]-", "[M+CH3COO]-") if a in FPNET_ADDUCT_IX}
            valid_row = (
                ((self.mode > 0) & np.isin(self.adduct, list(pos_mono_ix)))
                | ((self.mode <= 0) & np.isin(self.adduct, list(neg_mono_ix)))
            )
            valid_idx = np.flatnonzero(valid_row)
            log(f"[C2MSV4TrainData] Monomer adduct filter kept {len(valid_idx):,}/{len(self.pid):,} rows ({100*len(valid_idx)/len(self.pid):.1f}%)")
        else:
            valid_idx = np.arange(len(self.pid), dtype=np.int64)
            log(f"[C2MSV4TrainData] Using all {len(valid_idx):,} train.parquet rows (exact task-17034 Triple-Crown mode)")

        # Build (pid, mode) groups strictly over monomer-valid rows!
        gkey = self.pid[valid_idx] * 2 + (self.mode[valid_idx] > 0).astype(np.int64)
        local_ord = np.argsort(gkey, kind="mergesort")
        order = valid_idx[local_ord]
        ks = gkey[local_ord]
        bounds = np.flatnonzero(np.diff(ks)) + 1
        self.grp_order = order
        self.gs = np.concatenate([[0], bounds])
        self.ge = np.concatenate([bounds, [len(ks)]])

        rep = self.grp_order[self.gs]
        rep_pid = self.pid[rep]
        rep_ok = ~p_excl[rep_pid]
        rep_np = p_innpk[rep_pid] & rep_ok
        rep_neg = (self.mode[rep] <= 0) & rep_ok
        rep_pos = (self.mode[rep] > 0) & rep_ok
        rep_tims = (self.is_timstof[rep] > 0) & rep_ok
        rep_tmz = (self.in_test_mz[rep] > 0)

        # 4 clean 100%-train.parquet domains:
        #   0: trainNP (pos + neg, 35%)
        #   1: timsTOF pos in_test_mz (30%)
        #   2: NEGATIVE-MODE timsTOF + NP (25% — supercharges ICE+GL-blind [M-H]- channel!)
        #   3: Broad train.parquet anchor (10%)
        self.dom_np = np.where(rep_np)[0]
        np_w = np.where(rep_tmz[self.dom_np], 1.8, 1.0) * np.where(self.mode[rep[self.dom_np]] <= 0, 1.4, 1.0)
        self.dom_np_p = np_w / np_w.sum()

        self.dom_tims_pos = np.where(rep_tims & rep_pos & rep_tmz & (~rep_np))[0]
        self.dom_neg_focus = np.where(rep_neg & (rep_tims | rep_np))[0]
        neg_w = np.where(rep_np[self.dom_neg_focus], 2.0, 1.0) * np.where(rep_tmz[self.dom_neg_focus], 1.5, 1.0)
        self.dom_neg_p = neg_w / neg_w.sum()

        self.dom_gen = np.where(rep_ok)[0]
        # Polarity-specialist buckets (100% train.parquet-pure)
        self.dom_neg_np = np.where(rep_neg & rep_np)[0]
        neg_np_w = np.where(rep_tmz[self.dom_neg_np], 1.8, 1.0) * np.where(rep_tims[self.dom_neg_np], 1.5, 1.0)
        self.dom_neg_np_p = neg_np_w / neg_np_w.sum() if len(self.dom_neg_np) else np.array([])
        self.dom_neg_tims = np.where(rep_neg & rep_tims & rep_tmz & (~rep_np))[0]
        self.dom_neg_broad = np.where(rep_neg)[0]

        self.dom_pos_np = np.where(rep_pos & rep_np)[0]
        pos_np_w = np.where(rep_tmz[self.dom_pos_np], 1.8, 1.0) * np.where(rep_tims[self.dom_pos_np], 1.5, 1.0)
        self.dom_pos_np_p = pos_np_w / pos_np_w.sum() if len(self.dom_pos_np) else np.array([])
        self.dom_pos_broad = np.where(rep_pos)[0]
        log(
            f"[C2MSV4TrainData] polarity={self.polarity} | multi-isomer formulas={len(self.fm_index):,} | "
            f"trainNP={len(self.dom_np):,} | timsTOF_pos={len(self.dom_tims_pos):,} | "
            f"neg_focus={len(self.dom_neg_focus):,} (neg_np={len(self.dom_neg_np):,}, neg_tims={len(self.dom_neg_tims):,}) | "
            f"pre-cached graphs={len(self.graphs):,}"
        )

    def get_graph(self, smi: str):
        if smi in self.graphs:
            return self.graphs[smi]
        if smi in self._bad_smis:
            return None
        try:
            g = extract_c2ms_v3_graph(smi, max_atoms=112, max_bonds=128, max_frags=384)
        except Exception:
            g = None
        if g is None:
            self._bad_smis.add(smi)
            return None
        if len(self.graphs) < 120000:
            self.graphs[smi] = g
        return g

    def sample_hard_isomer_decoys(self, pid_true: int, k_need: int) -> Tuple[List[dict], bool]:
        k_true = self.pkeys[pid_true]
        fm = self.pform[pid_true]
        nm = float(self.pmass[pid_true])
        out_gs, seen = [], {k_true}
        used_sf = False
        sf_target = max(1, k_need - 2)
        if fm and fm in self.fm_index:
            arr = self.fm_index[fm]
            take = min(len(arr), sf_target * 4 + 4)
            picks = arr[self.rng.choice(len(arr), size=take, replace=False)]
            for ci in picks:
                ck = self.pkeys[ci]
                if ck in seen:
                    continue
                g = self.get_graph(self.psmi[ci])
                if g is not None:
                    seen.add(ck)
                    out_gs.append(g)
                    used_sf = True
                    if len(out_gs) >= sf_target:
                        break
        if len(out_gs) < k_need:
            tol = max(0.006, nm * 15e-6)
            lo = int(np.searchsorted(self._pmass_s, nm - tol, side="left"))
            hi = int(np.searchsorted(self._pmass_s, nm + tol, side="right"))
            if hi - lo < (k_need - len(out_gs)) + 3:
                tol2 = max(0.04, nm * 100e-6)
                lo = int(np.searchsorted(self._pmass_s, nm - tol2, side="left"))
                hi = int(np.searchsorted(self._pmass_s, nm + tol2, side="right"))
            if hi > lo:
                rem = k_need - len(out_gs)
                picks = self._mass_order[self.rng.choice(np.arange(lo, hi), size=min(hi - lo, rem * 5 + 4), replace=False)]
                for ci in picks:
                    ck = self.pkeys[ci]
                    if ck in seen:
                        continue
                    g = self.get_graph(self.psmi[ci])
                    if g is not None:
                        seen.add(ck)
                        out_gs.append(g)
                        if len(out_gs) >= k_need:
                            break
        return out_gs, used_sf

    def sample_contrastive_batch(self, n_groups: int = 4, n_decoys: int = 5):
        recs, group_slices = [], []
        sf_cnt = neg_cnt = 0
        tries = 0
        while len(group_slices) < n_groups and tries < n_groups * 8:
            tries += 1
            if self.polarity == "neg_only":
                dom = int(self.rng.choice(3, p=[0.50, 0.35, 0.15]))
                if dom == 0:
                    g = int(self.rng.choice(self.dom_neg_np, p=self.dom_neg_np_p))
                elif dom == 1:
                    g = int(self.dom_neg_tims[int(self.rng.integers(0, len(self.dom_neg_tims)))])
                else:
                    g = int(self.dom_neg_broad[int(self.rng.integers(0, len(self.dom_neg_broad)))])
            elif self.polarity == "pos_only":
                dom = int(self.rng.choice(3, p=[0.45, 0.40, 0.15]))
                if dom == 0:
                    g = int(self.rng.choice(self.dom_pos_np, p=self.dom_pos_np_p))
                elif dom == 1:
                    g = int(self.dom_tims_pos[int(self.rng.integers(0, len(self.dom_tims_pos)))])
                else:
                    g = int(self.dom_pos_broad[int(self.rng.integers(0, len(self.dom_pos_broad)))])
            else:
                dom = int(self.rng.choice(4, p=[0.35, 0.30, 0.25, 0.10]))
                if dom == 0:
                    g = int(self.rng.choice(self.dom_np, p=self.dom_np_p))
                elif dom == 1:
                    g = int(self.dom_tims_pos[int(self.rng.integers(0, len(self.dom_tims_pos)))])
                elif dom == 2:
                    g = int(self.rng.choice(self.dom_neg_focus, p=self.dom_neg_p))
                else:
                    g = int(self.dom_gen[int(self.rng.integers(0, len(self.dom_gen)))])

            members = self.grp_order[self.gs[g] : self.ge[g]]
            i = int(members[int(self.rng.integers(0, len(members)))])
            pid = int(self.pid[i])
            g_true = self.get_graph(self.psmi[pid])
            if g_true is None:
                continue
            dec_gs, used_sf = self.sample_hard_isomer_decoys(pid, n_decoys)
            if len(dec_gs) < 2:
                continue

            s0_i, s1_i = int(self.off[i]), int(self.off[i + 1])
            mz = np.array(self.mz[s0_i:s1_i], dtype=np.float64)
            it = np.array(self.it[s0_i:s1_i], dtype=np.float64)
            prec = float(self.prec[i])
            ce_v = float(self.ce[i])
            if not np.isfinite(ce_v) or ce_v <= 0.0:
                ce_v = 30.0
            mode = 1.0 if self.mode[i] > 0 else -1.0
            add = IX_TO_ADDUCT.get(int(self.adduct[i]), "[M+H]+" if mode > 0 else "[M-H]-")
            if add == "<unk>":
                add = "[M+H]+" if mode > 0 else "[M-H]-"
            sibs = []
            if len(members) > 1:
                others = [int(j) for j in members if int(j) != i]
                for j in self.rng.choice(others, size=min(2, len(others)), replace=False):
                    a0, a1 = int(self.off[j]), int(self.off[j + 1])
                    cj = float(self.ce[j])
                    cj = cj if (np.isfinite(cj) and cj > 0.0) else 30.0
                    sibs.append((np.array(self.mz[a0:a1], dtype=np.float64), np.array(self.it[a0:a1], dtype=np.float64), cj))

            sp = prepare_clean_f1234_spectrum(mz, it, prec, ce_v, sibling_specs=sibs or None, max_peaks=96)
            base_sp = {**sp, "adduct": add, "ion_mode": mode, "prec_mz": prec, "ce_ev": ce_v}
            start = len(recs)
            recs.append({"graph": g_true, **base_sp})
            for dg in dec_gs:
                recs.append({"graph": dg, **base_sp})
            group_slices.append((start, len(recs)))
            sf_cnt += int(used_sf)
            neg_cnt += int(mode < 0)
        return collate_c2ms_v3_records(recs), group_slices, sf_cnt, neg_cnt


class C2MSV4TripleZeroLeakageEval:
    """Strictly zero-leakage evaluator across:
      1) `valNP150` Positive (`n=150`, Enveda `timsTOF`, exact valNP150_full_bench top-25 candidates!)
      2) `valNP150` NEGATIVE-ONLY (`n=134`, Enveda `timsTOF` `[M-H]-` — ICE+GL-blind regime!)
      3) `expA` Non-Enveda GNPS (`n=150`: Solo MRR/H@1 + exact Cell-47 3-model `[0.65, 0.65, 0.35]` MRR!)
    """

    def __init__(self, dev: torch.device):
        self.dev = dev
        # 1. valNP150 Pos & Neg panels from exact valNP150_full_bench.pkl.gz + train.parquet
        b = pickle.load(gzip.open(SCR / "tj_eval_bundles_ds/valNP150_full_bench.pkl.gz", "rb"))
        meta, unions = b["meta"], b["unions"]
        val_ks = {str(m["tkey"])[:14] for m in meta}
        self.val_ks = set(val_ks)

        tr = pd.read_parquet(
            SCR / "comp_data/train.parquet",
            columns=[
                "inchikey14", "precursor_mz", "adduct", "ionization_mode",
                "collision_energy_ev", "collision_energy_orig", "collision_energy_orig_units",
                "ms2_mzs", "ms2_normalized_intensities",
            ],
            filters=[("inchikey14", "in", list(val_ks))],
        )
        tr["k14"] = tr["inchikey14"].astype(str).str[:14]
        pos_mono_set = {"[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+"}
        neg_mono_set = {"[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M+HCOO]-", "[M+C2H4O2-H]-", "[M+CH3COO]-", "[M+FA-H]-"}
        pos_sp = defaultdict(list)
        neg_sp = defaultdict(list)
        for r in tr.itertuples(index=False):
            im = str(r.ionization_mode).lower()
            pol = 1.0 if "pos" in im else -1.0
            add = str(r.adduct or ("[M+H]+" if pol > 0 else "[M-H]-"))
            if pol > 0 and add not in pos_mono_set:
                continue
            if pol < 0 and add not in neg_mono_set:
                continue
            ce = parse_ce(r.collision_energy_ev, str(r.collision_energy_orig_units or "eV"), str(r.collision_energy_orig or ""))
            item = (np.asarray(r.ms2_mzs, dtype=np.float64), np.asarray(r.ms2_normalized_intensities, dtype=np.float64), float(r.precursor_mz), pol, add, ce)
            if pol > 0:
                pos_sp[r.k14].append(item)
            else:
                neg_sp[r.k14].append(item)

        def _prep_3ce(raw_list):
            if not raw_list:
                return []
            raw_list = sorted(raw_list, key=lambda x: x[5])
            sel = raw_list if len(raw_list) <= 3 else [raw_list[0], raw_list[len(raw_list) // 2], raw_list[-1]]
            out = []
            for idx, (mz, it, prec, pol, add, ce_v) in enumerate(sel):
                sibs = [(g[0], g[1], g[5]) for j, g in enumerate(sel) if j != idx]
                psp = prepare_clean_f1234_spectrum(mz, it, prec, ce_v, sibling_specs=sibs or None, max_peaks=96)
                out.append({**psp, "adduct": add, "ion_mode": pol, "prec_mz": prec, "ce_ev": ce_v})
            return out

        self.np_pos_panel, self.np_neg_panel = [], []
        need_smis = set()
        for idx, m in enumerate(meta):
            tk = str(m["tkey"])[:14]
            uni = unions[idx] if isinstance(unions, list) else unions.get(idx, unions.get(m["mol"], {}))
            items = sorted(uni.items(), key=lambda kv: -float(kv[1].get("fp_sc", -1e9)))
            top_items = items[:25]
            if tk in uni and not any(k == tk for k, _ in top_items):
                top_items = top_items[:24] + [(tk, uni[tk])]
            if not any(k == tk for k, _ in top_items):
                continue
            cands, smi_to_ik, smi_to_fm = [], {}, {}
            for k, info in top_items:
                s = str(info.get("smi", ""))
                mol = Chem.MolFromSmiles(s)
                if mol is None:
                    continue
                cands.append(s)
                smi_to_ik[s] = str(k)[:14]
                smi_to_fm[s] = rdMolDescriptors.CalcMolFormula(mol)
                need_smis.add(s)
            if tk not in smi_to_ik.values() or len(cands) < 3:
                continue
            ps = _prep_3ce(pos_sp.get(tk, []))
            if ps:
                self.np_pos_panel.append(dict(mid=f"P{idx}", tkey=tk, specs=ps, cands=cands, smi_to_ik=smi_to_ik, smi_to_fm=smi_to_fm))
            ns = _prep_3ce(neg_sp.get(tk, []))
            if ns:
                self.np_neg_panel.append(dict(mid=f"N{idx}", tkey=tk, specs=ns, cands=cands, smi_to_ik=smi_to_ik, smi_to_fm=smi_to_fm))

        # 2. expA Non-Enveda GNPS (n=150) from expA_gnps150_3fw_cache.pkl
        ea = pickle.load(open(SCR / "expA_gnps150_3fw_cache.pkl", "rb"))
        self.ea_panel = ea["panel"]
        self.ea_gl = ea["gl_w75"]
        self.ea_ice = ea["ice_opta"]
        self.ea_ks = {str(m["ik"])[:14] for m in self.ea_panel}
        self.ea_specs = {}
        for idx, m in enumerate(self.ea_panel):
            sp = m["sp"]
            ce_v = parse_ce(sp.get("ce_ev"), str(sp.get("ce_units", "eV")), str(sp.get("ce_orig", "")))
            psp = prepare_clean_f1234_spectrum(
                np.asarray(sp["mz"], dtype=np.float64),
                np.asarray(sp["it"], dtype=np.float64),
                float(sp["prec"]),
                ce_v,
                sibling_specs=None,
                max_peaks=96,
            )
            self.ea_specs[f"E{idx}"] = [{**psp, "adduct": str(sp.get("adduct", "[M+H]+")), "ion_mode": 1.0, "prec_mz": float(sp["prec"]), "ce_ev": ce_v}]
            for s in m["cands"]:
                need_smis.add(s)

        # Load gl_fuse for exact Cell-47 rerank_multi on expA
        sys.path.insert(0, str(PUB / "glacier"))
        import gl_fuse as _gl_fuse
        self.gl_fuse = _gl_fuse

        self.eval_graphs = parallel_extract_graphs(list(need_smis), max_workers=8)
        self.pos_batches = self._build_panel_batches(self.np_pos_panel, bs=96)
        self.neg_batches = self._build_panel_batches(self.np_neg_panel, bs=96)
        self.ea_batches = self._build_ea_batches(bs=96)
        log(
            f"[TripleEval] ready: valNP150_POS={len(self.np_pos_panel)} ({sum(len(m) for _, m in self.pos_batches):,} pairs) | "
            f"valNP150_NEG={len(self.np_neg_panel)} ({sum(len(m) for _, m in self.neg_batches):,} pairs) | "
            f"expA_GNPS={len(self.ea_panel)} ({sum(len(m) for _, m in self.ea_batches):,} pairs)"
        )

    def _build_panel_batches(self, panel: List[dict], bs: int = 96):
        recs, meta = [], []
        for m in panel:
            mid = m["mid"]
            for s in m["cands"]:
                g = self.eval_graphs.get(s)
                if g is None:
                    continue
                for sp in m["specs"]:
                    recs.append({"graph": g, **sp})
                    meta.append((mid, s))
        return [(collate_c2ms_v3_records(recs[i : i + bs]), meta[i : i + bs]) for i in range(0, len(recs), bs)]

    def _build_ea_batches(self, bs: int = 96):
        recs, meta = [], []
        for idx, m in enumerate(self.ea_panel):
            mid = f"E{idx}"
            sps = self.ea_specs[mid]
            for s in m["cands"]:
                g = self.eval_graphs.get(s)
                if g is None:
                    continue
                for sp in sps:
                    recs.append({"graph": g, **sp})
                    meta.append((idx, s))
        return [(collate_c2ms_v3_records(recs[i : i + bs]), meta[i : i + bs]) for i in range(0, len(recs), bs)]

    @torch.no_grad()
    def _score_batches(self, model, batches) -> Dict[Any, Dict[str, float]]:
        model.eval()
        acc = defaultdict(list)
        for batch_cpu, meta in batches:
            bg = {k: (v.float() if v.dtype == torch.float64 else v).to(self.dev) for k, v in batch_cpu.items()}
            lq, sl = model(bg)
            met = compute_c2ms_v3_metrics(lq.cpu(), sl.cpu(), batch_cpu, model.cfg.sigma_mz_da, model.cfg.tau_mz_da)
            cs = met["combo_score"].numpy()
            for (mid, s), v in zip(meta, cs):
                acc[(mid, s)].append(float(v))
        out = defaultdict(dict)
        for (mid, s), vs in acc.items():
            out[mid][s] = float(np.mean(vs))
        return dict(out)

    def _metrics_panel(self, panel: List[dict], scores: dict) -> Dict[str, float]:
        mrrs, casmis, h1s, sf_mrrs, true_sims, margins = [], [], [], [], [], []
        for m in panel:
            sc_map = scores.get(m["mid"], {})
            scored = [(s, float(sc_map[s])) for s in m["cands"] if s in sc_map and math.isfinite(float(sc_map[s]))]
            if not scored:
                continue
            scored.sort(key=lambda x: -x[1])
            tk = m["tkey"]
            rk = [m["smi_to_ik"][s] for s, _ in scored]
            t_pair = next(((s, v) for s, v in scored if m["smi_to_ik"][s] == tk), None)
            d_vals = [v for s, v in scored if m["smi_to_ik"][s] != tk]
            if t_pair is not None and d_vals:
                true_sims.append(t_pair[1])
                margins.append(t_pair[1] - float(np.mean(d_vals)))
                t_fm = m["smi_to_fm"].get(t_pair[0], "")
                if t_fm:
                    sf_sc = [(s, v) for s, v in scored if m["smi_to_fm"].get(s, "") == t_fm]
                    if len(sf_sc) >= 2:
                        sf_r = next((r for r, (s, _) in enumerate(sf_sc) if m["smi_to_ik"][s] == tk), None)
                        if sf_r is not None:
                            sf_mrrs.append(1.0 / (sf_r + 1))
            r_hit = next((r for r, k in enumerate(rk[:25]) if k == tk), None)
            if r_hit is None:
                mrrs.append(0.0); casmis.append(0.0); h1s.append(0.0)
            else:
                mrrs.append(1.0 / (r_hit + 1))
                casmis.append(1.0 if r_hit == 0 else (0.75 if r_hit < 5 else 0.5))
                h1s.append(1.0 if r_hit == 0 else 0.0)
        return dict(
            n=len(mrrs),
            mrr=float(np.mean(mrrs)) if mrrs else 0.0,
            sf_mrr=float(np.mean(sf_mrrs)) if sf_mrrs else 0.0,
            h1=float(np.mean(h1s)) if h1s else 0.0,
            casmi=float(np.mean(casmis)) if casmis else 0.0,
            true_sim=float(np.mean(true_sims)) if true_sims else 0.0,
            margin=float(np.mean(margins)) if margins else 0.0,
        )

    def _metrics_expA(self, ea_scores: dict) -> Dict[str, float]:
        N = len(self.ea_panel)
        c2_list = [ea_scores.get(i, {}) for i in range(N)]
        mrr_s = h1_s = 0.0
        for m, d in zip(self.ea_panel, c2_list):
            cs = m["cands"]
            vals = np.array([float(d.get(c, -1e9)) for c in cs])
            rk = int((vals[1:] >= vals[0]).sum()) + 1
            mrr_s += 1.0 / rk
            h1_s += (rk == 1)
        tot_mrr = 0.0
        for seed in range(5):
            rng_r = np.random.default_rng(123 + seed * 1000)
            for idx, m in enumerate(self.ea_panel):
                cs = m["cands"]
                n_c = len(cs)
                r0 = min(int(rng_r.choice([0, 1, 2, 3, 4, 5], p=[0.45, 0.20, 0.15, 0.10, 0.05, 0.05])), n_c - 1)
                perm = list(range(1, n_c))
                rng_r.shuffle(perm)
                perm.insert(r0, 0)
                cp = [cs[i] for i in perm]
                smaps = [self.ea_ice[idx], self.ea_gl[idx], c2_list[idx]]
                o = self.gl_fuse.rerank_multi(cp, None, [1.0 / (i + 1) for i in range(n_c)], ["F"] * n_c, smaps, [0.65, 0.65, 0.35], top_n=25, min_covered=2)
                rk = [cp[i] for i in o].index(cs[0]) + 1
                tot_mrr += 1.0 / rk
        return dict(solo_mrr=float(mrr_s / N), solo_h1=float(h1_s / N), m3_mrr=float(tot_mrr / (N * 5)))

    def evaluate(self, model) -> Dict[str, Any]:
        pos_sc = self._score_batches(model, self.pos_batches)
        neg_sc = self._score_batches(model, self.neg_batches)
        ea_sc = self._score_batches(model, self.ea_batches)
        if self.dev.type == "mps":
            torch.mps.empty_cache()
        return dict(
            pos=self._metrics_panel(self.np_pos_panel, pos_sc),
            neg=self._metrics_panel(self.np_neg_panel, neg_sc),
            expA=self._metrics_expA(ea_sc),
        )


def wise_blend(base_sd: dict, ft_sd: dict, alpha: float) -> dict:
    out = {}
    for k, v0 in base_sd.items():
        v1 = ft_sd[k]
        if v0.is_floating_point():
            out[k] = ((1.0 - alpha) * v0.float() + alpha * v1.float()).to(v0.dtype)
        else:
            out[k] = v1.clone()
    return out


def fmt_res(tag: str, res: dict, base: Optional[dict] = None) -> str:
    p, n, e = res["pos"], res["neg"], res["expA"]
    dp = f"({p['mrr']-base['pos']['mrr']:+.4f})" if base else ""
    dn = f"({n['mrr']-base['neg']['mrr']:+.4f})" if base else ""
    de = f"({e['solo_mrr']-base['expA']['solo_mrr']:+.4f})" if base else ""
    return (
        f"  [{tag}] POS(n={p['n']}): MRR={p['mrr']:.4f}{dp} SF={p['sf_mrr']:.4f} H1={100*p['h1']:.1f}% | "
        f"NEG(n={n['n']}): MRR={n['mrr']:.4f}{dn} SF={n['sf_mrr']:.4f} H1={100*n['h1']:.1f}% | "
        f"expA_GNPS: solo={e['solo_mrr']:.4f}{de} 3m={e['m3_mrr']:.4f}"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=SCR / "optA_c2ms_v4")
    ap.add_argument("--init", type=Path, default=SCR / "ds_v91_c2ms_code/c2ms_v3_swa_fp16.pt")
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--groups", type=int, default=4)
    ap.add_argument("--n-decoys", type=int, default=5)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3.5e-5)
    ap.add_argument("--tsallis-q", type=float, default=0.65, help="Commitment Tuning Tsallis q in (0, 1]; 1.0=standard InfoNCE.")
    ap.add_argument("--tau", type=float, default=0.10)
    ap.add_argument("--eval-every", type=int, default=300)
    ap.add_argument("--eval-alphas", type=str, default="0.50,0.75,1.00")
    ap.add_argument("--skip-base-eval", action="store_true")
    ap.add_argument("--no-mono-filter", action="store_true")
    ap.add_argument("--polarity", type=str, default="dual", choices=("dual", "neg_only", "pos_only"))
    ap.add_argument("--seed", type=int, default=4041)
    ap.add_argument("--mode", type=str, default="fold0", choices=("fold0", "prod"))
    ap.add_argument("--prod-alpha", type=float, default=0.75)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)
    log(
        f"=== C2MS-v4 Option-A 100% train.parquet-Pure ({args.mode}) | dev={dev} | "
        f"steps={args.steps} G={args.groups}x(1+{args.n_decoys}) accum={args.grad_accum} "
        f"lr={args.lr:.1e} tsallis_q={args.tsallis_q:.2f} tau={args.tau:.2f} ==="
    )

    gcache_p = SCR / "c2ms_v3_np_train_graphs.pkl"
    train_graphs = pickle.load(open(gcache_p, "rb")) if gcache_p.is_file() else {}
    ev = C2MSV4TripleZeroLeakageEval(dev) if args.mode == "fold0" else None
    excl = (ev.val_ks | ev.ea_ks) if ev is not None else set()
    data = C2MSV4TrainData(train_graphs, seed=args.seed, exclude_ks=excl, mono_filter=not args.no_mono_filter, polarity=args.polarity)

    model = load_c2ms_v3_checkpoint(args.init, device=dev)
    base_sd = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()}
    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    base_res = None
    if ev is not None:
        if args.skip_base_eval:
            base_res = dict(
                pos=dict(n=149, mrr=0.5649, sf_mrr=0.5498, h1=0.3826, casmi=0.7366),
                neg=dict(n=133, mrr=0.5874, sf_mrr=0.5808, h1=0.4286, casmi=0.7519),
                expA=dict(solo_mrr=0.7823, solo_h1=0.6667, m3_mrr=0.8363),
            )
            log(fmt_res("BASE c2ms_v3_swa (cached)", base_res))
        else:
            base_res = ev.evaluate(model)
            log(fmt_res("BASE c2ms_v3_swa", base_res))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-2)
    warm = max(60, int(0.08 * args.steps))

    def lr_scale(st: int) -> float:
        if st < warm:
            return float(st + 1) / float(warm)
        prog = float(st - warm) / float(max(1, args.steps - warm))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)
    t0 = time.time()
    spec_acc = contr_acc = 0.0
    n_acc = sf_tot = neg_tot = 0
    snaps = {}
    all_evals = []

    model.train()
    opt.zero_grad(set_to_none=True)
    for step in range(1, args.steps + 1):
        for _ in range(args.grad_accum):
            batch_cpu, group_slices, sf_c, neg_c = data.sample_contrastive_batch(args.groups, args.n_decoys)
            if not group_slices:
                continue
            sf_tot += sf_c
            neg_tot += neg_c
            bg = {k: (v.float() if v.dtype == torch.float64 else v).to(dev) for k, v in batch_cpu.items()}
            lq, sl = model(bg)
            met = compute_c2ms_v3_metrics(lq.cpu(), sl.cpu(), batch_cpu, model.cfg.sigma_mz_da, model.cfg.tau_mz_da)
            sc = met["combo_score"]
            l_spec_list, l_contr_list = [], []
            for s0, s1 in group_slices:
                l_spec_list.append(met["loss"][s0])
                if s1 - s0 >= 2:
                    log_p0 = F.log_softmax(sc[s0:s1] / float(args.tau), dim=0)[0]
                    if args.tsallis_q >= 0.999:
                        l_contr_list.append(-log_p0)
                    else:
                        omq = 1.0 - float(args.tsallis_q)
                        l_contr_list.append((1.0 - torch.exp(omq * log_p0)) / omq)
            l_spec = torch.stack(l_spec_list).mean()
            l_contr = torch.stack(l_contr_list).mean() if l_contr_list else torch.zeros_like(l_spec)
            loss = (0.50 * l_spec + 0.50 * l_contr) / float(args.grad_accum)
            if torch.isfinite(loss):
                loss.backward()
                spec_acc += float(l_spec.item())
                contr_acc += float(l_contr.item())
                n_acc += 1
            del bg, lq, sl, met, sc, l_spec, l_contr, loss

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.is_floating_point():
                    ema_sd[k].mul_(0.995).add_(v, alpha=0.005)
                else:
                    ema_sd[k].copy_(v)

        if dev.type == "mps" and step % 25 == 0:
            torch.mps.empty_cache()

        if step % 50 == 0 or step == args.steps:
            dt = time.time() - t0
            den = max(1, n_acc)
            log(
                f"  [c2ms_v4 q={args.tsallis_q:.2f}] step {step:4d}/{args.steps} | "
                f"spec={spec_acc/den:.4f} contr={contr_acc/den:.4f} sf={sf_tot} neg={neg_tot} "
                f"lr={sched.get_last_lr()[0]:.2e} | {dt:.1f}s ({dt/step:.2f}s/st)"
            )
            spec_acc = contr_acc = 0.0
            n_acc = sf_tot = neg_tot = 0

        if ev is not None and (step % args.eval_every == 0 or step == args.steps):
            snap_cpu = {k: v.detach().cpu().float().clone() for k, v in ema_sd.items()}
            snaps[step] = snap_cpu
            save_fp16_c2ms_v3_ckpt(model.cfg, snap_cpu, args.out / f"c2ms_v4_f0_q{args.tsallis_q:.2f}_step{step}_raw.pt", [])
            log(f"=== Zero-Leakage Triple WiSE Sweep @ step={step} (q={args.tsallis_q:.2f}) ===")
            m_eval = copy.deepcopy(model).eval()
            eval_alphas = [float(x.strip()) for x in args.eval_alphas.split(",") if x.strip()]
            for a in eval_alphas:
                sd_a = {k: v.to(dev) for k, v in wise_blend(base_sd, snap_cpu, a).items()}
                m_eval.load_state_dict(sd_a, strict=True)
                res = ev.evaluate(m_eval)
                log(fmt_res(f"st={step:4d} a={a:.2f}", res, base_res))
                all_evals.append(dict(step=step, alpha=a, **res))
            del m_eval
            model.train()
            (args.out / f"c2ms_v4_f0_q{args.tsallis_q:.2f}_report.json").write_text(
                json.dumps(dict(tsallis_q=args.tsallis_q, steps=args.steps, lr=args.lr, base=base_res, sweeps=all_evals), indent=2)
            )

    if args.mode == "prod":
        raw_cpu = {k: v.detach().cpu().float().clone() for k, v in ema_sd.items()}
        prod_sd = wise_blend(base_sd, raw_cpu, args.prod_alpha)
        out_p = args.out / f"c2ms_v4_optA_q{args.tsallis_q:.2f}_w{int(round(args.prod_alpha*100))}_fp16.pt"
        save_fp16_c2ms_v3_ckpt(model.cfg, prod_sd, out_p, [dict(mode="prod", steps=args.steps, tsallis_q=args.tsallis_q, alpha=args.prod_alpha)])
        # Verify reload!
        chk_m = load_c2ms_v3_checkpoint(out_p, device=torch.device("cpu"))
        del chk_m
        log(f"SAVED & VERIFIED PRODUCTION {out_p} ({out_p.stat().st_size/1e6:.1f} MB)!")


if __name__ == "__main__":
    main()
