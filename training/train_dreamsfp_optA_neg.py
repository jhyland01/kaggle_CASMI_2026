#!/usr/bin/env python3
"""Train 100% Option-A Spotless Commitment-Tuned `DreamsFP-D2-OptA-NEG` on Apple Silicon MPS!

Compliance (100% Option-A Spotless — Rule 745072 / 745841 / 750330):
  - Pretrained init: ONLY public MIT `dmitriigluzdov/casmi26-pubchem-popularity-prior/dreams/dreamsfp_d2.pt`
    (DreaMS SSL backbone Bushuiev et al., Nature Biotech 2025 MIT + competition `train.parquet`).
  - Fine-tuning data: ONLY `fpnet_timstof_cache` (100% strictly competition `train.parquet`, ZERO `extlib2`,
    ZERO `open_ms2`, ZERO external spectral libraries, ZERO Fold-0 / `valNP150` / `All-450` / `UNSEEN_159` overlap!).
  - License: MIT (original code — Team Molecool bois).

Scientific Innovation (Targeting the `ICE=0, GL=0` `NEG-ONLY` Stratum, ~6.8% of Test):
  1. Polarity-Focused Batching: `75%` NEGATIVE-mode (`40%` NEG-NP + `20%` NEG-timsTOF 230-480Da + `15%` NEG-gen)
     + `25%` POSITIVE-mode anchor (prevents semantic/calibration drift on shared fingerprint bits).
  2. Hard Regioisomer Mining (`K=127`): `50%` Same-Formula Hard Regioisomers (`63`) + `50%` `+-15 ppm` MW (`64`).
  3. Commitment Tuning (Tsallis `q in (0, 1]`, default `q=0.75`) on contrastive ranking logits `sc`:
       `L_q = (1 - p_0^(1-q)) / (1-q)` -> smoothly downweights unsolvable/noisy negative-mode spectra (`p_0 << 1`)
       by `p_0^(1-q)` while preserving sharp discrimination on resolvable regioisomers!
  4. Fast Shared-Stem Fine-Tuning (`freeze_k=3`, unfreezing `L3..L6 + norm + head + elem_head`, ~152 MB FP16 delta):
     `600` steps at `bs=64` completes in ~4.5 min on Apple Silicon MPS and runs in `< 2.0s` on Kaggle T4 for all
     `NEG-ONLY` test molecules!

Zero-Leakage Evaluation Suite (`valNP150_NEG n=133` + `valNP150_POS n=149`):
  - Solo `DreamsFP` `MRR`, `Same-Formula MRR`, `H@1`, 3-fold stability.
  - Pure `NEG-ONLY` Forward+Inverse Synergy with Fold-0 zero-leakage `C2MS-v5-Soup (40/60 q65+q100)`.
  - Exact End-to-End TRUE `NEG-ONLY` (`Stage-1 fold_safe_fpnet -> raw_mono -> Cell 47 [1.00 C2 + 0.80 DreamsFP]`).
"""
from __future__ import annotations
import os

import argparse
import copy
import gzip
import importlib
import json
import math
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(SCR))

from route2.cell47_rawmono_helper import enforce_strict_monotonic
from route2.dreams_model import DreamsFP, dreams_fp_from_ckpt, fp_to_dreams_spec
from route2.v83_pool_fusion import (
    FPNET_ADDUCT_IX,
    _collate_fpnet,
    _fpnet_prep_peaks,
    _merge_peaks,
    compute_fpnet_bits,
)
from train_dreamsfp_np_specialist_f0 import NPDomainData, forward_split_stem, set_frozen_stem_mode


def _zscore_dict(d: Dict[str, float]) -> Dict[str, float]:
    vals = np.asarray(list(d.values()), dtype=np.float64)
    if len(vals) < 2:
        return {k: 0.0 for k in d}
    mu = float(vals.mean())
    sd = float(vals.std())
    if not math.isfinite(sd) or sd < 1e-8:
        return {k: 0.0 for k in d}
    return {k: float((v - mu) / sd) for k, v in d.items()}


def _zscore_raw_mono(order0: List[str], score_map: Dict[str, float]) -> Dict[str, float]:
    raw = enforce_strict_monotonic([float(score_map[s]) for s in order0])
    return _zscore_dict({s: v for s, v in zip(order0, raw)})


def _mrr_stats(ranked_cands_list: List[Tuple[str, List[str], Dict[str, str], Dict[str, str]]]) -> dict:
    mrrs, h1s, sfs = [], [], []
    for tk, order, smi_to_ik, smi_to_fm in ranked_cands_list:
        rk = 999
        t_fm = None
        for i, s in enumerate(order[:25], 1):
            if smi_to_ik.get(s) == tk:
                rk = i
                t_fm = smi_to_fm.get(s)
                break
        mrrs.append(1.0 / rk if rk <= 25 else 0.0)
        h1s.append(1.0 if rk == 1 else 0.0)
        if t_fm is not None:
            sf_ord = [s for s in order if smi_to_fm.get(s) == t_fm]
            if len(sf_ord) >= 2:
                srk = 999
                for j, s in enumerate(sf_ord[:25], 1):
                    if smi_to_ik.get(s) == tk:
                        srk = j
                        break
                sfs.append(1.0 / srk if srk <= 25 else 0.0)
    arr = np.asarray(mrrs, dtype=np.float64)
    n = len(arr)
    f3 = [float(arr[i::3].mean()) if len(arr[i::3]) else 0.0 for i in range(3)]
    return dict(
        n=n,
        mrr=float(arr.mean()) if n else 0.0,
        sf=float(np.mean(sfs)) if sfs else 0.0,
        h1=float(np.mean(h1s)) if h1s else 0.0,
        f3=f3,
        per_mol=arr,
    )


class NegFocusOptAData(NPDomainData):
    """100% `train.parquet`-ONLY Polarity-Focused Hard-Regioisomer Sampler."""

    def __init__(self, K: int = 127, ppm: float = 15.0, seed: int = 2029, neg_frac: float = 0.75):
        super().__init__(K=K, ppm=ppm, seed=seed)
        self.neg_frac = float(neg_frac)
        rep = self.grp_order[self.gs]
        rep_mode = self.mode[rep]
        is_neg = rep_mode < 0
        is_pos = rep_mode > 0

        pool_np = np.zeros(len(self.gs), dtype=bool)
        pool_np[self.g_np] = True
        pool_tims = np.zeros(len(self.gs), dtype=bool)
        pool_tims[self.g_tims] = True
        pool_gen = np.zeros(len(self.gs), dtype=bool)
        pool_gen[self.g_gen] = True

        self.g_neg_np = np.where(is_neg & pool_np)[0]
        self.g_neg_tims = np.where(is_neg & pool_tims)[0]
        self.g_neg_gen = np.where(is_neg & pool_gen)[0]
        self.g_pos_np = np.where(is_pos & pool_np)[0]
        self.g_pos_other = np.where(is_pos & (~pool_np))[0]

        def _mw(idxs):
            w = np.where(self.in_test_mz[rep[idxs]] > 0, 1.8, 1.0).astype(np.float64)
            return w / w.sum()

        self.p_neg_np = _mw(self.g_neg_np)
        self.p_pos_np = _mw(self.g_pos_np)
        print(
            f"[NegFocusOptAData] 100% train.parquet-ONLY | neg_frac={self.neg_frac:.2f} | "
            f"NEG groups: NP={len(self.g_neg_np):,} tims={len(self.g_neg_tims):,} gen={len(self.g_neg_gen):,} | "
            f"POS anchor: NP={len(self.g_pos_np):,} other={len(self.g_pos_other):,}",
            flush=True,
        )

    def _negatives(self, pos: np.ndarray) -> np.ndarray:
        """50% Same-Formula Hard Regioisomers + 50% `+-15 ppm` Mass-Window (`K=127`)."""
        B = len(pos)
        K = self.K
        K_sf = K // 2
        m = self.pmass[pos]
        tol = m * self.ppm * 1e-6
        lo = np.searchsorted(self.pmass, m - tol, "left")
        hi = np.searchsorted(self.pmass, m + tol, "right")
        out = np.empty((B, K), dtype=np.int64)
        n_pool = len(self.pmass)
        for r in range(B):
            p = int(pos[r])
            fs, fe = int(self.pid_fstart[p]), int(self.pid_fend[p])
            c_sf = None
            if (fe - fs) >= 2:
                sf_pos = self.rng.integers(fs, fe, K_sf)
                c_sf = self.f_order[sf_pos].astype(np.int64)
                bad = c_sf == p
                if np.any(bad):
                    alt = np.where(sf_pos[bad] + 1 < fe, sf_pos[bad] + 1, fs)
                    c_sf[bad] = self.f_order[alt]
            need_mw = K - (K_sf if c_sf is not None else 0)
            nw = int(hi[r] - lo[r])
            if nw <= 1:
                c_mw = self.rng.integers(0, n_pool, need_mw)
                c_mw[c_mw == p] = (p + 1) % n_pool
            else:
                c_mw = self.rng.integers(lo[r], hi[r], need_mw)
                bad = c_mw == p
                if np.any(bad):
                    c_mw[bad] = np.where(c_mw[bad] + 1 < hi[r], c_mw[bad] + 1, lo[r])
                if nw < 8:
                    kr = need_mw // 2
                    c_mw[kr:] = self.rng.integers(0, n_pool, need_mw - kr)
                    c_mw[kr:][c_mw[kr:] == p] = (p + 1) % n_pool
            if c_sf is not None:
                out[r, :K_sf] = c_sf
                out[r, K_sf:] = c_mw
            else:
                out[r, :] = c_mw
        return out

    def sample_neg_focus_batch(self, bs: int, merge_p: float, dev: torch.device, n_peaks: int = 100, neg_shift: bool = True):
        n_neg = int(round(bs * self.neg_frac))
        n_pos = bs - n_neg
        n_n_np = int(round(n_neg * 0.54))
        n_n_ti = int(round(n_neg * 0.27))
        n_n_ge = n_neg - n_n_np - n_n_ti
        n_p_np = int(round(n_pos * 0.65))
        n_p_ot = n_pos - n_p_np

        parts = []
        if n_n_np > 0:
            parts.append(self.rng.choice(self.g_neg_np, size=n_n_np, replace=False, p=self.p_neg_np))
        if n_n_ti > 0:
            parts.append(self.rng.choice(self.g_neg_tims, size=n_n_ti, replace=False))
        if n_n_ge > 0:
            parts.append(self.rng.choice(self.g_neg_gen, size=n_n_ge, replace=False))
        if n_p_np > 0:
            parts.append(self.rng.choice(self.g_pos_np, size=n_p_np, replace=False, p=self.p_pos_np))
        if n_p_ot > 0:
            parts.append(self.rng.choice(self.g_pos_other, size=n_p_ot, replace=False))
        gs = np.concatenate(parts)
        ids = np.array([self.grp_order[int(self.rng.integers(self.gs[g], self.ge[g]))] for g in gs], dtype=np.int64)
        items = [self._item(int(i), merge_p) for i in ids]
        mz_c, it_c, pad_c, prec_c, ad_c, ce_c, cek_c, mer_c, mod_c = _collate_fpnet(items, torch.device("cpu"))
        spec_t = fp_to_dreams_spec(mz_c, it_c, pad_c, prec_c, mod_c, n_peaks, neg_shift).to(dev)
        pos = self.pid[ids]
        negs = self._negatives(pos)
        cand_np = np.concatenate([pos[:, None], negs], axis=1)
        fp_c = np.unpackbits(self.pfp[cand_np], axis=-1)[:, :, : self.nbits].astype(np.float16)
        FPc = torch.from_numpy(fp_c).to(dev)
        return (
            (spec_t, ad_c.to(dev), ce_c.to(dev), cek_c.to(dev), mer_c.to(dev), mod_c.to(dev)),
            FPc[:, 0, :].float(),
            FPc,
            torch.from_numpy(self.elem[pos]).to(dev),
        )


def _extract_panel_views(raw_list: List[tuple], mode_val: float) -> List[dict]:
    """Exact same view builder as `route2/dreams_neg_helper.py` (individual + per-adduct merged)."""
    views = []
    by_a = defaultdict(list)
    unk_ix = FPNET_ADDUCT_IX.get("<unk>", 0)
    for mz, it, prec, add, ce_f in raw_list:
        ad_ix = FPNET_ADDUCT_IX.get(add, unk_ix)
        pm, pi = _fpnet_prep_peaks(mz, it, prec)
        if len(pm):
            views.append(dict(mz=pm, it=pi, prec=prec, adduct_ix=ad_ix, ce=ce_f, ce_known=1.0 if ce_f > 0 else 0.0, n_merged=1, mode=mode_val))
            by_a[(add, ad_ix)].append((mz, it, prec, ce_f))
    for (add, ad_ix), grp in by_a.items():
        if len(grp) >= 2:
            mmz, mit = _merge_peaks([(g[0], g[1]) for g in grp])
            prec_m = float(np.median([g[2] for g in grp]))
            pm, pi = _fpnet_prep_peaks(mmz, mit, prec_m)
            if len(pm):
                ces = [g[3] for g in grp if g[3] > 0]
                views.append(dict(mz=pm, it=pi, prec=prec_m, adduct_ix=ad_ix, ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0, n_merged=min(len(grp), 8), mode=mode_val))
    return views


class ValNP150NegPosEval:
    """Strictly Zero-Leakage Evaluator on `valNP150_NEG (n=133)` & `valNP150_POS (n=149)`.

    Precomputes:
      1. Frozen stem (`L0..L2`) outputs ONCE -> `<0.5s` per checkpoint eval!
      2. Fold-0-clean `C2MS-v5-Soup (40/60 q65+q100)` scores on `valNP150_NEG`!
      3. Fold-0-clean `fold_safe_fpnet/fpnet_fold0.pt` Stage-1 NEG-ONLY base scores on `valNP150_NEG`!
    """

    def __init__(self, dev: torch.device, D: NPDomainData, base_model: DreamsFP, freeze_k: int):
        self.dev = dev
        self.nbits = D.nbits
        self.freeze_k = freeze_k
        t0 = time.time()

        b = pickle.load(gzip.open(SCR / "tj_eval_bundles_ds/valNP150_full_bench.pkl.gz", "rb"))
        meta, unions = b["meta"], b["unions"]
        val_ks = {str(m["tkey"])[:14] for m in meta}

        tr = pd.read_parquet(
            SCR / "comp_data/train.parquet",
            columns=[
                "inchikey14", "precursor_mz", "adduct", "ionization_mode",
                "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities",
            ],
            filters=[("inchikey14", "in", list(val_ks))],
        )
        tr["k14"] = tr["inchikey14"].astype(str).str[:14]
        pos_mono_set = {"[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+"}
        neg_mono_set = {"[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M+HCOO]-", "[M+C2H4O2-H]-", "[M+CH3COO]-", "[M+FA-H]-"}
        pos_sp, neg_sp = defaultdict(list), defaultdict(list)
        for r in tr.itertuples(index=False):
            im = str(r.ionization_mode).lower()
            pol = 1.0 if "pos" in im else -1.0
            add = str(r.adduct or ("[M+H]+" if pol > 0 else "[M-H]-"))
            if pol > 0 and add not in pos_mono_set:
                continue
            if pol < 0 and add not in neg_mono_set:
                continue
            mz = np.asarray(r.ms2_mzs, dtype=np.float64)
            it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
            ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
            if not ok.any():
                continue
            ce_raw = r.collision_energy_ev
            ce_arr = np.asarray(ce_raw, dtype=np.float64).ravel() if ce_raw is not None else np.array([], dtype=np.float64)
            ce_arr = ce_arr[np.isfinite(ce_arr) & (ce_arr > 0)]
            ce_f = float(ce_arr.mean()) if len(ce_arr) else 0.0
            item = (mz[ok], it[ok], float(r.precursor_mz), add, ce_f)
            (pos_sp if pol > 0 else neg_sp)[r.k14].append(item)

        self.neg_panel, self.pos_panel = [], []
        self.v_neg, self.s_neg = [], []
        self.v_pos, self.s_pos = [], []
        uniq_smis = set()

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
                uniq_smis.add(s)
            if tk not in smi_to_ik.values() or len(cands) < 3:
                continue
            if neg_sp.get(tk):
                vs = _extract_panel_views(neg_sp[tk], -1.0)
                if vs:
                    a = len(self.v_neg)
                    self.v_neg.extend(vs)
                    self.s_neg.append((a, len(self.v_neg)))
                    self.neg_panel.append(dict(mid=f"N{idx}", tkey=tk, cands=cands, smi_to_ik=smi_to_ik, smi_to_fm=smi_to_fm))
            if pos_sp.get(tk):
                vs = _extract_panel_views(pos_sp[tk], 1.0)
                if vs:
                    a = len(self.v_pos)
                    self.v_pos.extend(vs)
                    self.s_pos.append((a, len(self.v_pos)))
                    self.pos_panel.append(dict(mid=f"P{idx}", tkey=tk, cands=cands, smi_to_ik=smi_to_ik, smi_to_fm=smi_to_fm))

        # Precompute candidate fingerprint matrices
        smi_fp = {}
        for s in sorted(uniq_smis):
            bits = compute_fpnet_bits(s, D.fp_bits)
            if bits is not None:
                smi_fp[s] = bits.astype(np.float32)
        self.neg_F = [np.stack([smi_fp[s] for s in rec["cands"]], axis=0) for rec in self.neg_panel]
        self.pos_F = [np.stack([smi_fp[s] for s in rec["cands"]], axis=0) for rec in self.pos_panel]

        # Precompute frozen stem batches ONCE for valNP150_NEG & valNP150_POS
        base_model.eval()
        self.stem_neg = self._precompute_stem(base_model, self.v_neg)
        self.stem_pos = self._precompute_stem(base_model, self.v_pos)

        # Precompute Fold-0-clean Stage-1 FPNet-NEG base scores on valNP150_NEG (exact TRUE NEG-ONLY simulation!)
        self.s1_neg_raw = self._compute_s1_fpnet_neg()
        # Precompute Fold-0-clean C2MS-v5-Soup (40/60 q65+q100) scores on valNP150_NEG!
        self.c2_neg_raw = self._compute_c2ms_v5_soup_neg()

        # Report Stage-1 Base & C2-only raw_mono baselines!
        b_s1 = _mrr_stats([(r["tkey"], sorted(r["cands"], key=lambda s: -self.s1_neg_raw[i][s]), r["smi_to_ik"], r["smi_to_fm"]) for i, r in enumerate(self.neg_panel)])
        c2_only_ord = []
        for i, r in enumerate(self.neg_panel):
            order0 = sorted(r["cands"], key=lambda s: -self.s1_neg_raw[i][s])
            s1_d = {s: self.s1_neg_raw[i][s] for s in order0}
            zb = _zscore_raw_mono(order0, s1_d)
            zc2 = _zscore_dict(self.c2_neg_raw[i])
            comb = {s: zb[s] + 0.80 * zc2.get(s, 0.0) for s in order0}
            c2_only_ord.append((r["tkey"], sorted(order0, key=lambda s: -comb[s]), r["smi_to_ik"], r["smi_to_fm"]))
        self.b_c2_rawmono = _mrr_stats(c2_only_ord)
        print(
            f"[ValNP150NegPosEval] Built in {time.time()-t0:.1f}s | NEG n={len(self.neg_panel)} ({len(self.v_neg)} views) "
            f"| POS n={len(self.pos_panel)} ({len(self.v_pos)} views)\n"
            f"  [Stage-1 FPNet-NEG Solo]     MRR={b_s1['mrr']:.4f} SF={b_s1['sf']:.4f} H@1={100*b_s1['h1']:.1f}%\n"
            f"  [raw_mono + 0.80 C2MS-v5]    MRR={self.b_c2_rawmono['mrr']:.4f} SF={self.b_c2_rawmono['sf']:.4f} "
            f"H@1={100*self.b_c2_rawmono['h1']:.1f}% f={self.b_c2_rawmono['f3'][0]:.3f}/{self.b_c2_rawmono['f3'][1]:.3f}/{self.b_c2_rawmono['f3'][2]:.3f}",
            flush=True,
        )

    def _compute_s1_fpnet_neg(self) -> List[Dict[str, float]]:
        from route2.v83_pool_fusion import FPNet10k

        ck = torch.load(str(PUB / "fold_safe_fpnet/fpnet_fold0.pt"), map_location="cpu", weights_only=False)
        sd = ck["state_dict"] if "state_dict" in ck else ck["model"]
        fpn = FPNet10k(
            nbits=int(ck.get("nbits", self.nbits)),
            d=int(ck.get("d", 512)),
            layers=int(ck.get("layers", 8)),
            heads=int(ck.get("heads", 8)),
            drop=0.0,
        ).to(self.dev)
        fpn.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in sd.items()}, strict=True)
        fpn.eval()
        Z = np.zeros((len(self.v_neg), self.nbits), dtype=np.float32)
        with torch.no_grad():
            for s in range(0, len(self.v_neg), 64):
                mz, it, pad, prec, ad, ce, ce_k, mer, mode = _collate_fpnet(self.v_neg[s : s + 64], self.dev)
                out = fpn(mz, it, pad, prec, ad, ce, ce_k, mer, mode)
                z = out[0] if isinstance(out, (tuple, list)) else out
                Z[s : s + 64] = z.float().cpu().numpy()
        del fpn
        if self.dev.type == "mps":
            torch.mps.empty_cache()
        res = []
        for i, rec in enumerate(self.neg_panel):
            a, b = self.s_neg[i]
            zm = Z[a:b].mean(axis=0)
            sc = self.neg_F[i] @ zm
            res.append({s: float(sc[j]) for j, s in enumerate(rec["cands"])})
        return res

    def _compute_c2ms_v5_soup_neg(self) -> List[Dict[str, float]]:
        import train_c2ms_v4_optA as c4
        from lm.c2ms_v3_physics import load_c2ms_v3_checkpoint

        c2_ev = c4.C2MSV4TripleZeroLeakageEval(self.dev)
        m = load_c2ms_v3_checkpoint(str(SCR / "ds_v91_c2ms_code/c2ms_v3_swa_fp16.pt"), device=self.dev)
        sd_q65 = torch.load(SCR / "optA_c2ms_v4/c2ms_v4_f0_q0.65_step600_raw.pt", map_location="cpu", weights_only=True)
        sd_q65 = sd_q65["state_dict"] if "state_dict" in sd_q65 else sd_q65
        sd_q100 = torch.load(SCR / "optA_c2ms_v5_q100/c2ms_v4_f0_q1.00_step600_raw.pt", map_location="cpu", weights_only=True)
        sd_q100 = sd_q100["state_dict"] if "state_dict" in sd_q100 else sd_q100
        sd_soup = {}
        for k, vb in m.state_dict().items():
            if vb.is_floating_point():
                sd_soup[k] = (0.40 * sd_q65[k].float() + 0.60 * sd_q100[k].float()).to(vb.dtype)
            else:
                sd_soup[k] = vb.clone()
        m.load_state_dict(sd_soup, strict=True)
        m.eval()
        sc_by_mid = c2_ev._score_batches(m, c2_ev.neg_batches)
        by_tk = {rec["tkey"]: sc_by_mid.get(rec["mid"], {}) for rec in c2_ev.np_neg_panel}
        del m, c2_ev
        if self.dev.type == "mps":
            torch.mps.empty_cache()
        out = []
        for rec in self.neg_panel:
            sm = by_tk.get(rec["tkey"], {})
            out.append({s: float(sm.get(s, 0.0)) for s in rec["cands"]})
        return out

    @torch.no_grad()
    def _precompute_stem(self, model: DreamsFP, views: List[dict], bs: int = 64):
        te = model.backbone.transformer_encoder
        chunks = []
        for s in range(0, len(views), bs):
            mz, it, pad_p, prec, ad, ce, ce_k, mer, mode = _collate_fpnet(views[s : s + bs], torch.device("cpu"))
            spec = fp_to_dreams_spec(mz, it, pad_p, prec, mode, model.n_peaks, model.fcfg.neg_shift).to(self.dev)
            cond, tok = model.condition(ad.to(self.dev), ce.to(self.dev), ce_k.to(self.dev), mer.to(self.dev), mode.to(self.dev))
            spec_f = spec.float()
            pad = spec_f[..., 0] == 0
            x, Ff = model.backbone.embed(spec_f)
            x = torch.cat([x[:, :1] + cond.to(x.dtype).unsqueeze(1), x[:, 1:]], 1)
            if tok is not None:
                x = x + tok.to(x.dtype).unsqueeze(1) * (~pad).unsqueeze(-1).to(x.dtype)
            B, n_tok = pad.shape
            ssum = Ff.float().sum(-1)
            bias = (-ssum)[:, None, None, :].expand(B, 1, n_tok, n_tok).masked_fill(pad[:, None, :, None], 0.0).contiguous()
            qmask = pad[:, None, :, None]
            for li in range(self.freeze_k):
                x = x + te.atts[li](te.scales[2 * li](x), bias, qmask)
                x = x + te.ffs[li](te.scales[2 * li + 1](x))
            real = spec_f[..., 0] != 0
            real = torch.cat([torch.zeros_like(real[:, :1]), real[:, 1:]], 1).unsqueeze(-1).to(x.dtype)
            chunks.append((x.cpu(), bias.cpu(), qmask.cpu(), real.cpu()))
        return chunks

    @torch.no_grad()
    def _run_top(self, model: DreamsFP, chunks) -> np.ndarray:
        model.eval()
        te = model.backbone.transformer_encoder
        outs = []
        for x_c, bias_c, qm_c, real_c in chunks:
            x = x_c.to(self.dev)
            bias = bias_c.to(self.dev)
            qm = qm_c.to(self.dev)
            real = real_c.to(self.dev)
            for li in range(self.freeze_k, te.n_layers):
                x = te._layer(li, x, bias, qm)
            x = te.scales[-1](x)
            mean = (x * real).sum(1) / real.sum(1).clamp(min=1.0)
            emb = torch.cat([x[:, 0], mean], -1)
            outs.append(model.head(emb).float().cpu().numpy())
        return np.concatenate(outs, axis=0)

    def evaluate(self, model: DreamsFP) -> dict:
        Zn = self._run_top(model, self.stem_neg)
        Zp = self._run_top(model, self.stem_pos)

        neg_solo, neg_pure_ens, neg_e2e = [], [], []
        for i, rec in enumerate(self.neg_panel):
            a, b = self.s_neg[i]
            zm = Zn[a:b].mean(axis=0)
            sc = self.neg_F[i] @ zm
            dr_d = {s: float(sc[j]) for j, s in enumerate(rec["cands"])}
            neg_solo.append((rec["tkey"], sorted(rec["cands"], key=lambda s: -dr_d[s]), rec["smi_to_ik"], rec["smi_to_fm"]))

            zdr = _zscore_dict(dr_d)
            zc2 = _zscore_dict(self.c2_neg_raw[i])
            pe = {s: 0.45 * zc2.get(s, 0.0) + 0.55 * zdr.get(s, 0.0) for s in rec["cands"]}
            neg_pure_ens.append((rec["tkey"], sorted(rec["cands"], key=lambda s: -pe[s]), rec["smi_to_ik"], rec["smi_to_fm"]))

            order0 = sorted(rec["cands"], key=lambda s: -self.s1_neg_raw[i][s])
            zb = _zscore_raw_mono(order0, {s: self.s1_neg_raw[i][s] for s in order0})
            e2e = {s: zb[s] + 1.00 * zc2.get(s, 0.0) + 0.80 * zdr.get(s, 0.0) for s in order0}
            neg_e2e.append((rec["tkey"], sorted(order0, key=lambda s: -e2e[s]), rec["smi_to_ik"], rec["smi_to_fm"]))

        pos_solo = []
        for i, rec in enumerate(self.pos_panel):
            a, b = self.s_pos[i]
            zm = Zp[a:b].mean(axis=0)
            sc = self.pos_F[i] @ zm
            dr_d = {s: float(sc[j]) for j, s in enumerate(rec["cands"])}
            pos_solo.append((rec["tkey"], sorted(rec["cands"], key=lambda s: -dr_d[s]), rec["smi_to_ik"], rec["smi_to_fm"]))

        ms = _mrr_stats(neg_solo)
        mp = _mrr_stats(neg_pure_ens)
        me = _mrr_stats(neg_e2e)
        mpos = _mrr_stats(pos_solo)
        diff_e2e = me["per_mol"] - self.b_c2_rawmono["per_mol"]
        w_e2e = int((diff_e2e > 1e-9).sum())
        l_e2e = int((diff_e2e < -1e-9).sum())
        return dict(solo=ms, pure_ens=mp, e2e=me, e2e_wl=(w_e2e, l_e2e), pos=mpos)


def fmt_ev(tag: str, r: dict) -> str:
    s, p, e, po = r["solo"], r["pure_ens"], r["e2e"], r["pos"]
    w, l = r["e2e_wl"]
    return (
        f"  [{tag:24s}] NEG_solo={s['mrr']:.4f}(SF={s['sf']:.4f},H1={100*s['h1']:.1f}%,f={s['f3'][0]:.3f}/{s['f3'][1]:.3f}/{s['f3'][2]:.3f}) | "
        f"PureEns={p['mrr']:.4f}(SF={p['sf']:.4f},H1={100*p['h1']:.1f}%) | "
        f"E2E={e['mrr']:.4f}(H1={100*e['h1']:.1f}%,{w}W/{l}L,f={e['f3'][0]:.3f}/{e['f3'][1]:.3f}/{e['f3'][2]:.3f}) | "
        f"POS={po['mrr']:.4f}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--freeze-k", type=int, default=3)
    ap.add_argument("--lr-bb", type=float, default=1.5e-5)
    ap.add_argument("--lr-head", type=float, default=6.0e-5)
    ap.add_argument("--warm", type=int, default=100)
    ap.add_argument("--tsallis-q", type=float, default=0.75)
    ap.add_argument("--lam", type=float, default=1.25)
    ap.add_argument("--mu", type=float, default=0.10)
    ap.add_argument("--ema", type=float, default=0.992)
    ap.add_argument("--neg-frac", type=float, default=0.75)
    ap.add_argument("--seed", type=int, default=2029)
    ap.add_argument("--val-every", type=int, default=150)
    ap.add_argument("--init", default=str(PUB / "pubchem_meta/dreams/dreamsfp_d2.pt"))
    ap.add_argument("--out-dir", default=str(SCR / "optA_dreams_neg"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(args.seed)
    print(
        f"=== Training 100% Option-A `DreamsFP-D2-OptA-NEG` (q={args.tsallis_q:.2f}, neg_frac={args.neg_frac:.2f}, "
        f"K=127 50%SF/50%MW, freeze_k={args.freeze_k}, seed={args.seed}) on {dev} ===",
        flush=True,
    )

    D = NegFocusOptAData(K=127, ppm=15.0, seed=args.seed, neg_frac=args.neg_frac)
    ck = torch.load(args.init, map_location="cpu", weights_only=False)
    model = dreams_fp_from_ckpt(ck, device=dev)
    ev = ValNP150NegPosEval(dev, D, model, freeze_k=args.freeze_k)

    r_base = ev.evaluate(model)
    print(fmt_ev("STOCK dreamsfp_d2.pt", r_base), flush=True)

    # Also evaluate our previous 100% train.parquet-ONLY DreamsFP-D2-NP-F0 baseline!
    p_npf0 = SCR / "dreamsfp_d2_np_f0_delta.pt"
    if p_npf0.is_file():
        ck_np = torch.load(p_npf0, map_location="cpu", weights_only=False)
        m_np = copy.deepcopy(model)
        sd_np = ck_np["delta"]
        with torch.no_grad():
            for k, v in m_np.state_dict().items():
                if k in sd_np and v.is_floating_point():
                    v.mul_(0.20).add_(sd_np[k].to(v.device, dtype=v.dtype), alpha=0.80)
        print(fmt_ev("NP-F0 (train-only W80)", ev.evaluate(m_np)), flush=True)
        del m_np
        if dev.type == "mps":
            torch.mps.empty_cache()

    pg = model.param_groups()
    train_bb_groups = {f"backbone_L{i}" for i in range(args.freeze_k, model.backbone.cfg.n_layers)} | {"backbone_norm"}
    for p in model.parameters():
        p.requires_grad_(False)
    bb_params, head_params, trainable_names = [], [], []
    for g in sorted(train_bb_groups):
        for n, p in pg[g]:
            p.requires_grad_(True)
            bb_params.append(p)
            trainable_names.append(n)
    for n, p in pg["new"]:
        if n.startswith(("head.", "elem_head.")):
            p.requires_grad_(True)
            head_params.append(p)
            trainable_names.append(n)
    trainable_set = set(trainable_names)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    base_state_train = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in trainable_set}
    ema_pairs = [(pe, pm) for (n, pe), (_, pm) in zip(ema_model.named_parameters(), model.named_parameters()) if n in trainable_set]

    opt = torch.optim.AdamW(
        [{"params": bb_params, "lr": args.lr_bb, "weight_decay": 0.01}, {"params": head_params, "lr": args.lr_head, "weight_decay": 0.05}],
        betas=(0.9, 0.98),
    )
    tgt = torch.zeros(args.bs, dtype=torch.long, device=dev)
    scale = math.sqrt(D.nbits)
    best_crit = -1.0
    best_delta = None
    best_step = 0
    t0 = time.time()
    acc = dict(bce=0.0, ctr=0.0, top1=0.0, n=0)

    def lr_scale(s: int) -> float:
        if s < args.warm:
            return (s + 1) / max(1, args.warm)
        p = (s - args.warm) / max(1, args.steps - args.warm)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(p, 1.0)))

    set_frozen_stem_mode(model, args.freeze_k)
    for step in range(args.steps):
        sc_lr = lr_scale(step)
        opt.param_groups[0]["lr"] = args.lr_bb * sc_lr
        opt.param_groups[1]["lr"] = args.lr_head * sc_lr
        inp, ypos, FPc, el_pos = D.sample_neg_focus_batch(args.bs, 0.50, dev, n_peaks=model.n_peaks, neg_shift=model.fcfg.neg_shift)
        opt.zero_grad(set_to_none=True)
        z, el = forward_split_stem(model, *inp, freeze_k=args.freeze_k, stem_train_dropout=False)
        z = z.float()
        el = el.float()
        lb = F.binary_cross_entropy_with_logits(z, ypos)
        raw = torch.bmm(FPc.float(), z.unsqueeze(-1)).squeeze(-1)
        sc = (raw - raw.mean(1, keepdim=True)) / scale
        if args.tsallis_q >= 0.999:
            lc = F.cross_entropy(sc, tgt)
        else:
            log_p0 = F.log_softmax(sc, dim=1)[:, 0]
            omq = 1.0 - float(args.tsallis_q)
            lc = ((1.0 - torch.exp(omq * log_p0)) / omq).mean()
        le = F.mse_loss(el, el_pos)
        loss = lb + args.lam * lc + args.mu * le
        if not torch.isfinite(loss):
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(bb_params + head_params, 1.0)
        opt.step()
        with torch.no_grad():
            dec = min(args.ema, (1 + step) / (10 + step))
            for pe, pm in ema_pairs:
                pe.mul_(dec).add_(pm.detach(), alpha=1.0 - dec)
        acc["bce"] += lb.item()
        acc["ctr"] += lc.item()
        acc["top1"] += (sc.argmax(1) == 0).float().mean().item()
        acc["n"] += 1

        if (step + 1) % 75 == 0:
            n = max(acc["n"], 1)
            el_t = time.time() - t0
            print(
                f"step {step+1:3d}/{args.steps} | bce={acc['bce']/n:.4f} ctr={acc['ctr']/n:.4f} "
                f"top1={acc['top1']/n:.3f} lr={opt.param_groups[0]['lr']:.2e} | {el_t:.0f}s ({(step+1)*args.bs/max(el_t,1):.0f} spec/s)",
                flush=True,
            )
            acc = dict(bce=0.0, ctr=0.0, top1=0.0, n=0)
            if dev.type == "mps":
                torch.mps.empty_cache()

        if (step + 1) % args.val_every == 0 or (step + 1) == args.steps:
            r = ev.evaluate(ema_model)
            set_frozen_stem_mode(model, args.freeze_k)
            crit = 0.40 * r["solo"]["mrr"] + 0.30 * r["pure_ens"]["mrr"] + 0.30 * r["e2e"]["mrr"]
            tag = ""
            if crit > best_crit:
                best_crit = crit
                best_step = step + 1
                tag = " <- BEST!"
                best_delta = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items() if k in trainable_set}
            print(fmt_ev(f"STEP {step+1:3d} (q={args.tsallis_q:.2f})", r) + tag, flush=True)

    assert best_delta is not None
    raw_path = out_dir / f"dreamsfp_d2_optA_neg_f0_q{args.tsallis_q:.2f}_s{args.seed}_raw_delta.pt"
    torch.save(
        dict(
            arch="dreams_fp_delta",
            freeze_k=int(args.freeze_k),
            tsallis_q=float(args.tsallis_q),
            neg_frac=float(args.neg_frac),
            seed=int(args.seed),
            step=int(best_step),
            nbits=int(model.nbits),
            dtype="float16",
            delta={k: v.half() if v.is_floating_point() else v for k, v in best_delta.items()},
        ),
        raw_path,
    )
    print(f"\n=== WiSE-FT SWEEP (best_step={best_step}, q={args.tsallis_q:.2f}, 100% train.parquet-ONLY) ===", flush=True)
    best_a, best_a_crit = 1.0, -1.0
    for a in [0.0, 0.30, 0.50, 0.65, 0.80, 0.90, 1.00]:
        sd_w = {}
        for k in trainable_set:
            if base_state_train[k].is_floating_point():
                sd_w[k] = ((1.0 - a) * base_state_train[k].float() + a * best_delta[k].float()).to(dev, dtype=base_state_train[k].dtype)
            else:
                sd_w[k] = base_state_train[k].to(dev)
        ema_model.load_state_dict(sd_w, strict=False)
        rw = ev.evaluate(ema_model)
        crit = 0.40 * rw["solo"]["mrr"] + 0.30 * rw["pure_ens"]["mrr"] + 0.30 * rw["e2e"]["mrr"]
        mk = ""
        if crit > best_a_crit:
            best_a_crit = crit
            best_a = a
            mk = " <- BEST WiSE!"
        print(fmt_ev(f"WiSE a={a:.2f}", rw) + mk, flush=True)

    print(f"=== DONE in {time.time()-t0:.1f}s | saved raw delta -> {raw_path} (best WiSE a={best_a:.2f}) ===", flush=True)


if __name__ == "__main__":
    main()
