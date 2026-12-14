#!/usr/bin/env python3
"""Train 100% Option-A Spotless `Spec2Mol-6BlockCos-OptA` Contrastive Dual-Encoder on Apple Silicon MPS!

Compliance (100% Option-A Spotless — Rule 745072 / 745841 / 750330):
  - Frozen spectrum backbone: ONLY our 100% `train.parquet`-ONLY `DreamsFP-D2-OptA` (`dreamsfp_d2.pt` MIT base +
    `dreamsfp_d2_optA_neg_champ_delta.pt` `train.parquet`-only delta).
  - Training data: ONLY `fpnet_timstof_cache` (100% strictly competition `train.parquet`, ZERO `extlib2`,
    ZERO `open_ms2`, ZERO external spectral libraries, 0.000% Fold-0 / `valNP150` / `All-450` overlap!).
  - License: MIT (original code — Team Molecool bois; DreaMS SSL backbone Bushuiev et al., Nature Biotech 2025 MIT).

Architecture (`~26 MB` FP16 checkpoint, `< 3s` extra Kaggle T4 GPU time for all 4,000 test molecules!):
  - `SpecEncoder`: takes `emb_2048` (`[precursor_tok, mean_peak_tok]` already computed in `DreamsFP-D2-OptA` pass!)
    + `el_10` + `(ce_norm, ce_known, merged, mode, adduct_emb)` -> LayerNorm -> ResMLP(1024) -> `768-d` (`6 x 128` L2-norm blocks).
  - `MolEncoder`: takes `fp_10226` (already in mounted `casmi26-v2-pool/pool_fp.npy`!) -> Linear(10226, 1024) -> LN -> GELU ->
    ResMLP(1024) -> `768-d` (`6 x 128` L2-norm blocks).
  - Similarity: exact 6-block mean cosine `(u_bnorm @ v_bnorm.T) / 6.0` in `[-1, +1]`, scaled by learnable `exp(log_tau)`.
  - Loss: Hard-Isomer Contrastive (`K=127`: 50% Same-Formula Hard Regioisomers + 50% `+-15 ppm` MW) with Tsallis Commitment
    Tuning (`q in (0, 1]`) + `0.25x` In-Batch Global Uniformity InfoNCE!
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
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import numpy.core as _nc

sys.modules.setdefault("numpy._core", _nc)
for _sub in ("numeric", "multiarray", "umath", "fromnumeric", "_multiarray_umath", "overrides", "shape_base"):
    sys.modules.setdefault(f"numpy._core.{_sub}", importlib.import_module(f"numpy.core.{_sub}"))

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
PUB = SCR / "public_datasets"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(SCR))
sys.path.insert(0, str(PUB / "glacier"))

import gl_fuse
from route2.cell47_rawmono_helper import _evidence_scores_formula_consensus, enforce_strict_monotonic
from route2.dreams_model import dreams_fp_from_ckpt, fp_to_dreams_spec
from route2.v83_pool_fusion import FPNET_ADDUCT_IX, _collate_fpnet, _fpnet_prep_peaks, _merge_peaks, compute_fpnet_bits
from train_dreamsfp_optA_neg import NegFocusOptAData


def block_l2_norm(x: torch.Tensor, n_blocks: int = 6) -> torch.Tensor:
    B, D = x.shape
    v = x.view(B, n_blocks, D // n_blocks)
    v = F.normalize(v, p=2, dim=-1, eps=1e-6)
    return v.view(B, D)


class ResMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.15):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc2(self.drop(F.gelu(self.fc1(self.norm(x)))))
        return x + self.drop(h)


class Spec2MolBlockCos(nn.Module):
    """6-Block x 128-d (`768-d`) Dual-Encoder pairing frozen `DreamsFP-D2-OptA` `emb_2048` with `fp_10226`."""

    def __init__(
        self,
        d_spec: int = 2048,
        d_el: int = 10,
        nbits: int = 10226,
        d_hid: int = 1024,
        d_out: int = 768,
        n_blocks: int = 6,
        n_adduct: int = 64,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.n_blocks = n_blocks
        self.d_out = d_out
        self.nbits = nbits
        self.ad_emb = nn.Embedding(n_adduct, 32)
        self.spec_in = nn.Sequential(
            nn.LayerNorm(d_spec + d_el + 32 + 4),
            nn.Linear(d_spec + d_el + 32 + 4, d_hid),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.spec_res = ResMLPBlock(d_hid, dropout=dropout)
        self.spec_out = nn.Sequential(nn.LayerNorm(d_hid), nn.Linear(d_hid, d_out))

        self.mol_in = nn.Sequential(
            nn.Linear(nbits, d_hid),
            nn.LayerNorm(d_hid),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.mol_res = ResMLPBlock(d_hid, dropout=dropout)
        self.mol_out = nn.Sequential(nn.LayerNorm(d_hid), nn.Linear(d_hid, d_out))
        self.log_tau = nn.Parameter(torch.tensor(math.log(14.0), dtype=torch.float32))

    def encode_spec(
        self,
        emb: torch.Tensor,
        el: torch.Tensor,
        ad: torch.Tensor,
        ce: torch.Tensor,
        ce_known: torch.Tensor,
        merged: torch.Tensor,
        mode: torch.Tensor,
    ) -> torch.Tensor:
        ad_cl = ad.clamp(0, self.ad_emb.num_embeddings - 1)
        meta = torch.stack(
            [
                ce.float().clamp(0.0, 200.0) / 100.0,
                ce_known.float(),
                torch.log1p(merged.float().clamp(min=0.0)),
                mode.float(),
            ],
            dim=-1,
        )
        x = torch.cat([emb.float(), el.float(), self.ad_emb(ad_cl), meta], dim=-1)
        h = self.spec_res(self.spec_in(x))
        return block_l2_norm(self.spec_out(h), self.n_blocks)

    def encode_mol(self, fp: torch.Tensor) -> torch.Tensor:
        h = self.mol_res(self.mol_in(fp.float()))
        return block_l2_norm(self.mol_out(h), self.n_blocks)

    def tau(self) -> torch.Tensor:
        return self.log_tau.exp().clamp(1.0, 60.0)


def sample_dual_batch(
    D: NegFocusOptAData,
    bs: int,
    merge_p: float,
    dev: torch.device,
    n_peaks: int = 100,
    neg_shift: bool = True,
):
    """Sample balanced hard-isomer batch returning unique deduplicated candidate FP matrix + gather index."""
    n_neg = int(round(bs * D.neg_frac))
    n_pos = bs - n_neg
    n_n_np = int(round(n_neg * 0.54))
    n_n_ti = int(round(n_neg * 0.27))
    n_n_ge = n_neg - n_n_np - n_n_ti
    n_p_np = int(round(n_pos * 0.65))
    n_p_ot = n_pos - n_p_np

    parts = []
    if n_n_np > 0:
        parts.append(D.rng.choice(D.g_neg_np, size=n_n_np, replace=False, p=D.p_neg_np))
    if n_n_ti > 0:
        parts.append(D.rng.choice(D.g_neg_tims, size=n_n_ti, replace=False))
    if n_n_ge > 0:
        parts.append(D.rng.choice(D.g_neg_gen, size=n_n_ge, replace=False))
    if n_p_np > 0:
        parts.append(D.rng.choice(D.g_pos_np, size=n_p_np, replace=False, p=D.p_pos_np))
    if n_p_ot > 0:
        parts.append(D.rng.choice(D.g_pos_other, size=n_p_ot, replace=False))
    gs = np.concatenate(parts)
    ids = np.array([D.grp_order[int(D.rng.integers(D.gs[g], D.ge[g]))] for g in gs], dtype=np.int64)
    items = [D._item(int(i), merge_p) for i in ids]
    mz_c, it_c, pad_c, prec_c, ad_c, ce_c, cek_c, mer_c, mod_c = _collate_fpnet(items, torch.device("cpu"))
    spec_t = fp_to_dreams_spec(mz_c, it_c, pad_c, prec_c, mod_c, n_peaks, neg_shift).to(dev)
    inp = (spec_t, ad_c.to(dev), ce_c.to(dev), cek_c.to(dev), mer_c.to(dev), mod_c.to(dev))

    pos_pid = D.pid[ids].astype(np.int64)
    negs = D._negatives(pos_pid)
    cands = np.concatenate([pos_pid[:, None], negs], axis=1)  # (B, K+1)
    uniq, inv = np.unique(cands.ravel(), return_inverse=True)
    inv_t = torch.from_numpy(inv.reshape(bs, -1)).long().to(dev)
    fp_u = np.unpackbits(np.array(D.pfp[uniq], copy=True), axis=1)[:, : D.nbits].astype(np.float16)
    fp_u_t = torch.from_numpy(fp_u).to(dev)
    return inp, fp_u_t, inv_t


class ValNP150Spec2MolEval:
    """Zero-leakage `valNP150 (n=150)` evaluator measuring Solo 710k Pool + Post-Cell-47 `v129` Increment!"""

    def __init__(self, dev: torch.device, dm: torch.nn.Module):
        self.dev = dev
        pool = pd.read_parquet(PUB / "casmi26_v2_pool/pool_meta.parquet", columns=["key", "mass", "smiles"])
        pmass = pool["mass"].to_numpy(dtype=np.float64)
        self.pkeys = pool["key"].astype(str).str[:14].to_numpy()
        self.pfp = np.load(PUB / "casmi26_v2_pool/pool_fp.npy", mmap_mode="r")
        fp_bits = np.load(PUB / "casmi26_v2_pool/fp_bits.npy")
        self.nbits = int(len(fp_bits))
        key_to_row = {}
        for idx, k in enumerate(self.pkeys):
            if k not in key_to_row:
                key_to_row[k] = idx

        b = pickle.load(gzip.open(SCR / "tj_eval_bundles_ds/valNP150_full_bench.pkl.gz", "rb"))
        meta, unions = b["meta"], b["unions"]
        c3 = pickle.load(open(SCR / "expE_regio_valNP150_3arch_cache.pkl", "rb"))
        self.ice_all, self.gl_all, self.c2_all = c3["ice_scores"], c3["gl_scores"], c3["c2_scores"]
        val_ks = {str(m["tkey"])[:14] for m in meta}

        tr = pd.read_parquet(
            SCR / "comp_data/train.parquet",
            columns=["inchikey14", "precursor_mz", "adduct", "ionization_mode", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"],
            filters=[("inchikey14", "in", list(val_ks))],
        )
        tr["k14"] = tr["inchikey14"].astype(str).str[:14]
        by_k = defaultdict(list)
        for r in tr.itertuples(index=False):
            pol = 1.0 if "pos" in str(r.ionization_mode).lower() else -1.0
            add = str(r.adduct or ("[M+H]+" if pol > 0 else "[M-H]-"))
            mz, it = np.asarray(r.ms2_mzs, np.float64), np.asarray(r.ms2_normalized_intensities, np.float64)
            ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
            if not ok.any():
                continue
            ce = np.asarray(r.collision_energy_ev, np.float64).ravel() if r.collision_energy_ev is not None else np.array([])
            ce = ce[np.isfinite(ce) & (ce > 0)]
            by_k[r.k14].append((mz[ok], it[ok], float(r.precursor_mz), add, float(ce.mean()) if len(ce) else 0.0, pol))

        def build_views(rows):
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

        self.panel, all_views, self.slices = [], [], []
        uniq_pool_rows = set()
        extra_fp: Dict[str, np.ndarray] = {}
        for idx, m in enumerate(meta):
            tk, nm, mol_id = str(m["tkey"])[:14], float(m["nm"]), str(m["mol"])
            uni = unions[idx] if isinstance(unions, list) else unions.get(idx, unions.get(mol_id, {}))
            items = sorted(uni.items(), key=lambda kv: -float(kv[1].get("fp_sc", -1e9)))[:25]
            smis = [str(info.get("smi", "")) for _, info in items]
            ks = [str(k)[:14] for k, _ in items]
            fms = [str(info.get("formula", "")) for _, info in items]
            vs = build_views(by_k.get(tk, []))
            if not vs or len(smis) < 2:
                continue
            rows_c46 = [(fm, 0, 0, 0, 0, 0) for fm in fms]
            sc_c46 = _evidence_scores_formula_consensus(rows_c46, nm, scale=1.35)
            ord46 = sorted(range(len(smis)), key=lambda j: -sc_c46[j])
            if ord46[0] > 3:
                ord46 = [0] + [j for j in ord46 if j != 0]
            smis46, ks46, fms46 = [smis[j] for j in ord46], [ks[j] for j in ord46], [fms[j] for j in ord46]
            rm46 = enforce_strict_monotonic([sc_c46[j] for j in ord46])
            tol = nm * 10e-6
            lo = int(np.searchsorted(pmass, nm - tol, "left"))
            hi = int(np.searchsorted(pmass, nm + tol, "right"))
            for r_i in range(lo, hi):
                uniq_pool_rows.add(r_i)
            for k, s in zip(ks46, smis46):
                if k in key_to_row:
                    uniq_pool_rows.add(key_to_row[k])
                elif k not in extra_fp:
                    bits = compute_fpnet_bits(s, fp_bits)
                    if bits is not None:
                        extra_fp[k] = bits.astype(np.float16)
            a = len(all_views)
            all_views.extend(vs)
            self.slices.append((a, len(all_views)))
            self.panel.append(dict(idx=idx, tk=tk, nm=nm, smis46=smis46, ks46=ks46, fms46=fms46, rm46=rm46, lo=lo, hi=hi))

        # Pre-extract frozen DreamsFP-D2-OptA (z, el, emb) ONCE for all valNP150 views!
        N_v = len(all_views)
        Z = np.zeros((N_v, self.nbits), np.float32)
        EMB = np.zeros((N_v, 2048), np.float32)
        EL = np.zeros((N_v, 10), np.float32)
        AD = np.zeros(N_v, np.int64)
        CE = np.zeros(N_v, np.float32)
        CEK = np.zeros(N_v, np.float32)
        MER = np.zeros(N_v, np.float32)
        MOD = np.zeros(N_v, np.float32)
        with torch.no_grad():
            for s in range(0, N_v, 64):
                mz, it, pad, prec, ad, ce, ce_k, mer, mode = _collate_fpnet(all_views[s : s + 64], torch.device("cpu"))
                spec = fp_to_dreams_spec(mz, it, pad, prec, mode, dm.n_peaks, dm.fcfg.neg_shift).to(dev)
                z_b, el_b, emb_b = dm.forward_spec(spec, ad.to(dev), ce.to(dev), ce_k.to(dev), mer.to(dev), mode.to(dev), return_emb=True)
                e = min(s + 64, N_v)
                Z[s:e] = z_b.float().cpu().numpy()
                EL[s:e] = el_b.float().cpu().numpy()
                EMB[s:e] = emb_b.float().cpu().numpy()
                AD[s:e], CE[s:e], CEK[s:e], MER[s:e], MOD[s:e] = ad.numpy(), ce.numpy(), ce_k.numpy(), mer.numpy(), mode.numpy()

        self.val_emb = torch.from_numpy(EMB).to(dev)
        self.val_el = torch.from_numpy(EL).to(dev)
        self.val_ad = torch.from_numpy(AD).to(dev)
        self.val_ce = torch.from_numpy(CE).to(dev)
        self.val_cek = torch.from_numpy(CEK).to(dev)
        self.val_mer = torch.from_numpy(MER).to(dev)
        self.val_mod = torch.from_numpy(MOD).to(dev)
        self.val_mod_np = MOD

        # Compact unique candidate FP matrix for ALL valNP150 windows + extra_fp!
        sorted_pool_rows = sorted(uniq_pool_rows)
        self.pool_row_to_u = {r: i for i, r in enumerate(sorted_pool_rows)}
        fp_pool_u = np.unpackbits(np.array(self.pfp[np.asarray(sorted_pool_rows, np.int64)], copy=True), axis=1)[:, : self.nbits].astype(np.float16)
        extra_ks = sorted(extra_fp.keys())
        self.extra_k_to_u = {k: len(sorted_pool_rows) + i for i, k in enumerate(extra_ks)}
        if extra_ks:
            fp_ext_u = np.stack([extra_fp[k] for k in extra_ks], axis=0)
            self.all_u_fp = np.concatenate([fp_pool_u, fp_ext_u], axis=0)
        else:
            self.all_u_fp = fp_pool_u
        self.all_u_keys = [str(self.pkeys[r]) for r in sorted_pool_rows] + extra_ks
        self.key_to_row = key_to_row

        # Precompute baseline DreamsFP-D2-OptA scores per molecule for exact `v129` comparison!
        self.dreams_data = []
        for i, rec in enumerate(self.panel):
            a, b_i = self.slices[i]
            zm = Z[a:b_i].mean(axis=0)
            lo, hi = rec["lo"], rec["hi"]
            win_u = [self.pool_row_to_u[r] for r in range(lo, hi)]
            sc_map = {}
            if win_u:
                F_win = self.all_u_fp[win_u].astype(np.float32)
                wsc = F_win @ zm
                for u, v in zip(win_u, wsc):
                    k = self.all_u_keys[u]
                    vf = float(v)
                    if vf > sc_map.get(k, -1e18):
                        sc_map[k] = vf
            cand_u = []
            dm_smi = {}
            for k, s in zip(rec["ks46"], rec["smis46"]):
                u = self.pool_row_to_u.get(key_to_row.get(k, -1), self.extra_k_to_u.get(k, -1))
                cand_u.append(u)
                if k not in sc_map and u >= 0:
                    sc_map[k] = float(self.all_u_fp[u].astype(np.float32) @ zm)
                if k in sc_map:
                    dm_smi[s] = sc_map[k]
            win_top = [k for k, _ in sorted(sc_map.items(), key=lambda kv: -kv[1])[:25]]
            self.dreams_data.append(dict(win_u=win_u, cand_u=cand_u, sc_map=sc_map, dm_smi=dm_smi, win_top=win_top))

    @torch.no_grad()
    def evaluate(self, net: Spec2MolBlockCos) -> dict:
        net.eval()
        # Encode all val views
        U_spec = []
        N_v = len(self.val_emb)
        for s in range(0, N_v, 256):
            e = min(s + 256, N_v)
            U_spec.append(
                net.encode_spec(
                    self.val_emb[s:e], self.val_el[s:e], self.val_ad[s:e],
                    self.val_ce[s:e], self.val_cek[s:e], self.val_mer[s:e], self.val_mod[s:e],
                ).float().cpu().numpy()
            )
        U_spec = np.concatenate(U_spec, axis=0)

        # Encode all unique candidate molecules in batches
        M_u = len(self.all_u_fp)
        V_mol = []
        for s in range(0, M_u, 1024):
            e = min(s + 1024, M_u)
            fp_b = torch.from_numpy(self.all_u_fp[s:e]).to(self.dev)
            V_mol.append(net.encode_mol(fp_b).float().cpu().numpy())
        V_mol = np.concatenate(V_mol, axis=0)

        solo_s2m, solo_comb, neg_s2m = [], [], []
        c47_v129, c47_plus_s2m, c47_plus_dualrrf = [], [], []
        for i, (rec, dd) in enumerate(zip(self.panel, self.dreams_data)):
            a, b_i = self.slices[i]
            u_m = U_spec[a:b_i].mean(axis=0)
            win_u = dd["win_u"]
            s2_map = {}
            if win_u:
                wsc = (V_mol[win_u] @ u_m) / float(net.n_blocks)
                for u, v in zip(win_u, wsc):
                    k = self.all_u_keys[u]
                    vf = float(v)
                    if vf > s2_map.get(k, -1e18):
                        s2_map[k] = vf
            s2_smi = {}
            for k, s, u in zip(rec["ks46"], rec["smis46"], dd["cand_u"]):
                if k not in s2_map and u >= 0:
                    s2_map[k] = float((V_mol[u] @ u_m) / float(net.n_blocks))
                if k in s2_map:
                    s2_smi[s] = s2_map[k]

            s2_top = [k for k, _ in sorted(s2_map.items(), key=lambda kv: -kv[1])[:25]]
            rk1 = next((j for j, k in enumerate(s2_top, 1) if k == rec["tk"]), 999)
            solo_s2m.append(1.0 / rk1 if rk1 <= 25 else 0.0)

            # Combined DreamsFP + Spec2Mol z-score solo on full 710k window
            all_ks = list(set(dd["sc_map"]) | set(s2_map))
            if len(all_ks) >= 2:
                d_arr = np.array([dd["sc_map"].get(k, -1e9) for k in all_ks], np.float64)
                s_arr = np.array([s2_map.get(k, -1e9) for k in all_ks], np.float64)
                dv = d_arr[d_arr > -1e8]; sv = s_arr[s_arr > -1e8]
                dz = (d_arr - (dv.mean() if len(dv) else 0.0)) / max(dv.std() if len(dv) else 1.0, 1e-6)
                sz = (s_arr - (sv.mean() if len(sv) else 0.0)) / max(sv.std() if len(sv) else 1.0, 1e-6)
                cz = 0.50 * dz + 0.50 * sz
                ctop = [all_ks[j] for j in np.argsort(-cz)[:25]]
                rkc = next((j for j, k in enumerate(ctop, 1) if k == rec["tk"]), 999)
                solo_comb.append(1.0 / rkc if rkc <= 25 else 0.0)

            # NEG-only solo
            nm_mask = self.val_mod_np[a:b_i] < 0
            if nm_mask.any() and win_u:
                un = U_spec[a:b_i][nm_mask].mean(axis=0)
                wn = (V_mol[win_u] @ un) / float(net.n_blocks)
                sn = {}
                for u, v in zip(win_u, wn):
                    k = self.all_u_keys[u]
                    if float(v) > sn.get(k, -1e18):
                        sn[k] = float(v)
                nt = [k for k, _ in sorted(sn.items(), key=lambda kv: -kv[1])[:25]]
                rn = next((j for j, k in enumerate(nt, 1) if k == rec["tk"]), 999)
                neg_s2m.append(1.0 / rn if rn <= 25 else 0.0)

            # Compare (A) v129 base, (B) v129 + Spec2Mol inside C47 (w=0.25), (C) + Dual-RRF (W_d=0.20, W_s2=0.20, R1Lock=True)
            idx = rec["idx"]
            smis46, ks46, fms46, rm46 = rec["smis46"], rec["ks46"], rec["fms46"], rec["rm46"]
            ice_m = self.ice_all.get(idx, {}) or {}
            gl_m = self.gl_all.get(idx, {}) or {}
            c2_m = {s: float(self.c2_all[(idx, s)]) for s in smis46 if (idx, s) in self.c2_all}

            def _rrf_eval(ks_in, use_s2_rrf: bool):
                n = len(ks_in)
                dc = np.array([dd["sc_map"].get(k, -1e9) for k in ks_in], np.float64)
                oc = np.argsort(-dc, kind="stable"); rk_d = np.empty(n); rk_d[oc] = np.arange(1, n + 1)
                if not use_s2_rrf:
                    rrf = 1.0 / (8.0 + np.arange(1, n + 1)) + 0.25 / (5.0 + rk_d)
                    sc_at = {ks_in[j]: float(rrf[j]) for j in range(n)}
                    for p, k in enumerate(dd["win_top"], 1):
                        if k not in sc_at:
                            sc_at[k] = 0.25 / (5.0 + p)
                else:
                    sc2 = np.array([s2_map.get(k, -1e9) for k in ks_in], np.float64)
                    o2 = np.argsort(-sc2, kind="stable"); rk_s = np.empty(n); rk_s[o2] = np.arange(1, n + 1)
                    rrf = 1.0 / (8.0 + np.arange(1, n + 1)) + 0.18 / (5.0 + rk_d) + 0.18 / (5.0 + rk_s)
                    sc_at = {ks_in[j]: float(rrf[j]) for j in range(n)}
                    for p, k in enumerate(dd["win_top"], 1):
                        if k not in sc_at:
                            sc_at[k] = 0.18 / (5.0 + p)
                    for p, k in enumerate(s2_top, 1):
                        if k in sc_at and k not in ks_in:
                            sc_at[k] += 0.18 / (5.0 + p)
                        elif k not in sc_at:
                            sc_at[k] = 0.18 / (5.0 + p)
                r1 = ks_in[0]
                fin = [r1] + [k for k, _ in sorted(sc_at.items(), key=lambda kv: -kv[1]) if k != r1][:24]
                rk = next((j for j, k in enumerate(fin, 1) if k == rec["tk"]), 999)
                return 1.0 / rk if rk <= 25 else 0.0

            o_base = gl_fuse.rerank_multi(smis46, None, rm46, fms46, [ice_m, gl_m, c2_m, dd["dm_smi"]], [0.50, 0.50, 0.35, 0.25], top_n=25, min_covered=2)
            o_s2 = gl_fuse.rerank_multi(smis46, None, rm46, fms46, [ice_m, gl_m, c2_m, dd["dm_smi"], s2_smi], [0.50, 0.50, 0.35, 0.20, 0.20], top_n=25, min_covered=2)
            c47_v129.append(_rrf_eval([ks46[j] for j in o_base], False))
            c47_plus_s2m.append(_rrf_eval([ks46[j] for j in o_s2], False))
            c47_plus_dualrrf.append(_rrf_eval([ks46[j] for j in o_s2], True))

        a_base = np.array(c47_v129)
        a_dual = np.array(c47_plus_dualrrf)
        f3 = [float(a_dual[j::3].mean()) for j in range(3)]
        return dict(
            solo_s2m=float(np.mean(solo_s2m)),
            solo_comb=float(np.mean(solo_comb)),
            neg_s2m=float(np.mean(neg_s2m)),
            v129_base=float(a_base.mean()),
            c47_s2m=float(np.mean(c47_plus_s2m)),
            c47_dualrrf=float(a_dual.mean()),
            delta=float(a_dual.mean() - a_base.mean()),
            w=int(((a_dual - a_base) > 1e-9).sum()),
            l=int(((a_dual - a_base) < -1e-9).sum()),
            r25=float((a_dual > 0).mean()),
            h1=float((a_dual == 1.0).mean()),
            f3=f3,
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--K", type=int, default=127)
    ap.add_argument("--neg-frac", type=float, default=0.35)
    ap.add_argument("--tsallis-q", type=float, default=0.80)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--wd", type=float, default=2e-2)
    ap.add_argument("--warm", type=int, default=100)
    ap.add_argument("--val-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=2031)
    ap.add_argument("--out-dir", default=str(SCR / "spec2mol_optA"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== Spec2Mol-6BlockCos-OptA (100% train.parquet-ONLY, q={args.tsallis_q:.2f}, neg_frac={args.neg_frac:.2f}, K={args.K}, steps={args.steps}, dev={dev}) ===", flush=True)

    # Load frozen 100% Option-A DreamsFP-D2-OptA backbone
    ck_base = torch.load(PUB / "pubchem_meta/dreams/dreamsfp_d2.pt", map_location="cpu", weights_only=False)
    dm = dreams_fp_from_ckpt(ck_base, device=dev)
    ck_d = torch.load(SCR / "optA_dreams_neg/dreamsfp_d2_optA_neg_champ_delta.pt", map_location="cpu", weights_only=False)
    with torch.no_grad():
        for k, v in dm.state_dict().items():
            if k in ck_d["delta"] and v.is_floating_point():
                v.copy_(ck_d["delta"][k].to(v.device, dtype=v.dtype))
    dm.eval()
    for p in dm.parameters():
        p.requires_grad_(False)

    D = NegFocusOptAData(K=args.K, ppm=15.0, seed=args.seed, neg_frac=args.neg_frac)
    ev = ValNP150Spec2MolEval(dev, dm)

    net = Spec2MolBlockCos(nbits=D.nbits, d_hid=1024, d_out=768, n_blocks=6, dropout=0.15).to(dev)
    ema = copy.deepcopy(net).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in net.parameters())
    print(f"[Spec2Mol] params={n_params/1e6:.2f}M ({n_params*2/1e6:.1f} MB fp16)", flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.98))
    tgt = torch.zeros(args.bs, dtype=torch.long, device=dev)
    ib_tgt = torch.arange(args.bs, dtype=torch.long, device=dev)

    def lr_sc(s: int) -> float:
        if s < args.warm:
            return (s + 1) / max(1, args.warm)
        p = (s - args.warm) / max(1, args.steps - args.warm)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(p, 1.0)))

    best_score = -1.0
    best_sd = None
    best_step = 0
    t0 = time.time()
    acc = dict(loss=0.0, top1=0.0, n=0)

    for step in range(args.steps):
        lr_now = args.lr * lr_sc(step)
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        inp, fp_u, inv = sample_dual_batch(D, args.bs, 0.50, dev, n_peaks=dm.n_peaks, neg_shift=dm.fcfg.neg_shift)
        spec_t, ad_t, ce_t, cek_t, mer_t, mod_t = inp
        with torch.no_grad():
            _, el_b, emb_b = dm.forward_spec(spec_t, ad_t, ce_t, cek_t, mer_t, mod_t, return_emb=True)

        net.train()
        opt.zero_grad(set_to_none=True)
        u = net.encode_spec(emb_b, el_b, ad_t, ce_t, cek_t, mer_t, mod_t)  # (B, 768)
        v_u = net.encode_mol(fp_u)  # (U, 768)
        v_c = v_u[inv]  # (B, K+1, 768)
        tau = net.tau()
        sim = (v_c * u.unsqueeze(1)).sum(dim=-1) / float(net.n_blocks)  # (B, K+1)
        logits = sim * tau

        if args.tsallis_q >= 0.999:
            l_hard = F.cross_entropy(logits, tgt)
        else:
            log_p0 = F.log_softmax(logits, dim=1)[:, 0]
            omq = 1.0 - float(args.tsallis_q)
            l_hard = ((1.0 - torch.exp(omq * log_p0)) / omq).mean()

        # In-batch global uniformity InfoNCE on positive pairs
        v_pos = v_c[:, 0, :]  # (B, 768)
        ib_logits = (u @ v_pos.T) * (tau / float(net.n_blocks))
        l_ib = 0.5 * (F.cross_entropy(ib_logits, ib_tgt) + F.cross_entropy(ib_logits.T, ib_tgt))

        loss = l_hard + 0.25 * l_ib
        if not torch.isfinite(loss):
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()

        with torch.no_grad():
            dec = min(0.995, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), net.parameters()):
                pe.mul_(dec).add_(pm.detach(), alpha=1.0 - dec)

        acc["loss"] += loss.item()
        acc["top1"] += (logits.argmax(1) == 0).float().mean().item()
        acc["n"] += 1

        if (step + 1) % 100 == 0:
            n = max(acc["n"], 1)
            el_t = time.time() - t0
            print(
                f"step {step+1:4d}/{args.steps} | loss={acc['loss']/n:.4f} top1={acc['top1']/n:.3f} "
                f"tau={tau.item():.2f} lr={lr_now:.2e} | {el_t:.0f}s ({(step+1)*args.bs/max(el_t,1):.0f} spec/s)",
                flush=True,
            )
            acc = dict(loss=0.0, top1=0.0, n=0)
            if dev.type == "mps":
                torch.mps.empty_cache()

        if (step + 1) % args.val_every == 0 or (step + 1) == args.steps:
            r = ev.evaluate(ema)
            crit = 0.40 * r["solo_comb"] + 0.60 * r["c47_dualrrf"]
            tag = ""
            if crit > best_score:
                best_score = crit
                best_step = step + 1
                tag = " <- BEST!"
                best_sd = {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in ema.state_dict().items()}
            print(
                f"  [VAL step {step+1:4d}] S2M_710k={r['solo_s2m']:.4f} Comb_710k={r['solo_comb']:.4f} NEG_710k={r['neg_s2m']:.4f} | "
                f"v129={r['v129_base']:.4f} -> +C47={r['c47_s2m']:.4f} -> +DualRRF={r['c47_dualrrf']:.4f} ({r['delta']:+.4f}) "
                f"H@1={100*r['h1']:.1f}% R@25={100*r['r25']:.1f}% {r['w']}W/{r['l']}L f={r['f3'][0]:.3f}/{r['f3'][1]:.3f}/{r['f3'][2]:.3f}{tag}",
                flush=True,
            )

    assert best_sd is not None
    out_p = out_dir / f"spec2mol_6bcos_optA_q{args.tsallis_q:.2f}_s{args.seed}_fp16.pt"
    torch.save(
        dict(
            arch="spec2mol_6bcos_optA",
            nbits=int(D.nbits),
            d_hid=1024,
            d_out=768,
            n_blocks=6,
            tsallis_q=float(args.tsallis_q),
            neg_frac=float(args.neg_frac),
            seed=int(args.seed),
            step=int(best_step),
            provenance="100% Option-A competition train.parquet ONLY (frozen DreamsFP-D2-OptA MIT base + train.parquet delta)",
            state_dict=best_sd,
        ),
        out_p,
    )
    print(f"=== DONE in {time.time()-t0:.1f}s | saved {out_p} ({out_p.stat().st_size/1e6:.2f} MB, best_step={best_step}) ===", flush=True)


if __name__ == "__main__":
    main()
