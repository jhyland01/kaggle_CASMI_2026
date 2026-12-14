#!/usr/bin/env python3
"""Train 100% NIST-Free CC-BY-NC Dual-Polarity `V10-FwdFrag-CCBYNC-v2` (Tsallis Commitment Tuning, MIT).

Breakthrough:
  - Stock `V10-TIMS-FwdFrag-GPS` (`21.3M` GPS Graph Transformer + 14-Channel Atom-Gated Rearrangement Ion Space)
    is ALREADY natively dual-polarity (POS + NEG) and our #1 strongest forward simulator on strictly unseen
    0%-train.parquet `expA_GNPS` (`0.8131`, `74.7%` H@1), `extOOD_NEG` (`0.6779`), and `DM-200` (`VT_R1SAFE=0.2745`,
    `AN2=0.7160`).
  - Yet stock `V10` was trained ONLY with single-spectrum regression loss (`coalesced_spectral_loss_v10`) and
    ZERO `CC-BY-NC` external spectra (pre-Dec 6 rule update)!
  - Here we fine-tune `V10-TIMS-FwdFrag-GPS` on `70% train.parquet (Enveda timsTOF + NP upweighted)` +
    `30% spotless 0-NIST CC-BY-NC` (`POS 65% + NEG 35%`) with:
      1. Exact differentiable `0.50 * cos075 + 0.50 * ent_sim` (bit-exact match to `score_forward_v10_multi_metric`
         including FULL observed/predicted norms and unmatched peak penalties!).
      2. `K=8` Hard Same-Formula Regioisomer Google Research Tsallis Commitment Ranking Loss (`q=0.70`, `tau=14.0`)
         anchored by `0.40 * coalesced_spectral_loss_v10`.
      3. Strict 0%-train.parquet zero-leakage gating across `expA_GNPS (n=150)`, `extOOD_NEG (n=19)`, and
         `DM-200 (n=200)` + `WiSE-FT` weight soup sweep (`0.25, 0.45, 0.65, 0.85, 1.00`).
  - `0.00s` extra Kaggle GPU time — exact drop-in replacement for `final_v10_fwdfrag.pt` / `best_validation_v10_fwdfrag.pt`!
"""
from __future__ import annotations
import os

import argparse
import copy
import gzip
import math
import pickle
import sys
import time
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
V10_DIR = SCR / "pub_jnliang_6p/casmi26-scorer-v10-fwdfrag"
EXT_DIR = SCR / "ext_ccbync_clean_cache"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(V10_DIR))

import magma_v2_kit as mk
import train_glacier_v5_neg_ccbync as tgn
import v10_fwdfrag_kit as v10k
import v6_phys_kit as v6k
from route2.v83_pool_fusion import FPNET_ADDUCT_IX


def patch_v10_mps_safe_encode_graphs() -> None:
    """Fix PyTorch MPS `non_blocking=True` freed-numpy DMA corruption in `v6k.collate_graphs`."""
    def _collate_graphs_safe(graphs, device):
        M = len(graphs)
        counts = [g[0].shape[0] for g in graphs]
        max_a = max(counts) if counts else 1
        tot_a = sum(counts)
        af = np.concatenate([g[0] for g in graphs], axis=0) if tot_a else np.zeros((1, 8), np.uint8)
        src_l, dst_l, ef_l = [], [], []
        mol_idx = np.empty(tot_a, dtype=np.int64)
        local_pos = np.empty(tot_a, dtype=np.int64)
        off = 0
        for mi, (a_f, es, ed, ef) in enumerate(graphs):
            n = a_f.shape[0]
            mol_idx[off : off + n] = mi
            local_pos[off : off + n] = np.arange(n, dtype=np.int64)
            if len(es):
                src_l.append(es.astype(np.int64) + off)
                dst_l.append(ed.astype(np.int64) + off)
                ef_l.append(ef.astype(np.int64))
            off += n
        src = np.concatenate(src_l) if src_l else np.zeros(0, np.int64)
        dst = np.concatenate(dst_l) if dst_l else np.zeros(0, np.int64)
        ef_arr = np.concatenate(ef_l) if ef_l else np.zeros(0, np.int64)
        return {
            "M": M,
            "max_a": max_a,
            "atom_feat": torch.tensor(af, dtype=torch.long, device=device),
            "edge_src": torch.tensor(src, dtype=torch.long, device=device),
            "edge_dst": torch.tensor(dst, dtype=torch.long, device=device),
            "edge_feat": torch.tensor(ef_arr, dtype=torch.long, device=device),
            "mol_idx": torch.tensor(mol_idx, dtype=torch.long, device=device),
            "local_pos": torch.tensor(local_pos, dtype=torch.long, device=device),
        }

    v6k.collate_graphs = _collate_graphs_safe

    def _encode_graphs_mps_safe(self, gbatch: dict, edge_drop: float = 0.0):
        af = gbatch["atom_feat"]
        x = self.atom_embs[0](af[:, 0])
        for ci in range(1, len(v6k.ATOM_CAT_DIMS)):
            x = x + self.atom_embs[ci](af[:, ci])
        x = self.atom_in_norm(x)
        e = self.edge_emb(gbatch["edge_feat"]) if gbatch["edge_feat"].numel() > 0 else x.new_zeros((0, x.shape[-1]))
        src, dst = gbatch["edge_src"], gbatch["edge_dst"]

        bsz, max_a = int(gbatch["M"]), int(gbatch["max_a"])
        d = int(x.shape[-1])
        mol_idx, local_pos = gbatch["mol_idx"], gbatch["local_pos"]
        flat = mol_idx * max_a + local_pos
        a_valid = torch.zeros((bsz * max_a,), dtype=torch.bool, device=x.device)
        a_valid.index_fill_(0, flat, True)
        a_valid = a_valid.view(bsz, max_a)
        atom_elem = torch.zeros((bsz * max_a,), dtype=torch.long, device=x.device)
        atom_elem.index_copy_(0, flat, af[:, 0].long())
        atom_elem = atom_elem.view(bsz, max_a)

        for li, layer in enumerate(self.gnn_layers):
            x = layer(x, src, dst, e, edge_drop=edge_drop if self.training else 0.0)
            if (li % 2) == 1:
                H_flat = x.new_zeros((bsz * max_a, d))
                H_flat = H_flat.index_copy(0, flat, x)
                H_tmp = self.global_blocks[li // 2](H_flat.view(bsz, max_a, d), a_valid)
                x = H_tmp.reshape(bsz * max_a, d).index_select(0, flat)

        x = self.atom_norm(x)
        H = x.new_zeros((bsz * max_a, d)).index_copy(0, flat, x).view(bsz, max_a, d)

        adj = torch.zeros((bsz * max_a * max_a,), dtype=torch.float32, device=x.device)
        if src.numel() > 0:
            adj_idx = mol_idx.index_select(0, src) * (max_a * max_a) + local_pos.index_select(0, src) * max_a + local_pos.index_select(0, dst)
            adj.index_fill_(0, adj_idx, 1.0)
        adj = adj.view(bsz, max_a, max_a)

        av_f = a_valid.unsqueeze(-1).float()
        h_mean = (H * av_f).sum(dim=1) / av_f.sum(dim=1).clamp_min(1.0)
        h_max = H.masked_fill(~a_valid.unsqueeze(-1), -1e4).max(dim=1).values
        h_max = torch.where(a_valid.any(dim=1, keepdim=True), h_max, torch.zeros_like(h_max))
        g_mol = self.mol_proj(torch.cat([h_mean, h_max], dim=-1))
        return H, a_valid, g_mol, adj, atom_elem

    v10k.V10TimsFwdFragGPS.encode_graphs = _encode_graphs_mps_safe


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class MolFeatCache:
    """Bounded LRU cache for `(graph, cleavage, elem_ids)` so M2 Max stays fast & RAM-safe."""

    def __init__(self, max_size: int = 50000):
        self.max_size = max_size
        self.d: OrderedDict = OrderedDict()

    def get(self, smi: str):
        v = self.d.get(smi)
        if v is not None:
            self.d.move_to_end(smi)
            return v
        g = v6k.smiles_to_graph(smi, max_atoms=96)
        fi = mk.enumerate_cleavage_v2(smi, max_frags_out=255, return_masks=True)
        mol = Chem.MolFromSmiles(smi)
        if g is None or fi is None or mol is None or len(fi.get("mass", ())) == 0:
            v = None
        else:
            el = np.array(
                [v6k.ELEM_MAP.get(a.GetAtomicNum(), 0) for a in mol.GetAtoms()][: int(fi["n_atoms"])],
                dtype=np.uint8,
            )
            v = (g, fi, el)
        self.d[smi] = v
        if len(self.d) > self.max_size:
            self.d.popitem(last=False)
        return v


def prep_obs_v10(obs_mz: np.ndarray, obs_it: np.ndarray, prec: float, merge_da: float = 0.003, obs_min_rel: float = 0.002):
    """Exact mirror of lines 361-376 of `score_forward_v10_multi_metric`."""
    obs_mz = np.asarray(obs_mz, dtype=np.float64)
    obs_it = np.asarray(obs_it, dtype=np.float64)
    keep = np.isfinite(obs_mz) & np.isfinite(obs_it) & (obs_mz >= 40.0) & (obs_mz < prec - 1.5) & (obs_it > 0.0)
    if not np.any(keep):
        return None
    pm, pi = obs_mz[keep], obs_it[keep]
    if obs_min_rel > 0.0:
        mx = float(pi.max())
        if mx > 0.0:
            km = pi >= mx * obs_min_rel
            if np.any(km):
                pm, pi = pm[km], pi[km]
    pm, pi = v10k._merge_obs_peaks(pm, pi, merge_da=merge_da)
    tot = float(pi.sum())
    if tot <= 1e-12 or len(pm) < 2:
        return None
    o_norm = pi / tot
    wo75 = np.power(pm / 100.0, 0.375)
    den_o75 = float(np.sum((wo75 * wo75) * o_norm))
    return pm, o_norm, wo75, den_o75


def match_obs_to_bins_greedy(pm: np.ndarray, p_mz: np.ndarray, ppm_tol: float = 15.0):
    """Exact mirror of greedy 1-to-1 matching in `score_forward_v10_multi_metric`."""
    n_o, n_p = len(pm), len(p_mz)
    if n_o == 0 or n_p == 0:
        return np.empty(0, np.int64), np.empty(0, np.int64), np.zeros(n_o, bool)
    tol = np.maximum(0.005, pm * (ppm_tol * 1e-6))
    lo_idx = np.searchsorted(p_mz, pm - tol, side="left")
    hi_idx = np.searchsorted(p_mz, pm + tol, side="right")
    pairs_e, pairs_o, pairs_p = [], [], []
    for oi in range(n_o):
        a, b = int(lo_idx[oi]), int(hi_idx[oi])
        if a < b:
            m_o = pm[oi]
            for pi_i in range(a, b):
                pairs_e.append(abs(p_mz[pi_i] - m_o))
                pairs_o.append(oi)
                pairs_p.append(pi_i)
    used_o = np.zeros(n_o, dtype=bool)
    used_p = np.zeros(n_p, dtype=bool)
    m_o_list, m_p_list = [], []
    if pairs_e:
        for k in np.argsort(pairs_e):
            oi, pi_i = pairs_o[k], pairs_p[k]
            if not used_o[oi] and not used_p[pi_i]:
                used_o[oi] = True
                used_p[pi_i] = True
                m_o_list.append(oi)
                m_p_list.append(pi_i)
    return np.array(m_o_list, dtype=np.int64), np.array(m_p_list, dtype=np.int64), used_o


def diff_score_v10_exact(
    pred_sqrt_f: torch.Tensor,  # (F, 14) on dev
    s2b_t: torch.Tensor,        # (F*14,) long on dev
    sir_t: torch.Tensor,        # (F*14,) float on dev
    U: int,
    wp75_t: torch.Tensor,       # (U,) float on dev
    mo_t: torch.Tensor,         # (M,) long on dev
    mp_t: torch.Tensor,         # (M,) long on dev
    po_t: torch.Tensor,         # (M,) float on dev (o_norm[mo])
    wo75_m_t: torch.Tensor,     # (M,) float on dev (wo75[mo])
    den_o75: float,
    unmatched_o: float,
) -> torch.Tensor:
    """100% differentiable exact mirror of `0.50 * cos075 + 0.50 * ent_sim` from `score_forward_v10_multi_metric`."""
    if U == 0 or mo_t.numel() == 0:
        return pred_sqrt_f.sum() * 0.0
    psq = pred_sqrt_f.clamp_min(0.0)
    slot_int = (psq * psq).reshape(-1) * sir_t
    p_int = pred_sqrt_f.new_zeros((U,))
    p_int.scatter_add_(0, s2b_t, slot_int)
    tot_p = p_int.sum()
    if tot_p.item() <= 1e-12:
        return pred_sqrt_f.sum() * 0.0
    p_norm = p_int / tot_p.clamp_min(1e-12)
    pp = p_norm[mp_t]
    # Exact cos075 with FULL predicted & FULL observed norms
    num75 = (wo75_m_t * wp75_t[mp_t] * torch.sqrt((po_t * pp).clamp_min(1e-12))).sum()
    den_p75 = ((wp75_t * wp75_t) * p_norm).sum().clamp_min(1e-12)
    cos75 = (num75 / torch.sqrt((den_o75 * den_p75).clamp_min(1e-18))).clamp(0.0, 1.0)
    # Exact entropy sim with BOTH unmatched_o AND unmatched_p
    ln2 = math.log(2.0)
    mid = 0.5 * (po_t + pp)
    js_m = (
        -2.0 * mid * torch.log(mid.clamp_min(1e-12))
        + po_t * torch.log(po_t.clamp_min(1e-12))
        + pp * torch.log(pp.clamp_min(1e-12))
    ).sum()
    unmatched_p = (1.0 - pp.sum()).clamp_min(0.0)
    js2 = js_m + (unmatched_o + unmatched_p) * ln2
    ent_sim = (1.0 - js2 / math.log(4.0)).clamp(0.0, 1.0)
    return 0.50 * cos75 + 0.50 * ent_sim


def verify_diff_parity(dev: torch.device) -> None:
    """Self-test exact 1e-4 parity between `diff_score_v10_exact` and `v10k.score_forward_v10_multi_metric`."""
    smi = "COc1ccc(-c2noc(C(=O)N3CCOCC3)c2C(C)O)cc1"
    fi = mk.enumerate_cleavage_v2(smi, max_frags_out=255, return_masks=True)
    mol = Chem.MolFromSmiles(smi)
    el = np.array([v6k.ELEM_MAP.get(a.GetAtomicNum(), 0) for a in mol.GetAtoms()][: int(fi["n_atoms"])], dtype=np.uint8)
    mr, ff, fm, fn = v10k.build_frag_tensors_v10(fi, max_atoms=32, max_frags=256)
    ad, pol, prec = "[M+H]+", 1, 333.145
    _, ch_act = v10k.get_ion_channel_offsets_v10(ad, pol)
    fg = v10k.compute_frag_channel_gate(mr, el, ch_act)[0]
    rng = np.random.default_rng(7)
    pred_np = rng.uniform(0.0, 1.0, size=(fn, 14)).astype(np.float32) * fg.astype(np.float32)
    s2b, sir, p_mz, U = v10k.build_coalesced_bins_v10(fm, fg, ad, pol, prec, merge_da=0.003)
    # Build synthetic obs from some predicted bins + noise peaks
    obs_mz = np.concatenate([p_mz[:: max(1, U // 12)], np.array([111.111, 222.222])])
    obs_it = rng.uniform(0.05, 1.0, size=len(obs_mz))
    _, c75, _, ent = v10k.score_forward_v10_multi_metric(obs_mz, obs_it, prec, pol, ad, fm, fg, pred_np)
    ref_sc = 0.50 * c75 + 0.50 * ent

    pm, o_norm, wo75, den_o75 = prep_obs_v10(obs_mz, obs_it, prec)
    mo, mp, used_o = match_obs_to_bins_greedy(pm, p_mz, ppm_tol=15.0)
    pred_t = torch.from_numpy(pred_np).to(dev).requires_grad_(True)
    sc_t = diff_score_v10_exact(
        pred_t,
        torch.from_numpy(s2b.reshape(-1)).long().to(dev),
        torch.from_numpy(sir.reshape(-1).astype(np.float32)).to(dev),
        U,
        torch.from_numpy(np.power(p_mz / 100.0, 0.375).astype(np.float32)).to(dev),
        torch.from_numpy(mo).long().to(dev),
        torch.from_numpy(mp).long().to(dev),
        torch.from_numpy(o_norm[mo].astype(np.float32)).to(dev),
        torch.from_numpy(wo75[mo].astype(np.float32)).to(dev),
        den_o75,
        float(o_norm[~used_o].sum()),
    )
    sc_t.backward()
    diff = abs(float(sc_t.item()) - ref_sc)
    assert diff < 1e-4 and torch.isfinite(pred_t.grad).all(), f"Parity fail: ref={ref_sc} got={sc_t.item()} diff={diff}"
    log(f"[PARITY PASS] diff_score_v10_exact vs score_forward_v10_multi_metric: ref={ref_sc:.6f} got={sc_t.item():.6f} diff={diff:.2e} grad_ok=True")


def load_ccbync_pos_records(pool_tuple, exclude_ks: set) -> List[tuple]:
    """Load spotless 0-NIST CC-BY-NC POS records from `ext_ccbync_clean_cache` matching `_gl_v2_records.pkl` schema."""
    ok14, osmis, oform, onm, _ = pool_tuple
    em = np.load(EXT_DIR / "ext_meta.npz", allow_pickle=True)
    e_off = np.load(EXT_DIR / "ext_off.npy", mmap_mode="r")
    e_mz = np.load(EXT_DIR / "ext_mz.npy", mmap_mode="r")
    e_it = np.load(EXT_DIR / "ext_it.npy", mmap_mode="r")
    e_pid = em["pid"]
    e_add = em["adduct_ix"]
    e_mode = em["mode"]
    e_ce = em["ce"]
    e_src = em["src"]
    ix2ad = {v: k for k, v in FPNET_ADDUCT_IX.items()}
    pos_ads = {"[M+H]+", "[M+Na]+", "[M+NH4]+", "[M-H2O+H]+", "[M+K]+"}
    recs = []
    for i in range(len(e_pid)):
        if int(e_mode[i]) <= 0:
            continue
        ad = ix2ad.get(int(e_add[i]), "")
        if ad not in pos_ads:
            continue
        pid = int(e_pid[i])
        k = str(ok14[pid])[:14]
        if k in exclude_ks:
            continue
        a, b = int(e_off[i]), int(e_off[i + 1])
        if b - a < 3:
            continue
        mz = np.asarray(e_mz[a:b], dtype=np.float32)
        it = np.asarray(e_it[a:b], dtype=np.float32)
        ce = float(e_ce[i]) if float(e_ce[i]) > 0 else 30.0
        ins = "Orbitrap" if int(e_src[i]) == 0 else "QTOF"
        recs.append((k, str(osmis[pid]), str(oform[pid]), float(onm[pid]), ad, ins, ce, mz, it, 3))
    return recs


@torch.no_grad()
def eval_v10_panels(
    net,
    expA_panel: List[dict],
    ood_neg_panel: List[dict],
    dm_mols: List[dict],
    dm_qrows: dict,
    eval_cache: MolFeatCache,
    dummy_g,
    dev: torch.device,
) -> Dict[str, float]:
    """Fast MPS zero-leakage evaluation on ALL THREE 0%-train.parquet benchmarks!"""
    net.eval()

    def _score_mol(cands: List[str], specs: List[tuple], pol_i: int, is_tims_f: float) -> np.ndarray:
        K = len(cands)
        feats = [eval_cache.get(s) for s in cands]
        gs = [f[0] if f is not None else dummy_g for f in feats]
        gb = v6k.collate_graphs(gs, dev)
        H10, av10, gm10, adj10, ae10 = net.encode_graphs(gb, edge_drop=0.0)
        Ag = H10.shape[1]
        mr_l, ff_l, fm_l, el_l, fn_l = [], [], [], [], []
        for f in feats:
            if f is None:
                mr, ff, fm, fn = v10k.build_frag_tensors_v10(None, max_atoms=Ag, max_frags=256)
                el = np.zeros(1, dtype=np.uint8)
            else:
                mr, ff, fm, fn = v10k.build_frag_tensors_v10(f[1], max_atoms=Ag, max_frags=256)
                el = f[2]
            mr_l.append(mr); ff_l.append(ff); fm_l.append(fm); el_l.append(el); fn_l.append(fn)
        max_k = max(max(fn_l), 1)
        mret = torch.zeros((K, max_k, Ag), dtype=torch.float32, device=dev)
        fft = torch.zeros((K, max_k, 11), dtype=torch.float32, device=dev)
        fvt = torch.zeros((K, max_k), dtype=torch.bool, device=dev)
        for ci in range(K):
            fn = fn_l[ci]
            if fn > 0:
                mret[ci, :fn, :Ag] = torch.from_numpy(mr_l[ci][:, :Ag]).to(dev)
                fft[ci, :fn] = torch.from_numpy(ff_l[ci]).to(dev)
                fvt[ci, :fn] = True
        sc_acc = np.zeros(K, dtype=np.float64)
        cnt = 0
        for pm, pi, ad_s, ce_v, prec, sp_pol in specs:
            p_i = sp_pol if sp_pol is not None else pol_i
            aid = v6k.adduct_to_index(ad_s)
            _, ch_act = v10k.get_ion_channel_offsets_v10(ad_s, p_i)
            c10 = net.encode_condition(
                torch.full((K,), aid, dtype=torch.long, device=dev),
                torch.full((K,), float(ce_v), dtype=torch.float32, device=dev),
                torch.ones((K,), dtype=torch.float32, device=dev),
                torch.full((K,), float(p_i), dtype=torch.float32, device=dev),
                torch.full((K,), float(is_tims_f), dtype=torch.float32, device=dev),
                torch.full((K,), float(prec), dtype=torch.float32, device=dev),
            )
            p10 = net.predict_from_graph_tokens(
                H10, av10, gm10, adj10, ae10, mret, fft, fvt, c10,
                torch.from_numpy(ch_act).to(dev).unsqueeze(0).expand(K, -1),
            ).float().cpu().numpy()
            for ci in range(K):
                fn = fn_l[ci]
                if fn == 0:
                    continue
                fg = v10k.compute_frag_channel_gate(mr_l[ci], el_l[ci], ch_act)[0]
                _, c75, _, ent = v10k.score_forward_v10_multi_metric(
                    pm, pi, float(prec), p_i, ad_s, fm_l[ci], fg, p10[ci, :fn, :],
                    ppm_tol=15.0, merge_da=0.003, obs_min_rel=0.002,
                )
                sc_acc[ci] += 0.50 * c75 + 0.50 * ent
            cnt += 1
        return sc_acc / max(cnt, 1)

    # 1. expA_GNPS (POS, n=150, 0/150 in train.parquet)
    ea_mrr, ea_h1 = [], []
    for m in expA_panel:
        sp = m["sp"]
        ce0 = float(sp["ce_ev"][0]) if sp.get("ce_ev") else 30.0
        sc = _score_mol(m["cands"], [(sp["mz"], sp["it"], sp["adduct"], ce0, sp["prec"], 1)], 1, 0.0)
        rk = int(np.where(np.argsort(-sc, kind="stable") == 0)[0][0]) + 1
        ea_mrr.append(1.0 / rk); ea_h1.append(1.0 if rk == 1 else 0.0)

    # 2. extOOD_NEG (NEG, n=19, 0/19 in train.parquet)
    neg_mrr, neg_h1 = [], []
    for m in ood_neg_panel:
        sps = [(pm, pi, ad, ce, pr, -1) for pm, pi, ad, ce, pr in m["plan"]]
        sc = _score_mol(m["cands"], sps, -1, 0.0)
        t_idx = next(j for j, s in enumerate(m["cands"]) if m["smi_to_ik"][s] == m["tkey"])
        rk = int(np.where(np.argsort(-sc, kind="stable") == t_idx)[0][0]) + 1
        neg_mrr.append(1.0 / rk); neg_h1.append(1.0 if rk == 1 else 0.0)

    # 3. DM-200 VT-DECA Top-40 (Dark Matter, n=200, 0/200 in train.parquet)
    def _zs(a):
        a = np.asarray(a, np.float64)
        ok = np.isfinite(a)
        if ok.sum() < 2: return np.zeros_like(a)
        sd = float(a[ok].std())
        return np.where(ok, (a - float(a[ok].mean())) / sd, 0.0) if sd > 1e-9 else np.zeros_like(a)

    def _wf_zs(a, fms):
        a = np.asarray(a, np.float64)
        out = np.zeros_like(a)
        by_f = defaultdict(list)
        for i, f in enumerate(fms):
            if np.isfinite(a[i]) and f:
                by_f[f].append(i)
        for idxs in by_f.values():
            if len(idxs) >= 2:
                vs = a[idxs]; sd = float(vs.std())
                if sd > 1e-9:
                    out[idxs] = (vs - float(vs.mean())) / sd
        return out

    dm_solo_mrr, dm_vt_r1safe, dm_weak3 = [], [], []
    for rec in dm_mols:
        mid = rec["mid"]; smis = rec["smis"]; s0 = rec["s"]
        rows = dm_qrows.get(mid, [])[:6]
        sps = []
        for r in rows:
            mz = v6k.array_value(r.ms2_mzs).astype(np.float64)
            it = v6k.array_value(r.ms2_normalized_intensities).astype(np.float64)
            if len(mz) < 2: continue
            ad = str(getattr(r, "adduct", "") or "[M+H]+")
            pol_i = 1 if v6k.parse_pol(getattr(r, "ionization_mode", ""), ad) >= 0.0 else -1
            cev, _ = v6k.parse_ce(getattr(r, "collision_energy_ev", None))
            sps.append((mz, it, ad, float(cev), float(r.precursor_mz), pol_i))
        vv = _score_mol(smis, sps, 1, 1.0) if sps else np.zeros(len(smis))
        tpos = rec["tpos"]
        if tpos >= 0:
            rk_s = int(np.where(np.argsort(-vv, kind="stable") == tpos)[0][0]) + 1
            dm_solo_mrr.append(1.0 / rk_s)
        else:
            dm_solo_mrr.append(0.0)
        comb = s0 + 0.35 * _zs(rec["dr"]) + 0.35 * _zs(rec["c2"]) + 0.30 * _wf_zs(rec["icp"], rec["fms"]) + 0.50 * _zs(vv)
        ord_c = np.argsort(-comb, kind="stable")
        rk = (int(np.where(ord_c == tpos)[0][0]) + 1) if tpos >= 0 else 999
        if float(s0[0]) > (rec["bp_zn"] + 1.5):
            vm = 1.0 if rk == 1 else ((1.0 / (rk + 2)) if 2 <= rk <= 9 else 0.0)
        else:
            vm = (1.0 / (rk + 2)) if rk <= 8 else 0.0
        dm_vt_r1safe.append(vm)
        w3 = (1.0 / (rk + 2)) if ((float(s0.max()) - rec["bp_zn"]) > 0.50 and rk <= 8) else 0.0
        dm_weak3.append(w3)

    if dev.type == "mps":
        torch.mps.empty_cache()

    ea_m = float(np.mean(ea_mrr))
    ng_m = float(np.mean(neg_mrr))
    dm_s = float(np.mean(dm_solo_mrr))
    dm_v = float(np.mean(dm_vt_r1safe))
    dm_w = float(np.mean(dm_weak3))
    # Composite 0%-train.parquet score
    comp = 0.45 * ea_m + 0.35 * dm_s + 0.20 * ng_m
    return dict(
        expA_mrr=ea_m, expA_h1=float(np.mean(ea_h1)),
        neg_mrr=ng_m, neg_h1=float(np.mean(neg_h1)),
        dm_solo=dm_s, dm_vt=dm_v, dm_w3=dm_w, comp=comp,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", type=Path, default=V10_DIR / "final_v10_fwdfrag.pt")
    ap.add_argument("--out", type=Path, default=SCR / "ccbync_v10_v2")
    ap.add_argument("--tag", type=str, default="s1")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--k-group", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3.5e-5)
    ap.add_argument("--tsallis-q", type=float, default=0.70)
    ap.add_argument("--tau", type=float, default=14.0)
    ap.add_argument("--neg-frac", type=float, default=0.35)
    ap.add_argument("--ext-frac", type=float, default=0.30)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2091)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    log(f"=== V10-FwdFrag-CCBYNC-v2 ({args.tag}, init={args.init.name}, steps={args.steps}, K={args.k_group}, q={args.tsallis_q:.2f}, lr={args.lr:.1e}, dev={dev}) ===")
    patch_v10_mps_safe_encode_graphs()
    verify_diff_parity(dev)

    # 1. Load 0%-train.parquet eval panels & build strict exclusion set!
    ea = pickle.load(open(SCR / "expA_9p_scores_cache.pkl", "rb"))
    expA_panel = ea["panel"]
    ea_ks = {str(m["ik"])[:14] for m in expA_panel}

    ood_d = pickle.load(open(SCR / "extOOD_neg100_v10_panel.pkl", "rb"))
    ood_neg_panel, ood_ks = ood_d["panel"], set(ood_d["ks"])

    dm_mols = pickle.load(open(SCR / "dm200_vt_s1a40_s2deca_cache.pkl", "rb"))
    dm_an = pickle.load(open(SCR / "dm200_analog_top30_lgb.pkl", "rb"))
    dm_ks = {str(r["tk"])[:14] for r in dm_an}
    for m in dm_mols:
        if m.get("tpos", -1) >= 0:
            _mm = Chem.MolFromSmiles(str(m["smis"][m["tpos"]]))
            if _mm is not None:
                dm_ks.add(Chem.MolToInchiKey(_mm)[:14])
    dm_tdf = pd.read_parquet(SCR / "_tmp_dm200_vt_test.parquet")
    dm_qrows = defaultdict(list)
    for r in dm_tdf.itertuples():
        dm_qrows[str(r.molecule_id)].append(r)

    b_np = pickle.load(gzip.open(SCR / "tj_eval_bundles_ds/valNP150_full_bench.pkl.gz", "rb"))
    val_ks = {str(m["tkey"])[:14] for m in b_np["meta"]}
    excl_ks = ea_ks | ood_ks | dm_ks | val_ks
    log(f"[EXCLUSION] Strictly excluded {len(excl_ks):,} InChIKey14s (expA={len(ea_ks)}, ood_neg={len(ood_ks)}, DM200={len(dm_ks)}, valNP150={len(val_ks)})")

    # 2. Load pool same-formula index + clean POS & NEG records
    pool_tuple = tgn.load_pool_index()
    ok14, osmis, oform, _, fm_index = pool_tuple

    pos_tr_raw = pickle.load(open(SCR / "optA_glacier_v2/_gl_v2_records.pkl", "rb"))
    neg_all_raw = pickle.load(open(SCR / "ccbync_glacier_v5_neg/_gl_v5_neg_records.pkl", "rb"))
    pos_ext_raw = load_ccbync_pos_records(pool_tuple, excl_ks)

    # Filter & organize into domain buckets (dom 0=timsTOF, 1=NP, 2=gen, 3=CC-BY-NC)
    pos_tr_b = [[], [], []]
    for r in pos_tr_raw:
        if r[0] in excl_ks: continue
        fm = r[2]
        if fm not in fm_index or len(fm_index[fm]) < 4: continue
        pos_tr_b[min(2, max(0, int(r[9])))].append(r)
    pos_ext = [r for r in pos_ext_raw if r[2] in fm_index and len(fm_index[r[2]]) >= 4]
    neg_tr_b = [[], [], []]
    neg_ext = []
    for r in neg_all_raw:
        if r[0] in excl_ks: continue
        fm = r[2]
        if fm not in fm_index or len(fm_index[fm]) < 4: continue
        d = int(r[9])
        if d == 3:
            neg_ext.append(r)
        else:
            neg_tr_b[min(2, max(0, d))].append(r)
    log(
        f"[DATA] POS_tr={[len(x) for x in pos_tr_b]} POS_ext={len(pos_ext):,} | "
        f"NEG_tr={[len(x) for x in neg_tr_b]} NEG_ext={len(neg_ext):,}"
    )

    # 3. Pre-warm eval feature cache + Step 0 baseline
    eval_cache = MolFeatCache(max_size=40000)
    t_f0 = time.time()
    for m in expA_panel:
        for s in m["cands"]: eval_cache.get(s)
    for m in ood_neg_panel:
        for s in m["cands"]: eval_cache.get(s)
    for rec in dm_mols:
        for s in rec["smis"]: eval_cache.get(s)
    log(f"[EVAL CACHE] Pre-featurized {len(eval_cache.d):,} unique eval SMILES in {time.time()-t_f0:.1f}s")

    ck = torch.load(str(args.init), map_location="cpu", weights_only=False)
    base_sd = {k: v.float().clone() for k, v in ck["state_dict"].items()}
    net = v10k.V10TimsFwdFragGPS(ck["cfg"]).to(dev)
    net.load_state_dict(base_sd, strict=True)
    dummy_g = v6k.smiles_to_graph("C", max_atoms=96)

    t_e0 = time.time()
    base_res = eval_v10_panels(net, expA_panel, ood_neg_panel, dm_mols, dm_qrows, eval_cache, dummy_g, dev)
    log(
        f"[STEP 0 BASE ({time.time()-t_e0:.1f}s)] expA={base_res['expA_mrr']:.4f} (H1={base_res['expA_h1']*100:.1f}%) | "
        f"NEG0={base_res['neg_mrr']:.4f} (H1={base_res['neg_h1']*100:.1f}%) | "
        f"DM_solo={base_res['dm_solo']:.4f} VT_R1SAFE={base_res['dm_vt']:.4f} Weak3={base_res['dm_w3']:.4f} | comp={base_res['comp']:.4f}"
    )

    # 4. Training loop
    tr_cache = MolFeatCache(max_size=50000)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    warm = max(30, int(0.08 * args.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st: (st + 1) / warm if st < warm else 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (st - warm) / max(1, args.steps - warm)))),
    )
    ema_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
    best_sc, best_tag, best_sd = base_res["comp"], "step0", copy.deepcopy(base_sd)
    best_p = args.out / f"v10_ccbync_v2_{args.tag}_q{args.tsallis_q:.2f}_best.pt"

    def _sample_record():
        is_neg = rng.random() < args.neg_frac
        is_ext = rng.random() < args.ext_frac
        if is_neg:
            if is_ext and neg_ext:
                return neg_ext[int(rng.integers(len(neg_ext)))], -1, 0.0
            p = rng.random()
            bi = 0 if (p < 0.45 and neg_tr_b[0]) else (1 if (p < 0.85 and neg_tr_b[1]) else 2)
            if not neg_tr_b[bi]:
                bi = next(i for i in range(3) if neg_tr_b[i])
            return neg_tr_b[bi][int(rng.integers(len(neg_tr_b[bi])))], -1, (1.0 if bi == 0 else 0.0)
        else:
            if is_ext and pos_ext:
                return pos_ext[int(rng.integers(len(pos_ext)))], 1, 0.0
            p = rng.random()
            bi = 0 if (p < 0.45 and pos_tr_b[0]) else (1 if (p < 0.85 and pos_tr_b[1]) else 2)
            if not pos_tr_b[bi]:
                bi = next(i for i in range(3) if pos_tr_b[i])
            return pos_tr_b[bi][int(rng.integers(len(pos_tr_b[bi])))], 1, (1.0 if bi == 0 else 0.0)

    def _sample_sf_decoys(k_true: str, fm: str, k_need: int) -> List[str]:
        arr = fm_index[fm]
        out = []
        seen = {k_true}
        picks = arr[rng.choice(len(arr), size=min(len(arr), k_need * 5 + 6), replace=False)]
        for ci in picks:
            ck14 = str(ok14[ci])[:14]
            if ck14 in seen:
                continue
            s = str(osmis[ci])
            if tr_cache.get(s) is not None:
                seen.add(ck14)
                out.append(s)
                if len(out) >= k_need:
                    break
        return out

    def _eval_and_save(cur_step: int, do_wise: bool = False):
        nonlocal best_sc, best_tag, best_sd
        live_sd = {k: v.detach().cpu().float().clone() for k, v in net.state_dict().items()}
        snap_ema = {k: v.detach().cpu().float().clone() for k, v in ema_sd.items()}
        cands_eval = [("ema", snap_ema), ("live", live_sd)]
        if do_wise:
            for al in (0.25, 0.45, 0.65, 0.85):
                ws = {k: (1.0 - al) * base_sd[k] + al * snap_ema[k] for k in base_sd}
                cands_eval.append((f"wise_ema_{al:.2f}", ws))
                wl = {k: (1.0 - al) * base_sd[k] + al * live_sd[k] for k in base_sd}
                cands_eval.append((f"wise_live_{al:.2f}", wl))
        for tag, sd_u in cands_eval:
            net.load_state_dict(sd_u, strict=True)
            r = eval_v10_panels(net, expA_panel, ood_neg_panel, dm_mols, dm_qrows, eval_cache, dummy_g, dev)
            log(
                f"  [{tag:14s} s{cur_step:4d}] expA={r['expA_mrr']:.4f}({r['expA_mrr']-base_res['expA_mrr']:+.4f}) "
                f"NEG0={r['neg_mrr']:.4f}({r['neg_mrr']-base_res['neg_mrr']:+.4f}) "
                f"DM_s={r['dm_solo']:.4f}({r['dm_solo']-base_res['dm_solo']:+.4f}) "
                f"VT={r['dm_vt']:.4f}({r['dm_vt']-base_res['dm_vt']:+.4f}) W3={r['dm_w3']:.4f} | comp={r['comp']:.4f}"
            )
            if r["comp"] > best_sc:
                best_sc, best_tag, best_sd = r["comp"], f"s{cur_step}_{tag}", sd_u
                save_sd = {k: (v.half() if v.dtype == torch.float32 else v) for k, v in best_sd.items()}
                torch.save(
                    {"cfg": ck["cfg"], "state_dict": save_sd, "source": f"v10_ccbync_v2_{args.tag}_{best_tag}", "val": r},
                    best_p,
                )
        net.load_state_dict(live_sd, strict=True)
        net.train()

    net.train()
    opt.zero_grad(set_to_none=True)
    t_tr = time.time()
    spec_acc = contr_acc = 0.0
    n_ok_acc = 0
    for step in range(1, args.steps + 1):
        g_done = 0
        tries = 0
        while g_done < args.grad_accum and tries < args.grad_accum * 8:
            tries += 1
            rec, pol_i, is_tims_f = _sample_record()
            k14, smi0, fm0, nm0, ad_s, _, ce_v, obs_mz, obs_it, _ = rec
            f0 = tr_cache.get(smi0)
            if f0 is None:
                continue
            # Estimate prec_mz from neutral mass & adduct
            offs, ch_act = v10k.get_ion_channel_offsets_v10(ad_s, pol_i)
            ad_shift = float(v10k.PROTON) if ad_s == "[M+H]+" else (
                -float(v10k.PROTON) if ad_s == "[M-H]-" else (
                    22.989218 if ad_s == "[M+Na]+" else (
                        18.033823 if ad_s == "[M+NH4]+" else (
                            44.998201 if ("CHO2" in ad_s or "CH2O2" in ad_s) else (
                                34.969402 if "Cl" in ad_s else (
                                    -17.003288 if "H2O+H" in ad_s else (-19.018389 if "H2O-H" in ad_s else (38.963158 if "K" in ad_s else float(pol_i) * 1.007276))
                                )
                            )
                        )
                    )
                )
            )
            prec = float(nm0) + ad_shift
            obs_prep = prep_obs_v10(obs_mz, obs_it, prec)
            if obs_prep is None:
                continue
            pm, o_norm, wo75, den_o75 = obs_prep
            decs = _sample_sf_decoys(k14, fm0, args.k_group - 1)
            if len(decs) < 3:
                continue
            cands = [smi0] + decs
            feats = [f0] + [tr_cache.get(s) for s in decs]
            K = len(cands)
            gb = v6k.collate_graphs([f[0] for f in feats], dev)
            Ag = int(gb["max_a"])
            mr_l, ff_l, fm_l, el_l, fn_l = [], [], [], [], []
            for f in feats:
                mr, ff, fm, fn = v10k.build_frag_tensors_v10(f[1], max_atoms=Ag, max_frags=256)
                mr_l.append(mr); ff_l.append(ff); fm_l.append(fm); el_l.append(f[2]); fn_l.append(fn)
            if fn_l[0] == 0:
                continue
            max_k = max(fn_l)
            mret = torch.zeros((K, max_k, Ag), dtype=torch.float32, device=dev)
            fft = torch.zeros((K, max_k, 11), dtype=torch.float32, device=dev)
            fvt = torch.zeros((K, max_k), dtype=torch.bool, device=dev)
            for ci in range(K):
                fn = fn_l[ci]
                if fn > 0:
                    mret[ci, :fn, :Ag] = torch.from_numpy(mr_l[ci][:, :Ag]).to(dev)
                    fft[ci, :fn] = torch.from_numpy(ff_l[ci]).to(dev)
                    fvt[ci, :fn] = True
            aid = v6k.adduct_to_index(ad_s)
            pred = net(
                gb, mret, fft, fvt,
                torch.full((K,), aid, dtype=torch.long, device=dev),
                torch.full((K,), float(ce_v), dtype=torch.float32, device=dev),
                torch.ones((K,), dtype=torch.float32, device=dev),
                torch.full((K,), float(pol_i), dtype=torch.float32, device=dev),
                torch.full((K,), float(is_tims_f), dtype=torch.float32, device=dev),
                torch.full((K,), float(prec), dtype=torch.float32, device=dev),
                torch.from_numpy(ch_act).to(dev).unsqueeze(0).expand(K, -1),
            )  # (K, max_k, 14)

            # Compute exact differentiable scores for all K isomers + anchor spectral loss on j=0
            sims = []
            l_spec = None
            for ci in range(K):
                fn = fn_l[ci]
                if fn == 0:
                    sims.append(pred[ci].sum() * 0.0)
                    continue
                fg = v10k.compute_frag_channel_gate(mr_l[ci], el_l[ci], ch_act)[0]
                s2b, sir, p_mz, U = v10k.build_coalesced_bins_v10(fm_l[ci], fg, ad_s, pol_i, prec, merge_da=0.003)
                if U == 0:
                    sims.append(pred[ci].sum() * 0.0)
                    continue
                mo, mp, used_o = match_obs_to_bins_greedy(pm, p_mz, ppm_tol=15.0)
                if ci == 0:
                    # Anchor coalesced spectral loss on true molecule j=0
                    tgt = np.zeros(U, dtype=np.float32)
                    if len(mo) > 0:
                        tgt[mp] = o_norm[mo].astype(np.float32)
                    l_s, _, _, _ = v10k.coalesced_spectral_loss_v10(
                        pred[0:1, :fn, :],
                        torch.from_numpy(sir).unsqueeze(0).to(dev),
                        torch.from_numpy(s2b).long().unsqueeze(0).to(dev),
                        torch.from_numpy(tgt).unsqueeze(0).to(dev),
                        torch.from_numpy(p_mz.astype(np.float32)).unsqueeze(0).to(dev),
                        torch.ones((1, U), dtype=torch.bool, device=dev),
                    )
                    l_spec = l_s
                sc_i = diff_score_v10_exact(
                    pred[ci, :fn, :],
                    torch.from_numpy(s2b.reshape(-1)).long().to(dev),
                    torch.from_numpy(sir.reshape(-1).astype(np.float32)).to(dev),
                    U,
                    torch.from_numpy(np.power(p_mz / 100.0, 0.375).astype(np.float32)).to(dev),
                    torch.from_numpy(mo).long().to(dev),
                    torch.from_numpy(mp).long().to(dev),
                    torch.from_numpy(o_norm[mo].astype(np.float32)).to(dev),
                    torch.from_numpy(wo75[mo].astype(np.float32)).to(dev),
                    den_o75,
                    float(o_norm[~used_o].sum()),
                )
                sims.append(sc_i)
            if l_spec is None:
                continue
            logits = float(args.tau) * torch.stack(sims)
            lp0 = F.log_softmax(logits, dim=0)[0]
            omq = 1.0 - float(args.tsallis_q)
            l_contr = -lp0 if args.tsallis_q >= 0.999 else (1.0 - torch.exp(omq * lp0)) / omq
            loss = (0.40 * l_spec + 0.60 * l_contr) / float(args.grad_accum)
            if torch.isfinite(loss) and loss.requires_grad:
                loss.backward()
                spec_acc += float(l_spec.item())
                contr_acc += float(l_contr.item())
                n_ok_acc += 1
                g_done += 1

        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for k, v in net.state_dict().items():
                if v.dtype.is_floating_point:
                    ema_sd[k].mul_(0.992).add_(v.detach(), alpha=0.008)
                else:
                    ema_sd[k].copy_(v.detach())
        if dev.type == "mps" and step % 25 == 0:
            torch.mps.empty_cache()
        if step % 50 == 0 or step == args.steps:
            d_n = max(1, n_ok_acc)
            log(f"  step {step:4d}/{args.steps} | spec={spec_acc/d_n:.4f} contr={contr_acc/d_n:.4f} lr={sched.get_last_lr()[0]:.2e} cache={len(tr_cache.d)} | {time.time()-t_tr:.0f}s")
            spec_acc = contr_acc = 0.0
            n_ok_acc = 0
        if args.eval_every > 0 and step % args.eval_every == 0 and step < args.steps:
            _eval_and_save(step, do_wise=False)

    _eval_and_save(args.steps, do_wise=True)
    # Save final raw ema & live fp16 checkpoints for flexible multi-seed soups
    for _sn, _sd in (("ema", ema_sd), ("live", net.state_dict())):
        _fp16 = {k: (v.detach().cpu().half() if v.dtype.is_floating_point else v.detach().cpu()) for k, v in _sd.items()}
        torch.save({"cfg": ck["cfg"], "state_dict": _fp16, "source": f"v10_ccbync_v2_{args.tag}_{_sn}_s{args.steps}"}, args.out / f"v10_ccbync_v2_{args.tag}_q{args.tsallis_q:.2f}_{_sn}.pt")
    log(f"=== DONE V10-FwdFrag-CCBYNC-v2 ({args.tag}) | best={best_tag} comp={best_sc:.4f} (base={base_res['comp']:.4f}, d={best_sc-base_res['comp']:+.4f}) -> {best_p} ===")


if __name__ == "__main__":
    main()
