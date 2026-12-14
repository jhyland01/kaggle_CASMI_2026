#!/usr/bin/env python3
"""Train 100% NIST-Free CC-BY-NC Dual-Polarity `V11-IsomerCross-CCBYNC-v2` (Tsallis Commitment Tuning, MIT).

Upgrades stock `V11MultiSpecIsomerCrossPhys` (`24.78 MB` FP16, 2 seeds in `DECA-10P` POS + NEG + `7/6/5-Arch Swap`)
using `70% train.parquet (Enveda timsTOF + NP upweighted)` + `30% spotless 0-NIST CC-BY-NC` (`POS 65% + NEG 35%`)
with vectorized `B=8` slates x `K=8` hard same-formula regioisomers and Google Research Tsallis Commitment Tuning
(`q=0.70` / `q=0.75`) + `0.15` global InfoNCE + `WiSE-FT` weight soup sweep (`0.00s` extra Kaggle GPU time!).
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
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors

RDLogger.DisableLog("rdApp.*")

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
V11_DIR = SCR / "pub_jnliang_6p/casmi26-scorer-v11-isomercross"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(V11_DIR))

import magma_v2_kit as mk
import train_glacier_v5_neg_ccbync as tgn
import train_v10_fwdfrag_ccbync_v2 as tv10
import v11_isomer_crossphys_kit as v11k
import v6_phys_kit as v6k


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def patch_v11_mps_safe() -> None:
    """Fix PyTorch MPS `non_blocking=True` freed-numpy DMA corruption & 2D fancy-indexing in V11."""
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
            "M": M, "max_a": max_a,
            "atom_feat": torch.tensor(af, dtype=torch.long, device=device),
            "edge_src": torch.tensor(src, dtype=torch.long, device=device),
            "edge_dst": torch.tensor(dst, dtype=torch.long, device=device),
            "edge_feat": torch.tensor(ef_arr, dtype=torch.long, device=device),
            "mol_idx": torch.tensor(mol_idx, dtype=torch.long, device=device),
            "local_pos": torch.tensor(local_pos, dtype=torch.long, device=device),
        }

    v6k.collate_graphs = _collate_graphs_safe

    def _encode_graphs_v11_safe(self, gbatch: dict, edge_drop: float = 0.0):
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
                H_flat = x.new_zeros((bsz * max_a, d)).index_copy(0, flat, x)
                H_tmp = self.global_blocks[li // 2](H_flat.view(bsz, max_a, d), a_valid)
                x = H_tmp.reshape(bsz * max_a, d).index_select(0, flat)

        x = self.atom_norm(x)
        H = x.new_zeros((bsz * max_a, d)).index_copy(0, flat, x).view(bsz, max_a, d)
        av_f = a_valid.unsqueeze(-1).float()
        h_mean = (H * av_f).sum(dim=1) / av_f.sum(dim=1).clamp_min(1.0)
        h_max = H.masked_fill(~a_valid.unsqueeze(-1), -1e4).max(dim=1).values
        h_max = torch.where(a_valid.any(dim=1, keepdim=True), h_max, torch.zeros_like(h_max))
        z_mol = F.normalize(self.mol_glob_proj(torch.cat([h_mean, h_max], dim=-1)).float(), dim=-1)
        return H, a_valid, atom_elem, z_mol

    v11k.V11MultiSpecIsomerCrossPhys.encode_graphs = _encode_graphs_v11_safe


class V11FeatCache:
    def __init__(self, max_size: int = 55000):
        self.max_size = max_size
        self.d: OrderedDict = OrderedDict()

    def get(self, smi: str):
        v = self.d.get(smi)
        if v is not None:
            self.d.move_to_end(smi)
            return v
        g = v6k.smiles_to_graph(smi, max_atoms=96)
        fi = mk.enumerate_cleavage_v2(smi, max_frags_out=191, return_masks=True)
        if g is None or fi is None or len(fi.get("mass", ())) == 0:
            v = None
        else:
            fa = v11k.build_v11_frag_arrays(fi, max_atoms=96, max_frags=192)
            v = (g, fa)
        self.d[smi] = v
        if len(self.d) > self.max_size:
            self.d.popitem(last=False)
        return v


def collate_v11_frags(feats: List[tuple], dev: torch.device):
    M = len(feats)
    mf = max(max(f[1][4] for f in feats), 1)
    max_a = max(max(f[0][0].shape[0] for f in feats), 1)
    mr = np.zeros((M, mf, max_a), dtype=np.float32)
    fm = np.zeros((M, mf), dtype=np.float32)
    fc = np.zeros((M, mf), dtype=np.float32)
    fd = np.zeros((M, mf), dtype=np.uint8)
    fv = np.zeros((M, mf), dtype=bool)
    for ci, (_, (a, b, c, d, fn)) in enumerate(feats):
        if fn > 0:
            mr[ci, :fn, :max_a] = a[:fn, :max_a]
            fm[ci, :fn] = b[:fn]
            fc[ci, :fn] = c[:fn]
            fd[ci, :fn] = d[:fn]
            fv[ci, :fn] = True
    return (
        torch.tensor(mr, dtype=torch.float32, device=dev),
        torch.tensor(fm, dtype=torch.float32, device=dev),
        torch.tensor(fc, dtype=torch.float32, device=dev),
        torch.tensor(fd, dtype=torch.uint8, device=dev),
        torch.tensor(fv, dtype=torch.bool, device=dev),
    )


def pack_sbatch_list(pks: List[dict], dev: torch.device) -> dict:
    mpl = max(max(int(pk["pk_valid"].sum()) for pk in pks), 1)
    out = {}
    for k in pks[0]:
        arr = np.stack([pk[k][:mpl] for pk in pks], axis=0)
        out[k] = torch.tensor(arr, device=dev)
    return out


def tsallis_v11_loss(logits_iso, cand_valid, z_spec, z_mol_pos, log_tau_iso, log_tau_glob, q: float = 0.70, w_glob: float = 0.08):
    tau_iso = log_tau_iso.float().clamp(-2.0, 2.0).exp()
    scaled = (logits_iso.float() / tau_iso).masked_fill(~cand_valid, -1e4)
    has_neg = cand_valid[:, 1:].any(dim=1)
    lp0 = F.log_softmax(scaled, dim=-1)[:, 0]
    if q >= 0.999:
        l_iso_per = -lp0
    else:
        omq = 1.0 - float(q)
        l_iso_per = (1.0 - torch.exp(omq * lp0)) / omq
    l_iso = (l_iso_per * has_neg.float()).sum() / has_neg.float().sum().clamp_min(1.0)

    tau_g = log_tau_glob.float().clamp(math.log(0.02), math.log(0.5)).exp()
    sim = (z_spec.float() @ z_mol_pos.float().T) / tau_g
    tgt_g = torch.arange(sim.shape[0], dtype=torch.long, device=sim.device)
    l_glob = 0.5 * (F.cross_entropy(sim, tgt_g) + F.cross_entropy(sim.T, tgt_g))
    return (1.0 - w_glob) * l_iso + w_glob * l_glob, l_iso, l_glob


@torch.no_grad()
def eval_v11_panels(net, expA_panel, ood_neg_panel, vneg_panel, vneg_base, ea_base, cache: V11FeatCache, dummy_feat, dev: torch.device) -> Dict[str, float]:
    net.eval()

    def _score_one(cands, sps):
        K = len(cands)
        feats = [cache.get(s) or dummy_feat for s in cands]
        pk = v11k.pack_multi_spectra_peaks(sps, max_specs=4, peaks_per_spec=32, obs_min_rel=0.002)
        sb = pack_sbatch_list([pk], dev)
        gb = v6k.collate_graphs([f[0] for f in feats], dev)
        mr, fm, fc, fd, fv = collate_v11_frags(feats, dev)
        lg, _, _ = net.forward_slates(sb, gb, mr, fm, fc, fd, fv, K=K, edge_drop=0.0)
        return lg[0].float().cpu().numpy()

    def _zs(a):
        a = np.asarray(a, np.float64)
        ok = np.isfinite(a)
        if ok.sum() < 2: return np.zeros_like(a)
        sd = float(a[ok].std())
        return np.where(ok, (a - float(a[ok].mean())) / sd, 0.0) if sd > 1e-9 else np.zeros_like(a)

    # 1. expA_GNPS (0-train POS, n=150)
    ea_m, ea_h1, ea_ens = [], [], []
    for i, m in enumerate(expA_panel):
        sp = m["sp"]
        ce0 = float(sp["ce_ev"][0]) if sp.get("ce_ev") else 30.0
        sps = [(np.asarray(sp["mz"], float), np.asarray(sp["it"], float), float(sp["prec"]), v6k.adduct_to_index(sp["adduct"]), 1, ce0, 1.0, 0.0)]
        sc = _score_one(m["cands"], sps)
        rk = int(np.where(np.argsort(-sc, kind="stable") == 0)[0][0]) + 1
        ea_m.append(1.0 / rk); ea_h1.append(1.0 if rk == 1 else 0.0)
        cs = m["cands"]
        c_gl = np.array([ea_base["gl"][i].get(s, np.nan) for s in cs])
        c_ic = np.array([ea_base["ice"][i].get(s, np.nan) for s in cs])
        c_c2 = np.array([ea_base["c2"][i].get(s, np.nan) for s in cs])
        c_dr = np.array([ea_base["dreams"][i].get(s, np.nan) for s in cs])
        c_ip = np.array([ea_base["icp"][i].get(s, np.nan) for s in cs])
        c_10 = np.array([ea_base["v10"][i].get(s, np.nan) for s in cs])
        ens = 0.16 * _zs(c_gl) + 0.16 * _zs(c_ic) + 0.13 * _zs(c_c2) + 0.19 * _zs(c_dr) + 0.11 * _zs(c_ip) + 0.11 * _zs(c_10) + 0.09 * _zs(sc)
        rke = int(np.where(np.argsort(-ens, kind="stable") == 0)[0][0]) + 1
        ea_ens.append(1.0 / rke)

    # 2. extOOD_NEG (0-train NEG, n=19)
    ng_m, ng_h1 = [], []
    for m in ood_neg_panel:
        sps = [(np.asarray(pm, float), np.asarray(pi, float), float(pr), v6k.adduct_to_index(str(ad)), -1, float(ce or 30.0), 1.0, 0.0) for pm, pi, ad, ce, pr in m["plan"][:4]]
        sc = _score_one(m["cands"], sps)
        t_idx = next(j for j, s in enumerate(m["cands"]) if m["smi_to_ik"][s] == m["tkey"])
        rk = int(np.where(np.argsort(-sc, kind="stable") == t_idx)[0][0]) + 1
        ng_m.append(1.0 / rk); ng_h1.append(1.0 if rk == 1 else 0.0)

    # 3. valNP150_NEG (Enveda timsTOF NEG, n=133, strictly excluded!)
    vn_m, vn_ens = [], []
    for i, m in enumerate(vneg_panel):
        _m0 = Chem.MolFromSmiles(m["cands"][0])
        _nm0 = float(Descriptors.ExactMolWt(_m0)) if _m0 is not None else 350.0
        sps = []
        for pl in m["plan"][:4]:
            pm, pi, ad = np.asarray(pl[0], float), np.asarray(pl[1], float), str(pl[2])
            ce_r = pl[4] if len(pl) > 4 else 30.0
            try: ce_f = float(ce_r) if (ce_r is not None and np.isfinite(float(ce_r))) else 30.0
            except Exception: ce_f = 30.0
            sh = -1.007276 if ad == "[M-H]-" else (44.998201 if ("CHO2" in ad or "CH2O2" in ad) else (34.969402 if "Cl" in ad else -1.007276))
            sps.append((pm, pi, _nm0 + sh, v6k.adduct_to_index(ad), -1, ce_f, 1.0, 1.0))
        sc = _score_one(m["cands"], sps)
        t_idx = next(j for j, s in enumerate(m["cands"]) if m["smi_to_ik"][s] == m["tkey"])
        rk = int(np.where(np.argsort(-sc, kind="stable") == t_idx)[0][0]) + 1
        vn_m.append(1.0 / rk)
        raw_fw = 0.78 * np.asarray(vneg_base["gln"][i], float) + 0.22 * np.asarray(vneg_base["icen"][i], float)
        ens = 0.31 * _zs(vneg_base["dr"][i]) + 0.20 * _zs(vneg_base["c2"][i]) + 0.19 * _zs(raw_fw) + 0.11 * _zs(sc)
        rke = int(np.where(np.argsort(-ens, kind="stable") == t_idx)[0][0]) + 1
        vn_ens.append(1.0 / rke)

    if dev.type == "mps":
        torch.mps.empty_cache()

    ea_v = float(np.mean(ea_m)); ng_v = float(np.mean(ng_m)); vn_v = float(np.mean(vn_m))
    comp = 0.50 * ea_v + 0.30 * vn_v + 0.20 * ng_v
    return dict(
        expA=ea_v, expA_h1=float(np.mean(ea_h1)), expA_ens=float(np.mean(ea_ens)),
        neg0=ng_v, neg0_h1=float(np.mean(ng_h1)),
        vneg=vn_v, vneg_ens=float(np.mean(vn_ens)), comp=comp,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", type=Path, default=V11_DIR / "best_validation_v11_isomercross.pt")
    ap.add_argument("--out", type=Path, default=SCR / "ccbync_v11_v2")
    ap.add_argument("--tag", type=str, default="s1")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch-slates", type=int, default=6)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--k-group", type=int, default=8)
    ap.add_argument("--lr", type=float, default=4.5e-5)
    ap.add_argument("--tsallis-q", type=float, default=0.70)
    ap.add_argument("--neg-frac", type=float, default=0.35)
    ap.add_argument("--ext-frac", type=float, default=0.30)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=3091)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    patch_v11_mps_safe()

    log(f"=== V11-IsomerCross-CCBYNC-v2 ({args.tag}, init={args.init.name}, steps={args.steps}, B={args.batch_slates}x{args.grad_accum}, K={args.k_group}, q={args.tsallis_q:.2f}, lr={args.lr:.1e}, dev={dev}) ===")

    # 1. Load zero-leakage panels & strict exclusion set
    ea = pickle.load(open(SCR / "expA_9p_scores_cache.pkl", "rb"))
    ea_ks = {str(m["ik"])[:14] for m in ea["panel"]}
    ood_d = pickle.load(open(SCR / "extOOD_neg100_v10_panel.pkl", "rb"))
    ood_ks = set(ood_d["ks"])
    vneg = pickle.load(open(SCR / "valNP150_neg_5arch_cache.pkl", "rb"))
    dm_an = pickle.load(open(SCR / "dm200_analog_top30_lgb.pkl", "rb"))
    dm_ks = {str(r["tk"])[:14] for r in dm_an}
    b_np = pickle.load(gzip.open(SCR / "tj_eval_bundles_ds/valNP150_full_bench.pkl.gz", "rb"))
    val_ks = {str(m["tkey"])[:14] for m in b_np["meta"]}
    excl_ks = ea_ks | ood_ks | dm_ks | val_ks
    log(f"[EXCLUSION] Strictly excluded {len(excl_ks):,} InChIKey14s")

    pool_tuple = tgn.load_pool_index()
    ok14, osmis, oform, _, fm_index = pool_tuple
    pos_tr_raw = pickle.load(open(SCR / "optA_glacier_v2/_gl_v2_records.pkl", "rb"))
    neg_all_raw = pickle.load(open(SCR / "ccbync_glacier_v5_neg/_gl_v5_neg_records.pkl", "rb"))
    pos_ext_raw = tv10.load_ccbync_pos_records(pool_tuple, excl_ks)

    pos_tr_b = [[], [], []]
    for r in pos_tr_raw:
        if r[0] in excl_ks or r[2] not in fm_index or len(fm_index[r[2]]) < 4: continue
        pos_tr_b[min(2, max(0, int(r[9])))].append(r)
    pos_ext = [r for r in pos_ext_raw if r[2] in fm_index and len(fm_index[r[2]]) >= 4]
    neg_tr_b = [[], [], []]; neg_ext = []
    for r in neg_all_raw:
        if r[0] in excl_ks or r[2] not in fm_index or len(fm_index[r[2]]) < 4: continue
        d = int(r[9])
        if d == 3: neg_ext.append(r)
        else: neg_tr_b[min(2, max(0, d))].append(r)
    log(f"[DATA] POS_tr={[len(x) for x in pos_tr_b]} POS_ext={len(pos_ext):,} | NEG_tr={[len(x) for x in neg_tr_b]} NEG_ext={len(neg_ext):,}")

    # 2. Pre-warm eval cache
    eval_cache = V11FeatCache(max_size=40000)
    t_f0 = time.time()
    for m in ea["panel"]:
        for s in m["cands"]: eval_cache.get(s)
    for m in ood_d["panel"]:
        for s in m["cands"]: eval_cache.get(s)
    for m in vneg["panel"]:
        for s in m["cands"]: eval_cache.get(s)
    log(f"[EVAL CACHE] Pre-featurized {len(eval_cache.d):,} unique eval SMILES in {time.time()-t_f0:.1f}s")
    dummy_feat = (v6k.smiles_to_graph("C", max_atoms=96), v11k.build_v11_frag_arrays(None, max_atoms=96, max_frags=192))

    ck = torch.load(str(args.init), map_location="cpu", weights_only=False)
    base_sd = {k: v.float().clone() for k, v in ck["state_dict"].items()}
    net = v11k.V11MultiSpecIsomerCrossPhys(ck["cfg"]).to(dev)
    net.load_state_dict(base_sd, strict=True)

    t_e0 = time.time()
    base_res = eval_v11_panels(net, ea["panel"], ood_d["panel"], vneg["panel"], vneg, ea, eval_cache, dummy_feat, dev)
    log(
        f"[STEP 0 BASE ({time.time()-t_e0:.1f}s)] expA={base_res['expA']:.4f}(H1={base_res['expA_h1']*100:.1f}%,ens={base_res['expA_ens']:.4f}) | "
        f"NEG0={base_res['neg0']:.4f}(H1={base_res['neg0_h1']*100:.1f}%) | "
        f"vNEG={base_res['vneg']:.4f}(ens={base_res['vneg_ens']:.4f}) | comp={base_res['comp']:.4f}"
    )

    tr_cache = V11FeatCache(max_size=55000)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    warm = max(40, int(0.08 * args.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st: (st + 1) / warm if st < warm else 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (st - warm) / max(1, args.steps - warm)))),
    )
    ema_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
    best_sc, best_tag, best_sd = base_res["comp"], "step0", copy.deepcopy(base_sd)
    best_p = args.out / f"v11_ccbync_v2_{args.tag}_q{args.tsallis_q:.2f}_best.pt"

    def _sample_rec():
        is_neg = rng.random() < args.neg_frac
        is_ext = rng.random() < args.ext_frac
        if is_neg:
            if is_ext and neg_ext: return neg_ext[int(rng.integers(len(neg_ext)))], -1, 0.0
            p = rng.random()
            bi = 0 if (p < 0.45 and neg_tr_b[0]) else (1 if (p < 0.85 and neg_tr_b[1]) else 2)
            if not neg_tr_b[bi]: bi = next(i for i in range(3) if neg_tr_b[i])
            return neg_tr_b[bi][int(rng.integers(len(neg_tr_b[bi])))], -1, (1.0 if bi == 0 else 0.0)
        else:
            if is_ext and pos_ext: return pos_ext[int(rng.integers(len(pos_ext)))], 1, 0.0
            p = rng.random()
            bi = 0 if (p < 0.45 and pos_tr_b[0]) else (1 if (p < 0.85 and pos_tr_b[1]) else 2)
            if not pos_tr_b[bi]: bi = next(i for i in range(3) if pos_tr_b[i])
            return pos_tr_b[bi][int(rng.integers(len(pos_tr_b[bi])))], 1, (1.0 if bi == 0 else 0.0)

    def _sample_sf_decoys(k_true, fm, k_need):
        arr = fm_index[fm]
        out, seen = [], {k_true}
        for ci in arr[rng.choice(len(arr), size=min(len(arr), k_need * 5 + 6), replace=False)]:
            ck14 = str(ok14[ci])[:14]
            if ck14 in seen: continue
            f = tr_cache.get(str(osmis[ci]))
            if f is not None:
                seen.add(ck14); out.append(f)
                if len(out) >= k_need: break
        return out

    def _eval_and_save(cur_step: int, do_wise: bool = False):
        nonlocal best_sc, best_tag, best_sd
        live_sd = {k: v.detach().cpu().float().clone() for k, v in net.state_dict().items()}
        snap_ema = {k: v.detach().cpu().float().clone() for k, v in ema_sd.items()}
        cands_eval = [("ema", snap_ema), ("live", live_sd)]
        if do_wise:
            for al in (0.25, 0.45, 0.65, 0.85):
                cands_eval.append((f"wise_ema_{al:.2f}", {k: (1.0 - al) * base_sd[k] + al * snap_ema[k] for k in base_sd}))
                cands_eval.append((f"wise_live_{al:.2f}", {k: (1.0 - al) * base_sd[k] + al * live_sd[k] for k in base_sd}))
        for tag, sd_u in cands_eval:
            net.load_state_dict(sd_u, strict=True)
            r = eval_v11_panels(net, ea["panel"], ood_d["panel"], vneg["panel"], vneg, ea, eval_cache, dummy_feat, dev)
            log(
                f"  [{tag:14s} s{cur_step:4d}] expA={r['expA']:.4f}({r['expA']-base_res['expA']:+.4f},ens={r['expA_ens']:.4f}) "
                f"NEG0={r['neg0']:.4f}({r['neg0']-base_res['neg0']:+.4f}) "
                f"vNEG={r['vneg']:.4f}({r['vneg']-base_res['vneg']:+.4f},ens={r['vneg_ens']:.4f}) | comp={r['comp']:.4f}"
            )
            if r["comp"] > best_sc:
                best_sc, best_tag, best_sd = r["comp"], f"s{cur_step}_{tag}", sd_u
                save_sd = {k: (v.half() if v.dtype == torch.float32 else v) for k, v in best_sd.items()}
                torch.save({"cfg": ck["cfg"], "state_dict": save_sd, "source": f"v11_ccbync_v2_{args.tag}_{best_tag}", "val": r}, best_p)
        net.load_state_dict(live_sd, strict=True)
        net.train()

    # Group records by (k14, pol) so V11 trains on genuine multi-spectrum bags (1..4 spectra/mol, matching test time!)
    from collections import defaultdict as _dd
    by_kp = _dd(list)
    for r in pos_tr_raw:
        if r[0] not in excl_ks: by_kp[(r[0], 1)].append(r)
    for r in pos_ext_raw:
        if r[0] not in excl_ks: by_kp[(r[0], 1)].append(r)
    for r in neg_all_raw:
        if r[0] not in excl_ks: by_kp[(r[0], -1)].append(r)

    def _ad_shift(ad_s: str, pol_i: int) -> float:
        return 1.007276 if ad_s == "[M+H]+" else (-1.007276 if ad_s == "[M-H]-" else (22.989218 if ad_s == "[M+Na]+" else (18.033823 if ad_s == "[M+NH4]+" else (44.998201 if ("CHO2" in ad_s or "CH2O2" in ad_s) else (34.969402 if "Cl" in ad_s else float(pol_i) * 1.007276)))))

    net.train()
    opt.zero_grad(set_to_none=True)
    t_tr = time.time()
    iso_acc = glob_acc = 0.0; n_acc = 0
    K = args.k_group
    for step in range(1, args.steps + 1):
        for _ in range(args.grad_accum):
            pks, feats_flat, cval = [], [], []
            tries = 0
            while len(pks) < args.batch_slates and tries < args.batch_slates * 10:
                tries += 1
                rec, pol_i, is_tims_f = _sample_rec()
                k14, smi0, fm0, nm0, ad_s, _, ce_v, obs_mz, obs_it, _ = rec
                f0 = tr_cache.get(smi0)
                if f0 is None: continue
                # Build 1..4 spectrum bag (50% multi-spec when available, matching test-time V11!)
                bag = [rec]
                sibs = by_kp.get((k14, pol_i), [])
                if len(sibs) > 1 and rng.random() < 0.65:
                    n_extra = min(3, len(sibs) - 1, int(rng.integers(1, 4)))
                    picks = rng.choice(len(sibs), size=min(len(sibs), n_extra + 1), replace=False)
                    for pi_s in picks:
                        if len(bag) >= 4: break
                        bag.append(sibs[int(pi_s)])
                sps_in = []
                for br in bag:
                    b_ad = br[4]; b_ce = float(br[6]); b_pr = float(br[3]) + _ad_shift(b_ad, pol_i)
                    b_tims = 1.0 if int(br[9]) == 0 else 0.0
                    sps_in.append((np.asarray(br[7], float), np.asarray(br[8], float), b_pr, v6k.adduct_to_index(b_ad), pol_i, b_ce, 1.0, b_tims))
                pk = v11k.pack_multi_spectra_peaks(sps_in, max_specs=4, peaks_per_spec=32, obs_min_rel=0.002)
                if int(pk["pk_valid"].sum()) < 2: continue
                decs = _sample_sf_decoys(k14, fm0, K - 1)
                if len(decs) < 2: continue
                row_f = [f0] + decs
                row_v = [True] * len(row_f)
                while len(row_f) < K:
                    row_f.append(dummy_feat); row_v.append(False)
                pks.append(pk); feats_flat.extend(row_f); cval.append(row_v)
            if len(pks) < 2:
                continue
            sb = pack_sbatch_list(pks, dev)
            gb = v6k.collate_graphs([f[0] for f in feats_flat], dev)
            mr, fm, fc, fd, fv = collate_v11_frags(feats_flat, dev)
            cv_t = torch.tensor(cval, dtype=torch.bool, device=dev)
            lg, zs, zmp = net.forward_slates(sb, gb, mr, fm, fc, fd, fv, K=K, edge_drop=0.05)
            loss, l_iso, l_glob = tsallis_v11_loss(lg, cv_t, zs, zmp, net.log_tau_iso, net.log_tau_glob, q=args.tsallis_q)
            loss = loss / float(args.grad_accum)
            if torch.isfinite(loss):
                loss.backward()
                iso_acc += float(l_iso.item()); glob_acc += float(l_glob.item()); n_acc += 1
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for k, v in net.state_dict().items():
                if v.dtype.is_floating_point: ema_sd[k].mul_(0.992).add_(v.detach(), alpha=0.008)
                else: ema_sd[k].copy_(v.detach())
        if dev.type == "mps" and step % 25 == 0:
            torch.mps.empty_cache()
        if step % 50 == 0 or step == args.steps:
            dn = max(1, n_acc)
            log(f"  step {step:4d}/{args.steps} | iso={iso_acc/dn:.4f} glob={glob_acc/dn:.4f} lr={sched.get_last_lr()[0]:.2e} cache={len(tr_cache.d)} | {time.time()-t_tr:.0f}s")
            iso_acc = glob_acc = 0.0; n_acc = 0
        if args.eval_every > 0 and step % args.eval_every == 0 and step < args.steps:
            _eval_and_save(step, do_wise=False)

    _eval_and_save(args.steps, do_wise=True)
    for _sn, _sd in (("ema", ema_sd), ("live", net.state_dict())):
        _fp16 = {k: (v.detach().cpu().half() if v.dtype.is_floating_point else v.detach().cpu()) for k, v in _sd.items()}
        torch.save({"cfg": ck["cfg"], "state_dict": _fp16, "source": f"v11_ccbync_v2_{args.tag}_{_sn}_s{args.steps}"}, args.out / f"v11_ccbync_v2_{args.tag}_q{args.tsallis_q:.2f}_{_sn}.pt")
    log(f"=== DONE V11-IsomerCross-CCBYNC-v2 ({args.tag}) | best={best_tag} comp={best_sc:.4f} (base={base_res['comp']:.4f}, d={best_sc-base_res['comp']:+.4f}) -> {best_p} ===")


if __name__ == "__main__":
    main()
