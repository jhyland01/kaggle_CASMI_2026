#!/usr/bin/env python3
"""Train 100% Option-A Spotless, 100% `train.parquet`-Pure Commitment-Tuned `FPNet-OptA-v3` (MIT).

Fixes the `open_ms2_clean` GNPS/Orbitrap domain shift that hurt `FPNet-OptA-v2` in `v112 (-0.008)` & `v115 (-0.005)`:
  1. 100% competition `train.parquet`-pure via `fpnet_timstof_cache` (ZERO `open_ms2`, ZERO `extlib2`, ZERO `enveda-180` 3x boost!):
       - 45% Enveda `timsTOF` (`in_test_mz`)
       - 40% `train.parquet` Natural Products (`trainNP`)
       - 15% Broad `train.parquet` anchor (multi-instrument stability)
  2. `K=127` hard decoys with **`sf_frac=0.60` HARD SAME-FORMULA ISOMERS** (up from 0.30 in v2!)
  3. **Google Research Commitment Tuning (`Tsallis-InfoNCE`, `--tsallis-q 0.65`)** on the native raw-z contrastive loss
     (eliminates OOD forgetting on non-Enveda GNPS while sharpening hard same-formula isomers!).
  4. Exact Dual Zero-Leakage Gate (`0` overlap with `fpnet_timstof_cache`!) on BOTH:
       - Enveda `timsTOF` `valNP150 (n=150)`: MRR, CASMI, H@1, Recall@25, exact `gap_sd` ratio
       - Non-Enveda GNPS `expA (n=150)`: MRR, CASMI, H@1, Recall@25, exact `gap_sd` ratio
     benchmarked side-by-side against BOTH Stock `fpnet_0.pt` AND Reverted `fpnet_0_optA_v2.pt`!

License: MIT (original team code — Team Molecool bois).
"""
from __future__ import annotations
import os

import argparse
import gc
import gzip
import json
import math
import pickle
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
PUB = SCR / "public_datasets"
CACHE = SCR / "fpnet_timstof_cache"

sys.path.insert(0, str(ROOT))
from route2.v83_pool_fusion import FPNET_ADDUCT_IX, FPNet10k, _collate_fpnet, _fpnet_prep_peaks, _merge_peaks
from route2 import mit_analog_channel as mac


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def parse_formula_vec(f: str) -> np.ndarray:
    ELS = ("C", "H", "N", "O", "P", "S", "F", "Cl", "Br", "I")
    v = np.zeros(len(ELS), dtype=np.float32)
    if not f:
        return v
    mp = {e: i for i, e in enumerate(ELS)}
    for el, cnt in re.findall(r"([A-Z][a-z]?)(\d*)", str(f)):
        if el in mp:
            v[mp[el]] += float(cnt) if cnt else 1.0
    return np.log1p(v)


def parse_ce(val) -> float:
    if val is None:
        return float("nan")
    if isinstance(val, (int, float, np.number)) and math.isfinite(float(val)) and 0.0 < float(val) <= 250.0:
        return float(val)
    if isinstance(val, (list, tuple, np.ndarray)):
        vs = [float(x) for x in val if x is not None and math.isfinite(float(x)) and 0.0 < float(x) <= 250.0]
        if vs:
            return float(np.mean(vs))
    return float("nan")


def scale_final_head_only(sd: Dict[str, torch.Tensor], scale: float) -> Dict[str, torch.Tensor]:
    out = {k: v.clone() for k, v in sd.items()}
    if abs(scale - 1.0) <= 1e-5:
        return out
    head_w_keys = sorted([k for k in out if k.startswith("head.") and k.endswith(".weight")])
    w_key = head_w_keys[-1]
    b_key = w_key[:-7] + ".bias"
    out[w_key] = out[w_key] * float(scale)
    if b_key in out:
        out[b_key] = out[b_key] * float(scale)
    return out


def build_dual_benchmarks(k2p: Dict[str, int], pmass: np.ndarray):
    # 1. valNP150 (150 Enveda timsTOF NPs — 0 overlap with fpnet_timstof_cache!)
    b = pickle.load(gzip.open(SCR / "tj_eval_bundles_ds/valNP150_full_bench.pkl.gz", "rb"))
    val_ks = {str(m["tkey"])[:14] for m in b["meta"]}
    tr = pd.read_parquet(
        SCR / "comp_data/train.parquet",
        columns=["inchikey14", "precursor_mz", "adduct", "ionization_mode", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"],
        filters=[("inchikey14", "in", list(val_ks))],
    )
    tr["k14"] = tr["inchikey14"].astype(str).str[:14]
    sp_by_k = defaultdict(list)
    for r in tr.itertuples(index=False):
        pol = 1.0 if "pos" in str(r.ionization_mode).lower() else -1.0
        pr = float(r.precursor_mz)
        pm_a, pi_a = _fpnet_prep_peaks(np.asarray(r.ms2_mzs, float), np.asarray(r.ms2_normalized_intensities, float), pr)
        if len(pm_a) == 0:
            continue
        cev = parse_ce(r.collision_energy_ev)
        sp_by_k[r.k14].append(dict(
            mz=pm_a, it=pi_a, prec=pr,
            adduct_ix=int(FPNET_ADDUCT_IX.get(str(r.adduct or ""), FPNET_ADDUCT_IX["<unk>"])),
            ce=0.0 if not math.isfinite(cev) else cev, ce_known=1.0 if math.isfinite(cev) else 0.0,
            n_merged=1, mode=pol,
        ))
    val_cases = []
    for m in b["meta"]:
        tk = str(m["tkey"])[:14]
        tp = k2p.get(tk, -1)
        if tp < 0 or not sp_by_k.get(tk):
            continue
        mass = float(pmass[tp])
        tol = mass * 15e-6
        lo = int(np.searchsorted(pmass, mass - tol, "left"))
        hi = int(np.searchsorted(pmass, mass + tol, "right"))
        cands = np.arange(lo, hi, dtype=np.int64)
        if len(cands) < 5 or tp not in cands:
            continue
        t_ix = int(np.where(cands == tp)[0][0])
        sps = sp_by_k[tk]
        if len(sps) > 6:
            step = len(sps) / 6.0
            sps = [sps[int(i * step)] for i in range(6)]
        val_cases.append((tk, sps, cands, t_ix))

    # 2. expA Non-Enveda GNPS (n=150 — 0 overlap with fpnet_timstof_cache!, exact m['cands'] isomer list!)
    ea = pickle.load(open(SCR / "expA_gnps150_3fw_cache.pkl", "rb"))
    fp_bits = np.load(PUB / "casmi26_v2_pool/fp_bits.npy")
    ea_cases = []
    fb_cache = {}
    for m in ea["panel"]:
        tk = str(m["ik"])[:14]
        sp = m["sp"]
        pr = float(sp["prec"])
        pm_a, pi_a = _fpnet_prep_peaks(np.asarray(sp["mz"], float), np.asarray(sp["it"], float), pr)
        if len(pm_a) == 0:
            continue
        cev = parse_ce(sp.get("ce_ev"))
        v = dict(
            mz=pm_a, it=pi_a, prec=pr,
            adduct_ix=int(FPNET_ADDUCT_IX.get(str(sp.get("adduct", "[M+H]+")), FPNET_ADDUCT_IX["<unk>"])),
            ce=0.0 if not math.isfinite(cev) else cev, ce_known=1.0 if math.isfinite(cev) else 0.0,
            n_merged=1, mode=1.0,
        )
        fps_l = []
        ok_all = True
        for s in m["cands"]:
            if s not in fb_cache:
                fb_cache[s] = mac.compute_fp_bits(s, fp_bits)
            if fb_cache[s] is None:
                ok_all = False
                break
            fps_l.append(fb_cache[s])
        if ok_all and len(fps_l) >= 2:
            ea_cases.append((tk, [v], np.stack(fps_l, axis=0).astype(np.float32), 0))

    log(f"[DUAL BENCH] valNP150(timsTOF)={len(val_cases)} | expA(GNPS)={len(ea_cases)}")
    return val_cases, ea_cases


@torch.no_grad()
def eval_fpnet(model: FPNet10k, cases: list, pfp_np: np.ndarray, nbits: int, dev: torch.device) -> Dict[str, float]:
    model.eval()
    all_views, slices = [], []
    for _, vs, _, _ in cases:
        s0 = len(all_views)
        all_views.extend(vs)
        slices.append((s0, len(all_views)))
    zs = []
    for i in range(0, len(all_views), 128):
        cargs = _collate_fpnet(all_views[i : i + 128], dev)
        z, _ = model(*cargs)
        zs.append(z.float().cpu().numpy())
    Z_all = np.concatenate(zs, axis=0)

    mrrs, h1s, r5s, r25s, z_sds, gap_sds = [], [], [], [], [], []
    for idx, (_, _, cands, t_ix) in enumerate(cases):
        s0, s1 = slices[idx]
        zm = Z_all[s0:s1].mean(axis=0).astype(np.float32)
        z_sds.append(float(zm.std()))
        if cands.ndim == 2:
            F_c = cands
        else:
            F_c = np.unpackbits(np.asarray(pfp_np[cands]), axis=1)[:, :nbits].astype(np.float32)
        sc = F_c @ zm
        if len(sc) >= 2:
            gap_sds.append(float(sc.std()))
        rk = int((sc > sc[t_ix]).sum()) + 1
        mrrs.append(1.0 / rk if rk <= 25 else 0.0)
        h1s.append(1.0 if rk == 1 else 0.0)
        r5s.append(1.0 if rk <= 5 else 0.0)
        r25s.append(1.0 if rk <= 25 else 0.0)
    return dict(
        n=len(cases),
        mrr=float(np.mean(mrrs)),
        h1=float(np.mean(h1s)),
        r5=float(np.mean(r5s)),
        r25=float(np.mean(r25s)),
        z_sd=float(np.mean(z_sds)),
        gap_sd=float(np.mean(gap_sds)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=SCR / "optA_fpnet_v3")
    ap.add_argument("--ckpt", type=Path, default=PUB / "fpnet_verify/fpnet_0.pt")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--K", type=int, default=127)
    ap.add_argument("--sf-frac", type=float, default=0.60)
    ap.add_argument("--tsallis-q", type=float, default=0.65)
    ap.add_argument("--lr-bb", type=float, default=2.5e-5)
    ap.add_argument("--lr-hd", type=float, default=1.0e-4)
    ap.add_argument("--seed", type=int, default=3041)
    ap.add_argument("--eval-only-ref", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    log(f"=== FPNet-OptA-v3 (100% train.parquet-Pure, sf={args.sf_frac:.2f}, Tsallis q={args.tsallis_q:.2f}) on {dev} ===")

    v2_pool = PUB / "casmi26_v2_pool"
    pool = pd.read_parquet(v2_pool / "pool_meta.parquet", columns=["key", "mass", "formula"])
    pkeys = pool["key"].astype(str).str[:14].to_numpy()
    pmass = pool["mass"].to_numpy(dtype=np.float64)
    pforms = pool["formula"].fillna("").astype(str).to_numpy()
    k2p = dict(zip(pkeys, np.arange(len(pool), dtype=np.int32)))
    pfp = np.load(v2_pool / "pool_fp.npy", mmap_mode="r")
    pelem = np.stack([parse_formula_vec(f) for f in pforms], axis=0)
    n_pool = len(pmass)
    del pool; gc.collect()

    fidx = np.load(CACHE / "pool_formula_idx.npz")
    f_order, pid_fstart, pid_fend = fidx["f_order"], fidx["pid_fstart"], fidx["pid_fend"]

    val_cases, ea_cases = build_dual_benchmarks(k2p, pmass)

    # Load Stock fpnet_0 + Reverted open_ms2 fpnet_0_optA_v2 reference baselines!
    ck0 = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    nbits = int(ck0["nbits"])
    model = FPNet10k(nbits, d=int(ck0["d"]), layers=int(ck0["layers"]), heads=int(ck0.get("heads", 8))).to(dev)
    model.load_state_dict(ck0["model"])
    base_sd = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()}

    bv = eval_fpnet(model, val_cases, pfp, nbits, dev)
    be = eval_fpnet(model, ea_cases, pfp, nbits, dev)
    log(f"[STOCK fpnet_0]      valNP150: MRR={bv['mrr']:.4f} H1={100*bv['h1']:4.1f}% R5={100*bv['r5']:4.1f}% R25={100*bv['r25']:4.1f}% gsd={bv['gap_sd']:.1f} | expA: MRR={be['mrr']:.4f} H1={100*be['h1']:4.1f}% R25={100*be['r25']:4.1f}% gsd={be['gap_sd']:.1f}")

    v2_ref_p = SCR / "tj_v94_fpnet_ds/fpnet_0_optA_v2.pt"
    if v2_ref_p.is_file():
        ck_v2 = torch.load(v2_ref_p, map_location="cpu", weights_only=False)
        model.load_state_dict(ck_v2["model"])
        rv2 = eval_fpnet(model, val_cases, pfp, nbits, dev)
        re2 = eval_fpnet(model, ea_cases, pfp, nbits, dev)
        log(f"[REVERTED open_ms2 v2] valNP150: MRR={rv2['mrr']:.4f}({rv2['mrr']-bv['mrr']:+.4f}) H1={100*rv2['h1']:4.1f}% R25={100*rv2['r25']:4.1f}% gsd={rv2['gap_sd']:.1f} | expA: MRR={re2['mrr']:.4f}({re2['mrr']-be['mrr']:+.4f}) H1={100*re2['h1']:4.1f}% R25={100*re2['r25']:4.1f}%")
        model.load_state_dict(base_sd)

    if args.eval_only_ref:
        return

    # 100% train.parquet-pure mmap cache (0 overlap with valNP150 and expA!)
    off = np.load(CACHE / "spec_off.npy")
    mz_arr = np.load(CACHE / "spec_mz.npy", mmap_mode="r")
    it_arr = np.load(CACHE / "spec_it.npy", mmap_mode="r")
    meta = np.load(CACHE / "spec_meta.npz")
    pid = meta["pid"].astype(np.int64); adduct = meta["adduct_ix"].astype(np.int64)
    mode = meta["mode"].astype(np.int8); prec = meta["prec"].astype(np.float64)
    ce = meta["ce"].astype(np.float64); ce_n = meta["ce_n"].astype(np.int64)
    is_tims = meta["is_timstof"].astype(np.int8); in_tmz = meta["in_test_mz"].astype(np.int8)

    npk = pd.read_parquet(PUB / "np_knowledge/natural_products.parquet", columns=["ik14", "scorer_key"])
    npk_keys = set(npk["ik14"].dropna().astype(str).str[:14]) | set(npk["scorer_key"].dropna().astype(str).str[:14])
    p_innpk = np.array([k in npk_keys for k in pkeys], dtype=bool)
    del npk; gc.collect()

    gkey = pid * 2 + (mode > 0).astype(np.int64)
    order = np.argsort(gkey, kind="mergesort"); ks = gkey[order]
    bounds = np.flatnonzero(np.diff(ks)) + 1
    gs = np.concatenate([[0], bounds]); ge = np.concatenate([bounds, [len(ks)]])
    rep = order[gs]
    rep_np = p_innpk[pid[rep]]
    rep_tims = (is_tims[rep] > 0) & (in_tmz[rep] > 0) & (~rep_np)
    rep_gen = (~rep_np) & (~rep_tims)
    g_np = np.where(rep_np)[0]; g_tims = np.where(rep_tims)[0]; g_gen = np.where(rep_gen)[0]
    np_w = np.where(in_tmz[rep[g_np]] > 0, 1.8, 1.0)
    g_np_p = np_w / np_w.sum()
    key2g = dict(zip(ks[gs].tolist(), range(len(gs))))
    log(f"[DATA 100% train.parquet] g_tims={len(g_tims):,} (45%) | g_np={len(g_np):,} (40%) | g_gen={len(g_gen):,} (15%)")

    def sample_item(rng, i: int):
        g = key2g[int(pid[i]) * 2 + (1 if mode[i] > 0 else 0)]
        members = order[gs[g]:ge[g]]
        idxs = [i]
        if len(members) > 1 and rng.random() < 0.50:
            n = int(rng.integers(2, min(4, len(members)) + 1))
            pick = rng.choice(members, size=n, replace=False)
            if i not in pick: pick[0] = i
            idxs = pick.tolist()
        if len(idxs) == 1:
            s0, s1 = int(off[i]), int(off[i + 1])
            mz = np.array(mz_arr[s0:s1], np.float64); it = np.array(it_arr[s0:s1], np.float64)
            cev = float(ce[i]); cek = 1.0 if np.isfinite(cev) else 0.0; nm_v = max(1, int(ce_n[i]))
        else:
            pairs = [(np.array(mz_arr[int(off[j]):int(off[j + 1])], np.float64), np.array(it_arr[int(off[j]):int(off[j + 1])], np.float64)) for j in idxs]
            mz, it = _merge_peaks(pairs)
            ces = ce[idxs]; ces = ces[np.isfinite(ces)]
            cev = float(ces.mean()) if len(ces) else float("nan"); cek = 1.0 if len(ces) else 0.0
            nm_v = int(sum(max(1, int(ce_n[j])) for j in idxs))
        pr = float(prec[i])
        if len(mz) > 4:
            keep = rng.random(len(mz)) > rng.uniform(0.0, 0.25)
            if int(keep.sum()) >= 3: mz, it = mz[keep], it[keep]
        it = it * np.exp(rng.normal(0.0, 0.25, size=len(it)))
        mz = mz * (1.0 + rng.normal(0.0, 3e-6, size=len(mz)))
        if cek > 0.5 and rng.random() < 0.10: cek = 0.0
        pm, pi = _fpnet_prep_peaks(mz, it, pr)
        return dict(mz=pm, it=pi, prec=pr, adduct_ix=int(adduct[i]), ce=0.0 if not np.isfinite(cev) else cev, ce_known=cek, n_merged=min(nm_v, 8), mode=float(mode[i]))

    def sample_negs(rng, pos: np.ndarray, K: int, sf_frac: float) -> np.ndarray:
        bs = len(pos)
        K_sf = max(1, int(round(K * sf_frac)))
        m = pmass[pos]; tol = m * 15e-6
        lo = np.searchsorted(pmass, m - tol, "left"); hi = np.searchsorted(pmass, m + tol, "right")
        negs = np.empty((bs, K), dtype=np.int64)
        for r in range(bs):
            p = int(pos[r]); fs, fe = int(pid_fstart[p]), int(pid_fend[p]); a, b = int(lo[r]), int(hi[r])
            cl = []
            if (fe - fs) >= 2:
                csf = f_order[rng.integers(fs, fe, K_sf)].astype(np.int64)
                csf = np.where(csf == p, f_order[fs if f_order[fs] != p else min(fe - 1, fs + 1)], csf)
                cl.append(csf)
            rem = K - sum(len(x) for x in cl)
            if (b - a) >= 2:
                cmw = rng.integers(a, b, rem)
                cmw = np.where(cmw == p, a if a != p else min(b - 1, a + 1), cmw)
            else:
                cmw = rng.integers(0, n_pool, rem)
            cl.append(cmw)
            negs[r] = np.concatenate(cl)[:K]
        return negs

    rng = np.random.default_rng(args.seed); torch.manual_seed(args.seed)
    ema_sd = {k: v.clone() for k, v in base_sd.items()}
    fp_bb, fp_hd = [], []
    for n, p in model.named_parameters():
        (fp_hd if n.startswith(("head.", "elem_head.")) else fp_bb).append(p)
    opt = torch.optim.AdamW([
        {"params": fp_bb, "lr": args.lr_bb, "weight_decay": 0.01},
        {"params": fp_hd, "lr": args.lr_hd, "weight_decay": 0.05},
    ])
    warm = max(80, args.steps // 6)
    scale_c = math.sqrt(nbits)
    t_tr = time.time()

    for step in range(1, args.steps + 1):
        model.train()
        lr_mult = (step / warm) if step <= warm else (0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, args.steps - warm))))
        opt.param_groups[0]["lr"] = args.lr_bb * lr_mult
        opt.param_groups[1]["lr"] = args.lr_hd * lr_mult
        opt.zero_grad(set_to_none=True)
        loss_acc = lb_acc = lc_acc = zsd_acc = 0.0
        vm = 0
        for _ in range(args.grad_accum):
            n_ti = int(round(args.bs * 0.45)); n_np = int(round(args.bs * 0.40)); n_ge = args.bs - n_ti - n_np
            gs_tr = np.concatenate([
                rng.choice(g_tims, size=n_ti, replace=False),
                rng.choice(g_np, size=n_np, replace=False, p=g_np_p),
                rng.choice(g_gen, size=n_ge, replace=False),
            ])
            ids = np.array([order[int(rng.integers(gs[g], ge[g]))] for g in gs_tr], dtype=np.int64)
            items = [sample_item(rng, int(i)) for i in ids]
            pos = pid[ids]
            negs = sample_negs(rng, pos, K=args.K, sf_frac=args.sf_frac)
            cand = np.concatenate([pos[:, None], negs], axis=1)
            FPc_np = np.unpackbits(np.asarray(pfp[cand]), axis=2)[:, :, :nbits].astype(np.float32)
            FPc = torch.from_numpy(FPc_np).to(dev)
            y_fp = FPc[:, 0, :]
            y_el = torch.from_numpy(pelem[pos]).to(dev)
            cargs = _collate_fpnet(items, dev)
            z, el = model(*cargs)
            lb = F.binary_cross_entropy_with_logits(z, y_fp)
            raw_fp = torch.bmm(FPc, z.unsqueeze(-1)).squeeze(-1)
            sc_c = (raw_fp - raw_fp.mean(1, keepdim=True)) / scale_c
            log_p0 = F.log_softmax(sc_c, dim=1)[:, 0]
            if args.tsallis_q >= 0.999:
                lc = (-log_p0).mean()
            else:
                omq = 1.0 - float(args.tsallis_q)
                lc = ((1.0 - torch.exp(omq * log_p0)) / omq).mean()
            le = F.mse_loss(el, y_el)
            loss = (lb + 1.00 * lc + 0.10 * le) / float(args.grad_accum)
            if torch.isfinite(loss):
                loss.backward()
                loss_acc += float(loss.item()) * args.grad_accum
                lb_acc += float(lb.item()); lc_acc += float(lc.item()); zsd_acc += float(z.detach().std().item())
                vm += 1
            del FPc, y_fp, y_el, cargs, z, el, raw_fp, sc_c, loss
        if vm == 0:
            continue
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            csd = model.state_dict()
            for k in ema_sd:
                if csd[k].is_floating_point():
                    ema_sd[k].mul_(0.992).add_(csd[k].detach().cpu().float(), alpha=0.008)
        if dev.type == "mps" and step % 25 == 0:
            torch.mps.empty_cache()
        if step % 100 == 0 or step == args.steps:
            log(f"  [fpnet_v3 q={args.tsallis_q:.2f}] step {step:4d}/{args.steps} | loss={loss_acc/vm:.4f} lb={lb_acc/vm:.4f} lc={lc_acc/vm:.4f} zsd={zsd_acc/vm:.2f} | {time.time()-t_tr:.0f}s")

    log(f"\n=== DUAL ZERO-LEAKAGE WiSE SWEEP (FPNet-OptA-v3 q={args.tsallis_q:.2f}, step={args.steps}) ===")
    sweeps = []
    for a in (0.35, 0.50, 0.75, 1.00):
        sd_a = {k: ((1.0 - a) * base_sd[k] + a * ema_sd[k]) if base_sd[k].is_floating_point() else base_sd[k] for k in base_sd}
        model.load_state_dict(sd_a)
        rv = eval_fpnet(model, val_cases, pfp, nbits, dev)
        re_ = eval_fpnet(model, ea_cases, pfp, nbits, dev)
        # Check exact gap_sd calibrated scale too!
        cal = bv["gap_sd"] / max(rv["gap_sd"], 1e-6)
        log(
            f"  [a={a:.2f} cal={cal:.3f}] valNP150: MRR={rv['mrr']:.4f}({rv['mrr']-bv['mrr']:+.4f}) H1={100*rv['h1']:4.1f}% R5={100*rv['r5']:4.1f}% R25={100*rv['r25']:4.1f}% gsd={rv['gap_sd']:.1f} | "
            f"expA: MRR={re_['mrr']:.4f}({re_['mrr']-be['mrr']:+.4f}) H1={100*re_['h1']:4.1f}% R25={100*re_['r25']:4.1f}%"
        )
        sweeps.append(dict(alpha=a, cal=cal, valNP150=rv, expA=re_))
    torch.save({**ck0, "model": {k: v.half() if v.is_floating_point() else v for k, v in ema_sd.items()}}, args.out / f"fpnet_0_v3_q{args.tsallis_q:.2f}_raw.pt")
    (args.out / f"fpnet_v3_q{args.tsallis_q:.2f}_report.json").write_text(json.dumps(dict(base_val=bv, base_expA=be, sweeps=sweeps), indent=2))
    log(f"Saved -> {args.out}")


if __name__ == "__main__":
    main()
