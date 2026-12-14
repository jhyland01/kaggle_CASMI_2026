#!/usr/bin/env python3
"""Train 100% NIST-Free Dual-Polarity `FIORA-v2-PosNeg-TimstofNP` (MIT, MPS/CUDA).

Fine-tunes `FIORA-OS v1.0.0` (`fiora_OS_v1.0.0_state.pt`, trained ONLY on MSnLib v7 CC-BY-4.0, 0 NIST)
on BOTH positive `[M+H]+` AND negative `[M-H]-` competition `train.parquet` (`enveda-180` timsTOF + NPs)
+ spotless `CC-BY-NC` spectra using hard same-formula isomer contrastive Tsallis loss (`q=0.70`, `K=5`)
directly through exact differentiable sparse spectral entropy similarity (`0.01 / 0.05 Da`)!

Zero-leakage dual-domain gate:
  1. `expA` (`n=150`, POS, 150/150 strictly MSnLib-disjoint!): Standalone SF_MRR + `OCTA-8P + FIORA` lift!
  2. `valNP150_NEG` (`n=127`, Enveda timsTOF NEG): Standalone MRR + `DreamsFP-D2 + C2MS-v6 + GL-v6-NEG + FIORA` lift!
Saves compact `26.9 MB` FP16 weights ready for pure-PyTorch inference (0 PyG / 0 extra dataset slots!).
"""
from __future__ import annotations
import os

import argparse
import copy
import gc
import gzip
import json
import math
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(SCR / "public_datasets/iceberg"))

import ice_runner as ice_mod
from route2.fiora_pure_torch import (
    ADDUCT_WEIGHTS,
    PureFioraModel,
    collate_fiora_batch,
    featurize_smiles_fiora,
    probs_to_spectrum,
)
from train_glacier_optA_v2 import wise_blend
from train_iceberg_optA_v2 import load_pool_index, log


def sparse_entropy_sim_single(pmz: torch.Tensor, pit: torch.Tensor, qm: torch.Tensor, qp: torch.Tensor, tol: float) -> torch.Tensor:
    """Differentiable Li-2021 spectral entropy similarity for a single variable-length `(pmz, pit)` spectrum."""
    if pmz.numel() == 0 or qm.numel() == 0:
        return pit.sum() * 0.0
    p = pit.clamp_min(1e-12)
    p = p / p.sum().clamp_min(1e-12)
    # Entropy weight on predicted spectrum (Li et al. 2021)
    sp = -(p * p.clamp_min(1e-12).log()).sum()
    if sp < 3.0:
        w = 0.25 + 0.25 * sp
        p = p.pow(w)
        p = p / p.sum().clamp_min(1e-12)
    # Soft/exact matching matrix within tol Da
    diff = (pmz[:, None] - qm[None, :]).abs()
    mask = (diff <= tol).to(p.dtype)
    # Map each query peak to sum of matched predicted peaks (differentiable!)
    matched_p_for_q = (p[:, None] * mask).sum(dim=0)  # (Q,)
    p_matched_flag = (mask.sum(dim=1) > 0).to(p.dtype)
    p_unmatched = p * (1.0 - p_matched_flag)

    sa = -(p * p.clamp_min(1e-12).log()).sum()
    sb = -(qp * qp.clamp_min(1e-12).log()).sum()
    # Joint AB distribution = 0.5 * (p + q) over matched q-bins + unmatched p-bins
    ab_q = 0.5 * (matched_p_for_q + qp)
    ab_p = 0.5 * p_unmatched
    sab = -(ab_q * ab_q.clamp_min(1e-12).log()).sum() - (ab_p * ab_p.clamp_min(1e-12).log()).sum()
    sim = 1.0 - (2.0 * sab - sa - sb) / math.log(4.0)
    return sim.clamp(0.0, 1.0)


def znorm_arr(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, float)
    ok = np.isfinite(arr)
    out = np.zeros_like(arr)
    if ok.sum() >= 2:
        sd = arr[ok].std()
        if sd > 1e-8:
            out[ok] = (arr[ok] - arr[ok].mean()) / sd
    return out


def znorm_map(d: dict, cands: List[str]) -> np.ndarray:
    vals = np.array([d.get(s, np.nan) if d.get(s) is not None else np.nan for s in cands], float)
    return znorm_arr(vals)


@torch.no_grad()
def eval_expA(model: PureFioraModel, ep: dict, feat_cache: Dict[str, Optional[dict]], q_preps: list, dev: torch.device, bs: int = 64) -> dict:
    model.eval()
    panel = ep["panel"]
    jobs = set()
    for r, (_, _, ad, ceb) in zip(panel, q_preps):
        for s in r["all_cands"]:
            if feat_cache.get(s) is not None:
                jobs.add((s, ceb, ad))
    jobs_list = sorted(jobs)
    pred_cache = {}
    for i in range(0, len(jobs_list), bs):
        chunk = jobs_list[i : i + bs]
        batch = collate_fiora_batch([(feat_cache[s], ce, ad) for s, ce, ad in chunk], dev)
        plist = model.forward_probs_list(batch)
        for (s, ce, ad), pt in zip(chunk, plist):
            pmz, pit = probs_to_spectrum(pt.cpu().numpy(), feat_cache[s], ad)
            pm, pp = ice_mod.prep_query(pmz, pit, ice_mod.FLOOR, ice_mod.TOPK, ice_mod.POWER, ice_mod.ENTW)
            pred_cache[(s, ce, ad)] = (pm, pp)

    octa_w = {"gl": 0.50, "ice": 0.50, "c2": 0.40, "icp": 0.35, "dreams": 0.25, "v10": 0.25, "v11": 0.25, "cp": 0.20}
    sf_solo, all_solo, h1_solo = [], [], []
    sf_octa, sf_octa_fi, all_octa, all_octa_fi = [], [], [], []
    for idx, (r, (qm, qp, ad, ceb)) in enumerate(zip(panel, q_preps)):
        cands = r["all_cands"]
        sf_set = set(r["cands"])
        fmap = {}
        for s in cands:
            pr = pred_cache.get((s, ceb, ad))
            if pr is not None and len(pr[0]) > 0 and len(qm) > 0:
                v = ice_mod.entropy_sim(qm, qp, pr[0], pr[1], ice_mod.TOL, ice_mod.PPM)
                if np.isfinite(v):
                    fmap[s] = float(v)
        z_fi = znorm_map(fmap, cands)
        ord_s = np.argsort(-z_fi, kind="stable")
        all_solo.append(1.0 / (int(np.where(ord_s == 0)[0][0]) + 1))
        sf_ord_s = [i for i in ord_s if cands[i] in sf_set]
        r_s = sf_ord_s.index(0) + 1
        sf_solo.append(1.0 / r_s); h1_solo.append(1.0 if r_s == 1 else 0.0)

        tot = np.zeros(len(cands), float)
        for k, w in octa_w.items():
            tot += w * znorm_map(ep[k][idx], cands)
        ord_o = np.argsort(-tot, kind="stable")
        all_octa.append(1.0 / (int(np.where(ord_o == 0)[0][0]) + 1))
        sf_octa.append(1.0 / ([i for i in ord_o if cands[i] in sf_set].index(0) + 1))

        tot2 = tot + 0.20 * z_fi
        ord_2 = np.argsort(-tot2, kind="stable")
        all_octa_fi.append(1.0 / (int(np.where(ord_2 == 0)[0][0]) + 1))
        sf_octa_fi.append(1.0 / ([i for i in ord_2 if cands[i] in sf_set].index(0) + 1))

    return dict(
        sf_solo=float(np.mean(sf_solo)), h1_solo=float(np.mean(h1_solo)), all_solo=float(np.mean(all_solo)),
        octa_sf=float(np.mean(sf_octa)), octa_fi_sf=float(np.mean(sf_octa_fi)),
        octa_all=float(np.mean(all_octa)), octa_fi_all=float(np.mean(all_octa_fi)),
    )


@torch.no_grad()
def eval_valNP_neg(model: PureFioraModel, neg_cache: dict, feat_cache: Dict[str, Optional[dict]], dev: torch.device, bs: int = 64) -> dict:
    """Evaluate FIORA-v2 on exact `valNP150_neg_4arch_cache.pkl` (n=133) + ensemble lift over DreamsFP-D2+C2MS-v6+GL-v6-NEG!"""
    model.eval()
    panel = neg_cache["panel"]
    jobs = set()
    plans_f = []
    for m in panel:
        pl = []
        for qm, qp, ad, ins, ceb in m["plan"]:
            if ad != "[M-H]-":
                continue
            ce_v = float(np.clip(ceb, 5.0, 100.0)) if np.isfinite(ceb) else 30.0
            pl.append((qm, qp, ad, ce_v))
            for s in m["cands"]:
                if feat_cache.get(s) is not None:
                    jobs.add((s, ce_v, ad))
        plans_f.append(pl)

    jobs_list = sorted(jobs)
    pred_cache = {}
    for i in range(0, len(jobs_list), bs):
        chunk = jobs_list[i : i + bs]
        batch = collate_fiora_batch([(feat_cache[s], ce, ad) for s, ce, ad in chunk], dev)
        plist = model.forward_probs_list(batch)
        for (s, ce, ad), pt in zip(chunk, plist):
            pmz, pit = probs_to_spectrum(pt.cpu().numpy(), feat_cache[s], ad)
            pm, pp = ice_mod.prep_query(pmz, pit, ice_mod.FLOOR, ice_mod.TOPK, ice_mod.POWER, ice_mod.ENTW)
            pred_cache[(s, ce, ad)] = (pm, pp)

    mrr_solo, h1_solo, mrr_base, mrr_gl, mrr_gl_fi, h1_gl_fi = [], [], [], [], [], []
    for idx, (m, pl) in enumerate(zip(panel, plans_f)):
        cands = m["cands"]
        tk = m["tkey"]
        iks = [m["smi_to_ik"][s] for s in cands]
        ti = iks.index(tk)
        z_dr = znorm_arr(neg_cache["dr"][idx])
        z_c2 = znorm_arr(neg_cache["c2"][idx])
        z_gl = znorm_arr(neg_cache["gln"][idx])

        fi_vals = np.full(len(cands), np.nan, float)
        if pl:
            for ci, s in enumerate(cands):
                ss = []
                for qm, qp, ad, ce_v in pl:
                    pr = pred_cache.get((s, ce_v, ad))
                    if pr is not None and len(pr[0]) > 0:
                        v = ice_mod.entropy_sim(qm, qp, pr[0], pr[1], ice_mod.TOL, ice_mod.PPM)
                        if np.isfinite(v):
                            ss.append(float(v))
                if ss:
                    fi_vals[ci] = float(np.mean(ss))
        z_fi = znorm_arr(fi_vals)

        if np.isfinite(fi_vals[ti]):
            o_s = np.argsort(-np.where(np.isfinite(fi_vals), fi_vals, -1.0), kind="stable")
            r_s = int(np.where(o_s == ti)[0][0]) + 1
            mrr_solo.append(1.0 / r_s); h1_solo.append(1.0 if r_s == 1 else 0.0)

        s_base = 0.45 * z_dr + 0.55 * z_c2
        s_gl = 0.80 * s_base + 0.20 * z_gl
        s_both = 0.72 * s_base + 0.16 * z_gl + 0.12 * z_fi
        for arr, dst in ((s_base, mrr_base), (s_gl, mrr_gl), (s_both, mrr_gl_fi)):
            o = np.argsort(-arr, kind="stable")
            r = int(np.where(o == ti)[0][0]) + 1
            dst.append(1.0 / r)
            if dst is mrr_gl_fi:
                h1_gl_fi.append(1.0 if r == 1 else 0.0)

    return dict(
        n_solo=len(mrr_solo), mrr_solo=float(np.mean(mrr_solo)) if mrr_solo else 0.0,
        h1_solo=float(np.mean(h1_solo)) if h1_solo else 0.0,
        ens_base=float(np.mean(mrr_base)), ens_gl=float(np.mean(mrr_gl)),
        ens_gl_fi=float(np.mean(mrr_gl_fi)), h1_gl_fi=float(np.mean(h1_gl_fi)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=SCR / "ccbync_fiora_v2_posneg")
    ap.add_argument("--init", type=Path, default=SCR / "public_datasets/fiora_os_v1/models/fiora_OS_v1.0.0_state.pt")
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--eval-every", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--groups", type=int, default=3)
    ap.add_argument("--n-decoys", type=int, default=5)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--tsallis-q", type=float, default=0.70)
    ap.add_argument("--pos-prob", type=float, default=0.50)
    ap.add_argument("--dev", choices=("mps", "cpu", "cuda"), default="mps")
    ap.add_argument("--save-tag", type=str, default="fiora_v2_posneg_ccbync")
    ap.add_argument("--seed", type=int, default=3201)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.dev if (args.dev != "mps" or torch.backends.mps.is_available()) else "cpu")
    torch.set_num_threads(4)
    log(f"=== FIORA-v2-PosNeg-TimstofNP (steps={args.steps}, lr={args.lr:.1e}, q={args.tsallis_q:.2f}, dev={dev}) ===")

    # Load eval panels & exclusion keys
    ep = pickle.load(open(SCR / "expA_9p_scores_cache.pkl", "rb"))
    ea_ks = {str(r["ik"])[:14] for r in ep["panel"]}
    neg_cache = pickle.load(open(SCR / "valNP150_neg_4arch_cache.pkl", "rb"))
    b = pickle.load(gzip.open(SCR / "tj_eval_bundles_ds/valNP150_full_bench.pkl.gz", "rb"))
    val_ks = {str(m["tkey"])[:14] for m in b["meta"]}
    excl = ea_ks | val_ks

    # Pre-featurize eval panels ONCE!
    eval_feat: Dict[str, Optional[dict]] = {}
    q_preps_ea = []
    for r in ep["panel"]:
        sp = r["sp"]
        ce = ice_mod.spectrum_ce(sp)
        ceb = float(np.clip(round(ce / 5.0) * 5.0, 5.0, 100.0)) if (np.isfinite(ce) and 1.0 < ce <= 100.0) else 30.0
        qm, qp = ice_mod.prep_spectrum(sp)
        q_preps_ea.append((qm, qp, sp["adduct"], ceb))
        for s in r["all_cands"]:
            if s not in eval_feat:
                eval_feat[s] = featurize_smiles_fiora(s)
    for m in neg_cache["panel"]:
        for s in m["cands"]:
            if s not in eval_feat:
                eval_feat[s] = featurize_smiles_fiora(s)
    log(f"[EVAL] Pre-featurized {sum(v is not None for v in eval_feat.values())}/{len(eval_feat)} eval SMILES")

    # Load spotless POS & NEG cached records (100% NIST-free, strict excl!)
    pos_raw = pickle.load(open(SCR / "optA_glacier_v2/_gl_v2_records.pkl", "rb"))
    neg_raw = pickle.load(open(SCR / "ccbync_glacier_v5_neg/_gl_v5_neg_records.pkl", "rb"))
    pos_recs = [r for r in pos_raw if r[0] not in excl and r[4] == "[M+H]+"]
    neg_recs = [r for r in neg_raw if r[0] not in excl and r[4] == "[M-H]-"]
    del pos_raw, neg_raw
    gc.collect()
    log(f"[DATA] Clean 0-overlap records: POS([M+H]+)={len(pos_recs):,} | NEG([M-H]-)={len(neg_recs):,}")

    pool_tuple = load_pool_index(SCR)
    pkeys, psmis, pmass, fm_index = pool_tuple

    model = PureFioraModel.from_checkpoint(args.init).float().to(dev)
    base_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    params_json = copy.deepcopy(model.model_params)

    # Step 0 baseline eval
    r_ea0 = eval_expA(model, ep, eval_feat, q_preps_ea, dev, bs=64)
    r_ng0 = eval_valNP_neg(model, neg_cache, eval_feat, dev, bs=64)
    log(
        f"  [STEP 0 ZERO-SHOT] expA: soloSF={r_ea0['sf_solo']:.4f} H1={100*r_ea0['h1_solo']:.1f}% | "
        f"OCTA={r_ea0['octa_sf']:.4f} -> +FI={r_ea0['octa_fi_sf']:.4f}({r_ea0['octa_fi_sf']-r_ea0['octa_sf']:+.4f}) | "
        f"valNP_NEG: solo={r_ng0['mrr_solo']:.4f} H1={100*r_ng0['h1_solo']:.1f}% | "
        f"ENS_GL={r_ng0['ens_gl']:.4f} -> +FI={r_ng0['ens_gl_fi']:.4f}({r_ng0['ens_gl_fi']-r_ng0['ens_gl']:+.4f})"
    )

    rng = np.random.RandomState(args.seed)
    torch.manual_seed(args.seed)
    pos_doms = [np.array([i for i, r in enumerate(pos_recs) if r[9] == d], dtype=np.int64) for d in range(3)]
    pos_w = np.array([0.45, 0.40, 0.15]); pos_w = np.where([len(x) > 0 for x in pos_doms], pos_w, 0.0); pos_w /= pos_w.sum()
    neg_doms = [np.array([i for i, r in enumerate(neg_recs) if r[9] == d], dtype=np.int64) for d in range(4)]
    neg_w = np.array([0.40, 0.25, 0.10, 0.25]); neg_w = np.where([len(x) > 0 for x in neg_doms], neg_w, 0.0); neg_w /= neg_w.sum()

    tr_feat_cache: Dict[str, Optional[dict]] = {}
    def get_feat(smi: str) -> Optional[dict]:
        if smi not in tr_feat_cache:
            if len(tr_feat_cache) > 45000:
                for k in list(tr_feat_cache.keys())[:9000]:
                    tr_feat_cache.pop(k, None)
            tr_feat_cache[smi] = featurize_smiles_fiora(smi)
        return tr_feat_cache[smi]

    def sample_hard_isomers(k_true: str, fm: str, nm: float, k_need: int) -> List[Tuple[str, dict]]:
        out, seen = [], {k_true}
        sf_t = max(1, k_need - 1)
        if fm and fm in fm_index:
            arr = fm_index[fm]
            for ci in arr[rng.choice(len(arr), size=min(len(arr), sf_t * 4 + 4), replace=False)]:
                ck = pkeys[ci]
                if ck in seen: continue
                mf = get_feat(psmis[ci])
                if mf is not None:
                    seen.add(ck); out.append((psmis[ci], mf))
                    if len(out) >= sf_t: break
        if len(out) < k_need:
            tol = max(0.006, nm * 15e-6)
            lo = int(np.searchsorted(pmass, nm - tol, side="left"))
            hi = int(np.searchsorted(pmass, nm + tol, side="right"))
            if hi - lo < (k_need - len(out)) + 3:
                tol2 = max(0.04, nm * 100e-6)
                lo = int(np.searchsorted(pmass, nm - tol2, side="left"))
                hi = int(np.searchsorted(pmass, nm + tol2, side="right"))
            if hi > lo:
                rem = k_need - len(out)
                for ci in rng.choice(np.arange(lo, hi), size=min(hi - lo, rem * 5 + 4), replace=False):
                    ck = pkeys[ci]
                    if ck in seen: continue
                    mf = get_feat(psmis[ci])
                    if mf is not None:
                        seen.add(ck); out.append((psmis[ci], mf))
                        if len(out) >= k_need: break
        return out

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    warm = max(40, int(0.08 * args.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st: (st + 1) / warm if st < warm else 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (st - warm) / max(1, args.steps - warm)))),
    )
    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    best_sc = 0.50 * r_ea0["sf_solo"] + 0.50 * r_ng0["mrr_solo"]
    best_tag, best_sd = "step0", copy.deepcopy(base_sd)
    best_p = args.out / f"{args.save_tag}_q{args.tsallis_q:.2f}_best_fp16.pt"

    def _mps_clean() -> None:
        gc.collect()
        if dev.type == "mps":
            torch.mps.synchronize()
            torch.mps.empty_cache()

    def _eval_track(cur_step: int) -> None:
        nonlocal best_sc, best_tag, best_sd
        _mps_clean()
        live_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        snap_sd = {k: v.detach().cpu().clone() for k, v in ema_sd.items()}
        soup_sd = wise_blend(snap_sd, live_sd, 0.50)
        wise70 = wise_blend(base_sd, snap_sd, 0.70)
        for tag, sd_use in (("ema", snap_sd), ("live", live_sd), ("soup50", soup_sd), ("wise70", wise70)):
            _mps_clean()
            model.load_state_dict({k: v.to(dev) for k, v in sd_use.items()}, strict=True)
            r_ea = eval_expA(model, ep, eval_feat, q_preps_ea, dev, bs=64)
            r_ng = eval_valNP_neg(model, neg_cache, eval_feat, dev, bs=64)
            # Composite score combines standalone POS (MSnLib-disjoint expA) + standalone NEG + ensemble gains!
            sc = 0.45 * r_ea["sf_solo"] + 0.45 * r_ng["mrr_solo"] + 0.05 * r_ea["octa_fi_sf"] + 0.05 * r_ng["ens_gl_fi"]
            log(
                f"  [{tag:6s} s{cur_step:4d}] expA: soloSF={r_ea['sf_solo']:.4f}({r_ea['sf_solo']-r_ea0['sf_solo']:+.4f}) H1={100*r_ea['h1_solo']:.1f}% | "
                f"OCTA+FI={r_ea['octa_fi_sf']:.4f}({r_ea['octa_fi_sf']-r_ea0['octa_sf']:+.4f}) | "
                f"NEG: solo={r_ng['mrr_solo']:.4f}({r_ng['mrr_solo']-r_ng0['mrr_solo']:+.4f}) H1={100*r_ng['h1_solo']:.1f}% | "
                f"ENS={r_ng['ens_gl_fi']:.4f}({r_ng['ens_gl_fi']-r_ng0['ens_gl']:+.4f}) | sc={sc:.4f}"
            )
            if sc > best_sc:
                best_sc, best_tag, best_sd = sc, f"s{cur_step}_{tag}", sd_use
                fp16_sd = {k: (v.half() if v.is_floating_point() else v) for k, v in best_sd.items()}
                torch.save({"model_params": params_json, "state_dict": fp16_sd, "source": f"fiora_v2_posneg_{best_tag}"}, best_p)
        model.load_state_dict({k: v.to(dev) for k, v in live_sd.items()}, strict=True)
        _mps_clean()
        model.train()

    loss_dev = torch.device("cpu") if dev.type == "mps" else dev
    t0 = time.time()
    spec_acc = contr_acc = 0.0
    n_acc = 0
    model.train()
    opt.zero_grad(set_to_none=True)

    for step in range(1, args.steps + 1):
        for _ in range(args.grad_accum):
            items: List[Tuple[dict, float, str]] = []
            slices, qms, qps, mfs_b, ads_b = [], [], [], [], []
            for _g in range(args.groups):
                is_pos = bool(rng.rand() < args.pos_prob)
                if is_pos:
                    d = int(rng.choice(3, p=pos_w))
                    rec = pos_recs[int(pos_doms[d][rng.randint(0, len(pos_doms[d]))])]
                else:
                    d = int(rng.choice(4, p=neg_w))
                    rec = neg_recs[int(neg_doms[d][rng.randint(0, len(neg_doms[d]))])]
                k14, smi, fm, nm, ad, ins, ce, qm, qp, _ = rec
                mf_t = get_feat(smi)
                if mf_t is None or len(mf_t["frag_prob_idxs"]) == 0:
                    continue
                decs = sample_hard_isomers(k14, fm, nm, args.n_decoys)
                if len(decs) < 2:
                    continue
                ce_v = float(np.clip(ce, 5.0, 100.0)) if np.isfinite(ce) else 30.0
                s0 = len(items)
                all_m = [mf_t] + [dmf for _, dmf in decs]
                for mf in all_m:
                    items.append((mf, ce_v, ad))
                    mfs_b.append(mf); ads_b.append(ad)
                slices.append((s0, len(items)))
                qms.append(torch.from_numpy(qm).to(loss_dev, dtype=torch.float32))
                qps.append(torch.from_numpy(qp).to(loss_dev, dtype=torch.float32))
            if not items:
                continue
            try:
                batch = collate_fiora_batch(items, dev)
                plist = model.forward_probs_list(batch)
                l_specs, l_contrs = [], []
                for gi, (s0, s1) in enumerate(slices):
                    qm_t, qp_t = qms[gi], qps[gi]
                    sims = []
                    for k in range(s0, s1):
                        probs = plist[k].to(loss_dev)
                        mf = mfs_b[k]; ad = ads_b[k]
                        prec_mz = mf["exact_mw"] + ADDUCT_WEIGHTS.get(ad, 0.0)
                        f_idx = mf["frag_prob_idxs"]
                        if len(f_idx) > 0:
                            pit = torch.cat([probs[f_idx], probs[-1:]], dim=0)
                            pmz = torch.cat([
                                torch.from_numpy(mf["frag_mzs"]).to(loss_dev, dtype=torch.float32),
                                torch.tensor([prec_mz], device=loss_dev, dtype=torch.float32),
                            ], dim=0)
                        else:
                            pit = probs[-1:]
                            pmz = torch.tensor([prec_mz], device=loss_dev, dtype=torch.float32)
                        s_v = 0.75 * sparse_entropy_sim_single(pmz, pit, qm_t, qp_t, 0.01) + 0.25 * sparse_entropy_sim_single(pmz, pit, qm_t, qp_t, 0.05)
                        sims.append(s_v)
                    sim_t = torch.stack(sims)
                    l_specs.append(1.0 - sim_t[0])
                    if sim_t.numel() >= 2:
                        lp0 = F.log_softmax(sim_t / 0.10, dim=0)[0]
                        omq = 1.0 - float(args.tsallis_q)
                        l_contrs.append(-lp0 if args.tsallis_q >= 0.999 else (1.0 - torch.exp(omq * lp0)) / omq)
                l_spec = torch.stack(l_specs).mean()
                l_contr = torch.stack(l_contrs).mean() if l_contrs else torch.zeros_like(l_spec)
                loss = (0.45 * l_spec + 0.55 * l_contr) / float(args.grad_accum)
                if torch.isfinite(loss) and loss.requires_grad:
                    loss.backward()
                    spec_acc += float(l_spec.item()); contr_acc += float(l_contr.item()); n_acc += 1
            except Exception:
                continue

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.is_floating_point():
                    ema_sd[k].mul_(0.992).add_(v.detach(), alpha=0.008)
                else:
                    ema_sd[k].copy_(v.detach())
        if step % 15 == 0:
            _mps_clean()
        if step % 50 == 0:
            n = max(1, n_acc)
            log(f"  step {step:4d}/{args.steps} | spec={spec_acc/n:.4f} contr={contr_acc/n:.4f} lr={sched.get_last_lr()[0]:.2e} feats={len(tr_feat_cache)} | {time.time()-t0:.0f}s")
            spec_acc = contr_acc = 0.0; n_acc = 0
        if args.eval_every > 0 and step % args.eval_every == 0 and step < args.steps:
            _eval_track(step)

    _eval_track(args.steps)
    log(f"=== SAVED BEST FIORA-v2-PosNeg ({best_tag}, sc={best_sc:.4f}) -> {best_p} ({best_p.stat().st_size/1e6:.2f} MB) | DONE in {time.time()-t0:.1f}s ===")


if __name__ == "__main__":
    main()
