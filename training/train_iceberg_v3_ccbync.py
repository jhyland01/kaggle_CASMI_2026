#!/usr/bin/env python3
"""Train 100% NIST-Free CC-BY-NC `ICEBERG-v3-CCBYNC` Forward Intensity GNN (MIT).

Warm-starts directly from OUR champion `inten_optA_v2.pt` (`16 MB`) and fine-tunes on
`75% train.parquet` (`dom0 timsTOF 35% + dom1 NP 30% + dom2 gen 10%`, reusing cached `_gl_v2_records.pkl`) +
`25% spotless CC-BY-NC MassBank-Harmonized + GNPS-Full` (`dom3`: ~16,843 `[M+H]+`/`[M+Na]+` spectra,
0 NIST, 0 extlib2, 0 `is_casmi_subset`, 0 overlap with `valNP150 / expA / Fold-0`!), using `K=5` hard
same-formula regioisomers + Tsallis Commitment Tuning (`q=0.75`) + exact WiSE-FT sweep across BOTH
Enveda `timsTOF` `valNP150-ICE (n=148)` AND OOD `expA_GNPS (n=150)`!
"""
from __future__ import annotations
import os

import argparse
import copy
import gc
import math
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
PUB = SCR / "public_datasets"
EXT = SCR / "ext_ccbync_clean_cache"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

from route2.v83_pool_fusion import FPNET_ADDUCT_IX
from train_glacier_optA_v2 import sparse_entropy_sim_torch, wise_blend
from train_iceberg_optA_v2 import (
    build_val_np150_ice_panel,
    canon_ice,
    eval_iceberg_panel,
    forward_inten_with_grad,
    load_ice_runner,
    load_pool_index,
    log,
)


def build_expA_ice_panel(ice_mod):
    """Build strictly zero-leakage OOD GNPS `expA (n=150)` ICEBERG panel."""
    ep = pickle.load(open(SCR / "expA_9p_scores_cache.pkl", "rb"))
    panel, ea_ks = [], set()
    for rec in ep["panel"]:
        tk = str(rec["ik"])[:14]
        ea_ks.add(tk)
        sp = rec["sp"]
        if not ice_mod.is_covered(sp):
            continue
        mz = np.asarray(sp["mz"], float)
        it = np.asarray(sp["it"], float)
        ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
        if ok.sum() < 2:
            continue
        cands, keys, fms = [], [], []
        seen_k = set()
        for s in rec["cands"]:
            s_str = str(s)
            if not ice_mod.smiles_ok(s_str)[0]:
                continue
            m = Chem.MolFromSmiles(s_str)
            if m is None:
                continue
            k14 = Chem.MolToInchiKey(m)[:14]
            if k14 in seen_k:
                continue
            seen_k.add(k14)
            cands.append(s_str)
            keys.append(k14)
            fms.append(rdMolDescriptors.CalcMolFormula(m))
        if tk in keys and len(cands) >= 3:
            panel.append(dict(mid=tk, tkey=tk, cands=cands, keys=keys, fms=fms, spectra=[sp]))
    log(f"[expA_GNPS-ICE] Built {len(panel)} ICEBERG-covered OOD mols (excluded {len(ea_ks)} k14s)")
    return panel, ea_ks


def build_ext_ccbync_ice_records(ice_mod, exclude_ks: set):
    """Build spotless CC-BY-NC `[M+H]+` / `[M+Na]+` records matching `_gl_v2_records.pkl` tuple schema (dom=3)."""
    t0 = time.time()
    pool = pd.read_parquet(PUB / "casmi26_v2_pool/pool_meta.parquet", columns=["key", "smiles", "formula", "mass"])
    pkeys = pool["key"].astype(str).str[:14].to_numpy()
    psmis = pool["smiles"].astype(str).to_numpy()
    pform = pool["formula"].fillna("").astype(str).to_numpy()
    pmass = pool["mass"].to_numpy(float)

    e_off = np.load(EXT / "ext_off.npy")
    e_mz = np.load(EXT / "ext_mz.npy", mmap_mode="r")
    e_it = np.load(EXT / "ext_it.npy", mmap_mode="r")
    em = np.load(EXT / "ext_meta.npz")
    e_pid = em["pid"].astype(np.int64)
    e_add = em["adduct_ix"].astype(np.int64)
    e_prec = em["prec"].astype(np.float64)
    e_ce = em["ce"].astype(np.float64)
    e_src = em["src"].astype(np.int8)

    mh_ix = FPNET_ADDUCT_IX["[M+H]+"]
    mna_ix = FPNET_ADDUCT_IX["[M+Na]+"]
    canon_cache: Dict[str, Optional[str]] = {}

    def fast_canon(smi: str) -> Optional[str]:
        if smi in canon_cache:
            return canon_cache[smi]
        c = canon_ice(smi)
        if c is not None and not ice_mod.smiles_ok(c)[0]:
            c = None
        canon_cache[smi] = c
        return c

    recs = []
    cnt_k = defaultdict(int)
    for i in range(len(e_pid)):
        aix = int(e_add[i])
        if aix != mh_ix and aix != mna_ix:
            continue
        pid = int(e_pid[i])
        k = pkeys[pid]
        if k in exclude_ks or cnt_k[k] >= 4:
            continue
        sc = fast_canon(psmis[pid])
        if sc is None:
            continue
        prec = float(e_prec[i])
        if not np.isfinite(prec) or prec <= 20.0 or prec > 1490.0:
            continue
        s0, s1 = int(e_off[i]), int(e_off[i + 1])
        mz = np.array(e_mz[s0:s1], dtype=float)
        it = np.array(e_it[s0:s1], dtype=float)
        qm, qp = ice_mod.prep_spectrum(dict(mz=mz, it=it, prec=prec))
        if len(qm) < 3:
            continue
        ad = "[M+H]+" if aix == mh_ix else "[M+Na]+"
        ins = ice_mod.instr_token({"instrument": "Orbitrap" if int(e_src[i]) == 1 else "QTOF"})
        ce_raw = float(e_ce[i])
        ce = float(np.clip(ce_raw, 5.0, 120.0)) if (np.isfinite(ce_raw) and ce_raw > 0) else 30.0
        recs.append((k, sc, str(pform[pid]), float(pmass[pid]), ad, ins, ce, qm.astype(np.float32), qp.astype(np.float32), 3))
        cnt_k[k] += 1
    log(f"[EXT CC-BY-NC-ICE] Built {len(recs):,} spotless [M+H]+/[M+Na]+ records across {len(cnt_k):,} unique mols (0 overlap!) in {time.time()-t0:.1f}s")
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=SCR / "ccbync_iceberg_v3")
    ap.add_argument("--init", type=Path, default=SCR / "model_gold_v131_assets/inten_optA_v2.pt")
    ap.add_argument("--records-pkl", type=Path, default=SCR / "optA_glacier_v2/_gl_v2_records.pkl")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=3.0e-5)
    ap.add_argument("--groups", type=int, default=2)
    ap.add_argument("--n-decoys", type=int, default=5)
    ap.add_argument("--grad-accum", type=int, default=3)
    ap.add_argument("--tsallis-q", type=float, default=0.75)
    ap.add_argument("--dev", choices=("auto", "cpu", "mps", "cuda"), default="cpu")
    ap.add_argument("--skip-base-eval", action="store_true")
    ap.add_argument("--seed", type=int, default=2071)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if args.dev == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(args.dev)
    if dev.type == "cpu":
        torch.set_num_threads(8)
    if (SCR / "ice_site_mac").is_dir():
        sys.path.insert(0, str(SCR / "ice_site_mac"))
    if dev.type == "mps":
        torch.backends.mha.set_fastpath_enabled(False)

    ice_pkg = PUB / "iceberg"
    ice_mod, ice_log = load_ice_runner(ice_pkg)
    from ms_pred.iceberg import gen_model as gm_mod, inten_model as im_mod, joint_model as jm_mod

    gen_ck = torch.load(ice_pkg / "ckpt/gen.pt", map_location="cpu", weights_only=True)
    init_ck = torch.load(args.init, map_location="cpu", weights_only=True)
    gen_net = gm_mod.FragGNN(**gen_ck["hyper_parameters"])
    gen_net.load_state_dict(gen_ck["state_dict"], strict=True)
    gen_net = (gen_net.float() if dev.type == "mps" else gen_net).to(dev).eval()
    for p in gen_net.parameters():
        p.requires_grad_(False)

    inten_hp = copy.deepcopy(init_ck["hyper_parameters"])
    base_sd = {k: v.cpu().clone() for k, v in init_ck["state_dict"].items()}
    log(f"=== ICEBERG-v3-CCBYNC (init={args.init.name}, steps={args.steps}, q={args.tsallis_q:.2f}, lr={args.lr:.1e}, dev={dev}) ===")

    np_panel, val_ks = build_val_np150_ice_panel(SCR, ice_mod)
    ea_panel, ea_ks = build_expA_ice_panel(ice_mod)
    excl = val_ks | ea_ks

    tr_recs = pickle.load(open(args.records_pkl, "rb"))
    tr_clean = [r for r in tr_recs if r[0] not in excl]
    ext_clean = build_ext_ccbync_ice_records(ice_mod, excl)
    records = tr_clean + ext_clean
    del tr_recs, tr_clean, ext_clean
    gc.collect()
    pool_tuple = load_pool_index(SCR)

    inten_net = im_mod.IntenGNN(**inten_hp)
    inten_net.load_state_dict(copy.deepcopy(base_sd), strict=True)
    inten_net = (inten_net.float() if dev.type == "mps" else inten_net).to(dev)
    joint = jm_mod.JointModel(gen_net, inten_net).to(dev)

    if args.skip_base_eval:
        base_np = dict(mrr=0.7161, sf_mrr=0.7060, h1=0.5915)
        base_ea = dict(mrr=0.7828, h1=0.7067)
    else:
        base_np = eval_iceberg_panel(joint, np_panel, ice_mod, ice_log, dev, bs=32)
        base_ea = eval_iceberg_panel(joint, ea_panel, ice_mod, ice_log, dev, bs=32)
        gc.collect()
        if dev.type == "mps": torch.mps.empty_cache()
    log(
        f"  [BASE ICE-v2] valNP150: MRR={base_np['mrr']:.4f} SF={base_np['sf_mrr']:.4f} H1={100*base_np['h1']:.1f}% | "
        f"expA_GNPS: MRR={base_ea['mrr']:.4f} H1={100*base_ea['h1']:.1f}%"
    )

    inten_net.unfreeze()
    frozen_prefixes = ("adduct_embedder", "instrument_embedder", "collision_embed")
    for name, p in inten_net.named_parameters():
        p.requires_grad_(not name.startswith(frozen_prefixes))

    rng = np.random.RandomState(args.seed)
    torch.manual_seed(args.seed)
    pkeys, psmis, pmass, fm_index = pool_tuple
    dom_idxs = [np.array([i for i, r in enumerate(records) if r[9] == d], dtype=np.int64) for d in range(4)]
    raw_w = np.array([0.35, 0.30, 0.10, 0.25], dtype=np.float64)
    raw_w = np.array([w if len(dom_idxs[i]) > 0 else 0.0 for i, w in enumerate(raw_w)])
    dom_probs = raw_w / raw_w.sum()
    log(f"[Buckets] counts={[len(x) for x in dom_idxs]} probs={np.round(dom_probs, 3).tolist()}")

    decoy_cache: Dict[str, Optional[str]] = {}

    def _cdec(s: str) -> Optional[str]:
        if s not in decoy_cache:
            c = canon_ice(s)
            if c is not None and not ice_mod.smiles_ok(c)[0]:
                c = None
            decoy_cache[s] = c
        return decoy_cache[s]

    def sample_hard_isomers(k_true: str, fm: str, nm: float, k_need: int) -> List[str]:
        out, seen = [], {k_true}
        sf_t = max(1, k_need - 1)
        if fm and fm in fm_index:
            arr = fm_index[fm]
            for ci in arr[rng.choice(len(arr), size=min(len(arr), sf_t * 4 + 4), replace=False)]:
                ck = pkeys[ci]
                if ck in seen:
                    continue
                c = _cdec(psmis[ci])
                if c is not None:
                    seen.add(ck)
                    out.append(c)
                    if len(out) >= sf_t:
                        break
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
                    if ck in seen:
                        continue
                    c = _cdec(psmis[ci])
                    if c is not None:
                        seen.add(ck)
                        out.append(c)
                        if len(out) >= k_need:
                            break
        return out

    opt = torch.optim.AdamW([p for p in inten_net.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
    warm = max(40, int(0.08 * args.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st: (st + 1) / warm if st < warm else 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (st - warm) / max(1, args.steps - warm)))),
    )
    ema_sd = {k: v.detach().clone() for k, v in inten_net.state_dict().items()}
    loss_dev = torch.device("cpu") if dev.type == "mps" else dev
    t0 = time.time()
    spec_acc = contr_acc = 0.0
    n_acc = 0

    inten_net.train()
    opt.zero_grad(set_to_none=True)
    for step in range(1, args.steps + 1):
        for _ in range(args.grad_accum):
            smis, ads, inss, ces, slices, tms, tps = [], [], [], [], [], [], []
            for _g in range(args.groups):
                d = int(rng.choice(4, p=dom_probs))
                ri = int(dom_idxs[d][rng.randint(0, len(dom_idxs[d]))])
                k14, sc, fm, nm, ad, ins, ce, qm, qp, _ = records[ri]
                if ad not in ("[M+H]+", "[M+Na]+") or not ice_mod.smiles_ok(sc)[0]:
                    continue
                decs = sample_hard_isomers(k14, fm, nm, args.n_decoys)
                if len(decs) < 2:
                    continue
                g_smis = [sc] + decs
                s0 = len(smis)
                smis.extend(g_smis)
                ads.extend([ad] * len(g_smis))
                inss.extend([ins] * len(g_smis))
                ces.extend([float(ce)] * len(g_smis))
                slices.append((s0, len(smis)))
                qm_t, qp_t = torch.from_numpy(qm).to(loss_dev), torch.from_numpy(qp).to(loss_dev)
                for _k in range(len(g_smis)):
                    tms.append(qm_t)
                    tps.append(qp_t)
            if not smis:
                continue
            try:
                out_spec = forward_inten_with_grad(joint, smis, ads, inss, ces, dev, max_nodes=100)
                if out_spec is None:
                    continue
                if loss_dev != dev:
                    out_spec = out_spec.to(loss_dev)
                sim = 0.75 * sparse_entropy_sim_torch(out_spec, tms, tps, 0.01) + 0.25 * sparse_entropy_sim_torch(out_spec, tms, tps, 0.05)
                l_spec = torch.stack([1.0 - sim[s0] for s0, _ in slices]).mean()
                l_c_list = []
                for s0, s1 in slices:
                    if s1 - s0 >= 2:
                        lp0 = F.log_softmax(sim[s0:s1] / 0.10, dim=0)[0]
                        if args.tsallis_q >= 0.999:
                            l_c_list.append(-lp0)
                        else:
                            omq = 1.0 - float(args.tsallis_q)
                            l_c_list.append((1.0 - torch.exp(omq * lp0)) / omq)
                l_contr = torch.stack(l_c_list).mean() if l_c_list else torch.zeros_like(l_spec)
                loss = (0.45 * l_spec + 0.55 * l_contr) / float(args.grad_accum)
                if torch.isfinite(loss):
                    loss.backward()
                    spec_acc += float(l_spec.item())
                    contr_acc += float(l_contr.item())
                    n_acc += 1
                del out_spec, sim, l_spec, l_contr, loss, tms, tps
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    if dev.type == "cuda": torch.cuda.empty_cache()
                    elif dev.type == "mps": torch.mps.empty_cache()
                    opt.zero_grad(set_to_none=True)
                    continue
                raise

        torch.nn.utils.clip_grad_norm_(inten_net.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for k, v in inten_net.state_dict().items():
                if v.is_floating_point():
                    ema_sd[k].mul_(0.992).add_(v.detach(), alpha=0.008)
                else:
                    ema_sd[k].copy_(v.detach())
        if dev.type == "mps" and step % 10 == 0:
            torch.mps.empty_cache()
        if step % 50 == 0:
            n = max(1, n_acc)
            log(f"  step {step:4d}/{args.steps} | spec={spec_acc/n:.4f} contr={contr_acc/n:.4f} lr={sched.get_last_lr()[0]:.2e} | {time.time()-t0:.0f}s")
            spec_acc = contr_acc = 0.0; n_acc = 0

    ft_sd = {k: v.detach().cpu().clone() for k, v in ema_sd.items()}
    raw_p = args.out / f"inten_v3_ccbync_q{args.tsallis_q:.2f}_raw.pt"
    torch.save({"hyper_parameters": init_ck["hyper_parameters"], "state_dict": ft_sd, "source": "iceberg_v3_ccbync_raw"}, raw_p)
    log(f"Saved raw EMA -> {raw_p.name} ({raw_p.stat().st_size/1e6:.2f} MB)")

    best_crit, best_a, best_sd = -1e9, 0.0, None
    for a in (0.45, 0.75, 1.00):
        bl = wise_blend(base_sd, ft_sd, a)
        joint.inten_model_obj.load_state_dict({k: (v.float() if dev.type == "mps" and v.is_floating_point() else v).to(dev) for k, v in bl.items()}, strict=True)
        r_np = eval_iceberg_panel(joint, np_panel, ice_mod, ice_log, dev, bs=32)
        gc.collect()
        if dev.type == "mps": torch.mps.empty_cache()
        r_ea = eval_iceberg_panel(joint, ea_panel, ice_mod, ice_log, dev, bs=32)
        gc.collect()
        if dev.type == "mps": torch.mps.empty_cache()
        crit = 0.55 * (r_np["mrr"] - base_np["mrr"]) + 0.45 * (r_ea["mrr"] - base_ea["mrr"])
        log(
            f"  [WiSE a={a:.2f}] valNP150: MRR={r_np['mrr']:.4f}({r_np['mrr']-base_np['mrr']:+.4f}) SF={r_np['sf_mrr']:.4f} H1={100*r_np['h1']:.1f}% | "
            f"expA_GNPS: MRR={r_ea['mrr']:.4f}({r_ea['mrr']-base_ea['mrr']:+.4f}) H1={100*r_ea['h1']:.1f}% | crit={crit:+.4f}"
        )
        if crit > best_crit:
            best_crit, best_a, best_sd = crit, a, bl

    if best_sd is not None:
        out_p = args.out / f"inten_v3_ccbync_q{args.tsallis_q:.2f}_a{best_a:.2f}.pt"
        torch.save({"hyper_parameters": init_ck["hyper_parameters"], "state_dict": best_sd, "source": f"iceberg_v3_ccbync_q{args.tsallis_q:.2f}_a{best_a:.2f}"}, out_p)
        log(f"=== SAVED BEST (a={best_a:.2f}, crit={best_crit:+.4f}) -> {out_p} ({out_p.stat().st_size/1e6:.2f} MB) ===")
    log(f"=== DONE in {time.time()-t0:.1f}s ===")


if __name__ == "__main__":
    main()
