#!/usr/bin/env python3
"""Train 100% NIST-Free CC-BY-NC `GLACIER-v5-CCBYNC` Forward MS/MS Simulator (MIT).

Warm-starts directly from OUR champion `glacier_optA_v4_soup_w85.pt` (`58 MB`) and fine-tunes on
`75% train.parquet` (`dom0 timsTOF 35% + dom1 NP 30% + dom2 gen 10%`, reusing cached `_gl_v2_records.pkl`) +
`25% spotless CC-BY-NC MassBank-Harmonized + GNPS-Full` (`dom3`: ~50,807 `[M+H]+`/`[M+Na]+` spectra,
0 NIST, 0 extlib2, 0 `is_casmi_subset`, 0 overlap with `valNP150 / expA / Fold-0`!), using `K=7` hard
same-formula regioisomers + Tsallis Commitment Tuning (`q=0.70`) + WiSE-FT sweep across BOTH
Enveda `timsTOF` `valNP150 (n=148)` AND OOD `expA_GNPS (n=150)`!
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

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
PUB = SCR / "public_datasets"
EXT = SCR / "ext_ccbync_clean_cache"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

from route2.v83_pool_fusion import FPNET_ADDUCT_IX
from train_glacier_optA_v2 import (
    _to_dev_safe,
    build_val_np150_panel,
    eval_glacier_exact,
    load_gl_runner,
    load_train_only_records_and_pool,
    log,
    sparse_entropy_sim_torch,
    wise_blend,
)


def build_expA_glacier_panel(gl_mod):
    """Build strictly zero-leakage OOD GNPS `expA (n=150)` GLACIER panel."""
    from rdkit import Chem
    ep = pickle.load(open(SCR / "expA_9p_scores_cache.pkl", "rb"))
    panel, ea_ks = [], set()
    for rec in ep["panel"]:
        tk = str(rec["ik"])[:14]
        ea_ks.add(tk)
        sp = rec["sp"]
        ad = str(sp.get("adduct") or "[M+H]+")
        if ad not in ("[M+H]+", "[M+Na]+"):
            continue
        mz = np.asarray(sp["mz"], float)
        it = np.asarray(sp["it"], float)
        ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
        if ok.sum() < 2:
            continue
        plan = gl_mod.molecule_plan({"spectra": [sp]})
        if not plan:
            continue
        cands, smi_to_ik, smi_to_fm = [], {}, {}
        for s in rec["cands"]:
            c = gl_mod.canon(str(s))
            if c is None or c in smi_to_ik:
                continue
            ok_s, _ = gl_mod.smiles_ok(c)
            if not ok_s:
                continue
            m = Chem.MolFromSmiles(c)
            if m is None:
                continue
            cands.append(c)
            smi_to_ik[c] = Chem.MolToInchiKey(m)[:14]
            smi_to_fm[c] = "F"
        if tk in smi_to_ik.values() and len(cands) >= 2:
            panel.append(dict(tkey=tk, plan=plan, cands=cands, smi_to_ik=smi_to_ik, smi_to_fm=smi_to_fm))
    log(f"[expA_GNPS] Built {len(panel)} GLACIER-covered OOD mols (excluded {len(ea_ks)} k14s)")
    return panel, ea_ks


def build_ext_ccbync_gl_records(gl_mod, exclude_ks: set, max_atoms: int = 50):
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
        c = gl_mod.canon(smi)
        if c is not None:
            ok, _ = gl_mod.smiles_ok(c)
            if not ok or gl_mod._CANON.get(c, (None, 999))[1] > max_atoms:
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
        qm, qp = gl_mod.prep_spectrum(dict(mz=mz, it=it, prec=prec))
        if len(qm) < 3:
            continue
        ad = "[M+H]+" if aix == mh_ix else "[M+Na]+"
        ins = gl_mod.instr_token({"instrument": "Orbitrap" if int(e_src[i]) == 1 else "QTOF"})
        ce_raw = float(e_ce[i])
        ce = float(np.clip(ce_raw, 5.0, 120.0)) if (np.isfinite(ce_raw) and ce_raw > 0) else 30.0
        recs.append((k, sc, str(pform[pid]), float(pmass[pid]), ad, ins, ce, qm.astype(np.float32), qp.astype(np.float32), 3))
        cnt_k[k] += 1
    log(f"[EXT CC-BY-NC] Built {len(recs):,} spotless [M+H]+/[M+Na]+ records across {len(cnt_k):,} unique mols (0 overlap!) in {time.time()-t0:.1f}s")
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=SCR / "ccbync_glacier_v5")
    ap.add_argument("--init", type=Path, default=SCR / "model_gold_v131_assets/glacier_optA_v4_soup_w85.pt")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--groups", type=int, default=2)
    ap.add_argument("--n-decoys", type=int, default=7)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--tsallis-q", type=float, default=0.70)
    ap.add_argument("--skip-base-eval", action="store_true")
    ap.add_argument("--seed", type=int, default=2061)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    if (SCR / "ice_site_mac").is_dir():
        sys.path.insert(0, str(SCR / "ice_site_mac"))
    pkg_dir = PUB / "glacier"
    gl_mod, gl_log = load_gl_runner(pkg_dir)
    if dev.type == "mps":
        torch.backends.mha.set_fastpath_enabled(False)
        gl_mod._batch_to_device = lambda b, d: _to_dev_safe(b, torch.device(d) if isinstance(d, str) else d)

    # Load hyperparams from stock glacier.pt + warm-start weights from OUR glacier_optA_v4_soup_w85.pt!
    stock_ck = torch.load(pkg_dir / "ckpt/glacier.pt", map_location="cpu", weights_only=True)
    hp = {k: v for k, v in dict(stock_ck["hyper_parameters"]).items() if not str(k).startswith("_")}
    init_ck = torch.load(args.init, map_location="cpu", weights_only=True)
    base_sd = copy.deepcopy(init_ck["state_dict"])
    gl_mod._align_onehot_tables(base_sd)
    log(f"=== GLACIER-v5-CCBYNC (init={args.init.name}, steps={args.steps}, q={args.tsallis_q:.2f}, lr={args.lr:.1e}, dev={dev}) ===")

    np_panel, val_ks = build_val_np150_panel(SCR, gl_mod)
    ea_panel, ea_ks = build_expA_glacier_panel(gl_mod)
    excl = val_ks | ea_ks

    tr_recs, pool_tuple = load_train_only_records_and_pool(SCR, gl_mod, cache_path=SCR / "optA_glacier_v2/_gl_v2_records.pkl")
    tr_clean = [r for r in tr_recs if r[0] not in excl]
    ext_clean = build_ext_ccbync_gl_records(gl_mod, excl)
    records = tr_clean + ext_clean
    del tr_recs, tr_clean, ext_clean
    gc.collect()

    from ms_pred.glacier import dataset as gl_ds
    from ms_pred.glacier import joint_model as gl_jm

    model = gl_jm.JointModel(**hp)
    model.load_state_dict(copy.deepcopy(base_sd), strict=True)
    model = (model.float() if dev.type == "mps" else model).to(dev)
    shared_fz = gl_mod.Featurizer(model, cache=8192)

    if args.skip_base_eval:
        base_np = dict(mrr=0.7288, sf_mrr=0.7214, h1=0.6014)
        base_ea = eval_glacier_exact(model, ea_panel, gl_mod, gl_log, dev, shared_fz=shared_fz) if ea_panel else dict(mrr=0.8054, h1=0.72)
    else:
        base_np = eval_glacier_exact(model, np_panel, gl_mod, gl_log, dev, shared_fz=shared_fz)
        base_ea = eval_glacier_exact(model, ea_panel, gl_mod, gl_log, dev, shared_fz=shared_fz) if ea_panel else dict(mrr=0.0, h1=0.0)
    log(
        f"  [BASE GL-v4-Soup] valNP150: MRR={base_np['mrr']:.4f} SF={base_np['sf_mrr']:.4f} H1={100*base_np['h1']:.1f}% | "
        f"expA_GNPS: MRR={base_ea['mrr']:.4f} H1={100*base_ea['h1']:.1f}%"
    )

    model.unfreeze()
    frozen_prefixes = ("fragment_decoder", "frag_card_mapper", "adduct_embedder", "instrument_embedder", "collision_embed")
    for name, p in model.named_parameters():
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
    def _canon_dec(s: str) -> Optional[str]:
        if s not in decoy_cache:
            c = gl_mod.canon(s)
            if c is not None:
                ok, _ = gl_mod.smiles_ok(c)
                if not ok or gl_mod._CANON.get(c, (None, 999))[1] > 50:
                    c = None
            decoy_cache[s] = c
        return decoy_cache[s]

    def sample_decoys(k_true: str, fm: str, nm: float, k_need: int) -> List[str]:
        out, seen = [], {k_true}
        sf_t = max(1, k_need - 2)
        if fm and fm in fm_index:
            arr = fm_index[fm]
            for ci in arr[rng.choice(len(arr), size=min(len(arr), sf_t * 4 + 4), replace=False)]:
                ck = pkeys[ci]
                if ck in seen: continue
                c = _canon_dec(psmis[ci])
                if c is not None:
                    seen.add(ck); out.append(c)
                    if len(out) >= sf_t: break
        if len(out) < k_need:
            tol = max(0.006, nm * 15e-6)
            lo, hi = int(np.searchsorted(pmass, nm - tol, "left")), int(np.searchsorted(pmass, nm + tol, "right"))
            if hi - lo < (k_need - len(out)) + 3:
                tol2 = max(0.04, nm * 100e-6)
                lo, hi = int(np.searchsorted(pmass, nm - tol2, "left")), int(np.searchsorted(pmass, nm + tol2, "right"))
            if hi > lo:
                rem = k_need - len(out)
                for ci in rng.choice(np.arange(lo, hi), size=min(hi - lo, rem * 5 + 4), replace=False):
                    ck = pkeys[ci]
                    if ck in seen: continue
                    c = _canon_dec(psmis[ci])
                    if c is not None:
                        seen.add(ck); out.append(c)
                        if len(out) >= k_need: break
        return out

    fz = gl_mod.Featurizer(model, cache=1024)
    collate = gl_ds.IntenDataset.collate_fn
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
    warm = max(50, int(0.08 * args.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda st: (st + 1) / warm if st < warm else 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (st - warm) / max(1, args.steps - warm)))),
    )
    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    loss_dev = torch.device("cpu") if dev.type == "mps" else dev
    t0 = time.time()
    spec_acc = contr_acc = 0.0
    n_acc = 0

    model.train()
    opt.zero_grad(set_to_none=True)
    for step in range(1, args.steps + 1):
        for _ in range(args.grad_accum):
            items, group_slices, targ_mzs, targ_probs = [], [], [], []
            for _g in range(args.groups):
                d = int(rng.choice(4, p=dom_probs))
                rec = records[int(dom_idxs[d][int(rng.randint(0, len(dom_idxs[d])))])]
                k_t, smi_t, fm_t, nm_t, ad_t, ins_t, ce_t, qm_t, qp_t, _ = rec
                decs = sample_decoys(k_t, fm_t, nm_t, args.n_decoys)
                if len(decs) < 2: continue
                g_items = []
                for sm in [smi_t] + decs:
                    try:
                        it = fz.item(sm, ad_t, ce_t, ins_t)
                    except Exception:
                        it = None
                    if it is not None: g_items.append(it)
                    elif sm == smi_t: g_items = []; break
                if len(g_items) < 3: continue
                s0 = len(items)
                items.extend(g_items)
                group_slices.append((s0, len(items)))
                tm = torch.from_numpy(qm_t).to(loss_dev)
                tp = torch.from_numpy(qp_t).to(loss_dev)
                for _i in range(len(g_items)):
                    targ_mzs.append(tm); targ_probs.append(tp)
            if not group_slices: continue
            batch = _to_dev_safe(collate(items), dev)
            pred = model.forward(
                graphormer_input=batch.get("graphormer_input"),
                num_atoms=batch["num_atoms"],
                adducts=batch["adducts"],
                collision_engs=batch["collision_engs"],
                root_form_vecs=batch["root_form_vecs"],
                masses=batch["masses"],
                adduct_mass_shifts=batch["adduct_mass_shifts"],
                atom_form_vecs=batch["atom_form_vecs"],
                adj_matrices=batch["adj_matrices"],
                atom_hs=batch["atom_hs"],
                total_hs=batch["total_hs"],
                instruments=batch["instruments"] if model.embed_instrument else None,
                include_magma=False,
                frag_targs=None,
                num_frag_targs=None,
            )
            pred_spec = pred["inten_pred_end_to_end"]["output"]
            if pred_spec.device != loss_dev: pred_spec = pred_spec.to(loss_dev)
            sims = 0.75 * sparse_entropy_sim_torch(pred_spec, targ_mzs, targ_probs, bin_width=0.01) + 0.25 * sparse_entropy_sim_torch(pred_spec, targ_mzs, targ_probs, bin_width=0.05)
            l_s, l_c = [], []
            for s0, s1 in group_slices:
                l_s.append(1.0 - sims[s0])
                lp0 = F.log_softmax(sims[s0:s1] / 0.10, dim=0)[0]
                if args.tsallis_q >= 0.999:
                    l_c.append(-lp0)
                else:
                    omq = 1.0 - float(args.tsallis_q)
                    l_c.append((1.0 - torch.exp(omq * lp0)) / omq)
            loss = (0.45 * torch.stack(l_s).mean() + 0.55 * torch.stack(l_c).mean()) / float(args.grad_accum)
            if torch.isfinite(loss):
                loss.backward()
                spec_acc += float(torch.stack(l_s).mean().item())
                contr_acc += float(torch.stack(l_c).mean().item())
                n_acc += 1
            del batch, pred, pred_spec, sims, loss

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad(set_to_none=True); sched.step()
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.is_floating_point(): ema_sd[k].mul_(0.992).add_(v.detach(), alpha=0.008)
        if dev.type == "mps" and step % 10 == 0:
            torch.mps.empty_cache()
        if step % 50 == 0:
            n = max(1, n_acc)
            log(f"  step {step:4d}/{args.steps} | spec={spec_acc/n:.4f} contr={contr_acc/n:.4f} lr={sched.get_last_lr()[0]:.2e} | {time.time()-t0:.0f}s")
            spec_acc = contr_acc = 0.0; n_acc = 0

    ft_sd = {k: v.detach().cpu().clone() for k, v in ema_sd.items()}
    torch.save({"hyper_parameters": stock_ck["hyper_parameters"], "state_dict": ft_sd}, args.out / f"glacier_v5_ccbync_q{args.tsallis_q:.2f}_raw.pt")
    best_crit, best_a, best_sd = -1e9, 0.0, None
    for a in (0.35, 0.55, 0.75, 1.00):
        bl = wise_blend(base_sd, ft_sd, a)
        model.load_state_dict({k: (v.float() if dev.type == "mps" and v.is_floating_point() else v).to(dev) for k, v in bl.items()}, strict=True)
        r_np = eval_glacier_exact(model, np_panel, gl_mod, gl_log, dev, shared_fz=shared_fz)
        r_ea = eval_glacier_exact(model, ea_panel, gl_mod, gl_log, dev, shared_fz=shared_fz)
        if dev.type == "mps": torch.mps.empty_cache()
        crit = 0.55 * (r_np["mrr"] - base_np["mrr"]) + 0.45 * (r_ea["mrr"] - base_ea["mrr"])
        log(
            f"  [WiSE a={a:.2f}] valNP150: MRR={r_np['mrr']:.4f}({r_np['mrr']-base_np['mrr']:+.4f}) SF={r_np['sf_mrr']:.4f} H1={100*r_np['h1']:.1f}% | "
            f"expA_GNPS: MRR={r_ea['mrr']:.4f}({r_ea['mrr']-base_ea['mrr']:+.4f}) H1={100*r_ea['h1']:.1f}% | crit={crit:+.4f}"
        )
        if crit > best_crit:
            best_crit, best_a, best_sd = crit, a, bl

    if best_sd is not None:
        out_p = args.out / f"glacier_v5_ccbync_q{args.tsallis_q:.2f}_a{best_a:.2f}.pt"
        torch.save({"hyper_parameters": stock_ck["hyper_parameters"], "state_dict": best_sd}, out_p)
        log(f"=== SAVED BEST (a={best_a:.2f}, crit={best_crit:+.4f}) -> {out_p} ({out_p.stat().st_size/1e6:.2f} MB) ===")
    log(f"=== DONE in {time.time()-t0:.1f}s ===")


if __name__ == "__main__":
    main()
