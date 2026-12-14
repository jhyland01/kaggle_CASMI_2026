#!/usr/bin/env python3
"""Train 100% NIST-Free CC-BY-NC Dual-Polarity `C2MS-v6-CCBYNC` Forward MS/MS Simulator (MIT).

Warm-starts from OUR champion `c2ms_v5_optA_soup4060_fp16.pt` (`30 MB` FP16) and fine-tunes on
`75% train.parquet (NP + timsTOF + NEG)` + `25% spotless CC-BY-NC MassBank-Harmonized + GNPS-Full`
(`86,712` clean spectra, `+26,811` NEG, `0` NIST, `0` extlib2, `0` `is_casmi_subset`, `0` overlap with
`valNP150 / expA / Fold-0`), using `K=5` Hard Same-Formula Contrastive + Tsallis Commitment Tuning +
full WiSE-FT sweep across `valNP150_POS`, `valNP150_NEG`, and OOD `expA_GNPS`!
"""
from __future__ import annotations
import os

import argparse
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
EXT = SCR / "ext_ccbync_clean_cache"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(SCR / "ds_v91_c2ms_code"))

from lm.c2ms_v3_physics import (
    collate_c2ms_v3_records,
    compute_c2ms_v3_metrics,
    load_c2ms_v3_checkpoint,
    prepare_clean_f1234_spectrum,
    save_fp16_c2ms_v3_ckpt,
)
from route2.v83_pool_fusion import FPNET_ADDUCT_IX
from train_c2ms_v4_optA import (
    C2MSV4TrainData,
    C2MSV4TripleZeroLeakageEval,
    IX_TO_ADDUCT,
    fmt_res,
    log,
    wise_blend,
)


class C2MSV6CCBYNCData(C2MSV4TrainData):
    """Mixes `(1 - ext_frac)` `train.parquet` + `ext_frac` spotless `CC-BY-NC` MassBank/GNPS spectra."""

    def __init__(self, graphs_cache: dict, seed: int = 4061, exclude_ks: Optional[set] = None, ext_frac: float = 0.25, neg_specialist: bool = False):
        super().__init__(graphs_cache, seed=seed, exclude_ks=exclude_ks, mono_filter=True, polarity="dual")
        self.ext_frac = float(ext_frac)
        self.neg_specialist = bool(neg_specialist)
        self.e_off = np.load(EXT / "ext_off.npy")
        self.e_mz = np.load(EXT / "ext_mz.npy", mmap_mode="r")
        self.e_it = np.load(EXT / "ext_it.npy", mmap_mode="r")
        em = np.load(EXT / "ext_meta.npz")
        self.e_pid = em["pid"].astype(np.int64)
        self.e_add = em["adduct_ix"].astype(np.int64)
        self.e_mode = em["mode"].astype(np.int8)
        self.e_prec = em["prec"].astype(np.float64)
        self.e_ce = em["ce"].astype(np.float64)
        self.e_is_np = em["is_np"].astype(np.int8)

        pos_mono_ix = {FPNET_ADDUCT_IX[a] for a in ("[M+H]+", "[M+NH4]+", "[M-H2O+H]+", "[M-2H2O+H]+", "[M+Na]+", "[M+K]+") if a in FPNET_ADDUCT_IX}
        neg_mono_ix = {FPNET_ADDUCT_IX[a] for a in ("[M-H]-", "[M-H2O-H]-", "[M+CH2O2-H]-", "[M+Cl]-", "[M+HCOO]-", "[M+C2H4O2-H]-", "[M+CH3COO]-") if a in FPNET_ADDUCT_IX}
        excl_set = set(exclude_ks or ())
        p_ok = np.array([k not in excl_set for k in self.pkeys], dtype=bool)
        valid_e = (
            p_ok[self.e_pid]
            & (
                ((self.e_mode > 0) & np.isin(self.e_add, list(pos_mono_ix)))
                | ((self.e_mode <= 0) & np.isin(self.e_add, list(neg_mono_ix)))
            )
        )
        vidx = np.flatnonzero(valid_e)
        ekey = self.e_pid[vidx] * 2 + (self.e_mode[vidx] > 0).astype(np.int64)
        lord = np.argsort(ekey, kind="mergesort")
        self.e_grp_order = vidx[lord]
        eks = ekey[lord]
        eb = np.flatnonzero(np.diff(eks)) + 1
        self.e_gs = np.concatenate([[0], eb])
        self.e_ge = np.concatenate([eb, [len(eks)]])
        rep = self.e_grp_order[self.e_gs]
        neg_w = 18.0 if self.neg_specialist else 1.5
        w_e = np.where(self.e_is_np[rep] > 0, 1.8, 1.0) * np.where(self.e_mode[rep] <= 0, neg_w, 1.0)
        self.e_grp_p = w_e / w_e.sum()
        log(f"[C2MSV6CCBYNCData] ext_frac={self.ext_frac:.2f} | clean monomer CC-BY-NC rows={len(vidx):,} groups={len(self.e_gs):,} (0 overlap!)")

    def sample_contrastive_batch(self, n_groups: int = 4, n_decoys: int = 5):
        n_ext = int(round(n_groups * self.ext_frac))
        if n_ext <= 0 or len(self.e_gs) == 0:
            return super().sample_contrastive_batch(n_groups, n_decoys)
        n_tr = max(1, n_groups - n_ext)
        recs, group_slices = [], []
        sf_cnt = neg_cnt = 0

        # Sample train.parquet groups using parent logic
        tries = 0
        dom_p = [0.08, 0.04, 0.84, 0.04] if self.neg_specialist else [0.35, 0.30, 0.25, 0.10]
        while len(group_slices) < n_tr and tries < n_tr * 8:
            tries += 1
            dom = int(self.rng.choice(4, p=dom_p))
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
            mz, it = np.array(self.mz[s0_i:s1_i], dtype=np.float64), np.array(self.it[s0_i:s1_i], dtype=np.float64)
            prec, ce_v = float(self.prec[i]), float(self.ce[i])
            ce_v = ce_v if (np.isfinite(ce_v) and ce_v > 0) else 30.0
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
                    sibs.append((np.array(self.mz[a0:a1], dtype=np.float64), np.array(self.it[a0:a1], dtype=np.float64), cj if (np.isfinite(cj) and cj > 0) else 30.0))
            sp = prepare_clean_f1234_spectrum(mz, it, prec, ce_v, sibling_specs=sibs or None, max_peaks=96)
            base_sp = {**sp, "adduct": add, "ion_mode": mode, "prec_mz": prec, "ce_ev": ce_v}
            start = len(recs)
            recs.append({"graph": g_true, **base_sp})
            for dg in dec_gs:
                recs.append({"graph": dg, **base_sp})
            group_slices.append((start, len(recs)))
            sf_cnt += int(used_sf)
            neg_cnt += int(mode < 0)

        # Sample spotless CC-BY-NC external groups
        tries = 0
        while len(group_slices) < n_groups and tries < n_ext * 10:
            tries += 1
            eg = int(self.rng.choice(len(self.e_gs), p=self.e_grp_p))
            members = self.e_grp_order[self.e_gs[eg] : self.e_ge[eg]]
            i = int(members[int(self.rng.integers(0, len(members)))])
            pid = int(self.e_pid[i])
            g_true = self.get_graph(self.psmi[pid])
            if g_true is None:
                continue
            dec_gs, used_sf = self.sample_hard_isomer_decoys(pid, n_decoys)
            if len(dec_gs) < 2:
                continue
            s0_i, s1_i = int(self.e_off[i]), int(self.e_off[i + 1])
            mz, it = np.array(self.e_mz[s0_i:s1_i], dtype=np.float64), np.array(self.e_it[s0_i:s1_i], dtype=np.float64)
            prec, ce_v = float(self.e_prec[i]), float(self.e_ce[i])
            ce_v = ce_v if (np.isfinite(ce_v) and ce_v > 0) else 30.0
            mode = 1.0 if self.e_mode[i] > 0 else -1.0
            add = IX_TO_ADDUCT.get(int(self.e_add[i]), "[M+H]+" if mode > 0 else "[M-H]-")
            if add == "<unk>":
                add = "[M+H]+" if mode > 0 else "[M-H]-"
            sibs = []
            if len(members) > 1:
                others = [int(j) for j in members if int(j) != i]
                for j in self.rng.choice(others, size=min(2, len(others)), replace=False):
                    a0, a1 = int(self.e_off[j]), int(self.e_off[j + 1])
                    cj = float(self.e_ce[j])
                    sibs.append((np.array(self.e_mz[a0:a1], dtype=np.float64), np.array(self.e_it[a0:a1], dtype=np.float64), cj if (np.isfinite(cj) and cj > 0) else 30.0))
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=SCR / "ccbync_c2ms_v6")
    ap.add_argument("--init", type=Path, default=SCR / "model_gold_v131_assets/c2ms_v5_optA_soup4060_fp16.pt")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--groups", type=int, default=4)
    ap.add_argument("--n-decoys", type=int, default=5)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--ext-frac", type=float, default=0.25)
    ap.add_argument("--lr", type=float, default=2.2e-5)
    ap.add_argument("--tsallis-q", type=float, default=0.75)
    ap.add_argument("--tau", type=float, default=0.10)
    ap.add_argument("--eval-every", type=int, default=600)
    ap.add_argument("--skip-base-eval", action="store_true")
    ap.add_argument("--neg-specialist", action="store_true")
    ap.add_argument("--seed", type=int, default=4061)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(args.seed)
    log(f"=== C2MS-v6-CCBYNC (init={args.init.name}, ext={args.ext_frac:.2f}, q={args.tsallis_q:.2f}, steps={args.steps}, lr={args.lr:.1e}, dev={dev}) ===")

    gcache_p = SCR / "c2ms_v3_np_train_graphs.pkl"
    train_graphs = pickle.load(open(gcache_p, "rb")) if gcache_p.is_file() else {}
    ev = C2MSV4TripleZeroLeakageEval(dev)
    excl = ev.val_ks | ev.ea_ks
    data = C2MSV6CCBYNCData(train_graphs, seed=args.seed, exclude_ks=excl, ext_frac=args.ext_frac, neg_specialist=args.neg_specialist)

    model = load_c2ms_v3_checkpoint(args.init, device=dev)
    base_sd = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()}
    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if args.skip_base_eval:
        base_res = dict(
            pos=dict(n=149, mrr=0.5956, sf_mrr=0.5813, h1=0.430, casmi=0.0),
            neg=dict(n=133, mrr=0.6120, sf_mrr=0.6058, h1=0.451, casmi=0.0),
            expA=dict(solo_mrr=0.7928, solo_h1=0.0, m3_mrr=0.8357),
        )
        log(fmt_res("BASE c2ms_v5_soup (cached)", base_res))
    else:
        base_res = ev.evaluate(model)
        log(fmt_res("BASE c2ms_v5_soup", base_res))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-2)
    warm = max(50, int(0.10 * args.steps))

    def lr_scale(st: int) -> float:
        if st < warm:
            return float(st + 1) / float(warm)
        prog = float(st - warm) / float(max(1, args.steps - warm))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)
    t0 = time.time()
    spec_acc = contr_acc = 0.0
    n_acc = 0
    best_score = -1e9
    best_tag = ""
    best_sd = None

    model.train()
    opt.zero_grad(set_to_none=True)
    for step in range(1, args.steps + 1):
        for _ in range(args.grad_accum):
            batch_cpu, group_slices, _, _ = data.sample_contrastive_batch(args.groups, args.n_decoys)
            if not group_slices:
                continue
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
        opt.zero_grad(set_to_none=True)
        sched.step()
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.is_floating_point():
                    ema_sd[k].mul_(0.990).add_(v.detach(), alpha=0.010)
        if step % 20 == 0 and dev.type == "mps":
            torch.mps.empty_cache()

        if step % 50 == 0:
            n = max(1, n_acc)
            log(f"step {step:4d}/{args.steps} | spec={spec_acc/n:.4f} contr={contr_acc/n:.4f} lr={sched.get_last_lr()[0]:.2e} | {time.time()-t0:.0f}s")
            spec_acc = contr_acc = 0.0
            n_acc = 0

        if step % args.eval_every == 0 or step == args.steps:
            ft_cpu = {k: v.detach().cpu().float().clone() for k, v in ema_sd.items()}
            alphas = (0.45, 0.65, 0.85, 1.00) if args.neg_specialist else (0.55, 0.65, 0.75)
            for alpha in alphas:
                bl = wise_blend(base_sd, ft_cpu, alpha)
                model.load_state_dict({k: v.to(dev) for k, v in bl.items()}, strict=True)
                res = ev.evaluate(model)
                log(fmt_res(f"STEP {step} WiSE a={alpha:.2f}", res, base_res))
                if args.neg_specialist:
                    crit = (res["neg"]["mrr"] - base_res["neg"]["mrr"]) + 0.15 * (res["neg"]["sf_mrr"] - base_res["neg"]["sf_mrr"])
                else:
                    crit = (
                        0.35 * (res["pos"]["mrr"] - base_res["pos"]["mrr"])
                        + 0.35 * (res["neg"]["mrr"] - base_res["neg"]["mrr"])
                        + 0.30 * (res["expA"]["solo_mrr"] - base_res["expA"]["solo_mrr"])
                    )
                if step == args.steps:
                    pref = "c2ms_v7_neg_ccbync" if args.neg_specialist else "c2ms_v6_ccbync"
                    ap_out = args.out / f"{pref}_q{args.tsallis_q:.2f}_s{step}_a{alpha:.2f}_fp16.pt"
                    save_fp16_c2ms_v3_ckpt(model.cfg, bl, ap_out, history=[dict(step=step, alpha=alpha, delta=crit, res=res)])
                    log(f"  [SAVED] {ap_out.name} ({ap_out.stat().st_size/1e6:.2f} MB)")
                if crit > best_score:
                    best_score = crit
                    best_tag = f"step{step}_a{alpha:.2f}"
                    best_sd = {k: v.clone() for k, v in bl.items()}
            model.load_state_dict({k: v.to(dev) for k, v in ema_sd.items()}, strict=True)
            model.train()

    if best_sd is not None:
        pref = "c2ms_v7_neg_ccbync" if args.neg_specialist else "c2ms_v6_ccbync"
        out_p = args.out / f"{pref}_best_fp16.pt"
        save_fp16_c2ms_v3_ckpt(model.cfg, best_sd, out_p, history=[dict(tag=best_tag, best_delta=best_score, tsallis_q=args.tsallis_q, ext_frac=args.ext_frac)])
        log(f"=== SAVED BEST ({best_tag}, composite_delta={best_score:+.4f}) -> {out_p} ({out_p.stat().st_size/1e6:.2f} MB) ===")
    log(f"=== DONE in {time.time()-t0:.1f}s ===")


if __name__ == "__main__":
    main()
