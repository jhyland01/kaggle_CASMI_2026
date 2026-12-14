#!/usr/bin/env python3
"""Train 100% NIST-Free CC-BY-NC `IsomerCrossPhys-v4-CCBYNC` on Apple Silicon MPS / CUDA!

Upgrades over `IsomerCrossPhys-OptA-v2` (which already won `+0.0285 MRR`, `0.7192 -> 0.7477` on zero-leakage `valNP150`!):
  1. Adds ALL `86,712` spotless `CC-BY-NC` MassBank-Harmonized + GNPS-Full spectra (`ext_ccbync_clean_cache`,
     `+6,216` BRAND-NEW same-formula molecules -> `34,000+` total positive molecules with Top-10 Hard-Tanimoto
     same-formula regioisomers; ZERO NIST, ZERO extlib2, ZERO `is_casmi_subset`, ZERO overlap with `valNP150 /
     Fold-0 / expA / All-450 / UNSEEN_159`!).
  2. Deeper Bidirectional Fragment-Peak Cross-Attention (`d_model=256, n_gnn=4, n_xattn=3, n_list=2`, `K=8` hard
     same-formula regioisomers per group, `ext_frac=0.28`, `neg_frac=0.32`).
  3. Dual Zero-Leakage Evaluation on BOTH Enveda `timsTOF` `valNP150` (`n=150`) AND OOD `expA_GNPS` (`n=150`),
     plus exact drop-in compatibility with `lm/isomer_crossphys.py` & `icphys_cell47_helper.py`!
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
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import numpy.core as _nc

sys.modules.setdefault("numpy._core", _nc)
for _sub in ("numeric", "multiarray", "umath", "fromnumeric", "_multiarray_umath", "overrides", "shape_base"):
    sys.modules.setdefault(f"numpy._core.{_sub}", importlib.import_module(f"numpy.core.{_sub}"))

import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
PUB = SCR / "public_datasets"
CACHE = SCR / "fpnet_timstof_cache"
EXT = SCR / "ext_ccbync_clean_cache"

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(PUB / "glacier"))

from lm.isomer_crossphys import (
    CrossPhysConfig,
    IsomerCrossPhysNet,
    build_cand_spec_item,
    collate_crossphys_groups,
    prep_observed_peaks,
    save_crossphys_ckpt,
)
from route2.v83_pool_fusion import FPNET_ADDUCT_IX, _merge_peaks
from train_isomer_crossphys_optA import CrossPhysTrainSampler, ValNP150CrossPhysEval, tsallis_ce


class CrossPhysCCBYNCSampler(CrossPhysTrainSampler):
    """Mixes `(1 - ext_frac)` `train.parquet` + `ext_frac` spotless `CC-BY-NC` MassBank/GNPS spectra."""

    def __init__(
        self,
        graphs: Dict[str, Any],
        exclude_ks: set,
        seed: int = 3051,
        neg_frac: float = 0.32,
        ext_frac: float = 0.28,
        K: int = 8,
        hard_map: Optional[Dict[int, Tuple[List[int], List[int]]]] = None,
    ):
        super().__init__(graphs=graphs, exclude_ks=exclude_ks, seed=seed, neg_frac=neg_frac, K=K, hard_map=hard_map)
        self.ext_frac = float(ext_frac)
        self.e_off = np.load(EXT / "ext_off.npy")
        self.e_mz = np.load(EXT / "ext_mz.npy", mmap_mode="r")
        self.e_it = np.load(EXT / "ext_it.npy", mmap_mode="r")
        em = np.load(EXT / "ext_meta.npz")
        self.e_pid = em["pid"].astype(np.int64)
        self.e_add = em["adduct_ix"].astype(np.int64)
        self.e_mode = em["mode"].astype(np.int8)
        self.e_prec = em["prec"].astype(np.float32)
        self.e_ce = em["ce"].astype(np.float32)
        self.e_is_np = em["is_np"].astype(np.int8)

        valid_pids = {int(p) for p in (self.hard_map or {}) if self.pkeys[int(p)] not in exclude_ks and self.psmi[int(p)] in self.graphs}
        eg_map = defaultdict(list)
        for s_i in range(len(self.e_pid)):
            p_i = int(self.e_pid[s_i])
            if p_i in valid_pids:
                eg_map[(p_i, int(self.e_add[s_i]), int(self.e_mode[s_i]))].append(s_i)

        self.ext_pos_grps, self.ext_neg_grps = [], []
        seen_e = set()
        for (p_i, ad, md), s_list in eg_map.items():
            seen_e.add(self.pkeys[p_i])
            rec = (p_i, ad, md, np.asarray(s_list, dtype=np.int64))
            (self.ext_neg_grps if md < 0 else self.ext_pos_grps).append(rec)
        assert len(seen_e & exclude_ks) == 0, "LEAKAGE IN EXT CCBYNC!"
        print(
            f"[CrossPhysCCBYNCSampler] ext_frac={self.ext_frac:.2f} | clean CC-BY-NC grps: "
            f"POS={len(self.ext_pos_grps):,} NEG={len(self.ext_neg_grps):,} (unique mols={len(seen_e):,}, 0 overlap!)",
            flush=True,
        )

    def _sample_ext_spec(self, rec: tuple):
        p_i, ad, md, s_arr = rec
        if len(s_arr) >= 2 and self.rng.random() < 0.45:
            n_m = int(self.rng.integers(2, min(len(s_arr), 4) + 1))
            pick = self.rng.choice(s_arr, size=n_m, replace=False)
            pairs = [(self.e_mz[self.e_off[s] : self.e_off[s + 1]], self.e_it[self.e_off[s] : self.e_off[s + 1]]) for s in pick]
            mmz, mit = _merge_peaks(pairs)
            prec = float(np.median(self.e_prec[pick]))
            ces = self.e_ce[pick]
            ces = ces[np.isfinite(ces) & (ces > 0)]
            ce_v = float(ces.mean()) if len(ces) else 30.0
            pmz, prel, psq = prep_observed_peaks(mmz, mit, prec)
        else:
            s = int(s_arr[int(self.rng.integers(0, len(s_arr)))])
            mz = self.e_mz[self.e_off[s] : self.e_off[s + 1]]
            it = self.e_it[self.e_off[s] : self.e_off[s + 1]]
            prec = float(self.e_prec[s])
            ce_r = float(self.e_ce[s])
            ce_v = ce_r if (math.isfinite(ce_r) and ce_r > 0) else 30.0
            pmz, prel, psq = prep_observed_peaks(mz, it, prec)
        return p_i, ad, float(md), prec, ce_v, pmz, prel, psq

    def sample_batch_groups(self, n_groups: int) -> List[List[Dict[str, Any]]]:
        n_neg = int(round(n_groups * self.neg_frac))
        out_groups: List[List[Dict[str, Any]]] = []
        tries = 0
        while len(out_groups) < n_groups and tries < n_groups * 6:
            tries += 1
            want_neg = len(out_groups) < n_neg
            use_ext = self.rng.random() < self.ext_frac
            if use_ext and ((want_neg and self.ext_neg_grps) or (not want_neg and self.ext_pos_grps)):
                pool_g = self.ext_neg_grps if want_neg else self.ext_pos_grps
                rec = pool_g[int(self.rng.integers(0, len(pool_g)))]
                p_i, ad, md, prec, ce_v, pmz, prel, psq = self._sample_ext_spec(rec)
            else:
                if want_neg:
                    pool_g = self.neg_np_grps if (self.neg_np_grps and (not self.neg_other_grps or self.rng.random() < 0.70)) else self.neg_other_grps
                else:
                    pool_g = self.pos_np_grps if (self.pos_np_grps and (not self.pos_other_grps or self.rng.random() < 0.70)) else self.pos_other_grps
                rec = pool_g[int(self.rng.integers(0, len(pool_g)))]
                p_i, ad, md, prec, ce_v, pmz, prel, psq = self._sample_spec_from_grp(rec)
            if len(pmz) < 2 or self.hard_map is None or p_i not in self.hard_map:
                continue
            h_ok, r_ok = self.hard_map[p_i]
            need = self.K - 1
            n_hard = min(len(h_ok), max(1, int(round(need * 0.72))))
            pick_h = [h_ok[j] for j in self.rng.choice(len(h_ok), size=n_hard, replace=False)] if len(h_ok) > n_hard else list(h_ok)
            rem = need - len(pick_h)
            pool_r = [x for x in r_ok if x not in pick_h]
            pick_r = [pool_r[j] for j in self.rng.choice(len(pool_r), size=min(rem, len(pool_r)), replace=False)] if (rem > 0 and pool_r) else []
            decs = pick_h + pick_r
            if len(decs) < need:
                decs.extend([x for x in h_ok if x not in decs][: need - len(decs)])
            if not decs:
                continue
            pids = [p_i] + decs
            out_groups.append([
                build_cand_spec_item(self.graphs[self.psmi[q]], pmz, prel, psq, prec, ad, ce_v, md)
                for q in pids
            ])
        return out_groups


class ExpACrossPhysEval:
    """Strictly zero-leakage OOD GNPS `expA (n=150)` evaluator (solo MRR + LEAN 7P synergy)."""

    def __init__(self, dev: torch.device, graphs: Dict[str, Any]):
        self.dev = dev
        self.cache = pickle.load(open(SCR / "expA_9p_scores_cache.pkl", "rb"))
        self.panel = self.cache["panel"]
        unk = FPNET_ADDUCT_IX.get("<unk>", 0)
        self.flat_groups, self.flat_meta, self.cand_ks, self.truth_ks = [], [], [], []
        for i, rec in enumerate(self.panel):
            sp = rec["sp"]
            mz, it = np.asarray(sp["mz"], float), np.asarray(sp["it"], float)
            ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
            mz, it = mz[ok], it[ok]
            if len(it) and it.max() > 0:
                it = it / it.max()
            prec = float(sp["prec"])
            ad = str(sp.get("adduct") or "[M+H]+")
            pol = -1.0 if "neg" in str(sp.get("mode", "")).lower() else 1.0
            ce_ev = sp.get("ce_ev")
            ce_v = float(np.mean(ce_ev)) if ce_ev else 30.0
            pm, pr, ps = prep_observed_peaks(mz, it, prec)
            cs = list(rec["cands"])
            self.cand_ks.append([Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s in cs])
            self.truth_ks.append(str(rec["ik"])[:14])
            valid_cs = [s for s in cs if s in graphs]
            if len(pm) >= 2 and len(valid_cs) >= 2:
                self.flat_groups.append([build_cand_spec_item(graphs[s], pm, pr, ps, prec, FPNET_ADDUCT_IX.get(ad, unk), ce_v, pol) for s in valid_cs])
                self.flat_meta.append((i, valid_cs))

    @torch.no_grad()
    def evaluate(self, net: IsomerCrossPhysNet) -> Tuple[float, float]:
        net.eval()
        scores = [{} for _ in range(len(self.panel))]
        for s in range(0, len(self.flat_groups), 12):
            arr = net(collate_crossphys_groups(self.flat_groups[s : s + 12], self.dev))[1].float().cpu().numpy()
            for j, (mi, sl) in enumerate(self.flat_meta[s : s + 12]):
                v = arr[j, : len(sl)]
                zn = (v - v.mean()) / max(float(v.std()), 1e-6)
                scores[mi] = {smi: float(val) for smi, val in zip(sl, zn)}

        def zvec(cs, d):
            v = np.array([float(d[s]) if (s in d and d[s] is not None and np.isfinite(float(d[s]))) else np.nan for s in cs], float)
            ok = np.isfinite(v)
            if ok.sum() < 2 or v[ok].std() < 1e-9:
                return np.zeros(len(cs))
            return np.where(ok, (v - v[ok].mean()) / v[ok].std(), 0.0)

        solo, l7p = [], []
        for i, rec in enumerate(self.panel):
            cs = list(rec["cands"])
            z_icp = zvec(cs, scores[i])
            o_s = np.argsort(-z_icp, kind="stable")
            rk_s = next((r for r, j in enumerate(o_s, 1) if self.cand_ks[i][j] == self.truth_ks[i]), 999)
            solo.append(1.0 / rk_s if rk_s <= 25 else 0.0)
            sc7 = (
                0.18 * zvec(cs, self.cache["ice"][i]) + 0.18 * zvec(cs, self.cache["gl"][i])
                + 0.14 * zvec(cs, self.cache["v10"][i]) + 0.06 * zvec(cs, self.cache["v11"][i])
                + 0.10 * zvec(cs, self.cache["c2"][i]) + 0.22 * zvec(cs, self.cache["dreams"][i])
                + 0.12 * z_icp
            )
            o7 = np.argsort(-sc7, kind="stable")
            rk7 = next((r for r, j in enumerate(o7, 1) if self.cand_ks[i][j] == self.truth_ks[i]), 999)
            l7p.append(1.0 / rk7 if rk7 <= 25 else 0.0)
        return float(np.mean(solo)), float(np.mean(l7p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2800)
    ap.add_argument("--groups-per-step", type=int, default=8)
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-gnn", type=int, default=4)
    ap.add_argument("--n-xattn", type=int, default=3)
    ap.add_argument("--dropout", type=float, default=0.14)
    ap.add_argument("--neg-frac", type=float, default=0.32)
    ap.add_argument("--ext-frac", type=float, default=0.28)
    ap.add_argument("--tsallis-q", type=float, default=0.75)
    ap.add_argument("--lr", type=float, default=4.5e-4)
    ap.add_argument("--wd", type=float, default=1.5e-2)
    ap.add_argument("--warm", type=int, default=150)
    ap.add_argument("--val-every", type=int, default=350)
    ap.add_argument("--seed", type=int, default=3051)
    ap.add_argument("--tag", default="v4_ccbync")
    ap.add_argument("--out-dir", default=str(SCR / "optA_isomer_crossphys"))
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(
        f"=== IsomerCrossPhys-v4-CCBYNC ({args.tag}, d={args.d_model}, gnn={args.n_gnn}, xattn={args.n_xattn}, "
        f"q={args.tsallis_q:.2f}, K={args.K}, ext={args.ext_frac:.2f}, steps={args.steps}, dev={dev}) ===",
        flush=True,
    )

    idx_obj = pickle.load(open(out_dir / "sf_hard_v4_ccbync_index.pkl", "rb"))
    hard_map = idx_obj["hard_map"]
    exclude_ks = set(idx_obj["exclude_ks"])
    graphs = pickle.load(open(out_dir / "sf_hard_v4_ccbync_graphs.pkl", "rb"))
    print(f"[v4-ccbync-cache] hard_map={len(hard_map):,} pos mols, slim_graphs={len(graphs):,}", flush=True)

    ev_np = ValNP150CrossPhysEval(dev, graphs)
    ev_ea = ExpACrossPhysEval(dev, graphs)
    exclude_ks |= set(ev_np.val_ks) | set(ev_ea.truth_ks)
    print(f"[Exclusion] total strictly excluded inchikey14s = {len(exclude_ks):,}", flush=True)

    sampler = CrossPhysCCBYNCSampler(
        graphs, exclude_ks=exclude_ks, seed=args.seed, neg_frac=args.neg_frac,
        ext_frac=args.ext_frac, K=args.K, hard_map=hard_map,
    )

    cfg = CrossPhysConfig(
        d_model=args.d_model, n_heads=4, n_gnn_layers=args.n_gnn,
        n_xattn_layers=args.n_xattn, n_list_layers=2, dropout=args.dropout,
        use_peak_diff_attn=False,
    )
    net = IsomerCrossPhysNet(cfg).to(dev)
    ema = copy.deepcopy(net).eval()
    for p in ema.parameters():
        p.requires_grad_(False)
    n_p = sum(p.numel() for p in net.parameters())
    print(f"[Model] IsomerCrossPhysNet params={n_p/1e6:.2f}M ({n_p*2/1e6:.1f} MB fp16)", flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.98))

    def lr_sc(s: int) -> float:
        if s < args.warm:
            return (s + 1) / max(1, args.warm)
        p = (s - args.warm) / max(1, args.steps - args.warm)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(p, 1.0)))

    best_crit, best_step = -1.0, 0
    best_path = out_dir / f"isomer_crossphys_{args.tag}_q{args.tsallis_q:.2f}_s{args.seed}_fp16.pt"
    t0 = time.time()
    acc = dict(loss=0.0, n=0)

    for step in range(args.steps):
        lr_now = args.lr * lr_sc(step)
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        grps = sampler.sample_batch_groups(args.groups_per_step)
        batch = collate_crossphys_groups(grps, dev)
        tgt = torch.zeros(len(grps), dtype=torch.long, device=dev)

        net.train()
        opt.zero_grad(set_to_none=True)
        sp, st = net(batch)
        loss = 0.30 * tsallis_ce(sp, tgt, q=args.tsallis_q) + 0.70 * tsallis_ce(st, tgt, q=args.tsallis_q)
        if not torch.isfinite(loss):
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        del batch, sp, st

        with torch.no_grad():
            dec = min(0.992, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), net.parameters()):
                pe.mul_(dec).add_(pm.detach(), alpha=1.0 - dec)

        acc["loss"] += loss.item()
        acc["n"] += 1
        del loss
        if (step + 1) % 15 == 0 and dev.type == "mps":
            torch.mps.empty_cache()

        if (step + 1) % 70 == 0:
            n = max(acc["n"], 1)
            el_t = time.time() - t0
            print(
                f"step {step+1:4d}/{args.steps} | loss={acc['loss']/n:.4f} "
                f"lr={lr_now:.2e} | {el_t:.0f}s ({(step+1)*args.groups_per_step/max(el_t,1):.1f} grps/s)",
                flush=True,
            )
            acc = dict(loss=0.0, n=0)

        if (step + 1) % args.val_every == 0 or (step + 1) == args.steps:
            r = ev_np.evaluate(ema)
            ea_s, ea_7 = ev_ea.evaluate(ema)
            if dev.type == "mps":
                torch.mps.empty_cache()
            crit = 0.15 * r["sf_all"] + 0.60 * r["best_mrr"] + 0.25 * ea_s
            tag = ""
            if crit > best_crit:
                best_crit = crit
                best_step = step + 1
                tag = " <- BEST!"
                save_crossphys_ckpt(
                    ema, best_path,
                    extra=dict(
                        tsallis_q=float(args.tsallis_q), seed=int(args.seed), step=int(best_step),
                        val=r, expA_solo=ea_s, expA_l7p=ea_7,
                        provenance="100% NIST-free train.parquet + spotless CC-BY-NC MassBank/GNPS (0 NIST, 0 extlib2, 0 holdout overlap)",
                    ),
                )
            print(
                f"  [VAL step {step+1:4d}] SF_ALL={r['sf_all']:.4f} SF_NEG={r['sf_neg']:.4f} | "
                f"v129={r['v129_base']:.4f} -> +ICPhys(w={r['best_w']:.2f})={r['best_mrr']:.4f} ({r['delta']:+.4f}) "
                f"H@1={100*r['h1']:.1f}% {r['w']}W/{r['l']}L | expA_solo={ea_s:.4f} expA_L7P={ea_7:.4f}{tag}",
                flush=True,
            )

    print(f"=== DONE in {time.time()-t0:.1f}s | best_step={best_step} -> {best_path} ({best_path.stat().st_size/1e6:.2f} MB) ===", flush=True)


if __name__ == "__main__":
    main()
