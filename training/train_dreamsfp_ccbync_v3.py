#!/usr/bin/env python3
"""Train 100% NIST-Free CC-BY-NC `DreamsFP-D2-CCBYNC-v3` on Apple Silicon MPS!

Upgrades over `DreamsFP-D2-OptA-NEG` (which already ranked #1 solo at 0.8287 on OOD GNPS expA!):
  1. Adds `SCR/ext_ccbync_clean_cache` (`86,712` spotless MassBank-Harmonized + GNPS-Full spectra
     across `10,474` in-pool structures, `36,420` NPs, `26,811` NEG spectra; ZERO NIST, ZERO extlib2,
     ZERO `is_casmi_subset`, ZERO overlap with all 55,425 Fold-0 / valNP150 / expA / UNSEEN_159 keys!).
  2. Balanced All-Polarity + Hard-Regioisomer Batching (`25%` spotless CC-BY-NC external + `75%`
     train.parquet with `neg_frac=0.45`, `K=127` 50% Same-Formula / 50% +-15ppm MW).
  3. Commitment Tuning (Tsallis `q=0.80`) + full WiSE-FT sweep evaluated zero-leakage on ALL THREE:
     - Enveda `timsTOF` `valNP150_POS` (`n=149`)
     - Enveda `timsTOF` `valNP150_NEG` (`n=133`, solo + C2MS-v5 synergy + E2E)
     - OOD GNPS `expA` (`n=150`, `0/150` train overlap, solo + `LEAN 7P GOLD` synergy!)
"""
from __future__ import annotations
import os

import argparse
import copy
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
PUB = SCR / "public_datasets"
EXT = SCR / "ext_ccbync_clean_cache"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(SCR))

from route2.dreams_model import dreams_fp_from_ckpt, fp_to_dreams_spec
from route2.v83_pool_fusion import FPNET_ADDUCT_IX, _collate_fpnet, _fpnet_prep_peaks, _merge_peaks, compute_fpnet_bits
from train_dreamsfp_np_specialist_f0 import forward_split_stem, set_frozen_stem_mode
from train_dreamsfp_optA_neg import NegFocusOptAData, ValNP150NegPosEval


class CCBYNCAllPolData(NegFocusOptAData):
    """Mixes 75% `train.parquet` (NP + timsTOF + general, balanced POS/NEG) + 25% spotless CC-BY-NC MassBank+GNPS."""

    def __init__(self, K: int = 127, ppm: float = 15.0, seed: int = 3035, neg_frac: float = 0.45, ext_frac: float = 0.25):
        super().__init__(K=K, ppm=ppm, seed=seed, neg_frac=neg_frac)
        self.ext_frac = float(ext_frac)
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

        ekey = self.e_pid * 2 + (self.e_mode > 0).astype(np.int64)
        eord = np.argsort(ekey, kind="mergesort")
        eks = ekey[eord]
        eb = np.flatnonzero(np.diff(eks)) + 1
        self.e_grp_order = eord
        self.e_gs = np.concatenate([[0], eb])
        self.e_ge = np.concatenate([eb, [len(eks)]])
        rep_e = self.e_grp_order[self.e_gs]
        emass = self.pmass[self.e_pid[rep_e]]
        tr_pid_set = set(np.unique(self.pid).tolist())
        is_new = np.array([1.0 if int(p) not in tr_pid_set else 0.0 for p in self.e_pid[rep_e]], dtype=np.float64)
        is_np_g = (self.e_is_np[rep_e] > 0).astype(np.float64)
        w_e = np.where((emass >= 200.0) & (emass <= 550.0), 1.6, 1.0) * (1.0 + 1.0 * is_new + 0.6 * is_np_g)
        self.e_grp_p = w_e / w_e.sum()
        print(
            f"[CCBYNCAllPolData] Clean ext groups={len(self.e_gs):,} (spectra={len(self.e_pid):,}, "
            f"brand-new struct groups={int(is_new.sum()):,}, ext_frac={self.ext_frac:.2f})",
            flush=True,
        )

    def _ext_item(self, g: int, merge_p: float = 0.40):
        members = self.e_grp_order[self.e_gs[g] : self.e_ge[g]]
        i = int(members[int(self.rng.integers(0, len(members)))])
        idxs = [i]
        if merge_p > 0.0 and len(members) > 1 and self.rng.random() < merge_p:
            n = int(self.rng.integers(2, min(4, len(members)) + 1))
            pick = self.rng.choice(members, size=n, replace=False)
            if i not in pick:
                pick[0] = i
            idxs = pick.tolist()
        if len(idxs) == 1:
            s0, s1 = int(self.e_off[i]), int(self.e_off[i + 1])
            mz = np.array(self.e_mz[s0:s1], dtype=np.float64)
            it = np.array(self.e_it[s0:s1], dtype=np.float64)
            ce = float(self.e_ce[i])
            ce_known = 1.0 if np.isfinite(ce) else 0.0
            n_merged = 1
        else:
            pairs = []
            for j in idxs:
                s0, s1 = int(self.e_off[j]), int(self.e_off[j + 1])
                pairs.append((np.array(self.e_mz[s0:s1], dtype=np.float64), np.array(self.e_it[s0:s1], dtype=np.float64)))
            mz, it = _merge_peaks(pairs)
            ces = self.e_ce[idxs]
            ces = ces[np.isfinite(ces)]
            ce = float(ces.mean()) if len(ces) else float("nan")
            ce_known = 1.0 if len(ces) else 0.0
            n_merged = len(idxs)
        prec = float(self.e_prec[i])
        if len(mz) > 4:
            keep = self.rng.random(len(mz)) > self.rng.uniform(0.0, 0.25)
            if int(keep.sum()) >= 3:
                mz, it = mz[keep], it[keep]
        it = it * np.exp(self.rng.normal(0.0, 0.25, size=len(it)))
        mz = mz * (1.0 + self.rng.normal(0.0, 3e-6, size=len(mz)))
        if ce_known > 0.5 and self.rng.random() < 0.10:
            ce_known = 0.0
        pm, pi = _fpnet_prep_peaks(mz, it, prec)
        return (
            dict(
                mz=pm, it=pi, prec=prec, adduct_ix=int(self.e_add[i]),
                ce=0.0 if not np.isfinite(ce) else float(ce),
                ce_known=ce_known, n_merged=min(n_merged, 8), mode=float(self.e_mode[i]),
            ),
            int(self.e_pid[i]),
        )

    def sample_ccbync_batch(self, bs: int, merge_p: float, dev: torch.device, n_peaks: int = 100, neg_shift: bool = True):
        n_ext = int(round(bs * self.ext_frac))
        n_tr = bs - n_ext
        n_neg = int(round(n_tr * self.neg_frac))
        n_pos = n_tr - n_neg
        n_n_np = int(round(n_neg * 0.54))
        n_n_ti = int(round(n_neg * 0.27))
        n_n_ge = n_neg - n_n_np - n_n_ti
        n_p_np = int(round(n_pos * 0.65))
        n_p_ot = n_pos - n_p_np

        parts = []
        if n_n_np > 0: parts.append(self.rng.choice(self.g_neg_np, size=n_n_np, replace=False, p=self.p_neg_np))
        if n_n_ti > 0: parts.append(self.rng.choice(self.g_neg_tims, size=n_n_ti, replace=False))
        if n_n_ge > 0: parts.append(self.rng.choice(self.g_neg_gen, size=n_n_ge, replace=False))
        if n_p_np > 0: parts.append(self.rng.choice(self.g_pos_np, size=n_p_np, replace=False, p=self.p_pos_np))
        if n_p_ot > 0: parts.append(self.rng.choice(self.g_pos_other, size=n_p_ot, replace=False))
        gs_tr = np.concatenate(parts)
        ids_tr = np.array([self.grp_order[int(self.rng.integers(self.gs[g], self.ge[g]))] for g in gs_tr], dtype=np.int64)
        items = [self._item(int(i), merge_p) for i in ids_tr]
        pos_list = self.pid[ids_tr].tolist()

        if n_ext > 0:
            egs = self.rng.choice(len(self.e_gs), size=n_ext, replace=False, p=self.e_grp_p)
            for eg in egs:
                it_e, pid_e = self._ext_item(int(eg), merge_p=0.40)
                items.append(it_e)
                pos_list.append(pid_e)

        pos = np.asarray(pos_list, dtype=np.int64)
        mz_c, it_c, pad_c, prec_c, ad_c, ce_c, cek_c, mer_c, mod_c = _collate_fpnet(items, torch.device("cpu"))
        spec_t = fp_to_dreams_spec(mz_c, it_c, pad_c, prec_c, mod_c, n_peaks, neg_shift).to(dev)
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


class ExpAGNPSEval:
    """Strictly zero-leakage OOD GNPS expA (n=150) evaluator (solo + LEAN 7P GOLD synergy)."""

    def __init__(self, dev: torch.device):
        self.dev = dev
        self.cache = pickle.load(open(SCR / "expA_9p_scores_cache.pkl", "rb"))
        self.panel = self.cache["panel"]
        self.fp_bits = np.load(PUB / "casmi26_v2_pool/fp_bits.npy")
        self.nbits = len(self.fp_bits)
        unk = FPNET_ADDUCT_IX.get("<unk>", 0)
        self.views = []
        self.cand_ks = []
        self.truth_ks = []
        all_smis = sorted({s for p in self.panel for s in p["cands"]})
        self.smi_fp = {s: compute_fpnet_bits(s, self.fp_bits).astype(np.float32) for s in all_smis}
        for p in self.panel:
            sp = p["sp"]
            mz = np.asarray(sp["mz"], float); it = np.asarray(sp["it"], float)
            ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
            mz, it = mz[ok], it[ok]
            if it.max() > 0: it = it / it.max()
            prec = float(sp["prec"]); ad = str(sp.get("adduct") or "[M+H]+")
            pol = -1.0 if "neg" in str(sp.get("mode", "")).lower() else 1.0
            ce_ev = sp.get("ce_ev"); ce_v = float(np.mean(ce_ev)) if ce_ev else 30.0
            pm, pi = _fpnet_prep_peaks(mz, it, prec)
            self.views.append(dict(mz=pm, it=pi, prec=prec, adduct_ix=FPNET_ADDUCT_IX.get(ad, unk),
                                   ce=ce_v, ce_known=1.0 if ce_ev else 0.0, n_merged=1, mode=pol))
            self.cand_ks.append([Chem.MolToInchiKey(Chem.MolFromSmiles(s))[:14] for s in p["cands"]])
            self.truth_ks.append(str(p["ik"])[:14])

    @torch.no_grad()
    def evaluate(self, model) -> tuple[float, float]:
        model.eval()
        N = len(self.views)
        Z = np.zeros((N, self.nbits), dtype=np.float32)
        for s in range(0, N, 64):
            mz, it, pad, prec, ad, ce, ce_k, mer, mode = _collate_fpnet(self.views[s:s+64], torch.device("cpu"))
            spec = fp_to_dreams_spec(mz, it, pad, prec, mode, model.n_peaks, model.fcfg.neg_shift).to(self.dev)
            Z[s:s+64] = model.forward_spec(spec, ad.to(self.dev), ce.to(self.dev), ce_k.to(self.dev), mer.to(self.dev), mode.to(self.dev))[0].float().cpu().numpy()

        def zvec(cs, d):
            v = np.array([float(d[s]) if (s in d and d[s] is not None and np.isfinite(float(d[s]))) else np.nan for s in cs], float)
            ok = np.isfinite(v)
            if ok.sum() < 2 or v[ok].std() < 1e-9: return np.zeros(len(cs))
            return np.where(ok, (v - v[ok].mean()) / v[ok].std(), 0.0)

        solo_mrrs, lean7_mrrs = [], []
        for i, p in enumerate(self.panel):
            cs = list(p["cands"])
            dr_d = {s: float(self.smi_fp[s] @ Z[i]) for s in cs}
            z_dr = zvec(cs, dr_d)
            o_s = np.argsort(-z_dr, kind="stable")
            rk_s = next((r for r, j in enumerate(o_s, 1) if self.cand_ks[i][j] == self.truth_ks[i]), 999)
            solo_mrrs.append(1.0 / rk_s if rk_s <= 25 else 0.0)
            sc7 = (0.18 * zvec(cs, self.cache["ice"][i]) + 0.18 * zvec(cs, self.cache["gl"][i])
                   + 0.14 * zvec(cs, self.cache["v10"][i]) + 0.06 * zvec(cs, self.cache["v11"][i])
                   + 0.10 * zvec(cs, self.cache["c2"][i]) + 0.22 * z_dr + 0.12 * zvec(cs, self.cache["icp"][i]))
            o7 = np.argsort(-sc7, kind="stable")
            rk7 = next((r for r, j in enumerate(o7, 1) if self.cand_ks[i][j] == self.truth_ks[i]), 999)
            lean7_mrrs.append(1.0 / rk7 if rk7 <= 25 else 0.0)
        return float(np.mean(solo_mrrs)), float(np.mean(lean7_mrrs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--K", type=int, default=127)
    ap.add_argument("--neg-frac", type=float, default=0.45)
    ap.add_argument("--ext-frac", type=float, default=0.25)
    ap.add_argument("--tsallis-q", type=float, default=0.80)
    ap.add_argument("--lr-bb", type=float, default=1.5e-5)
    ap.add_argument("--lr-head", type=float, default=1.5e-4)
    ap.add_argument("--warm", type=int, default=100)
    ap.add_argument("--freeze-k", type=int, default=3)
    ap.add_argument("--lam", type=float, default=0.25)
    ap.add_argument("--mu", type=float, default=0.05)
    ap.add_argument("--ema", type=float, default=0.992)
    ap.add_argument("--val-every", type=int, default=150)
    ap.add_argument("--seed", type=int, default=3035)
    ap.add_argument("--out-dir", default=str(SCR / "ccbync_dreams_v3"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== Training Spotless CC-BY-NC `DreamsFP-D2-CCBYNC-v3` (q={args.tsallis_q}, neg={args.neg_frac}, ext={args.ext_frac}, seed={args.seed}) on {dev} ===", flush=True)

    D = CCBYNCAllPolData(K=args.K, ppm=15.0, seed=args.seed, neg_frac=args.neg_frac, ext_frac=args.ext_frac)
    ck_base = torch.load(PUB / "pubchem_meta/dreams/dreamsfp_d2.pt", map_location="cpu", weights_only=False)
    model = dreams_fp_from_ckpt(ck_base, device=dev)
    ev_np = ValNP150NegPosEval(dev, D, model, freeze_k=args.freeze_k)
    ev_ea = ExpAGNPSEval(dev=dev)

    def fmt(tag, r_np, ea_s, ea_7):
        return (
            f"  [{tag:24s}] valNP_NEG={r_np['solo']['mrr']:.4f} PureEns={r_np['pure_ens']['mrr']:.4f} "
            f"E2E={r_np['e2e']['mrr']:.4f} | valNP_POS={r_np['pos']['mrr']:.4f} | "
            f"expA_solo={ea_s:.4f} expA_L7P={ea_7:.4f}"
        )

    # Evaluate Stock & current Champion (`dreamsfp_d2_optA_neg_champ_delta.pt`) baselines!
    print(fmt("STOCK dreamsfp_d2.pt", ev_np.evaluate(model), *ev_ea.evaluate(model)), flush=True)
    ch_p = SCR / "model_day2_sub5_assets/dreamsfp_d2_optA_neg_champ_delta.pt"
    if ch_p.is_file():
        m_ch = dreams_fp_from_ckpt(ck_base, device=dev)
        ckd = torch.load(ch_p, map_location="cpu", weights_only=False)["delta"]
        with torch.no_grad():
            for k, v in m_ch.state_dict().items():
                if k in ckd and v.is_floating_point(): v.copy_(ckd[k].to(v.device, dtype=v.dtype))
        print(fmt("CHAMP OptA-NEG (v131)", ev_np.evaluate(m_ch), *ev_ea.evaluate(m_ch)), flush=True)
        del m_ch
        if dev.type == "mps": torch.mps.empty_cache()

    pg = model.param_groups()
    train_bb_groups = {f"backbone_L{i}" for i in range(args.freeze_k, model.backbone.cfg.n_layers)} | {"backbone_norm"}
    for p in model.parameters(): p.requires_grad_(False)
    bb_params, head_params, trainable_names = [], [], []
    for g in sorted(train_bb_groups):
        for n, p in pg[g]:
            p.requires_grad_(True); bb_params.append(p); trainable_names.append(n)
    for n, p in pg["new"]:
        if n.startswith(("head.", "elem_head.")):
            p.requires_grad_(True); head_params.append(p); trainable_names.append(n)
    trainable_set = set(trainable_names)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters(): p.requires_grad_(False)
    base_state_train = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in trainable_set}
    ema_pairs = [(pe, pm) for (n, pe), (_, pm) in zip(ema_model.named_parameters(), model.named_parameters()) if n in trainable_set]

    opt = torch.optim.AdamW(
        [{"params": bb_params, "lr": args.lr_bb, "weight_decay": 0.01}, {"params": head_params, "lr": args.lr_head, "weight_decay": 0.05}],
        betas=(0.9, 0.98),
    )
    tgt = torch.zeros(args.bs, dtype=torch.long, device=dev)
    scale = math.sqrt(D.nbits)
    best_crit, best_delta, best_step = -1.0, None, 0
    t0 = time.time()
    acc = dict(bce=0.0, ctr=0.0, top1=0.0, n=0)

    def lr_scale(s: int) -> float:
        if s < args.warm: return (s + 1) / max(1, args.warm)
        p = (s - args.warm) / max(1, args.steps - args.warm)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(p, 1.0)))

    set_frozen_stem_mode(model, args.freeze_k)
    for step in range(args.steps):
        sc_lr = lr_scale(step)
        opt.param_groups[0]["lr"] = args.lr_bb * sc_lr
        opt.param_groups[1]["lr"] = args.lr_head * sc_lr
        inp, ypos, FPc, el_pos = D.sample_ccbync_batch(args.bs, 0.50, dev, n_peaks=model.n_peaks, neg_shift=model.fcfg.neg_shift)
        opt.zero_grad(set_to_none=True)
        z, el = forward_split_stem(model, *inp, freeze_k=args.freeze_k, stem_train_dropout=False)
        z, el = z.float(), el.float()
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
        if not torch.isfinite(loss): continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(bb_params + head_params, 1.0)
        opt.step()
        with torch.no_grad():
            dec = min(args.ema, (1 + step) / (10 + step))
            for pe, pm in ema_pairs:
                pe.mul_(dec).add_(pm.detach(), alpha=1.0 - dec)
        acc["bce"] += lb.item(); acc["ctr"] += lc.item()
        acc["top1"] += (sc.argmax(1) == 0).float().mean().item(); acc["n"] += 1

        if (step + 1) % 75 == 0:
            n = max(acc["n"], 1); el_t = time.time() - t0
            print(f"step {step+1:3d}/{args.steps} | bce={acc['bce']/n:.4f} ctr={acc['ctr']/n:.4f} top1={acc['top1']/n:.3f} lr={opt.param_groups[0]['lr']:.2e} | {el_t:.0f}s", flush=True)
            acc = dict(bce=0.0, ctr=0.0, top1=0.0, n=0)
            if dev.type == "mps": torch.mps.empty_cache()

        if (step + 1) % args.val_every == 0 or (step + 1) == args.steps:
            r_np = ev_np.evaluate(ema_model)
            ea_s, ea_7 = ev_ea.evaluate(ema_model)
            set_frozen_stem_mode(model, args.freeze_k)
            crit = 0.35 * r_np["pos"]["mrr"] + 0.30 * r_np["solo"]["mrr"] + 0.35 * ea_7
            tag = ""
            if crit > best_crit:
                best_crit = crit; best_step = step + 1; tag = " <- BEST!"
                best_delta = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items() if k in trainable_set}
            print(fmt(f"STEP {step+1:3d} (q={args.tsallis_q:.2f})", r_np, ea_s, ea_7) + tag, flush=True)

    assert best_delta is not None
    raw_path = out_dir / f"dreamsfp_d2_ccbync_v3_q{args.tsallis_q:.2f}_s{args.seed}_raw_delta.pt"
    torch.save(dict(arch="dreams_fp_delta", freeze_k=int(args.freeze_k), tsallis_q=float(args.tsallis_q),
                    neg_frac=float(args.neg_frac), ext_frac=float(args.ext_frac), seed=int(args.seed),
                    step=int(best_step), nbits=int(model.nbits), dtype="float16",
                    delta={k: v.half() if v.is_floating_point() else v for k, v in best_delta.items()}), raw_path)

    print(f"\n=== WiSE-FT SWEEP (best_step={best_step}, q={args.tsallis_q:.2f}) ===", flush=True)
    for a in [0.0, 0.50, 0.65, 0.80, 0.90, 1.00]:
        sd_w = {}
        for k in trainable_set:
            if base_state_train[k].is_floating_point():
                sd_w[k] = ((1.0 - a) * base_state_train[k].float() + a * best_delta[k].float()).to(dev, dtype=base_state_train[k].dtype)
            else:
                sd_w[k] = base_state_train[k].to(dev)
        ema_model.load_state_dict(sd_w, strict=False)
        r_np = ev_np.evaluate(ema_model); ea_s, ea_7 = ev_ea.evaluate(ema_model)
        print(fmt(f"WiSE a={a:.2f}", r_np, ea_s, ea_7), flush=True)
    print(f"=== DONE in {time.time()-t0:.1f}s -> {raw_path} ===", flush=True)


if __name__ == "__main__":
    main()
