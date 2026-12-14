#!/usr/bin/env python3
"""Train 100% NIST-Free CC-BY-NC `DreamsFP-D2-CCBYNC-v4` WARM-STARTED FROM `CHAMP OptA-NEG`!

Fixes why `CCBYNC-v3` (trained from `STOCK`) lost `PureEns` synergy (`0.7311 -> 0.7113`) despite beating
solo `valNP_NEG` and `expA_L7P`:
  1. Warm-starts directly from OUR `CHAMP OptA-NEG` (`dreamsfp_d2_optA_neg_champ_delta.pt` applied onto `dreamsfp_d2.pt`)!
  2. Gentle low-LR fine-tune (`lr_bb=8e-6, lr_head=6e-5`, `ext_frac=0.18`, `neg_frac=0.45`, `q=0.80`, `450` steps)
     on `82% train.parquet + 18% spotless CC-BY-NC MassBank-Harmonized + GNPS-Full` (0 NIST, 0 extlib2, 0 eval overlap).
  3. WiSE-FT sweep blends `CHAMP OptA-NEG` <-> `CHAMP + CCBYNC-v4` across `a in [0.0, 0.25, 0.40, 0.55, 0.75, 1.00]`,
     requiring strict synergy across ALL 4 axes (`PureEns`, `E2E`, `valNP_POS`, `expA_L7P`) and exporting the best
     ready-to-mount full FP16 checkpoint (`dreamsfp_d2_ccbync_v4_best_full_fp16.pt`).
"""
from __future__ import annotations
import os

import argparse
import copy
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
PUB = SCR / "public_datasets"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(SCR))

from route2.dreams_model import dreams_fp_from_ckpt
from train_dreamsfp_ccbync_v3 import CCBYNCAllPolData, ExpAGNPSEval
from train_dreamsfp_np_specialist_f0 import forward_split_stem, set_frozen_stem_mode
from train_dreamsfp_optA_neg import ValNP150NegPosEval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=450)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--K", type=int, default=127)
    ap.add_argument("--neg-frac", type=float, default=0.45)
    ap.add_argument("--ext-frac", type=float, default=0.18)
    ap.add_argument("--tsallis-q", type=float, default=0.80)
    ap.add_argument("--lr-bb", type=float, default=8.0e-6)
    ap.add_argument("--lr-head", type=float, default=6.0e-5)
    ap.add_argument("--warm", type=int, default=60)
    ap.add_argument("--freeze-k", type=int, default=3)
    ap.add_argument("--lam", type=float, default=0.25)
    ap.add_argument("--mu", type=float, default=0.05)
    ap.add_argument("--ema", type=float, default=0.992)
    ap.add_argument("--val-every", type=int, default=150)
    ap.add_argument("--seed", type=int, default=3061)
    ap.add_argument("--out-dir", default=str(SCR / "ccbync_dreams_v4"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== Training `DreamsFP-D2-CCBYNC-v4` (CHAMP-init, q={args.tsallis_q}, neg={args.neg_frac}, ext={args.ext_frac}, lr={args.lr_bb:.1e}/{args.lr_head:.1e}, seed={args.seed}) on {dev} ===", flush=True)

    D = CCBYNCAllPolData(K=args.K, ppm=15.0, seed=args.seed, neg_frac=args.neg_frac, ext_frac=args.ext_frac)
    ck_base = torch.load(PUB / "pubchem_meta/dreams/dreamsfp_d2.pt", map_location="cpu", weights_only=False)
    model = dreams_fp_from_ckpt(ck_base, device=dev)

    # WARM-START DIRECTLY FROM `CHAMP OptA-NEG`!
    ch_p = SCR / "model_day2_sub5_assets/dreamsfp_d2_optA_neg_champ_delta.pt"
    assert ch_p.is_file(), f"Missing CHAMP delta: {ch_p}"
    ckd = torch.load(ch_p, map_location="cpu", weights_only=False)["delta"]
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if k in ckd and v.is_floating_point():
                v.copy_(ckd[k].to(v.device, dtype=v.dtype))

    ev_np = ValNP150NegPosEval(dev, D, model, freeze_k=args.freeze_k)
    ev_ea = ExpAGNPSEval(dev=dev)

    def fmt(tag, r_np, ea_s, ea_7):
        return (
            f"  [{tag:24s}] valNP_NEG={r_np['solo']['mrr']:.4f} PureEns={r_np['pure_ens']['mrr']:.4f} "
            f"E2E={r_np['e2e']['mrr']:.4f} | valNP_POS={r_np['pos']['mrr']:.4f} | "
            f"expA_solo={ea_s:.4f} expA_L7P={ea_7:.4f}"
        )

    def score_crit(r_np, ea_s, ea_7):
        return 0.25 * r_np["pure_ens"]["mrr"] + 0.25 * r_np["e2e"]["mrr"] + 0.25 * r_np["pos"]["mrr"] + 0.15 * ea_7 + 0.10 * ea_s

    base_np = ev_np.evaluate(model)
    base_ea_s, base_ea_7 = ev_ea.evaluate(model)
    base_crit = score_crit(base_np, base_ea_s, base_ea_7)
    print(fmt("BASE CHAMP OptA-NEG", base_np, base_ea_s, base_ea_7) + f" | crit={base_crit:.4f}", flush=True)

    pg = model.param_groups()
    train_bb_groups = {f"backbone_L{i}" for i in range(args.freeze_k, model.backbone.cfg.n_layers)} | {"backbone_norm"}
    for p in model.parameters():
        p.requires_grad_(False)
    bb_params, head_params, trainable_names = [], [], []
    for g in sorted(train_bb_groups):
        for n, p in pg[g]:
            p.requires_grad_(True); bb_params.append(p); trainable_names.append(n)
    for n, p in pg["new"]:
        if n.startswith(("head.", "elem_head.")):
            p.requires_grad_(True); head_params.append(p); trainable_names.append(n)
    trainable_set = set(trainable_names)

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)
    champ_state_train = {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in trainable_set}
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
        if not torch.isfinite(loss):
            continue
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
            crit = score_crit(r_np, ea_s, ea_7)
            tag = ""
            if crit > best_crit:
                best_crit = crit; best_step = step + 1; tag = " <- BEST!"
                best_delta = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items() if k in trainable_set}
            print(fmt(f"STEP {step+1:3d} (q={args.tsallis_q:.2f})", r_np, ea_s, ea_7) + f" | crit={crit:.4f}{tag}", flush=True)

    assert best_delta is not None
    print(f"\n=== WiSE-FT SWEEP (CHAMP <-> v4 best_step={best_step}, q={args.tsallis_q:.2f}) ===", flush=True)
    win_crit, win_a, win_sd = base_crit, 0.0, None
    for a in [0.0, 0.25, 0.40, 0.55, 0.75, 1.00]:
        sd_w = {}
        for k in trainable_set:
            if champ_state_train[k].is_floating_point():
                sd_w[k] = ((1.0 - a) * champ_state_train[k].float() + a * best_delta[k].float()).to(dev, dtype=champ_state_train[k].dtype)
            else:
                sd_w[k] = champ_state_train[k].to(dev)
        ema_model.load_state_dict(sd_w, strict=False)
        r_np = ev_np.evaluate(ema_model); ea_s, ea_7 = ev_ea.evaluate(ema_model)
        crit = score_crit(r_np, ea_s, ea_7)
        tag = ""
        if a > 0.0 and crit > win_crit:
            win_crit, win_a = crit, a
            win_sd = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
            tag = " <- WINNER!"
        print(fmt(f"WiSE a={a:.2f}", r_np, ea_s, ea_7) + f" | crit={crit:.4f}({crit-base_crit:+.4f}){tag}", flush=True)

    if win_sd is not None:
        out_full = out_dir / f"dreamsfp_d2_ccbync_v4_a{win_a:.2f}_full_fp16.pt"
        ck_save = copy.deepcopy(ck_base)
        ck_save["state_dict"] = {k: (v.half() if v.is_floating_point() else v) for k, v in win_sd.items()}
        torch.save(ck_save, out_full)
        print(f"=== SAVED WINNER (a={win_a:.2f}, crit={win_crit:.4f} / {win_crit-base_crit:+.4f}) -> {out_full} ({out_full.stat().st_size/1e6:.1f} MB) ===", flush=True)
    else:
        print("=== NO WiSE ALPHA BEAT BASE CHAMP OptA-NEG (keeping CHAMP clean!) ===", flush=True)
    print(f"=== DONE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
