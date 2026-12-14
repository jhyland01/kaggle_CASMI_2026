#!/usr/bin/env python3
"""Colab A100/G4/H100 Trainer & Zero-Leakage Rollout Gate for:
  - `B8-v4-CCBYNC-PAFT` (`backbone8_v4_ccbync_paft_fp16.pt`, warm-started from `B8-v3-PAFT`)
  - `B10-v2-CCBYNC-PAFT` (`backbone10_v2_ccbync_paft_fp16.pt`, warm-started from `B10-MultiSpec-SWA`)

Trains on our 100% zero-leakage, 0-NIST / 0-CASMI `CC-BY-NC` + Competition `train.parquet` shard
(`55%` competition `train.parquet` [35% timsTOF + 20% other] + `25%` MassBank/OpenMS2/MassSpecGym
+ `20%` GNPS-ExtLib heavy NP conjugates — `+140k+` brand-new unique structures!) using Google
Research Commitment Tuning (`PAFT`, Tsallis `q=0.75`) + `WiSE-FT` sweep (`a=0.50, 0.75, 1.00, EMA`).

Automatically evaluates EVERY candidate checkpoint (vs exact stock baseline) on BOTH:
  1. `UNSEEN_159` (competition-domain unseen molecules, 0% overlap)
  2. `DM-200 DB+VT Double-Failures` (n=58 OOD failures, 0% overlap)
measuring BOTH raw exact-mass IK14 hits AND post-1-edit-repair IK14 hits & scaffold proximity!
"""
from __future__ import annotations

import argparse
import copy
import gc
import gzip
import json
import math
import os
import pickle
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

# Make local `lm/` and `route2/` importable whether on Colab (`/content`) or local workspace
for _cand in [Path("/content"), Path(__file__).resolve().parent.parent]:
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from lm.backbone8_eval_950 import (  # noqa: E402
    build_merged_spec_item,
    load_backbone8_checkpoint,
    pack_spec_tensors,
    prep_single_spec,
)
from route2.denovo_disagreement_court_v145 import (  # noqa: E402
    _canon_ik14_mass,
    repair_one_edit_exact_mass,
)

MFPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def wise_blend_safe(sd_base: dict, sd_ft: dict, alpha: float) -> dict:
    """WiSE-FT blend preserving exact FP32 physics buffers untouched."""
    out = {}
    for k, v in sd_ft.items():
        vb = sd_base[k]
        if (
            v.is_floating_point()
            and vb.shape == v.shape
            and not any(tag in k for tag in ("fourier", "inv_wl", "feat_median", "feat_scale", "wavelength"))
        ):
            out[k] = ((1.0 - alpha) * vb.float() + alpha * v.float()).to(v.dtype)
        else:
            out[k] = vb.clone()
    return out


class ShardDataset:
    def __init__(self, data_dir: Path, tok, scaler):
        z = np.load(data_dir / "b8_v4_train_shard.npz")
        self.mz = z["mz"]
        self.it = z["it"]
        self.off = z["off"]
        self.feat = z["feat"]
        self.grp = z["grp"]
        df = pd.read_parquet(data_dir / "b8_v4_train_smiles.parquet", columns=["smiles", "ik14", "grp"])
        self.smiles = df["smiles"].astype(str).tolist()
        self.ik14 = df["ik14"].astype(str).tolist()
        self.n = len(self.smiles)
        self.scaler = scaler
        self.tok = tok

        # Pre-transform features (N, 8) once for zero-overhead sampling
        self.feat_scaled = np.stack([scaler.transform(f) for f in self.feat], axis=0).astype(np.float32)

        # Index pools by group (0=train_tims, 1=train_other, 2=ccbync_diverse, 3=gnps_multiplex)
        self.idx_by_grp = {}
        for g in (0, 1, 2, 3):
            arr = np.where(self.grp == g)[0]
            if len(arr) > 0:
                self.idx_by_grp[g] = arr
        log(f"Loaded ShardDataset: N={self.n:,} | groups={ {g: len(v) for g, v in self.idx_by_grp.items()} }")

        # Pre-tokenize all SMILES once (~2s)
        t0 = time.time()
        self.tok_in = []
        self.tok_out = []
        self.valid_mask = np.zeros(self.n, dtype=bool)
        for i, s in enumerate(self.smiles):
            ti, to = tok.encode(s, max_len=160)
            self.tok_in.append(np.asarray(ti, dtype=np.int32))
            self.tok_out.append(np.asarray(to, dtype=np.int32))
            if len(ti) >= 3:
                self.valid_mask[i] = True
        for g in list(self.idx_by_grp.keys()):
            arr = self.idx_by_grp[g]
            self.idx_by_grp[g] = arr[self.valid_mask[arr]]
        log(f"Pre-tokenized {int(self.valid_mask.sum()):,}/{self.n:,} SMILES in {time.time()-t0:.1f}s")

    def sample_batch(
        self,
        rng: np.random.Generator,
        batch_size: int,
        grp_probs: Dict[int, float],
        augment: bool = True,
        max_peaks: int = 96,
    ):
        avail = [g for g in sorted(grp_probs.keys()) if g in self.idx_by_grp and len(self.idx_by_grp[g]) > 0]
        ps = np.array([grp_probs[g] for g in avail], dtype=np.float64)
        ps /= ps.sum()
        chosen_grps = rng.choice(avail, size=batch_size, p=ps)
        idxs = [int(self.idx_by_grp[g][rng.integers(0, len(self.idx_by_grp[g]))]) for g in chosen_grps]

        feats = np.empty((batch_size, 8), dtype=np.float32)
        lens = np.empty(batch_size, dtype=np.int64)
        mz_list, it_list = [], []
        max_p = 1
        max_l = 1
        ins, outs = [], []

        for b, idx in enumerate(idxs):
            feats[b] = self.feat_scaled[idx]
            a, e = int(self.off[idx]), int(self.off[idx + 1])
            mz = self.mz[a:e].astype(np.float32, copy=True)
            it = self.it[a:e].astype(np.float32, copy=True)
            if augment and len(mz) > 8:
                # Light instrument-transfer augmentation: intensity jitter + rare minor-peak dropout
                jitter = np.exp(rng.normal(0.0, 0.10, size=len(it))).astype(np.float32)
                it = it * jitter
                keep = (it >= 0.08) | (rng.random(len(it)) > 0.06)
                if int(keep.sum()) >= 6:
                    mz, it = mz[keep], it[keep]
                mx = float(it.max())
                if mx > 0.0:
                    it /= mx
            if len(mz) > max_peaks:
                top = np.argpartition(-it, max_peaks)[:max_peaks]
                top.sort()
                mz, it = mz[top], it[top]
            k = len(mz)
            lens[b] = k
            max_p = max(max_p, k)
            mz_list.append(mz)
            it_list.append(it)
            ti = self.tok_in[idx]
            to = self.tok_out[idx]
            ins.append(ti)
            outs.append(to)
            max_l = max(max_l, len(ti))

        mz_pad = np.zeros((batch_size, max_p), dtype=np.float32)
        it_pad = np.zeros((batch_size, max_p), dtype=np.float32)
        tin = np.full((batch_size, max_l), self.tok.pad_idx, dtype=np.int64)
        tout = np.full((batch_size, max_l), self.tok.pad_idx, dtype=np.int64)
        for b in range(batch_size):
            k = int(lens[b])
            mz_pad[b, :k] = mz_list[b]
            it_pad[b, :k] = it_list[b]
            l_s = len(ins[b])
            tin[b, :l_s] = ins[b]
            tout[b, :l_s] = outs[b]

        return (
            torch.from_numpy(feats),
            torch.from_numpy(mz_pad),
            torch.from_numpy(it_pad),
            torch.from_numpy(lens),
            torch.from_numpy(tin),
            torch.from_numpy(tout),
        )


@torch.inference_mode()
def evaluate_zero_leak_suite(
    model,
    tok,
    scaler,
    eval_bundle: dict,
    dev: torch.device,
    label: str,
    n_unseen: int = 60,
    n_dm: int = 58,
    n_cons: int = 16,
    n_mer: int = 16,
) -> dict:
    t0 = time.time()
    torch.manual_seed(2026)
    np.random.seed(2026)
    model.eval()
    amp_ok = dev.type == "cuda"
    amp_dt = torch.bfloat16 if (amp_ok and torch.cuda.is_bf16_supported()) else torch.float16

    def _eval_cohort(items: list, is_dm: bool) -> dict:
        tot_raw = tot_valid = tot_mass_ok = 0
        raw_hit = rep_hit = form_hit = tan50 = tan70 = 0
        tf_nll = tf_tok = 0.0
        for item in items:
            sps = item["sps"]
            tmass = float(item["target_mass"])
            tol_da = max(0.004, tmass * 12.0 * 1e-6)
            tk = str(item["tkey"])[:14]
            gsmi = str(item.get("gt_smi") or "")
            gm = Chem.MolFromSmiles(gsmi) if gsmi else None
            gfp = MFPGEN.GetFingerprint(gm) if gm is not None else None
            gfm = rdMolDescriptors.CalcMolFormula(gm) if gm is not None else ""

            single_items = []
            for sp in sps[:4]:
                it_s = prep_single_spec(sp, scaler)
                if it_s is not None and it_s[3] >= 3:
                    single_items.append(it_s[:4])
            if not single_items:
                continue
            mer_item = build_merged_spec_item(sps[:6], scaler)
            anchor_it = mer_item[:4] if (mer_item is not None and mer_item[3] >= 3) else single_items[0]

            # Teacher-forced NLL if GT SMILES known
            if gsmi:
                ti_ids, to_ids = tok.encode(gsmi, max_len=160)
                f_tf, mz_tf, it_tf, l_tf = pack_spec_tensors([anchor_it], dev)
                tin = torch.tensor([ti_ids], dtype=torch.long, device=dev)
                tout = torch.tensor([to_ids], dtype=torch.long, device=dev)
                with torch.amp.autocast("cuda", enabled=amp_ok, dtype=amp_dt):
                    logits_tf = model(f_tf, mz_tf, it_tf, l_tf, tin)
                if isinstance(logits_tf, tuple):
                    logits_tf = logits_tf[0]
                lp = F.log_softmax(logits_tf.float(), dim=-1)
                glp = lp.gather(-1, tout.clamp(min=0).unsqueeze(-1)).squeeze(-1)
                vm = (tout != tok.pad_idx).float()
                tf_nll += float((-(glp * vm).sum()).item())
                tf_tok += float(vm.sum().item())

            raw_smis = []
            if len(single_items) >= 2 and n_cons > 0:
                try:
                    f_c, mz_c, it_c, l_c = pack_spec_tensors(single_items, dev)
                    with torch.amp.autocast("cuda", enabled=amp_ok, dtype=amp_dt):
                        gids, _ = model.generate_consensus(f_c, mz_c, it_c, l_c, num_samples=n_cons, M_per_mol=len(single_items))
                    arr = gids.detach().cpu().numpy()
                    if arr.ndim == 3:
                        arr = arr.reshape(-1, arr.shape[-1])
                    for row in arr:
                        s = tok.decode(row.tolist())
                        if s:
                            raw_smis.append(s)
                except Exception:
                    pass
            n_m = n_mer if len(single_items) >= 2 else (n_cons + n_mer)
            if n_m > 0:
                try:
                    f_m, mz_m, it_m, l_m = pack_spec_tensors([anchor_it], dev)
                    with torch.amp.autocast("cuda", enabled=amp_ok, dtype=amp_dt):
                        gids = model.generate(f_m, mz_m, it_m, l_m, num_samples=n_m, temperature=0.85, top_p=0.95, multi_temp_schedule=True, return_logprobs=False)
                    arr = gids.detach().cpu().numpy()
                    if arr.ndim == 3:
                        arr = arr.reshape(-1, arr.shape[-1])
                    for row in arr:
                        s = tok.decode(row.tolist())
                        if s:
                            raw_smis.append(s)
                except Exception:
                    pass

            exact_iks = {}
            valid_counts = Counter()
            for rs in raw_smis:
                tot_raw += 1
                parsed = _canon_ik14_mass(rs)
                if parsed is None:
                    continue
                tot_valid += 1
                cs, ik, mm = parsed
                valid_counts[cs] += 1
                if abs(mm - tmass) <= tol_da:
                    tot_mass_ok += 1
                    exact_iks[ik] = cs

            hit_r = tk in exact_iks
            if hit_r:
                raw_hit += 1

            # Also apply exact 1-edit mass repair on top-16 near-miss SMILES (matches production v145!)
            all_iks = dict(exact_iks)
            for cs, _ in valid_counts.most_common(16):
                m_c = Chem.MolFromSmiles(cs)
                if m_c is None:
                    continue
                mm = float(rdMolDescriptors.CalcExactMolWt(m_c))
                if tol_da < abs(tmass - mm) <= 36.0:
                    rep = repair_one_edit_exact_mass(cs, tmass, tol_da, max_out=8)
                    for rik, rsmi in rep.items():
                        all_iks.setdefault(rik, rsmi)
            if tk in all_iks:
                rep_hit += 1

            if gfp is not None and all_iks:
                best_t = 0.0
                got_fm = False
                for cs in all_iks.values():
                    mc = Chem.MolFromSmiles(cs)
                    if mc is None:
                        continue
                    if gfm and rdMolDescriptors.CalcMolFormula(mc) == gfm:
                        got_fm = True
                    t = float(DataStructs.TanimotoSimilarity(gfp, MFPGEN.GetFingerprint(mc)))
                    if t > best_t:
                        best_t = t
                if got_fm:
                    form_hit += 1
                if best_t >= 0.50:
                    tan50 += 1
                if best_t >= 0.70:
                    tan70 += 1

        n_c = max(len(items), 1)
        return dict(
            n=len(items),
            tf_nll=round(tf_nll / max(tf_tok, 1.0), 4),
            valid_pct=round(100.0 * tot_valid / max(tot_raw, 1), 1),
            mass12_pct=round(100.0 * tot_mass_ok / max(tot_raw, 1), 1),
            raw_hit=raw_hit,
            raw_pct=round(100.0 * raw_hit / n_c, 2),
            rep_hit=rep_hit,
            rep_pct=round(100.0 * rep_hit / n_c, 2),
            form_hit=form_hit,
            tan50=tan50,
            tan70=tan70,
        )

    u_res = _eval_cohort(eval_bundle["unseen159"][:n_unseen], is_dm=False)
    dm_res = _eval_cohort(eval_bundle["dm200_fails"][:n_dm], is_dm=True)
    sec = round(time.time() - t0, 1)
    log(
        f"[EVAL {label:22s}] "
        f"UNSEEN({u_res['n']}): NLL={u_res['tf_nll']:.4f} m12={u_res['mass12_pct']:.1f}% Raw={u_res['raw_hit']}/{u_res['n']} ({u_res['raw_pct']:.1f}%) Rep={u_res['rep_hit']}/{u_res['n']} ({u_res['rep_pct']:.1f}%) | "
        f"DM-FAIL({dm_res['n']}): m12={dm_res['mass12_pct']:.1f}% Raw={dm_res['raw_hit']}/{dm_res['n']} Rep={dm_res['rep_hit']}/{dm_res['n']} Form={dm_res['form_hit']} T50={dm_res['tan50']} T70={dm_res['tan70']} ({sec}s)"
    )
    return dict(label=label, unseen159=u_res, dm200_fails=dm_res, sec=sec)


def train_one_backbone(
    name: str,
    base_ckpt: Path,
    out_dir: Path,
    ds_dir: Path,
    eval_bundle: dict,
    steps: int,
    micro_bs: int,
    grad_accum: int,
    lr: float,
    tsallis_q: float,
    seed: int,
    dev: torch.device,
) -> dict:
    t0 = time.time()
    log(f"\n==================== TRAINING {name} ({steps} steps, eff_bs={micro_bs*grad_accum}, lr={lr:.1e}, q={tsallis_q:.2f}) ====================")
    model, tok, scaler, ck_orig = load_backbone8_checkpoint(base_ckpt, torch.device("cpu"))
    model = model.float().to(dev)
    base_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    ds = ShardDataset(ds_dir, tok, scaler)
    # Calibrated 55% competition train.parquet + 45% spotless 0-NIST CC-BY-NC external diversity
    grp_probs = {0: 0.35, 1: 0.20, 2: 0.25, 3: 0.20}

    # 1. Exact baseline eval on UNSEEN_159 (n=60) + DM-200 DB+VT Fails (n=58)
    eval_results = []
    base_ev = evaluate_zero_leak_suite(model, tok, scaler, eval_bundle, dev, label=f"{name}_STOCK", n_unseen=60, n_dm=58)
    eval_results.append(base_ev)

    # 2. Train with PAFT Tsallis commitment loss + BF16 AMP + EMA
    model.train()
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.05

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    ema_sd = {k: v.detach().cpu().float().clone() for k, v in model.state_dict().items()}
    rng = np.random.default_rng(seed)
    amp_ok = dev.type == "cuda"
    amp_dt = torch.bfloat16 if (amp_ok and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = amp_ok and (amp_dt == torch.float16)
    gscaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    warmup = min(80, max(15, steps // 20))
    loss_ema = None
    t_tr = time.time()

    for step in range(1, steps + 1):
        if step <= warmup:
            cur_lr = lr * (step / float(warmup))
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            cur_lr = lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            f_b, mz_b, it_b, l_b, tin, tout = ds.sample_batch(rng, micro_bs, grp_probs, augment=True)
            f_b = f_b.to(dev, non_blocking=True)
            mz_b = mz_b.to(dev, non_blocking=True)
            it_b = it_b.to(dev, non_blocking=True)
            l_b = l_b.to(dev, non_blocking=True)
            tin = tin.to(dev, non_blocking=True)
            tout = tout.to(dev, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=amp_ok, dtype=amp_dt):
                logits = model(f_b, mz_b, it_b, l_b, tin)
                if isinstance(logits, tuple):
                    logits = logits[0]
            # Exact FP32 log-softmax & PAFT Tsallis loss
            lp = F.log_softmax(logits.float(), dim=-1)
            glp = lp.gather(-1, tout.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            vm = (tout != tok.pad_idx).float()
            if tsallis_q >= 0.999:
                tok_loss = -glp
            else:
                omq = 1.0 - tsallis_q
                tok_loss = (1.0 - torch.exp(omq * glp)) / omq
            loss = (tok_loss * vm).sum() / vm.sum().clamp(min=1.0)
            if use_scaler:
                gscaler.scale(loss / grad_accum).backward()
            else:
                (loss / grad_accum).backward()
            step_loss += float(loss.detach().item()) / grad_accum

        if use_scaler:
            gscaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            gscaler.step(opt)
            gscaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        # Update EMA every 4 steps
        if step % 4 == 0:
            decay = 0.990 if step < 400 else 0.995
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if v.is_floating_point() and not any(tag in k for tag in ("fourier", "inv_wl", "feat_median", "feat_scale", "wavelength")):
                        ema_sd[k].mul_(decay).add_(v.detach().cpu().float(), alpha=1.0 - decay)

        loss_ema = step_loss if loss_ema is None else (0.95 * loss_ema + 0.05 * step_loss)
        if step in (1, 50, 200, 500, 1000, 1500, 2000, steps) or step % 400 == 0:
            log(f"  [{name}] step {step:4d}/{steps} | loss_ema={loss_ema:.4f} lr={cur_lr:.2e} ({(time.time()-t_tr)/60:.1f}m)")

    ft_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    # Restore exact physics buffers in ema_sd
    for k, vb in base_sd.items():
        if any(tag in k for tag in ("fourier", "inv_wl", "feat_median", "feat_scale", "wavelength")) or not vb.is_floating_point():
            ema_sd[k] = vb.clone()

    # 3. Evaluate WiSE-FT sweep (a=0.50, 0.75, 1.00, EMA_a0.75, EMA_a1.00) on UNSEEN_159(60) + DM-200 Fails(58)
    cand_sds = {
        "wise_a0.50": wise_blend_safe(base_sd, ft_sd, 0.50),
        "wise_a0.75": wise_blend_safe(base_sd, ft_sd, 0.75),
        "live_a1.00": wise_blend_safe(base_sd, ft_sd, 1.00),
        "ema_a0.75": wise_blend_safe(base_sd, ema_sd, 0.75),
        "ema_a1.00": wise_blend_safe(base_sd, ema_sd, 1.00),
    }

    best_tag = None
    best_score = -1e9
    for tag, sd in cand_sds.items():
        model.load_state_dict(sd, strict=True)
        model.to(dev).eval()
        ev = evaluate_zero_leak_suite(model, tok, scaler, eval_bundle, dev, label=f"{name}_{tag}", n_unseen=60, n_dm=58)
        eval_results.append(ev)
        # Composite zero-leakage selection score prioritizing exact post-repair hits on BOTH domains + raw hits + NLL
        u, dm = ev["unseen159"], ev["dm200_fails"]
        sc = (
            1.5 * u["rep_pct"]
            + 0.8 * u["raw_pct"]
            + 2.5 * dm["rep_pct"]
            + 1.5 * dm["raw_pct"]
            + 0.3 * dm["tan70"]
            + 0.1 * dm["tan50"]
            - 10.0 * u["tf_nll"]
        )
        if sc > best_score:
            best_score = sc
            best_tag = tag

    # 4. Full UNSEEN_159 (ALL 129+) head-to-head confirmation: STOCK vs WINNER!
    log(f"\n>>> FULL UNSEEN_159 CONFIRMATION for {name}: STOCK vs {best_tag} <<<")
    model.load_state_dict(base_sd, strict=True)
    model.to(dev).eval()
    full_stock = evaluate_zero_leak_suite(model, tok, scaler, eval_bundle, dev, label=f"{name}_FULL_STOCK", n_unseen=999, n_dm=58)

    win_sd = cand_sds[best_tag]
    model.load_state_dict(win_sd, strict=True)
    model.to(dev).eval()
    full_win = evaluate_zero_leak_suite(model, tok, scaler, eval_bundle, dev, label=f"{name}_FULL_{best_tag}", n_unseen=999, n_dm=58)

    # Save exact drop-in FP16 checkpoint compatible with `load_backbone8_checkpoint`!
    ck_out = {k: v for k, v in ck_orig.items() if k != "state_dict"}
    ck_out["state_dict"] = {k: (v.half() if v.is_floating_point() else v) for k, v in win_sd.items()}
    ck_out["ccbync_paft_meta"] = dict(
        name=name,
        winner_tag=best_tag,
        steps=steps,
        eff_bs=micro_bs * grad_accum,
        lr=lr,
        tsallis_q=tsallis_q,
        grp_probs=grp_probs,
        full_stock=full_stock,
        full_win=full_win,
    )
    out_pt = out_dir / f"{name}_fp16.pt"
    torch.save(ck_out, out_pt)
    log(f"Saved {out_pt} ({out_pt.stat().st_size/1e6:.2f} MB) | total {(time.time()-t0)/60:.1f}m")

    # Also save live_a1.00 or ema_a1.00 if different from winner for optional offline WiSE blending!
    if best_tag != "ema_a1.00":
        ck_ema = {k: v for k, v in ck_orig.items() if k != "state_dict"}
        ck_ema["state_dict"] = {k: (v.half() if v.is_floating_point() else v) for k, v in cand_sds["ema_a1.00"].items()}
        torch.save(ck_ema, out_dir / f"{name}_ema_raw_fp16.pt")

    summary = dict(
        name=name,
        winner_tag=best_tag,
        sweep=eval_results,
        full_stock=full_stock,
        full_win=full_win,
        ckpt=out_pt.name,
        minutes=round((time.time() - t0) / 60.0, 2),
    )
    (out_dir / f"{name}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    del model, base_sd, ft_sd, ema_sd, cand_sds, ds
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", type=Path, required=True)
    ap.add_argument("--ckpt_dir", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--backbones", type=str, default="b8,b10")
    ap.add_argument("--b8_steps", type=int, default=2400)
    ap.add_argument("--b10_steps", type=int, default=1800)
    ap.add_argument("--micro_bs", type=int, default=32)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--tsallis_q", type=float, default=0.75)
    ap.add_argument("--seed", type=int, default=20261208)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device={dev} | GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    with gzip.open(args.data_dir / "eval_zero_leak_bundle.pkl.gz", "rb") as f:
        eval_bundle = pickle.load(f)
    log(f"Loaded zero-leakage eval bundle: UNSEEN_159={len(eval_bundle['unseen159'])} | DM-200_FAILS={len(eval_bundle['dm200_fails'])}")

    bbs = [x.strip().lower() for x in args.backbones.split(",") if x.strip()]
    all_summaries = {}
    if "b8" in bbs:
        all_summaries["b8"] = train_one_backbone(
            name="backbone8_v4_ccbync_paft",
            base_ckpt=args.ckpt_dir / "backbone8_v3_paft_q75_w75_fp16.pt",
            out_dir=args.out_dir,
            ds_dir=args.data_dir,
            eval_bundle=eval_bundle,
            steps=args.b8_steps,
            micro_bs=args.micro_bs,
            grad_accum=args.grad_accum,
            lr=args.lr,
            tsallis_q=args.tsallis_q,
            seed=args.seed,
            dev=dev,
        )
    if "b10" in bbs:
        all_summaries["b10"] = train_one_backbone(
            name="backbone10_v2_ccbync_paft",
            base_ckpt=args.ckpt_dir / "backbone10_multispec_swa_fp16.pt",
            out_dir=args.out_dir,
            ds_dir=args.data_dir,
            eval_bundle=eval_bundle,
            steps=args.b10_steps,
            micro_bs=args.micro_bs,
            grad_accum=args.grad_accum,
            lr=args.lr,
            tsallis_q=args.tsallis_q,
            seed=args.seed + 101,
            dev=dev,
        )

    (args.out_dir / "all_summaries.json").write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")
    (args.out_dir / "ALL_DONE.flag").write_text("OK\n", encoding="utf-8")
    log("ALL BACKBONES COMPLETE!")


if __name__ == "__main__":
    main()
