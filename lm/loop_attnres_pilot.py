"""Controlled Colab A100 2-Arm Pilot: Looped Recurrent-Depth + AttnRes / InfiLoop / mHC / Ouro
for *De Novo* MS/MS-to-SMILES Structure Elucidation (`Backbone-11` Pilot).

Strictly apples-to-apples against locked `lm/dca_pilot_train.py` Track-2 (`12L Full DCA`, 1,200 steps,
`eff_bs=256`, `seed=42`, identical zero-leakage `build_shared_data_bundle`, identical `Pilot-Val` splits,
identical physics front-end with `use_kmd_vernier=False`, `use_dyn_range_peak_feats=False`):
  - Locked Anchor `12L Std (No DCA)`:  mean_nll=0.44636 | MI=0.196 | Form@1=11.25%/17.50% | MRR=0.00313
  - Locked Anchor `12L Full DCA`:      mean_nll=0.40787 | MI=0.295 | Form@1=21.25%/40.00% | MRR=0.01875

Experimental Arms:
  - Arm 1 (`loop_enc_attnres`, ~98.1M params):
      Looped (1-3-1) GyroCascade Encoder + Recycled 3-Body Edges + Sandwich RMSNorm + Zero-Init Prelude Adapter +
      InfiLoop Streaming AttnRes + Multi-Loop Deep Formula Supervision (`R_enc ~ {2,3,4,5}`) +
      10L `smiles_lm.pt` Kimi `Block-AttnRes` Decoder + Depth-Agnostic `AttnRes-SpecMem`.
  - Arm 2 (`loop_enc_dec_mhc_ouro`, ~72.6M params):
      Same Looped Encoder + DeepSeek `mHC` (`n=4` Birkhoff doubly stochastic streams, Sinkhorn `t=12`) +
      Looped (2-2-2) Decoder (warm-started from `smiles_lm.pt` `[0,1]/[4,5]/[8,9]`) + `InfiLoop` +
      Ouro Entropy-Regularized Exit Head + Multi-Loop Deep SMILES Supervision (`R_dec ~ {2,3,4}`).

Includes Zero-Retraining Test-Time Vertical Depth Scaling Sweep (`R_enc=2..8`, `(R_enc,R_dec)=(2,2)..(6,5)`).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dca_pilot_train import (  # noqa: E402
    build_shared_data_bundle,
    evaluate_nll_and_mi,
    evaluate_pure_denovo_rollouts,
    get_formula_vec,
    log,
    seed_everything,
)
from loop_attnres_model import (  # noqa: E402
    LoopAttnResSpectralSmilesTransformer,
    is_loop_router_param,
)
from s2s_train import (  # noqa: E402
    MassSpecDataset,
    S2SConfig,
    collate_spectral_batch,
)

LOCKED_ANCHORS = {
    "12L_Std_NoDCA": {
        "step300_nll": 0.49328, "step300_mi": 0.06900,
        "step600_nll": 0.46492, "step600_mi": 0.14162,
        "mean_nll": 0.44636, "mean_mi": 0.19617, "np_form1": 11.25, "tims_form1": 17.50, "roll_mrr": 0.00313,
    },
    "12L_Full_DCA": {
        "step300_nll": 0.47212, "step300_mi": 0.11693,
        "step600_nll": 0.43531, "step600_mi": 0.21455,
        "mean_nll": 0.40787, "mean_mi": 0.29502, "np_form1": 21.25, "tims_form1": 40.00, "roll_mrr": 0.01875,
    },
}


def sample_train_loops(rng: np.random.Generator, dec_mode: str) -> Tuple[int, int]:
    """Huginn-style randomized recurrence depth during training so test-time R extrapolates cleanly."""
    r_enc = int(rng.choice([2, 3, 4, 5], p=[0.15, 0.30, 0.35, 0.20]))
    if dec_mode == "loop_ouro":
        r_dec = int(rng.choice([2, 3, 4], p=[0.25, 0.50, 0.25]))
    else:
        r_dec = 1
    return r_enc, r_dec


def compute_ouro_loss(
    all_logits: List[torch.Tensor],
    exit_probs: torch.Tensor,
    tgt: torch.Tensor,
    pad_idx: int,
    beta_ent: float = 0.05,
    last_anchor: float = 0.35,
) -> Tuple[torch.Tensor, torch.Tensor, float]:
    """Ouro (arXiv:2510.25741) entropy-regularized multi-loop expected CE loss + final-loop sharpness anchor."""
    B, T = tgt.shape
    mask = (tgt != pad_idx).float()
    denom = mask.sum(dim=1).clamp_min(1.0)  # (B,)
    per_loop_ce = []
    for lg in all_logits:
        tok_ce = F.cross_entropy(
            lg.float().reshape(-1, lg.shape[-1]),
            tgt.reshape(-1),
            ignore_index=pad_idx,
            reduction="none",
        ).view(B, T)
        per_loop_ce.append((tok_ce * mask).sum(dim=1) / denom)  # (B,)
    ce_mat = torch.stack(per_loop_ce, dim=-1)  # (B, R)
    expected_ce = (exit_probs.float() * ce_mat).sum(dim=-1).mean()
    last_ce = per_loop_ce[-1].mean()
    ent = -(exit_probs.float() * torch.log(exit_probs.float().clamp_min(1e-6))).sum(dim=-1).mean()
    total_ce = (1.0 - last_anchor) * expected_ce + last_anchor * last_ce - beta_ent * ent
    return total_ce, last_ce.detach(), float(ent.item())


def compute_multi_loop_formula_loss(
    model: LoopAttnResSpectralSmilesTransformer,
    mem_out: torch.Tensor,
    loop_states: List[torch.Tensor],
    f_tgt: torch.Tensor,
) -> torch.Tensor:
    """Deep formula supervision across EVERY encoder loop (linearly ramped weight) + final coda memory."""
    f_coda = F.smooth_l1_loss(model.predict_formula(mem_out).float(), f_tgt, beta=0.05)
    if not loop_states:
        return f_coda
    R = len(loop_states)
    w_sum = 0.0
    l_sum = torch.zeros((), device=mem_out.device, dtype=torch.float32)
    for idx, hs in enumerate(loop_states, start=1):
        w = float(idx) / float(R)
        f_r = model.predict_formula(model.encoder_norm(hs)).float()
        l_sum = l_sum + w * F.smooth_l1_loss(f_r, f_tgt, beta=0.05)
        w_sum += w
    return 0.50 * f_coda + 0.50 * (l_sum / max(w_sum, 1e-6))


def run_loop_arm(
    arm_name: str,
    bundle: Dict[str, Any],
    out_dir: Path,
    *,
    dec_mode: str,
    use_enc_mhc: bool,
    enc_core_layers: int = 3,
    default_enc_loops: int = 4,
    default_dec_loops: int = 3,
    use_kmd_vernier: bool = False,
    dropout: float = 0.08,
    weight_decay: float = 0.015,
    batch_size: int = 128,
    grad_accum: int = 2,
    max_steps: int = 1200,
    schedule_steps: int = 1200,
    base_lr: float = 3.5e-4,
    lm_lr_mult: float = 0.05,
    router_lr: float = 3.5e-4,
    warmup_ratio: float = 0.05,
    freeze_lm_ratio: float = 0.04,
    seed: int = 42,
    eval_rollout_samples: int = 16,
    skip_rollouts: bool = False,
    save_fp16: bool = True,
) -> Dict[str, Any]:
    arm_dir = out_dir / arm_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        amp_dtype = torch.bfloat16
    else:
        device = torch.device("cpu")
        amp_dtype = torch.float32
    use_nb = (device.type == "cuda")
    dl_workers = 2 if device.type == "cuda" else 0
    ac_dev = device.type if device.type in ("cuda", "mps") else "cpu"
    ac_en = device.type in ("cuda", "mps")

    @torch.no_grad()
    def _eval_nll_mi(loader: DataLoader, mi_batches: int = 16) -> Dict[str, float]:
        model.eval()
        tot_loss, n_b, shuf_diff, n_mi = 0.0, 0, 0.0, 0
        for i, batch in enumerate(loader):
            feats = batch["features"].to(device, non_blocking=use_nb)
            mzs = batch["mzs"].to(device, non_blocking=use_nb)
            ints = batch["intensities"].to(device, non_blocking=use_nb)
            lens = batch["lengths"].to(device, non_blocking=use_nb)
            dec_in = batch["decoder_input_ids"].to(device, non_blocking=use_nb)
            tgt = batch["target_ids"].to(device, non_blocking=use_nb)
            with torch.amp.autocast(ac_dev, enabled=ac_en, dtype=amp_dtype):
                logits = model(feats, mzs, ints, lens, dec_in)
                loss = criterion(logits.float().reshape(-1, len(tok)), tgt.reshape(-1))
                if i < mi_batches and feats.shape[0] > 1:
                    perm = torch.roll(torch.arange(feats.shape[0], device=device), shifts=1)
                    s_logits = model(feats[perm], mzs[perm], ints[perm], lens[perm], dec_in)
                    s_loss = criterion(s_logits.float().reshape(-1, len(tok)), tgt.reshape(-1))
                    shuf_diff += float(s_loss.item() - loss.item())
                    n_mi += 1
            tot_loss += float(loss.item())
            n_b += 1
        avg_loss = tot_loss / max(1, n_b)
        return {
            "nll": round(avg_loss, 5),
            "ppl": round(math.exp(min(avg_loss, 20.0)), 3),
            "spec_mi_nats": round(shuf_diff / max(1, n_mi), 5),
        }
    tok = bundle["tokenizer"]
    lm_ckpt = bundle["lm_ckpt"]
    dc = lm_ckpt["decoder_config"]
    scaler = bundle["scaler_fresh"]

    cfg = S2SConfig(
        in_features=8,
        d_model=int(dc["d_model"]),
        nhead=int(dc["n_heads"]),
        num_encoder_layers=12,
        num_decoder_layers=int(dc["n_layers"]),
        dim_feedforward=int(round(float(dc["ff_mult"]) * int(dc["d_model"]))),
        ff_mult=float(dc["ff_mult"]),
        decoder_mlp=str(dc["mlp"]),
        decoder_pos=str(dc["pos"]),
        dropout=float(dropout),
        max_smiles_len=int(dc["max_len"]),
        max_mz=2000.0,
        n_prec_tokens=4,
        encoder_arch="gyro_cascade_v3",
        d_edge=48,
        n_tri_peaks=32,
        use_phys_obs_encoder=True,
        use_formula_aux_head=True,
        formula_loss_weight=0.08,
        use_multi_temp_schedule=True,
        lib_weight=0.0,
    )

    model = LoopAttnResSpectralSmilesTransformer(
        vocab_size=len(tok),
        cfg=cfg,
        pad_idx=tok.pad_idx,
        bos_idx=tok.bos_idx,
        eos_idx=tok.eos_idx,
        dec_mode=dec_mode,
        use_enc_mhc=use_enc_mhc,
        enc_core_layers=enc_core_layers,
        default_enc_loops=default_enc_loops,
        default_dec_loops=default_dec_loops,
        use_kmd_vernier=use_kmd_vernier,
        use_dyn_range_peak_feats=False,
    ).to(device)

    with torch.no_grad():
        model.feat_median.copy_(torch.from_numpy(scaler.median).to(device))
        model.feat_scale.copy_(torch.from_numpy(scaler.scale).to(device))

    n_loaded, pretrained_dec_keys = model.smiles_decoder.load_from_smiles_lm(lm_ckpt["state_dict"])
    log(
        f"[{arm_name}] dec_mode={dec_mode} mhc={use_enc_mhc} | warmstarted {n_loaded} smiles_lm.pt tensors | "
        f"default loops=(enc={default_enc_loops}, dec={default_dec_loops})"
    )

    # Identical DataLoader seed to dca_pilot_train.py Track 2!
    seed_everything(seed + 777)
    loop_rng = np.random.default_rng(seed + 2026)

    ds_common = dict(
        features=bundle["features"],
        offsets=bundle["offsets"],
        lengths=bundle["lengths"],
        mzs=bundle["mzs"],
        ints=bundle["ints"],
        smiles_arr=bundle["smiles_arr"],
        max_peaks=128,
        min_peak_rel_int=0.002,
        min_keep_peaks=8,
        feature_idx=[0, 1, 2, 3, 4, 5, 6, 7],
        scaler=scaler,
        smi_variants=bundle["smi_variants"],
        bos_idx=tok.bos_idx,
        eos_idx=tok.eos_idx,
        ce_override=bundle["ce_resolved"],
    )
    train_ds = MassSpecDataset(
        indices=bundle["train_fit_idx"],
        augment_p=0.0,
        homog_partner_map=bundle["homog_partner_map"],
        homog_multi_ce_prob=0.20,
        sft_marlin_peak_dropout_p=0.25,
        **ds_common,
    )
    val_np_ds = MassSpecDataset(indices=bundle["val_np_nll_idx"], augment_p=0.0, **ds_common)
    val_tims_ds = MassSpecDataset(indices=bundle["val_tims_nll_idx"], augment_p=0.0, **ds_common)

    collate_fn = partial(collate_spectral_batch, pad_idx=tok.pad_idx)
    g_dl = torch.Generator().manual_seed(seed + 1000)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, generator=g_dl,
        num_workers=dl_workers, pin_memory=use_nb, collate_fn=collate_fn, persistent_workers=(dl_workers > 0),
    )
    val_np_loader = DataLoader(val_np_ds, batch_size=batch_size, shuffle=False, num_workers=dl_workers, pin_memory=use_nb, collate_fn=collate_fn)
    val_tims_loader = DataLoader(val_tims_ds, batch_size=batch_size, shuffle=False, num_workers=dl_workers, pin_memory=use_nb, collate_fn=collate_fn)

    # Clean parameter grouping matching dca_pilot_train.py
    g_new_decay, g_new_nodecay, g_rtr_decay, g_rtr_nodecay, g_lm_decay, g_lm_nodecay = [], [], [], [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        no_wd = bool(getattr(p, "_no_weight_decay", False)) or (p.dim() < 2) or n.endswith((".x_gate", ".edge_val_gate"))
        if is_loop_router_param(n):
            (g_rtr_nodecay if no_wd else g_rtr_decay).append(p)
        elif n in pretrained_dec_keys:
            (g_lm_nodecay if no_wd else g_lm_decay).append(p)
        else:
            (g_new_nodecay if no_wd else g_new_decay).append(p)

    lm_lr = base_lr * lm_lr_mult
    param_groups = [
        {"params": g_new_decay, "lr": base_lr, "weight_decay": weight_decay},
        {"params": g_new_nodecay, "lr": base_lr, "weight_decay": 0.0},
        {"params": g_rtr_decay, "lr": router_lr, "weight_decay": weight_decay},
        {"params": g_rtr_nodecay, "lr": router_lr, "weight_decay": 0.0},
        {"params": g_lm_decay, "lr": lm_lr, "weight_decay": weight_decay},
        {"params": g_lm_nodecay, "lr": lm_lr, "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(param_groups, lr=base_lr, betas=(0.9, 0.95))

    total_steps = int(max_steps)
    sched_steps = max(total_steps, int(schedule_steps))
    steps_per_epoch = max(1, math.ceil(len(train_loader) / float(grad_accum)))
    n_epochs_loop = max(1, math.ceil(total_steps / float(steps_per_epoch)))
    warmup_steps = max(20, int(round(sched_steps * warmup_ratio)))
    freeze_lm_steps = int(round(sched_steps * freeze_lm_ratio))
    min_lr_ratio = 1e-6 / max(base_lr, 1e-12)

    def _main_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = min(1.0, float(step - warmup_steps) / float(max(1, sched_steps - warmup_steps)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    def _lm_lambda(step: int) -> float:
        if step < freeze_lm_steps:
            return 0.0
        s = step - freeze_lm_steps
        if s < warmup_steps:
            return float(s + 1) / float(max(1, warmup_steps))
        prog = min(1.0, float(s - warmup_steps) / float(max(1, sched_steps - freeze_lm_steps - warmup_steps)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = LambdaLR(
        optimizer,
        lr_lambda=[_main_lambda, _main_lambda, _main_lambda, _main_lambda, _lm_lambda, _lm_lambda],
    )
    criterion = nn.CrossEntropyLoss(ignore_index=tok.pad_idx)
    grad_scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    n_total_params = sum(p.numel() for p in model.parameters())
    n_rtr_params = sum(p.numel() for n, p in model.named_parameters() if is_loop_router_param(n))
    log(
        f"[{arm_name}] params={n_total_params:,} ({n_total_params/1e6:.2f}M, router={n_rtr_params:,}) | "
        f"total_steps={total_steps:,} (eff_bs={batch_size * grad_accum}) | "
        f"lr={base_lr:.2e}, rtr_lr={router_lr:.2e}, lm_lr={lm_lr:.2e}, amp={amp_dtype}"
    )

    # Step-0 Baseline
    model.eval_enc_loops = default_enc_loops
    model.eval_dec_loops = default_dec_loops
    v0_np = _eval_nll_mi(val_np_loader)
    v0_tims = _eval_nll_mi(val_tims_loader)
    v0_mean = round(0.5 * (v0_np["nll"] + v0_tims["nll"]), 5)
    log(
        f"[{arm_name}] STEP 0 | val_np={v0_np['nll']:.5f} (MI={v0_np['spec_mi_nats']:+.4f}) | "
        f"val_tims={v0_tims['nll']:.5f} (MI={v0_tims['spec_mi_nats']:+.4f}) | mean={v0_mean:.5f}"
    )

    history: List[Dict[str, Any]] = [
        {"step": 0, "elapsed_s": 0.0, "val_np": v0_np, "val_tims": v0_tims, "val_mean_nll": v0_mean}
    ]
    best_mean_nll = v0_mean
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    eval_points = sorted({s for s in (150, 300, 600, 900, 1200) if s <= total_steps} | {total_steps})
    eval_set = set(eval_points)

    t_start = time.time()
    global_step = 0
    accum_cnt = 0
    run_loss = 0.0
    run_n = 0
    run_ent = 0.0
    lm_all_params = g_lm_decay + g_lm_nodecay
    optimizer.zero_grad(set_to_none=True)

    for ep in range(1, n_epochs_loop + 1):
        model.train()
        for batch in train_loader:
            if global_step >= total_steps:
                break
            if accum_cnt == 0:
                lm_active = global_step >= freeze_lm_steps
                for p in lm_all_params:
                    if p.requires_grad != lm_active:
                        p.requires_grad_(lm_active)

            feats = batch["features"].to(device, non_blocking=use_nb)
            mzs = batch["mzs"].to(device, non_blocking=use_nb)
            ints = batch["intensities"].to(device, non_blocking=use_nb)
            lens = batch["lengths"].to(device, non_blocking=use_nb)
            dec_in = batch["decoder_input_ids"].to(device, non_blocking=use_nb)
            tgt = batch["target_ids"].to(device, non_blocking=use_nb)
            f_tgt_np = np.stack([get_formula_vec(s) for s in batch["targets"]["normalized_smiles"]])
            f_tgt = torch.from_numpy(f_tgt_np).to(device, non_blocking=use_nb)

            r_enc, r_dec = sample_train_loops(loop_rng, dec_mode)

            with torch.amp.autocast(ac_dev, enabled=ac_en, dtype=amp_dtype):
                logits, mem_out, loop_states, all_logits, exit_probs = model(
                    feats, mzs, ints, lens, dec_in,
                    n_enc_loops=r_enc,
                    n_dec_loops=r_dec,
                    return_loop_aux=True,
                    use_ckpt=(device.type == "cuda"),
                )
                if dec_mode == "loop_ouro" and all_logits is not None and exit_probs is not None:
                    ce_loss, last_ce, ent_val = compute_ouro_loss(
                        all_logits, exit_probs, tgt, tok.pad_idx, beta_ent=0.05, last_anchor=0.35
                    )
                    log_ce = float(last_ce.item())
                    run_ent += ent_val
                else:
                    ce_loss = criterion(logits.float().reshape(-1, len(tok)), tgt.reshape(-1))
                    log_ce = float(ce_loss.item())

                f_loss = compute_multi_loop_formula_loss(model, mem_out, loop_states, f_tgt)
                loss = ce_loss + 0.08 * f_loss

            if (not torch.isfinite(loss)) or float(loss.item()) > 4.0:
                log(f"[{arm_name}] WARNING: skipping anomalous micro-batch loss={float(loss.item()):.4f} at step {global_step}")
                optimizer.zero_grad(set_to_none=True)
                accum_cnt = 0
                continue

            grad_scaler.scale(loss / float(grad_accum)).backward()
            accum_cnt += 1
            run_loss += log_ce
            run_n += 1

            if accum_cnt < grad_accum:
                continue

            grad_scaler.unscale_(optimizer)
            gn = torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], max_norm=1.0
            )
            accum_cnt = 0
            global_step += 1

            if torch.isfinite(gn):
                grad_scaler.step(optimizer)
            else:
                log(f"[{arm_name}] WARNING: skipping step {global_step} non-finite grad_norm")
            grad_scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

            with torch.no_grad():
                for b_blk in model.smiles_decoder.blocks:
                    b_blk.x_gate.clamp_(min=-2.0, max=2.0)
                for e_blk in model.encoder_layers:
                    if hasattr(e_blk, "edge_val_gate"):
                        e_blk.edge_val_gate.clamp_(min=-2.0, max=2.0)

            if global_step % 50 == 0 or global_step == total_steps:
                tr_l = run_loss / max(1, run_n)
                ent_s = f" | exit_H={run_ent / max(1, run_n):.3f}" if dec_mode == "loop_ouro" else ""
                run_loss = 0.0
                run_n = 0
                run_ent = 0.0
                log(
                    f"[{arm_name}] Step {global_step:4d}/{total_steps:4d} (ep {ep}) | "
                    f"train_ce={tr_l:.4f}{ent_s} | lr={optimizer.param_groups[0]['lr']:.2e} | "
                    f"gn={float(gn):.2f} | {time.time() - t_start:.1f}s"
                )

            if global_step in eval_set:
                model.eval_enc_loops = default_enc_loops
                model.eval_dec_loops = default_dec_loops
                v_np = _eval_nll_mi(val_np_loader)
                v_tims = _eval_nll_mi(val_tims_loader)
                v_mean = round(0.5 * (v_np["nll"] + v_tims["nll"]), 5)
                v_mi = round(0.5 * (v_np["spec_mi_nats"] + v_tims["spec_mi_nats"]), 5)
                diag = model.dca_diagnostics()
                rec = {
                    "step": global_step,
                    "epoch": ep,
                    "elapsed_s": round(time.time() - t_start, 1),
                    "val_np": v_np,
                    "val_tims": v_tims,
                    "val_mean_nll": v_mean,
                    "val_mean_mi": v_mi,
                    "diag": diag,
                }
                history.append(rec)
                (arm_dir / "history.json").write_text(json.dumps(history, indent=2))
                ref_map = {300: (0.47212, 0.11693), 600: (0.43531, 0.21455), 1200: (0.40787, 0.29502)}
                ref_s = ""
                if global_step in ref_map:
                    rn, rm = ref_map[global_step]
                    ref_s = f" | vs_12LDCA@{global_step}: dNLL={v_mean - rn:+.5f} dMI={v_mi - rm:+.4f}"
                log(
                    f"[{arm_name}] EVAL step={global_step} | val_np={v_np['nll']:.5f} (MI={v_np['spec_mi_nats']:+.4f}) | "
                    f"val_tims={v_tims['nll']:.5f} (MI={v_tims['spec_mi_nats']:+.4f}) | mean={v_mean:.5f} (MI={v_mi:+.4f}){ref_s}"
                )
                log(f"[{arm_name}] DIAG: {json.dumps(diag)}")

                snap = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if v_mean < best_mean_nll:
                    best_mean_nll = v_mean
                    best_state = snap
                model.train()

        if global_step >= total_steps:
            break

    # Load best checkpoint for full Test-Time Compute Scaling Sweep + Pure De-Novo Rollouts
    model.load_state_dict(best_state)
    final_diag = model.dca_diagnostics()

    # 1. Zero-Retraining Test-Time Vertical Depth Scaling Sweep (NLL + MI)
    if dec_mode == "block_attnres":
        sweep_configs = [(2, 1), (3, 1), (4, 1), (6, 1), (8, 1)]
        roll_configs = [(4, 1), (6, 1)]
    else:
        sweep_configs = [(2, 2), (3, 3), (4, 3), (6, 4), (6, 5)]
        roll_configs = [(4, 3), (6, 4)]

    depth_sweep: List[Dict[str, Any]] = []
    log(f"[{arm_name}] === ZERO-RETRAINING TEST-TIME DEPTH SCALING SWEEP ===")
    for r_e, r_d in sweep_configs:
        model.eval_enc_loops = r_e
        model.eval_dec_loops = r_d
        t_sw = time.time()
        s_np = _eval_nll_mi(val_np_loader)
        s_tm = _eval_nll_mi(val_tims_loader)
        s_mean = round(0.5 * (s_np["nll"] + s_tm["nll"]), 5)
        s_mi = round(0.5 * (s_np["spec_mi_nats"] + s_tm["spec_mi_nats"]), 5)
        eff_enc = 2 + enc_core_layers * r_e
        eff_dec = 10 if dec_mode == "block_attnres" else (4 + 2 * r_d)
        row = {
            "R_enc": r_e,
            "R_dec": r_d,
            "eff_enc_layers": eff_enc,
            "eff_dec_layers": eff_dec,
            "val_np": s_np,
            "val_tims": s_tm,
            "mean_nll": s_mean,
            "mean_mi": s_mi,
            "vs_12L_DCA_nll": round(s_mean - 0.40787, 5),
            "eval_s": round(time.time() - t_sw, 1),
        }
        depth_sweep.append(row)
        log(
            f"[{arm_name}] DEPTH (R_enc={r_e} [{eff_enc:2d}L], R_dec={r_d} [{eff_dec:2d}L]) | "
            f"val_np={s_np['nll']:.5f} val_tims={s_tm['nll']:.5f} | mean_nll={s_mean:.5f} "
            f"(vs 12L_DCA {s_mean - 0.40787:+.5f}) | MI={s_mi:+.4f} | {row['eval_s']}s"
        )

    # 2. Pure First-Principles De-Novo Rollouts (160 Disjoint Unseen Mols: 80 NP + 80 timsTOF)
    rollouts: Dict[str, Any] = {}
    if not skip_rollouts:
        for r_e, r_d in roll_configs:
            model.eval_enc_loops = r_e
            model.eval_dec_loops = r_d
            rtag = f"Renc{r_e}_Rdec{r_d}"
            t_roll = time.time()
            r_np = evaluate_pure_denovo_rollouts(
                model, bundle, bundle["roll_np_rows"], scaler, device, amp_dtype,
                num_samples=eval_rollout_samples, gen_batch_size=16, max_gen_len=128,
            )
            r_tm = evaluate_pure_denovo_rollouts(
                model, bundle, bundle["roll_tims_rows"], scaler, device, amp_dtype,
                num_samples=eval_rollout_samples, gen_batch_size=16, max_gen_len=128,
            )
            mean_mrr = round(0.5 * (r_np["mrr"] + r_tm["mrr"]), 5)
            rollouts[rtag] = {"R_enc": r_e, "R_dec": r_d, "roll_np": r_np, "roll_tims": r_tm, "mean_mrr": mean_mrr, "roll_s": round(time.time() - t_roll, 1)}
            log(
                f"[{arm_name}] ROLLOUT {rtag} ({rollouts[rtag]['roll_s']}s, S={eval_rollout_samples}) | "
                f"NP: MRR={r_np['mrr']:.4f} H@1={r_np['hit1_pct']}% Form@1={r_np['formula_top1_pct']}% Tan@1={r_np['tanimoto_top1']:.4f} | "
                f"timsTOF: MRR={r_tm['mrr']:.4f} H@1={r_tm['hit1_pct']}% Form@1={r_tm['formula_top1_pct']}% Tan@1={r_tm['tanimoto_top1']:.4f} | "
                f"MEAN_MRR={mean_mrr:.5f} (vs 12L_DCA {mean_mrr - 0.01875:+.5f})"
            )

    if save_fp16:
        sd_save = {
            k: (v.half().cpu() if (v.is_floating_point() and v.dtype != torch.float16) else v.cpu())
            for k, v in best_state.items()
        }
        ckpt_file = arm_dir / f"{arm_name}_fp16.pt"
        torch.save(
            {
                "format": "loop_attnres_spec2smiles_v1",
                "arm_name": arm_name,
                "loop_config": {
                    "dec_mode": dec_mode,
                    "use_enc_mhc": use_enc_mhc,
                    "enc_core_layers": enc_core_layers,
                    "default_enc_loops": default_enc_loops,
                    "default_dec_loops": default_dec_loops,
                    "use_kmd_vernier": use_kmd_vernier,
                },
                "model_config": cfg.__dict__,
                "decoder_config": model.smiles_decoder.cfg.to_dict(),
                "scaler": {"median": scaler.median.tolist(), "scale": scaler.scale.tolist(), "clip": scaler.clip},
                "token_to_id": tok.token_to_id,
                "special_ids": {"pad": tok.pad_idx, "bos": tok.bos_idx, "eos": tok.eos_idx, "unk": tok.unk_idx},
                "history": history,
                "depth_sweep": depth_sweep,
                "rollouts": rollouts,
                "diag": final_diag,
                "state_dict": sd_save,
            },
            ckpt_file,
        )
        log(f"[{arm_name}] saved FP16 checkpoint -> {ckpt_file} ({ckpt_file.stat().st_size / 1e6:.1f} MB)")

    best_sweep = min(depth_sweep, key=lambda r: r["mean_nll"])
    best_roll_key = max(rollouts.keys(), key=lambda k: rollouts[k]["mean_mrr"]) if rollouts else None
    summary = {
        "arm_name": arm_name,
        "dec_mode": dec_mode,
        "use_enc_mhc": use_enc_mhc,
        "params_total": n_total_params,
        "params_router": n_rtr_params,
        "elapsed_s": round(time.time() - t_start, 1),
        "step0_mean_nll": v0_mean,
        "default_best_nll": best_mean_nll,
        "best_depth_nll": best_sweep,
        "depth_sweep": depth_sweep,
        "rollouts": rollouts,
        "best_rollout_key": best_roll_key,
        "diag": final_diag,
        "history": history,
    }
    (arm_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    del model, optimizer, scheduler
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="both", choices=["both", "arm1", "arm2"])
    ap.add_argument("--data_dir", default="/content/ws/s2s_data")
    ap.add_argument("--lm_path", default="/content/ws/lm_ckpt/smiles_lm.pt")
    ap.add_argument("--forbidden_json", default="/content/forbidden_keys.json")
    ap.add_argument("--out_dir", default="/content/results/loop_attnres_pilot")
    ap.add_argument("--max_steps", type=int, default=1200)
    ap.add_argument("--schedule_steps", type=int, default=1200)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--grad_accum", type=int, default=2)
    ap.add_argument("--eval_samples", type=int, default=16)
    ap.add_argument("--skip_rollouts", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no_save_fp16", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    forb_path = Path(args.forbidden_json) if args.forbidden_json else None

    bundle = build_shared_data_bundle(
        data_dir=Path(args.data_dir),
        lm_path=Path(args.lm_path),
        out_dir=out_dir,
        forbidden_json=forb_path,
        seed=args.seed,
        b3_scaler_ckpt=None,
    )

    results: Dict[str, Any] = {"locked_anchors": LOCKED_ANCHORS}
    save_fp16 = not bool(args.no_save_fp16)

    if args.arms in ("both", "arm1"):
        log("======================================================================")
        log("ARM 1: LOOPED (1-3-1) ENCODER + INFILOOP + KIMI BLOCK-ATTNRES DECODER")
        log("======================================================================")
        results["arm1_loop_enc_attnres"] = run_loop_arm(
            "arm1_loop_enc_attnres",
            bundle,
            out_dir,
            dec_mode="block_attnres",
            use_enc_mhc=False,
            enc_core_layers=3,
            default_enc_loops=4,
            default_dec_loops=1,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            max_steps=args.max_steps,
            schedule_steps=args.schedule_steps,
            seed=args.seed,
            eval_rollout_samples=args.eval_samples,
            skip_rollouts=bool(args.skip_rollouts),
            save_fp16=save_fp16,
        )

    if args.arms in ("both", "arm2"):
        log("======================================================================")
        log("ARM 2: LOOPED ENC (mHC n=4) + LOOPED (2-2-2) OURO DECODER + INFILOOP")
        log("======================================================================")
        results["arm2_loop_enc_dec_mhc_ouro"] = run_loop_arm(
            "arm2_loop_enc_dec_mhc_ouro",
            bundle,
            out_dir,
            dec_mode="loop_ouro",
            use_enc_mhc=True,
            enc_core_layers=3,
            default_enc_loops=4,
            default_dec_loops=3,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            max_steps=args.max_steps,
            schedule_steps=args.schedule_steps,
            seed=args.seed,
            eval_rollout_samples=args.eval_samples,
            skip_rollouts=bool(args.skip_rollouts),
            save_fp16=save_fp16,
        )

    (out_dir / "pilot_results.json").write_text(json.dumps(results, indent=2))
    log("======================================================================")
    log("SUMMARY TABLE VS LOCKED TRACK-2 ANCHORS (eff_bs=256, seed=42)")
    log(f"  12L_Std_NoDCA : @300=0.49328(MI .069) | @600=0.46492(MI .142) | @1200=0.44636(MI .196, MRR .00313)")
    log(f"  12L_Full_DCA  : @300=0.47212(MI .117) | @600=0.43531(MI .215) | @1200=0.40787(MI .295, MRR .01875)")
    for k in ("arm1_loop_enc_attnres", "arm2_loop_enc_dec_mhc_ouro"):
        if k in results:
            r = results[k]
            bd = r["best_depth_nll"]
            rk = r["best_rollout_key"]
            if rk is not None:
                br = r["rollouts"][rk]
                rs = f"Form@1={br['roll_np']['formula_top1_pct']:.2f}%/{br['roll_tims']['formula_top1_pct']:.2f}% | MRR={br['mean_mrr']:.5f} ({rk})"
            else:
                rs = "(rollouts skipped)"
            log(
                f"  {k:26s} ({r['params_total']/1e6:5.1f}M) : "
                f"best_nll={bd['mean_nll']:.5f} (R={bd['R_enc']},{bd['R_dec']}) | MI={bd['mean_mi']:+.4f} | {rs}"
            )
    log("LOOP_ATTNRES_PILOT_DONE")


if __name__ == "__main__":
    main()
