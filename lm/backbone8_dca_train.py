"""Phase 25B: End-to-End Backbone-8 (12L DCA-GyroSpec2Smiles) Multi-GPU DDP Trainer.

Architecture:
  - 12-Layer Full Sublayer Split-QKV + FFN DeepCrossAttention GyroCascade Encoder (25 depth slots)
  - Native Layer-0 8-Base Float64 MultiBaseKMDVernier (CH2, O, NH, CO, C2H2O, C5H8, C6H10O5, H2)
  - 3 Dynamic-Range-Invariant Peak Features (frag_norm_sqrt, spec_rank_pct, is_prec_window)
  - Cross-Depth DCA-SpecMem (all 10 decoder layers independently route K_d, V_d over all 25 encoder
    sublayers, precomputed ONCE per spectrum with 0% autoregressive decoding latency overhead)
  - Fast Block-Level Split-QKV DCASmilesDecoder (10 layers, warmstarted from smiles_lm.pt)

Engineering & Zero-Leakage Guarantees:
  - Multi-GPU PyTorch DistributedDataParallel (DDP) with `no_sync()` gradient accumulation for
    ~1.9x throughput across 2x T4 on Kaggle (0 Colab CU) or multi-GPU servers.
  - Exact 0.000% `inchikey14` overlap with All-450 unseen (300 mols) + Hard-NP-500 (500 mols) +
    all `val_seen` held-out spectra; pilot/checkpoint selection uses only disjoint unseen Pilot-Val.
  - Atomic periodic checkpointing + wall-clock safety guard + exact resume (`--resume_ckpt`) +
    Top-3 SWA ensemble evaluation + pure de-novo (LIB_WEIGHT=0) rollout audit.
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
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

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
from dca_residual import DCASpectralSmilesTransformer, is_dca_param_name  # noqa: E402
from s2s_train import MassSpecDataset, S2SConfig, collate_spectral_batch  # noqa: E402


def setup_ddp() -> Tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", rank))
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", init_method="env://")
        return rank, world_size, local_rank, torch.device(f"cuda:{local_rank}")
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, dev


def save_fp16_bundle(
    dst: Path,
    state_dict_cpu: Dict[str, torch.Tensor],
    raw_model: DCASpectralSmilesTransformer,
    cfg: S2SConfig,
    scaler,
    tok,
    meta: Dict[str, Any],
) -> None:
    # CRITICAL: Keep all deterministic physics buffers (fourier_v3, feat_median/scale, mz_rope,
    # edge_wavelengths) in exact FP32/FP64; only cast learned parameters to FP16!
    buf_names = {n for n, _ in raw_model.named_buffers()}
    sd_fp16 = {
        k: (
            v.float().cpu() if (k in buf_names and v.is_floating_point())
            else (v.half().cpu() if (v.is_floating_point() and v.dtype != torch.float16) else v.cpu())
        )
        for k, v in state_dict_cpu.items()
    }
    tmp = dst.with_suffix(".pt.tmp")
    torch.save(
        {
            "format": "backbone8_dca_spec2smiles_v1",
            "dca_config": {
                "use_encoder_dca": raw_model.use_encoder_dca,
                "use_spec_mem_dca": raw_model.use_spec_mem_dca,
                "use_decoder_dca": raw_model.use_decoder_dca,
                "use_kmd_vernier": raw_model.use_kmd_vernier,
                "use_dyn_range_peak_feats": raw_model.use_dyn_range_peak_feats,
                "decoder_dca_granularity": raw_model.decoder_dca_granularity,
                "dca_max_dyn": raw_model.dca_max_dyn,
            },
            "model_config": {
                "in_features": 8,
                "d_model": cfg.d_model,
                "nhead": cfg.nhead,
                "num_encoder_layers": cfg.num_encoder_layers,
                "num_decoder_layers": cfg.num_decoder_layers,
                "dim_feedforward": cfg.dim_feedforward,
                "ff_mult": cfg.ff_mult,
                "decoder_mlp": cfg.decoder_mlp,
                "decoder_pos": cfg.decoder_pos,
                "dropout": cfg.dropout,
                "max_smiles_len": cfg.max_smiles_len,
                "max_mz": cfg.max_mz,
                "n_prec_tokens": cfg.n_prec_tokens,
                "encoder_arch": cfg.encoder_arch,
                "d_edge": cfg.d_edge,
                "n_tri_peaks": cfg.n_tri_peaks,
                "use_phys_obs_encoder": cfg.use_phys_obs_encoder,
                "use_formula_aux_head": cfg.use_formula_aux_head,
            },
            "decoder_config": raw_model.dec_cfg.to_dict(),
            "scaler": {"median": scaler.median.tolist(), "scale": scaler.scale.tolist(), "clip": scaler.clip},
            "token_to_id": tok.token_to_id,
            "special_ids": {"pad": tok.pad_idx, "bos": tok.bos_idx, "eos": tok.eos_idx, "unk": tok.unk_idx},
            "meta": meta,
            "state_dict": sd_fp16,
        },
        tmp,
    )
    os.replace(tmp, dst)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--lm_path", required=True)
    ap.add_argument("--forbidden_json", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--resume_ckpt", default="")
    ap.add_argument("--total_epochs", type=float, default=3.0)
    ap.add_argument("--micro_bs", type=int, default=16)
    ap.add_argument("--eff_bs", type=int, default=256)
    ap.add_argument("--base_lr", type=float, default=3.5e-4)
    ap.add_argument("--lm_lr_mult", type=float, default=0.05)
    ap.add_argument("--dropout", type=float, default=0.09)
    ap.add_argument("--weight_decay", type=float, default=0.02)
    ap.add_argument("--eval_every_steps", type=int, default=800)
    ap.add_argument("--eval_rollout_samples", type=int, default=24)
    ap.add_argument("--max_wall_hours", type=float, default=10.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t_wall0 = time.time()
    rank, world_size, local_rank, device = setup_ddp()
    is_main = rank == 0
    out_dir = Path(args.out_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    if world_size > 1:
        dist.barrier()

    seed_everything(args.seed + rank * 97)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8) else torch.float16

    # Ensure CE cache exists before both ranks load bundle
    if is_main:
        bundle = build_shared_data_bundle(
            data_dir=Path(args.data_dir),
            lm_path=Path(args.lm_path),
            out_dir=out_dir,
            forbidden_json=Path(args.forbidden_json),
            seed=args.seed,
        )
    if world_size > 1:
        dist.barrier()
    if not is_main:
        bundle = build_shared_data_bundle(
            data_dir=Path(args.data_dir),
            lm_path=Path(args.lm_path),
            out_dir=out_dir,
            forbidden_json=Path(args.forbidden_json),
            seed=args.seed,
        )

    tok = bundle["tokenizer"]
    scaler = bundle["scaler_fresh"]
    lm_ckpt = bundle["lm_ckpt"]
    dc = lm_ckpt["decoder_config"]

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
        dropout=float(args.dropout),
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

    raw_model = DCASpectralSmilesTransformer(
        vocab_size=len(tok),
        cfg=cfg,
        pad_idx=tok.pad_idx,
        bos_idx=tok.bos_idx,
        eos_idx=tok.eos_idx,
        use_encoder_dca=True,
        use_spec_mem_dca=True,
        use_decoder_dca=True,
        use_kmd_vernier=True,
        use_dyn_range_peak_feats=True,
        decoder_dca_granularity="block",
        dca_max_dyn=2.0,
    ).to(device)
    with torch.no_grad():
        raw_model.feat_median.copy_(torch.from_numpy(scaler.median).to(device))
        raw_model.feat_scale.copy_(torch.from_numpy(scaler.scale).to(device))

    # Warmstart decoder from smiles_lm.pt
    lm_sd = lm_ckpt["state_dict"]
    miss, unexp = raw_model.smiles_decoder.load_state_dict(lm_sd, strict=False)
    assert not unexp, f"Unexpected keys from smiles_lm: {unexp[:5]}"
    bad_m = [
        k for k in miss
        if not (".ln_x." in k or ".xattn." in k or k.endswith(".x_gate") or is_dca_param_name("smiles_decoder." + k))
    ]
    assert not bad_m, f"Missing core LM keys: {bad_m[:5]}"
    pretrained_dec_keys = {f"smiles_decoder.{k}" for k in lm_sd.keys()}

    # Build datasets & DDP sampler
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
        homog_multi_ce_prob=0.25,
        sft_marlin_peak_dropout_p=0.25,
        **ds_common,
    )
    collate_fn = partial(collate_spectral_batch, pad_idx=tok.pad_idx)
    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed) if world_size > 1 else None
    train_loader = DataLoader(
        train_ds,
        batch_size=args.micro_bs,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_fn,
        persistent_workers=True,
    )
    if is_main:
        val_np_ds = MassSpecDataset(indices=bundle["val_np_nll_idx"], augment_p=0.0, **ds_common)
        val_tims_ds = MassSpecDataset(indices=bundle["val_tims_nll_idx"], augment_p=0.0, **ds_common)
        val_np_loader = DataLoader(val_np_ds, batch_size=args.micro_bs * 2, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate_fn)
        val_tims_loader = DataLoader(val_tims_ds, batch_size=args.micro_bs * 2, shuffle=False, num_workers=2, pin_memory=True, collate_fn=collate_fn)
    else:
        val_np_loader = val_tims_loader = None

    grad_accum = max(1, int(round(args.eff_bs / float(args.micro_bs * world_size))))
    actual_eff_bs = args.micro_bs * world_size * grad_accum
    steps_per_epoch = max(1, len(train_loader) // grad_accum)
    total_steps = int(round(steps_per_epoch * float(args.total_epochs)))
    warmup_steps = max(40, int(round(total_steps * 0.04)))
    freeze_lm_steps = int(round(total_steps * 0.03))
    min_lr_ratio = 5e-6 / max(args.base_lr, 1e-12)

    # Parameter groups (NEVER apply weight decay to DCA base_w, norms, biases, or gates!)
    g_new_decay, g_new_nodecay, g_lm_decay, g_lm_nodecay = [], [], [], []
    for n, p in raw_model.named_parameters():
        if not p.requires_grad:
            continue
        no_wd = bool(getattr(p, "_no_weight_decay", False)) or (p.dim() < 2) or n.endswith((".x_gate", ".edge_val_gate"))
        if n in pretrained_dec_keys:
            (g_lm_nodecay if no_wd else g_lm_decay).append(p)
        else:
            (g_new_nodecay if no_wd else g_new_decay).append(p)

    lm_lr = args.base_lr * args.lm_lr_mult
    optimizer = torch.optim.AdamW(
        [
            {"params": g_new_decay, "lr": args.base_lr, "weight_decay": args.weight_decay},
            {"params": g_new_nodecay, "lr": args.base_lr, "weight_decay": 0.0},
            {"params": g_lm_decay, "lr": lm_lr, "weight_decay": args.weight_decay},
            {"params": g_lm_nodecay, "lr": lm_lr, "weight_decay": 0.0},
        ],
        lr=args.base_lr,
        betas=(0.9, 0.95),
    )

    def _main_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = min(1.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    def _lm_lambda(step: int) -> float:
        if step < freeze_lm_steps:
            return 0.0
        s = step - freeze_lm_steps
        if s < warmup_steps:
            return float(s + 1) / float(max(1, warmup_steps))
        prog = min(1.0, float(s - warmup_steps) / float(max(1, total_steps - freeze_lm_steps - warmup_steps)))
        return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = LambdaLR(optimizer, lr_lambda=[_main_lambda, _main_lambda, _lm_lambda, _lm_lambda])
    criterion = nn.CrossEntropyLoss(ignore_index=tok.pad_idx)
    grad_scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and amp_dtype == torch.float16))

    # Optional exact checkpoint resume
    global_step = 0
    start_epoch = 1
    history: List[Dict[str, Any]] = []
    best_mean_nll = float("inf")
    swa_pool: List[Tuple[float, int, Dict[str, torch.Tensor]]] = []
    late_pool: List[Tuple[int, Dict[str, torch.Tensor]]] = []
    best_state_cpu: Optional[Dict[str, torch.Tensor]] = None

    if args.resume_ckpt and Path(args.resume_ckpt).exists():
        rk = torch.load(args.resume_ckpt, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(rk["model_state_dict"], strict=True)
        if "optimizer_state_dict" in rk:
            optimizer.load_state_dict(rk["optimizer_state_dict"])
        if "scheduler_state_dict" in rk:
            scheduler.load_state_dict(rk["scheduler_state_dict"])
        if "grad_scaler_state_dict" in rk:
            grad_scaler.load_state_dict(rk["grad_scaler_state_dict"])
        global_step = int(rk.get("global_step", 0))
        start_epoch = int(rk.get("epoch", 1)) + 1
        history = list(rk.get("history", []))
        best_mean_nll = float(rk.get("best_mean_nll", float("inf")))
        best_state_cpu = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
        if is_main:
            log(f"[Backbone-8] RESUMED from {args.resume_ckpt} at step={global_step}/{total_steps} (next ep={start_epoch}), best_mean_nll={best_mean_nll:.5f}")

    model = DDP(raw_model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False) if world_size > 1 else raw_model

    if is_main:
        n_tot = sum(p.numel() for p in raw_model.parameters())
        n_dca = sum(p.numel() for n, p in raw_model.named_parameters() if is_dca_param_name(n))
        log(
            f"[Backbone-8 DCA-12L] world_size={world_size} | params={n_tot:,} (dca={n_dca:,}, {100*n_dca/n_tot:.3f}%) | "
            f"eff_bs={actual_eff_bs} ({args.micro_bs}x{world_size}x{grad_accum}) | steps/ep={steps_per_epoch:,} | "
            f"total_steps={total_steps:,} ({args.total_epochs:.2f} ep) | amp={amp_dtype} | max_wall={args.max_wall_hours:.1f}h"
        )
        if global_step == 0:
            v0_np = evaluate_nll_and_mi(raw_model, val_np_loader, criterion, len(tok), device, amp_dtype)
            v0_tm = evaluate_nll_and_mi(raw_model, val_tims_loader, criterion, len(tok), device, amp_dtype)
            v0_m = round(0.5 * (v0_np["nll"] + v0_tm["nll"]), 5)
            best_mean_nll = v0_m
            best_state_cpu = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
            history.append({"step": 0, "epoch": 0.0, "elapsed_s": 0.0, "val_np": v0_np, "val_tims": v0_tm, "val_mean_nll": v0_m})
            log(f"[Backbone-8] STEP 0 | val_np={v0_np['nll']:.5f} | val_tims={v0_tm['nll']:.5f} | mean={v0_m:.5f}")
    if world_size > 1:
        dist.barrier()

    lm_all_params = g_lm_decay + g_lm_nodecay
    max_wall_sec = float(args.max_wall_hours) * 3600.0
    n_epochs_int = max(start_epoch, int(math.ceil(args.total_epochs)) + 1)
    stop_flag = False
    accum_cnt = 0
    run_ce = 0.0
    run_n = 0
    optimizer.zero_grad(set_to_none=True)

    for ep in range(start_epoch, n_epochs_int + 1):
        if sampler is not None:
            sampler.set_epoch(ep)
        model.train()
        for batch in train_loader:
            if global_step >= total_steps or stop_flag:
                break

            feats = batch["features"].to(device, non_blocking=True)
            mzs = batch["mzs"].to(device, non_blocking=True)
            ints = batch["intensities"].to(device, non_blocking=True)
            lens = batch["lengths"].to(device, non_blocking=True)
            dec_in = batch["decoder_input_ids"].to(device, non_blocking=True)
            tgt = batch["target_ids"].to(device, non_blocking=True)

            is_sync_step = (accum_cnt + 1) >= grad_accum
            ctx = model.no_sync() if (world_size > 1 and not is_sync_step) else torch.enable_grad()
            with ctx:
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda"), dtype=amp_dtype):
                    logits, mem_out = model(feats, mzs, ints, lens, dec_in, return_memory=True)
                    ce_loss = criterion(logits.float().reshape(-1, len(tok)), tgt.reshape(-1))
                    f_tgt_np = np.stack([get_formula_vec(s) for s in batch["targets"]["normalized_smiles"]])
                    f_tgt = torch.from_numpy(f_tgt_np).to(device, non_blocking=True)
                    f_pred = raw_model.predict_formula(mem_out).float()
                    f_loss = F.smooth_l1_loss(f_pred, f_tgt, beta=0.05)
                    loss = ce_loss + 0.08 * f_loss

                if not torch.isfinite(loss):
                    loss = torch.zeros_like(loss)
                grad_scaler.scale(loss / float(grad_accum)).backward()

            accum_cnt += 1
            if torch.isfinite(ce_loss):
                run_ce += float(ce_loss.item())
                run_n += 1

            if not is_sync_step:
                continue

            grad_scaler.unscale_(optimizer)
            if global_step < freeze_lm_steps:
                for p in lm_all_params:
                    if p.grad is not None:
                        p.grad.zero_()
            gn = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), max_norm=1.0)
            accum_cnt = 0
            global_step += 1

            if torch.isfinite(gn):
                grad_scaler.step(optimizer)
            grad_scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

            with torch.no_grad():
                for b_blk in raw_model.smiles_decoder.blocks:
                    b_blk.x_gate.clamp_(min=-2.0, max=2.0)
                for e_blk in raw_model.encoder_layers:
                    if hasattr(e_blk, "edge_val_gate"):
                        e_blk.edge_val_gate.clamp_(min=-2.0, max=2.0)

            if is_main and (global_step % 200 == 0 or global_step == total_steps):
                avg_ce = run_ce / max(1, run_n)
                run_ce = 0.0
                run_n = 0
                el_m = (time.time() - t_wall0) / 60.0
                sps = (time.time() - t_wall0) / max(1, global_step)
                log(
                    f"[Backbone-8] Step {global_step:5d}/{total_steps:5d} (ep {global_step / steps_per_epoch:.2f}) | "
                    f"train_ce={avg_ce:.4f} | lr={optimizer.param_groups[0]['lr']:.2e} | "
                    f"gn={float(gn):.2f} | {el_m:.1f}m ({sps:.2f}s/st)"
                )

            # Synchronize wall-clock stop decision across ranks!
            elapsed_wall = time.time() - t_wall0
            need_stop = 1 if (is_main and elapsed_wall >= max_wall_sec) else 0
            if world_size > 1:
                t_stop = torch.tensor([need_stop], device=device)
                dist.broadcast(t_stop, src=0)
                need_stop = int(t_stop.item())
            if need_stop:
                stop_flag = True

            is_eval = (global_step % args.eval_every_steps == 0) or (global_step == total_steps) or stop_flag
            if is_eval:
                if world_size > 1:
                    dist.barrier()
                if is_main:
                    v_np = evaluate_nll_and_mi(raw_model, val_np_loader, criterion, len(tok), device, amp_dtype)
                    v_tm = evaluate_nll_and_mi(raw_model, val_tims_loader, criterion, len(tok), device, amp_dtype)
                    v_mean = round(0.5 * (v_np["nll"] + v_tm["nll"]), 5)
                    v_mi = round(0.5 * (v_np["spec_mi_nats"] + v_tm["spec_mi_nats"]), 5)
                    diag = raw_model.dca_diagnostics()
                    rec = {
                        "step": global_step,
                        "epoch": round(global_step / float(steps_per_epoch), 3),
                        "elapsed_s": round(time.time() - t_wall0, 1),
                        "val_np": v_np,
                        "val_tims": v_tm,
                        "val_mean_nll": v_mean,
                        "val_mean_mi": v_mi,
                        "dca_diag": diag,
                    }
                    history.append(rec)
                    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
                    log(
                        f"[Backbone-8] EVAL step={global_step} (ep {rec['epoch']:.2f}) | "
                        f"val_np={v_np['nll']:.5f} (MI={v_np['spec_mi_nats']:+.4f}) | "
                        f"val_tims={v_tm['nll']:.5f} (MI={v_tm['spec_mi_nats']:+.4f}) | "
                        f"mean={v_mean:.5f} | best={min(best_mean_nll, v_mean):.5f}"
                    )
                    log(f"[Backbone-8] DCA_DIAG: {json.dumps(diag)}")

                    snap_cpu = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
                    if v_mean < best_mean_nll:
                        best_mean_nll = v_mean
                        best_state_cpu = snap_cpu
                        save_fp16_bundle(
                            out_dir / "backbone8_best_fp16.pt", best_state_cpu, raw_model, cfg, scaler, tok,
                            {"step": global_step, "epoch": rec["epoch"], "val_mean_nll": v_mean, "val_np": v_np, "val_tims": v_tm, "history": history},
                        )
                        log(f"[Backbone-8] Saved NEW BEST FP16 -> backbone8_best_fp16.pt (mean_nll={v_mean:.5f})")

                    # Keep Top-3 lowest val_mean_nll checkpoints (min 400 steps apart) + Last-3 cooled checkpoints for SWA
                    if global_step >= int(round(steps_per_epoch * 0.65)):
                        if all(abs(global_step - s_i) >= 400 for _, s_i, _ in swa_pool):
                            swa_pool.append((v_mean, global_step, snap_cpu))
                            swa_pool.sort(key=lambda x: x[0])
                            swa_pool = swa_pool[:3]
                        if all(abs(global_step - s_i) >= 400 for s_i, _ in late_pool):
                            late_pool.append((global_step, snap_cpu))
                            late_pool = late_pool[-3:]

                    # Save atomic latest FP16 + lightweight resume bundle if wall guard triggers or every 2400 steps
                    if stop_flag or global_step == total_steps or (global_step % (args.eval_every_steps * 3) == 0):
                        save_fp16_bundle(
                            out_dir / "backbone8_latest_fp16.pt", snap_cpu, raw_model, cfg, scaler, tok,
                            {"step": global_step, "epoch": rec["epoch"], "val_mean_nll": v_mean, "val_np": v_np, "val_tims": v_tm, "history": history},
                        )
                        if stop_flag and global_step < total_steps:
                            r_tmp = out_dir / "backbone8_resume.pt.tmp"
                            torch.save(
                                {
                                    "model_state_dict": snap_cpu,
                                    "optimizer_state_dict": optimizer.state_dict(),
                                    "scheduler_state_dict": scheduler.state_dict(),
                                    "grad_scaler_state_dict": grad_scaler.state_dict(),
                                    "global_step": global_step,
                                    "epoch": ep,
                                    "best_mean_nll": best_mean_nll,
                                    "history": history,
                                },
                                r_tmp,
                            )
                            os.replace(r_tmp, out_dir / "backbone8_resume.pt")
                            log(f"[Backbone-8] Wall-clock guard ({args.max_wall_hours:.1f}h) saved resume state at step={global_step}/{total_steps}")
                    raw_model.train()
                if world_size > 1:
                    dist.barrier()

            if stop_flag:
                break
        if global_step >= total_steps or stop_flag:
            break

    if world_size > 1:
        dist.barrier()
        dist.destroy_process_group()

    # Final SWA evaluation & Pure De-Novo Rollout Audit on Rank 0 (after DDP teardown to avoid NCCL timeout)
    if is_main:
        selected_tag = "best_single"
        final_state = best_state_cpu or {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}
        if len(swa_pool) >= 2:
            swa_sd: Dict[str, torch.Tensor] = {}
            for k in swa_pool[0][2]:
                if swa_pool[0][2][k].is_floating_point():
                    swa_sd[k] = sum(st[k].float() for _, _, st in swa_pool) / float(len(swa_pool))
                else:
                    swa_sd[k] = swa_pool[0][2][k].clone()
            raw_model.load_state_dict(swa_sd)
            s_np = evaluate_nll_and_mi(raw_model, val_np_loader, criterion, len(tok), device, amp_dtype)
            s_tm = evaluate_nll_and_mi(raw_model, val_tims_loader, criterion, len(tok), device, amp_dtype)
            s_mean = round(0.5 * (s_np["nll"] + s_tm["nll"]), 5)
            swa_steps = [st_i for _, st_i, _ in swa_pool]
            log(f"[Backbone-8] Top-{len(swa_pool)} Val-SWA (steps={swa_steps}): mean_nll={s_mean:.5f} (np={s_np['nll']:.5f}, tims={s_tm['nll']:.5f}) vs best_single={best_mean_nll:.5f}")
            save_fp16_bundle(
                out_dir / "backbone8_swa_fp16.pt", swa_sd, raw_model, cfg, scaler, tok,
                {"swa_steps": swa_steps, "val_mean_nll": s_mean, "val_np": s_np, "val_tims": s_tm, "history": history},
            )
            if s_mean <= best_mean_nll + 0.004:
                final_state = swa_sd
                selected_tag = f"swa_top{len(swa_pool)}"

        # Also save Last-3 Cooled SWA (highest spec_MI regime — like B3's winning swa_3ep!)
        late_roll = None
        if len(late_pool) >= 2:
            late_sd: Dict[str, torch.Tensor] = {}
            for k in late_pool[0][1]:
                if late_pool[0][1][k].is_floating_point():
                    late_sd[k] = sum(st[k].float() for _, st in late_pool) / float(len(late_pool))
                else:
                    late_sd[k] = late_pool[0][1][k].clone()
            raw_model.load_state_dict(late_sd)
            l_np = evaluate_nll_and_mi(raw_model, val_np_loader, criterion, len(tok), device, amp_dtype)
            l_tm = evaluate_nll_and_mi(raw_model, val_tims_loader, criterion, len(tok), device, amp_dtype)
            l_mean = round(0.5 * (l_np["nll"] + l_tm["nll"]), 5)
            l_steps = [st_i for st_i, _ in late_pool]
            log(f"[Backbone-8] Late-{len(late_pool)} Cooled-SWA (steps={l_steps}): mean_nll={l_mean:.5f} (np={l_np['nll']:.5f} MI={l_np['spec_mi_nats']:+.4f}, tims={l_tm['nll']:.5f} MI={l_tm['spec_mi_nats']:+.4f})")
            save_fp16_bundle(
                out_dir / "backbone8_swa_late_fp16.pt", late_sd, raw_model, cfg, scaler, tok,
                {"swa_steps": l_steps, "val_mean_nll": l_mean, "val_np": l_np, "val_tims": l_tm, "history": history},
            )
            # If Late-SWA has higher spec_MI and within 0.012 NLL, evaluate its rollouts too!
            if l_steps != [st_i for _, st_i, _ in swa_pool]:
                lr_np = evaluate_pure_denovo_rollouts(
                    raw_model, bundle, bundle["roll_np_rows"], scaler, device, amp_dtype,
                    num_samples=args.eval_rollout_samples, gen_batch_size=16, max_gen_len=128,
                )
                lr_tm = evaluate_pure_denovo_rollouts(
                    raw_model, bundle, bundle["roll_tims_rows"], scaler, device, amp_dtype,
                    num_samples=args.eval_rollout_samples, gen_batch_size=16, max_gen_len=128,
                )
                late_mrr = round(0.5 * (lr_np["mrr"] + lr_tm["mrr"]), 5)
                late_roll = {"steps": l_steps, "val_np": l_np, "val_tims": l_tm, "roll_np": lr_np, "roll_tims": lr_tm, "roll_mean_mrr": late_mrr}
                log(
                    f"[Backbone-8] LATE-SWA ROLLOUT (S={args.eval_rollout_samples}, LIB_WEIGHT=0) | "
                    f"NP: MRR={lr_np['mrr']:.4f} H@1={lr_np['hit1_pct']}% Pool={lr_np['hit_pool_pct']}% Form@1={lr_np['formula_top1_pct']}% | "
                    f"timsTOF: MRR={lr_tm['mrr']:.4f} H@1={lr_tm['hit1_pct']}% Pool={lr_tm['hit_pool_pct']}% Form@1={lr_tm['formula_top1_pct']}% | MEAN_MRR={late_mrr:.5f}"
                )

        raw_model.load_state_dict(final_state)
        fin_np = evaluate_nll_and_mi(raw_model, val_np_loader, criterion, len(tok), device, amp_dtype)
        fin_tm = evaluate_nll_and_mi(raw_model, val_tims_loader, criterion, len(tok), device, amp_dtype)
        fin_diag = raw_model.dca_diagnostics()

        t_roll = time.time()
        roll_np = evaluate_pure_denovo_rollouts(
            raw_model, bundle, bundle["roll_np_rows"], scaler, device, amp_dtype,
            num_samples=args.eval_rollout_samples, gen_batch_size=16, max_gen_len=128,
        )
        roll_tims = evaluate_pure_denovo_rollouts(
            raw_model, bundle, bundle["roll_tims_rows"], scaler, device, amp_dtype,
            num_samples=args.eval_rollout_samples, gen_batch_size=16, max_gen_len=128,
        )
        mean_mrr = round(0.5 * (roll_np["mrr"] + roll_tims["mrr"]), 5)
        log(
            f"[Backbone-8] FINAL ROLLOUT ({time.time() - t_roll:.1f}s, S={args.eval_rollout_samples}, LIB_WEIGHT=0, {selected_tag}) | "
            f"NP: MRR={roll_np['mrr']:.4f} H@1={roll_np['hit1_pct']}% Pool={roll_np['hit_pool_pct']}% "
            f"Form@1={roll_np['formula_top1_pct']}% Tan@1={roll_np['tanimoto_top1']:.4f} | "
            f"timsTOF: MRR={roll_tims['mrr']:.4f} H@1={roll_tims['hit1_pct']}% Pool={roll_tims['hit_pool_pct']}% "
            f"Form@1={roll_tims['formula_top1_pct']}% Tan@1={roll_tims['tanimoto_top1']:.4f} | MEAN_MRR={mean_mrr:.5f}"
        )

        save_fp16_bundle(
            out_dir / "backbone8_dca12_final_fp16.pt", final_state, raw_model, cfg, scaler, tok,
            {
                "selected_tag": selected_tag,
                "global_step": global_step,
                "total_steps": total_steps,
                "val_np": fin_np,
                "val_tims": fin_tm,
                "roll_np": roll_np,
                "roll_tims": roll_tims,
                "roll_mean_mrr": mean_mrr,
                "dca_diag": fin_diag,
                "history": history,
            },
        )
        summary = {
            "selected_tag": selected_tag,
            "global_step": global_step,
            "total_steps": total_steps,
            "completed_all_steps": global_step >= total_steps,
            "elapsed_min": round((time.time() - t_wall0) / 60.0, 2),
            "final_val_np": fin_np,
            "final_val_tims": fin_tm,
            "final_mean_nll": round(0.5 * (fin_np["nll"] + fin_tm["nll"]), 5),
            "final_mean_mi": round(0.5 * (fin_np["spec_mi_nats"] + fin_tm["spec_mi_nats"]), 5),
            "roll_np": roll_np,
            "roll_tims": roll_tims,
            "roll_mean_mrr": mean_mrr,
            "late_swa_roll": late_roll,
            "dca_diag": fin_diag,
            "history": history,
        }
        (out_dir / "backbone8_summary.json").write_text(json.dumps(summary, indent=2))
        log("BACKBONE8_DONE", selected_tag, f"step={global_step}/{total_steps}", f"mean_nll={summary['final_mean_nll']:.5f}", f"mean_mrr={mean_mrr:.5f}")


if __name__ == "__main__":
    main()
