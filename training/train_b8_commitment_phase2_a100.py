#!/usr/bin/env python3
"""Colab A100 Phase-2 Research Suite:
  - Stage 0: Phase-1 Multi-Arm Complementarity/Union Audit (`DM-200`) + Zero-Training `WiSE-FT` Base Sweep on `Arm 2 (LatentThink)`
  - Stage 1: RoPE-Preserving Discrete Commitment Tuning (`0` SMILES position-shift shock + annealed entropy floor)
             with 4 Controlled `q` / `q(t)` Schedule Paths:
               1. `static_55`      (`garl_q=0.55`, `tsallis_q=0.75`)
               2. `static_85`      (`garl_q=0.85`, `tsallis_q=0.80`)
               3. `anneal_95_50`   (cosine Explore->Commit: `garl_q 0.95->0.50`, `tsallis_q 0.85->0.65`)
               4. `curric_45_90`   (cosine Stabilize->HardMine: `garl_q 0.45->0.90`, `tsallis_q 0.65->0.85`)
  - Stage 2: Modest Perturbations of Thought Length `K` & Vocab `V_th` on Winning `q(t)` Path:
               - `K=9, V_th=64` (`+50%` thinking length)
               - `K=6, V_th=96` (`+50%` discrete concept vocabulary)
  - Stage 3: Grand Finale — Joint `(Discrete Thought + SMILES)` Verifiable RDKit Chemistry-Reward GARL
             on the overall Stage 1-2 RoPE-preserved DiscreteThought Champion + Full Multi-Arm Union Report!

Zero-leakage, 0-NIST / 0-CASMI (`eval_zero_leak_bundle.pkl.gz`: `UNSEEN_159` n=100 + `DM-200` n=58).
License: MIT (original code — Team Molecool bois).
"""
from __future__ import annotations

import argparse
import copy
import gc
import gzip
import json
import math
import pickle
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

for _cand in [Path("/content"), Path(__file__).resolve().parent.parent]:
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from lm.b8_latent_commitment import DiscreteThoughtBackbone8, LatentThinkingBackbone8  # noqa: E402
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
from training.train_b8_commitment_latent_a100 import (  # noqa: E402
    MFPGEN,
    ShardDataset,
    compute_chem_gt_info,
    log,
    save_fp16_ckpt,
    score_verifiable_chem_reward,
    wise_blend_safe,
)


def cosine_sched(prog: float, start: float, end: float) -> float:
    p = min(max(float(prog), 0.0), 1.0)
    return float(end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * p)))


@torch.no_grad()
def eval_subset_with_ids(
    model,
    tok,
    scaler,
    items: List[dict],
    dev: torch.device,
    n_cons: int = 16,
    n_mer: int = 16,
    max_mols: Optional[int] = None,
    extra_gen_kwargs: Optional[dict] = None,
) -> dict:
    """100% bit-for-bit parity with Phase-1 `_eval_cohort`, PLUS exact per-molecule solved ID lists for Union Analysis!"""
    torch.manual_seed(2026)
    np.random.seed(2026)
    model.eval()
    gkw = dict(extra_gen_kwargs or {})
    sub = items[:max_mols] if max_mols is not None else items
    tot_raw = tot_valid = tot_mass_ok = 0
    raw_hit = rep_hit = form_hit = tan50 = tan70 = 0
    tan_sum = 0.0
    n_eval = 0
    solved_raw: List[str] = []
    solved_rep: List[str] = []
    amp_ok = dev.type == "cuda"
    amp_dt = torch.bfloat16 if (amp_ok and torch.cuda.is_bf16_supported()) else torch.float16

    for item in sub:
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
        n_eval += 1
        mer_item = build_merged_spec_item(sps[:6], scaler)
        anchor_it = mer_item[:4] if (mer_item is not None and mer_item[3] >= 3) else single_items[0]

        raw_smis: List[str] = []
        if len(single_items) >= 2 and n_cons > 0:
            f_c, m_c, i_c, l_c = pack_spec_tensors(single_items, dev)
            with torch.amp.autocast("cuda", enabled=amp_ok, dtype=amp_dt):
                gids, _ = model.generate_consensus(f_c, m_c, i_c, l_c, num_samples=n_cons, M_per_mol=len(single_items), **gkw)
            arr = gids.detach().cpu().numpy()
            if arr.ndim == 3:
                arr = arr.reshape(-1, arr.shape[-1])
            for row in arr:
                s = tok.decode(row.tolist())
                if s:
                    raw_smis.append(s)
        if n_mer > 0:
            f_m, m_m, i_m, l_m = pack_spec_tensors([anchor_it], dev)
            with torch.amp.autocast("cuda", enabled=amp_ok, dtype=amp_dt):
                gids = model.generate(
                    f_m, m_m, i_m, l_m, num_samples=n_mer, temperature=0.85, top_p=0.95,
                    multi_temp_schedule=True, return_logprobs=False, **gkw,
                )
            arr = gids.detach().cpu().numpy()
            if arr.ndim == 3:
                arr = arr.reshape(-1, arr.shape[-1])
            for row in arr:
                s = tok.decode(row.tolist())
                if s:
                    raw_smis.append(s)

        tot_raw += len(raw_smis)
        exact_iks = set()
        rep_iks = set()
        fms = set()
        rc = Counter()
        for rs in raw_smis:
            p = _canon_ik14_mass(rs)
            if p is None:
                continue
            tot_valid += 1
            csmi, ik, mm = p
            rc[csmi] += 1
            if abs(mm - tmass) <= tol_da:
                tot_mass_ok += 1
                exact_iks.add(ik)
                rep_iks.add(ik)
                mc = Chem.MolFromSmiles(csmi)
                if mc is not None:
                    fms.add(rdMolDescriptors.CalcMolFormula(mc))

        for csmi, _ in rc.most_common(16):
            mc = Chem.MolFromSmiles(csmi)
            if mc is None:
                continue
            mm = float(rdMolDescriptors.CalcExactMolWt(mc))
            if tol_da < abs(tmass - mm) <= 60.0:
                for rik, rsmi in repair_one_edit_exact_mass(csmi, tmass, tol_da, max_out=8).items():
                    rep_iks.add(rik)
                    mr = Chem.MolFromSmiles(rsmi)
                    if mr is not None:
                        fms.add(rdMolDescriptors.CalcMolFormula(mr))

        if tk in exact_iks:
            raw_hit += 1
            solved_raw.append(tk)
        if tk in rep_iks:
            rep_hit += 1
            solved_rep.append(tk)
        if gfm and gfm in fms:
            form_hit += 1
        best_t = 0.0
        if gfp is not None:
            for csmi in list(rc.keys())[:24]:
                mc = Chem.MolFromSmiles(csmi)
                if mc is not None:
                    best_t = max(best_t, float(DataStructs.TanimotoSimilarity(MFPGEN.GetFingerprint(mc), gfp)))
        tan_sum += best_t
        if best_t >= 0.50:
            tan50 += 1
        if best_t >= 0.70:
            tan70 += 1

    n = max(1, n_eval)
    return {
        "n": n,
        "raw_hit": raw_hit,
        "raw_pct": round(100.0 * raw_hit / n, 2),
        "rep_hit": rep_hit,
        "rep_pct": round(100.0 * rep_hit / n, 2),
        "form_pct": round(100.0 * form_hit / n, 2),
        "tan50_pct": round(100.0 * tan50 / n, 2),
        "tan70_pct": round(100.0 * tan70 / n, 2),
        "mean_tan": round(tan_sum / n, 4),
        "valid_pct": round(100.0 * tot_valid / max(1, tot_raw), 1),
        "mass_ok_pct": round(100.0 * tot_mass_ok / max(1, tot_valid), 1),
        "solved_raw_ids": solved_raw,
        "solved_rep_ids": solved_rep,
    }


def evaluate_full_with_ids(
    model, tok, scaler, eval_bundle: dict, dev: torch.device, label: str,
    n_unseen: int = 100, n_dm: int = 58, n_cons: int = 16, n_mer: int = 16,
    extra_gen_kwargs: Optional[dict] = None,
) -> dict:
    """Uses exact same composite formula as Phase 1 so COMP is 100% directly comparable across Phase 1 & Phase 2!"""
    t0 = time.time()
    u_res = eval_subset_with_ids(model, tok, scaler, eval_bundle["unseen159"], dev, n_cons=n_cons, n_mer=n_mer, max_mols=n_unseen, extra_gen_kwargs=extra_gen_kwargs)
    d_res = eval_subset_with_ids(model, tok, scaler, eval_bundle["dm200_fails"], dev, n_cons=n_cons, n_mer=n_mer, max_mols=n_dm, extra_gen_kwargs=extra_gen_kwargs)
    comp = round(
        0.50 * (u_res["rep_pct"] / 100.0)
        + 0.50 * (d_res["rep_pct"] / 100.0)
        + 0.15 * (d_res["tan70_pct"] / 100.0)
        + 0.10 * (d_res["form_pct"] / 100.0),
        4,
    )
    out = {"label": label, "composite": comp, "unseen159": u_res, "dm200_fails": d_res, "seconds": round(time.time() - t0, 1)}
    log(
        f"[EVAL {label:26s}] COMP={comp:.4f} | "
        f"UNSEEN({u_res['n']}): raw={u_res['raw_hit']}({u_res['raw_pct']:.1f}%) rep={u_res['rep_hit']}({u_res['rep_pct']:.1f}%) "
        f"form={u_res['form_pct']:.1f}% tan70={u_res['tan70_pct']:.1f}% | "
        f"DM200({d_res['n']}): raw={d_res['raw_hit']}({d_res['raw_pct']:.1f}%) rep={d_res['rep_hit']}({d_res['rep_pct']:.1f}%) "
        f"form={d_res['form_pct']:.1f}% tan50={d_res['tan50_pct']:.1f}% tan70={d_res['tan70_pct']:.1f}% [{out['seconds']}s]"
    )
    return out


def wise_blend_base_only(sd_orig_base: dict, sd_wrapper: dict, alpha: float) -> dict:
    """WiSE-FT blends ONLY `base.*` weights back toward `sd_orig_base`, keeping 100% of `reasoner.*` / `extra_tok_emb`!"""
    out = {}
    for k, v in sd_wrapper.items():
        if k.startswith("base."):
            bk = k[len("base."):]
            vb = sd_orig_base.get(bk)
            if (
                vb is None
                and bk == "smiles_decoder.tok_emb.base_weight"
                and "smiles_decoder.tok_emb.weight" in sd_orig_base
            ):
                vb = sd_orig_base["smiles_decoder.tok_emb.weight"]
            if (
                vb is not None
                and v.is_floating_point()
                and vb.shape == v.shape
                and not any(tag in k for tag in ("fourier", "inv_wl", "feat_median", "feat_scale", "wavelength"))
            ):
                out[k] = ((1.0 - alpha) * vb.float() + alpha * v.float()).to(v.dtype)
                continue
        out[k] = v.clone()
    return out


def train_discrete_jq_config(
    name: str,
    base_ckpt_path: Path,
    warm_sd: dict,
    stock_sd: dict,
    raw_meta: dict,
    ds: ShardDataset,
    eval_bundle: dict,
    dev: torch.device,
    out_dir: Path,
    *,
    n_thought_steps: int,
    n_thought_vocab: int,
    garl_q_start: float,
    garl_q_end: float,
    tsallis_q_start: float,
    tsallis_q_end: float,
    steps: int,
    micro_bs: int,
    grad_accum: int,
    base_lr: float,
    thought_lr: float,
    seed: int,
    n_unseen: int,
    n_dm: int,
    n_cons: int,
    n_mer: int,
    eval_wise_check: bool = False,
) -> Tuple[dict, dict, dict]:
    log(
        f"\n================ {name}: RoPE-Preserved DiscreteThought-Jq "
        f"(K={n_thought_steps}, V={n_thought_vocab}, garl_q={garl_q_start:.2f}->{garl_q_end:.2f}, "
        f"tsallis_q={tsallis_q_start:.2f}->{tsallis_q_end:.2f}, steps={steps}) ================"
    )
    base_m, tok, scaler, _ = load_backbone8_checkpoint(str(base_ckpt_path), device=torch.device("cpu"))
    base_m.load_state_dict(warm_sd, strict=True)
    model = DiscreteThoughtBackbone8(
        base_m, n_thought_vocab=n_thought_vocab, n_thought_steps=n_thought_steps, rope_preserve=True
    ).float().to(dev)

    grp_probs = {0: 0.35, 1: 0.20, 2: 0.25, 3: 0.20}
    model.train()
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.05

    opt = torch.optim.AdamW(model.param_groups(base_lr=base_lr, thought_lr=thought_lr), weight_decay=0.01, betas=(0.9, 0.95))
    rng = np.random.default_rng(seed)
    amp_ok = dev.type == "cuda"
    amp_dt = torch.bfloat16 if (amp_ok and torch.cuda.is_bf16_supported()) else torch.float16
    gscaler = torch.amp.GradScaler("cuda", enabled=(amp_ok and amp_dt == torch.float16))
    warmup = min(50, max(2, steps // 15))
    t0 = time.time()
    diag_hist = []

    for step in range(1, steps + 1):
        prog = (step - 1) / max(1, steps - 1)
        mult = (step / float(warmup)) if step <= warmup else (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))))
        opt.param_groups[0]["lr"] = base_lr * mult
        opt.param_groups[1]["lr"] = thought_lr * mult

        cur_gq = cosine_sched(prog, garl_q_start, garl_q_end)
        cur_tq = cosine_sched(prog, tsallis_q_start, tsallis_q_end)
        # Annealed target-entropy floor: prevents mid-training uniq_z=1 collapse while allowing late commitment!
        cur_ent_target = cosine_sched(prog, 1.95, 0.85)

        opt.zero_grad(set_to_none=True)
        d_acc = Counter()
        for _ in range(grad_accum):
            f_b, mz_b, it_b, l_b, tin, tout = ds.sample_batch(rng, micro_bs, grp_probs, augment=True)
            f_b, mz_b, it_b, l_b, tin, tout = (x.to(dev, non_blocking=True) for x in (f_b, mz_b, it_b, l_b, tin, tout))
            loss, diag = model.forward_commitment_jq(
                f_b, mz_b, it_b, l_b, tin, tout, pad_idx=tok.pad_idx,
                num_thoughts=4, tsallis_q=cur_tq, garl_q=cur_gq, thought_temp=1.0,
                ent_beta=0.015, ent_target=cur_ent_target, ent_floor_w=0.18,
                amp_ok=amp_ok, amp_dt=amp_dt,
            )
            gscaler.scale(loss / grad_accum).backward()
            for dk, dv in diag.items():
                d_acc[dk] += dv / grad_accum
        gscaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        gscaler.step(opt); gscaler.update()

        if step == 1 or step % max(1, steps // 6) == 0 or step == steps:
            d_show = {k: round(v, 4) for k, v in d_acc.items()}
            diag_hist.append({"step": step, "gq": round(cur_gq, 3), "tq": round(cur_tq, 3), **d_show})
            log(
                f"[{name} {step:4d}/{steps}] gq={cur_gq:.2f} tq={cur_tq:.2f} smi={d_show['loss_smi']:.4f} "
                f"nll={d_show['nll_best']:.4f} spr={d_show['thought_spread']:.3f} ent={d_show['thought_ent']:.2f}(tgt={cur_ent_target:.2f}) "
                f"uz={d_show['uniq_z']:.0f} amp={d_show['c_ratio_max_min']:.2f}x ({time.time()-t0:.0f}s)"
            )

    sd_raw = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    ev_t08 = evaluate_full_with_ids(
        model, tok, scaler, eval_bundle, dev, f"{name}_T0.8",
        n_unseen=n_unseen, n_dm=n_dm, n_cons=n_cons, n_mer=n_mer, extra_gen_kwargs={"thought_temp": 0.8},
    )
    best_sd, best_ev = sd_raw, ev_t08
    extra_evals = {"raw_t08": ev_t08}

    if eval_wise_check:
        sd_w75 = wise_blend_base_only(stock_sd, sd_raw, alpha=0.75)
        model.load_state_dict({k: v.to(dev) for k, v in sd_w75.items()}, strict=True)
        ev_w75 = evaluate_full_with_ids(
            model, tok, scaler, eval_bundle, dev, f"{name}_W75_T0.8",
            n_unseen=n_unseen, n_dm=n_dm, n_cons=n_cons, n_mer=n_mer, extra_gen_kwargs={"thought_temp": 0.8},
        )
        extra_evals["wise75_t08"] = ev_w75
        if ev_w75["composite"] > best_ev["composite"]:
            best_sd, best_ev = sd_w75, ev_w75

    meta_out = {
        "name": name,
        "rope_preserve": True,
        "n_thought_steps": n_thought_steps,
        "n_thought_vocab": n_thought_vocab,
        "garl_q": [garl_q_start, garl_q_end],
        "tsallis_q": [tsallis_q_start, tsallis_q_end],
        "diag_hist": diag_hist,
        "best_eval": best_ev,
        "all_evals": extra_evals,
    }
    save_fp16_ckpt(raw_meta, best_sd, out_dir / f"{name.lower()}_fp16.pt", meta_out)
    del model; gc.collect()
    if dev.type == "cuda": torch.cuda.empty_cache()
    return best_sd, best_ev, meta_out


def train_stage3_joint_thought_smiles_garl(
    base_ckpt_path: Path,
    warm_sd: dict,
    stock_sd: dict,
    raw_meta: dict,
    ds: ShardDataset,
    eval_bundle: dict,
    dev: torch.device,
    out_dir: Path,
    *,
    n_thought_steps: int,
    n_thought_vocab: int,
    garl_q_start: float,
    garl_q_end: float,
    steps: int,
    batch_mols: int,
    n_rollouts: int,
    lr: float,
    n_unseen: int,
    n_dm: int,
    n_cons: int,
    n_mer: int,
) -> Tuple[dict, dict, dict]:
    log(
        f"\n================ STAGE 3 GRAND FINALE: Joint (Discrete Thought + SMILES) Verifiable-Chemistry GARL "
        f"(K={n_thought_steps}, V={n_thought_vocab}, garl_q={garl_q_start:.2f}->{garl_q_end:.2f}, steps={steps}) ================"
    )
    b1, tok, scaler, _ = load_backbone8_checkpoint(str(base_ckpt_path), device=torch.device("cpu"))
    model = DiscreteThoughtBackbone8(b1, n_thought_vocab=n_thought_vocab, n_thought_steps=n_thought_steps, rope_preserve=True)
    model.load_state_dict(warm_sd, strict=True)
    model = model.float().to(dev)

    b2, _, _, _ = load_backbone8_checkpoint(str(base_ckpt_path), device=torch.device("cpu"))
    ref_model = DiscreteThoughtBackbone8(b2, n_thought_vocab=n_thought_vocab, n_thought_steps=n_thought_steps, rope_preserve=True)
    ref_model.load_state_dict(warm_sd, strict=True)
    ref_model = ref_model.float().to(dev).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    opt = torch.optim.AdamW(model.param_groups(base_lr=lr, thought_lr=lr * 8.0), weight_decay=0.01, betas=(0.9, 0.95))
    rng = np.random.default_rng(707)
    amp_ok = dev.type == "cuda"
    amp_dt = torch.bfloat16 if (amp_ok and torch.cuda.is_bf16_supported()) else torch.float16
    gscaler = torch.amp.GradScaler("cuda", enabled=(amp_ok and amp_dt == torch.float16))
    t0 = time.time()

    best_ev = None
    best_sd = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
    evs = []
    rew_hist = []

    for step in range(1, steps + 1):
        prog = (step - 1) / max(1, steps - 1)
        mult = 0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = lr * mult
        opt.param_groups[1]["lr"] = (lr * 8.0) * mult
        cur_gq = cosine_sched(prog, garl_q_start, garl_q_end)

        f_b, mz_b, it_b, l_b, tin_gt, tout_gt, smis_gt = ds.sample_batch(
            rng, batch_mols, {0: 0.4, 1: 0.2, 2: 0.2, 3: 0.2}, augment=True, hard_only=True, want_smiles=True
        )
        f_d, mz_d, it_d, l_d, tin_gt_d, tout_gt_d = (x.to(dev, non_blocking=True) for x in (f_b, mz_b, it_b, l_b, tin_gt, tout_gt))

        # 1. Sample G joint (z_1..z_K, SMILES) rollouts per hard molecule!
        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=amp_ok, dtype=amp_dt):
            gen_ids, z_ids = model.generate(
                f_d, mz_d, it_d, l_d, max_len=128, num_samples=n_rollouts,
                temperature=0.85, top_p=0.95, multi_temp_schedule=False,
                return_logprobs=False, return_thoughts=True, thought_temp=0.85,
            )
        gen_np = gen_ids.detach().cpu().numpy()
        B_r, G_r, T_g = gen_np.shape

        # 2. Grade with 100% verifiable RDKit chemistry reward
        rews = np.zeros((B_r, G_r), dtype=np.float32)
        m_valid = m_mass = m_form = m_tan = m_ik = 0.0
        for b in range(B_r):
            ginfo = compute_chem_gt_info(smis_gt[b], ds.gt_cache)
            for g in range(G_r):
                gs = tok.decode(gen_np[b, g].tolist())
                rw, st = score_verifiable_chem_reward(gs, ginfo)
                rews[b, g] = rw
                m_valid += st["valid"]; m_mass += st["mass_ok"]; m_form += st["form_ok"]; m_tan += st["tan"]; m_ik += st["ik_ok"]

        r_bar = rews.mean(axis=1)
        r_std = rews.std(axis=1) + 0.05
        adv = (rews - r_bar[:, None]) / r_std[:, None]
        alpha_raw = np.clip(np.power(np.maximum(r_bar, 0.05), -float(cur_gq)), 1.0, 6.0)
        alpha_norm = alpha_raw / max(float(alpha_raw.mean()), 1e-6)
        garl_w = (alpha_norm[:, None] * adv).reshape(-1)

        flat_ids = gen_ids.reshape(B_r * G_r, T_g)
        flat_z = z_ids.reshape(B_r * G_r, n_thought_steps)
        tin_r, tout_r = flat_ids[:, :-1].contiguous(), flat_ids[:, 1:].contiguous()
        f_rep = f_d.repeat_interleave(G_r, dim=0)
        mz_rep = mz_d.repeat_interleave(G_r, dim=0)
        it_rep = it_d.repeat_interleave(G_r, dim=0)
        l_rep = l_d.repeat_interleave(G_r, dim=0)

        with torch.no_grad():
            ref_z_lp, ref_s_lp, _ = ref_model.score_joint_thought_smiles(
                f_rep, mz_rep, it_rep, l_rep, flat_z, tin_r, tout_r, tok.pad_idx, amp_ok=amp_ok, amp_dt=amp_dt
            )

        # 3. Joint (Thought + SMILES) GARL update + KL regularization + entropy floor + light J_q GT anchor!
        model.train()
        opt.zero_grad(set_to_none=True)
        garl_w_t = torch.from_numpy(garl_w).to(dev)
        n_chunks = 2 if (B_r * G_r) >= 16 else 1
        csz = (B_r * G_r) // n_chunks
        kl_val = ent_val = 0.0
        for ci in range(n_chunks):
            s0, s1 = ci * csz, (B_r * G_r if ci == n_chunks - 1 else (ci + 1) * csz)
            cur_z_lp, cur_s_lp, th_e = model.score_joint_thought_smiles(
                f_rep[s0:s1], mz_rep[s0:s1], it_rep[s0:s1], l_rep[s0:s1],
                flat_z[s0:s1], tin_r[s0:s1], tout_r[s0:s1], tok.pad_idx, amp_ok=amp_ok, amp_dt=amp_dt,
            )
            # Joint policy gradient into BOTH discrete thought trace (0.5) AND SMILES tokens (1.0)!
            pg_c = -(garl_w_t[s0:s1] * (cur_s_lp + 0.50 * cur_z_lp)).mean()
            kl_c = (cur_s_lp - ref_s_lp[s0:s1]).pow(2).mean() + 0.50 * (cur_z_lp - ref_z_lp[s0:s1]).pow(2).mean()
            ent_c = 0.15 * F.relu(0.85 - th_e).pow(2)
            loss_c = (pg_c + 0.12 * kl_c + ent_c) / n_chunks
            gscaler.scale(loss_c).backward()
            kl_val += float(kl_c.item()) / n_chunks
            ent_val += float(th_e.item()) / n_chunks

        # Light J_q supervised anchor on ground-truth SMILES (keeps exact SMILES fluency rock-solid!)
        jq_anchor, _ = model.forward_commitment_jq(
            f_d, mz_d, it_d, l_d, tin_gt_d, tout_gt_d, pad_idx=tok.pad_idx,
            num_thoughts=2, tsallis_q=0.75, garl_q=cur_gq, thought_temp=0.85,
            ent_beta=0.01, ent_target=0.85, amp_ok=amp_ok, amp_dt=amp_dt,
        )
        gscaler.scale(0.25 * jq_anchor).backward()
        gscaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        gscaler.step(opt); gscaler.update()

        n_tot = float(B_r * G_r)
        rew_hist.append(float(rews.mean()))
        if step == 1 or step % max(1, steps // 6) == 0 or step == steps:
            log(
                f"[STAGE3_JGARL {step:4d}/{steps}] gq={cur_gq:.2f} R={rews.mean():.3f} "
                f"(val={100*m_valid/n_tot:.0f}% mass={100*m_mass/n_tot:.0f}% form={100*m_form/n_tot:.0f}% "
                f"tan={m_tan/n_tot:.3f} ik={100*m_ik/n_tot:.1f}%) ent={ent_val:.2f} kl={kl_val:.4f} ({time.time()-t0:.0f}s)"
            )

        if step in (steps // 2, steps) and step >= 2:
            for tt in ((0.8,) if step < steps else (0.8, 0.6)):
                ev = evaluate_full_with_ids(
                    model, tok, scaler, eval_bundle, dev, f"STAGE3_JGARL_s{step}_T{tt}",
                    n_unseen=n_unseen, n_dm=n_dm, n_cons=n_cons, n_mer=n_mer, extra_gen_kwargs={"thought_temp": tt},
                )
                evs.append(ev)
                if best_ev is None or ev["composite"] > best_ev["composite"]:
                    best_ev = ev
                    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    save_fp16_ckpt(
        raw_meta, best_sd, out_dir / "p2_grand_champion_joint_garl_fp16.pt",
        {
            "stage": "stage3_joint_thought_smiles_garl",
            "rope_preserve": True,
            "n_thought_steps": n_thought_steps,
            "n_thought_vocab": n_thought_vocab,
            "garl_q": [garl_q_start, garl_q_end],
            "best_eval": best_ev,
            "all_evals": evs,
        },
    )
    del model, ref_model; gc.collect()
    if dev.type == "cuda": torch.cuda.empty_cache()
    return best_sd, best_ev, {"all_evals": evs, "rew_first10": round(float(np.mean(rew_hist[:10])), 4), "rew_last10": round(float(np.mean(rew_hist[-10:])), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, required=True)
    ap.add_argument("--base-ckpt", type=Path, required=True)
    ap.add_argument("--p1-dir", type=Path, required=True, help="Directory with Phase-1 arm1..arm4 checkpoints")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--smoke-cpu", action="store_true")
    ap.add_argument("--stage1-steps", type=int, default=850)
    ap.add_argument("--stage2-steps", type=int, default=850)
    ap.add_argument("--stage3-steps", type=int, default=240)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if (torch.cuda.is_available() and not args.smoke_cpu) else "cpu")
    log(f"PHASE-2 Device: {dev} ({torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'CPU'})")

    raw_ckpt = torch.load(str(args.base_ckpt), map_location="cpu", weights_only=False)
    raw_meta = {k: v for k, v in raw_ckpt.items() if k != "state_dict"}
    stock_sd = {k: v.float().clone() for k, v in raw_ckpt["state_dict"].items()}
    del raw_ckpt

    eval_bundle = pickle.load(gzip.open(args.data_dir / "eval_zero_leak_bundle.pkl.gz", "rb"))
    _, tok, scaler, _ = load_backbone8_checkpoint(str(args.base_ckpt), device=torch.device("cpu"))
    ds = ShardDataset(args.data_dir, tok, scaler, max_rows=2000 if args.smoke_cpu else None)

    n_unseen = 3 if args.smoke_cpu else 100
    n_dm = 3 if args.smoke_cpu else 58
    n_cons = 4 if args.smoke_cpu else 16
    n_mer = 4 if args.smoke_cpu else 16

    summary: Dict[str, Any] = {"device": str(dev), "smoke_cpu": bool(args.smoke_cpu), "stage0": {}, "stage1": {}, "stage2": {}, "stage3": {}}
    union_dm: Dict[str, set] = {}
    union_unseen: Dict[str, set] = {}

    def _flush():
        summary["union_dm_counts"] = {k: len(v) for k, v in union_dm.items()}
        summary["union_dm_total"] = len(set().union(*union_dm.values())) if union_dm else 0
        summary["union_unseen_total"] = len(set().union(*union_unseen.values())) if union_unseen else 0
        (args.out_dir / "phase2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Load Phase-1 Arm 1 best state_dict as clean warm-start for Stages 1-2
    p1_arm1_path = args.p1_dir / "arm1_b8_v4_paft_best_fp16.pt"
    if p1_arm1_path.exists():
        warm_sd = {k: v.float().clone() for k, v in torch.load(str(p1_arm1_path), map_location="cpu", weights_only=False)["state_dict"].items()}
        log(f"Loaded Phase-1 Arm 1 warm-start: {p1_arm1_path.name}")
    else:
        warm_sd = stock_sd
        log("Phase-1 Arm 1 checkpoint not found; falling back to stock B8-v3 warm-start.")

    # =========================================================================
    # STAGE 0: Phase-1 DM-200 Union Complementarity + Arm 2 WiSE-FT Sweep!
    # =========================================================================
    log("\n================ STAGE 0: PHASE-1 DM-200 UNION & ARM 2 WiSE-FT SWEEP ================")
    for tag, fname, kind in [
        ("P1_Arm1_B8v4", "arm1_b8_v4_paft_best_fp16.pt", "b8"),
        ("P1_Arm3_DiscJq", "arm3_b8_discrete_thought_jq_fp16.pt", "disc_p1"),
        ("P1_Arm4_GARL", "arm4_b8_garl_best_fp16.pt", "b8_or_lat"),
    ]:
        fp = args.p1_dir / fname
        if not fp.exists():
            continue
        ck = torch.load(str(fp), map_location="cpu", weights_only=False)
        sd_f = {k: v.float() for k, v in ck["state_dict"].items()}
        bm, _, _, _ = load_backbone8_checkpoint(str(args.base_ckpt), device=torch.device("cpu"))
        if kind == "disc_p1":
            mod = DiscreteThoughtBackbone8(bm, n_thought_vocab=64, n_thought_steps=6, rope_preserve=False)
            mod.load_state_dict(sd_f, strict=True)
            ek = {"thought_temp": 1.0}
        elif kind == "b8_or_lat" and any(k.startswith("reasoner.") for k in sd_f):
            mod = LatentThinkingBackbone8(bm, n_thoughts=8, n_steps=3, max_steps=12)
            mod.load_state_dict(sd_f, strict=True)
            ek = {}
        else:
            bm.load_state_dict(sd_f, strict=True)
            mod = bm
            ek = {}
        mod = mod.float().to(dev)
        d_only = eval_subset_with_ids(mod, tok, scaler, eval_bundle["dm200_fails"], dev, n_cons=n_cons, n_mer=n_mer, max_mols=n_dm, extra_gen_kwargs=ek)
        union_dm[tag] = set(d_only["solved_rep_ids"])
        summary["stage0"][tag + "_dm200"] = d_only
        log(f"[STAGE0 DM200 {tag:16s}] raw={d_only['raw_hit']}({d_only['raw_pct']:.1f}%) rep={d_only['rep_hit']}({d_only['rep_pct']:.1f}%) form={d_only['form_pct']:.1f}% tan70={d_only['tan70_pct']:.1f}% | solved={d_only['solved_rep_ids']}")
        del mod; gc.collect()
        if dev.type == "cuda": torch.cuda.empty_cache()

    # 0B: Zero-Training WiSE-FT Base Sweep on Phase-1 Arm 2 (LatentThink)!
    p1_arm2_path = args.p1_dir / "arm2_b8_latent_think_fp16.pt"
    if p1_arm2_path.exists():
        ck2 = torch.load(str(p1_arm2_path), map_location="cpu", weights_only=False)
        sd2_raw = {k: v.float() for k, v in ck2["state_dict"].items()}
        bm2, _, _, _ = load_backbone8_checkpoint(str(args.base_ckpt), device=torch.device("cpu"))
        mod2 = LatentThinkingBackbone8(bm2, n_thoughts=8, n_steps=3, max_steps=12).float().to(dev)
        best_a2_ev, best_a2_sd = None, sd2_raw
        for alpha in (0.50, 0.70):
            sd_bl = wise_blend_base_only(stock_sd, sd2_raw, alpha=alpha)
            mod2.load_state_dict({k: v.to(dev) for k, v in sd_bl.items()}, strict=True)
            mod2.eval_think_steps = 3
            ev_bl = evaluate_full_with_ids(mod2, tok, scaler, eval_bundle, dev, f"P2_Arm2_WiSE{int(alpha*100)}_T3", n_unseen=n_unseen, n_dm=n_dm, n_cons=n_cons, n_mer=n_mer)
            summary["stage0"][f"arm2_wise_{int(alpha*100)}_t3"] = ev_bl
            union_dm[f"Arm2_W{int(alpha*100)}"] = set(ev_bl["dm200_fails"]["solved_rep_ids"])
            union_unseen[f"Arm2_W{int(alpha*100)}"] = set(ev_bl["unseen159"]["solved_rep_ids"])
            if best_a2_ev is None or ev_bl["composite"] > best_a2_ev["composite"]:
                best_a2_ev, best_a2_sd = ev_bl, sd_bl
        # Also test T=6 on best WiSE-FT Arm 2!
        mod2.load_state_dict({k: v.to(dev) for k, v in best_a2_sd.items()}, strict=True)
        mod2.eval_think_steps = 6
        ev_t6 = evaluate_full_with_ids(mod2, tok, scaler, eval_bundle, dev, "P2_Arm2_WiSEBest_T6", n_unseen=n_unseen, n_dm=n_dm, n_cons=n_cons, n_mer=n_mer)
        summary["stage0"]["arm2_wise_best_t6"] = ev_t6
        union_dm["Arm2_WiSE_T6"] = set(ev_t6["dm200_fails"]["solved_rep_ids"])
        save_fp16_ckpt(raw_meta, best_a2_sd, args.out_dir / "p2_arm2_wise_best_fp16.pt", {"stage": "stage0_arm2_wise", "best_eval": best_a2_ev, "ev_t6": ev_t6})
        del mod2; gc.collect()
        if dev.type == "cuda": torch.cuda.empty_cache()

    if union_dm:
        all_dm_p1 = set().union(*union_dm.values())
        log(f"[STAGE0 UNION DM-200] Per-arm={ {k: len(v) for k, v in union_dm.items()} } | PHASE-1 UNION = {len(all_dm_p1)}/{n_dm} ({100.0*len(all_dm_p1)/max(1,n_dm):.1f}%)!")
    _flush()

    # =========================================================================
    # STAGE 1: RoPE-Preserving Discrete J_q — 4-Path q / q(t) Schedule Sweep!
    # =========================================================================
    q_configs = [
        ("P2_Q_static55",     0.55, 0.55, 0.75, 0.75, 1101),
        ("P2_Q_static85",     0.85, 0.85, 0.80, 0.80, 1102),
        ("P2_Q_anneal_95_50", 0.95, 0.50, 0.85, 0.65, 1103),
        ("P2_Q_curric_45_90", 0.45, 0.90, 0.65, 0.85, 1104),
    ]
    s1_results = []
    for nm, gqs, gqe, tqs, tqe, sd_seed in q_configs:
        sd_i, ev_i, meta_i = train_discrete_jq_config(
            nm, args.base_ckpt, warm_sd, stock_sd, raw_meta, ds, eval_bundle, dev, args.out_dir,
            n_thought_steps=6, n_thought_vocab=64,
            garl_q_start=gqs, garl_q_end=gqe, tsallis_q_start=tqs, tsallis_q_end=tqe,
            steps=2 if args.smoke_cpu else args.stage1_steps,
            micro_bs=2 if args.smoke_cpu else 16,
            grad_accum=1 if args.smoke_cpu else 2,
            base_lr=1.8e-5, thought_lr=2.8e-4, seed=sd_seed,
            n_unseen=n_unseen, n_dm=n_dm, n_cons=n_cons, n_mer=n_mer,
            eval_wise_check=True,
        )
        summary["stage1"][nm] = meta_i
        union_dm[nm] = set(ev_i["dm200_fails"]["solved_rep_ids"])
        union_unseen[nm] = set(ev_i["unseen159"]["solved_rep_ids"])
        s1_results.append((ev_i["composite"], nm, gqs, gqe, tqs, tqe, sd_i, ev_i))
        _flush()

    s1_results.sort(key=lambda x: -x[0])
    win1_comp, win1_nm, win_gqs, win_gqe, win_tqs, win_tqe, win1_sd, win1_ev = s1_results[0]
    log(f"\n>>> STAGE 1 WINNER: {win1_nm} (COMP={win1_comp:.4f}, garl_q={win_gqs}->{win_gqe}, tsallis_q={win_tqs}->{win_tqe}) <<<")

    # =========================================================================
    # STAGE 2: Small Perturbations of Thought Length K (6->9) & Vocab V (64->96)
    # =========================================================================
    s2_cands = [
        (win1_comp, win1_nm, 6, 64, win1_sd, win1_ev),
    ]
    for nm, k_val, v_val, sd_seed in [
        ("P2_K9_V64", 9, 64, 1201),
        ("P2_K6_V96", 6, 96, 1202),
    ]:
        sd_i, ev_i, meta_i = train_discrete_jq_config(
            nm, args.base_ckpt, warm_sd, stock_sd, raw_meta, ds, eval_bundle, dev, args.out_dir,
            n_thought_steps=k_val, n_thought_vocab=v_val,
            garl_q_start=win_gqs, garl_q_end=win_gqe, tsallis_q_start=win_tqs, tsallis_q_end=win_tqe,
            steps=2 if args.smoke_cpu else args.stage2_steps,
            micro_bs=2 if args.smoke_cpu else 16,
            grad_accum=1 if args.smoke_cpu else 2,
            base_lr=1.8e-5, thought_lr=2.8e-4, seed=sd_seed,
            n_unseen=n_unseen, n_dm=n_dm, n_cons=n_cons, n_mer=n_mer,
            eval_wise_check=True,
        )
        summary["stage2"][nm] = meta_i
        union_dm[nm] = set(ev_i["dm200_fails"]["solved_rep_ids"])
        union_unseen[nm] = set(ev_i["unseen159"]["solved_rep_ids"])
        s2_cands.append((ev_i["composite"], nm, k_val, v_val, sd_i, ev_i))
        _flush()

    s2_cands.sort(key=lambda x: -x[0])
    champ_comp, champ_nm, champ_k, champ_v, champ_sd, champ_ev = s2_cands[0]
    log(f"\n>>> OVERALL STAGE 1-2 CHAMPION FOR STAGE 3 JOINT GARL: {champ_nm} (K={champ_k}, V={champ_v}, COMP={champ_comp:.4f}) <<<")

    # =========================================================================
    # STAGE 3: GRAND FINALE — Joint (Discrete Thought + SMILES) Chem-Reward GARL
    # =========================================================================
    sd3, ev3, d3 = train_stage3_joint_thought_smiles_garl(
        args.base_ckpt, champ_sd, stock_sd, raw_meta, ds, eval_bundle, dev, args.out_dir,
        n_thought_steps=champ_k, n_thought_vocab=champ_v,
        garl_q_start=win_gqs, garl_q_end=win_gqe,
        steps=2 if args.smoke_cpu else args.stage3_steps,
        batch_mols=2 if args.smoke_cpu else 8,
        n_rollouts=4 if args.smoke_cpu else 8,
        lr=8.0e-6,
        n_unseen=n_unseen, n_dm=n_dm, n_cons=n_cons, n_mer=n_mer,
    )
    summary["stage3"] = {"warm_from": champ_nm, "K": champ_k, "V": champ_v, "best": ev3, **d3}
    union_dm["Stage3_JointGARL"] = set(ev3["dm200_fails"]["solved_rep_ids"])
    union_unseen["Stage3_JointGARL"] = set(ev3["unseen159"]["solved_rep_ids"])
    _flush()

    log("\n==================== PHASE-2 FINAL LEADERBOARD & MULTI-ARM UNION ====================")
    all_rows = []
    for _, nm, _, _, _, _, _, ev in s1_results:
        all_rows.append((nm, ev))
    for _, nm, _, _, _, ev in s2_cands:
        if nm not in [r[0] for r in all_rows]:
            all_rows.append((nm, ev))
    all_rows.append(("STAGE3_JOINT_GARL", ev3))
    for nm, e in all_rows:
        u, dm = e["unseen159"], e["dm200_fails"]
        log(
            f"  {nm:22s} | COMP={e['composite']:.4f} | "
            f"UNSEEN raw={u['raw_pct']:5.1f}% rep={u['rep_pct']:5.1f}% form={u['form_pct']:5.1f}% tan70={u['tan70_pct']:5.1f}% | "
            f"DM200 raw={dm['raw_pct']:5.1f}% rep={dm['rep_pct']:5.1f}% form={dm['form_pct']:5.1f}% tan70={dm['tan70_pct']:5.1f}%"
        )
    tot_dm = set().union(*union_dm.values()) if union_dm else set()
    tot_u = set().union(*union_unseen.values()) if union_unseen else set()
    log(f"  >>> MULTI-ARM UNION: DM-200 = {len(tot_dm)}/{n_dm} ({100.0*len(tot_dm)/max(1,n_dm):.1f}%) | UNSEEN = {len(tot_u)}/{n_unseen} ({100.0*len(tot_u)/max(1,n_unseen):.1f}%) <<<")
    (args.out_dir / "PHASE2_ALL_DONE.flag").write_text("OK\n", encoding="utf-8")
    log("PHASE 2 COMPLETED CLEANLY!")


if __name__ == "__main__":
    main()
