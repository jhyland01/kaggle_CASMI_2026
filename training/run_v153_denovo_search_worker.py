#!/usr/bin/env python3
"""Unified 8-GPU De Novo Architecture, Capacity, Hyperparameter & Smooth-Convergence Search Worker (`v153`).

Runs any of 8 controlled, orthogonal Backbone-8 de novo experiments (`--exp E1..E8`) on Colab (`L4`/`T4`)
or Kaggle (`Dual-T4`, running 2 workers in parallel on `cuda:0` and `cuda:1`!):
  - `E1_LATENT_2LAYER_K16_T4`: 2-layer expanded LatentReasoner (`K=16, T=4`), 2-stage smooth warmup + EMA + WiSE-FT
  - `E2_DISC_JQ_KL_G8_K6V64`: Variance-reduced (`G=8`) RoPE-preserved Discrete `J_q` (`K=6, V=64`), cosine `q:0.85->0.55` + KL anchor + EMA
  - `E3_LOOP_DEC_ATTNRES`: Looped-Decoder (`2x` top-block refinement) + Learnable Layer-to-Layer `AttnRes` + Smooth PAFT (`q=0.65`) + EMA
  - `E4_RANDSMILES_PAFT_Q65`: Multi-Root Randomized-SMILES (`50%` canon / `50%` random-rooted) Graph-Invariant PAFT (`q=0.65`) + EMA
  - `E5_LATENT_DEEP_T6_MATCH`: Train-Test Matched Deep-Loop Latent (`K=12, T=6`), 2-stage warmup + deep step supervision + EMA
  - `E6_DISC_JQ_BIGV_K8V128`: Expanded Discrete Concept Space (`K=8, V=128`, 2x vocab), `G=6`, smooth `q=0.70` + KL anchor + EMA
  - `E7_HEAVYNP_NEG_CURRIC_PAFT`: Long-Horizon Smooth Heavy-NP (`MW>=350`) + `timsTOF` + NEG Curriculum PAFT (`q=0.70`) + EMA + WiSE-FT
  - `E8_LONG_KL_GRPO_GARL`: Long-Horizon Smooth KL-Regularized Verifiable RDKit Reward GRPO/GARL (`G=12, beta_kl=0.04`) + EMA

Every worker tracks:
  1. Training smoothness & convergence every 50 steps (`loss, loss_ema, grad_norm_p95, loss_spikes`)
  2. Low-variance continuous held-out `val_tf_nll` on BOTH `UNSEEN_156` & `DM_58` every `eval_every` steps
  3. Full 214-molecule zero-leakage CV (`UNSEEN_156 [n=156]` + `DM_58 [n=58]`) with `raw_hit`, `rep_hit`,
     `form_pct`, `tan50`, `tan70`, `mean_tan`, `valid_pct`, `mass_ok_pct`, and exact `solved_ids` for Union analysis!
  4. Strict wall-clock budget guard (`--max-hours`) so checkpoints & JSON summaries are ALWAYS saved cleanly!

License: MIT (original code — Team Molecool bois).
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
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

for _cand in [Path("/content"), Path("/kaggle/working/b8_src"), Path(__file__).resolve().parent.parent]:
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

from lm.b8_latent_commitment import (  # noqa: E402
    DiscreteThoughtBackbone8,
    LatentReasoner,
    LatentThinkingBackbone8,
    LatentThoughtStep,
)
from lm.backbone8_eval_950 import (  # noqa: E402
    build_merged_spec_item,
    load_backbone8_checkpoint,
    pack_spec_tensors,
    prep_single_spec,
)
from lm.dca_residual import DCASpectralSmilesTransformer, RMSNorm  # noqa: E402
from route2.denovo_disagreement_court_v145 import (  # noqa: E402
    _canon_ik14_mass,
    repair_one_edit_exact_mass,
)
from training.train_b8_commitment_latent_a100 import (  # noqa: E402
    MFPGEN,
    ShardDataset,
    compute_chem_aux_target,
    compute_chem_gt_info,
    save_fp16_ckpt,
    score_verifiable_chem_reward,
    wise_blend_safe,
)


def log(tag: str, msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}][{tag}] {msg}", flush=True)


def cosine_sched(prog: float, start: float, end: float) -> float:
    p = min(max(float(prog), 0.0), 1.0)
    return float(end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * p)))


# ==============================================================================
# 1. Architectural Extensions (100% Zero-Shock Step-0 Identity!)
# ==============================================================================

class DeepLatentThoughtStep(nn.Module):
    """2-Layer stacked latent thinking step (2x reasoning capacity per loop iteration!)."""

    def __init__(self, d_model: int, n_heads: int = 8, dropout: float = 0.05) -> None:
        super().__init__()
        self.layer1 = LatentThoughtStep(d_model, n_heads=n_heads, dropout=dropout)
        self.layer2 = LatentThoughtStep(d_model, n_heads=n_heads, dropout=dropout)

    def forward(self, z: torch.Tensor, mem: torch.Tensor, mem_pad: Optional[torch.Tensor] = None) -> torch.Tensor:
        z = self.layer1(z, mem, mem_pad=mem_pad)
        z = self.layer2(z, mem, mem_pad=mem_pad)
        return z


def build_deep_latent_b8(base: DCASpectralSmilesTransformer, n_thoughts: int = 16, n_steps: int = 4, n_layers: int = 2) -> LatentThinkingBackbone8:
    m = LatentThinkingBackbone8(base, n_thoughts=n_thoughts, n_steps=n_steps, max_steps=12)
    if n_layers == 2:
        m.reasoner.step_block = DeepLatentThoughtStep(base.d_model, n_heads=8, dropout=0.06)
    return m


class LoopedAttnResEncoderHook(nn.Module):
    """Zero-Init Gated Looped-Transformer + Learnable Attention-Residual Refinement over ALL 12 Encoder Layers!

    Wraps `DCASpectralSmilesTransformer` cleanly so:
      - Step 0 is 100.0% bit-for-bit identical to pretrained `B8-v3` (`loop_gate = 0`, `attnres_gate = 0`)!
      - Learns per-peak depth-wise `AttnRes` attention across all 12 encoder hidden states (`enc_hist`),
        then runs 2 recurrent SwiGLU+Cross-Peak refinement passes (`Looped Transformer` depth!) over
        the encoded MS/MS memory before feeding `smiles_decoder`!
      - Fully supports `.generate()` and `.generate_consensus()` with zero decoder KV-cache changes!
    """

    def __init__(self, base: DCASpectralSmilesTransformer, n_loop: int = 2, n_heads: int = 8) -> None:
        super().__init__()
        self.base = base
        D = base.d_model
        self.n_loop = int(n_loop)
        self.d_model = D
        self.n_heads = n_heads
        self.head_dim = D // n_heads

        # Learnable Attention-Residual (AttnRes) depth-mixer over all encoder layer states
        self.ar_rms = RMSNorm(D)
        self.ar_q = nn.Linear(D, D, bias=False)
        self.ar_k = nn.Linear(D, D, bias=False)
        nn.init.normal_(self.ar_q.weight, std=0.02)
        nn.init.normal_(self.ar_k.weight, std=0.02)
        self.attnres_gate = nn.Parameter(torch.zeros(1))

        # Shared Looped Transformer refinement block (Self-Attn over peaks + SwiGLU, looped n_loop times)
        self.ln_s = nn.LayerNorm(D)
        self.qkv = nn.Linear(D, 3 * D, bias=False)
        self.out_s = nn.Linear(D, D, bias=False)
        self.ln_m = nn.LayerNorm(D)
        h_dim = int(D * 2.5)
        self.w12 = nn.Linear(D, 2 * h_dim, bias=False)
        self.w3 = nn.Linear(h_dim, D, bias=False)
        nn.init.normal_(self.out_s.weight, std=0.02)
        nn.init.normal_(self.w3.weight, std=0.02)
        self.step_emb = nn.Parameter(torch.randn(max(4, n_loop), 1, 1, D) * 0.02)
        self.loop_gate = nn.Parameter(torch.zeros(1))
        self.hist_gate = nn.Parameter(torch.zeros(1))
        self.drop = nn.Dropout(0.05)

    def _refine_memory(self, mem: torch.Tensor, pad_mask: torch.Tensor, enc_hist: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, S, D = mem.shape
        H, Dh = self.n_heads, self.head_dim
        # 1. Learnable AttnRes readout across encoder depth stack enc_hist: (B, S, L_enc, D)
        if enc_hist.dim() == 4 and enc_hist.shape[0] == B and enc_hist.shape[1] == S:
            h_n = self.ar_rms(enc_hist)
            q_a = self.ar_q(self.ar_rms(mem)).unsqueeze(2)  # (B, S, 1, D)
            k_a = self.ar_k(h_n)  # (B, S, L_enc, D)
            logits = (q_a * k_a).sum(dim=-1) / math.sqrt(float(D))  # (B, S, L_enc)
            w_a = torch.softmax(logits.float(), dim=-1).to(enc_hist.dtype).unsqueeze(-1)
            ar_mix = (w_a * enc_hist).sum(dim=2)  # (B, S, D)
            delta_ar = torch.tanh(self.attnres_gate).to(mem.dtype) * ar_mix
        else:
            delta_ar = torch.zeros_like(mem)

        # 2. Shared Looped Transformer refinement (`n_loop` passes over peaks + precursor!)
        x = mem + delta_ar
        attn_mask = None
        if pad_mask is not None:
            attn_mask = torch.zeros((B, 1, 1, S), dtype=x.dtype, device=x.device).masked_fill(
                pad_mask.view(B, 1, 1, S), -1e4
            )
        for t in range(self.n_loop):
            xt = x + self.step_emb[t].to(x.dtype)
            qkv = self.qkv(self.ln_s(xt)).view(B, S, 3, H, Dh).permute(2, 0, 3, 1, 4)
            y = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=attn_mask)
            x = x + self.drop(self.out_s(y.transpose(1, 2).contiguous().view(B, S, D)))
            u, g = self.w12(self.ln_m(x)).chunk(2, dim=-1)
            x = x + self.drop(self.w3(F.silu(g) * u))

        delta_loop = x - (mem + delta_ar)
        if pad_mask is not None:
            delta_ar = delta_ar.masked_fill(pad_mask.unsqueeze(-1), 0.0)
            delta_loop = delta_loop.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        tot_delta = delta_ar + torch.tanh(self.loop_gate).to(mem.dtype) * delta_loop
        mem_out = mem + tot_delta
        hg = torch.tanh(self.hist_gate).to(enc_hist.dtype)
        if enc_hist.dim() == 4 and enc_hist.shape[0] == B and enc_hist.shape[1] == S:
            hist_out = enc_hist + hg * tot_delta.to(enc_hist.dtype).unsqueeze(2)
        else:
            hist_out = enc_hist
        return mem_out, hist_out, tot_delta

    def encode_with_history(self, features, mzs, ints, lengths):
        mem, pad_mask, enc_hist, x_last = type(self.base).encode_with_history(self.base, features, mzs, ints, lengths)
        mem_out, hist_out, tot_delta = self._refine_memory(mem, pad_mask, enc_hist)
        return mem_out, pad_mask, hist_out, x_last + tot_delta.to(x_last.dtype)

    def forward(self, features, mzs, ints, lengths, tgt_in):
        mem, pad_mask, enc_hist, x_last = self.encode_with_history(features, mzs, ints, lengths)
        return self.base.smiles_decoder(
            tgt_in, mem=mem, mem_pad=pad_mask,
            enc_hist=enc_hist if self.base.use_spec_mem_dca else None,
            enc_x_last=x_last if self.base.use_spec_mem_dca else None,
            encoder_norm=self.base.encoder_norm,
        )

    @torch.no_grad()
    def generate(self, features, mzs, ints, lengths, **kw):
        orig = self.base.encode_with_history
        self.base.encode_with_history = self.encode_with_history
        try:
            return self.base.generate(features, mzs, ints, lengths, **kw)
        finally:
            self.base.encode_with_history = orig

    @torch.no_grad()
    def generate_consensus(self, features, mzs, ints, lengths, **kw):
        orig = self.base.encode_with_history
        self.base.encode_with_history = self.encode_with_history
        try:
            return self.base.generate_consensus(features, mzs, ints, lengths, **kw)
        finally:
            self.base.encode_with_history = orig


# ==============================================================================
# 2. EMA Helper + Low-Variance Held-Out Teacher-Forced NLL + Full 214-Mol CV
# ==============================================================================

class ModelEMA:
    """FP32-accurate Exponential Moving Average of trainable floating-point weights (preserves Fourier buffers!)."""

    def __init__(self, model: nn.Module, decay: float = 0.9985) -> None:
        self.decay = float(decay)
        self.shadow: Dict[str, torch.Tensor] = {}
        self.n_updates = 0
        for k, v in model.state_dict().items():
            if v.is_floating_point() and not any(t in k for t in ("fourier", "inv_wl", "wavelength")):
                self.shadow[k] = v.detach().float().cpu().clone()

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.n_updates += 1
        d = min(self.decay, (1.0 + self.n_updates) / (10.0 + self.n_updates))
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach().float().cpu(), alpha=1.0 - d)

    def apply_to_state_dict(self, model: nn.Module) -> Dict[str, torch.Tensor]:
        out = {}
        for k, v in model.state_dict().items():
            if k in self.shadow:
                out[k] = self.shadow[k].to(v.dtype)
            else:
                out[k] = v.detach().cpu().clone()
        return out


def sample_batch_custom(
    ds: ShardDataset,
    bs: int,
    rng: np.random.Generator,
    mode_cfg: str = "balanced",
    rand_smiles_prob: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Sample training batch with optional Heavy-NP/NEG curriculum & Multi-Root Randomized SMILES!"""
    if mode_cfg == "heavynp_neg":
        # 2.5x upsample Heavy-NP (MW>=350) and NEG spectra while keeping timsTOF/open diversity!
        cand_idx = rng.integers(0, ds.n, size=bs * 4)
        valid_c = cand_idx[ds.valid_mask[cand_idx]]
        if len(valid_c) < bs:
            valid_c = np.where(ds.valid_mask)[0]
        w = np.ones(len(valid_c), dtype=np.float64)
        w *= np.where(ds.mw[valid_c] >= 350.0, 2.2, 1.0)
        w *= np.where(ds.mode[valid_c] < 0, 2.0, 1.0)
        w *= np.where(ds.grp[valid_c] == 0, 1.8, 1.0)  # train_tims!
        w /= w.sum()
        idxs = rng.choice(valid_c, size=bs, replace=False, p=w)
    else:
        g_probs = [0.28, 0.16, 0.34, 0.22]
        grps = [g for g in (0, 1, 2, 3) if g in ds.idx_by_grp]
        gp = np.array([g_probs[g] for g in grps], dtype=np.float64)
        gp /= gp.sum()
        chosen_g = rng.choice(grps, size=bs, p=gp)
        idxs = np.array([int(rng.choice(ds.idx_by_grp[int(g)])) for g in chosen_g], dtype=np.int64)

    feats = ds.feat_scaled[idxs]
    mz_list, it_list, lens, tins, touts, smis = [], [], [], [], [], []
    max_p, max_l = 1, 1
    for i in idxs:
        i = int(i)
        s0, s1 = int(ds.off[i]), int(ds.off[i + 1])
        m = ds.mz[s0:s1]
        v = ds.it[s0:s1]
        if len(m) > 96:
            top = np.argsort(-v)[:96]
            m, v = m[top], v[top]
        mz_list.append(m)
        it_list.append(v)
        lens.append(len(m))
        max_p = max(max_p, len(m))

        smi = ds.smiles[i]
        smis.append(smi)
        ti, to = ds.tok_in[i], ds.tok_out[i]
        if rand_smiles_prob > 0.0 and rng.random() < rand_smiles_prob:
            try:
                mol = Chem.MolFromSmiles(smi)
                if mol is not None and mol.GetNumAtoms() >= 3:
                    rs = Chem.MolToSmiles(mol, doRandom=True, canonical=False)
                    ti_r, to_r = ds.tok.encode(rs, max_len=152)
                    if len(ti_r) >= 3:
                        ti = np.asarray(ti_r, dtype=np.int32)
                        to = np.asarray(to_r, dtype=np.int32)
            except Exception:
                pass
        tins.append(ti)
        touts.append(to)
        max_l = max(max_l, len(ti))

    pad_id = int(ds.tok.pad_idx)
    mzs = np.zeros((bs, max_p), dtype=np.float32)
    its = np.zeros((bs, max_p), dtype=np.float32)
    tin = np.full((bs, max_l), pad_id, dtype=np.int64)
    tout = np.full((bs, max_l), pad_id, dtype=np.int64)
    for b in range(bs):
        lp = lens[b]
        mzs[b, :lp] = mz_list[b]
        its[b, :lp] = it_list[b]
        lt = len(tins[b])
        tin[b, :lt] = tins[b]
        tout[b, :lt] = touts[b]
    return feats, mzs, its, np.asarray(lens, dtype=np.int64), tin, tout, smis


@torch.no_grad()
def eval_heldout_tf_nll(model, tok, scaler, items: List[dict], dev: torch.device, is_discrete: bool = False) -> float:
    """Fast, low-variance continuous held-out teacher-forced NLL across ALL items (`~1.5s` on GPU!)."""
    model.eval()
    amp_ok = dev.type == "cuda"
    amp_dt = torch.bfloat16 if (amp_ok and torch.cuda.is_bf16_supported()) else torch.float16
    pad_id = int(tok.pad_idx)
    nlls = []
    for item in items:
        gsmi = str(item.get("gt_smi") or "")
        if not gsmi:
            continue
        ti, to = tok.encode(gsmi, max_len=152)
        if len(ti) < 3:
            continue
        single_items = [it_s[:4] for sp in item["sps"][:4] if (it_s := prep_single_spec(sp, scaler)) is not None and it_s[3] >= 3]
        if not single_items:
            continue
        mer = build_merged_spec_item(item["sps"][:6], scaler)
        anchor = mer[:4] if (mer is not None and mer[3] >= 3) else single_items[0]
        feats, mzs, ints, lens = pack_spec_tensors([anchor], dev)
        tin = torch.tensor([ti], dtype=torch.long, device=dev)
        tout = torch.tensor([to], dtype=torch.long, device=dev)
        if is_discrete:
            with torch.amp.autocast("cuda", enabled=amp_ok, dtype=amp_dt):
                mem, pad_m, eh, xl = type(model.base).encode_with_history(model.base, feats, mzs, ints, lens)
                z_ids = model.sample_thoughts_from_mem(mem, pad_m, eh, xl, num_thoughts=2, temperature=0.8)
            _, smi_lp, _ = model.score_joint_thought_smiles(
                feats.repeat(2, 1), mzs.repeat(2, 1), ints.repeat(2, 1), lens.repeat(2),
                z_ids, tin.repeat(2, 1), tout.repeat(2, 1), pad_id, amp_ok=amp_ok, amp_dt=amp_dt,
            )
            nlls.append(float(-smi_lp.max().item()))
        else:
            with torch.amp.autocast("cuda", enabled=amp_ok, dtype=amp_dt):
                logits = model(feats, mzs, ints, lens, tin)
            lp = F.log_softmax(logits.float(), dim=-1)
            glp = lp.gather(-1, tout.unsqueeze(-1)).squeeze(-1)
            vm = (tout != pad_id).float()
            nlls.append(float(-(glp * vm).sum().item() / max(1.0, vm.sum().item())))
    return float(np.mean(nlls)) if nlls else 9.99


@torch.no_grad()
def eval_full_zero_leak_cv(
    model, tok, scaler, eval_bundle: dict, dev: torch.device, label: str,
    n_unseen: int = 156, n_dm: int = 58, n_cons: int = 12, n_mer: int = 12,
    is_discrete: bool = False, extra_gen_kwargs: Optional[dict] = None,
) -> dict:
    """Full 214-molecule zero-leakage CV (`UNSEEN_156` + `DM_58`) with BOTH continuous NLL + generation metrics!"""
    t0 = time.time()
    gkw = dict(extra_gen_kwargs or {})
    amp_ok = dev.type == "cuda"
    amp_dt = torch.bfloat16 if (amp_ok and torch.cuda.is_bf16_supported()) else torch.float16
    model.eval()

    def _run_cohort(items: List[dict], limit: int) -> dict:
        torch.manual_seed(2026)
        np.random.seed(2026)
        sub = items[:limit]
        nll = eval_heldout_tf_nll(model, tok, scaler, sub, dev, is_discrete=is_discrete)
        tot_raw = tot_valid = tot_mass_ok = 0
        raw_hit = rep_hit = form_hit = tan50 = tan70 = 0
        tan_sum = 0.0
        n_eval = 0
        solved_raw, solved_rep = [], []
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
                fc, mc, ic, lc = pack_spec_tensors(single_items, dev)
                with torch.amp.autocast("cuda", enabled=amp_ok, dtype=amp_dt):
                    gids, _ = model.generate_consensus(fc, mc, ic, lc, num_samples=n_cons, M_per_mol=len(single_items), **gkw)
                arr = gids.detach().cpu().numpy()
                if arr.ndim == 3:
                    arr = arr.reshape(-1, arr.shape[-1])
                for row in arr:
                    s = tok.decode(row.tolist())
                    if s:
                        raw_smis.append(s)
            if n_mer > 0:
                fm, mm_t, im, lm = pack_spec_tensors([anchor_it], dev)
                with torch.amp.autocast("cuda", enabled=amp_ok, dtype=amp_dt):
                    gids = model.generate(
                        fm, mm_t, im, lm, num_samples=n_mer, temperature=0.85, top_p=0.95,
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
            exact_iks, rep_iks, fms = set(), set(), set()
            rc = Counter()
            for rs in raw_smis:
                p = _canon_ik14_mass(rs)
                if p is None:
                    continue
                tot_valid += 1
                csmi, ik, mm_v = p
                rc[csmi] += 1
                if abs(mm_v - tmass) <= tol_da:
                    tot_mass_ok += 1
                    exact_iks.add(ik)
                    rep_iks.add(ik)
                    mc_m = Chem.MolFromSmiles(csmi)
                    if mc_m is not None:
                        fms.add(rdMolDescriptors.CalcMolFormula(mc_m))
            for csmi, _ in rc.most_common(16):
                mc_m = Chem.MolFromSmiles(csmi)
                if mc_m is None:
                    continue
                mm_v = float(rdMolDescriptors.CalcExactMolWt(mc_m))
                if tol_da < abs(tmass - mm_v) <= 60.0:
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
                    mc_m = Chem.MolFromSmiles(csmi)
                    if mc_m is not None:
                        best_t = max(best_t, float(DataStructs.TanimotoSimilarity(MFPGEN.GetFingerprint(mc_m), gfp)))
            tan_sum += best_t
            if best_t >= 0.50:
                tan50 += 1
            if best_t >= 0.70:
                tan70 += 1

        n = max(1, n_eval)
        return {
            "n": n, "tf_nll": round(nll, 4),
            "raw_hit": raw_hit, "raw_pct": round(100.0 * raw_hit / n, 2),
            "rep_hit": rep_hit, "rep_pct": round(100.0 * rep_hit / n, 2),
            "form_pct": round(100.0 * form_hit / n, 2),
            "tan50_pct": round(100.0 * tan50 / n, 2),
            "tan70_pct": round(100.0 * tan70 / n, 2),
            "mean_tan": round(tan_sum / n, 4),
            "valid_pct": round(100.0 * tot_valid / max(1, tot_raw), 1),
            "mass_ok_pct": round(100.0 * tot_mass_ok / max(1, tot_valid), 1),
            "solved_raw_ids": solved_raw, "solved_rep_ids": solved_rep,
        }

    u = _run_cohort(eval_bundle["unseen159"], n_unseen)
    d = _run_cohort(eval_bundle["dm200_fails"], n_dm)
    # Composite CV score combining exact hits + continuous Tanimoto + formula + NLL smoothness!
    comp = round(
        0.45 * (u["rep_pct"] / 100.0)
        + 0.45 * (d["rep_pct"] / 100.0)
        + 0.15 * d["mean_tan"]
        + 0.10 * (d["tan70_pct"] / 100.0)
        + 0.10 * (d["form_pct"] / 100.0)
        - 0.05 * u["tf_nll"],
        4,
    )
    out = {"label": label, "composite_cv": comp, "unseen156": u, "dm58": d, "seconds": round(time.time() - t0, 1)}
    log(
        label,
        f"CV={comp:.4f} | UNSEEN({u['n']}): nll={u['tf_nll']:.3f} raw={u['raw_hit']}({u['raw_pct']:.1f}%) rep={u['rep_hit']}({u['rep_pct']:.1f}%) tan={u['mean_tan']:.3f} | "
        f"DM({d['n']}): nll={d['tf_nll']:.3f} raw={d['raw_hit']}({d['raw_pct']:.1f}%) rep={d['rep_hit']}({d['rep_pct']:.1f}%) form={d['form_pct']:.1f}% tan={d['mean_tan']:.3f} [{out['seconds']}s]",
    )
    return out


# ==============================================================================
# 3. Main Unified Worker Runner (`E1` .. `E8`)
# ==============================================================================

def load_eval_bundle(data_dir: Path) -> dict:
    p_gz = data_dir / "eval_zero_leak_bundle.pkl.gz"
    p_raw = data_dir / "eval_zero_leak_bundle.pkl"
    if p_gz.is_file():
        return pickle.load(gzip.open(p_gz, "rb"))
    return pickle.load(open(p_raw, "rb"))


def _save_v153_fp16_ckpt(out_path: Path, state_dict: dict, raw_ck: dict, arch: str, meta: dict) -> None:
    extra = dict(meta, arch=arch)
    save_fp16_ckpt(raw_ck, state_dict, out_path, extra)


def run_experiment(args: argparse.Namespace) -> None:
    t_start = time.time()
    deadline = t_start + float(args.max_hours) * 3600.0 - 900.0  # reserve 15 min for final full CV + WiSE-FT + save!
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    amp_ok = dev.type == "cuda"
    # Turing T4 (sm_75) reports is_bf16_supported()==True via slow software emulation (NO BF16 Tensor Cores!).
    # Require compute capability >= 8.0 (Ampere/Ada/Hopper: A100/L4/H100) for BF16; use native FP16 Tensor Cores on T4!
    cc_major = torch.cuda.get_device_capability(dev)[0] if amp_ok else 0
    amp_dt = torch.bfloat16 if (amp_ok and cc_major >= 8 and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = amp_ok and (amp_dt == torch.float16)
    grad_scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    exp = args.exp
    log(exp, f"Starting on dev={dev} amp={amp_dt} max_hours={args.max_hours} out={out_dir}")

    data_dir = Path(args.data_dir)
    eval_bundle = load_eval_bundle(data_dir)
    base_ckpt = Path(args.base_ckpt)
    base_model, tok, scaler, raw_ck = load_backbone8_checkpoint(base_ckpt, device=dev)
    sd_base_cpu = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
    ds = ShardDataset(data_dir, tok, scaler, max_rows=args.max_rows)
    rng = np.random.default_rng(args.seed)
    pad_id = int(tok.pad_idx)

    # Determine experiment configuration
    is_discrete = exp in ("E2_DISC_JQ_KL_G8_K6V64", "E6_DISC_JQ_BIGV_K8V128")
    is_latent = exp in ("E1_LATENT_2LAYER_K16_T4", "E5_LATENT_DEEP_T6_MATCH", "E9_RAND_LATENT_T6_COMBO", "E12_RAND_2LAYER_LATENT_K16")
    is_loop = exp in ("E3_LOOP_DEC_ATTNRES", "E10_RAND_LOOP_ATTNRES_COMBO")
    is_grpo = exp == "E8_LONG_KL_GRPO_GARL"
    arch_tag = "standard"
    meta_extra: Dict[str, Any] = {"exp": exp}

    if exp == "E1_LATENT_2LAYER_K16_T4":
        model = build_deep_latent_b8(base_model, n_thoughts=16, n_steps=4, n_layers=2).to(dev)
        arch_tag = "latent_v2"
        meta_extra.update({"n_thoughts": 16, "n_steps": 4, "n_layers": 2})
        n_steps_tot, warmup_base_freeze = (args.steps or 2800), 350
        lr_base, lr_new, q_tsallis = 1.2e-5, 2.0e-4, 0.75
        mbs, ga = (16, 4) if args.vram_gb >= 20 else (8, 8)
    elif exp == "E5_LATENT_DEEP_T6_MATCH":
        model = build_deep_latent_b8(base_model, n_thoughts=12, n_steps=6, n_layers=1).to(dev)
        arch_tag = "latent_v2"
        meta_extra.update({"n_thoughts": 12, "n_steps": 6, "n_layers": 1})
        n_steps_tot, warmup_base_freeze = (args.steps or 2600), 350
        lr_base, lr_new, q_tsallis = 1.2e-5, 2.0e-4, 0.75
        mbs, ga = (12, 5) if args.vram_gb >= 20 else (8, 8)
    elif exp == "E2_DISC_JQ_KL_G8_K6V64":
        model = DiscreteThoughtBackbone8(base_model, n_thought_vocab=64, n_thought_steps=6, rope_preserve=True).to(dev)
        arch_tag = "discrete"
        meta_extra.update({"n_thought_vocab": 64, "n_thought_steps": 6, "rope_preserve": True})
        n_steps_tot, warmup_base_freeze = (args.steps or 2200), 0
        lr_base, lr_new, q_tsallis = 1.0e-5, 1.8e-4, 0.75
        mbs, ga = (8, 4) if args.vram_gb >= 20 else (4, 8)
        G_th = 8
    elif exp == "E6_DISC_JQ_BIGV_K8V128":
        model = DiscreteThoughtBackbone8(base_model, n_thought_vocab=128, n_thought_steps=8, rope_preserve=True).to(dev)
        arch_tag = "discrete"
        meta_extra.update({"n_thought_vocab": 128, "n_thought_steps": 8, "rope_preserve": True})
        n_steps_tot, warmup_base_freeze = (args.steps or 2200), 0
        lr_base, lr_new, q_tsallis = 1.0e-5, 1.8e-4, 0.70
        mbs, ga = (6, 5) if args.vram_gb >= 20 else (4, 8)
        G_th = 6
    elif exp == "E3_LOOP_DEC_ATTNRES":
        model = LoopedAttnResEncoderHook(base_model, n_loop=2, n_heads=8).to(dev)
        arch_tag = "loop_attnres"
        meta_extra.update({"n_loop": 2})
        n_steps_tot, warmup_base_freeze = (args.steps or 2600), 300
        lr_base, lr_new, q_tsallis = 1.2e-5, 2.0e-4, 0.65
        mbs, ga = (16, 4) if args.vram_gb >= 20 else (8, 8)
    elif exp == "E4_RANDSMILES_PAFT_Q65":
        model = base_model.to(dev)
        arch_tag = "standard"
        n_steps_tot, warmup_base_freeze = (args.steps or 3000), 0
        lr_base, lr_new, q_tsallis = 1.5e-5, 1.5e-5, 0.65
        mbs, ga = (16, 4) if args.vram_gb >= 20 else (12, 5)
    elif exp == "E7_HEAVYNP_NEG_CURRIC_PAFT":
        model = base_model.to(dev)
        arch_tag = "standard"
        n_steps_tot, warmup_base_freeze = (args.steps or 3200), 0
        lr_base, lr_new, q_tsallis = 1.2e-5, 1.2e-5, 0.70
        mbs, ga = (16, 4) if args.vram_gb >= 20 else (12, 5)
    elif exp == "E8_LONG_KL_GRPO_GARL":
        model = base_model.to(dev)
        arch_tag = "standard"
        n_steps_tot, warmup_base_freeze = (args.steps or 620), 0
        lr_base, lr_new, q_tsallis = 5.0e-6, 5.0e-6, 0.75
        mbs, ga = (6, 1) if args.vram_gb >= 20 else (4, 1)
    elif exp == "E9_RAND_LATENT_T6_COMBO":
        model = build_deep_latent_b8(base_model, n_thoughts=12, n_steps=6, n_layers=1).to(dev)
        arch_tag = "latent_v2"
        meta_extra.update({"n_thoughts": 12, "n_steps": 6, "n_layers": 1, "rand_smiles": 0.50})
        n_steps_tot, warmup_base_freeze = (args.steps or 2600), 300
        lr_base, lr_new, q_tsallis = 1.3e-5, 2.0e-4, 0.68
        mbs, ga = (12, 5) if args.vram_gb >= 20 else (8, 8)
    elif exp == "E10_RAND_LOOP_ATTNRES_COMBO":
        model = LoopedAttnResEncoderHook(base_model, n_loop=2, n_heads=8).to(dev)
        arch_tag = "loop_attnres"
        meta_extra.update({"n_loop": 2, "rand_smiles": 0.50})
        n_steps_tot, warmup_base_freeze = (args.steps or 2600), 250
        lr_base, lr_new, q_tsallis = 1.3e-5, 2.0e-4, 0.65
        mbs, ga = (16, 4) if args.vram_gb >= 20 else (8, 8)
    elif exp == "E11_RAND_HEAVYNP_PAFT_Q68":
        model = base_model.to(dev)
        arch_tag = "standard"
        meta_extra.update({"rand_smiles": 0.50, "curriculum": "heavynp_neg"})
        n_steps_tot, warmup_base_freeze = (args.steps or 3200), 0
        lr_base, lr_new, q_tsallis = 1.3e-5, 1.3e-5, 0.68
        mbs, ga = (16, 4) if args.vram_gb >= 20 else (12, 5)
    elif exp == "E12_RAND_2LAYER_LATENT_K16":
        model = build_deep_latent_b8(base_model, n_thoughts=16, n_steps=4, n_layers=2).to(dev)
        arch_tag = "latent_v2"
        meta_extra.update({"n_thoughts": 16, "n_steps": 4, "n_layers": 2, "rand_smiles": 0.50, "curriculum": "heavynp_neg"})
        n_steps_tot, warmup_base_freeze = (args.steps or 2000), 250
        lr_base, lr_new, q_tsallis = 1.3e-5, 2.0e-4, 0.68
        mbs, ga = (16, 4) if args.vram_gb >= 20 else (8, 8)
    else:
        raise ValueError(f"Unknown exp: {exp}")

    if args.smoke:
        n_steps_tot = 3
        warmup_base_freeze = 1 if warmup_base_freeze > 0 else 0
        mbs, ga = 2, 1

    # Frozen reference model for KL anchor (E2, E6, E8) — on CPU/GPU lightly
    ref_model = None
    if exp in ("E2_DISC_JQ_KL_G8_K6V64", "E6_DISC_JQ_BIGV_K8V128", "E8_LONG_KL_GRPO_GARL"):
        ref_model, _, _, _ = load_backbone8_checkpoint(base_ckpt, device=dev)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    if is_discrete:
        opt = torch.optim.AdamW(model.param_groups(lr_base, lr_new), weight_decay=0.01, betas=(0.9, 0.98))
    else:
        base_params, new_params = [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if n.startswith("base."):
                base_params.append(p)
            else:
                new_params.append(p)
        opt = torch.optim.AdamW(
            [{"params": base_params, "lr": lr_base}, {"params": new_params, "lr": lr_new}] if (base_params and new_params) else [{"params": (base_params or new_params), "lr": lr_base}],
            weight_decay=0.01, betas=(0.9, 0.98),
        )

    ema = ModelEMA(model, decay=0.9985)
    # Initial Step-0 held-out NLL baseline
    nll0_u = eval_heldout_tf_nll(model, tok, scaler, eval_bundle["unseen159"][: (12 if args.smoke else 156)], dev, is_discrete=is_discrete)
    nll0_d = eval_heldout_tf_nll(model, tok, scaler, eval_bundle["dm200_fails"][: (8 if args.smoke else 58)], dev, is_discrete=is_discrete)
    log(exp, f"Step 0 Baseline Held-Out NLL: UNSEEN={nll0_u:.4f} | DM58={nll0_d:.4f}")

    # Smoothness & convergence tracker
    metrics_path = out_dir / f"metrics_{exp}.jsonl"
    loss_ema = None
    gnorms_win: List[float] = []
    loss_spikes = 0
    best_nll_sum = nll0_u + nll0_d
    best_sd_ema = ema.apply_to_state_dict(model)
    steps_done = 0

    for step in range(1, n_steps_tot + 1):
        if (not args.smoke) and time.time() > deadline:
            log(exp, f"Reached clean wall-clock deadline at step {step-1}/{n_steps_tot} — proceeding to final full CV!")
            break
        steps_done = step
        prog = float(step) / float(max(1, n_steps_tot))

        # 2-stage smooth LR schedule: optional frozen-base warmup so new modules align with zero shock!
        if warmup_base_freeze > 0 and step <= warmup_base_freeze:
            w_p = float(step) / float(warmup_base_freeze)
            if len(opt.param_groups) >= 2:
                opt.param_groups[0]["lr"] = 0.0
                opt.param_groups[1]["lr"] = lr_new * min(1.0, w_p * 2.0)
        else:
            adj_p = float(step - warmup_base_freeze) / float(max(1, n_steps_tot - warmup_base_freeze))
            warm_f = min(1.0, float(step - warmup_base_freeze) / 80.0) if step > warmup_base_freeze else 1.0
            opt.param_groups[0]["lr"] = cosine_sched(adj_p, lr_base, lr_base * 0.08) * warm_f
            if len(opt.param_groups) >= 2:
                opt.param_groups[1]["lr"] = cosine_sched(adj_p, lr_new, lr_new * 0.08) * warm_f

        model.train()
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0

        if is_grpo:
            # Long-Horizon Smooth KL-Regularized Verifiable RDKit Chemistry-Reward GRPO/GARL (`G=12`)
            G_rl = 4 if args.smoke else 12
            feats_np, mzs_np, its_np, lens_np, _, _, smis = sample_batch_custom(ds, mbs, rng, mode_cfg="heavynp_neg")
            feats = torch.from_numpy(feats_np).to(dev)
            mzs = torch.from_numpy(mzs_np).to(dev)
            its = torch.from_numpy(its_np).to(dev)
            lens = torch.from_numpy(lens_np).to(dev)
            model.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=amp_ok, dtype=amp_dt):
                gids = model.generate(feats, mzs, its, lens, num_samples=G_rl, temperature=0.88, top_p=0.95, multi_temp_schedule=False, return_logprobs=False)
            model.train()
            arr = gids.detach().cpu().numpy().reshape(mbs, G_rl, -1)
            rewards = np.zeros((mbs, G_rl), dtype=np.float32)
            tins_all, touts_all, keep_bg = [], [], []
            for b in range(mbs):
                gt_info = compute_chem_gt_info(smis[b], ds.gt_cache)
                for g in range(G_rl):
                    gs = tok.decode(arr[b, g].tolist())
                    r, _ = score_verifiable_chem_reward(gs, gt_info)
                    rewards[b, g] = r
                    ti_g, to_g = tok.encode(gs, max_len=148)
                    if len(ti_g) >= 3:
                        tins_all.append(ti_g)
                        touts_all.append(to_g)
                        keep_bg.append((b, g))
            if keep_bg:
                max_l = max(len(x) for x in tins_all)
                tin_t = torch.full((len(keep_bg), max_l), pad_id, dtype=torch.long, device=dev)
                tout_t = torch.full((len(keep_bg), max_l), pad_id, dtype=torch.long, device=dev)
                b_idx = torch.tensor([b for b, _ in keep_bg], dtype=torch.long, device=dev)
                adv_l = []
                r_mean = rewards.mean(axis=1, keepdims=True)
                r_std = np.maximum(rewards.std(axis=1, keepdims=True), 0.04)
                c_amp = np.clip(np.power(np.clip(r_mean[:, 0], 0.05, 1.0), -0.65), 0.5, 4.0)
                c_amp = c_amp / max(float(c_amp.mean()), 1e-6)
                for idx_k, (b, g) in enumerate(keep_bg):
                    lt = len(tins_all[idx_k])
                    tin_t[idx_k, :lt] = torch.tensor(tins_all[idx_k], dtype=torch.long, device=dev)
                    tout_t[idx_k, :lt] = torch.tensor(touts_all[idx_k], dtype=torch.long, device=dev)
                    adv_l.append(float(c_amp[b] * np.clip((rewards[b, g] - r_mean[b, 0]) / r_std[b, 0], -2.5, 2.5)))
                adv_t = torch.tensor(adv_l, dtype=torch.float32, device=dev)
                vm = (tout_t != pad_id).float()
                with torch.amp.autocast("cuda", enabled=amp_ok, dtype=amp_dt):
                    logits = model(feats[b_idx], mzs[b_idx], its[b_idx], lens[b_idx], tin_t)
                    with torch.no_grad():
                        ref_logits = ref_model(feats[b_idx], mzs[b_idx], its[b_idx], lens[b_idx], tin_t)
                lp = F.log_softmax(logits.float(), dim=-1)
                rlp = F.log_softmax(ref_logits.float(), dim=-1)
                glp = lp.gather(-1, tout_t.clamp(min=0).unsqueeze(-1)).squeeze(-1)
                grlp = rlp.gather(-1, tout_t.clamp(min=0).unsqueeze(-1)).squeeze(-1)
                tok_c = vm.sum(dim=-1).clamp(min=1.0)
                seq_lp = (glp * vm).sum(dim=-1) / tok_c
                # Exact reverse KL penalty per token to prevent mode collapse!
                kl_per_tok = (torch.exp(lp) * (lp - rlp)).sum(dim=-1)
                kl_mean = (kl_per_tok * vm).sum() / vm.sum().clamp(min=1.0)
                loss = -(adv_t * seq_lp).mean() + 0.04 * kl_mean
                grad_scaler.scale(loss).backward()
                step_loss = float(loss.item())
        else:
            for _ in range(ga):
                m_cfg = "heavynp_neg" if exp in ("E7_HEAVYNP_NEG_CURRIC_PAFT", "E9_RAND_LATENT_T6_COMBO", "E10_RAND_LOOP_ATTNRES_COMBO", "E11_RAND_HEAVYNP_PAFT_Q68", "E12_RAND_2LAYER_LATENT_K16") else "balanced"
                rp = 0.50 if exp in ("E4_RANDSMILES_PAFT_Q65", "E9_RAND_LATENT_T6_COMBO", "E10_RAND_LOOP_ATTNRES_COMBO", "E11_RAND_HEAVYNP_PAFT_Q68", "E12_RAND_2LAYER_LATENT_K16") else 0.0
                feats_np, mzs_np, its_np, lens_np, tin_np, tout_np, smis = sample_batch_custom(ds, mbs, rng, mode_cfg=m_cfg, rand_smiles_prob=rp)
                feats = torch.from_numpy(feats_np).to(dev)
                mzs = torch.from_numpy(mzs_np).to(dev)
                its = torch.from_numpy(its_np).to(dev)
                lens = torch.from_numpy(lens_np).to(dev)
                tin = torch.from_numpy(tin_np).to(dev)
                tout = torch.from_numpy(tout_np).to(dev)

                if is_discrete:
                    gq = cosine_sched(prog, 0.85, 0.55) if exp == "E2_DISC_JQ_KL_G8_K6V64" else 0.70
                    tq = cosine_sched(prog, 0.80, 0.65) if exp == "E2_DISC_JQ_KL_G8_K6V64" else 0.70
                    ent_t = cosine_sched(prog, 2.8, 1.5)
                    loss_j, _ = model.forward_commitment_jq(
                        feats, mzs, its, lens, tin, tout, pad_idx=pad_id,
                        num_thoughts=(2 if args.smoke else G_th),
                        garl_q=gq, tsallis_q=tq, ent_beta=0.015, ent_target=ent_t, ent_floor_w=0.15,
                        thought_temp=1.0, amp_ok=amp_ok, amp_dt=amp_dt,
                    )
                    # RoPE-aligned smooth KL anchor on SMILES logits vs frozen base (prevents UNSEEN regression!)
                    with torch.no_grad(), torch.amp.autocast("cuda", enabled=amp_ok, dtype=amp_dt):
                        ref_lg = ref_model(feats, mzs, its, lens, tin)
                        mem_k, pad_k, eh_k, xl_k = type(model.base).encode_with_history(model.base, feats, mzs, its, lens)
                        z1 = model.sample_thoughts_from_mem(mem_k, pad_k, eh_k, xl_k, num_thoughts=1, temperature=0.8)
                    with torch.amp.autocast("cuda", enabled=amp_ok, dtype=amp_dt):
                        mem_c, pad_c, eh_c, xl_c = type(model.base).encode_with_history(model.base, feats, mzs, its, lens)
                        bos_c = torch.full((feats.shape[0], 1), model.base.bos_idx, dtype=torch.long, device=dev)
                        sep_c = torch.full((feats.shape[0], 1), model.smiles_start_id, dtype=torch.long, device=dev)
                        seq_c = torch.cat([bos_c, z1, sep_c, tin[:, 1:]], dim=1)
                        cur_lg = model.base.smiles_decoder(
                            seq_c, mem=mem_c, mem_pad=pad_c,
                            enc_hist=eh_c if model.base.use_spec_mem_dca else None,
                            enc_x_last=xl_c if model.base.use_spec_mem_dca else None,
                            encoder_norm=model.base.encoder_norm,
                        )[:, model.n_thought_steps + 1 :, : model.base_vocab]
                    lp_c = F.log_softmax(cur_lg.float(), dim=-1)
                    lp_r = F.log_softmax(ref_lg.float(), dim=-1)
                    vm = (tout != pad_id).float()
                    kl = ((torch.exp(lp_r) * (lp_r - lp_c)).sum(dim=-1) * vm).sum() / vm.sum().clamp(min=1.0)
                    loss = (loss_j + 0.03 * kl) / float(ga)
                else:
                    with torch.amp.autocast("cuda", enabled=amp_ok, dtype=amp_dt):
                        logits = model(feats, mzs, its, lens, tin)
                    lp = F.log_softmax(logits.float(), dim=-1)
                    vm = (tout != pad_id).float()
                    glp = lp.gather(-1, tout.clamp(min=0).unsqueeze(-1)).squeeze(-1)
                    omq = 1.0 - float(q_tsallis)
                    tok_loss = (1.0 - torch.exp(omq * glp)) / omq if omq > 1e-4 else -glp
                    loss_smi = (tok_loss * vm).sum() / vm.sum().clamp(min=1.0)
                    loss_aux = torch.tensor(0.0, device=dev)
                    if is_latent and getattr(model, "_last_aux_steps", None) is not None:
                        tgt_aux = torch.from_numpy(np.stack([compute_chem_aux_target(s, ds.aux_cache) for s in smis], axis=0)).to(dev)
                        # Deep supervision across ALL latent thinking steps T!
                        aux_st = model._last_aux_steps  # (B, T, 12)
                        loss_aux = F.smooth_l1_loss(aux_st, tgt_aux.unsqueeze(1).expand_as(aux_st))
                    loss = (loss_smi + 0.15 * loss_aux) / float(ga)

                grad_scaler.scale(loss).backward()
                step_loss += float(loss.item())

        grad_scaler.unscale_(opt)
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        if math.isfinite(gn):
            grad_scaler.step(opt)
            grad_scaler.update()
            ema.update(model)
            gnorms_win.append(gn)
            if loss_ema is None:
                loss_ema = step_loss
            else:
                if step_loss > loss_ema * 1.6 and step > 30:
                    loss_spikes += 1
                loss_ema = 0.95 * loss_ema + 0.05 * step_loss
        else:
            grad_scaler.update()
            loss_spikes += 1

        if step % (1 if args.smoke else 50) == 0:
            gn_p95 = float(np.percentile(gnorms_win[-50:], 95)) if gnorms_win else 0.0
            rec = {"step": step, "lr": opt.param_groups[0]["lr"], "loss": round(step_loss, 4), "loss_ema": round(loss_ema or step_loss, 4), "gn_p95": round(gn_p95, 3), "spikes": loss_spikes, "min": round((time.time() - t_start) / 60.0, 1)}
            with open(metrics_path, "a") as mf:
                mf.write(json.dumps(rec) + "\n")
            if step % (1 if args.smoke else 200) == 0:
                log(exp, f"step={step:4d}/{n_steps_tot} loss={step_loss:.4f} ema={rec['loss_ema']:.4f} gn95={gn_p95:.2f} spikes={loss_spikes} [{rec['min']}m]")

        eval_int = 2 if args.smoke else (120 if is_grpo else 400)
        if step % eval_int == 0:
            # Evaluate EMA weights on fast continuous held-out NLL (UNSEEN + DM58)!
            sd_cur = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            sd_ema = ema.apply_to_state_dict(model)
            model.load_state_dict(sd_ema, strict=True)
            nu = eval_heldout_tf_nll(model, tok, scaler, eval_bundle["unseen159"][: (12 if args.smoke else 156)], dev, is_discrete=is_discrete)
            nd = eval_heldout_tf_nll(model, tok, scaler, eval_bundle["dm200_fails"][: (8 if args.smoke else 58)], dev, is_discrete=is_discrete)
            log(exp, f"[EMA VAL step={step}] NLL UNSEEN={nu:.4f} ({nu-nll0_u:+.4f}) | DM58={nd:.4f} ({nd-nll0_d:+.4f})")
            with open(metrics_path, "a") as mf:
                mf.write(json.dumps({"step": step, "val_nll_unseen": round(nu, 4), "val_nll_dm58": round(nd, 4)}) + "\n")
            if (nu + nd) < best_nll_sum or is_grpo:
                best_nll_sum = min(best_nll_sum, nu + nd)
                best_sd_ema = copy.deepcopy(sd_ema)
                _save_v153_fp16_ckpt(out_dir / f"{exp}_best_fp16.pt", best_sd_ema, raw_ck, arch=arch_tag, meta=dict(meta_extra, step=step, val_nll_u=round(nu, 4), val_nll_d=round(nd, 4)))
            model.load_state_dict(sd_cur, strict=True)

    # Final Full 214-Mol Zero-Leakage CV (+ WiSE-FT sweep for standard/latent!)
    sd_final_ema = ema.apply_to_state_dict(model)
    cands_eval = [("final_ema", sd_final_ema)]
    if best_sd_ema is not None:
        cands_eval.append(("best_nll_ema", best_sd_ema))
    if arch_tag == "standard" and not args.smoke:
        cands_eval.append(("wise70_ema", wise_blend_safe(sd_base_cpu, sd_final_ema, 0.70)))
    elif is_latent and not args.smoke:
        sd_base_lat = {f"base.{k}": v for k, v in sd_base_cpu.items()}
        cands_eval.append(("wise70_ema", wise_blend_safe(sd_base_lat, sd_final_ema, 0.70)))

    best_cv_res = None
    best_cv_sd = sd_final_ema
    all_evals = []
    n_u = 4 if args.smoke else 156
    n_d = 4 if args.smoke else 58
    nc = 4 if args.smoke else 12
    nm = 4 if args.smoke else 12
    for cname, csd in cands_eval:
        model.load_state_dict(csd, strict=True)
        res = eval_full_zero_leak_cv(model, tok, scaler, eval_bundle, dev, f"{exp}_{cname}", n_unseen=n_u, n_dm=n_d, n_cons=nc, n_mer=nm, is_discrete=is_discrete)
        all_evals.append(res)
        if best_cv_res is None or res["composite_cv"] > best_cv_res["composite_cv"]:
            best_cv_res = res
            best_cv_sd = csd

    _save_v153_fp16_ckpt(
        out_dir / f"{exp}_winner_fp16.pt",
        best_cv_sd,
        raw_ck,
        arch=arch_tag,
        meta=dict(meta_extra, winner=best_cv_res["label"], composite_cv=best_cv_res["composite_cv"], steps_done=steps_done),
    )
    summary = {
        "exp": exp,
        "arch": arch_tag,
        "steps_done": steps_done,
        "elapsed_min": round((time.time() - t_start) / 60.0, 2),
        "smoothness": {
            "nll0_unseen": round(nll0_u, 4),
            "nll0_dm58": round(nll0_d, 4),
            "grad_norm_p95": round(float(np.percentile(gnorms_win, 95)), 3) if gnorms_win else 0.0,
            "grad_norm_median": round(float(np.median(gnorms_win)), 3) if gnorms_win else 0.0,
            "loss_spikes": loss_spikes,
            "spike_rate_pct": round(100.0 * loss_spikes / max(1, steps_done), 2),
        },
        "winner": best_cv_res,
        "all_evals": all_evals,
    }
    (out_dir / f"{exp}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / f"{exp}_DONE.flag").write_text("OK\n")
    log(exp, f"ALL DONE in {summary['elapsed_min']}m | winner={best_cv_res['label']} CV={best_cv_res['composite_cv']:.4f} spikes={loss_spikes}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--base-ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--vram-gb", type=float, default=16.0)
    ap.add_argument("--max-hours", type=float, default=8.0)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    run_experiment(ap.parse_args())


if __name__ == "__main__":
    main()
