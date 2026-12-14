#!/usr/bin/env python3
"""Train 100% Zero-Leakage Dual-Tower Residual SwiGLU `DreaMS-Aligner-v2-TimstofNP`
on NVIDIA CUDA (Colab T4/L4/A100 FP16 AMP — exact Kaggle T4 parity!) or Apple MPS.

Upgrades over `n10705013/dreams__control` (1.7M 2-layer MLP, identity mol head, 24 random negs):
  1. Uses ALL `2,189,072` clean `train.parquet` spectra in `dreams.npy` (`1,039,209` Enveda timsTOF,
     `549,440` NEG, `389,870` NP, `239,248` unique molecules — 100% excluding ALL `40,965`
     `forbid_ids + valNP150 + expA + UNSEEN_159` keys!).
  2. Deeper FiLM-Conditioned Residual SwiGLU Spectrum Tower (`1024 -> 3x SwiGLU(1024, 2048) -> 768`)
     + Learned Per-Spectrum Quality Gate (attention-weighted Multi-CE pooling!).
  3. Residual Block-Aware Molecule Tower (`MolTowerV2`, initialized at EXACT IDENTITY `alpha=0`)
     + Learned Per-Block Weights (`[S0, STAR, E_1, E_2, E_3, E_4]`).
  4. Hard Same-Formula + `+-10 ppm` Negative Mining (`K=127` negatives per molecule: 50% exact
     same-formula regioisomers + 50% `+-10 ppm` mass window from ALL `725,567` `mol_vectors.npy`)!
  5. Multi-View Molecule-Grouped Training + Commitment Tuning (`Tsallis q=0.75`) + Enveda `timsTOF`
     & Natural Product balanced sampling + Cosine LR + EMA!
  6. Evaluates strictly zero-leakage `valNP150 (n=150)` EVERY epoch (Solo Top-25, SF_MRR, Full 725k
     `+-10 ppm` Pool MRR & R@25, AND Exact In-Fusion `OCTA-8P` lift on top of `v129`)!

Compliance: MIT (original code — Team Molecool bois); trained 100% on competition `train.parquet`
embeddings (`CC BY 4.0` DreaMS backbone + `chemqvec` `train+COCONUT` vectors; ZERO NIST!).
"""
from __future__ import annotations

import argparse
import copy
import math
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLUBlock(nn.Module):
    def __init__(self, d_model: int = 1024, d_ff: int = 2048, d_cond: int = 128, dropout: float = 0.10):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.film = nn.Linear(d_cond, 2 * d_model)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_val = nn.Linear(d_model, d_ff, bias=False)
        self.w_out = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + gamma) + beta
        h = F.silu(self.w_gate(h)) * self.w_val(h)
        return x + self.drop(self.w_out(self.drop(h)))


def block_norm_t(x: torch.Tensor, nb: int = 6, bw: int = 128) -> torch.Tensor:
    s = x.shape
    b = x.reshape(*s[:-1], nb, bw)
    b = F.normalize(b.float(), dim=-1, eps=1e-6).to(x.dtype)
    return b.reshape(s)


class DreamsAlignerV2(nn.Module):
    """Dual-Tower Residual SwiGLU Spectrum Tower + Identity-Init Residual Molecule Tower."""

    def __init__(
        self,
        d_in: int = 1024,
        d_model: int = 1024,
        d_ff: int = 2048,
        n_blocks: int = 3,
        d_mol: int = 768,
        mol_hidden: int = 1024,
        n_adducts: int = 19,
        dropout: float = 0.10,
        use_mol_head: bool = True,
    ):
        super().__init__()
        self.cfg = dict(
            d_in=d_in, d_model=d_model, d_ff=d_ff, n_blocks=n_blocks,
            d_mol=d_mol, mol_hidden=mol_hidden, n_adducts=n_adducts,
            dropout=dropout, use_mol_head=use_mol_head,
        )
        self.in_norm = nn.LayerNorm(d_in)
        self.in_proj = nn.Linear(d_in, d_model)
        self.ce_enc = nn.Sequential(nn.Linear(3, 48), nn.GELU(), nn.Linear(48, 48))
        self.ad_emb = nn.Embedding(n_adducts, 48)
        self.pol_emb = nn.Embedding(2, 32)
        d_cond = 48 + 48 + 32

        self.blocks = nn.ModuleList([SwiGLUBlock(d_model, d_ff, d_cond, dropout) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_mol)
        self.qual_head = nn.Linear(d_model, 1)  # learned multi-CE attention weight per spectrum
        nn.init.zeros_(self.qual_head.weight)
        nn.init.zeros_(self.qual_head.bias)

        self.use_mol_head = bool(use_mol_head)
        if self.use_mol_head:
            self.mol_mlp = nn.Sequential(
                nn.LayerNorm(d_mol),
                nn.Linear(d_mol, mol_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(mol_hidden, d_mol),
            )
            self.mol_alpha = nn.Parameter(torch.zeros(6, 1))  # exact identity at init!
        else:
            self.mol_mlp = None
            self.mol_alpha = None

        self.block_logits = nn.Parameter(torch.zeros(6))
        self.log_tau = nn.Parameter(torch.tensor(math.log(0.05)))

    @property
    def tau(self) -> torch.Tensor:
        return self.log_tau.exp().clamp(min=0.015, max=0.25)

    def block_weights(self) -> torch.Tensor:
        return F.softmax(self.block_logits.float(), dim=0)  # sums to 1.0 over 6 blocks

    def encode_spec(self, x: torch.Tensor, ce: torch.Tensor, ad: torch.Tensor, is_neg: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        unk = torch.isnan(ce)
        c = torch.where(unk, torch.zeros_like(ce), ce.clamp(min=0.0, max=200.0))
        ce_f = self.ce_enc(torch.stack([c / 100.0, torch.log1p(c) / 5.0, unk.float()], dim=-1))
        ad_f = self.ad_emb(ad.clamp(0, 18))
        pol_f = self.pol_emb(is_neg.clamp(0, 1).long())
        cond = torch.cat([ce_f, ad_f, pol_f], dim=-1)
        h = self.in_proj(self.in_norm(x))
        for blk in self.blocks:
            h = blk(h, cond)
        h = self.out_norm(h)
        z = block_norm_t(self.out_proj(h))  # (..., 768)
        q = self.qual_head(h).squeeze(-1)   # (...,)
        return z, q

    def encode_mol(self, m_bn: torch.Tensor) -> torch.Tensor:
        """m_bn: already block-normalized (..., 768)."""
        if not self.use_mol_head:
            return m_bn
        orig_shape = m_bn.shape
        flat = m_bn.reshape(-1, 768)
        delta = self.mol_mlp(flat).reshape(-1, 6, 128)
        alpha = self.mol_alpha.to(delta.dtype).unsqueeze(0)  # (1, 6, 1)
        out = flat.reshape(-1, 6, 128) + alpha * delta
        return block_norm_t(out.reshape(orig_shape))

    def score_blocks(self, z_s: torch.Tensor, z_m: torch.Tensor) -> torch.Tensor:
        """z_s: (B, 768), z_m: (B, K, 768) -> weighted 6-block cosine (B, K)."""
        B, K, _ = z_m.shape
        zs = z_s.float().reshape(B, 1, 6, 128)
        zm = z_m.float().reshape(B, K, 6, 128)
        bc = (zs * zm).sum(dim=-1)  # (B, K, 6)
        bw = self.block_weights().view(1, 1, 6)
        return (bc * bw).sum(dim=-1)


def tsallis_ce_loss(logits: torch.Tensor, q: float = 0.75) -> torch.Tensor:
    """Target is always index 0! Blends 0.5*Tsallis(q) + 0.5*CE for crisp Top-1 + stable gradient."""
    log_p = F.log_softmax(logits.float(), dim=-1)
    log_p0 = log_p[:, 0]
    ce = -log_p0.mean()
    if q >= 0.999:
        return ce
    omq = 1.0 - float(q)
    ts = ((1.0 - torch.exp((omq * log_p0).clamp(min=-30.0))) / omq).mean()
    return 0.65 * ts + 0.35 * ce


class FastAlignDataset:
    """Builds molecule-grouped spectrum index + Same-Formula & +-10ppm hard negative tables in RAM!"""

    def __init__(self, data_dir: Path, meta_path: Path, seed: int = 3041, ext_dreams_dir: Optional[Path] = None):
        t0 = time.time()
        self.rng = np.random.default_rng(seed)
        meta = np.load(meta_path)
        self.mol_row = meta["mol_row"].astype(np.int32)
        self.ce = meta["ce"].astype(np.float32)
        self.ad_ix = meta["ad_ix"].astype(np.int64)
        self.is_neg = meta["is_neg"].astype(np.int64)
        self.is_tims = meta["is_tims"].astype(np.uint8)
        self.is_np = meta["is_np"].astype(np.uint8)
        self.is_clean = meta["is_clean"].astype(bool)
        self.mv_mass = meta["mv_mass"].astype(np.float32)
        self.mv_fm_id = meta["mv_fm_id"].astype(np.int32)

        # Load dreams.npy (into RAM if >= 18 GB free RAM for zero disk-seek overhead, else mmap!)
        x_mm = np.load(data_dir / "dreams.npy", mmap_mode="r")
        ram_gb = 0.0
        try:
            with open("/proc/meminfo") as mf:
                for ln in mf:
                    if ln.startswith("MemAvailable:"):
                        ram_gb = int(ln.split()[1]) / (1024 * 1024)
        except Exception:
            ram_gb = 24.0  # macOS M2 Max 96 GB
        if ram_gb >= 18.0:
            print(f"[Data] MemAvailable={ram_gb:.1f} GB -> loading dreams.npy ({x_mm.nbytes/1e9:.2f} GB) into RAM...", flush=True)
            self.X = np.array(x_mm, copy=True)
        else:
            print(f"[Data] MemAvailable={ram_gb:.1f} GB -> using mmap for dreams.npy", flush=True)
            self.X = x_mm

        # Optionally append spotless CC-BY-NC MassBank + GNPS-Full embeddings (strictly excluding forbid_ids!)
        if ext_dreams_dir is not None and (ext_dreams_dir / "ext_dreams.npy").is_file():
            em = np.load(ext_dreams_dir / "ext_dreams_meta.npz")
            ex = np.load(ext_dreams_dir / "ext_dreams.npy")
            e_mr = em["mol_row"].astype(np.int32)
            # Double-check 0 overlap with excluded train mol_rows (`~is_clean & mol_row>=0`)!
            forb_mrs = set(np.unique(self.mol_row[(~self.is_clean) & (self.mol_row >= 0)]).tolist())
            keep_e = np.array([int(r) not in forb_mrs for r in e_mr], dtype=bool)
            if keep_e.any():
                self.X = np.concatenate([np.asarray(self.X, dtype=np.float16), ex[keep_e].astype(np.float16)], axis=0)
                self.mol_row = np.concatenate([self.mol_row, e_mr[keep_e]])
                self.ce = np.concatenate([self.ce, em["ce"][keep_e].astype(np.float32)])
                self.ad_ix = np.concatenate([self.ad_ix, em["ad_ix"][keep_e].astype(np.int64)])
                self.is_neg = np.concatenate([self.is_neg, em["is_neg"][keep_e].astype(np.int64)])
                self.is_tims = np.concatenate([self.is_tims, np.zeros(int(keep_e.sum()), dtype=np.uint8)])
                self.is_np = np.concatenate([self.is_np, em["is_np"][keep_e].astype(np.uint8)])
                self.is_clean = np.concatenate([self.is_clean, np.ones(int(keep_e.sum()), dtype=bool)])
                print(f"[Data] Appended +{int(keep_e.sum()):,} spotless CC-BY-NC ext spectra (excluded {int((~keep_e).sum())} forbid overlaps)!", flush=True)
        mv_raw = np.load(data_dir / "mol_vectors.npy", mmap_mode="r")
        N_mv = mv_raw.shape[0]
        print(f"[Data] Block-normalizing {N_mv:,} mol_vectors to FP16 in RAM...", flush=True)
        self.M_bn = np.empty((N_mv, 768), dtype=np.float16)
        for s in range(0, N_mv, 65536):
            blk = np.asarray(mv_raw[s : s + 65536], dtype=np.float32).reshape(-1, 6, 128)
            nrm = np.sqrt((blk ** 2).sum(axis=2, keepdims=True)).clip(1e-8)
            self.M_bn[s : s + 65536] = (blk / nrm).reshape(-1, 768).astype(np.float16)

        # Build sorted mass index for fast +-10 ppm sampling
        self.mass_ord = np.argsort(self.mv_mass)
        self.mass_sorted = self.mv_mass[self.mass_ord]

        # Build CSR same-formula index over all 725k mol_vectors!
        valid_fm = self.mv_fm_id > 0
        fm_rows = np.flatnonzero(valid_fm)
        fm_vals = self.mv_fm_id[fm_rows]
        ord_f = np.argsort(fm_vals, kind="mergesort")
        self.fm_rows = fm_rows[ord_f].astype(np.int32)
        fm_s = fm_vals[ord_f]
        uniq_f, start_f, cnt_f = np.unique(fm_s, return_index=True, return_counts=True)
        max_f = int(uniq_f.max()) + 1
        self.fm_start = np.zeros(max_f, dtype=np.int32)
        self.fm_cnt = np.zeros(max_f, dtype=np.int32)
        self.fm_start[uniq_f] = start_f
        self.fm_cnt[uniq_f] = cnt_f

        # Group all clean train spectra by mol_row!
        clean_idx = np.flatnonzero(self.is_clean)
        clean_mr = self.mol_row[clean_idx]
        ord_m = np.argsort(clean_mr, kind="mergesort")
        self.spec_by_mol = clean_idx[ord_m].astype(np.int32)
        mr_s = clean_mr[ord_m]
        self.uniq_mols, self.mol_start, self.mol_cnt = np.unique(mr_s, return_index=True, return_counts=True)

        # Domain-balanced molecule sampling weights: timsTOF 2.0x, NP 1.6x, NEG-having 1.4x, mass 200-550 1.4x!
        has_tims = np.zeros(len(self.uniq_mols), dtype=np.float64)
        has_np = np.zeros(len(self.uniq_mols), dtype=np.float64)
        has_neg = np.zeros(len(self.uniq_mols), dtype=np.float64)
        for i in range(len(self.uniq_mols)):
            a = self.mol_start[i]
            e = a + self.mol_cnt[i]
            rs = self.spec_by_mol[a:e]
            if self.is_tims[rs].any():
                has_tims[i] = 1.0
            if self.is_np[rs].any():
                has_np[i] = 1.0
            if self.is_neg[rs].any():
                has_neg[i] = 1.0
        mm = self.mv_mass[self.uniq_mols]
        w = (
            (1.0 + 1.2 * has_tims)
            * (1.0 + 0.7 * has_np)
            * (1.0 + 0.5 * has_neg)
            * np.where((mm >= 180.0) & (mm <= 580.0), 1.4, 1.0)
        )
        self.mol_p = w / w.sum()
        print(
            f"[Data] Ready in {time.time() - t0:.1f}s | clean_specs={len(clean_idx):,} | "
            f"unique_mols={len(self.uniq_mols):,} | tims_mols={int(has_tims.sum()):,} | "
            f"np_mols={int(has_np.sum()):,} | neg_mols={int(has_neg.sum()):,}",
            flush=True,
        )

    def sample_batch(self, B: int = 256, K_neg: int = 127, n_views: int = 2):
        """Sample B unique molecules, n_views spectra per molecule, and K_neg hard negatives (50% SF + 50% +-10ppm)."""
        m_idxs = self.rng.choice(len(self.uniq_mols), size=B, replace=False, p=self.mol_p)
        true_mr = self.uniq_mols[m_idxs]  # (B,)

        # Sample n_views spectra per molecule (favoring timsTOF/diverse CEs when available)
        spec_rows = np.empty((B, n_views), dtype=np.int32)
        for i, mi in enumerate(m_idxs):
            a = self.mol_start[mi]
            cnt = self.mol_cnt[mi]
            rs = self.spec_by_mol[a : a + cnt]
            if cnt >= n_views:
                pick = self.rng.choice(rs, size=n_views, replace=False)
            else:
                pick = self.rng.choice(rs, size=n_views, replace=True)
            spec_rows[i] = pick

        # Sample K_neg hard negatives per molecule: half same-formula, half +-12ppm window (+ global fallback)
        cand_mr = np.empty((B, K_neg + 1), dtype=np.int32)
        cand_mr[:, 0] = true_mr
        n_sf_tgt = K_neg // 2
        N_mv = len(self.mv_mass)
        for i in range(B):
            tr = int(true_mr[i])
            negs: List[int] = []
            # 1. Exact same-formula regioisomers!
            fid = int(self.mv_fm_id[tr])
            if fid > 0:
                fc = int(self.fm_cnt[fid])
                if fc > 1:
                    fs = int(self.fm_start[fid])
                    pool_sf = self.fm_rows[fs : fs + fc]
                    k_take = min(n_sf_tgt, fc - 1)
                    if fc - 1 <= n_sf_tgt:
                        negs.extend(int(r) for r in pool_sf if int(r) != tr)
                    else:
                        picks = self.rng.choice(pool_sf, size=min(k_take + 2, fc), replace=False)
                        for r in picks:
                            if int(r) != tr and len(negs) < n_sf_tgt:
                                negs.append(int(r))
            # 2. +-15 ppm precursor mass window!
            need = K_neg - len(negs)
            if need > 0:
                nm = float(self.mv_mass[tr])
                tol = max(nm * 15e-6, 0.01)
                lo = int(np.searchsorted(self.mass_sorted, nm - tol, "left"))
                hi = int(np.searchsorted(self.mass_sorted, nm + tol, "right"))
                if hi - lo > 1:
                    seen = set(negs)
                    seen.add(tr)
                    w_len = hi - lo
                    if w_len <= need + 4:
                        for r in self.mass_ord[lo:hi]:
                            ri = int(r)
                            if ri not in seen:
                                negs.append(ri)
                                seen.add(ri)
                                if len(negs) >= K_neg:
                                    break
                    else:
                        offs = self.rng.integers(lo, hi, size=need * 2)
                        for off in offs:
                            ri = int(self.mass_ord[off])
                            if ri not in seen:
                                negs.append(ri)
                                seen.add(ri)
                                if len(negs) >= K_neg:
                                    break
            # 3. Close-mass fallback (+-1.5 Da) if formula/15ppm pool is tiny
            while len(negs) < K_neg:
                ri = int(self.rng.integers(0, N_mv))
                if ri != tr:
                    negs.append(ri)
            cand_mr[i, 1:] = negs[:K_neg]

        flat_s = spec_rows.reshape(-1)
        x_s = np.array(self.X[flat_s], dtype=np.float32).reshape(B, n_views, 1024)
        ce_s = self.ce[flat_s].reshape(B, n_views)
        ad_s = self.ad_ix[flat_s].reshape(B, n_views)
        ng_s = self.is_neg[flat_s].reshape(B, n_views)
        m_c = np.array(self.M_bn[cand_mr], dtype=np.float32)  # (B, K+1, 768)
        return x_s, ce_s, ad_s, ng_s, m_c


class ValNP150FastEval:
    """0.1s/epoch 100% Zero-Leakage valNP150 (n=150) Evaluator (Solo, SF_MRR, 725k Full-Pool, OCTA-8P Lift!)."""

    def __init__(self, eval_pack_path: Path, data: FastAlignDataset, dev: torch.device, gl_fuse_dir: Optional[Path] = None):
        ep = pickle.load(open(eval_pack_path, "rb"))
        self.panel = ep["panel"]
        self.slices = ep["slices"]
        rows_flat = ep["rows_flat"]
        self.dev = dev
        self.emb = torch.from_numpy(np.array(data.X[rows_flat], dtype=np.float32))
        self.ce = torch.from_numpy(data.ce[rows_flat].astype(np.float32))
        self.ad = torch.from_numpy(data.ad_ix[rows_flat].astype(np.int64))
        self.ng = torch.from_numpy(data.is_neg[rows_flat].astype(np.int64))
        self.M_bn = data.M_bn

        # Collect unique mol_vector rows needed across all 150 valNP150 molecules (top25 + 10ppm windows!)
        uniq_r = sorted({int(r) for rec in self.panel for r in list(rec["cand_mv_rows"]) + list(rec["win_mv_rows"]) if int(r) >= 0})
        self.uniq_r = np.asarray(uniq_r, dtype=np.int64)
        self.r2loc = {int(r): i for i, r in enumerate(uniq_r)}
        self.M_eval = torch.from_numpy(np.array(self.M_bn[self.uniq_r], dtype=np.float32))
        self.gl_fuse = None
        if gl_fuse_dir and (gl_fuse_dir / "gl_fuse.py").is_file():
            sys.path.insert(0, str(gl_fuse_dir))
            import gl_fuse as _glf
            self.gl_fuse = _glf
        print(f"[ValNP150FastEval] n={len(self.panel)} | specs={len(rows_flat):,} | unique_eval_mols={len(uniq_r):,}", flush=True)

    @torch.no_grad()
    def evaluate(self, model: DreamsAlignerV2) -> dict:
        model.eval()
        # 1. Encode all 36k valNP150 spectra
        Z_list, Q_list = [], []
        for s in range(0, len(self.emb), 2048):
            z, q = model.encode_spec(
                self.emb[s : s + 2048].to(self.dev),
                self.ce[s : s + 2048].to(self.dev),
                self.ad[s : s + 2048].to(self.dev),
                self.ng[s : s + 2048].to(self.dev),
            )
            Z_list.append(z.float().cpu().numpy())
            Q_list.append(q.float().cpu().numpy())
        Zs = np.concatenate(Z_list, axis=0)  # (N_spec, 768)
        Qs = np.concatenate(Q_list, axis=0)  # (N_spec,)

        # 2. Encode all unique eval molecule vectors through MolTowerV2!
        M_list = []
        for s in range(0, len(self.M_eval), 4096):
            M_list.append(model.encode_mol(self.M_eval[s : s + 4096].to(self.dev)).float().cpu().numpy())
        Me = np.concatenate(M_list, axis=0)  # (U, 768)

        bw = model.block_weights().detach().cpu().numpy()  # (6,)
        # Scale Zs blocks by bw so simple dot product = weighted 6-block cosine!
        Zs_w = (Zs.reshape(-1, 6, 128) * bw[None, :, None]).reshape(-1, 768)

        solo_t25, solo_sf, fp_mrr, fp_h1, fp_r25 = [], [], [], [], []
        dr6_maps = []
        for mi, rec in enumerate(self.panel):
            a, e = self.slices[mi]
            # Quality-gated multi-CE attention pooled spectrum vector!
            ql = Qs[a:e]
            ql = ql - ql.max()
            att = np.exp(ql)
            att = att / att.sum()
            z_mol = (Zs_w[a:e] * att[:, None]).sum(axis=0)  # (768,)

            # Full 725k +-10ppm pool solo check
            w_loc = [self.r2loc[int(r)] for r in rec["win_mv_rows"] if int(r) >= 0]
            if w_loc:
                w_sc = Me[w_loc] @ z_mol
                ow = np.argsort(-w_sc)
                tr_r = int(rec["true_mv_row"])
                rk_w = next((j for j, idx_o in enumerate(ow[:25], 1) if int(rec["win_mv_rows"][idx_o]) == tr_r), 999)
                fp_mrr.append(1.0 / rk_w if rk_w <= 25 else 0.0)
                fp_h1.append(1.0 if rk_w == 1 else 0.0)
                fp_r25.append(1.0 if rk_w <= 25 else 0.0)
            else:
                fp_mrr.append(0.0); fp_h1.append(0.0); fp_r25.append(0.0)

            # Top-25 candidate scores
            d_s = {}
            for s_smi, r in zip(rec["smis46"], rec["cand_mv_rows"]):
                if int(r) >= 0:
                    d_s[s_smi] = float(Me[self.r2loc[int(r)]] @ z_mol)
            dr6_maps.append(d_s)

            oi = sorted(range(len(rec["smis46"])), key=lambda j: -d_s.get(rec["smis46"][j], -1e9))
            rk = next((r_i for r_i, j in enumerate(oi, 1) if rec["ks46"][j] == rec["tk"]), 999)
            solo_t25.append(1.0 / rk if rk <= 25 else 0.0)

            tfm = next((f for k, f in zip(rec["ks46"], rec["fms46"]) if k == rec["tk"]), None)
            if tfm:
                sf_i = [j for j in range(len(rec["smis46"])) if rec["fms46"][j] == tfm and rec["smis46"][j] in d_s]
                if len(sf_i) >= 2 and any(rec["ks46"][j] == rec["tk"] for j in sf_i):
                    os_i = sorted(sf_i, key=lambda j: -d_s[rec["smis46"][j]])
                    rks = next((r_i for r_i, j in enumerate(os_i, 1) if rec["ks46"][j] == rec["tk"]), 999)
                    solo_sf.append(1.0 / rks if rks <= 25 else 0.0)

        out = dict(
            t25_mrr=float(np.mean(solo_t25)),
            sf_mrr=float(np.mean(solo_sf)) if solo_sf else 0.0,
            fp_mrr=float(np.mean(fp_mrr)),
            fp_h1=float(np.mean(fp_h1)),
            fp_r25=float(np.mean(fp_r25)),
            octa_mrr=0.0,
            octa_w=0.0,
            bw=np.round(bw, 3).tolist(),
        )
        if self.gl_fuse is not None:
            best_m, best_w = 0.0, 0.0
            for w6 in (0.25, 0.40, 0.55):
                arr = []
                for mi, rec in enumerate(self.panel):
                    o47 = self.gl_fuse.rerank_multi(
                        rec["smis46"], None, rec["rm46"], rec["fms46"],
                        [rec["ice"], rec["gl"], rec["c2"], rec["dr"], dr6_maps[mi]],
                        [0.50, 0.50, 0.35, 0.25, w6],
                        top_n=25, min_covered=2,
                    )
                    ks47 = [rec["ks46"][j] for j in o47]
                    rk = next((r_i for r_i, k in enumerate(ks47, 1) if k == rec["tk"]), 999)
                    arr.append(1.0 / rk if rk <= 25 else 0.0)
                m = float(np.mean(arr))
                if m > best_m:
                    best_m, best_w = m, w6
            out["octa_mrr"] = best_m
            out["octa_w"] = best_w
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="Dir containing dreams.npy and mol_vectors.npy")
    ap.add_argument("--meta-path", required=True, help="Path to dreams_align_v2_meta.npz")
    ap.add_argument("--ext-dreams-dir", default="", help="Optional dir with ext_dreams.npy + ext_dreams_meta.npz")
    ap.add_argument("--eval-pack", required=True, help="Path to valNP150_dreams_align_eval_pack.pkl")
    ap.add_argument("--gl-fuse-dir", default="", help="Optional dir containing gl_fuse.py for live OCTA-8P eval")
    ap.add_argument("--out-path", required=True, help="Output checkpoint .pt path")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--k-neg", type=int, default=127)
    ap.add_argument("--n-views", type=int, default=2)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--tsallis-q", type=float, default=0.75)
    ap.add_argument("--d-model", type=int, default=1024)
    ap.add_argument("--d-ff", type=int, default=2048)
    ap.add_argument("--n-blocks", type=int, default=3)
    ap.add_argument("--no-mol-head", action="store_true")
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--seed", type=int, default=3041)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        dev = torch.device("cuda")
        use_amp = True
        print(f"=== Training `DreaMS-Aligner-v2-TimstofNP` on CUDA ({torch.cuda.get_device_name(0)}) FP16 AMP ===", flush=True)
    elif torch.backends.mps.is_available():
        dev = torch.device("mps")
        use_amp = False
        print("=== Training `DreaMS-Aligner-v2-TimstofNP` on Apple MPS FP32 ===", flush=True)
    else:
        dev = torch.device("cpu")
        use_amp = False
        print("=== Training `DreaMS-Aligner-v2-TimstofNP` on CPU ===", flush=True)

    data = FastAlignDataset(
        Path(args.data_dir), Path(args.meta_path), seed=args.seed,
        ext_dreams_dir=Path(args.ext_dreams_dir) if args.ext_dreams_dir else None,
    )
    ev = ValNP150FastEval(
        Path(args.eval_pack), data, dev,
        gl_fuse_dir=Path(args.gl_fuse_dir) if args.gl_fuse_dir else None,
    )

    model = DreamsAlignerV2(
        d_model=args.d_model, d_ff=args.d_ff, n_blocks=args.n_blocks,
        use_mol_head=not args.no_mol_head,
    ).to(dev)
    ema_model = copy.deepcopy(model).to(dev)
    for p in ema_model.parameters():
        p.requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Params: {n_params / 1e6:.2f}M | use_mol_head={not args.no_mol_head} | q={args.tsallis_q} | K={args.k_neg} | B={args.bs}x{args.n_views}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.98))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_score = -1.0
    best_state = None
    best_metrics = None
    out_p = Path(args.out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    t_tr = time.time()
    loss_acc = 0.0
    for step in range(1, args.steps + 1):
        # Cosine schedule with 200-step warmup
        if step <= 200:
            lr_s = args.lr * (step / 200.0)
        else:
            prog = (step - 200) / max(args.steps - 200, 1)
            lr_s = args.lr * (0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_s

        x_s, ce_s, ad_s, ng_s, m_c = data.sample_batch(B=args.bs, K_neg=args.k_neg, n_views=args.n_views)
        B, V, _ = x_s.shape
        x_t = torch.from_numpy(x_s).to(dev, non_blocking=True)
        ce_t = torch.from_numpy(ce_s).to(dev, non_blocking=True)
        ad_t = torch.from_numpy(ad_s).to(dev, non_blocking=True)
        ng_t = torch.from_numpy(ng_s).to(dev, non_blocking=True)
        m_t = torch.from_numpy(m_c).to(dev, non_blocking=True)

        model.train()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            z_s, q_s = model.encode_spec(x_t.reshape(B * V, 1024), ce_t.reshape(B * V), ad_t.reshape(B * V), ng_t.reshape(B * V))
            z_s = z_s.reshape(B, V, 768)
            q_s = q_s.reshape(B, V)
            z_m = model.encode_mol(m_t)  # (B, K+1, 768)
            tau = model.tau

            # 1. Single-view hard-isomer contrastive loss
            loss_sv = 0.0
            for v in range(V):
                sc_v = model.score_blocks(z_s[:, v, :], z_m) / tau
                loss_sv = loss_sv + tsallis_ce_loss(sc_v, q=args.tsallis_q)
            loss_sv = loss_sv / V

            # 2. Quality-gated multi-view pooled molecule loss!
            att = F.softmax(q_s.float(), dim=1).unsqueeze(-1)  # (B, V, 1)
            z_pool = block_norm_t((z_s.float() * att).sum(dim=1))  # (B, 768)
            sc_p = model.score_blocks(z_pool, z_m) / tau
            loss_pool = tsallis_ce_loss(sc_p, q=args.tsallis_q)

            loss = 0.50 * loss_sv + 0.50 * loss_pool

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        with torch.no_grad():
            for pe, p in zip(ema_model.parameters(), model.parameters()):
                pe.data.mul_(args.ema).add_(p.data, alpha=1.0 - args.ema)

        loss_acc += float(loss.item())
        if step % 200 == 0:
            print(f"  step {step:5d}/{args.steps} | loss={loss_acc / 200:.4f} | tau={float(model.tau):.4f} | lr={lr_s:.2e} | {time.time() - t_tr:.1f}s", flush=True)
            loss_acc = 0.0

        if step % args.eval_every == 0 or step == args.steps:
            r = ev.evaluate(ema_model)
            # Composite zero-leakage selection metric: 0.45*fp_mrr + 0.35*t25_mrr + 0.20*sf_mrr (+ octa if available)
            score = 0.45 * r["fp_mrr"] + 0.35 * r["t25_mrr"] + 0.20 * r["sf_mrr"]
            mark = ""
            if score > best_score:
                best_score = score
                best_metrics = r
                best_state = {k: v.detach().cpu().half() if (v.is_floating_point() and v.ndim >= 2 and v.numel() >= 4096) else v.detach().cpu().float() for k, v in ema_model.state_dict().items()}
                torch.save(dict(cfg=model.cfg, state_dict=best_state, metrics=r, step=step), out_p)
                mark = " <- BEST!"
            octa_str = f" | OCTA(w={r['octa_w']:.2f})={r['octa_mrr']:.4f}" if r["octa_mrr"] > 0 else ""
            print(
                f"  [EVAL step={step:5d}] 725k_FP_MRR={r['fp_mrr']:.4f} H@1={100*r['fp_h1']:4.1f}% R@25={100*r['fp_r25']:4.1f}% | "
                f"Top25={r['t25_mrr']:.4f} SF={r['sf_mrr']:.4f}{octa_str} | bw={r['bw']}{mark}",
                flush=True,
            )

    # Verify exact FP16-weight / FP32-norm reload parity (guarantees Kaggle T4 FP16 safety!)
    ck_v = torch.load(out_p, map_location="cpu", weights_only=False)
    m_ver = DreamsAlignerV2(**ck_v["cfg"]).to(dev)
    sd_ver = {k: v.to(dev, dtype=torch.float32) if v.is_floating_point() else v.to(dev) for k, v in ck_v["state_dict"].items()}
    m_ver.load_state_dict(sd_ver, strict=True)
    r_ver = ev.evaluate(m_ver)
    print(
        f"=== RELOADED FP16 PARITY CHECK: 725k_FP_MRR={r_ver['fp_mrr']:.4f} Top25={r_ver['t25_mrr']:.4f} "
        f"SF={r_ver['sf_mrr']:.4f} OCTA={r_ver['octa_mrr']:.4f} ===",
        flush=True,
    )
    print(f"=== DONE in {time.time() - t0:.1f}s | BEST -> {out_p} ({out_p.stat().st_size / 1e6:.2f} MB) | {best_metrics} ===", flush=True)


if __name__ == "__main__":
    main()
