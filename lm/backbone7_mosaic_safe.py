"""Backbone-7 (`MOSAIC-SAFE`): Joint Multi-Spectrum Cross-Attention Set-Encoder + Core-First `SAFE`
BRICS-Fragment-Block Decoder + `SAGA` Morgan-Tanimoto CKA + `ROAM/ASH` Diversity-Preserving GRPO (`LIB_WEIGHT = 0.0`).

Synthesizes four Nov 16-19, 2026 research breakthroughs into an orthogonal 4th generative paradigm:
  1. `MOSAIC` Joint Multi-Spectrum Conditioning (`arXiv:2611.22098v2`):
     - Encodes up to `M = 4` coupled scans of the same molecule simultaneously (low/mid/high CE +
       both `+` and `-` polarities) through a 2-layer Cross-Scan Set-Transformer with random
       scan-subset masking during training.
  2. Core-First `SAFE` (Sequential Attachment-based Fragment Embedding) Block Decoding:
     - Cleaves retrosynthetic BRICS single non-ring bonds into self-contained chemical blocks
       ordered from heaviest ring-rich core to peripheral substituents, connected via `%20..%29`
       ring-closure markers + `.` block separator (`vocab_size = 308`, warm-started 99.7% from `B4-v1`).
     - Eliminates 50-token open-parenthesis failures on `400-850 Da` natural products while remaining
       100.0% natively parsable by `Chem.MolFromSmiles`!
  3. `SAGA` Morgan-Tanimoto Centered Kernel Alignment (`arXiv:2611.21276v1`):
     - Aligns pooled multi-spectrum latent representations with 1024-bit Morgan Tanimoto similarity
       during SFT (`0` inference parameters/latency).
  4. `ROAM-GRPO` + `ASH` Activation-Steered RLVR (`arXiv:2611.25926v1`, `arXiv:2611.23124v1`):
     - Prevents policy mode collapse via intra-group isomer novelty rewards and optimizes a context-free
       `ash_steering_vec` via core-block hinted rollouts when hard heavy-NP targets stall at zero reward.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, BRICS

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lm.backbone4_core_rooted import (
    B4_PEAK_F1234_DIM,
    F1234GyroMemoryRefiner,
    canonical_to_core_rooted_smiles,
    load_frozen_b3_prototype,
    prepare_b4_spectrum_and_f1234,
)
from rdkit.Chem.Descriptors import ExactMolWt


def parse_valid_safe_smiles(raw_safe: str) -> Optional[Tuple[str, str, float, Chem.Mol]]:
    """Parses a generated SAFE (or SMILES) string into a connected canonical `(canon_smi, ik14, exact_mw, mol)`."""
    if not raw_safe:
        return None
    try:
        mol = Chem.MolFromSmiles(raw_safe)
        if mol is None or mol.GetNumHeavyAtoms() < 3:
            return None
        c_smi = Chem.MolToSmiles(mol, canonical=True)
        # Reject disconnected fragments/salts: valid SAFE ring-closures fuse into a single connected c_smi with no '.'!
        if not c_smi or "." in c_smi:
            return None
        ik_full = Chem.MolToInchiKey(mol)
        if not ik_full or len(ik_full) < 14:
            return None
        return c_smi, ik_full[:14], float(ExactMolWt(mol)), mol
    except Exception:
        return None
from lm.c2ms_linegraph import build_leak_free_c2ms_splits, log
from lm.c2ms_v3_physics import (
    DualLineGraphC2MSNetV3,
    V3_SPEC_GLOB_DIM,
    collate_c2ms_v3_records,
    compute_c2ms_v3_metrics,
    extract_c2ms_v3_graph,
    load_c2ms_v3_checkpoint,
)
from lm.model import DecoderConfig, SmilesDecoder
from lm.s2s_train import RobustFeatureScaler, SmilesTokenizer, SpectralSmilesTransformer

RDLogger.DisableLog("rdApp.*")

SAFE_DOT_TOKEN = "."
MOSAIC_MAX_SCANS = 4
MOSAIC_MAX_PEAKS_PER_SCAN = 64
MOSAIC_SCAN_META_DIM = 6


# ==============================================================================
# 1. Core-First Lossless SAFE (Sequential Attachment-based Fragment Embedding)
# ==============================================================================
class SafeSmilesTokenizer:
    """Extends `SmilesTokenizer` (`307` tokens) by 1 slot (`dot_idx = 307` for `.`) with 100% backward compatibility."""

    def __init__(self, base_tok: SmilesTokenizer):
        self.base_tok = base_tok
        self.token_to_id: Dict[str, int] = dict(base_tok.token_to_id)
        if SAFE_DOT_TOKEN not in self.token_to_id:
            self.dot_idx = len(self.token_to_id)
            self.token_to_id[SAFE_DOT_TOKEN] = self.dot_idx
        else:
            self.dot_idx = self.token_to_id[SAFE_DOT_TOKEN]
        self.id_to_token: Dict[int, str] = {v: k for k, v in self.token_to_id.items()}
        self.vocab_size = len(self.token_to_id)
        self.pad_idx = base_tok.pad_idx
        self.bos_idx = base_tok.bos_idx
        self.eos_idx = base_tok.eos_idx
        self.unk_idx = base_tok.unk_idx

    def tokenize(self, safe_smi: str) -> List[str]:
        parts = safe_smi.split(SAFE_DOT_TOKEN)
        out: List[str] = []
        for i, seg in enumerate(parts):
            if i > 0:
                out.append(SAFE_DOT_TOKEN)
            if seg:
                out.extend(self.base_tok.tokenize(seg))
        return out

    def encode_body(self, safe_smi: str, max_tokens: int = 152) -> Optional[List[int]]:
        tks = self.tokenize(safe_smi)
        if not tks or len(tks) > max_tokens or any(t not in self.token_to_id for t in tks):
            return None
        return [self.token_to_id[t] for t in tks]

    def decode(self, ids: Sequence[int]) -> str:
        chars: List[str] = []
        for tid in ids:
            ti = int(tid)
            if ti == self.bos_idx:
                continue
            if ti in (self.eos_idx, self.pad_idx):
                break
            tok_s = self.id_to_token.get(ti, "")
            if tok_s and not tok_s.startswith("<"):
                chars.append(tok_s)
        return "".join(chars)


def canonical_to_safe_smiles(smi: str, max_cuts: int = 4) -> str:
    """Deterministic Core-First SAFE encoder (`100.0%` lossless `InChIKey14` & `ExactMolWt` round-trip).

    Cleaves up to `max_cuts` retrosynthetic BRICS non-ring single bonds keeping every block >= 4 heavy atoms,
    orders blocks from heaviest ring-rich core to peripheral substituents, numbers attachment closures
    `%20..%29` in order of first appearance, and falls back cleanly to `canonical_to_core_rooted_smiles`
    on single-block fused aglycones.
    """
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return smi
    mol = Chem.RemoveHs(mol)
    Chem.RemoveStereochemistry(mol)
    orig_ik = Chem.MolToInchiKey(mol)[:14]

    brics_bonds = list(BRICS.FindBRICSBonds(mol))
    cand_bidxs: List[int] = []
    for (a1, a2), _ in brics_bonds:
        b = mol.GetBondBetweenAtoms(int(a1), int(a2))
        if b is not None and (not b.IsInRing()) and b.GetBondType() == Chem.BondType.SINGLE:
            cand_bidxs.append(b.GetIdx())
    if not cand_bidxs:
        return canonical_to_core_rooted_smiles(smi)

    accepted: List[int] = []
    for bidx in cand_bidxs:
        trial = accepted + [bidx]
        frag_m = Chem.FragmentOnBonds(mol, trial, addDummies=True)
        frags = Chem.GetMolFrags(frag_m, asMols=True, sanitizeFrags=False)
        if all(sum(1 for a in f.GetAtoms() if a.GetAtomicNum() > 0) >= 4 for f in frags):
            accepted = trial
            if len(accepted) >= max_cuts:
                break
    if not accepted:
        return canonical_to_core_rooted_smiles(smi)

    dummy_labels = [(20 + i, 20 + i) for i in range(len(accepted))]
    frag_mol = Chem.FragmentOnBonds(mol, accepted, addDummies=True, dummyLabels=dummy_labels)
    frags = list(Chem.GetMolFrags(frag_mol, asMols=True, sanitizeFrags=True))

    scored_blocks: List[Tuple[Tuple[int, int, str], str]] = []
    for f in frags:
        n_rings = f.GetRingInfo().NumRings()
        n_heavy = sum(1 for a in f.GetAtoms() if a.GetAtomicNum() > 0)
        f_smi = Chem.MolToSmiles(f, canonical=True)
        scored_blocks.append(((-n_rings, -n_heavy, f_smi), f_smi))
    scored_blocks.sort(key=lambda x: x[0])

    blocks_clean: List[str] = []
    for _, bs in scored_blocks:
        s = re.sub(r"\(\[(\d+)\*\]\)", lambda m: f"%{m.group(1)}", bs)
        while True:
            m = re.match(r"^\[(\d+)\*\](\[[^\]]+\]|Br|Cl|[A-Za-z])(.*)$", s)
            if not m:
                break
            num, atom_tok, rest = m.group(1), m.group(2), m.group(3)
            m_rc = re.match(r"^((?:%\d\d|\d)*)(.*)$", rest)
            s = f"{atom_tok}{m_rc.group(1)}%{num}{m_rc.group(2)}"
        s = re.sub(r"\[(\d+)\*\]", lambda m: f"%{m.group(1)}", s)
        blocks_clean.append(s)

    cand_safe = ".".join(blocks_clean)
    remap: Dict[str, str] = {}

    def _renum(m: re.Match) -> str:
        old = m.group(1)
        if old not in remap:
            remap[old] = str(20 + len(remap))
        return f"%{remap[old]}"

    cand_safe = re.sub(r"%(2\d)", _renum, cand_safe)
    m_chk = Chem.MolFromSmiles(cand_safe)
    if m_chk is not None and Chem.MolToInchiKey(m_chk)[:14] == orig_ik:
        return cand_safe
    return canonical_to_core_rooted_smiles(smi)


# ==============================================================================
# 2. SAGA Centered Kernel Alignment Loss (`arXiv:2611.21276v1`)
# ==============================================================================
def compute_saga_tanimoto_cka_loss(z_mol: torch.Tensor, fp_bits: torch.Tensor) -> torch.Tensor:
    """Aligns normalized neural molecule embeddings `z_mol [B, D]` with exact Morgan Tanimoto matrix `[B, B]`."""
    B = z_mol.shape[0]
    if B < 4:
        return z_mol.sum() * 0.0
    z_f = F.normalize(z_mol.float(), dim=-1)
    K = z_f @ z_f.t()  # [B, B] cosine Gram matrix

    fp_f = fp_bits.float()  # [B, 1024] in {0, 1}
    inter = fp_f @ fp_f.t()
    cnt = fp_f.sum(dim=1, keepdim=True)
    union = (cnt + cnt.t() - inter).clamp(min=1.0)
    L = inter / union  # Exact Tanimoto kernel [B, B]

    # Center both Gram matrices: H K H and H L H
    K_c = K - K.mean(dim=0, keepdim=True) - K.mean(dim=1, keepdim=True) + K.mean()
    L_c = L - L.mean(dim=0, keepdim=True) - L.mean(dim=1, keepdim=True) + L.mean()

    hsic = (K_c * L_c).sum()
    norm_k = torch.sqrt((K_c * K_c).sum().clamp(min=1e-8))
    norm_l = torch.sqrt((L_c * L_c).sum().clamp(min=1e-8))
    cka = (hsic / (norm_k * norm_l)).clamp(-1.0, 1.0)
    return 1.0 - cka


# ==============================================================================
# 3. MOSAIC Cross-Scan Set-Encoder & Backbone-7 Network
# ==============================================================================
class MosaicCrossScanFusion(nn.Module):
    """Fuses up to `M=4` coupled scans (multi-CE + dual-polarity) into a unified cross-spectrum memory."""

    def __init__(self, d_model: int = 640, nhead: int = 10, n_layers: int = 2, n_summary: int = 4, dropout: float = 0.06):
        super().__init__()
        self.d_model = d_model
        self.n_summary = n_summary

        self.scan_slot_emb = nn.Embedding(MOSAIC_MAX_SCANS, d_model)
        nn.init.normal_(self.scan_slot_emb.weight, std=0.01)

        self.scan_meta_film = nn.Sequential(
            nn.Linear(MOSAIC_SCAN_META_DIM, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 2 * d_model),
        )
        nn.init.zeros_(self.scan_meta_film[2].weight)
        nn.init.zeros_(self.scan_meta_film[2].bias)

        self.summary_queries = nn.Parameter(torch.randn(1, n_summary, d_model) * 0.02)
        self.ash_steering_vec = nn.Parameter(torch.zeros(1, n_summary, d_model))

        self.fusion_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=d_model * 3,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(n_layers)
        ])
        self.ln_out = nn.LayerNorm(d_model)
        self.fusion_gate = nn.Parameter(torch.tensor(0.08))
        self.summary_gate = nn.Parameter(torch.tensor(0.25))

    def forward(
        self,
        scan_mem: torch.Tensor,       # [B, M, L, D]
        scan_tok_pad: torch.Tensor,   # [B, M, L] True = pad
        scan_valid: torch.Tensor,     # [B, M] True = active scan
        scan_meta: torch.Tensor,      # [B, M, MOSAIC_SCAN_META_DIM]
        apply_ash_steering: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, M, L, D = scan_mem.shape
        dt = scan_mem.dtype
        dev = scan_mem.device

        slot_ids = torch.arange(M, device=dev).clamp(max=MOSAIC_MAX_SCANS - 1)
        slot_e = self.scan_slot_emb(slot_ids).to(dt)[None, :, None, :]
        gm, bt = self.scan_meta_film(scan_meta.to(dt)).chunk(2, dim=-1)
        x = scan_mem * (1.0 + 0.25 * torch.tanh(gm).unsqueeze(2)) + 0.25 * bt.unsqueeze(2) + slot_e

        eff_pad = scan_tok_pad | (~scan_valid.unsqueeze(-1))
        x = x * (~eff_pad).unsqueeze(-1).to(dt)
        x_flat = x.reshape(B, M * L, D)
        pad_flat = eff_pad.reshape(B, M * L)

        # Prepend 4 global multi-spectrum summary tokens (always unpadded -> prevents all-masked softmax NaN!)
        sum_q = self.summary_queries.to(dt).expand(B, -1, -1)
        if apply_ash_steering:
            sum_q = sum_q + self.ash_steering_vec.to(dt)
        full_in = torch.cat([sum_q, x_flat], dim=1)
        full_pad = torch.cat([torch.zeros((B, self.n_summary), dtype=torch.bool, device=dev), pad_flat], dim=1)

        h = full_in
        for lyr in self.fusion_layers:
            h = lyr(h, src_key_padding_mask=full_pad)
        h = self.ln_out(h)

        g_f = torch.tanh(self.fusion_gate).to(dt)
        g_s = torch.tanh(self.summary_gate).to(dt)
        sum_out = sum_q + g_s * h[:, :self.n_summary, :]
        tok_out = (x_flat + g_f * (h[:, self.n_summary:, :] - x_flat)) * (~pad_flat).unsqueeze(-1).to(dt)

        mem_out = torch.cat([sum_out, tok_out], dim=1)
        z_mol = F.normalize(sum_out.float().mean(dim=1), dim=-1)
        return mem_out, full_pad, z_mol


class Backbone7MosaicSafeNet(nn.Module):
    """Multi-Spectrum `MOSAIC` Set-Encoder + Core-First `SAFE` Block Decoder (`vocab_size = 308`)."""

    def __init__(
        self,
        b3_proto: SpectralSmilesTransformer,
        safe_vocab_size: int = 308,
        dropout: float = 0.06,
        use_kmd_vernier: bool = True,
    ):
        super().__init__()
        self.b3_encoder = b3_proto
        for p in self.b3_encoder.parameters():
            p.requires_grad_(False)
        self.d_model = b3_proto.d_model
        self.n_prec_tokens = b3_proto.n_prec_tokens
        self.safe_vocab_size = int(safe_vocab_size)

        self.mem_refiner = F1234GyroMemoryRefiner(
            d_model=b3_proto.d_model,
            nhead=b3_proto.nhead,
            n_prec_tokens=b3_proto.n_prec_tokens,
            dropout=dropout,
            use_kmd_vernier=use_kmd_vernier,
        )
        self.cross_scan_fusion = MosaicCrossScanFusion(
            d_model=b3_proto.d_model,
            nhead=b3_proto.nhead,
            n_layers=2,
            n_summary=4,
            dropout=dropout,
        )

        dec_cfg_d = b3_proto.smiles_decoder.cfg.to_dict()
        dec_cfg_d["vocab_size"] = self.safe_vocab_size
        dec_cfg_d["dropout"] = float(dropout)
        dec_cfg_d["max_len"] = max(int(dec_cfg_d.get("max_len", 160)), 176)
        self.safe_decoder = SmilesDecoder(DecoderConfig(**dec_cfg_d))
        self._warmstart_decoder_from_b3()

        sc_med = getattr(b3_proto, "_scaler_median", None)
        sc_scl = getattr(b3_proto, "_scaler_scale", None)
        self.register_buffer(
            "feat_median_buf",
            torch.as_tensor(sc_med, dtype=torch.float32) if sc_med is not None else torch.zeros(8, dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer(
            "feat_scale_buf",
            torch.as_tensor(sc_scl, dtype=torch.float32) if sc_scl is not None else torch.ones(8, dtype=torch.float32),
            persistent=False,
        )

    @torch.no_grad()
    def _warmstart_decoder_from_b3(self) -> None:
        src = self.b3_encoder.smiles_decoder
        v_old = src.tok_emb.weight.shape[0]
        self.safe_decoder.tok_emb.weight[:v_old].copy_(src.tok_emb.weight)
        if self.safe_vocab_size > v_old:
            init_dot = 0.5 * (src.tok_emb.weight[self.b3_encoder.bos_idx] + src.tok_emb.weight[self.b3_encoder.eos_idx])
            for vi in range(v_old, self.safe_vocab_size):
                self.safe_decoder.tok_emb.weight[vi].copy_(init_dot)
        self.safe_decoder.ln_f.load_state_dict(src.ln_f.state_dict())
        for b_dst, b_src in zip(self.safe_decoder.blocks, src.blocks):
            b_dst.load_state_dict(b_src.state_dict())

    @torch.no_grad()
    def warmstart_from_b4_swa(self, b4_payload: Dict[str, Any]) -> None:
        """Warm-starts `mem_refiner` + `99.7%` of `safe_decoder` directly from `Backbone-4 SWA`."""
        mr_sd = {k: (v.float() if v.is_floating_point() else v) for k, v in b4_payload["mem_refiner"].items()}
        has_kmd = any(k.startswith("kmd_vernier.") for k in mr_sd)
        self.mem_refiner.enable_kmd_vernier(has_kmd or (self.mem_refiner.kmd_vernier is not None))
        self.mem_refiner.load_state_dict(mr_sd, strict=False)

        dec_sd = {
            k: (v.float() if v.is_floating_point() else v)
            for k, v in b4_payload["core_decoder"].items()
            if not k.startswith("_rope.")
        }
        old_emb = dec_sd.pop("tok_emb.weight")
        dec_sd.pop("head.weight", None)
        v_old = old_emb.shape[0]
        dev = self.safe_decoder.tok_emb.weight.device
        dt = self.safe_decoder.tok_emb.weight.dtype
        self.safe_decoder.tok_emb.weight[:v_old].copy_(old_emb.to(dev, dt))
        if self.safe_vocab_size > v_old:
            init_dot = 0.5 * (
                self.safe_decoder.tok_emb.weight[self.b3_encoder.bos_idx]
                + self.safe_decoder.tok_emb.weight[self.b3_encoder.eos_idx]
            )
            for vi in range(v_old, self.safe_vocab_size):
                self.safe_decoder.tok_emb.weight[vi].copy_(init_dot)
        self.safe_decoder._rope = None
        self.safe_decoder.load_state_dict(dec_sd, strict=False)

    def encode_multispec_memory(
        self,
        feat: torch.Tensor,          # [B, M, 8]
        mzs: torch.Tensor,           # [B, M, K]
        ints: torch.Tensor,          # [B, M, K]
        lengths: torch.Tensor,       # [B, M]
        spec_glob: torch.Tensor,     # [B, M, 16]
        peak_f1234: torch.Tensor,    # [B, M, K, 6]
        scan_valid: torch.Tensor,    # [B, M]
        scan_meta: torch.Tensor,     # [B, M, 6]
        apply_ash_steering: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, M, K = mzs.shape
        n_pr = self.n_prec_tokens
        L = n_pr + K
        dev = mzs.device

        flat_valid = scan_valid.reshape(B * M)
        idx_act = torch.nonzero(flat_valid, as_tuple=False).squeeze(-1)
        dt_out = next(self.mem_refiner.parameters()).dtype

        if idx_act.numel() == 0:
            idx_act = torch.zeros(1, dtype=torch.long, device=dev)

        ft_a = feat.reshape(B * M, 8)[idx_act]
        mz_a = mzs.reshape(B * M, K)[idx_act]
        it_a = ints.reshape(B * M, K)[idx_act]
        ln_a = lengths.reshape(B * M)[idx_act].clamp(min=1)
        sg_a = spec_glob.reshape(B * M, V3_SPEC_GLOB_DIM)[idx_act]
        pf_a = peak_f1234.reshape(B * M, K, B4_PEAK_F1234_DIM)[idx_act]

        with torch.no_grad():
            base_m_a, pad_a = self.b3_encoder.encode(ft_a, mz_a, it_a, ln_a)
        # Ensure padded tail matches n_pr + K when max(ln_a) < K
        if base_m_a.shape[1] < L:
            pad_extra = L - base_m_a.shape[1]
            base_m_a = F.pad(base_m_a, (0, 0, 0, pad_extra), value=0.0)
            pad_a = F.pad(pad_a, (0, pad_extra), value=True)

        ref_a = self.mem_refiner(
            base_m_a, pad_a, sg_a, pf_a,
            feat_scaled=ft_a, mzs=mz_a, feat_median=self.feat_median_buf, feat_scale=self.feat_scale_buf,
        )

        scan_mem = torch.zeros((B * M, L, self.d_model), dtype=ref_a.dtype, device=dev)
        scan_pad = torch.ones((B * M, L), dtype=torch.bool, device=dev)
        scan_mem[idx_act] = ref_a
        scan_pad[idx_act] = pad_a

        scan_mem = scan_mem.view(B, M, L, self.d_model)
        scan_pad = scan_pad.view(B, M, L)
        return self.cross_scan_fusion(
            scan_mem, scan_pad, scan_valid, scan_meta, apply_ash_steering=apply_ash_steering
        )

    def forward(
        self,
        feat: torch.Tensor,
        mzs: torch.Tensor,
        ints: torch.Tensor,
        lengths: torch.Tensor,
        spec_glob: torch.Tensor,
        peak_f1234: torch.Tensor,
        scan_valid: torch.Tensor,
        scan_meta: torch.Tensor,
        tgt_in: torch.Tensor,
        apply_ash_steering: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mem, mem_pad, z_mol = self.encode_multispec_memory(
            feat, mzs, ints, lengths, spec_glob, peak_f1234, scan_valid, scan_meta,
            apply_ash_steering=apply_ash_steering,
        )
        logits = self.safe_decoder(tgt_in, mem=mem, mem_pad=mem_pad)
        return logits, z_mol

    def export_compact_fp16_state(self) -> Dict[str, Any]:
        def _to_fp16(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
            return {
                k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu())
                for k, v in sd.items()
                if not k.startswith("_rope.")
            }

        return {
            "arch": "mosaic_safe_v1",
            "safe_vocab_size": self.safe_vocab_size,
            "use_kmd_vernier": self.mem_refiner.kmd_vernier is not None,
            "mem_refiner": _to_fp16(self.mem_refiner.state_dict()),
            "cross_scan_fusion": _to_fp16(self.cross_scan_fusion.state_dict()),
            "safe_decoder": _to_fp16(self.safe_decoder.state_dict()),
        }

    def load_compact_state(self, payload: Dict[str, Any]) -> None:
        self.mem_refiner.enable_kmd_vernier(bool(payload.get("use_kmd_vernier", True)))
        for name, mod in (
            ("mem_refiner", self.mem_refiner),
            ("cross_scan_fusion", self.cross_scan_fusion),
            ("safe_decoder", self.safe_decoder),
        ):
            sd = {k: (v.float() if v.is_floating_point() else v) for k, v in payload[name].items()}
            if hasattr(mod, "_rope"):
                mod._rope = None
            mod.load_state_dict(sd, strict=True)


# ==============================================================================
# 4. Multi-Scan Molecule Preparation, Inference & TF Rescoring
# ==============================================================================
def select_diverse_scans_for_mol(raw_sps: Sequence[Dict[str, Any]], neutral_mass: float, max_scans: int = MOSAIC_MAX_SCANS) -> List[Dict[str, Any]]:
    """Deterministically selects up to `M=4` complementary scans spanning CE ladder + dual polarities!"""
    if not raw_sps:
        return []
    parsed: List[Tuple[int, int, float, int, Dict[str, Any]]] = []
    for idx, sp in enumerate(raw_sps):
        mz = np.asarray(sp.get("mz", ()), dtype=np.float64)
        it = np.asarray(sp.get("it", ()), dtype=np.float64)
        v = np.isfinite(mz) & np.isfinite(it) & (it > 0)
        if not np.any(v):
            continue
        im = 1 if float(sp.get("ion_mode", sp["feat"][0] if "feat" in sp else 1.0)) > 0.0 else -1
        ce = float(sp.get("ce_resolved", sp["feat"][2] if "feat" in sp and len(sp["feat"]) >= 3 else 30.0))
        if not math.isfinite(ce) or ce <= 0:
            ce = 30.0
        pr = float(sp.get("prec", sp["feat"][1] if "feat" in sp and len(sp["feat"]) >= 2 else (neutral_mass + im * 1.007276)))
        parsed.append((im, int(round(pr * 5.0)), ce, idx, sp))
    if not parsed:
        return []

    by_pol: Dict[int, List[Tuple[int, int, float, int, Dict[str, Any]]]] = {1: [], -1: []}
    for tup in parsed:
        by_pol[tup[0]].append(tup)
    dom_pol = 1 if len(by_pol[1]) >= len(by_pol[-1]) else -1
    opp_pol = -dom_pol

    dom_list = sorted(by_pol[dom_pol], key=lambda x: (x[2], x[3]))
    opp_list = sorted(by_pol[opp_pol], key=lambda x: (x[2], x[3]))

    picked: List[Dict[str, Any]] = []
    if opp_list and max_scans >= 2:
        # Reserve up to (max_scans - 1) slots for dominant polarity CE ladder + 1-2 slots for opposite polarity!
        n_opp = 2 if (len(opp_list) >= 2 and len(dom_list) <= 2 and max_scans >= 4) else 1
        n_dom = min(len(dom_list), max_scans - n_opp)
        dom_idxs = np.linspace(0, len(dom_list) - 1, n_dom).round().astype(int).tolist()
        for i in sorted(set(dom_idxs)):
            picked.append(dom_list[i][4])
        opp_idxs = np.linspace(0, len(opp_list) - 1, min(len(opp_list), n_opp)).round().astype(int).tolist()
        for i in sorted(set(opp_idxs)):
            picked.append(opp_list[i][4])
    else:
        n_dom = min(len(dom_list), max_scans)
        dom_idxs = np.linspace(0, len(dom_list) - 1, n_dom).round().astype(int).tolist()
        for i in sorted(set(dom_idxs)):
            picked.append(dom_list[i][4])
    return picked[:max_scans]


def build_mosaic_mol_entry(
    raw_sps: Sequence[Dict[str, Any]],
    neutral_mass: float,
    scaler: RobustFeatureScaler,
    max_scans: int = MOSAIC_MAX_SCANS,
    max_peaks: int = MOSAIC_MAX_PEAKS_PER_SCAN,
) -> Optional[Dict[str, Any]]:
    chosen = select_diverse_scans_for_mol(raw_sps, neutral_mass, max_scans=max_scans)
    if not chosen:
        return None
    sibs_by_pkey: Dict[Tuple[int, int], List[Tuple[np.ndarray, np.ndarray, float]]] = defaultdict(list)
    for sp in raw_sps:
        mz = np.asarray(sp.get("mz", ()), dtype=np.float64)
        it = np.asarray(sp.get("it", ()), dtype=np.float64)
        v = np.isfinite(mz) & np.isfinite(it) & (it > 0)
        if not np.any(v):
            continue
        im = 1 if float(sp.get("ion_mode", sp["feat"][0] if "feat" in sp else 1.0)) > 0.0 else -1
        pr = float(sp.get("prec", sp["feat"][1] if "feat" in sp and len(sp["feat"]) >= 2 else (neutral_mass + im * 1.007276)))
        ce = float(sp.get("ce_resolved", sp["feat"][2] if "feat" in sp and len(sp["feat"]) >= 3 else 30.0))
        if not math.isfinite(ce) or ce <= 0:
            ce = 30.0
        sibs_by_pkey[(im, int(round(pr * 5.0)))].append((mz[v], it[v], ce))

    scan_items: List[Dict[str, Any]] = []
    scan_metas: List[np.ndarray] = []
    has_dual_pol = len({1 if float(s.get("ion_mode", s["feat"][0] if "feat" in s else 1.0)) > 0 else -1 for s in chosen}) >= 2
    n_chosen = len(chosen)

    for sp in chosen:
        mz = np.asarray(sp.get("mz", ()), dtype=np.float64)
        it = np.asarray(sp.get("it", ()), dtype=np.float64)
        im = 1.0 if float(sp.get("ion_mode", sp["feat"][0] if "feat" in sp else 1.0)) > 0.0 else -1.0
        ce = float(sp.get("ce_resolved", sp["feat"][2] if "feat" in sp and len(sp["feat"]) >= 3 else 30.0))
        if not math.isfinite(ce) or ce <= 0:
            ce = 30.0
        if "feat" in sp and len(sp["feat"]) >= 8:
            rf = np.asarray(sp["feat"][:8], dtype=np.float32).copy()
            rf[2] = ce
        else:
            pr = float(sp.get("prec", neutral_mass + (1.007276 if im > 0 else -1.007276)))
            rf = np.array([1.0 if im > 0 else 0.0, pr, ce, float(len(mz)), 0.0, 0.0, pr - neutral_mass, neutral_mass], dtype=np.float32)
        pk = (1 if im > 0 else -1, int(round(float(rf[1]) * 5.0)))
        sibs = sibs_by_pkey.get(pk, [])
        p_d = prepare_b4_spectrum_and_f1234(
            mz, it, rf, scaler, sibling_specs=sibs if len(sibs) >= 2 else None, max_peaks=max_peaks
        )
        scan_items.append(p_d)
        meta_v = np.array([
            1.0 if im > 0 else -1.0,
            float(np.clip(ce / 80.0, 0.0, 2.0)),
            float(math.log1p(len(p_d["mzs"])) / 4.5),
            float(np.clip((float(rf[1]) - neutral_mass) / 25.0, -2.0, 2.0)),
            1.0 if n_chosen >= 2 else 0.0,
            1.0 if has_dual_pol else 0.0,
        ], dtype=np.float32)
        scan_metas.append(meta_v)

    return {
        "scans": scan_items,
        "scan_metas": scan_metas,
        "neutral_mass": float(neutral_mass),
    }


def collate_mosaic_records(recs: Sequence[Dict[str, Any]], pad_idx: int = 0) -> Dict[str, Any]:
    B = len(recs)
    max_m = max(len(r["scans"]) for r in recs)
    max_k = max(max(len(s["mzs"]) for s in r["scans"]) for r in recs)
    max_k = max(max_k, 1)

    feat = np.zeros((B, max_m, 8), dtype=np.float32)
    mzs = np.zeros((B, max_m, max_k), dtype=np.float32)
    ints = np.zeros((B, max_m, max_k), dtype=np.float32)
    lengths = np.ones((B, max_m), dtype=np.int64)
    sg = np.zeros((B, max_m, V3_SPEC_GLOB_DIM), dtype=np.float32)
    pf = np.zeros((B, max_m, max_k, B4_PEAK_F1234_DIM), dtype=np.float32)
    s_val = np.zeros((B, max_m), dtype=bool)
    s_meta = np.zeros((B, max_m, MOSAIC_SCAN_META_DIM), dtype=np.float32)

    has_tgt = "tgt_in" in recs[0]
    max_t = max(len(r["tgt_in"]) for r in recs) if has_tgt else 1
    tgt_in = np.full((B, max_t), pad_idx, dtype=np.int64)
    tgt_out = np.full((B, max_t), pad_idx, dtype=np.int64)
    has_fp = "fp_bits" in recs[0]
    fp_bits = np.zeros((B, 1024), dtype=np.uint8) if has_fp else None

    for i, r in enumerate(recs):
        for mi, (sc, sm) in enumerate(zip(r["scans"], r["scan_metas"])):
            k = len(sc["mzs"])
            s_val[i, mi] = True
            feat[i, mi] = sc["feat"]
            sg[i, mi] = sc["spec_glob"]
            s_meta[i, mi] = sm
            lengths[i, mi] = max(k, 1)
            if k > 0:
                mzs[i, mi, :k] = sc["mzs"]
                ints[i, mi, :k] = sc["ints"]
                pf[i, mi, :k] = sc["peak_f1234"]
        if has_tgt:
            lt = len(r["tgt_in"])
            tgt_in[i, :lt] = r["tgt_in"]
            tgt_out[i, :lt] = r["tgt_out"]
        if has_fp and fp_bits is not None:
            fp_bits[i] = r["fp_bits"]

    out = {
        "feat": torch.from_numpy(feat),
        "mzs": torch.from_numpy(mzs),
        "ints": torch.from_numpy(ints),
        "lengths": torch.from_numpy(lengths),
        "spec_glob": torch.from_numpy(sg),
        "peak_f1234": torch.from_numpy(pf),
        "scan_valid": torch.from_numpy(s_val),
        "scan_meta": torch.from_numpy(s_meta),
        "meta": recs,
    }
    if has_tgt:
        out["tgt_in"] = torch.from_numpy(tgt_in)
        out["tgt_out"] = torch.from_numpy(tgt_out)
    if fp_bits is not None:
        out["fp_bits"] = torch.from_numpy(fp_bits)
    return out


@torch.no_grad()
def score_and_augment_pools_with_backbone7(
    b7_net: Backbone7MosaicSafeNet,
    safe_tok: SafeSmilesTokenizer,
    scaler: RobustFeatureScaler,
    pools: Dict[Any, Dict[str, dict]],
    spec_by_mol: Dict[Any, List[dict]],
    neutral_by_mol: Dict[Any, float],
    device: torch.device,
    num_samples_per_mol: int = 48,
    tf_top_k: int = 84,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Joint Multi-Spectrum SAFE generation (`1` multi-scan forward pass per molecule!) + SAFE TF rescoring."""
    b7_net.eval()
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(device)[0] >= 8) else torch.float16

    mol_list = list(pools.keys())
    mol_entries: List[Tuple[Any, Dict[str, Any]]] = []
    for mk in mol_list:
        sps = spec_by_mol.get(mk, [])
        nm = float(neutral_by_mol.get(mk, 300.0))
        ent = build_mosaic_mol_entry(sps, nm, scaler)
        if ent is not None:
            mol_entries.append((mk, ent))

    out_mol_data: Dict[str, Dict[str, Dict[str, float]]] = {str(mk): {} for mk in mol_list}
    mem_by_mol: Dict[Any, Tuple[torch.Tensor, torch.Tensor]] = {}

    bs = 24
    for st in range(0, len(mol_entries), bs):
        chunk = mol_entries[st : st + bs]
        b_col = collate_mosaic_records([x[1] for x in chunk], pad_idx=safe_tok.pad_idx)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            mem_b, pad_b, _ = b7_net.encode_multispec_memory(
                b_col["feat"].to(device),
                b_col["mzs"].to(device),
                b_col["ints"].to(device),
                b_col["lengths"].to(device),
                b_col["spec_glob"].to(device),
                b_col["peak_f1234"].to(device),
                b_col["scan_valid"].to(device),
                b_col["scan_meta"].to(device),
                apply_ash_steering=True,
            )
            if num_samples_per_mol > 0:
                gen_ids, gen_lp = b7_net.b3_encoder._decode_from_memory(
                    b7_net.safe_decoder,
                    mem_b,
                    pad_b,
                    num_samples=num_samples_per_mol,
                    max_len=154,
                    temperature=0.80,
                    top_p=0.92,
                    use_mt=True,
                )
                gen_ids = gen_ids.reshape(len(chunk), num_samples_per_mol, -1)
                gen_lp = gen_lp.reshape(len(chunk), num_samples_per_mol)
            else:
                gen_ids, gen_lp = None, None

        for bi, (mk, ent) in enumerate(chunk):
            valid_len = int((~pad_b[bi]).nonzero(as_tuple=False).max().item()) + 1
            mem_by_mol[mk] = (
                mem_b[bi : bi + 1, :valid_len, :].detach().cpu(),
                pad_b[bi : bi + 1, :valid_len].detach().cpu(),
            )
            if gen_ids is not None:
                nm_t = float(neutral_by_mol.get(mk, 0.0))
                n_scans_m = max(len(ent["scans"]), 1)
                # Normalize molecule-level rollout vote weight so vote scale matches single-scan B4/B5 (~1 vote per ~12 samples)
                vote_scale = max(1.0, min(float(n_scans_m), 3.0)) * (24.0 / max(float(num_samples_per_mol), 1.0))
                seqs_i = gen_ids[bi].cpu().tolist()
                lps_i = gen_lp[bi].cpu().tolist()
                m_dict = out_mol_data[str(mk)]
                for tids, lpv in zip(seqs_i, lps_i):
                    raw_sf = safe_tok.decode(tids)
                    parsed = parse_valid_safe_smiles(raw_sf)
                    if parsed is None:
                        continue
                    c_smi, ik14, mw, _ = parsed
                    if nm_t > 0.0 and abs(mw - nm_t) > 0.05:
                        continue
                    rec = m_dict.setdefault(ik14, {
                        "smiles": c_smi,
                        "mass": mw,
                        "b7_votes": 0.0,
                        "b7_best_prob": 0.0,
                        "b7_tf_prob": 0.0,
                        "b7_tf_mlp": -20.0,
                        "is_new_from_b7": int(ik14 not in pools[mk]),
                    })
                    rec["b7_votes"] += vote_scale
                    rec["b7_best_prob"] = max(rec["b7_best_prob"], float(math.exp(max(lpv, -40.0))))

    # SAFE Teacher-Forced Rescoring across pool + newly discovered B7 candidates!
    safe_pair_cache: Dict[str, Optional[Tuple[List[int], List[int]]]] = {}

    def _get_safe_pair(c_smi: str) -> Optional[Tuple[List[int], List[int]]]:
        if c_smi in safe_pair_cache:
            return safe_pair_cache[c_smi]
        try:
            sf_s = canonical_to_safe_smiles(c_smi)
            ids = safe_tok.encode_body(sf_s, max_tokens=160)
            if ids is None:
                safe_pair_cache[c_smi] = None
                return None
            pair = ([safe_tok.bos_idx] + ids, ids + [safe_tok.eos_idx])
            safe_pair_cache[c_smi] = pair
            return pair
        except Exception:
            safe_pair_cache[c_smi] = None
            return None

    for mk, _ in mol_entries:
        if mk not in mem_by_mol:
            continue
        nm_t = float(neutral_by_mol.get(mk, 0.0))
        pool = pools[mk]
        m_dict = out_mol_data[str(mk)]
        cand_items: List[Tuple[str, str, float]] = []
        for ik, e in pool.items():
            mw = float(e.get("mass", 0.0))
            if nm_t <= 0.0 or abs(mw - nm_t) <= 0.05:
                prio = float(e.get("votes", 0.0)) + 5.0 * float(e.get("tf_prob_mean", 0.0)) + float(e.get("c2ms_combo", 0.0))
                cand_items.append((str(ik), str(e.get("smiles", "")), prio))
        cand_items.sort(key=lambda x: -x[2])
        cand_items = cand_items[:tf_top_k]
        seen_iks = {x[0] for x in cand_items}
        for ik_b7, r_b7 in m_dict.items():
            if ik_b7 not in seen_iks:
                cand_items.append((ik_b7, str(r_b7["smiles"]), 0.0))

        valid_cands = []
        for ik_s, c_smi, _ in cand_items:
            pr = _get_safe_pair(c_smi)
            if pr is not None:
                valid_cands.append((ik_s, c_smi, pr[0], pr[1]))
        if not valid_cands:
            continue

        C = len(valid_cands)
        max_t = max(len(x[2]) for x in valid_cands)
        tin_np = np.full((C, max_t), safe_tok.pad_idx, dtype=np.int64)
        tout_np = np.full((C, max_t), safe_tok.pad_idx, dtype=np.int64)
        tok_cnt = np.zeros(C, dtype=np.float64)
        for ci, (_, _, tin, tout) in enumerate(valid_cands):
            lt = len(tin)
            tin_np[ci, :lt] = tin
            tout_np[ci, :lt] = tout
            tok_cnt[ci] = float(lt)

        tin_gpu = torch.from_numpy(tin_np).to(device)
        tout_gpu = torch.from_numpy(tout_np).to(device)
        valid_tgt = tout_gpu != safe_tok.pad_idx
        mem_c, pad_c = mem_by_mol[mk]
        mem_d = mem_c.to(device)
        pad_d = pad_c.to(device)

        seq_lps = np.zeros(C, dtype=np.float64)
        for c0 in range(0, C, 64):
            c1 = min(C, c0 + 64)
            cb = c1 - c0
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = b7_net.safe_decoder(tin_gpu[c0:c1], mem=mem_d.expand(cb, -1, -1), mem_pad=pad_d.expand(cb, -1))
            lps = F.log_softmax(logits.float(), dim=-1)
            tok_lp = lps.gather(2, tout_gpu[c0:c1].unsqueeze(-1)).squeeze(-1)
            tok_lp = torch.where(valid_tgt[c0:c1], tok_lp, torch.zeros_like(tok_lp))
            seq_lps[c0:c1] = tok_lp.sum(dim=1).cpu().numpy()

        probs_c = np.exp(np.clip(seq_lps, -50.0, 0.0))
        mlps_c = seq_lps / np.maximum(tok_cnt, 1.0)
        for ci, (ik_s, c_smi, _, _) in enumerate(valid_cands):
            rec = m_dict.setdefault(ik_s, {
                "smiles": c_smi,
                "mass": float(pool[ik_s].get("mass", nm_t)) if ik_s in pool else nm_t,
                "b7_votes": 0.0,
                "b7_best_prob": 0.0,
                "b7_tf_prob": 0.0,
                "b7_tf_mlp": -20.0,
                "is_new_from_b7": int(ik_s not in pool),
            })
            rec["b7_tf_prob"] = float(probs_c[ci])
            rec["b7_tf_mlp"] = float(mlps_c[ci])

    return out_mol_data


# ==============================================================================
# 5. Leak-Free Molecule-Level Trainer (MOSAIC + SAGA SFT/SWA + ROAM/ASH GRPO)
# ==============================================================================
def _worker_safe_tok_and_fp(args: Tuple[str, Dict[str, int], int]) -> Tuple[str, Optional[Tuple[List[int], np.ndarray, List[int]]]]:
    smi, base_t2i, max_tok = args
    try:
        safe_tok = SafeSmilesTokenizer(SmilesTokenizer(base_t2i))
        sf_s = canonical_to_safe_smiles(smi)
        tids = safe_tok.encode_body(sf_s, max_tokens=max_tok)
        if tids is None:
            return smi, None
        m = Chem.MolFromSmiles(smi)
        if m is None:
            return smi, None
        bv = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=1024)
        arr = np.zeros(1024, dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(bv, arr)
        # First SAFE block token prefix (up to first '.' inclusive) for ASH hint-steering during RLVR!
        if safe_tok.dot_idx in tids:
            d_pos = tids.index(safe_tok.dot_idx)
            core_hint = tids[: min(d_pos + 1, 48)]
        else:
            core_hint = tids[: max(4, len(tids) // 3)]
        return smi, (tids, arr, core_hint)
    except Exception:
        return smi, None


def _worker_prep_mosaic_mol(args) -> Tuple[str, Optional[Dict[str, Any]]]:
    ik, raw_sps, nm, med, scl, clp = args
    scaler = RobustFeatureScaler(median=med, scale=scl, clip=clp)
    ent = build_mosaic_mol_entry(raw_sps, nm, scaler, max_scans=MOSAIC_MAX_SCANS, max_peaks=MOSAIC_MAX_PEAKS_PER_SCAN)
    return ik, ent


class MosaicMolDataset(Dataset):
    """Molecule-level dataset with `MOSAIC` random scan-subset masking (`M_keep in 1..M`)."""

    def __init__(
        self,
        mol_keys: Sequence[str],
        mol_smi_map: Dict[str, str],
        mol_entry_map: Dict[str, Dict[str, Any]],
        safe_info_map: Dict[str, Tuple[List[int], np.ndarray, List[int]]],
        bos_idx: int,
        eos_idx: int,
        is_train: bool = True,
        subset_mask_prob: float = 0.35,
    ):
        self.mol_smi_map = mol_smi_map
        self.mol_entry_map = mol_entry_map
        self.safe_info_map = safe_info_map
        self.bos_idx = bos_idx
        self.eos_idx = eos_idx
        self.is_train = is_train
        self.subset_mask_prob = subset_mask_prob
        self.keys: List[str] = []
        self.set_keys(mol_keys)

    def set_keys(self, mol_keys: Sequence[str]) -> None:
        self.keys = [
            str(k) for k in mol_keys
            if str(k) in self.mol_entry_map and self.mol_smi_map.get(str(k), "") in self.safe_info_map
        ]

    def __len__(self) -> int:
        return len(self.keys)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ik = self.keys[idx]
        smi = self.mol_smi_map[ik]
        ent = self.mol_entry_map[ik]
        tids, fp_bits, core_hint = self.safe_info_map[smi]

        scans = list(ent["scans"])
        smetas = list(ent["scan_metas"])
        if self.is_train and len(scans) >= 2 and random.random() < self.subset_mask_prob:
            n_keep = random.randint(1, len(scans))
            chosen_i = sorted(random.sample(range(len(scans)), n_keep))
            scans = [scans[i] for i in chosen_i]
            smetas = [smetas[i].copy() for i in chosen_i]
            if n_keep == 1:
                smetas[0][4] = 0.0
                smetas[0][5] = 0.0

        sp0 = scans[0]
        return {
            "ik14": ik,
            "smi": smi,
            "neutral_mass": ent["neutral_mass"],
            "scans": scans,
            "scan_metas": smetas,
            "fp_bits": fp_bits,
            "core_hint": core_hint,
            "tgt_in": [self.bos_idx] + tids,
            "tgt_out": tids + [self.eos_idx],
            "clean_spec0": sp0["clean_spec"],
            "ion_mode0": 1.0 if float(smetas[0][0]) > 0 else -1.0,
            "adduct0": "[M+H]+" if float(smetas[0][0]) > 0 else "[M-H]-",
            "prec_mz0": float(ent["neutral_mass"] + float(smetas[0][3]) * 25.0),
            "ce_ev0": float(smetas[0][1] * 80.0),
        }


def train_backbone7_mosaic_safe_pipeline(
    data_dir: Path,
    out_dir: Path,
    b3_ckpt_path: Path,
    b4_warmstart_ckpt_path: Optional[Path] = None,
    c2ms_v3_ckpt_path: Optional[Path] = None,
    forbidden_eval_keys: Optional[set] = None,
    sft_epochs: int = 4,
    rlvr_steps: int = 160,
    batch_size: int = 96,
    lr_sft: float = 1.2e-4,
    lr_fusion: float = 2.6e-4,
    lr_rlvr: float = 1.4e-5,
    saga_weight: float = 0.15,
    e180_mol_cap: int = 14000,
    seed: int = 77,
) -> Tuple[Path, Path]:
    import pyarrow.parquet as pq

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(0)[0] >= 8) else torch.float16

    b3_proto, base_tok, scaler, _ = load_frozen_b3_prototype(b3_ckpt_path, device)
    safe_tok = SafeSmilesTokenizer(base_tok)
    model = Backbone7MosaicSafeNet(b3_proto, safe_vocab_size=safe_tok.vocab_size, dropout=0.06, use_kmd_vernier=True).to(device)
    if b4_warmstart_ckpt_path is not None and Path(b4_warmstart_ckpt_path).exists():
        b4_pl = torch.load(b4_warmstart_ckpt_path, map_location="cpu", weights_only=False)
        model.warmstart_from_b4_swa(b4_pl)
        model.to(device)
        log(f"[Backbone-7 MOSAIC-SAFE] Warm-started mem_refiner + 99.7% safe_decoder from {Path(b4_warmstart_ckpt_path).name}")

    splits = build_leak_free_c2ms_splits(data_dir, out_dir, seed=42)
    smiles_arr = splits["smiles_arr"]
    key_arr = splits["key_arr"]
    adduct_arr = splits["adduct_arr"]
    features = splits["features"]
    offsets = splits["offsets"]
    lengths = splits["lengths"]
    mzs = splits["mzs"]
    ints = splits["ints"]
    ce_resolved = splits["ce_resolved"]
    lib_arr = pq.read_table(data_dir / "train_targets.parquet", columns=["ingest_lib"])["ingest_lib"].to_pandas().astype(str).to_numpy()

    forb_eval = {str(k) for k in (forbidden_eval_keys or set())}
    raw_train_idx = np.asarray(splits["train_idx"], dtype=np.int64)
    in_forb = pd.Series(key_arr[raw_train_idx]).astype(str).isin(forb_eval).to_numpy()
    pure_train_rows = raw_train_idx[~in_forb]
    train_key_set = set(pd.unique(key_arr[raw_train_idx]).astype(str).tolist())

    # Unmemorized held-out molecule validation (MD5 < 0.02, 0% seen by B3/B4-v1, 0% overlap with All-450/Hard-NP-500!)
    excl_keys = train_key_set | forb_eval
    all_uniq_k = pd.unique(key_arr[pd.notna(key_arr)])
    val_hash_keys = {
        str(k) for k in all_uniq_k
        if str(k) not in excl_keys and (int(hashlib.md5(str(k).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF) < 0.022
    }
    prec_col = np.asarray(features[:, 1], dtype=np.float64)
    ok_val = (
        pd.notna(smiles_arr)
        & pd.notna(key_arr)
        & (lib_arr != "enveda-np-examples")
        & (np.asarray(lengths) >= 3)
        & (prec_col >= 100.0)
        & (prec_col <= 1000.0)
        & pd.Series(key_arr).astype(str).isin(val_hash_keys).to_numpy()
    )
    val_rows = np.flatnonzero(ok_val)

    # Group rows by molecule (`ik14`) cleanly
    np_mol_rows: Dict[str, List[int]] = defaultdict(list)
    e180_mol_rows: Dict[str, List[int]] = defaultdict(list)
    mol_smi_map: Dict[str, str] = {}
    mol_nm_map: Dict[str, float] = {}

    for r in pure_train_rows.tolist():
        ik = str(key_arr[r])
        smi = str(smiles_arr[r])
        nm = float(features[r, 7])
        if not ik or ik == "nan" or nm <= 40.0:
            continue
        mol_smi_map.setdefault(ik, smi)
        mol_nm_map.setdefault(ik, nm)
        if str(lib_arr[r]) != "enveda-180":
            if len(np_mol_rows[ik]) < 10:
                np_mol_rows[ik].append(int(r))
        else:
            if len(e180_mol_rows[ik]) < 6:
                e180_mol_rows[ik].append(int(r))

    val_np_mol_rows: Dict[str, List[int]] = defaultdict(list)
    val_tims_mol_rows: Dict[str, List[int]] = defaultdict(list)
    for r in val_rows.tolist():
        ik = str(key_arr[r])
        smi = str(smiles_arr[r])
        nm = float(features[r, 7])
        if not ik or ik == "nan" or nm <= 40.0:
            continue
        mol_smi_map.setdefault(ik, smi)
        mol_nm_map.setdefault(ik, nm)
        if str(lib_arr[r]) != "enveda-180":
            if len(val_np_mol_rows[ik]) < 8:
                val_np_mol_rows[ik].append(int(r))
        else:
            if len(val_tims_mol_rows[ik]) < 6:
                val_tims_mol_rows[ik].append(int(r))

    rng = np.random.default_rng(seed)
    val_np_keys = sorted(val_np_mol_rows.keys())[:900]
    val_tims_keys = sorted(val_tims_mol_rows.keys())[:500]
    forb_all = forb_eval | set(val_np_keys) | set(val_tims_keys)
    assert not ((set(np_mol_rows.keys()) | set(e180_mol_rows.keys())) & forb_all), "LEAK IN BACKBONE-7 TRAIN POOL!"

    e180_all_keys = sorted(e180_mol_rows.keys())
    e180_sup_cap = min(len(e180_all_keys), max(e180_mol_cap * 2, 24000))
    if len(e180_all_keys) > e180_sup_cap:
        e_pick = rng.choice(len(e180_all_keys), size=e180_sup_cap, replace=False)
        e180_sup_keys = [e180_all_keys[int(i)] for i in sorted(e_pick.tolist())]
    else:
        e180_sup_keys = e180_all_keys

    active_mol_rows: Dict[str, List[int]] = {}
    for k in np_mol_rows:
        active_mol_rows[k] = np_mol_rows[k]
    for k in e180_sup_keys:
        if k not in active_mol_rows:
            active_mol_rows[k] = e180_mol_rows[k]
    for k in val_np_keys:
        active_mol_rows[k] = val_np_mol_rows[k]
    for k in val_tims_keys:
        active_mol_rows[k] = val_tims_mol_rows[k]

    n_workers = min(8, max(2, (os.cpu_count() or 4)))
    uniq_smis = sorted({mol_smi_map[k] for k in active_mol_rows})
    safe_info_map: Dict[str, Tuple[List[int], np.ndarray, List[int]]] = {}
    with Pool(n_workers) as p_cpu:
        for smi_k, res in p_cpu.imap_unordered(
            _worker_safe_tok_and_fp, [(s, base_tok.token_to_id, 150) for s in uniq_smis], chunksize=400
        ):
            if res is not None:
                safe_info_map[smi_k] = res
    log(f"[Backbone-7 MOSAIC-SAFE] SAFE-tokenized & Morgan-FP cached {len(safe_info_map):,}/{len(uniq_smis):,} unique molecules")

    t_prep = time.time()
    prep_tasks = []
    for ik, r_list in active_mol_rows.items():
        if mol_smi_map[ik] not in safe_info_map:
            continue
        raw_sps = []
        for r in r_list:
            off, ln_r = int(offsets[r]), int(lengths[r])
            mz_r = np.asarray(mzs[off : off + ln_r], dtype=np.float32)
            it_r = np.asarray(ints[off : off + ln_r], dtype=np.float32)
            rf = np.nan_to_num(np.asarray(features[r, :8], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0).copy()
            ce_v = float(ce_resolved[r]) if np.isfinite(ce_resolved[r]) and ce_resolved[r] > 0 else 30.0
            rf[2] = ce_v
            raw_sps.append({
                "mz": mz_r,
                "it": it_r,
                "feat": rf,
                "prec": float(rf[1]),
                "ion_mode": float(rf[0]),
                "adduct": str(adduct_arr[r]),
                "ce_resolved": ce_v,
            })
        prep_tasks.append((ik, raw_sps, mol_nm_map[ik], scaler.median, scaler.scale, scaler.clip))

    mol_entry_map: Dict[str, Dict[str, Any]] = {}
    with Pool(n_workers) as p_cpu:
        for ik, ent in p_cpu.imap_unordered(_worker_prep_mosaic_mol, prep_tasks, chunksize=200):
            if ent is not None:
                mol_entry_map[ik] = ent
    n_multi = sum(1 for e in mol_entry_map.values() if len(e["scans"]) >= 2)
    log(
        f"[Backbone-7 MOSAIC-SAFE] Precomputed {len(mol_entry_map):,} molecule multi-scan sets "
        f"({100.0 * n_multi / max(len(mol_entry_map), 1):.1f}% multi-scan!) in {time.time() - t_prep:.1f}s"
    )

    np_train_keys = [k for k in sorted(np_mol_rows.keys()) if k in mol_entry_map]
    e180_train_keys = [k for k in e180_sup_keys if k in mol_entry_map and k not in np_mol_rows]

    def _sample_epoch_keys(ep_idx: int) -> List[str]:
        rng_e = np.random.default_rng(seed + 313 * ep_idx)
        keys_ep = list(np_train_keys)
        # Oversample heavy natural products (MW >= 350 Da) 2x so multi-block SAFE glycosides/depsides get rich coverage!
        heavy_np = [k for k in np_train_keys if mol_nm_map.get(k, 0.0) >= 350.0]
        keys_ep.extend(heavy_np)
        if len(e180_train_keys) > e180_mol_cap:
            pick_i = rng_e.choice(len(e180_train_keys), size=e180_mol_cap, replace=False)
            keys_ep.extend(e180_train_keys[int(i)] for i in pick_i.tolist())
        else:
            keys_ep.extend(e180_train_keys)
        rng_e.shuffle(keys_ep)
        return keys_ep

    collate_fn = lambda recs: collate_mosaic_records(recs, pad_idx=safe_tok.pad_idx)
    val_np_ds = MosaicMolDataset(val_np_keys, mol_smi_map, mol_entry_map, safe_info_map, safe_tok.bos_idx, safe_tok.eos_idx, is_train=False)
    val_tims_ds = MosaicMolDataset(val_tims_keys, mol_smi_map, mol_entry_map, safe_info_map, safe_tok.bos_idx, safe_tok.eos_idx, is_train=False)
    val_np_ldr = DataLoader(val_np_ds, batch_size=batch_size, shuffle=False, num_workers=2, collate_fn=collate_fn)
    val_tims_ldr = DataLoader(val_tims_ds, batch_size=batch_size, shuffle=False, num_workers=2, collate_fn=collate_fn)

    @torch.no_grad()
    def _eval_dual_sft() -> Tuple[float, float, float, float, float]:
        model.eval()

        def _one(ldr: DataLoader) -> Tuple[float, float]:
            tot_l, tot_t, tot_c = 0.0, 0, 0
            for b in ldr:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    lg, _ = model(
                        b["feat"].to(device), b["mzs"].to(device), b["ints"].to(device), b["lengths"].to(device),
                        b["spec_glob"].to(device), b["peak_f1234"].to(device), b["scan_valid"].to(device),
                        b["scan_meta"].to(device), b["tgt_in"].to(device),
                    )
                    to = b["tgt_out"].to(device)
                    ce = F.cross_entropy(lg.float().view(-1, lg.shape[-1]), to.view(-1), ignore_index=safe_tok.pad_idx, reduction="sum")
                vm = to != safe_tok.pad_idx
                tot_l += float(ce.item())
                tot_t += int(vm.sum().item())
                tot_c += int(((lg.argmax(dim=-1) == to) & vm).sum().item())
            return tot_l / max(tot_t, 1), tot_c / max(tot_t, 1)

        nl_np, ac_np = _one(val_np_ldr)
        nl_tm, ac_tm = _one(val_tims_ldr)
        comp = 0.65 * ac_np + 0.35 * ac_tm
        return nl_np, ac_np, nl_tm, ac_tm, comp

    swa_ckpt_path = out_dir / "backbone7_mosaic_safe_swa_fp16.pt"
    rlvr_ckpt_path = out_dir / "backbone7_mosaic_safe_rlvr_fp16.pt"
    history: List[Dict[str, Any]] = []

    if swa_ckpt_path.exists():
        ck_s = torch.load(swa_ckpt_path, map_location="cpu", weights_only=False)
        model.load_compact_state(ck_s)
        history = list(ck_s.get("history", []))
        best_sft_state = model.export_compact_fp16_state()
        nl0, ac0, nlt0, act0, comp0 = _eval_dual_sft()
        log(f"[Backbone-7 Resume SFT] np_nll={nl0:.4f} np_acc={100*ac0:.2f}% | tims_acc={100*act0:.2f}% | comp={100*comp0:.2f}%")
    else:
        nl0, ac0, nlt0, act0, comp0 = _eval_dual_sft()
        log(f"[Backbone-7 Step-0 Init] np_nll={nl0:.4f} np_acc={100*ac0:.2f}% | tims_acc={100*act0:.2f}% | comp={100*comp0:.2f}%")
        history.append({"stage": "0_init", "np_nll": round(nl0, 5), "np_acc": round(ac0, 5), "tims_acc": round(act0, 5), "comp_acc": round(comp0, 5)})

        train_ds = MosaicMolDataset(_sample_epoch_keys(1), mol_smi_map, mol_entry_map, safe_info_map, safe_tok.bos_idx, safe_tok.eos_idx, is_train=True)
        steps_per_ep = max(1, math.ceil(len(train_ds) / batch_size))
        total_steps = steps_per_ep * sft_epochs
        warmup_steps = max(40, int(0.08 * total_steps))
        freeze_dec_steps = max(30, int(0.25 * steps_per_ep))

        # 3-Group LP-FT: Cross-Scan Fusion + `.` embedding adapt first before full SAFE decoder unfreezes!
        opt_sft = torch.optim.AdamW(
            [
                {"params": list(model.cross_scan_fusion.parameters()), "lr": lr_fusion},
                {"params": list(model.mem_refiner.parameters()), "lr": lr_sft * 0.8},
                {"params": list(model.safe_decoder.parameters()), "lr": lr_sft},
            ],
            betas=(0.9, 0.95),
            weight_decay=1.2e-2,
        )

        def _lr_fus(st: int) -> float:
            if st < warmup_steps:
                return (st + 1) / warmup_steps
            return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(st - warmup_steps, total_steps - warmup_steps) / max(1, total_steps - warmup_steps)))

        def _lr_dec(st: int) -> float:
            if st < freeze_dec_steps:
                return 0.15 * (st + 1) / freeze_dec_steps
            u = st - freeze_dec_steps
            rem = max(1, total_steps - freeze_dec_steps)
            return 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * min(u, rem) / rem))

        sched_sft = torch.optim.lr_scheduler.LambdaLR(opt_sft, [_lr_fus, _lr_fus, _lr_dec])
        scaler_amp = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
        trainable_params = [p for p in model.parameters() if p.requires_grad]

        snaps: List[Tuple[float, float, float, Dict[str, Any]]] = []
        best_comp = -1.0
        best_sft_state = model.export_compact_fp16_state()

        for ep in range(1, sft_epochs + 1):
            if ep > 1:
                train_ds.set_keys(_sample_epoch_keys(ep))
            ldr = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=use_amp, collate_fn=collate_fn)
            model.train()
            model.b3_encoder.eval()
            t_ep = time.time()
            ce_sum, saga_sum, n_st = 0.0, 0.0, 0
            half_step = max(1, len(ldr) // 2)

            for step_i, b in enumerate(ldr, 1):
                opt_sft.zero_grad(set_to_none=True)
                to = b["tgt_out"].to(device, non_blocking=True)
                fp_b = b["fp_bits"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    lg, z_mol = model(
                        b["feat"].to(device, non_blocking=True),
                        b["mzs"].to(device, non_blocking=True),
                        b["ints"].to(device, non_blocking=True),
                        b["lengths"].to(device, non_blocking=True),
                        b["spec_glob"].to(device, non_blocking=True),
                        b["peak_f1234"].to(device, non_blocking=True),
                        b["scan_valid"].to(device, non_blocking=True),
                        b["scan_meta"].to(device, non_blocking=True),
                        b["tgt_in"].to(device, non_blocking=True),
                        apply_ash_steering=False,
                    )
                    ce_loss = F.cross_entropy(lg.float().view(-1, lg.shape[-1]), to.view(-1), ignore_index=safe_tok.pad_idx, label_smoothing=0.01)
                    saga_loss = compute_saga_tanimoto_cka_loss(z_mol, fp_b)
                    loss = ce_loss + saga_weight * saga_loss

                if scaler_amp.is_enabled():
                    scaler_amp.scale(loss).backward()
                    scaler_amp.unscale_(opt_sft)
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    scaler_amp.step(opt_sft)
                    scaler_amp.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                    opt_sft.step()
                sched_sft.step()

                ce_sum += float(ce_loss.item())
                saga_sum += float(saga_loss.item())
                n_st += 1

                if step_i == half_step and ep >= 2:
                    nl_h, ac_h, nlt_h, act_h, cp_h = _eval_dual_sft()
                    st_h = model.export_compact_fp16_state()
                    snaps.append((-cp_h, nl_h, ep - 0.5, st_h))
                    if cp_h > best_comp:
                        best_comp = cp_h
                        best_sft_state = st_h
                    log(f"[Backbone-7 SFT Ep {ep-0.5:.1f}/{sft_epochs}] ce={ce_sum/n_st:.4f} cka={1.0-saga_sum/n_st:.3f} | np_acc={100*ac_h:.2f}% tims_acc={100*act_h:.2f}% comp={100*cp_h:.2f}%")
                    model.train()
                    model.b3_encoder.eval()

            nl_e, ac_e, nlt_e, act_e, cp_e = _eval_dual_sft()
            st_e = model.export_compact_fp16_state()
            snaps.append((-cp_e, nl_e, float(ep), st_e))
            if cp_e > best_comp:
                best_comp = cp_e
                best_sft_state = st_e
            history.append({
                "stage": "sft", "epoch": float(ep), "train_ce": round(ce_sum / max(n_st, 1), 5),
                "train_cka": round(1.0 - saga_sum / max(n_st, 1), 5),
                "np_nll": round(nl_e, 5), "np_acc": round(ac_e, 5), "tims_acc": round(act_e, 5),
                "comp_acc": round(cp_e, 5), "sec": round(time.time() - t_ep, 1),
            })
            log(
                f"[Backbone-7 SFT Ep {ep:.1f}/{sft_epochs}] ce={ce_sum/max(n_st,1):.4f} cka={1.0-saga_sum/max(n_st,1):.3f} | "
                f"np_nll={nl_e:.4f} np_acc={100*ac_e:.2f}% | tims_acc={100*act_e:.2f}% | comp={100*cp_e:.2f}% | {time.time()-t_ep:.1f}s"
            )

        top_snaps = sorted(snaps, key=lambda x: (x[0], x[1]))[:3]
        if len(top_snaps) >= 2:
            avg_st: Dict[str, Any] = {
                "arch": "mosaic_safe_v1",
                "safe_vocab_size": safe_tok.vocab_size,
                "use_kmd_vernier": True,
                "mem_refiner": {},
                "cross_scan_fusion": {},
                "safe_decoder": {},
            }
            for sec_k in ("mem_refiner", "cross_scan_fusion", "safe_decoder"):
                for pk in top_snaps[0][3][sec_k]:
                    t0_p = top_snaps[0][3][sec_k][pk]
                    if t0_p.is_floating_point():
                        avg_st[sec_k][pk] = (sum(s[3][sec_k][pk].float() for s in top_snaps) / float(len(top_snaps))).half()
                    else:
                        avg_st[sec_k][pk] = t0_p
            model.load_compact_state(avg_st)
            nl_s, ac_s, _, act_s, cp_s = _eval_dual_sft()
            log(f"[Backbone-7 Top-3 SWA {[s[2] for s in top_snaps]}] np_acc={100*ac_s:.2f}% | tims_acc={100*act_s:.2f}% | comp={100*cp_s:.2f}%")
            history.append({"stage": "sft_swa", "np_nll": round(nl_s, 5), "np_acc": round(ac_s, 5), "tims_acc": round(act_s, 5), "comp_acc": round(cp_s, 5)})
            if cp_s >= best_comp - 0.0005:
                best_sft_state = avg_st

        model.load_compact_state(best_sft_state)
        torch.save({**best_sft_state, "history": history}, swa_ckpt_path)
        torch.save({**best_sft_state, "history": history}, rlvr_ckpt_path)

    # ---------------- STAGE 2: ROAM Diversity-Preserving + ASH Hint-Steered GRPO ----------------
    if rlvr_steps > 0:
        c2ms_v3_net: Optional[DualLineGraphC2MSNetV3] = None
        if c2ms_v3_ckpt_path is not None and c2ms_v3_ckpt_path.exists():
            c2ms_v3_net = load_c2ms_v3_checkpoint(c2ms_v3_ckpt_path, device)
            for p in c2ms_v3_net.parameters():
                p.requires_grad_(False)

        val_rl_keys = [k for k in val_np_keys if mol_nm_map.get(k, 0.0) >= 260.0][:240]
        val_rl_ds = MosaicMolDataset(val_rl_keys, mol_smi_map, mol_entry_map, safe_info_map, safe_tok.bos_idx, safe_tok.eos_idx, is_train=False)
        val_rl_ldr = DataLoader(val_rl_ds, batch_size=24, shuffle=False, num_workers=0, collate_fn=collate_fn)
        gt_fp_cache: Dict[str, Any] = {}
        rl_v3_cache: Dict[str, Any] = {}

        @torch.no_grad()
        def _eval_unseen_rl() -> Dict[str, float]:
            model.eval()
            G_v = 10
            py_st, np_st, cpu_st = random.getstate(), np.random.get_state(), torch.get_rng_state()
            cuda_st = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            random.seed(7777)
            np.random.seed(7777)
            torch.manual_seed(7777)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(7777)
            try:
                tot_n, val_c, om_c, mol_hit, uniq_om_sum, tot_m = 0, 0, 0, 0, 0, 0
                for bv in val_rl_ldr:
                    Bp = bv["feat"].shape[0]
                    tot_m += Bp
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        mv, pv, _ = model.encode_multispec_memory(
                            bv["feat"].to(device), bv["mzs"].to(device), bv["ints"].to(device), bv["lengths"].to(device),
                            bv["spec_glob"].to(device), bv["peak_f1234"].to(device), bv["scan_valid"].to(device),
                            bv["scan_meta"].to(device), apply_ash_steering=True,
                        )
                        g_ids, _ = model.b3_encoder._decode_from_memory(
                            model.safe_decoder, mv, pv, num_samples=G_v, max_len=154, temperature=0.80, top_p=0.92, use_mt=True
                        )
                    g_cpu = g_ids.reshape(Bp * G_v, -1).cpu().tolist()
                    for pi, m_rec in enumerate(bv["meta"]):
                        gt_ik = m_rec["ik14"]
                        nm_t = float(m_rec["neutral_mass"])
                        any_h = False
                        om_iks = set()
                        for gi in range(G_v):
                            tot_n += 1
                            pr = parse_valid_safe_smiles(safe_tok.decode(g_cpu[pi * G_v + gi]))
                            if pr is None:
                                continue
                            val_c += 1
                            _, ik14, mw, _ = pr
                            if abs(mw - nm_t) <= 0.050:
                                om_c += 1
                                om_iks.add(ik14)
                                if ik14 == gt_ik:
                                    any_h = True
                        if any_h:
                            mol_hit += 1
                        uniq_om_sum += len(om_iks)
                v_om = om_c / max(tot_n, 1)
                v_hit = mol_hit / max(tot_m, 1)
                v_div = uniq_om_sum / max(tot_m * G_v, 1)
                return {
                    "val_valid": round(val_c / max(tot_n, 1), 5),
                    "val_on_mass": round(v_om, 5),
                    "val_uniq_om": round(v_div, 5),
                    "val_mol_hit10": round(v_hit, 5),
                    "val_rl_score": round(0.45 * v_hit + 0.35 * v_om + 0.20 * v_div, 5),
                }
            finally:
                random.setstate(py_st)
                np.random.set_state(np_st)
                torch.set_rng_state(cpu_st)
                if cuda_st is not None:
                    torch.cuda.set_rng_state_all(cuda_st)

        v0 = _eval_unseen_rl()
        log(f"[Backbone-7 ROAM+ASH RLVR Step-0] {v0}")
        history.append({"stage": "rlvr_0", **v0})
        best_rl_score = float(v0["val_rl_score"])
        best_rl_state = copy.deepcopy(best_sft_state)

        ref_decoder = copy.deepcopy(model.safe_decoder).to(device).eval()
        for p in ref_decoder.parameters():
            p.requires_grad_(False)

        rl_keys = [k for k in np_train_keys if mol_nm_map.get(k, 0.0) >= 240.0] + e180_train_keys[:4000]
        rl_ds = MosaicMolDataset(rl_keys, mol_smi_map, mol_entry_map, safe_info_map, safe_tok.bos_idx, safe_tok.eos_idx, is_train=False)
        rl_ldr = DataLoader(rl_ds, batch_size=16, shuffle=True, num_workers=2, drop_last=True, collate_fn=collate_fn)
        rl_iter = iter(rl_ldr)

        ash_param = [model.cross_scan_fusion.ash_steering_vec]
        other_trainable = [
            p for n, p in model.named_parameters()
            if p.requires_grad and not n.endswith("ash_steering_vec")
        ]
        opt_rl = torch.optim.AdamW(
            [
                {"params": other_trainable, "lr": lr_rlvr},
                {"params": ash_param, "lr": 2.5e-4, "weight_decay": 0.0},
            ],
            betas=(0.9, 0.95),
            weight_decay=1e-2,
        )
        sched_rl = torch.optim.lr_scheduler.CosineAnnealingLR(opt_rl, T_max=rlvr_steps, eta_min=lr_rlvr * 0.15)
        all_rl_params = other_trainable + ash_param

        G = 8
        beta_kl = 0.04
        sft_anchor_coef = 0.12
        eval_every = max(40, rlvr_steps // 4)
        t_rl = time.time()

        for step_rl in range(1, rlvr_steps + 1):
            try:
                b = next(rl_iter)
            except StopIteration:
                rl_iter = iter(rl_ldr)
                b = next(rl_iter)

            Bp = b["feat"].shape[0]
            ft = b["feat"].to(device)
            mz = b["mzs"].to(device)
            it = b["ints"].to(device)
            ln = b["lengths"].to(device)
            sg = b["spec_glob"].to(device)
            pf = b["peak_f1234"].to(device)
            sv = b["scan_valid"].to(device)
            sm = b["scan_meta"].to(device)
            ti_gt = b["tgt_in"].to(device)
            to_gt = b["tgt_out"].to(device)
            metas = b["meta"]

            model.eval()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                mem_e, pad_e, _ = model.encode_multispec_memory(ft, mz, it, ln, sg, pf, sv, sm, apply_ash_steering=True)
                gen_seqs, _ = model.b3_encoder._decode_from_memory(
                    model.safe_decoder, mem_e, pad_e, num_samples=G, max_len=154,
                    temperature=0.82, top_p=0.93, use_mt=True, rl_stochastic_anchor=True, rl_anchor_temp=0.45,
                )
            gen_cpu = gen_seqs.reshape(Bp * G, -1).cpu().tolist()

            # ASH Zero-Reward Rescue (`arXiv:2611.23124v1`): if all G rollouts miss on-mass on a hard heavy molecule,
            # complete 1 rollout from the first SAFE core block so GRPO + ash_steering_vec receive a valid trajectory!
            stalled_pis: List[int] = []
            for pi in range(Bp):
                nm_t = float(metas[pi]["neutral_mass"])
                has_any_om = False
                for gi in range(G):
                    pr = parse_valid_safe_smiles(safe_tok.decode(gen_cpu[pi * G + gi]))
                    if pr is not None and abs(pr[2] - nm_t) <= 0.050:
                        has_any_om = True
                        break
                if not has_any_om and len(metas[pi]["core_hint"]) >= 4:
                    stalled_pis.append(pi)

            if stalled_pis:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    for pi in stalled_pis[:6]:
                        hint = [safe_tok.bos_idx] + list(metas[pi]["core_hint"])
                        seq_h = torch.tensor([hint], dtype=torch.long, device=device)
                        kvc = [[None, None] for _ in range(len(model.safe_decoder.blocks))]
                        mkvs = model.safe_decoder.precompute_mem_kv(mem_e[pi : pi + 1], num_samples=1)
                        mpad_1 = pad_e[pi : pi + 1]
                        for pos_i in range(len(hint) - 1):
                            _ = model.safe_decoder.forward_step(seq_h[:, pos_i : pos_i + 1], pos_i, kvc, mem_pad=mpad_1, mem_kvs=mkvs)
                        cur_tok = seq_h[:, -1:]
                        out_toks = list(hint)
                        for pos_i in range(len(hint) - 1, 152):
                            lg_s = model.safe_decoder.forward_step(cur_tok, pos_i, kvc, mem_pad=mpad_1, mem_kvs=mkvs).float() / 0.65
                            nxt_t = torch.multinomial(torch.softmax(lg_s, dim=-1), 1)
                            tid = int(nxt_t.item())
                            out_toks.append(tid)
                            if tid in (safe_tok.eos_idx, safe_tok.pad_idx):
                                break
                            cur_tok = nxt_t
                        gen_cpu[pi * G + (G - 1)] = out_toks

            rewards = np.full((Bp, G), -0.25, dtype=np.float32)
            c2ms_jobs, c2ms_pos = [], []
            for pi in range(Bp):
                m_rec = metas[pi]
                gt_smi = m_rec["smi"]
                gt_ik = m_rec["ik14"]
                nm_true = float(m_rec["neutral_mass"])
                if gt_smi not in gt_fp_cache:
                    gm = Chem.MolFromSmiles(gt_smi)
                    gt_fp_cache[gt_smi] = AllChem.GetMorganFingerprintAsBitVect(gm, 2, nBits=1024) if gm is not None else None
                gt_fp = gt_fp_cache[gt_smi]
                seen_grp_iks: Dict[str, int] = {}

                for gi in range(G):
                    raw_s = safe_tok.decode(gen_cpu[pi * G + gi])
                    parsed = parse_valid_safe_smiles(raw_s)
                    if parsed is None:
                        continue
                    c_smi, ik14, mw, mol_g = parsed
                    dm = abs(mw - nm_true)
                    r_val = 0.08 + 0.35 * math.exp(-0.5 * (dm / 0.015) ** 2)
                    if dm <= 0.005:
                        r_val += 0.22
                    if dm <= 0.050:
                        r_val += 0.14
                        cnt_ik = seen_grp_iks.get(ik14, 0)
                        seen_grp_iks[ik14] = cnt_ik + 1
                        if ik14 == gt_ik:
                            r_val += 0.58 if cnt_ik == 0 else 0.25
                        else:
                            if gt_fp is not None:
                                fp_g = AllChem.GetMorganFingerprintAsBitVect(mol_g, 2, nBits=1024)
                                r_val += 0.25 * float(DataStructs.TanimotoSimilarity(gt_fp, fp_g))
                            # ROAM diversity incentive: reward distinct valid on-mass hypotheses, damp clones!
                            if cnt_ik == 0 and dm <= 0.012:
                                r_val += 0.10
                            elif cnt_ik >= 1:
                                r_val *= 0.55
                    rewards[pi, gi] = float(r_val)
                    if c2ms_v3_net is not None and dm <= 0.050:
                        if c_smi not in rl_v3_cache:
                            rl_v3_cache[c_smi] = extract_c2ms_v3_graph(c_smi)
                        gv3 = rl_v3_cache[c_smi]
                        if gv3 is not None:
                            c2ms_jobs.append({
                                "graph": gv3,
                                **m_rec["clean_spec0"],
                                "adduct": m_rec["adduct0"],
                                "ion_mode": m_rec["ion_mode0"],
                                "prec_mz": m_rec["prec_mz0"],
                                "ce_ev": m_rec["ce_ev0"],
                            })
                            c2ms_pos.append((pi, gi))

            if c2ms_v3_net is not None and c2ms_jobs:
                with torch.no_grad():
                    for j0 in range(0, len(c2ms_jobs), 128):
                        bg = {k: v.to(device) for k, v in collate_c2ms_v3_records(c2ms_jobs[j0 : j0 + 128]).items()}
                        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                            lq, sl = c2ms_v3_net(bg)
                        csc = compute_c2ms_v3_metrics(lq, sl, bg)["combo_score"].cpu().numpy()
                        for (pi, gi), cv in zip(c2ms_pos[j0 : j0 + 128], csc):
                            rewards[pi, gi] += 0.35 * float(cv)

            r_t = torch.from_numpy(rewards).to(device)
            r_mean = r_t.mean(dim=1, keepdim=True)
            r_std = r_t.std(dim=1, keepdim=True)
            active_grp = r_std.squeeze(1) > 1e-3
            if not bool(active_grp.any()):
                sched_rl.step()
                continue
            adv = ((r_t - r_mean) / (r_std + 0.05)).clamp(-2.5, 2.5).reshape(-1)

            seq_in_l, seq_out_l = [], []
            for seq in gen_cpu:
                body = []
                for tid in seq[1:]:
                    if int(tid) in (safe_tok.eos_idx, safe_tok.pad_idx):
                        break
                    body.append(int(tid))
                if not body:
                    body = [safe_tok.unk_idx]
                seq_in_l.append([safe_tok.bos_idx] + body)
                seq_out_l.append(body + [safe_tok.eos_idx])

            max_rt = max(len(x) for x in seq_in_l)
            rl_in = torch.full((Bp * G, max_rt), safe_tok.pad_idx, dtype=torch.long, device=device)
            rl_out = torch.full((Bp * G, max_rt), safe_tok.pad_idx, dtype=torch.long, device=device)
            for idx_s, (si, so) in enumerate(zip(seq_in_l, seq_out_l)):
                rl_in[idx_s, :len(si)] = torch.tensor(si, dtype=torch.long, device=device)
                rl_out[idx_s, :len(so)] = torch.tensor(so, dtype=torch.long, device=device)
            tok_mask = (rl_out != safe_tok.pad_idx).float()
            seq_lens = tok_mask.sum(dim=1).clamp(min=1.0)

            model.train()
            model.b3_encoder.eval()
            opt_rl.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                mem_tr, pad_tr, _ = model.encode_multispec_memory(ft, mz, it, ln, sg, pf, sv, sm, apply_ash_steering=True)
                lg_gt = model.safe_decoder(ti_gt, mem=mem_tr, mem_pad=pad_tr)
                ce_gt = F.cross_entropy(lg_gt.float().view(-1, lg_gt.shape[-1]), to_gt.view(-1), ignore_index=safe_tok.pad_idx)

                mem_rep = mem_tr.repeat_interleave(G, dim=0)
                pad_rep = pad_tr.repeat_interleave(G, dim=0)
                lg_pi = model.safe_decoder(rl_in, mem=mem_rep, mem_pad=pad_rep)
                with torch.no_grad():
                    lg_ref = ref_decoder(rl_in, mem=mem_rep.detach(), mem_pad=pad_rep)

            lp_pi = F.log_softmax(lg_pi.float(), dim=-1)
            lp_ref = F.log_softmax(lg_ref.float(), dim=-1)
            tlp_pi = lp_pi.gather(2, rl_out.unsqueeze(-1)).squeeze(-1) * tok_mask
            tlp_ref = lp_ref.gather(2, rl_out.unsqueeze(-1)).squeeze(-1) * tok_mask
            diff_lp = (tlp_ref - tlp_pi).clamp(-8.0, 8.0)
            kl_tok = (torch.exp(diff_lp) - diff_lp - 1.0) * tok_mask

            grp_act_f = active_grp.repeat_interleave(G).float()
            pg_loss = -(adv.detach() * (tlp_pi.sum(dim=1) / seq_lens) - beta_kl * (kl_tok.sum(dim=1) / seq_lens))
            loss_rl = (pg_loss * grp_act_f).sum() / grp_act_f.sum().clamp(min=1.0) + sft_anchor_coef * ce_gt

            loss_rl.backward()
            torch.nn.utils.clip_grad_norm_(all_rl_params, 0.8)
            opt_rl.step()
            sched_rl.step()

            if step_rl % eval_every == 0 or step_rl == rlvr_steps:
                v_rl = _eval_unseen_rl()
                log(f"[Backbone-7 ROAM+ASH RLVR step {step_rl}/{rlvr_steps}] {v_rl} | {time.time()-t_rl:.1f}s")
                history.append({"stage": "rlvr", "step": step_rl, **v_rl})
                if float(v_rl["val_rl_score"]) >= best_rl_score:
                    best_rl_score = float(v_rl["val_rl_score"])
                    best_rl_state = model.export_compact_fp16_state()

        # WiSE-FT check (`alpha = 0.70`) + diversity guard so RLVR != SWA
        cand_w: Dict[str, Any] = {
            "arch": "mosaic_safe_v1",
            "safe_vocab_size": safe_tok.vocab_size,
            "use_kmd_vernier": True,
            "mem_refiner": {},
            "cross_scan_fusion": {},
            "safe_decoder": {},
        }
        cur_end = model.export_compact_fp16_state()
        src_rl = best_rl_state if best_rl_state is not best_sft_state else cur_end
        for sec_k in ("mem_refiner", "cross_scan_fusion", "safe_decoder"):
            for pk, t_r in src_rl[sec_k].items():
                if t_r.is_floating_point():
                    cand_w[sec_k][pk] = (0.70 * t_r.float() + 0.30 * best_sft_state[sec_k][pk].float()).half()
                else:
                    cand_w[sec_k][pk] = t_r
        model.load_compact_state(cand_w)
        vw = _eval_unseen_rl()
        log(f"[Backbone-7 RLVR WiSE-FT 0.70] {vw}")
        history.append({"stage": "rlvr_wise_0.70", **vw})
        final_rl = cand_w if float(vw["val_rl_score"]) >= best_rl_score - 0.002 else src_rl
        torch.save({**final_rl, "history": history}, rlvr_ckpt_path)

    (out_dir / "backbone7_history.json").write_text(json.dumps(history, indent=2))
    log(f"[Backbone-7 MOSAIC-SAFE] Saved SWA ({swa_ckpt_path.stat().st_size/1e6:.1f} MB) & RLVR ({rlvr_ckpt_path.stat().st_size/1e6:.1f} MB)")
    return swa_ckpt_path, rlvr_ckpt_path


def _self_test() -> None:
    t0 = time.time()
    b3_local = Path("results/kaggle_substructure_fpnet/spec2smiles_b3_gyro_swa_fp16.pt")
    if not b3_local.exists():
        b3_local = Path("/content/models/spec2smiles_b3_gyro_swa_fp16.pt")
    assert b3_local.exists(), f"Missing {b3_local}"
    dev = torch.device("cpu")
    b3_proto, base_tok, scaler, _ = load_frozen_b3_prototype(b3_local, dev)
    safe_tok = SafeSmilesTokenizer(base_tok)
    assert safe_tok.vocab_size == 308 and safe_tok.dot_idx == 307

    b7 = Backbone7MosaicSafeNet(b3_proto, safe_vocab_size=safe_tok.vocab_size, dropout=0.05, use_kmd_vernier=True)
    b4_p = Path("results/backbone4_exp/backbone4_core_sft_swa_fp16.pt")
    if b4_p.exists():
        b7.warmstart_from_b4_swa(torch.load(b4_p, map_location="cpu", weights_only=False))

    rutin = "CC1OC(OCC2OC(Oc3c(-c4ccc(O)c(O)c4)oc4cc(O)cc(O)c4c3=O)C(O)C(O)C2O)C(O)C(O)C1O"
    sf_rutin = canonical_to_safe_smiles(rutin)
    assert "." in sf_rutin and "%20" in sf_rutin, f"Expected multi-block SAFE on Rutin, got {sf_rutin}"
    parsed = parse_valid_safe_smiles(sf_rutin)
    assert parsed is not None and parsed[1] == Chem.MolToInchiKey(Chem.MolFromSmiles(rutin))[:14]

    tids = safe_tok.encode_body(sf_rutin)
    assert tids is not None and safe_tok.decode(tids) == sf_rutin

    # Multi-scan + dual-polarity test molecule (20 eV +H, 45 eV +H, 35 eV -H)
    raw_sps = [
        {"mz": np.array([303.050, 465.103, 611.161], dtype=np.float32), "it": np.array([0.8, 0.6, 1.0], dtype=np.float32), "prec": 611.161, "ion_mode": 1.0, "ce_resolved": 20.0},
        {"mz": np.array([153.018, 229.050, 303.050], dtype=np.float32), "it": np.array([0.5, 0.3, 1.0], dtype=np.float32), "prec": 611.161, "ion_mode": 1.0, "ce_resolved": 45.0},
        {"mz": np.array([300.027, 301.035, 609.146], dtype=np.float32), "it": np.array([0.9, 1.0, 0.4], dtype=np.float32), "prec": 609.146, "ion_mode": -1.0, "ce_resolved": 35.0},
    ]
    ent1 = build_mosaic_mol_entry(raw_sps, 610.1534, scaler)
    ent2 = build_mosaic_mol_entry(raw_sps[:1], 610.1534, scaler)
    assert ent1 is not None and ent2 is not None and len(ent1["scans"]) == 3 and len(ent2["scans"]) == 1

    fp_arr = np.zeros(1024, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(rutin), 2, nBits=1024), fp_arr)
    r1 = {**ent1, "tgt_in": [safe_tok.bos_idx] + tids, "tgt_out": tids + [safe_tok.eos_idx], "fp_bits": fp_arr}
    r2 = {**ent2, "tgt_in": [safe_tok.bos_idx] + tids, "tgt_out": tids + [safe_tok.eos_idx], "fp_bits": np.roll(fp_arr, 17)}
    b = collate_mosaic_records([r1, r1, r2, r2], pad_idx=safe_tok.pad_idx)

    lg, z_m = b7(
        b["feat"], b["mzs"], b["ints"], b["lengths"], b["spec_glob"], b["peak_f1234"],
        b["scan_valid"], b["scan_meta"], b["tgt_in"],
    )
    loss = F.cross_entropy(lg.view(-1, lg.shape[-1]), b["tgt_out"].view(-1), ignore_index=safe_tok.pad_idx) + 0.15 * compute_saga_tanimoto_cka_loss(z_m, b["fp_bits"])
    loss.backward()
    assert b7.cross_scan_fusion.ash_steering_vec.grad is not None

    st_c = b7.export_compact_fp16_state()
    b7_re = Backbone7MosaicSafeNet(b3_proto, safe_vocab_size=safe_tok.vocab_size)
    b7_re.load_compact_state(st_c)

    pools_d = {"m1": {parsed[1]: {"smiles": parsed[0], "mass": 610.1534, "votes": 6.0, "tf_prob_mean": 0.12, "c2ms_combo": 0.65}}}
    out_d = score_and_augment_pools_with_backbone7(b7_re, safe_tok, scaler, pools_d, {"m1": raw_sps}, {"m1": 610.1534}, dev, num_samples_per_mol=4, tf_top_k=8)
    assert parsed[1] in out_d["m1"] and out_d["m1"][parsed[1]]["b7_tf_mlp"] > -5.0
    print(
        f"  Backbone7MosaicSafeNet (MOSAIC + SAFE + SAGA + ROAM/ASH) self-test OK in {time.time()-t0:.2f}s | "
        f"rutin_safe_len={len(tids)} | b7_tf_mlp={out_d['m1'][parsed[1]]['b7_tf_mlp']:.4f}"
    )


if __name__ == "__main__":
    _self_test()
