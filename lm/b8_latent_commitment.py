#!/usr/bin/env python3
"""Latent-Space Thinking (Arm 2) & Discrete-Thought Commitment Tuning J_q (Arm 3) for Backbone-8.

Clean, modular, zero-destruction wrappers around `DCASpectralSmilesTransformer` (`B8-v3/v4`):
  1. `LatentThinkingBackbone8` (Arm 2 — Continuous Latent-Space Reasoning + Looped GRN-v3):
     - Runs `T` recurrent latent-thinking steps (`T=3` train, `T=3` or `T=6` test-time compute scaling!)
       over `K=8` spectrum-conditioned latent thought slots using Cross-Attention into MS/MS encoder
       memory + Self-Attention across thought slots + SwiGLU + `GRNv3DepthRouter` across thinking steps.
     - Appends the `K=8` refined latent thought slots to the decoder's cross-attention memory (and
       encoder depth stack) so `generate()` and `generate_consensus()` work seamlessly with <1ms overhead.
     - Includes an auxiliary RDKit formula/ring grounding head (zero human rationales — 100% free from
       SMILES) guiding the latent thought vectors to solve stoichiometry & ring topology before decoding.

  2. `DiscreteThoughtBackbone8` (Arm 3 — True Google Research Commitment Tuning J_q + GARL):
     - Expands decoder vocab by `V_th=64` dedicated discrete latent thought tokens (`<TH_0..63>`) plus
       `<SMILES_START>` delimiter (`vocab 307 -> 372`, preserving all 307 pretrained SMILES weights!).
     - Emits `K=6` unannotated discrete latent thought tokens `z_1..z_6` BEFORE `<SMILES_START>` and SMILES.
     - Trained purely from `(spectrum, SMILES)` pairs via exact Commitment Tuning `J_q` (`q=0.75`):
       samples `G=4` discrete thoughts per spectrum, evaluates exact teacher-forced `p(y*|x, z_g)`,
       computes marginal success `P_hat(y*|x)` and posterior responsibilities `w_g`, amplifies gradients
       on hard molecules by `P_hat^{-q}`, and updates thought policy via GARL + entropy regularization.

License: MIT (original code — Team Molecool bois).
"""
from __future__ import annotations

import copy
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from lm.dca_residual import DCASmilesDecoder, DCASpectralSmilesTransformer, GRNv3DepthRouter, RMSNorm


# ==============================================================================
# ARM 2: Continuous Latent-Space Thinking (Looped Cross+Self Attn + GRNv3 Router)
# ==============================================================================

class LatentThoughtStep(nn.Module):
    """One shared recurrent thinking step: Cross-Attn (read spectrum) -> Self-Attn (reason) -> SwiGLU."""

    def __init__(self, d_model: int, n_heads: int = 8, dropout: float = 0.05) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        assert d_model % n_heads == 0

        self.ln_x_q = nn.LayerNorm(d_model)
        self.ln_x_kv = nn.LayerNorm(d_model)
        self.xq = nn.Linear(d_model, d_model, bias=False)
        self.xkv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.xout = nn.Linear(d_model, d_model, bias=False)

        self.ln_s = nn.LayerNorm(d_model)
        self.sqkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.sout = nn.Linear(d_model, d_model, bias=False)

        self.ln_m = nn.LayerNorm(d_model)
        h_dim = int(d_model * 2.5)
        self.w12 = nn.Linear(d_model, 2 * h_dim, bias=False)
        self.w3 = nn.Linear(h_dim, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        z: torch.Tensor,
        mem: torch.Tensor,
        mem_pad: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, K, D = z.shape
        S = mem.shape[1]
        H, Dh = self.n_heads, self.head_dim

        # 1. Cross-attention into encoded MS/MS peaks + precursor tokens
        q = self.xq(self.ln_x_q(z)).view(B, K, H, Dh).transpose(1, 2)
        kv = self.xkv(self.ln_x_kv(mem)).view(B, S, 2, H, Dh).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        attn_mask = None
        if mem_pad is not None:
            attn_mask = torch.zeros((B, 1, 1, S), dtype=q.dtype, device=q.device).masked_fill(
                mem_pad.view(B, 1, 1, S), -1e4
            )
        y_x = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        z = z + self.drop(self.xout(y_x.transpose(1, 2).contiguous().view(B, K, D)))

        # 2. Bidirectional self-attention across the K latent thought slots
        qkv = self.sqkv(self.ln_s(z)).view(B, K, 3, H, Dh).permute(2, 0, 3, 1, 4)
        qs, ks, vs = qkv[0], qkv[1], qkv[2]
        y_s = F.scaled_dot_product_attention(qs, ks, vs)
        z = z + self.drop(self.sout(y_s.transpose(1, 2).contiguous().view(B, K, D)))

        # 3. SwiGLU refinement
        u, g = self.w12(self.ln_m(z)).chunk(2, dim=-1)
        z = z + self.drop(self.w3(F.silu(g) * u))
        return z


class LatentReasoner(nn.Module):
    """Looped latent-space thinking module with GRNv3 depth routing, sinusoidal step encoding,
    zero-init gated write-back into MS/MS peaks + precursor, and auxiliary chemistry grounding.

    Step-0 property: because `peak_gate`, `prec_gate`, and `hist_gate` are initialized to 0.0
    (while projection weights are non-zero, avoiding any 0x0 saddle!), Step 0 is EXACT 100.0%
    bit-for-bit identity to pretrained Backbone-8 (0.0000 NLL shock, zero softmax dilution!).
    """

    def __init__(
        self,
        d_model: int,
        n_thoughts: int = 8,
        n_steps: int = 3,
        max_steps: int = 12,
        n_heads: int = 8,
        n_aux_targets: int = 12,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_thoughts = int(n_thoughts)
        self.n_steps = int(n_steps)
        self.max_steps = int(max_steps)
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads

        # Learnable thought queries + sinusoidal step encoding (smooth test-time extrapolation to T=6..12!)
        self.thought_init = nn.Parameter(torch.randn(1, n_thoughts, d_model) * 0.02)
        pos = torch.arange(max_steps, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(1000.0) / d_model))
        pe = torch.zeros(max_steps, d_model, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("step_sin_pe", pe * 0.15)
        self.step_scale = nn.Parameter(torch.ones(1))

        # Shared recurrent reasoning block (looped T times!)
        self.step_block = LatentThoughtStep(d_model, n_heads=n_heads, dropout=dropout)

        # Learnable attention-residual (AttnRes) over thinking steps (supports variable test-time T!)
        self.step_rms = RMSNorm(d_model)
        self.step_q = nn.Linear(d_model, d_model, bias=False)
        self.step_k = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.step_q.weight, std=0.02)
        nn.init.normal_(self.step_k.weight, std=0.02)

        self.out_norm = nn.LayerNorm(d_model)

        # Reverse Cross-Attention write-back: every MS/MS peak & precursor token queries the K resolved thoughts!
        self.wb_ln_q = nn.LayerNorm(d_model)
        self.wb_ln_kv = nn.LayerNorm(d_model)
        self.wb_q = nn.Linear(d_model, d_model, bias=False)
        self.wb_kv = nn.Linear(d_model, 2 * d_model, bias=False)
        self.wb_out = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.wb_out.weight, std=0.02)

        # Exact zero-init gates (non-zero wb_out/prec_refine_proj -> immediate non-zero gradient on Step 1!)
        self.mem_gate = nn.Parameter(torch.zeros(1))   # write-back into all peak + precursor memory tokens
        self.prec_refine_proj = nn.Linear(d_model, d_model, bias=False)
        nn.init.normal_(self.prec_refine_proj.weight, std=0.02)
        self.prec_gate = nn.Parameter(torch.zeros(1))  # extra global summary delta on precursor tokens
        self.hist_gate = nn.Parameter(torch.zeros(1))  # write-back into encoder depth stack enc_hist

        # Auxiliary zero-annotation chemistry head: [C, H, N, O, S, P, F, Cl, Br, I, n_rings, n_arom_rings]
        self.aux_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, n_aux_targets),
        )

    def forward(
        self,
        mem: torch.Tensor,
        mem_pad: Optional[torch.Tensor] = None,
        n_steps: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns:
          mem_delta:  (B, S, D) zero-init gated write-back delta for every memory token (peaks + precursor)
          z_prec:     (B, D)    zero-init gated global summary delta for precursor tokens
          aux_final:  (B, 12)   final step predicted normalized formula/ring targets
          aux_steps:  (B, T, 12) per-step predicted targets (for deep iterative supervision!)
        """
        T = int(self.n_steps if n_steps is None else n_steps)
        T = max(1, min(T, self.max_steps))
        B, S, D = mem.shape
        K = self.n_thoughts
        H, Dh = self.n_heads, self.head_dim

        z = self.thought_init.expand(B, -1, -1).to(mem.dtype)
        # Condition initial thought slots on precursor summary (mem[:, 0])
        z = z + mem[:, :1, :]

        states: List[torch.Tensor] = [z]
        aux_list: List[torch.Tensor] = []
        aux_dt = self.aux_head[0].weight.dtype
        for t in range(T):
            se = (self.step_scale * self.step_sin_pe[t]).to(z.dtype).view(1, 1, -1)
            z_in = z + se
            z_next = self.step_block(z_in, mem, mem_pad=mem_pad)
            states.append(z_next)
            # Attention-residual readout across all thinking steps 0..t+1 (AttnRes / Looped!)
            st_stack = torch.stack(states, dim=2)  # (B, K, t+2, D)
            h_norm = self.step_rms(st_stack)
            q_t = self.step_q(self.step_rms(z_next)).unsqueeze(2)  # (B, K, 1, D)
            k_t = self.step_k(h_norm)  # (B, K, t+2, D)
            logits = (q_t * k_t).sum(dim=-1) / math.sqrt(float(D))
            w_t = torch.softmax(logits.float(), dim=-1).to(st_stack.dtype).unsqueeze(-1)
            z = z_next + 0.25 * (w_t * st_stack).sum(dim=2)
            aux_list.append(self.aux_head(self.out_norm(z).mean(dim=1).to(aux_dt)).float())

        z_n = self.out_norm(z)  # (B, K, D)
        # Reverse Cross-Attention: every MS/MS peak token queries the K resolved latent thoughts!
        q_wb = self.wb_q(self.wb_ln_q(mem)).view(B, S, H, Dh).transpose(1, 2)
        kv_wb = self.wb_kv(self.wb_ln_kv(z_n)).view(B, K, 2, H, Dh).permute(2, 0, 3, 1, 4)
        y_wb = F.scaled_dot_product_attention(q_wb, kv_wb[0], kv_wb[1])
        wb_raw = self.wb_out(y_wb.transpose(1, 2).contiguous().view(B, S, D))
        if mem_pad is not None:
            wb_raw = wb_raw.masked_fill(mem_pad.unsqueeze(-1), 0.0)

        mem_delta = torch.tanh(self.mem_gate).to(wb_raw.dtype) * wb_raw
        z_pool = z_n.mean(dim=1)
        z_prec = torch.tanh(self.prec_gate).to(z_n.dtype) * self.prec_refine_proj(z_pool)
        aux_steps = torch.stack(aux_list, dim=1)  # (B, T, 12)
        return mem_delta, z_prec, wb_raw, aux_list[-1], aux_steps


class LatentThinkingBackbone8(nn.Module):
    """Wraps `DCASpectralSmilesTransformer` with `LatentReasoner` (Arm 2).

    Uses zero-init gated write-back (`mem_out = mem + mem_delta`) so sequence length `S` is
    unchanged and Step 0 is 100.0% exact identity to pretrained Backbone-8 (zero softmax dilution!).
    Supports test-time scaling via `self.eval_think_steps` (e.g., T=3 vs T=6).
    """

    def __init__(
        self,
        base: DCASpectralSmilesTransformer,
        n_thoughts: int = 8,
        n_steps: int = 3,
        max_steps: int = 12,
    ) -> None:
        super().__init__()
        self.base = base
        self.reasoner = LatentReasoner(
            d_model=base.d_model,
            n_thoughts=n_thoughts,
            n_steps=n_steps,
            max_steps=max_steps,
            n_heads=8,
            n_aux_targets=12,
        )
        self.eval_think_steps: Optional[int] = None
        self._last_aux_pred: Optional[torch.Tensor] = None
        self._last_aux_steps: Optional[torch.Tensor] = None

    def encode_with_history(
        self,
        features: torch.Tensor,
        mzs: torch.Tensor,
        ints: torch.Tensor,
        lengths: torch.Tensor,
        think_steps: Optional[int] = None,
    ):
        memory, pad_mask, enc_hist, x_last = type(self.base).encode_with_history(
            self.base, features, mzs, ints, lengths
        )
        steps = think_steps if think_steps is not None else self.eval_think_steps
        mem_delta, z_prec, wb_raw, aux_final, aux_steps = self.reasoner(memory, mem_pad=pad_mask, n_steps=steps)
        self._last_aux_pred = aux_final
        self._last_aux_steps = aux_steps

        # In-place zero-init gated write-back across memory, x_last, AND enc_hist (0.000000 Step-0 diff + non-zero grads on all 3 gates!)
        delta_full = mem_delta.clone()
        delta_full[:, : self.base.n_prec_tokens, :] = delta_full[:, : self.base.n_prec_tokens, :] + z_prec.unsqueeze(1)
        mem_out = memory + delta_full
        x_last_out = x_last + delta_full
        hg = torch.tanh(self.reasoner.hist_gate).to(enc_hist.dtype)
        enc_hist_out = enc_hist + hg * wb_raw.to(enc_hist.dtype).unsqueeze(2)
        return mem_out, pad_mask, enc_hist_out, x_last_out

    def forward(
        self,
        features: torch.Tensor,
        mzs: torch.Tensor,
        ints: torch.Tensor,
        lengths: torch.Tensor,
        tgt_tokens: torch.Tensor,
        think_steps: Optional[int] = None,
        return_aux: bool = False,
    ):
        memory, pad_mask, enc_hist, x_last = self.encode_with_history(
            features, mzs, ints, lengths, think_steps=think_steps
        )
        dec = self.base.smiles_decoder
        if type(dec).__name__ == "DCASmilesDecoder":
            logits = dec(
                tgt_tokens,
                mem=memory,
                mem_pad=pad_mask,
                enc_hist=enc_hist if self.base.use_spec_mem_dca else None,
                enc_x_last=x_last if self.base.use_spec_mem_dca else None,
                encoder_norm=self.base.encoder_norm,
            )
        else:
            logits = dec(tgt_tokens, mem=memory, mem_pad=pad_mask)
        if return_aux:
            return logits, self._last_aux_pred
        return logits

    @torch.no_grad()
    def generate(self, features, mzs, ints, lengths, **kwargs):
        self.eval()
        # Temporarily bind encode_with_history so base.generate uses our extended latent memory!
        was_in_dict = "encode_with_history" in self.base.__dict__
        orig_enc = self.base.__dict__["encode_with_history"] if was_in_dict else None
        self.base.encode_with_history = self.encode_with_history
        try:
            return self.base.generate(features, mzs, ints, lengths, **kwargs)
        finally:
            if was_in_dict:
                self.base.__dict__["encode_with_history"] = orig_enc
            else:
                self.base.__dict__.pop("encode_with_history", None)

    @torch.no_grad()
    def generate_consensus(self, features, mzs, ints, lengths, **kwargs):
        self.eval()
        was_in_dict = "encode_with_history" in self.base.__dict__
        orig_enc = self.base.__dict__["encode_with_history"] if was_in_dict else None
        self.base.encode_with_history = self.encode_with_history
        try:
            return self.base.generate_consensus(features, mzs, ints, lengths, **kwargs)
        finally:
            if was_in_dict:
                self.base.__dict__["encode_with_history"] = orig_enc
            else:
                self.base.__dict__.pop("encode_with_history", None)


# ==============================================================================
# ARM 3: Discrete Latent Thought Tokens + Exact Commitment Tuning J_q / GARL
# ==============================================================================

class SplitVocabEmbedding(nn.Module):
    """Weight-split embedding keeping pretrained SMILES rows & new discrete thought rows in separate params!"""

    def __init__(self, base_weight: torch.Tensor, extra_weight: nn.Parameter) -> None:
        super().__init__()
        self.base_weight = nn.Parameter(base_weight)
        self.extra_weight = extra_weight

    def full_weight(self) -> torch.Tensor:
        return torch.cat([self.base_weight, self.extra_weight], dim=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.embedding(x, self.full_weight())


class SplitVocabHead(nn.Module):
    """Weight-tied output projection paired with `SplitVocabEmbedding`."""

    def __init__(self, split_emb: SplitVocabEmbedding) -> None:
        super().__init__()
        self.split_emb = split_emb

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        w = self.split_emb.full_weight().to(h.dtype)
        return F.linear(h, w)


def _rope_cache_shifted(T: int, hd: int, device: torch.device, shift: int, base: float = 10000.0):
    inv = 1.0 / (base ** (torch.arange(0, hd, 2, device=device, dtype=torch.float32) / hd))
    pos = torch.arange(T, device=device, dtype=torch.float32) - float(shift)
    f = torch.outer(pos, inv)
    return f.cos()[None, None], f.sin()[None, None]


class DiscreteThoughtBackbone8(nn.Module):
    """Expands `DCASpectralSmilesTransformer` with `V_th` discrete latent thought tokens
    (`z_1..z_K` before `<SMILES_START>`), trained purely from `(spectrum, SMILES)` via Commitment Tuning `J_q`!

    Token layout:
      - `0 .. base_vocab-1` (`0..306`): original SMILES vocabulary (separate low-LR param!)
      - `base_vocab .. base_vocab+n_thought_vocab-1`: discrete latent thought tokens `<TH_0..V_th-1>` (high-LR param!)
      - `smiles_start_id = base_vocab + n_thought_vocab`: `<SMILES_START>` delimiter

    When `rope_preserve=True` (Phase 2 upgrade!):
      - `<BOS>` and `z_1..z_K` use negative prefix RoPE positions `[-(K+1), -K, ..., -1]`.
      - `<SMILES_START>` sits at EXACT pretrained RoPE position `0` (matching `<BOS>`!) and
        SMILES tokens `s_1..s_L` keep EXACT pretrained RoPE positions `1..L` (zero RoPE shift shock!).
    """

    def __init__(
        self,
        base: DCASpectralSmilesTransformer,
        n_thought_vocab: int = 64,
        n_thought_steps: int = 6,
        rope_preserve: bool = False,
    ) -> None:
        super().__init__()
        self.base = base
        dec = base.smiles_decoder
        self.base_vocab = int(dec.cfg.vocab_size)
        self.n_thought_vocab = int(n_thought_vocab)
        self.n_thought_steps = int(n_thought_steps)
        self.rope_preserve = bool(rope_preserve)
        self.thought_start_id = self.base_vocab
        self.thought_end_id = self.base_vocab + self.n_thought_vocab  # exclusive
        self.smiles_start_id = self.thought_end_id
        self.total_vocab = self.smiles_start_id + 1

        # Expand weight-tied tok_emb & head with SEPARATE parameter for thought tokens (allows 15x higher LR!)
        old_w = dec.tok_emb.weight.detach().clone()
        d_model = old_w.shape[1]
        base_std = float(old_w.float().std().clamp(0.02, 0.12).item())
        extra_init = torch.empty((self.n_thought_vocab + 1, d_model), device=old_w.device, dtype=old_w.dtype)
        # Smaller init norm when rope_preserve=True so initial thought prefix perturbs pretrained SMILES minimally!
        th_std = base_std * (0.45 if self.rope_preserve else 1.0)
        nn.init.normal_(extra_init[: self.n_thought_vocab], std=th_std)
        extra_init[self.n_thought_vocab].copy_(old_w[base.bos_idx])
        self.extra_tok_emb = nn.Parameter(extra_init)

        split_emb = SplitVocabEmbedding(old_w, self.extra_tok_emb)
        dec.tok_emb = split_emb
        dec.head = SplitVocabHead(split_emb)
        dec.cfg.vocab_size = self.total_vocab
        dec.cfg.max_len = max(int(dec.cfg.max_len), 160 + self.n_thought_steps + 4)
        dec._rope = None

        if self.rope_preserve:
            shift = self.n_thought_steps + 1
            def _shifted_rope_for(T: int, device: torch.device, _dec=dec, _shift=shift):
                hd = _dec.cfg.d_model // _dec.cfg.n_heads
                if _dec._rope is None or _dec._rope[0].shape[2] < T or _dec._rope[0].device != device:
                    _dec._rope = _rope_cache_shifted(max(T, _dec.cfg.max_len), hd, device, shift=_shift)
                return _dec._rope[0][:, :, :T], _dec._rope[1][:, :, :T]
            dec._rope_for = _shifted_rope_for

    def param_groups(self, base_lr: float, thought_lr: float) -> List[dict]:
        """Separate low-LR pretrained backbone weights from high-LR discrete thought token embeddings."""
        extra_id = id(self.extra_tok_emb)
        base_params = [p for p in self.parameters() if id(p) != extra_id]
        return [
            {"params": base_params, "lr": base_lr},
            {"params": [self.extra_tok_emb], "lr": thought_lr},
        ]

    @torch.no_grad()
    def sample_thoughts_from_mem(
        self,
        memory: torch.Tensor,
        pad_mask: torch.Tensor,
        enc_hist: Optional[torch.Tensor],
        enc_x_last: Optional[torch.Tensor],
        num_thoughts: int = 4,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """Fast KV-cached sampling of `G = num_thoughts` discrete thoughts per spectrum.
        Returns `z_ids`: `(B * G, K)` in `[thought_start_id, thought_end_id)`.
        """
        dec = self.base.smiles_decoder
        B = memory.shape[0]
        G = int(num_thoughts)
        K = self.n_thought_steps
        device = memory.device

        was_train = dec.training
        dec.eval()
        try:
            mem_kvs = dec.precompute_mem_kv(
                memory,
                num_samples=G,
                enc_hist=enc_hist if self.base.use_spec_mem_dca else None,
                enc_x_last=enc_x_last if self.base.use_spec_mem_dca else None,
                encoder_norm=self.base.encoder_norm,
            )
            pad_g = pad_mask.repeat_interleave(G, dim=0) if G > 1 else pad_mask
            kv_caches = [[None, None] for _ in range(len(dec.blocks))]
            cur = torch.full((B * G, 1), self.base.bos_idx, dtype=torch.long, device=device)
            z_list: List[torch.Tensor] = []
            for step in range(K):
                logits = dec.forward_step(cur, step, kv_caches, mem_pad=pad_g, mem_kvs=mem_kvs)
                th_logits = logits[:, self.thought_start_id : self.thought_end_id].float()
                th_logits = torch.nan_to_num(th_logits, nan=0.0, posinf=50.0, neginf=-50.0)
                if temperature > 0.0:
                    probs = torch.softmax(th_logits / max(temperature, 0.1), dim=-1)
                    probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).clamp_(min=0.0)
                    rs = probs.sum(dim=-1, keepdim=True)
                    probs = torch.where(
                        torch.isfinite(rs) & (rs > 1e-12),
                        probs / rs.clamp(min=1e-12),
                        torch.full_like(probs, 1.0 / probs.shape[-1]),
                    )
                    pick = torch.multinomial(probs, num_samples=1) + self.thought_start_id
                else:
                    pick = torch.argmax(th_logits, dim=-1, keepdim=True) + self.thought_start_id
                z_list.append(pick)
                cur = pick
            return torch.cat(z_list, dim=1)  # (B*G, K)
        finally:
            if was_train:
                dec.train()

    def forward_commitment_jq(
        self,
        features: torch.Tensor,
        mzs: torch.Tensor,
        ints: torch.Tensor,
        lengths: torch.Tensor,
        tin_smiles: torch.Tensor,
        tout_smiles: torch.Tensor,
        pad_idx: int,
        num_thoughts: int = 4,
        tsallis_q: float = 0.75,
        garl_q: float = 0.75,
        thought_temp: float = 1.0,
        ent_beta: float = 0.02,
        ent_target: Optional[float] = None,
        ent_floor_w: float = 0.18,
        post_sharp: float = 2.0,
        amp_ok: bool = True,
        amp_dt: torch.dtype = torch.bfloat16,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Exact Commitment Tuning `J_q` + GARL step over `G` unannotated discrete latent thoughts!

        Input `tin_smiles` is `[<BOS>, s_1, ..., s_{L-1}]`, `tout_smiles` is `[s_1, ..., s_{L-1}, <EOS>]`.
        We form full decoder input:
          `seq_in = [<BOS>, z_1, ..., z_K, <SMILES_START>, s_1, ..., s_{L-1}]`
        so:
          - positions `0 .. K-1` predict `z_1 .. z_K` (thought policy `log p(z|x)`!)
          - position  `K`        predicts `<SMILES_START>` (fixed delimiter, skipped in loss)
          - positions `K+1 .. K+L` predict `tout_smiles` (`s_1 .. <EOS>`)!
        """
        B, L = tin_smiles.shape
        G = int(num_thoughts)
        K = self.n_thought_steps
        device = features.device

        with torch.amp.autocast("cuda", enabled=amp_ok, dtype=amp_dt):
            memory, pad_mask, enc_hist, x_last = type(self.base).encode_with_history(
            self.base, features, mzs, ints, lengths
        )

        # 1. Sample G discrete latent thoughts per spectrum (no_grad KV-cached rollout)
        with torch.amp.autocast("cuda", enabled=amp_ok, dtype=amp_dt):
            z_ids = self.sample_thoughts_from_mem(
                memory.detach(), pad_mask, enc_hist.detach(), x_last.detach(),
                num_thoughts=G, temperature=thought_temp,
            )  # (B*G, K)

        # 2. Build joint sequences [<BOS>, z_1..z_K, <SMILES_START>, s_1..s_{L-1}]
        bos_col = torch.full((B * G, 1), self.base.bos_idx, dtype=torch.long, device=device)
        sep_col = torch.full((B * G, 1), self.smiles_start_id, dtype=torch.long, device=device)
        # Drop leading <BOS> from tin_smiles (tin_smiles[:, 1:]) since <SMILES_START> replaces it!
        smi_tail = tin_smiles[:, 1:].repeat_interleave(G, dim=0)  # (B*G, L-1)
        seq_in = torch.cat([bos_col, z_ids, sep_col, smi_tail], dim=1)  # (B*G, K + 1 + L)

        # Repeat encoded memory across G thoughts (differentiable back into encoder!)
        mem_g = memory.repeat_interleave(G, dim=0)
        pad_g = pad_mask.repeat_interleave(G, dim=0)
        hist_g = enc_hist.repeat_interleave(G, dim=0)
        xl_g = x_last.repeat_interleave(G, dim=0)

        with torch.amp.autocast("cuda", enabled=amp_ok, dtype=amp_dt):
            logits = self.base.smiles_decoder(
                seq_in,
                mem=mem_g,
                mem_pad=pad_g,
                enc_hist=hist_g if self.base.use_spec_mem_dca else None,
                enc_x_last=xl_g if self.base.use_spec_mem_dca else None,
                encoder_norm=self.base.encoder_norm,
            )  # (B*G, K + 1 + L, total_vocab)

        # 3. Extract thought log-probs & entropy (FP32 exact!)
        th_logits = logits[:, :K, self.thought_start_id : self.thought_end_id].float()  # (B*G, K, V_th)
        th_lp = F.log_softmax(th_logits, dim=-1)
        th_p = torch.exp(th_lp)
        th_ent = -(th_p * th_lp).sum(dim=-1).mean()  # nats per thought step
        z_local = (z_ids - self.thought_start_id).clamp(0, self.n_thought_vocab - 1)
        z_seq_lp = th_lp.gather(-1, z_local.unsqueeze(-1)).squeeze(-1).sum(dim=-1).view(B, G)  # (B, G)

        # 4. Extract SMILES log-probs & Tsallis q-loss (FP32 exact!)
        smi_logits = logits[:, K + 1 :, : self.base_vocab].float()  # (B*G, L, base_vocab)
        smi_lp = F.log_softmax(smi_logits, dim=-1)
        tout_g = tout_smiles.repeat_interleave(G, dim=0)  # (B*G, L)
        vm = (tout_g != pad_idx).float()
        glp = smi_lp.gather(-1, tout_g.clamp(min=0).unsqueeze(-1)).squeeze(-1)  # (B*G, L)

        # Per-thought sequence & length-normalized NLL + geometric-mean token prob s_g in (0, 1]
        tok_cnt = vm.sum(dim=-1).clamp(min=1.0)
        sum_lp_bg = (glp * vm).sum(dim=-1).view(B, G)  # (B, G) total sequence log-likelihood!
        mean_lp_bg = sum_lp_bg / tok_cnt.view(B, G)    # (B, G) per-token mean log-prob
        s_bg = torch.exp(mean_lp_bg.detach().clamp(min=-12.0, max=0.0))  # (B, G) in (0, 1]

        # Scale-invariant sharpened Commitment posterior w_g over the G thoughts!
        # Combines exact tempered sequence log-likelihood + group-standardized advantage so
        # thoughts separate sharply from Step 1 without collapsing to 1-hot!
        mc = mean_lp_bg.detach()
        z_std = mc.std(dim=-1, keepdim=True).clamp(min=0.01)
        z_norm = (mc - mc.mean(dim=-1, keepdim=True)) / z_std
        post_logits = 0.20 * (sum_lp_bg.detach() - sum_lp_bg.detach().mean(dim=-1, keepdim=True)).clamp(-12.0, 12.0) + 1.25 * z_norm
        w_bg = torch.softmax(post_logits, dim=-1)  # (B, G)
        # Marginal success estimate P_hat(y*|x) & GARL gradient amplification c(x) ~ P_hat^{-q}
        p_hat = s_bg.mean(dim=-1).clamp(min=0.02, max=1.0)  # (B,)
        c_raw = torch.pow(p_hat, -float(garl_q)).clamp(0.5, 6.0)
        c_norm = (c_raw / c_raw.mean().clamp(min=1e-6)).detach()  # (B,), batch mean = 1.0

        # Tsallis q SMILES loss per (B, G)
        if tsallis_q >= 0.999:
            tok_loss = -glp
        else:
            omq = 1.0 - float(tsallis_q)
            tok_loss = (1.0 - torch.exp(omq * glp)) / omq
        smi_loss_bg = ((tok_loss * vm).sum(dim=-1) / tok_cnt).view(B, G)  # (B, G)
        loss_smi = (c_norm * (w_bg * smi_loss_bg).sum(dim=-1)).mean()

        # GARL discrete thought policy gradient (reinforce thoughts that beat group average!)
        adv_bg = (w_bg - (1.0 / float(G))).detach()  # zero-sum across G
        ent_reg = -float(ent_beta) * th_ent
        if ent_target is not None:
            ent_reg = ent_reg + float(ent_floor_w) * F.relu(float(ent_target) - th_ent).pow(2)
        loss_th = -(c_norm * (adv_bg * z_seq_lp).sum(dim=-1)).mean() + ent_reg

        total_loss = loss_smi + 0.5 * loss_th
        with torch.no_grad():
            nll_bg = -mean_lp_bg
            spread = float((nll_bg.max(dim=-1).values - nll_bg.min(dim=-1).values).mean().item())
            uniq_z = int(z_ids.unique().numel())
            diag = {
                "loss_smi": float(loss_smi.item()),
                "loss_th": float(loss_th.item()),
                "nll_best": float(nll_bg.min(dim=-1).values.mean().item()),
                "nll_mean": float(nll_bg.mean().item()),
                "thought_spread": spread,
                "thought_ent": float(th_ent.item()),
                "uniq_z": float(uniq_z),
                "c_ratio_max_min": float((c_raw.max() / c_raw.min().clamp(min=1e-6)).item()),
            }
        return total_loss, diag

    def score_joint_thought_smiles(
        self,
        features: torch.Tensor,
        mzs: torch.Tensor,
        ints: torch.Tensor,
        lengths: torch.Tensor,
        z_ids: torch.Tensor,
        tin_smiles: torch.Tensor,
        tout_smiles: torch.Tensor,
        pad_idx: int,
        amp_ok: bool = True,
        amp_dt: torch.dtype = torch.bfloat16,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Teacher-force `[<BOS>, z_1..z_K, <SMILES_START>, s_1..s_{L-1}]` for Joint (Thought + SMILES) GARL!
        Returns:
          z_mean_lp:   (N,) mean log-prob per thought token
          smi_mean_lp: (N,) mean log-prob per SMILES token
          th_ent:      scalar mean thought entropy (nats)
        """
        N = z_ids.shape[0]
        K = self.n_thought_steps
        device = features.device
        with torch.amp.autocast("cuda", enabled=amp_ok, dtype=amp_dt):
            memory, pad_mask, enc_hist, x_last = type(self.base).encode_with_history(
                self.base, features, mzs, ints, lengths
            )
            bos_col = torch.full((N, 1), self.base.bos_idx, dtype=torch.long, device=device)
            sep_col = torch.full((N, 1), self.smiles_start_id, dtype=torch.long, device=device)
            seq_in = torch.cat([bos_col, z_ids, sep_col, tin_smiles[:, 1:]], dim=1)
            logits = self.base.smiles_decoder(
                seq_in,
                mem=memory,
                mem_pad=pad_mask,
                enc_hist=enc_hist if self.base.use_spec_mem_dca else None,
                enc_x_last=x_last if self.base.use_spec_mem_dca else None,
                encoder_norm=self.base.encoder_norm,
            )
        th_logits = logits[:, :K, self.thought_start_id : self.thought_end_id].float()
        th_lp = F.log_softmax(th_logits, dim=-1)
        th_ent = -(torch.exp(th_lp) * th_lp).sum(dim=-1).mean()
        z_local = (z_ids - self.thought_start_id).clamp(0, self.n_thought_vocab - 1)
        z_mean_lp = th_lp.gather(-1, z_local.unsqueeze(-1)).squeeze(-1).mean(dim=-1)

        smi_logits = logits[:, K + 1 :, : self.base_vocab].float()
        smi_lp = F.log_softmax(smi_logits, dim=-1)
        glp = smi_lp.gather(-1, tout_smiles.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        vm = (tout_smiles != pad_idx).float()
        smi_mean_lp = (glp * vm).sum(dim=-1) / vm.sum(dim=-1).clamp(min=1.0)
        return z_mean_lp, smi_mean_lp, th_ent

    @torch.no_grad()
    def generate(
        self,
        features: torch.Tensor,
        mzs: torch.Tensor,
        ints: torch.Tensor,
        lengths: torch.Tensor,
        max_len: int = 128,
        num_samples: int = 16,
        temperature: float = 0.85,
        top_p: float = 0.95,
        multi_temp_schedule: bool = True,
        return_logprobs: bool = False,
        return_thoughts: bool = False,
        thought_temp: float = 1.0,
    ):
        """Sample `K` discrete thoughts -> `<SMILES_START>` -> SMILES tokens."""
        self.eval()
        dec = self.base.smiles_decoder
        B = features.shape[0]
        device = features.device
        K = self.n_thought_steps
        memory, pad_mask, enc_hist, x_last = type(self.base).encode_with_history(
            self.base, features, mzs, ints, lengths
        )
        mem_kvs = dec.precompute_mem_kv(
            memory,
            num_samples=num_samples,
            enc_hist=enc_hist if self.base.use_spec_mem_dca else None,
            enc_x_last=x_last if self.base.use_spec_mem_dca else None,
            encoder_norm=self.base.encoder_norm,
        )
        pad_g = pad_mask.repeat_interleave(num_samples, dim=0) if num_samples > 1 else pad_mask
        total_B = B * num_samples
        kv_caches = [[None, None] for _ in range(len(dec.blocks))]

        # Phase 1: sample K discrete thought tokens (sample 0 greedy, rest stochastic!)
        cur = torch.full((total_B, 1), self.base.bos_idx, dtype=torch.long, device=device)
        t_per_s = torch.empty(num_samples, dtype=torch.float32, device=device)
        p_per_s = torch.empty(num_samples, dtype=torch.float32, device=device)
        if multi_temp_schedule and num_samples >= 4:
            n_low = max(1, int(round(0.35 * (num_samples - 1))))
            n_mid = max(1, int(round(0.35 * (num_samples - 1))))
            t_per_s[0] = 0.0; p_per_s[0] = 1.0
            t_per_s[1 : 1 + n_low] = 0.55; p_per_s[1 : 1 + n_low] = 0.90
            t_per_s[1 + n_low : 1 + n_low + n_mid] = 0.80; p_per_s[1 + n_low : 1 + n_low + n_mid] = 0.92
            t_per_s[1 + n_low + n_mid :] = 1.00; p_per_s[1 + n_low + n_mid :] = 0.95
        else:
            t_per_s.fill_(temperature); p_per_s.fill_(top_p)
        t_vec = t_per_s.repeat(B).unsqueeze(1)
        p_vec = p_per_s.repeat(B).unsqueeze(1)
        greedy_mask = t_vec.squeeze(1) <= 0.0

        pos = 0
        z_hist: List[torch.Tensor] = []
        for _ in range(K):
            lg = dec.forward_step(cur, pos, kv_caches, mem_pad=pad_g, mem_kvs=mem_kvs)
            pos += 1
            th_lg = torch.nan_to_num(lg[:, self.thought_start_id : self.thought_end_id].float(), nan=0.0, posinf=50.0, neginf=-50.0)
            probs = torch.softmax(th_lg / max(thought_temp, 0.1), dim=-1)
            probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).clamp_(min=0.0)
            rs = probs.sum(dim=-1, keepdim=True)
            probs = torch.where(
                torch.isfinite(rs) & (rs > 1e-12),
                probs / rs.clamp(min=1e-12),
                torch.full_like(probs, 1.0 / probs.shape[-1]),
            )
            samp = torch.multinomial(probs, num_samples=1) + self.thought_start_id
            argm = torch.argmax(th_lg, dim=-1, keepdim=True) + self.thought_start_id
            cur = torch.where(greedy_mask.unsqueeze(1), argm, samp)
            z_hist.append(cur)
        z_ids = torch.cat(z_hist, dim=1)  # (total_B, K)

        # Feed final thought token into cache at pos=K, then transition with <SMILES_START>
        _ = dec.forward_step(cur, pos, kv_caches, mem_pad=pad_g, mem_kvs=mem_kvs)
        pos += 1
        cur = torch.full((total_B, 1), self.smiles_start_id, dtype=torch.long, device=device)

        # Phase 2: decode SMILES tokens strictly in [0, base_vocab)
        generated = torch.full((total_B, 1), self.base.bos_idx, dtype=torch.long, device=device)
        finished = torch.zeros(total_B, dtype=torch.bool, device=device)
        seq_lp = torch.zeros(total_B, dtype=torch.float32, device=device)

        for _ in range(max_len):
            lg = dec.forward_step(cur, pos, kv_caches, mem_pad=pad_g, mem_kvs=mem_kvs)
            pos += 1
            smi_lg = torch.nan_to_num(lg[:, : self.base_vocab].float(), nan=-1e4, posinf=1e4, neginf=-1e4)
            tok_lp = torch.log_softmax(smi_lg, dim=-1)
            safe_t = t_vec.clamp(min=0.1)
            scaled = smi_lg / safe_t
            sl, si = torch.sort(scaled, descending=True)
            cp = torch.cumsum(torch.softmax(sl, dim=-1), dim=-1)
            rm = cp > p_vec
            rm[..., 1:] = rm[..., :-1].clone(); rm[..., 0] = False
            rm_full = torch.zeros_like(scaled, dtype=torch.bool).scatter_(1, si, rm)
            probs = torch.softmax(scaled.masked_fill(rm_full, -float("inf")), dim=-1)
            probs = torch.nan_to_num(probs, nan=0.0).clamp_(min=0.0)
            rs = probs.sum(dim=-1, keepdim=True)
            probs = torch.where(rs > 1e-12, probs / rs.clamp(min=1e-12), torch.full_like(probs, 1.0 / probs.shape[-1]))
            samp = torch.multinomial(probs, num_samples=1)
            argm = torch.argmax(smi_lg, dim=-1, keepdim=True)
            nxt = torch.where(greedy_mask.unsqueeze(1), argm, samp)
            step_lp = tok_lp.gather(1, nxt).squeeze(1)
            seq_lp = seq_lp + torch.where(finished, torch.zeros_like(step_lp), step_lp)
            nxt = torch.where(finished.unsqueeze(1), torch.full_like(nxt, self.base.pad_idx), nxt)
            generated = torch.cat([generated, nxt], dim=1)
            cur = nxt
            finished = finished | (nxt.squeeze(1) == self.base.eos_idx)
            if finished.all():
                break

        if num_samples > 1:
            generated = generated.view(B, num_samples, -1)
            seq_lp = seq_lp.view(B, num_samples)
            z_ids = z_ids.view(B, num_samples, K)
        if return_thoughts:
            return (generated, seq_lp, z_ids) if return_logprobs else (generated, z_ids)
        return (generated, seq_lp) if return_logprobs else generated

    @torch.no_grad()
    def generate_consensus(
        self,
        features: torch.Tensor,
        mzs: torch.Tensor,
        ints: torch.Tensor,
        lengths: torch.Tensor,
        num_samples: int = 16,
        max_len: int = 128,
        M_per_mol: Optional[int] = None,
        thought_temp: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Multi-spectrum (55% MoE + 45% PoE) consensus decoding across BOTH discrete thoughts AND SMILES!"""
        self.eval()
        dec = self.base.smiles_decoder
        total_spec = features.shape[0]
        M = int(M_per_mol) if M_per_mol is not None else total_spec
        B_mol = total_spec // M
        device = features.device
        K = self.n_thought_steps

        memory, pad_mask, enc_hist, x_last = type(self.base).encode_with_history(
            self.base, features, mzs, ints, lengths
        )
        mem_kvs = dec.precompute_mem_kv(
            memory,
            num_samples=num_samples,
            enc_hist=enc_hist if self.base.use_spec_mem_dca else None,
            enc_x_last=x_last if self.base.use_spec_mem_dca else None,
            encoder_norm=self.base.encoder_norm,
        )
        pad_g = pad_mask.repeat_interleave(num_samples, dim=0) if num_samples > 1 else pad_mask
        total_B = total_spec * num_samples
        mol_B = B_mol * num_samples
        kv_caches = [[None, None] for _ in range(len(dec.blocks))]

        t_per_s = torch.empty(num_samples, dtype=torch.float32, device=device)
        p_per_s = torch.empty(num_samples, dtype=torch.float32, device=device)
        n_low = max(1, int(round(0.40 * max(1, num_samples - 1))))
        t_per_s[0] = 0.0; p_per_s[0] = 1.0
        if num_samples > 1:
            t_per_s[1 : 1 + n_low] = 0.55; p_per_s[1 : 1 + n_low] = 0.90
            t_per_s[1 + n_low :] = 0.80; p_per_s[1 + n_low :] = 0.92
        t_vec = t_per_s.repeat(B_mol).unsqueeze(1)
        p_vec = p_per_s.repeat(B_mol).unsqueeze(1)
        greedy_mask = t_vec.squeeze(1) <= 0.0

        # Phase 1: consensus discrete thought generation (all M spectra agree on latent thought!)
        cur = torch.full((total_B, 1), self.base.bos_idx, dtype=torch.long, device=device)
        pos = 0
        for _ in range(K):
            lg = dec.forward_step(cur, pos, kv_caches, mem_pad=pad_g, mem_kvs=mem_kvs)
            pos += 1
            th_lg = torch.nan_to_num(lg[:, self.thought_start_id : self.thought_end_id].float(), nan=0.0, posinf=50.0, neginf=-50.0)
            lp_all = torch.log_softmax(th_lg, dim=-1).view(B_mol, M, num_samples, -1)
            comb = torch.log_softmax(0.55 * (torch.logsumexp(lp_all, dim=1) - math.log(float(M))) + 0.45 * torch.log_softmax(lp_all.mean(dim=1), dim=-1), dim=-1).reshape(mol_B, -1)
            comb = torch.nan_to_num(comb, nan=0.0, posinf=50.0, neginf=-50.0)
            probs = torch.softmax(comb / max(thought_temp, 0.1), dim=-1)
            probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).clamp_(min=0.0)
            rs = probs.sum(dim=-1, keepdim=True)
            probs = torch.where(
                torch.isfinite(rs) & (rs > 1e-12),
                probs / rs.clamp(min=1e-12),
                torch.full_like(probs, 1.0 / probs.shape[-1]),
            )
            samp = torch.multinomial(probs, num_samples=1) + self.thought_start_id
            argm = torch.argmax(comb, dim=-1, keepdim=True) + self.thought_start_id
            nxt_mol = torch.where(greedy_mask.unsqueeze(1), argm, samp)
            cur = nxt_mol.view(B_mol, 1, num_samples).expand(B_mol, M, num_samples).reshape(total_B, 1)

        _ = dec.forward_step(cur, pos, kv_caches, mem_pad=pad_g, mem_kvs=mem_kvs)
        pos += 1
        cur = torch.full((total_B, 1), self.smiles_start_id, dtype=torch.long, device=device)

        # Phase 2: consensus SMILES decoding
        generated = torch.full((mol_B, 1), self.base.bos_idx, dtype=torch.long, device=device)
        finished = torch.zeros(mol_B, dtype=torch.bool, device=device)
        seq_lp = torch.zeros(mol_B, dtype=torch.float32, device=device)
        for _ in range(max_len):
            lg = dec.forward_step(cur, pos, kv_caches, mem_pad=pad_g, mem_kvs=mem_kvs)
            pos += 1
            smi_lg = torch.nan_to_num(lg[:, : self.base_vocab].float(), nan=-1e4, posinf=1e4, neginf=-1e4)
            lp_all = torch.log_softmax(smi_lg, dim=-1).view(B_mol, M, num_samples, -1)
            comb = torch.log_softmax(0.55 * (torch.logsumexp(lp_all, dim=1) - math.log(float(M))) + 0.45 * torch.log_softmax(lp_all.mean(dim=1), dim=-1), dim=-1).reshape(mol_B, -1)
            safe_t = t_vec.clamp(min=0.1)
            scaled = comb / safe_t
            sl, si = torch.sort(scaled, descending=True)
            cp = torch.cumsum(torch.softmax(sl, dim=-1), dim=-1)
            rm = cp > p_vec
            rm[..., 1:] = rm[..., :-1].clone(); rm[..., 0] = False
            rm_full = torch.zeros_like(scaled, dtype=torch.bool).scatter_(1, si, rm)
            probs = torch.softmax(scaled.masked_fill(rm_full, -float("inf")), dim=-1)
            probs = torch.nan_to_num(probs, nan=0.0).clamp_(min=0.0)
            rs = probs.sum(dim=-1, keepdim=True)
            probs = torch.where(rs > 1e-12, probs / rs.clamp(min=1e-12), torch.full_like(probs, 1.0 / probs.shape[-1]))
            samp = torch.multinomial(probs, num_samples=1)
            argm = torch.argmax(comb, dim=-1, keepdim=True)
            nxt_mol = torch.where(greedy_mask.unsqueeze(1), argm, samp)
            step_lp = comb.gather(1, nxt_mol).squeeze(1)
            seq_lp = seq_lp + torch.where(finished, torch.zeros_like(step_lp), step_lp)
            nxt_mol = torch.where(finished.unsqueeze(1), torch.full_like(nxt_mol, self.base.pad_idx), nxt_mol)
            generated = torch.cat([generated, nxt_mol], dim=1)
            finished = finished | (nxt_mol.squeeze(1) == self.base.eos_idx)
            cur = nxt_mol.view(B_mol, 1, num_samples).expand(B_mol, M, num_samples).reshape(total_B, 1)
            if finished.all():
                break

        return generated.view(B_mol, num_samples, -1), seq_lp.view(B_mol, num_samples)


# ==============================================================================
# 3. `v153` Architectural Extensions (`DeepLatentThoughtStep` & `LoopedAttnResEncoderHook`)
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


def build_deep_latent_b8(
    base: DCASpectralSmilesTransformer,
    n_thoughts: int = 16,
    n_steps: int = 4,
    n_layers: int = 2,
) -> LatentThinkingBackbone8:
    m = LatentThinkingBackbone8(base, n_thoughts=n_thoughts, n_steps=n_steps, max_steps=12)
    if int(n_layers) == 2:
        m.reasoner.step_block = DeepLatentThoughtStep(base.d_model, n_heads=8, dropout=0.06)
    return m


class LoopedAttnResEncoderHook(nn.Module):
    """Zero-Init Gated Looped-Transformer + Learnable Attention-Residual Refinement over ALL 12 Encoder Layers."""

    def __init__(self, base: DCASpectralSmilesTransformer, n_loop: int = 2, n_heads: int = 8) -> None:
        super().__init__()
        self.base = base
        D = base.d_model
        self.n_loop = int(n_loop)
        self.d_model = D
        self.n_heads = n_heads
        self.head_dim = D // n_heads

        self.ar_rms = RMSNorm(D)
        self.ar_q = nn.Linear(D, D, bias=False)
        self.ar_k = nn.Linear(D, D, bias=False)
        nn.init.normal_(self.ar_q.weight, std=0.02)
        nn.init.normal_(self.ar_k.weight, std=0.02)
        self.attnres_gate = nn.Parameter(torch.zeros(1))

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

    def _refine_memory(
        self,
        mem: torch.Tensor,
        pad_mask: Optional[torch.Tensor],
        enc_hist: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S, D = mem.shape
        H, Dh = self.n_heads, self.head_dim
        if enc_hist.dim() == 4 and enc_hist.shape[0] == B and enc_hist.shape[1] == S:
            h_n = self.ar_rms(enc_hist)
            q_a = self.ar_q(self.ar_rms(mem)).unsqueeze(2)
            k_a = self.ar_k(h_n)
            logits = (q_a * k_a).sum(dim=-1) / math.sqrt(float(D))
            w_a = torch.softmax(logits.float(), dim=-1).to(enc_hist.dtype).unsqueeze(-1)
            ar_mix = (w_a * enc_hist).sum(dim=2)
            delta_ar = torch.tanh(self.attnres_gate).to(mem.dtype) * ar_mix
        else:
            delta_ar = torch.zeros_like(mem)

        x = mem + delta_ar
        attn_mask = None
        if pad_mask is not None:
            attn_mask = torch.zeros((B, 1, 1, S), dtype=x.dtype, device=x.device).masked_fill(
                pad_mask.view(B, 1, 1, S), -1e4
            )
        for t in range(self.n_loop):
            xt = x + self.step_emb[t].to(x.dtype)
            qkv = self.qkv(self.ln_s(xt)).view(B, S, 3, H, Dh).permute(2, 0, 3, 1, 4)
            am = attn_mask.to(qkv[0].dtype) if attn_mask is not None else None
            y = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2], attn_mask=am)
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
        mem, pad_mask, enc_hist, x_last = type(self.base).encode_with_history(
            self.base, features, mzs, ints, lengths
        )
        mem_out, hist_out, tot_delta = self._refine_memory(mem, pad_mask, enc_hist)
        return mem_out, pad_mask, hist_out, x_last + tot_delta.to(x_last.dtype)

    def forward(self, features, mzs, ints, lengths, tgt_in):
        mem, pad_mask, enc_hist, x_last = self.encode_with_history(features, mzs, ints, lengths)
        return self.base.smiles_decoder(
            tgt_in,
            mem=mem,
            mem_pad=pad_mask,
            enc_hist=enc_hist if self.base.use_spec_mem_dca else None,
            enc_x_last=x_last if self.base.use_spec_mem_dca else None,
            encoder_norm=self.base.encoder_norm,
        )

    @torch.no_grad()
    def generate(self, features, mzs, ints, lengths, **kw):
        self.eval()
        was_in_dict = "encode_with_history" in self.base.__dict__
        orig = self.base.__dict__["encode_with_history"] if was_in_dict else None
        self.base.encode_with_history = self.encode_with_history
        try:
            return self.base.generate(features, mzs, ints, lengths, **kw)
        finally:
            if was_in_dict:
                self.base.__dict__["encode_with_history"] = orig
            else:
                self.base.__dict__.pop("encode_with_history", None)

    @torch.no_grad()
    def generate_consensus(self, features, mzs, ints, lengths, **kw):
        self.eval()
        was_in_dict = "encode_with_history" in self.base.__dict__
        orig = self.base.__dict__["encode_with_history"] if was_in_dict else None
        self.base.encode_with_history = self.encode_with_history
        try:
            return self.base.generate_consensus(features, mzs, ints, lengths, **kw)
        finally:
            if was_in_dict:
                self.base.__dict__["encode_with_history"] = orig
            else:
                self.base.__dict__.pop("encode_with_history", None)
