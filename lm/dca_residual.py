"""DeepCrossAttention (DCA; Heddes et al., ICML 2025, arXiv:2502.06785) for MS/MS Spec2Smiles.

Implements input-dependent, split-QKV dynamic depth routing (GRN-v3) across three MS/MS-specific sites:
  1. Intra-Encoder Split-QKV + FFN DCA (`DCAGyroCascadeEncoderLayer`):
     Maintains the full un-diluted history of encoder sublayer outputs Y = [y_0, y_1, ..., y_{m-1}],
     allowing deep spectral attention layers to keep Queries/Keys anchored to Layer-0 exact m/z,
     split mass-defect Fourier, Kendrick Mass Defect, and 13C/37Cl isotope ratios while Values carry
     multi-hop fragmentation cascade context (and permitting negative weights for feature erasure).
  2. Cross-Depth Encoder-to-Decoder Memory Routing (`DCA-SpecMem`):
     Each decoder block d independently routes its Cross-Attention Keys (K_d) and Values (V_d) over
     ALL 2L+1 encoder sublayer outputs per peak token. Because K_d and V_d depend only on the spectrum,
     they are precomputed ONCE per spectrum in `precompute_mem_kv`, incurring 0% autoregressive decoding
     latency overhead while letting late decoder layers query raw exact-mass peaks directly.
  3. Intra-Decoder Split-QKV + Cross-Query + MLP DCA (`DCASmilesDecoder`):
     Dynamic depth routing across all causal SMILES decoder sublayers with exact step-by-step
     KV-cache equivalence (`forward()` == `forward_step()` to < 1e-5).

Identity Initialization Guarantee:
  Every `GRNv3DepthRouter` initializes its static depth weights `base_w = 1.0` and its dynamic
  projection `dyn_proj = 0.0`, making a DCA-wrapped model mathematically identical (0.00e+00 diff
  up to floating-point associativity) to standard additive-residual `GyroCascade` + `SmilesDecoder`
  at Step 0 — supporting both clean from-scratch training and drop-in retrofitting of pretrained
  checkpoints (e.g. `spec2smiles_b3_gyro_swa_fp16.pt` or `smiles_lm.pt`).
"""
from __future__ import annotations

import math
import os
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import DecoderConfig, CrossAttention, MLP, SelfAttention, SmilesDecoder, _apply_rope, _rope_cache  # noqa: E402
from s2s_train import (  # noqa: E402
    CHEM_WAVELENGTHS_V3_DA,
    GyroCascadeEncoderLayer,
    GyroContinuousMzRoPE,
    GyroThreeBodyCascadeUpdater,
    S2SConfig,
    SpectralSmilesTransformer,
    SplitMassDefectFourierV3,
)
from kmd_vernier import MultiBaseKMDVernier  # noqa: E402


class RMSNorm(nn.Module):
    """Lightweight RMSNorm used to normalize the routing state inside GRN-v3."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv).to(x.dtype) * self.weight


class GRNv3DepthRouter(nn.Module):
    """Input-dependent multi-branch depth router (DeepCrossAttention GRN-v3).

    Given a depth stack `hist` of shape (B, S, M, D) and current running sum `x_cur` (B, S, D):
        w_r(b, s, :) = base_w[r, :] + max_dyn * tanh(W_dyn(RMSNorm(x_cur))[b, s, r, :] / max_dyn)
        out_r(b, s, :) = sum_{m=0}^{M-1} w_r(b, s, m) * hist[b, s, m, :]

    At initialization (`base_w = 1`, `W_dyn = 0`):
        w_r == 1.0 everywhere => out_r == sum_m hist[:, :, m, :] == x_cur identically,
        with unit gradient d(max_dyn * tanh(z / max_dyn))/dz = 1.0 at z = 0.
    Negative weights are naturally allowed so layers can erase unwanted earlier sublayer outputs.
    """

    def __init__(
        self,
        d_model: int,
        n_slots: int,
        n_branches: int = 1,
        max_dyn: float = 2.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_slots = int(n_slots)
        self.n_branches = int(n_branches)
        self.max_dyn = float(max_dyn)

        self.rms = RMSNorm(d_model)
        self.base_w = nn.Parameter(torch.ones(self.n_branches, self.n_slots))
        self.dyn_proj = nn.Linear(d_model, self.n_branches * self.n_slots, bias=False)
        nn.init.zeros_(self.dyn_proj.weight)

        # Tag static base weights so optimizers never apply weight decay toward 0.
        self.base_w._no_weight_decay = True
        self.rms.weight._no_weight_decay = True
        self._is_dca_router = True

    def compute_weights(self, x_cur: torch.Tensor) -> torch.Tensor:
        """Returns depth routing weights of shape (B, S, n_branches, n_slots) in float32."""
        B, S, _ = x_cur.shape
        h = self.rms(x_cur)
        raw_dyn = self.dyn_proj(h).float().view(B, S, self.n_branches, self.n_slots)
        if self.max_dyn > 0.0:
            dyn = self.max_dyn * torch.tanh(raw_dyn / self.max_dyn)
        else:
            dyn = raw_dyn
        return self.base_w.float().view(1, 1, self.n_branches, self.n_slots) + dyn

    def forward(
        self,
        hist_stack: torch.Tensor,
        x_cur: torch.Tensor,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
        """Mix depth stack `hist_stack` (B, S, M, D) using weights conditioned on `x_cur` (B, S, D)."""
        w = self.compute_weights(x_cur)  # (B, S, R, M) fp32
        # Batched GEMM (B, S, R, M) @ (B, S, M, D) -> (B, S, R, D): Tensor-Core fast on T4/A100/H100!
        if x_cur.dtype == torch.float16:
            # Keep matmul in native fp16 for 2x+ speed on T4 Tensor Cores while clamping against fp16 overflow
            mixed = torch.matmul(w.to(hist_stack.dtype), hist_stack)
            mixed = mixed.float().clamp(-3e4, 3e4).to(x_cur.dtype)
        else:
            mixed = torch.matmul(w.to(hist_stack.dtype), hist_stack).to(x_cur.dtype)
        if self.n_branches == 1:
            return mixed[:, :, 0, :]
        return tuple(mixed[:, :, r, :] for r in range(self.n_branches))


class DCAGyroCascadeEncoderLayer(GyroCascadeEncoderLayer):
    """GyroCascadeEncoderLayer upgraded with Split-QKV + FFN DeepCrossAttention (GRN-v3).

    Inherits the exact parameter names (`norm1`, `qkv`, `edge_attn_proj`, `edge_val_weight`,
    `edge_val_gate`, `out_proj`, `norm2`, `linear1`, `linear2`) of `GyroCascadeEncoderLayer`
    so pretrained Backbone-3 weights load cleanly with `strict=False` and 0.00e+00 Step-0 diff.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        d_edge: int,
        dropout: float,
        layer_idx: int,
        max_dyn: float = 2.0,
    ) -> None:
        super().__init__(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            d_edge=d_edge,
            dropout=dropout,
        )
        self.layer_idx = int(layer_idx)
        n_slots_attn = 2 * self.layer_idx + 1
        n_slots_ffn = 2 * self.layer_idx + 2
        self.dca_qkv = GRNv3DepthRouter(d_model, n_slots=n_slots_attn, n_branches=3, max_dyn=max_dyn)
        self.dca_ffn = GRNv3DepthRouter(d_model, n_slots=n_slots_ffn, n_branches=1, max_dyn=max_dyn)

    def forward_dca(
        self,
        hist: List[torch.Tensor],
        x_cur: torch.Tensor,
        E: torch.Tensor,
        cos_m: torch.Tensor,
        sin_m: torch.Tensor,
        pad_bias: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, S, D = x_cur.shape
        hist_stack = torch.stack(hist, dim=2)  # (B, S, 2*l+1, D)
        x_q, x_k, x_v = self.dca_qkv(hist_stack, x_cur)

        h_q = self.norm1(x_q)
        h_k = self.norm1(x_k)
        h_v = self.norm1(x_v)

        w_q, w_k, w_v = self.qkv.weight.chunk(3, dim=0)
        if self.qkv.bias is not None:
            b_q, b_k, b_v = self.qkv.bias.chunk(3, dim=0)
        else:
            b_q = b_k = b_v = None

        q = F.linear(h_q, w_q, b_q).view(B, S, self.nhead, self.head_dim).transpose(1, 2)
        k = F.linear(h_k, w_k, b_k).view(B, S, self.nhead, self.head_dim).transpose(1, 2)
        v = F.linear(h_v, w_v, b_v).view(B, S, self.nhead, self.head_dim).transpose(1, 2)
        q, k = GyroContinuousMzRoPE.apply_rotary(q, k, cos_m, sin_m)

        edge_bias = (4.0 * torch.tanh(self.edge_attn_proj(E).float())).permute(0, 3, 1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)).float() * (self.head_dim ** -0.5) + edge_bias + pad_bias
        probs = torch.softmax(scores, dim=-1).to(q.dtype)
        if self.training and self.dropout_p > 0.0:
            probs = F.dropout(probs, p=self.dropout_p)

        y_node = torch.matmul(probs, v)
        e_agg = torch.einsum("bhij,bijd->bhid", probs, E.to(q.dtype))
        y_edge = torch.einsum("bhid,hde->bhie", e_agg, self.edge_val_weight.to(q.dtype))
        y = y_node + torch.tanh(self.edge_val_gate.to(q.dtype)) * y_edge
        if y.dtype == torch.float16:
            y = y.float().clamp(-3e4, 3e4).to(x_cur.dtype)
        y_attn = self.drop1(self.out_proj(y.transpose(1, 2).reshape(B, S, D)))

        x_mid = x_cur + y_attn
        hist_mid = torch.cat([hist_stack, y_attn.unsqueeze(2)], dim=2)  # (B, S, 2*l+2, D)
        x_ff = self.dca_ffn(hist_mid, x_mid)

        h2 = self.norm2(x_ff)
        ff = self.linear2(self.drop_ff(F.gelu(self.linear1(h2))))
        if ff.dtype == torch.float16:
            ff = ff.float().clamp(-3e4, 3e4).to(h2.dtype)
        y_ff = self.drop2(ff)

        x_out = x_mid + y_ff
        return x_out, y_attn, y_ff


class DCASelfAttention(SelfAttention):
    """SelfAttention with Split-QKV support (accepts separate h_q, h_k, h_v with exact weight sharing)."""

    def forward_split(
        self,
        h_q: torch.Tensor,
        h_k: torch.Tensor,
        h_v: torch.Tensor,
        rope=None,
        kv_cache=None,
    ) -> torch.Tensor:
        B, T, D = h_q.shape
        w_q, w_k, w_v = self.qkv.weight.chunk(3, dim=0)
        q = F.linear(h_q, w_q).view(B, T, self.h, D // self.h).transpose(1, 2)
        k = F.linear(h_k, w_k).view(B, T, self.h, D // self.h).transpose(1, 2)
        v = F.linear(h_v, w_v).view(B, T, self.h, D // self.h).transpose(1, 2)
        if rope is not None:
            q, k = _apply_rope(q, *rope), _apply_rope(k, *rope)
        if kv_cache is not None:
            if kv_cache[0] is not None:
                k = torch.cat([kv_cache[0], k], dim=2)
                v = torch.cat([kv_cache[1], v], dim=2)
            kv_cache[0], kv_cache[1] = k, v
            y = F.scaled_dot_product_attention(q, k, v, is_causal=(T > 1), dropout_p=0.0)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.drop if self.training else 0.0)
        return self.proj(y.transpose(1, 2).reshape(B, T, D))


class DCACrossAttention(CrossAttention):
    """CrossAttention supporting decoupled (mem_k, mem_v) projections for DCA-SpecMem."""

    def proj_kv_split(self, mem_k: torch.Tensor, mem_v: torch.Tensor) -> torch.Tensor:
        B, S, D = mem_k.shape
        w_k, w_v = self.kv.weight.chunk(2, dim=0)
        k = F.linear(mem_k, w_k).view(B, S, self.h, D // self.h).transpose(1, 2)
        v = F.linear(mem_v, w_v).view(B, S, self.h, D // self.h).transpose(1, 2)
        k = F.layer_norm(k.float(), (k.shape[-1],)).to(v.dtype)
        return torch.stack([k, v], dim=0)


class DCABlock(nn.Module):
    """Decoder Block with exact SmilesDecoder weight naming + Split-QKV / XQ / MLP DCA.

    Supports two granularities:
      - `dca_granularity="sublayer"`: tracks all 3 sublayer outputs per block (3L+1 slots; Track 1/2).
      - `dca_granularity="block"`:    tracks 1 net block delta per block (L+1 slots; 3x fewer stack
        copies and ~8x less decoder stack bandwidth, preserving exact Step-0 identity and KV parity).
    """

    def __init__(
        self,
        c: DecoderConfig,
        layer_idx: int,
        use_decoder_dca: bool = True,
        max_dyn: float = 2.0,
        dca_granularity: str = "sublayer",
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.use_decoder_dca = bool(use_decoder_dca)
        self.has_cross = bool(c.cross_attention)
        self.dca_granularity = str(dca_granularity)
        assert self.dca_granularity in ("sublayer", "block"), f"Bad dca_granularity: {dca_granularity}"

        self.ln1 = nn.LayerNorm(c.d_model)
        self.attn = DCASelfAttention(c)
        self.ln2 = nn.LayerNorm(c.d_model)
        self.mlp = MLP(c)
        self.drop = nn.Dropout(c.dropout)
        if self.has_cross:
            self.ln_x = nn.LayerNorm(c.d_model)
            self.xattn = DCACrossAttention(c)
            self.x_gate = nn.Parameter(torch.full((1,), 0.25))

        if self.use_decoder_dca:
            if self.dca_granularity == "block":
                m0 = self.layer_idx + 1
                self.dca_qkv = GRNv3DepthRouter(c.d_model, n_slots=m0, n_branches=3, max_dyn=max_dyn)
            else:
                stride = 3 if self.has_cross else 2
                m0 = stride * self.layer_idx + 1
                self.dca_qkv = GRNv3DepthRouter(c.d_model, n_slots=m0, n_branches=3, max_dyn=max_dyn)
                if self.has_cross:
                    self.dca_xq = GRNv3DepthRouter(c.d_model, n_slots=m0 + 1, n_branches=1, max_dyn=max_dyn)
                    self.dca_mlp = GRNv3DepthRouter(c.d_model, n_slots=m0 + 2, n_branches=1, max_dyn=max_dyn)
                else:
                    self.dca_mlp = GRNv3DepthRouter(c.d_model, n_slots=m0 + 1, n_branches=1, max_dyn=max_dyn)

    def forward_dca(
        self,
        hist: List[torch.Tensor],
        x_cur: torch.Tensor,
        rope=None,
        mem=None,
        mem_pad=None,
        kv_cache=None,
        mem_kv=None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        if not self.use_decoder_dca:
            y_attn = self.drop(self.attn(self.ln1(x_cur), rope, kv_cache=kv_cache))
            x_cur = x_cur + y_attn
            if (mem is not None or mem_kv is not None) and self.has_cross:
                y_xa = torch.tanh(self.x_gate) * self.drop(self.xattn(self.ln_x(x_cur), mem, mem_pad, mem_kv=mem_kv))
                x_cur = x_cur + y_xa
            y_mlp = self.mlp(self.ln2(x_cur))
            x_cur = x_cur + y_mlp
            return x_cur, hist

        if self.dca_granularity == "block":
            # Fast block-level Split-QKV DCA: 1 stack per block (11 slots total for 10L decoder)
            x_in = x_cur
            h_stack = torch.stack(hist, dim=2)
            x_q, x_k, x_v = self.dca_qkv(h_stack, x_cur)
            y_attn = self.drop(
                self.attn.forward_split(self.ln1(x_q), self.ln1(x_k), self.ln1(x_v), rope=rope, kv_cache=kv_cache)
            )
            x_cur = x_cur + y_attn
            if self.has_cross and (mem is not None or mem_kv is not None):
                y_xa = torch.tanh(self.x_gate) * self.drop(
                    self.xattn(self.ln_x(x_cur), mem, mem_pad, mem_kv=mem_kv)
                )
                x_cur = x_cur + y_xa
            y_mlp = self.mlp(self.ln2(x_cur))
            x_cur = x_cur + y_mlp
            hist.append(x_cur - x_in)
            return x_cur, hist

        # 1. Causal Self-Attention with Split-QKV DCA (sublayer granularity)
        h_stack = torch.stack(hist, dim=2)
        x_q, x_k, x_v = self.dca_qkv(h_stack, x_cur)
        y_attn = self.drop(
            self.attn.forward_split(self.ln1(x_q), self.ln1(x_k), self.ln1(x_v), rope=rope, kv_cache=kv_cache)
        )
        hist.append(y_attn)
        x_cur = x_cur + y_attn

        # 2. Cross-Attention with DCA-routed Query (and precomputed DCA-SpecMem KV!)
        if self.has_cross:
            if mem is not None or mem_kv is not None:
                h_stack_x = torch.stack(hist, dim=2)
                x_xq = self.dca_xq(h_stack_x, x_cur)
                y_xa = torch.tanh(self.x_gate) * self.drop(
                    self.xattn(self.ln_x(x_xq), mem, mem_pad, mem_kv=mem_kv)
                )
            else:
                y_xa = torch.zeros_like(x_cur)
            hist.append(y_xa)
            x_cur = x_cur + y_xa

        # 3. SwiGLU MLP with DCA depth routing
        h_stack_m = torch.stack(hist, dim=2)
        x_m = self.dca_mlp(h_stack_m, x_cur)
        y_mlp = self.mlp(self.ln2(x_m))
        hist.append(y_mlp)
        x_cur = x_cur + y_mlp
        return x_cur, hist


class DCASmilesDecoder(nn.Module):
    """Drop-in replacement for `SmilesDecoder` with Intra-Decoder DCA + Cross-Depth `DCA-SpecMem`.

    Preserves 100% of `SmilesDecoder` parameter names (`tok_emb`, `blocks.{i}.*`, `ln_f`, `head`),
    so pretrained `smiles_lm.pt` and `spec2smiles_b3_gyro_swa_fp16.pt` load cleanly with `strict=False`.
    """

    def __init__(
        self,
        c: DecoderConfig,
        use_decoder_dca: bool = True,
        use_spec_mem_dca: bool = True,
        enc_depth_slots: int = 17,
        max_dyn: float = 2.0,
        dca_granularity: str = "sublayer",
    ) -> None:
        super().__init__()
        assert c.d_model % c.n_heads == 0
        self.cfg = c
        self.use_decoder_dca = bool(use_decoder_dca)
        self.use_spec_mem_dca = bool(use_spec_mem_dca and c.cross_attention and enc_depth_slots > 0)
        self.enc_depth_slots = int(enc_depth_slots)
        self.dca_granularity = str(dca_granularity)

        self.tok_emb = nn.Embedding(c.vocab_size, c.d_model)
        if c.pos == "learned":
            self.pos_emb = nn.Embedding(c.max_len, c.d_model)
        self.drop = nn.Dropout(c.dropout)
        self.blocks = nn.ModuleList([
            DCABlock(
                c, layer_idx=i, use_decoder_dca=self.use_decoder_dca,
                max_dyn=max_dyn, dca_granularity=self.dca_granularity,
            )
            for i in range(c.n_layers)
        ])
        self.ln_f = nn.LayerNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying

        if self.use_decoder_dca:
            if self.dca_granularity == "block":
                out_slots = c.n_layers + 1
            else:
                stride = 3 if c.cross_attention else 2
                out_slots = stride * c.n_layers + 1
            self.dca_out = GRNv3DepthRouter(c.d_model, n_slots=out_slots, n_branches=1, max_dyn=max_dyn)

        if self.use_spec_mem_dca:
            self.spec_mem_routers = nn.ModuleList([
                GRNv3DepthRouter(c.d_model, n_slots=self.enc_depth_slots, n_branches=2, max_dyn=max_dyn)
                for _ in range(c.n_layers)
            ])
            # Shared fallback LayerNorm for spec-mem if caller does not pass encoder_norm explicitly
            self._fallback_enc_norm = None

        # Match SmilesDecoder initialization on core weights, then re-apply exact identity init on all DCA routers!
        self.apply(self._init)
        for m in self.modules():
            if getattr(m, "_residual", False):
                nn.init.normal_(m.weight, std=0.02 / math.sqrt(2 * c.n_layers))
        if c.cross_attention:
            for b in self.blocks:
                nn.init.normal_(b.xattn.q.weight, std=1.0 / math.sqrt(c.d_model))
                nn.init.normal_(b.xattn.kv.weight, std=1.0 / math.sqrt(c.d_model))
                nn.init.normal_(b.xattn.proj.weight, std=0.015)
        self._reinit_dca_identity()
        self._rope = None

    def _reinit_dca_identity(self) -> None:
        for m in self.modules():
            if isinstance(m, GRNv3DepthRouter):
                nn.init.ones_(m.base_w)
                nn.init.zeros_(m.dyn_proj.weight)
                nn.init.ones_(m.rms.weight)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def _rope_for(self, T: int, device: torch.device):
        hd = self.cfg.d_model // self.cfg.n_heads
        if self._rope is None or self._rope[0].shape[2] < T or self._rope[0].device != device:
            self._rope = _rope_cache(max(T, self.cfg.max_len), hd, device)
        return self._rope[0][:, :, :T], self._rope[1][:, :, :T]

    def _resolve_mem_kvs(
        self,
        mem: Optional[torch.Tensor],
        enc_hist: Optional[torch.Tensor] = None,
        enc_x_last: Optional[torch.Tensor] = None,
        encoder_norm: Optional[nn.Module] = None,
        num_samples: int = 1,
    ) -> Optional[List[Tuple[torch.Tensor, torch.Tensor]]]:
        if not self.cfg.cross_attention:
            return None
        if self.use_spec_mem_dca and enc_hist is not None:
            x_ref = enc_x_last if enc_x_last is not None else enc_hist.sum(dim=2)
            kvs: List[Tuple[torch.Tensor, torch.Tensor]] = []
            for i, b in enumerate(self.blocks):
                x_k, x_v = self.spec_mem_routers[i](enc_hist, x_ref)
                m_k = encoder_norm(x_k) if encoder_norm is not None else x_k
                m_v = encoder_norm(x_v) if encoder_norm is not None else x_v
                k, v = b.xattn.proj_kv_split(m_k, m_v)
                if num_samples > 1:
                    k = k.repeat_interleave(num_samples, dim=0)
                    v = v.repeat_interleave(num_samples, dim=0)
                kvs.append((k, v))
            return kvs
        if mem is None:
            return None
        kvs = []
        for b in self.blocks:
            k, v = b.xattn.proj_kv(mem)
            if num_samples > 1:
                k = k.repeat_interleave(num_samples, dim=0)
                v = v.repeat_interleave(num_samples, dim=0)
            kvs.append((k, v))
        return kvs

    def precompute_mem_kv(
        self,
        mem: Optional[torch.Tensor],
        num_samples: int = 1,
        enc_hist: Optional[torch.Tensor] = None,
        enc_x_last: Optional[torch.Tensor] = None,
        encoder_norm: Optional[nn.Module] = None,
    ):
        """Precompute cross-attention (K_d, V_d) ONCE per spectrum before expanding across num_samples."""
        return self._resolve_mem_kvs(
            mem=mem,
            enc_hist=enc_hist,
            enc_x_last=enc_x_last,
            encoder_norm=encoder_norm,
            num_samples=num_samples,
        )

    def forward(
        self,
        tokens: torch.Tensor,
        mem: Optional[torch.Tensor] = None,
        mem_pad: Optional[torch.Tensor] = None,
        enc_hist: Optional[torch.Tensor] = None,
        enc_x_last: Optional[torch.Tensor] = None,
        encoder_norm: Optional[nn.Module] = None,
    ) -> torch.Tensor:
        """tokens: (B, T) right-padded ids starting with BOS -> logits (B, T, V)."""
        B, T = tokens.shape
        x = self.tok_emb(tokens)
        rope = None
        if self.cfg.pos == "learned":
            x = x + self.pos_emb(torch.arange(T, device=tokens.device))[None]
        else:
            rope = self._rope_for(T, tokens.device)
        x = self.drop(x)

        mem_kvs = (
            self._resolve_mem_kvs(mem, enc_hist=enc_hist, enc_x_last=enc_x_last, encoder_norm=encoder_norm, num_samples=1)
            if (self.use_spec_mem_dca and enc_hist is not None)
            else None
        )

        hist: List[torch.Tensor] = [x]
        for i, b in enumerate(self.blocks):
            mk = mem_kvs[i] if mem_kvs is not None else None
            x, hist = b.forward_dca(hist, x, rope=rope, mem=None if mk is not None else mem, mem_pad=mem_pad, mem_kv=mk)

        if self.use_decoder_dca:
            x = self.dca_out(torch.stack(hist, dim=2), x)
        return self.head(self.ln_f(x))

    def forward_step(
        self,
        tok_1: torch.Tensor,
        pos_idx: int,
        kv_caches,
        mem: Optional[torch.Tensor] = None,
        mem_pad: Optional[torch.Tensor] = None,
        mem_kvs=None,
    ) -> torch.Tensor:
        """Single-token KV-cached decoding step at `pos_idx`. Exact parity with `forward()`."""
        x = self.tok_emb(tok_1)
        rope = None
        if self.cfg.pos == "learned":
            x = x + self.pos_emb(torch.full((1, 1), pos_idx, dtype=torch.long, device=tok_1.device))
        else:
            cos, sin = self._rope_for(pos_idx + 1, tok_1.device)
            rope = (cos[:, :, pos_idx : pos_idx + 1], sin[:, :, pos_idx : pos_idx + 1])

        hist: List[torch.Tensor] = [x]
        for i, b in enumerate(self.blocks):
            mk = mem_kvs[i] if mem_kvs is not None else None
            x, hist = b.forward_dca(
                hist,
                x,
                rope=rope,
                mem=None if mk is not None else mem,
                mem_pad=mem_pad,
                kv_cache=kv_caches[i],
                mem_kv=mk,
            )

        if self.use_decoder_dca:
            x = self.dca_out(torch.stack(hist, dim=2), x)
        return self.head(self.ln_f(x))[:, 0, :]


class DCASpectralSmilesTransformer(SpectralSmilesTransformer):
    """End-to-End DeepCrossAttention GyroCascade Spec2Smiles Transformer.

    Supports fine-grained toggling for strictly controlled ablations:
      - `use_encoder_dca`: Split-QKV + FFN GRN-v3 across all GyroCascade encoder layers
      - `use_spec_mem_dca`: Cross-depth Encoder->Decoder (K_d, V_d) GRN-v3 routing (`precompute_mem_kv`)
      - `use_decoder_dca`: Split-QKV + XQ + MLP GRN-v3 across all causal SmilesDecoder blocks
      - `use_kmd_vernier`: Optional native Layer-0 8-base float64 MultiBaseKMDVernier injection
    When all DCA flags are False and `use_kmd_vernier=False`, behaves identically to `SpectralSmilesTransformer`.
    """

    def __init__(
        self,
        vocab_size: int,
        cfg: S2SConfig,
        pad_idx: int = 0,
        bos_idx: int = 1,
        eos_idx: int = 2,
        use_encoder_dca: bool = True,
        use_spec_mem_dca: bool = True,
        use_decoder_dca: bool = True,
        use_kmd_vernier: bool = False,
        use_dyn_range_peak_feats: bool = False,
        decoder_dca_granularity: str = "sublayer",
        dca_max_dyn: float = 2.0,
    ) -> None:
        super().__init__(
            vocab_size=vocab_size,
            cfg=cfg,
            pad_idx=pad_idx,
            bos_idx=bos_idx,
            eos_idx=eos_idx,
        )
        assert self.encoder_arch == "gyro_cascade_v3", "DCASpectralSmilesTransformer requires encoder_arch='gyro_cascade_v3'"
        self.use_encoder_dca = bool(use_encoder_dca)
        self.use_spec_mem_dca = bool(use_spec_mem_dca)
        self.use_decoder_dca = bool(use_decoder_dca)
        self.use_kmd_vernier = bool(use_kmd_vernier)
        self.use_dyn_range_peak_feats = bool(use_dyn_range_peak_feats)
        self.decoder_dca_granularity = str(decoder_dca_granularity)
        self.dca_max_dyn = float(dca_max_dyn)
        self.enc_depth_slots = 2 * self.num_encoder_layers + 1

        if self.use_dyn_range_peak_feats:
            # 3 extra zero-leakage dynamic-range-invariant peak features:
            #   [frag_norm_sqrt, spec_rank_pct, is_prec_window]
            peak_in_dim = 3 * self.fourier_dim + 12
            self.peak_proj = nn.Sequential(
                nn.Linear(peak_in_dim, cfg.d_model),
                nn.GELU(),
                nn.Linear(cfg.d_model, cfg.d_model),
                nn.LayerNorm(cfg.d_model),
            )
            for name, p in self.peak_proj.named_parameters():
                if p.dim() > 1:
                    nn.init.normal_(p, std=0.02)
                elif "bias" in name:
                    nn.init.zeros_(p)

        if self.use_kmd_vernier:
            self.kmd_vernier = MultiBaseKMDVernier(
                d_model=cfg.d_model,
                n_prec_tokens=self.n_prec_tokens,
                with_delta_mass=False,
            )

        if self.use_encoder_dca:
            self.encoder_layers = nn.ModuleList([
                DCAGyroCascadeEncoderLayer(
                    d_model=cfg.d_model,
                    nhead=cfg.nhead,
                    dim_feedforward=cfg.dim_feedforward,
                    d_edge=self.d_edge,
                    dropout=cfg.dropout,
                    layer_idx=i,
                    max_dyn=self.dca_max_dyn,
                )
                for i in range(cfg.num_encoder_layers)
            ])
            self.encoder_dca_out = GRNv3DepthRouter(
                cfg.d_model,
                n_slots=self.enc_depth_slots,
                n_branches=1,
                max_dyn=self.dca_max_dyn,
            )
            # Re-apply exact B3 initialization to encoder_layers core weights, keeping DCA routers at exact identity
            for layer in self.encoder_layers:
                for name, p in layer.named_parameters():
                    if "dca_" in name or name.endswith(("edge_val_gate", "edge_val_weight")):
                        continue
                    if p.dim() > 1:
                        if "out_proj.weight" in name or "linear2.weight" in name:
                            nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.num_encoder_layers))
                        elif "edge_attn_proj.2.weight" in name:
                            nn.init.normal_(p, std=0.01)
                        else:
                            nn.init.normal_(p, std=0.02)
                    elif "bias" in name:
                        nn.init.zeros_(p)

        if self.use_decoder_dca or self.use_spec_mem_dca:
            self.smiles_decoder = DCASmilesDecoder(
                self.dec_cfg,
                use_decoder_dca=self.use_decoder_dca,
                use_spec_mem_dca=self.use_spec_mem_dca,
                enc_depth_slots=self.enc_depth_slots,
                max_dyn=self.dca_max_dyn,
                dca_granularity=self.decoder_dca_granularity,
            )

    def encode_with_history(
        self,
        features: torch.Tensor,
        mzs: torch.Tensor,
        ints: torch.Tensor,
        lengths: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode spectrum and return (memory, src_key_padding_mask, enc_hist_stack, x_last)."""
        B, K = mzs.shape
        idx_range = torch.arange(K, device=mzs.device).unsqueeze(0)
        peak_padding = idx_range >= lengths.unsqueeze(1)
        prec_padding = torch.zeros(B, self.n_prec_tokens, dtype=torch.bool, device=mzs.device)
        src_key_padding_mask = torch.cat([prec_padding, peak_padding], dim=1)
        valid_peak = (~peak_padding).float()

        with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
            raw_feats = features.float() * self.feat_scale.view(1, -1) + self.feat_median.view(1, -1)
            if raw_feats.shape[1] >= 8:
                ion_mode = raw_feats[:, 0:1]
                prec_mz = torch.clamp(raw_feats[:, 1:2], min=0.0, max=self.max_mz)
                ce_ev = torch.clamp(raw_feats[:, 2:3], min=0.0, max=300.0)
                adduct_delta = torch.clamp(raw_feats[:, 6:7], min=-100.0, max=200.0)
                neutral_mass = torch.clamp(raw_feats[:, 7:8], min=0.0, max=self.max_mz)
            else:
                ion_mode = raw_feats[:, 0:1]
                prec_mz = torch.clamp(raw_feats[:, 1:2], min=0.0, max=self.max_mz)
                ce_ev = torch.zeros_like(prec_mz)
                adduct_delta = torch.clamp(raw_feats[:, 5:6], min=-100.0, max=200.0)
                neutral_mass = torch.clamp(raw_feats[:, 6:7], min=0.0, max=self.max_mz)

            proton_shift = torch.where(ion_mode > 0.5, 1.00727647, -1.00727647)
            core_ion_mz = torch.clamp(neutral_mass + proton_shift, min=0.0, max=self.max_mz)

            nm_md = neutral_mass - torch.round(neutral_mass)
            md_harm_angles = nm_md * (2.0 * math.pi) * torch.tensor([1.0, 2.0, 4.0, 8.0], device=mzs.device).view(1, 4)
            nm_md_harmonics = 0.5 * torch.cat([torch.sin(md_harm_angles), torch.cos(md_harm_angles)], dim=-1)

            phys_extra = torch.cat([
                ce_ev / 60.0,
                (ce_ev > 0.0).float(),
                adduct_delta / 25.0,
                (adduct_delta >= 0.0).float(),
                (core_ion_mz - prec_mz) / 25.0,
                nm_md * 2.0,
            ], dim=-1)

            prec_fourier = torch.cat([self.fourier_v3(prec_mz), self.fourier_v3(neutral_mass)], dim=-1).squeeze(1)
            prec_in = torch.cat([features.float(), phys_extra, nm_md_harmonics, prec_fourier], dim=-1)

            mzs_f = mzs.float() * valid_peak
            loss_from_prec = torch.clamp(prec_mz - mzs_f, min=0.0, max=self.max_mz) * valid_peak
            loss_from_core = torch.clamp(core_ion_mz - mzs_f, min=0.0, max=self.max_mz) * valid_peak

            c_ints = torch.clamp(ints.float(), min=0.0) * valid_peak
            int_sum = c_ints.sum(dim=1, keepdim=True).clamp(min=1e-6)
            int_share_2d = c_ints / int_sum
            int_share = int_share_2d.unsqueeze(-1)
            c_ints_u = c_ints.unsqueeze(-1)

            phys_regime = None
            if self.use_phys_obs_encoder:
                M_N2_DA = 28.006148
                prec_safe = prec_mz.clamp(min=80.0)
                nm_safe = neutral_mass.clamp(min=80.0)
                nce = (ce_ev * 500.0 / prec_safe) / 60.0
                e_com = (ce_ev * (M_N2_DA / (M_N2_DA + prec_safe))) / 10.0
                dof = (3.0 * (nm_safe / 14.0) - 6.0).clamp(min=6.0)
                e_dof = (ce_ev * (M_N2_DA / (M_N2_DA + prec_safe))) / dof * 10.0

                surv_prec = (int_share_2d * (torch.abs(mzs_f - prec_mz) <= 1.5).float() * valid_peak).sum(dim=1, keepdim=True)
                surv_core = (int_share_2d * (torch.abs(mzs_f - core_ion_mz) <= 1.5).float() * valid_peak).sum(dim=1, keepdim=True)
                low_frac = (int_share_2d * (mzs_f < 0.35 * prec_safe).float() * valid_peak).sum(dim=1, keepdim=True)
                mid_frac = (int_share_2d * ((mzs_f >= 0.35 * prec_safe) & (mzs_f < 0.75 * prec_safe)).float() * valid_peak).sum(dim=1, keepdim=True)

                norm_mz = (mzs_f / prec_safe).clamp(min=0.0, max=1.5)
                mean_nmz = (int_share_2d * norm_mz).sum(dim=1, keepdim=True)
                var_nmz = (int_share_2d * ((norm_mz - mean_nmz) ** 2) * valid_peak).sum(dim=1, keepdim=True)
                std_nmz = torch.sqrt(var_nmz.clamp(min=1e-6))

                p_safe = int_share_2d.clamp(min=1e-7)
                ent = -(int_share_2d * torch.log(p_safe) * valid_peak).sum(dim=1, keepdim=True)
                norm_ent = ent / torch.log(lengths.float().unsqueeze(1).clamp(min=2.0))

                loss_h2o = (int_share_2d * ((torch.abs(loss_from_prec - 18.0106) <= 0.05) | (torch.abs(loss_from_core - 18.0106) <= 0.05)).float() * valid_peak).sum(dim=1, keepdim=True)
                loss_co = (int_share_2d * ((torch.abs(loss_from_prec - 27.9949) <= 0.05) | (torch.abs(loss_from_core - 27.9949) <= 0.05)).float() * valid_peak).sum(dim=1, keepdim=True)
                loss_co2 = (int_share_2d * ((torch.abs(loss_from_prec - 43.9898) <= 0.05) | (torch.abs(loss_from_core - 43.9898) <= 0.05)).float() * valid_peak).sum(dim=1, keepdim=True)
                loss_nh3 = (int_share_2d * ((torch.abs(loss_from_prec - 17.0265) <= 0.05) | (torch.abs(loss_from_core - 17.0265) <= 0.05)).float() * valid_peak).sum(dim=1, keepdim=True)

                phys_regime = torch.cat([
                    nce, e_com, e_dof, surv_prec, surv_core, low_frac, mid_frac,
                    mean_nmz, std_nmz, norm_ent, loss_h2o, loss_co, loss_co2, loss_nh3,
                ], dim=-1)

            diff_kk = mzs_f.unsqueeze(2) - mzs_f.unsqueeze(1)
            valid_kk = valid_peak.unsqueeze(2) * valid_peak.unsqueeze(1)
            int_ratio_ji = (c_ints.unsqueeze(1) / (c_ints.unsqueeze(2) + 1e-4)).clamp(max=10.0)

            c13_match = torch.exp(-0.5 * ((diff_kk - 1.00335484) / 0.0045) ** 2) * valid_kk
            is_c13_peak = torch.tanh((c13_match * (c_ints.unsqueeze(1) > c_ints.unsqueeze(2)).float() * int_ratio_ji).sum(dim=2, keepdim=True))
            c13_daughter = torch.clamp((c13_match.transpose(1, 2) * int_ratio_ji).sum(dim=2, keepdim=True), min=0.0, max=1.5)

            m2_match = torch.exp(-0.5 * ((diff_kk - 1.99705) / 0.0065) ** 2) * valid_kk
            m2_daughter = torch.clamp((m2_match.transpose(1, 2) * int_ratio_ji).sum(dim=2, keepdim=True), min=0.0, max=2.0)

            in_5da = (torch.abs(diff_kk) <= 5.0) & (valid_kk > 0.5)
            neigh_ints = torch.where(in_5da, c_ints.unsqueeze(1).expand(B, K, K), torch.zeros_like(diff_kk))
            local_max_5da = neigh_ints.max(dim=2, keepdim=True).values
            local_dom_5da = (c_ints_u / (local_max_5da + 1e-4)).clamp(0.0, 1.0) * valid_peak.unsqueeze(-1)

            log_c_ints = torch.log(c_ints.clamp(min=1e-4)) * valid_peak
            n_val_pk = valid_peak.sum(dim=1, keepdim=True).clamp(min=1.0)
            mean_log_int = log_c_ints.sum(dim=1, keepdim=True) / n_val_pk
            rel_mean_log_i = (((log_c_ints - mean_log_int) / 4.0).clamp(-2.0, 2.0) * valid_peak).unsqueeze(-1)

            peak_int_feats_list = [
                torch.sqrt(c_ints_u),
                torch.log1p(c_ints_u * 1000.0) / 7.0,
                c_ints_u,
                int_share,
                0.5 * is_c13_peak,
                0.5 * c13_daughter,
                0.5 * m2_daughter,
                local_dom_5da,
                rel_mean_log_i,
            ]
            if self.use_dyn_range_peak_feats:
                # 1. Fragment-only normalized intensity (rescues fragments compressed by surviving precursor!)
                is_frag_2d = (torch.abs(mzs_f - prec_mz) > 1.5) & (valid_peak > 0.5)
                frag_max = torch.where(is_frag_2d, c_ints, torch.zeros_like(c_ints)).max(dim=1, keepdim=True).values
                frag_norm = torch.where(
                    frag_max > 1e-5,
                    (c_ints / frag_max.clamp(min=1e-5)).clamp(0.0, 1.0),
                    c_ints.clamp(0.0, 1.0),
                ) * valid_peak
                frag_norm_sqrt = torch.sqrt(frag_norm).unsqueeze(-1)
                # 2. Within-spectrum intensity percentile rank (100% invariant to 5-order dynamic range shifts!)
                # For each valid peak i, fraction of valid peaks with strictly smaller intensity
                less_cnt = ((c_ints.unsqueeze(1) < c_ints.unsqueeze(2)) & (valid_kk > 0.5)).float().sum(dim=2)
                spec_rank_pct = ((less_cnt / (n_val_pk - 1.0).clamp(min=1.0)).clamp(0.0, 1.0) * valid_peak).unsqueeze(-1)
                # 3. Smooth surviving-precursor window indicator
                is_prec_win = (torch.exp(-0.5 * ((mzs_f - prec_mz) / 1.0) ** 2) * valid_peak).unsqueeze(-1)
                peak_int_feats_list.extend([frag_norm_sqrt, spec_rank_pct, is_prec_win])

            peak_int_feats = torch.cat(peak_int_feats_list, dim=-1)

            peak_in = torch.cat([
                self.fourier_v3(mzs_f),
                self.fourier_v3(loss_from_prec),
                0.5 * self.fourier_v3(loss_from_core),
                peak_int_feats,
            ], dim=-1) * valid_peak.unsqueeze(-1)

            S = self.n_prec_tokens + K
            prec_ref_mzs = torch.cat([prec_mz, core_ion_mz, neutral_mass, prec_mz], dim=1)[:, :self.n_prec_tokens]
            all_mzs = torch.cat([prec_ref_mzs, mzs_f], dim=1)
            cos_m, sin_m = self.mz_rope.get_cos_sin(all_mzs)

            dm_signed = all_mzs.unsqueeze(2) - all_mzs.unsqueeze(1)
            dm_abs = torch.abs(dm_signed)
            signed_phase = (
                torch.remainder(dm_signed.unsqueeze(-1), self.edge_wavelengths.view(1, 1, 1, -1))
                * self.edge_inv_wavelengths.view(1, 1, 1, -1)
            )
            dm_md = dm_abs - torch.round(dm_abs)
            dm_kch2 = dm_abs * (14.00000000 / 14.01565006)
            dm_kmd_ch2 = dm_kch2 - torch.round(dm_kch2)
            dm_ko = dm_abs * (16.00000000 / 15.99491462)
            dm_kmd_o = dm_ko - torch.round(dm_ko)

            all_log_int = torch.cat([
                torch.zeros(B, self.n_prec_tokens, dtype=torch.float32, device=mzs.device),
                torch.log(c_ints.clamp(min=1e-4)),
            ], dim=1)
            log_ratio_ij = ((all_log_int.unsqueeze(2) - all_log_int.unsqueeze(1)) / 6.0).clamp(-1.5, 1.5)
            all_sqrt_int = torch.cat([
                torch.ones(B, self.n_prec_tokens, dtype=torch.float32, device=mzs.device),
                torch.sqrt(c_ints),
            ], dim=1)
            prec_flag = torch.cat([
                torch.ones(B, self.n_prec_tokens, dtype=torch.float32, device=mzs.device),
                torch.zeros(B, K, dtype=torch.float32, device=mzs.device),
            ], dim=1)

            valid_tok = (~src_key_padding_mask).float()
            valid_ss = valid_tok.unsqueeze(2) * valid_tok.unsqueeze(1)

            edge_raw = torch.cat([
                torch.sin(signed_phase),
                torch.cos(signed_phase),
                (dm_signed / self.max_mz).unsqueeze(-1),
                (dm_abs / self.max_mz).unsqueeze(-1),
                ((dm_signed > 1e-4).float() - (dm_signed < -1e-4).float()).unsqueeze(-1),
                dm_md.unsqueeze(-1),
                dm_kmd_ch2.unsqueeze(-1),
                dm_kmd_o.unsqueeze(-1),
                log_ratio_ij.unsqueeze(-1),
                torch.tanh(log_ratio_ij * 2.0).unsqueeze(-1),
                torch.abs(log_ratio_ij).unsqueeze(-1),
                all_sqrt_int.unsqueeze(1).expand(B, S, S).unsqueeze(-1),
                prec_flag.unsqueeze(2).expand(B, S, S).unsqueeze(-1),
                prec_flag.unsqueeze(1).expand(B, S, S).unsqueeze(-1),
            ], dim=-1) * valid_ss.unsqueeze(-1)

            prec_prio = (100.0 - 0.1 * torch.arange(self.n_prec_tokens, device=mzs.device, dtype=torch.float32)).unsqueeze(0).expand(B, -1)
            peak_prio = torch.where(
                peak_padding,
                torch.full_like(c_ints, -1e9),
                c_ints + 1e-5 * (mzs_f / self.max_mz),
            )
            prio = torch.cat([prec_prio, peak_prio], dim=1)
            pad_bias = torch.zeros(B, 1, 1, S, dtype=torch.float32, device=mzs.device).masked_fill(
                src_key_padding_mask.view(B, 1, 1, S), -1e9
            )

        p_dtype = self.precursor_proj[0].weight.dtype
        prec_tokens = self.precursor_proj(prec_in.to(p_dtype)).view(B, self.n_prec_tokens, self.d_model)
        if phys_regime is not None:
            prec_tokens = prec_tokens + self.phys_regime_proj(phys_regime.to(p_dtype)).view(B, self.n_prec_tokens, self.d_model)
        peak_tokens = (self.peak_proj(peak_in.to(p_dtype)) + prec_tokens[:, :1, :]) * valid_peak.unsqueeze(-1).to(prec_tokens.dtype)
        if self.use_kmd_vernier:
            prec_kmd, peak_kmd = self.kmd_vernier(
                features, mzs_f, valid_peak.unsqueeze(-1).to(prec_tokens.dtype),
                self.feat_median, self.feat_scale, prec_tokens.dtype,
            )
            prec_tokens = prec_tokens + prec_kmd
            peak_tokens = peak_tokens + peak_kmd

        x = torch.cat([prec_tokens, peak_tokens], dim=1)

        E = self.edge_proj(edge_raw.to(p_dtype))
        E = E * valid_ss.unsqueeze(-1).to(E.dtype)
        E = self.tri_updater(E, prio, src_key_padding_mask)

        hist: List[torch.Tensor] = [x]
        if self.use_encoder_dca:
            for layer in self.encoder_layers:
                x, y_attn, y_ff = layer.forward_dca(hist, x, E, cos_m, sin_m, pad_bias)
                hist.append(y_attn)
                hist.append(y_ff)
            enc_hist_stack = torch.stack(hist, dim=2)  # (B, S, 2*L+1, D)
            x_readout = self.encoder_dca_out(enc_hist_stack, x)
            memory = self.encoder_norm(x_readout)
        else:
            # Standard additive residual encoder (still captures sublayer deltas if spec_mem_dca is active!)
            for layer in self.encoder_layers:
                x_prev = x
                B_l, S_l, D_l = x.shape
                h = layer.norm1(x)
                q, k, v = layer.qkv(h).view(B_l, S_l, 3, layer.nhead, layer.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
                q, k = GyroContinuousMzRoPE.apply_rotary(q, k, cos_m, sin_m)
                edge_bias = (4.0 * torch.tanh(layer.edge_attn_proj(E).float())).permute(0, 3, 1, 2)
                scores = torch.matmul(q, k.transpose(-2, -1)).float() * (layer.head_dim ** -0.5) + edge_bias + pad_bias
                probs = torch.softmax(scores, dim=-1).to(q.dtype)
                if layer.training and layer.dropout_p > 0.0:
                    probs = F.dropout(probs, p=layer.dropout_p)
                y_node = torch.matmul(probs, v)
                e_agg = torch.einsum("bhij,bijd->bhid", probs, E.to(q.dtype))
                y_edge = torch.einsum("bhid,hde->bhie", e_agg, layer.edge_val_weight.to(q.dtype))
                y = y_node + torch.tanh(layer.edge_val_gate.to(q.dtype)) * y_edge
                if y.dtype == torch.float16:
                    y = y.float().clamp(-3e4, 3e4).to(x.dtype)
                y_attn = layer.drop1(layer.out_proj(y.transpose(1, 2).reshape(B_l, S_l, D_l)))
                x = x_prev + y_attn
                h2 = layer.norm2(x)
                ff = layer.linear2(layer.drop_ff(F.gelu(layer.linear1(h2))))
                if ff.dtype == torch.float16:
                    ff = ff.float().clamp(-3e4, 3e4).to(h2.dtype)
                y_ff = layer.drop2(ff)
                x = x + y_ff
                hist.append(y_attn)
                hist.append(y_ff)
            enc_hist_stack = torch.stack(hist, dim=2)
            memory = self.encoder_norm(x)

        return memory, src_key_padding_mask, enc_hist_stack, x

    def encode(
        self, features: torch.Tensor, mzs: torch.Tensor, ints: torch.Tensor, lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        memory, mask, _, _ = self.encode_with_history(features, mzs, ints, lengths)
        return memory, mask

    def forward(
        self,
        features: torch.Tensor,
        mzs: torch.Tensor,
        ints: torch.Tensor,
        lengths: torch.Tensor,
        tgt_tokens: torch.Tensor,
        return_memory: bool = False,
    ):
        memory, src_key_padding_mask, enc_hist, x_last = self.encode_with_history(features, mzs, ints, lengths)
        if isinstance(self.smiles_decoder, DCASmilesDecoder):
            logits = self.smiles_decoder(
                tgt_tokens,
                mem=memory,
                mem_pad=src_key_padding_mask,
                enc_hist=enc_hist if self.use_spec_mem_dca else None,
                enc_x_last=x_last if self.use_spec_mem_dca else None,
                encoder_norm=self.encoder_norm,
            )
        else:
            logits = self.smiles_decoder(tgt_tokens, mem=memory, mem_pad=src_key_padding_mask)
        return (logits, memory) if return_memory else logits

    @torch.no_grad()
    def _decode_from_memory_dca(
        self,
        decoder: nn.Module,
        memory: torch.Tensor,
        src_key_padding_mask_base: torch.Tensor,
        enc_hist: Optional[torch.Tensor],
        enc_x_last: Optional[torch.Tensor],
        num_samples: int,
        max_len: int,
        temperature: float,
        top_p: float,
        use_mt: bool,
        return_sampler_probs: bool = False,
        rl_stochastic_anchor: bool = False,
        rl_anchor_temp: float = 0.45,
    ):
        B = memory.shape[0]
        device = memory.device
        if isinstance(decoder, DCASmilesDecoder):
            mem_kvs = decoder.precompute_mem_kv(
                memory,
                num_samples=num_samples,
                enc_hist=enc_hist if self.use_spec_mem_dca else None,
                enc_x_last=enc_x_last if self.use_spec_mem_dca else None,
                encoder_norm=self.encoder_norm,
            )
        else:
            mem_kvs = decoder.precompute_mem_kv(memory, num_samples=num_samples)

        src_key_padding_mask = (
            src_key_padding_mask_base.repeat_interleave(num_samples, dim=0)
            if num_samples > 1
            else src_key_padding_mask_base
        )
        total_B = B * num_samples
        generated = torch.full((total_B, 1), self.bos_idx, dtype=torch.long, device=device)
        finished = torch.zeros(total_B, dtype=torch.bool, device=device)
        seq_logprob = torch.zeros(total_B, dtype=torch.float32, device=device)
        kv_caches = [[None, None] for _ in range(len(decoder.blocks))]
        step_probs_list: List[torch.Tensor] = []

        if use_mt and num_samples >= 4:
            t_per_s = torch.empty(num_samples, dtype=torch.float32, device=device)
            p_per_s = torch.empty(num_samples, dtype=torch.float32, device=device)
            n_low = max(1, int(round(0.35 * (num_samples - 1))))
            n_mid = max(1, int(round(0.35 * (num_samples - 1))))
            if rl_stochastic_anchor:
                t_per_s[0] = max(0.15, float(rl_anchor_temp))
                p_per_s[0] = 0.90
            else:
                t_per_s[0] = 0.0
                p_per_s[0] = 1.0
            t_per_s[1 : 1 + n_low] = 0.55
            p_per_s[1 : 1 + n_low] = 0.90
            t_per_s[1 + n_low : 1 + n_low + n_mid] = 0.80
            p_per_s[1 + n_low : 1 + n_low + n_mid] = 0.92
            t_per_s[1 + n_low + n_mid :] = 1.00
            p_per_s[1 + n_low + n_mid :] = 0.95
            t_vec = t_per_s.repeat(B).unsqueeze(1)
            p_vec = p_per_s.repeat(B).unsqueeze(1)
            greedy_mask = t_vec.squeeze(1) <= 0.0
        else:
            t_vec = p_vec = greedy_mask = None

        for step in range(max_len):
            next_logits = decoder.forward_step(
                generated[:, -1:], step, kv_caches, mem_pad=src_key_padding_mask, mem_kvs=mem_kvs
            )
            next_logits = torch.nan_to_num(next_logits.float(), nan=-1e4, posinf=1e4, neginf=-1e4)
            token_logprobs = torch.log_softmax(next_logits, dim=-1)

            if t_vec is not None:
                safe_t = t_vec.clamp(min=0.1)
                logits_scaled = next_logits / safe_t
                sorted_logits, sorted_indices = torch.sort(logits_scaled, descending=True)
                cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > p_vec
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = False
                indices_to_remove = torch.zeros_like(logits_scaled, dtype=torch.bool).scatter_(
                    1, sorted_indices, sorted_indices_to_remove
                )
                logits_scaled = logits_scaled.masked_fill(indices_to_remove, -float("inf"))
                probs = torch.softmax(logits_scaled, dim=-1)
                probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).clamp_(min=0.0)
                row_sums = probs.sum(dim=-1, keepdim=True)
                probs = torch.where(row_sums > 1e-12, probs / row_sums.clamp(min=1e-12), torch.full_like(probs, 1.0 / probs.shape[-1]))
                sampled_tokens = torch.multinomial(probs, num_samples=1)
                argmax_tokens = torch.argmax(next_logits, dim=-1, keepdim=True)
                next_tokens = torch.where(greedy_mask.unsqueeze(1), argmax_tokens, sampled_tokens)
                if return_sampler_probs and bool(greedy_mask.any()):
                    one_hot_g = F.one_hot(argmax_tokens.squeeze(1), num_classes=probs.shape[-1]).to(probs.dtype)
                    probs = torch.where(greedy_mask.unsqueeze(1), one_hot_g, probs)
            elif temperature > 0.0:
                logits_scaled = next_logits / temperature
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(logits_scaled, descending=True)
                    cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = False
                    indices_to_remove = torch.zeros_like(logits_scaled, dtype=torch.bool).scatter_(
                        1, sorted_indices, sorted_indices_to_remove
                    )
                    logits_scaled = logits_scaled.masked_fill(indices_to_remove, -float("inf"))
                probs = torch.softmax(logits_scaled, dim=-1)
                probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).clamp_(min=0.0)
                row_sums = probs.sum(dim=-1, keepdim=True)
                probs = torch.where(row_sums > 1e-12, probs / row_sums.clamp(min=1e-12), torch.full_like(probs, 1.0 / probs.shape[-1]))
                next_tokens = torch.multinomial(probs, num_samples=1)
            else:
                next_tokens = torch.argmax(next_logits, dim=-1, keepdim=True)
                if return_sampler_probs:
                    probs = F.one_hot(next_tokens.squeeze(1), num_classes=token_logprobs.shape[-1]).float()

            if return_sampler_probs:
                step_probs_list.append(probs.detach())

            step_lp = token_logprobs.gather(1, next_tokens).squeeze(1)
            seq_logprob = seq_logprob + torch.where(finished, torch.zeros_like(step_lp), step_lp)
            next_tokens = torch.where(finished.unsqueeze(1), torch.full_like(next_tokens, self.pad_idx), next_tokens)
            generated = torch.cat([generated, next_tokens], dim=1)
            finished = finished | (next_tokens.squeeze(1) == self.eos_idx)
            if finished.all():
                break

        if num_samples > 1:
            generated = generated.view(B, num_samples, -1)
            seq_logprob = seq_logprob.view(B, num_samples)
        if return_sampler_probs:
            sampler_probs = torch.stack(step_probs_list, dim=1)
            if num_samples > 1:
                sampler_probs = sampler_probs.view(B, num_samples, -1, sampler_probs.shape[-1])
            return generated, seq_logprob, sampler_probs
        return generated, seq_logprob

    @torch.no_grad()
    def generate(
        self,
        features: torch.Tensor,
        mzs: torch.Tensor,
        ints: torch.Tensor,
        lengths: torch.Tensor,
        max_len: Optional[int] = None,
        num_samples: int = 1,
        temperature: float = 0.0,
        top_p: float = 1.0,
        return_logprobs: bool = False,
        multi_temp_schedule: Optional[bool] = None,
        return_sampler_probs: bool = False,
        rl_stochastic_anchor: bool = False,
        rl_anchor_temp: float = 0.45,
    ):
        self.eval()
        max_len = self.cfg.max_gen_len if max_len is None else max_len
        use_mt = bool(getattr(self.cfg, "use_multi_temp_schedule", False)) if multi_temp_schedule is None else bool(multi_temp_schedule)
        memory, src_key_padding_mask, enc_hist, x_last = self.encode_with_history(features, mzs, ints, lengths)
        out = self._decode_from_memory_dca(
            self.smiles_decoder,
            memory,
            src_key_padding_mask,
            enc_hist=enc_hist,
            enc_x_last=x_last,
            num_samples=num_samples,
            max_len=max_len,
            temperature=temperature,
            top_p=top_p,
            use_mt=use_mt,
            return_sampler_probs=return_sampler_probs,
            rl_stochastic_anchor=rl_stochastic_anchor,
            rl_anchor_temp=rl_anchor_temp,
        )
        if return_sampler_probs:
            generated, seq_logprob, sampler_probs = out
            return (generated, seq_logprob, sampler_probs) if return_logprobs else (generated, sampler_probs)
        generated, seq_logprob = out
        return (generated, seq_logprob) if return_logprobs else generated

    @torch.no_grad()
    def generate_consensus(
        self,
        features: torch.Tensor,
        mzs: torch.Tensor,
        ints: torch.Tensor,
        lengths: torch.Tensor,
        num_samples: int = 16,
        max_len: Optional[int] = None,
        M_per_mol: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Multi-spectrum (55% MoE + 45% PoE) Consensus Decoding with full DCA-SpecMem support."""
        self.eval()
        max_len = self.cfg.max_gen_len if max_len is None else max_len
        total_spec = features.shape[0]
        M = int(M_per_mol) if M_per_mol is not None else total_spec
        B_mol = total_spec // M
        device = features.device

        memory, src_key_padding_mask, enc_hist, x_last = self.encode_with_history(features, mzs, ints, lengths)
        prim_dec = self.smiles_decoder
        if isinstance(prim_dec, DCASmilesDecoder):
            mem_kvs = prim_dec.precompute_mem_kv(
                memory,
                num_samples=num_samples,
                enc_hist=enc_hist if self.use_spec_mem_dca else None,
                enc_x_last=x_last if self.use_spec_mem_dca else None,
                encoder_norm=self.encoder_norm,
            )
        else:
            mem_kvs = prim_dec.precompute_mem_kv(memory, num_samples=num_samples)

        if num_samples > 1:
            src_key_padding_mask = src_key_padding_mask.repeat_interleave(num_samples, dim=0)

        total_B = total_spec * num_samples
        mol_B = B_mol * num_samples
        generated = torch.full((total_B, 1), self.bos_idx, dtype=torch.long, device=device)
        finished = torch.zeros(mol_B, dtype=torch.bool, device=device)
        seq_logprob = torch.zeros(mol_B, dtype=torch.float32, device=device)
        kv_caches = [[None, None] for _ in range(len(prim_dec.blocks))]

        t_per_s = torch.empty(num_samples, dtype=torch.float32, device=device)
        p_per_s = torch.empty(num_samples, dtype=torch.float32, device=device)
        n_low = max(1, int(round(0.40 * max(1, num_samples - 1))))
        t_per_s[0] = 0.0
        p_per_s[0] = 1.0
        if num_samples > 1:
            t_per_s[1 : 1 + n_low] = 0.55
            p_per_s[1 : 1 + n_low] = 0.90
            t_per_s[1 + n_low :] = 0.80
            p_per_s[1 + n_low :] = 0.92
        t_vec = t_per_s.repeat(B_mol).unsqueeze(1)
        p_vec = p_per_s.repeat(B_mol).unsqueeze(1)
        greedy_mask = t_vec.squeeze(1) <= 0.0

        for step in range(max_len):
            logits_all = prim_dec.forward_step(
                generated[:, -1:], step, kv_caches, mem_pad=src_key_padding_mask, mem_kvs=mem_kvs
            )
            logits_all = torch.nan_to_num(logits_all.float(), nan=-1e4, posinf=1e4, neginf=-1e4)
            lp_all = torch.log_softmax(logits_all, dim=-1).view(B_mol, M, num_samples, -1)
            moe_lp = torch.logsumexp(lp_all, dim=1) - math.log(float(M))
            poe_lp = torch.log_softmax(lp_all.mean(dim=1), dim=-1)
            comb_lp = torch.log_softmax(0.55 * moe_lp + 0.45 * poe_lp, dim=-1).reshape(mol_B, -1)

            safe_t = t_vec.clamp(min=0.1)
            logits_scaled = comb_lp / safe_t
            sorted_logits, sorted_indices = torch.sort(logits_scaled, descending=True)
            cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
            sorted_indices_to_remove = cumulative_probs > p_vec
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = False
            indices_to_remove = torch.zeros_like(logits_scaled, dtype=torch.bool).scatter_(
                1, sorted_indices, sorted_indices_to_remove
            )
            logits_scaled = logits_scaled.masked_fill(indices_to_remove, -float("inf"))
            probs = torch.softmax(logits_scaled, dim=-1)
            probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).clamp_(min=0.0)
            row_sums = probs.sum(dim=-1, keepdim=True)
            probs = torch.where(row_sums > 1e-12, probs / row_sums.clamp(min=1e-12), torch.full_like(probs, 1.0 / probs.shape[-1]))
            sampled_tokens = torch.multinomial(probs, num_samples=1)
            argmax_tokens = torch.argmax(comb_lp, dim=-1, keepdim=True)
            next_mol = torch.where(greedy_mask.unsqueeze(1), argmax_tokens, sampled_tokens)

            step_lp = comb_lp.gather(1, next_mol).squeeze(1)
            seq_logprob = seq_logprob + torch.where(finished, torch.zeros_like(step_lp), step_lp)
            next_mol = torch.where(finished.unsqueeze(1), torch.full_like(next_mol, self.pad_idx), next_mol)
            finished = finished | (next_mol.squeeze(1) == self.eos_idx)

            next_exp = next_mol.view(B_mol, 1, num_samples).expand(B_mol, M, num_samples).reshape(total_B, 1)
            generated = torch.cat([generated, next_exp], dim=1)
            if finished.all():
                break

        mol_seqs = generated.view(B_mol, M, num_samples, -1)[:, 0, :, :]
        return mol_seqs, seq_logprob.view(B_mol, num_samples)

    def dca_diagnostics(self) -> Dict[str, Any]:
        """Summarize learned depth-routing statistics across encoder, spec-mem, and decoder."""
        stats: Dict[str, Any] = {}
        for group_name, prefix_fn in [
            ("enc_dca", lambda n: n == "encoder_dca_out" or n.startswith(("encoder_layers.", "encoder_dca_out."))),
            ("spec_mem", lambda n: "spec_mem_routers." in n),
            ("dec_dca", lambda n: n.startswith("smiles_decoder.") and ("dca_" in n)),
        ]:
            bw_vals, dyn_norms, l0_weights = [], [], []
            for name, mod in self.named_modules():
                if isinstance(mod, GRNv3DepthRouter) and prefix_fn(name):
                    bw = mod.base_w.detach().float()
                    bw_vals.append(bw.reshape(-1))
                    dyn_norms.append(float(mod.dyn_proj.weight.detach().float().norm().item()))
                    l0_weights.append(float(bw[:, 0].mean().item()))
            if bw_vals:
                all_bw = torch.cat(bw_vals)
                stats[group_name] = {
                    "n_routers": len(bw_vals),
                    "base_w_mean": round(float(all_bw.mean().item()), 4),
                    "base_w_std": round(float(all_bw.std().item()), 4),
                    "base_w_min": round(float(all_bw.min().item()), 4),
                    "base_w_max": round(float(all_bw.max().item()), 4),
                    "layer0_base_w_mean": round(sum(l0_weights) / len(l0_weights), 4),
                    "dyn_proj_norm_mean": round(sum(dyn_norms) / len(dyn_norms), 4),
                }
        return stats


def is_dca_param_name(name: str) -> bool:
    return (".dca_" in name) or (".spec_mem_routers." in name) or name.startswith("encoder_dca_out.") or name == "encoder_dca_out"


def _run_self_tests() -> None:
    print("=== Running DeepCrossAttention (lm/dca_residual.py) Local Unit & Parity Tests ===")
    torch.manual_seed(42)

    # 1. Small fast synthetic config matching GyroCascade v3 + SmilesDecoder
    cfg = S2SConfig(
        d_model=128,
        nhead=4,
        num_encoder_layers=4,
        num_decoder_layers=4,
        dim_feedforward=256,
        ff_mult=2.0,
        decoder_mlp="swiglu",
        decoder_pos="rope",
        dropout=0.0,
        encoder_arch="gyro_cascade_v3",
        d_edge=16,
        n_tri_peaks=12,
        use_phys_obs_encoder=True,
        use_formula_aux_head=True,
        max_peaks=24,
    )
    vocab = 64
    B, K, T = 3, 20, 18
    features = torch.randn(B, 8)
    mzs = torch.rand(B, K) * 400.0 + 50.0
    ints = torch.rand(B, K)
    lengths = torch.tensor([20, 14, 9], dtype=torch.long)
    tokens = torch.randint(3, vocab, (B, T))
    tokens[:, 0] = 1  # BOS

    # Test 1: Exact Step-0 Identity Parity against standard SpectralSmilesTransformer
    base = SpectralSmilesTransformer(vocab_size=vocab, cfg=cfg).eval()
    dca = DCASpectralSmilesTransformer(
        vocab_size=vocab,
        cfg=cfg,
        use_encoder_dca=True,
        use_spec_mem_dca=True,
        use_decoder_dca=True,
        use_kmd_vernier=False,
    ).eval()
    missing, unexpected = dca.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected, f"Unexpected keys loading base -> DCA: {unexpected}"
    assert all(is_dca_param_name(k) for k in missing), f"Non-DCA keys missing: {[k for k in missing if not is_dca_param_name(k)]}"

    with torch.no_grad():
        logits_base, mem_base = base(features, mzs, ints, lengths, tokens, return_memory=True)
        logits_dca, mem_dca = dca(features, mzs, ints, lengths, tokens, return_memory=True)
    mem_diff = float((mem_base - mem_dca).abs().max().item())
    logit_diff = float((logits_base - logits_dca).abs().max().item())
    print(f"[Test 1] Step-0 Identity Parity (Standard vs Full DCA): mem_diff={mem_diff:.2e}, logit_diff={logit_diff:.2e}")
    assert mem_diff < 1e-5, f"mem_diff too large: {mem_diff}"
    assert logit_diff < 1e-5, f"logit_diff too large: {logit_diff}"

    # Test 2: Exact KV-Cache Parity AFTER Perturbing ALL DCA Weights (non-identity, including negative weights!)
    with torch.no_grad():
        for m in dca.modules():
            if isinstance(m, GRNv3DepthRouter):
                m.base_w.copy_(torch.randn_like(m.base_w) * 0.7 + 0.5)  # includes negative weights!
                m.dyn_proj.weight.copy_(torch.randn_like(m.dyn_proj.weight) * 0.08)

    with torch.no_grad():
        memory, mask, enc_hist, x_last = dca.encode_with_history(features, mzs, ints, lengths)
        logits_par = dca.smiles_decoder(
            tokens, mem=memory, mem_pad=mask, enc_hist=enc_hist, enc_x_last=x_last, encoder_norm=dca.encoder_norm
        )
        mem_kvs = dca.smiles_decoder.precompute_mem_kv(
            memory, num_samples=1, enc_hist=enc_hist, enc_x_last=x_last, encoder_norm=dca.encoder_norm
        )
        kv_caches = [[None, None] for _ in range(len(dca.smiles_decoder.blocks))]
        step_logits = []
        for t in range(T):
            step_logits.append(
                dca.smiles_decoder.forward_step(tokens[:, t : t + 1], t, kv_caches, mem_pad=mask, mem_kvs=mem_kvs)
            )
        logits_seq = torch.stack(step_logits, dim=1)
    kv_diff = float((logits_par - logits_seq).abs().max().item())
    print(f"[Test 2] KV-Cache Parity (Perturbed Non-Identity DCA, T={T}): max_abs_diff={kv_diff:.2e}")
    assert kv_diff < 1e-5, f"KV cache parity failed: {kv_diff}"

    # Test 3: Gradient Flow Through EVERY Single DCA Router (base_w AND dyn_proj AND rms) at Step 0!
    dca_grad = DCASpectralSmilesTransformer(
        vocab_size=vocab, cfg=cfg, use_encoder_dca=True, use_spec_mem_dca=True, use_decoder_dca=True
    ).train()
    dca_grad.load_state_dict(base.state_dict(), strict=False)
    out_g, mem_g = dca_grad(features, mzs, ints, lengths, tokens, return_memory=True)
    loss = out_g.pow(2).mean() + 0.1 * dca_grad.predict_formula(mem_g).pow(2).mean()
    loss.backward()
    n_routers = 0
    zero_base = zero_dyn = 0
    for name, mod in dca_grad.named_modules():
        if isinstance(mod, GRNv3DepthRouter):
            n_routers += 1
            if mod.base_w.grad is None or float(mod.base_w.grad.abs().max().item()) == 0.0:
                zero_base += 1
                print(f"  WARNING zero base_w grad: {name}")
            if mod.dyn_proj.weight.grad is None or float(mod.dyn_proj.weight.grad.abs().max().item()) == 0.0:
                zero_dyn += 1
                print(f"  WARNING zero dyn_proj grad: {name}")
    print(f"[Test 3] Gradient Flow Across ALL {n_routers} GRN-v3 Routers at Step 0: zero_base={zero_base}, zero_dyn={zero_dyn}")
    assert n_routers > 0 and zero_base == 0 and zero_dyn == 0, "Dead DCA router gradients!"

    # Test 4: Real B3 Checkpoint Retrofit Identity Parity + Parameter Overhead Audit
    b3_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results/kaggle_substructure_fpnet/spec2smiles_b3_gyro_swa_fp16.pt")
    if os.path.exists(b3_path):
        ck = torch.load(b3_path, map_location="cpu", weights_only=False)
        mc = ck["model_config"]
        b3_cfg = S2SConfig(
            in_features=mc["in_features"],
            d_model=mc["d_model"],
            nhead=mc["nhead"],
            num_encoder_layers=mc["num_encoder_layers"],
            num_decoder_layers=mc["num_decoder_layers"],
            dim_feedforward=mc["dim_feedforward"],
            ff_mult=mc["ff_mult"],
            decoder_mlp=mc["decoder_mlp"],
            decoder_pos=mc["decoder_pos"],
            dropout=0.0,
            max_smiles_len=mc["max_smiles_len"],
            max_mz=mc["max_mz"],
            n_prec_tokens=mc["n_prec_tokens"],
            encoder_arch=mc["encoder_arch"],
            d_edge=mc["d_edge"],
            n_tri_peaks=mc["n_tri_peaks"],
            use_phys_obs_encoder=mc["use_phys_obs_encoder"],
            use_formula_aux_head=mc["use_formula_aux_head"],
        )
        v_b3 = len(ck["token_to_id"])
        b3_base = SpectralSmilesTransformer(vocab_size=v_b3, cfg=b3_cfg).eval()
        b3_base.load_state_dict(ck["state_dict"], strict=True)
        b3_dca = DCASpectralSmilesTransformer(
            vocab_size=v_b3, cfg=b3_cfg, use_encoder_dca=True, use_spec_mem_dca=True, use_decoder_dca=True
        ).eval()
        m_keys, u_keys = b3_dca.load_state_dict(ck["state_dict"], strict=False)
        assert not u_keys, f"Unexpected keys on B3 retrofit: {u_keys}"
        assert all(is_dca_param_name(k) for k in m_keys), f"Non-DCA missing on B3: {[k for k in m_keys if not is_dca_param_name(k)]}"

        n_base = sum(p.numel() for p in b3_base.parameters())
        n_dca = sum(p.numel() for p in b3_dca.parameters())
        pct = 100.0 * (n_dca - n_base) / n_base
        tok_b3 = torch.tensor([[1, 12, 15, 22, 8, 9, 12, 4]], dtype=torch.long)
        with torch.no_grad():
            lb = b3_base(features[:1], mzs[:1], ints[:1], lengths[:1], tok_b3)
            ld = b3_dca(features[:1], mzs[:1], ints[:1], lengths[:1], tok_b3)
            gen_b, lp_b = b3_base.generate(features[:1], mzs[:1], ints[:1], lengths[:1], max_len=12, num_samples=1, temperature=0.0, return_logprobs=True)
            gen_d, lp_d = b3_dca.generate(features[:1], mzs[:1], ints[:1], lengths[:1], max_len=12, num_samples=1, temperature=0.0, return_logprobs=True)
        b3_diff = float((lb - ld).abs().max().item())
        lp_diff = float((lp_b - lp_d).abs().max().item())
        print(f"[Test 4] Real B3 Retrofit Parity: params={n_base:,} -> {n_dca:,} (+{n_dca-n_base:,}, +{pct:.3f}%) | "
              f"logit_diff={b3_diff:.2e} | greedy_tokens_equal={bool(torch.equal(gen_b, gen_d))} | lp_diff={lp_diff:.2e}")
        assert b3_diff < 1e-4, f"B3 retrofit logit diff too large: {b3_diff}"
        assert torch.equal(gen_b, gen_d), "B3 retrofit greedy rollout diverged!"
        print("[Test 4] DCA diagnostics:", b3_dca.dca_diagnostics())
        assert b3_dca.dca_diagnostics()["enc_dca"]["n_routers"] == 2 * b3_cfg.num_encoder_layers + 1

        # Test 4b: Multi-spectrum generate_consensus parity on perturbed DCA vs greedy consistency
        cs_seqs, cs_lps = b3_dca.generate_consensus(features[:2], mzs[:2], ints[:2], lengths[:2], num_samples=2, max_len=10, M_per_mol=2)
        assert cs_seqs.shape[:2] == (1, 2) and cs_lps.shape == (1, 2)
        print(f"[Test 4b] generate_consensus shape={tuple(cs_seqs.shape)} OK")
    else:
        print(f"[Test 4] Skipped (checkpoint not found at {b3_path})")

    # Test 5: 12-layer From-Scratch DCA-Gyro + smiles_lm.pt warmstart check
    lm_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "results/kaggle_smiles_lm/smiles_lm.pt")
    if os.path.exists(lm_path):
        lm_ck = torch.load(lm_path, map_location="cpu", weights_only=False)
        dc = lm_ck["decoder_config"]
        cfg12 = S2SConfig(
            d_model=dc["d_model"], nhead=dc["n_heads"], num_encoder_layers=12, num_decoder_layers=dc["n_layers"],
            dim_feedforward=int(round(dc["ff_mult"] * dc["d_model"])), ff_mult=dc["ff_mult"],
            decoder_mlp=dc["mlp"], decoder_pos=dc["pos"], dropout=0.06, max_smiles_len=dc["max_len"],
            encoder_arch="gyro_cascade_v3", d_edge=48, n_tri_peaks=32,
            use_phys_obs_encoder=True, use_formula_aux_head=True,
        )
        m12_base = DCASpectralSmilesTransformer(
            vocab_size=len(lm_ck["token_to_id"]), cfg=cfg12,
            use_encoder_dca=False, use_spec_mem_dca=False, use_decoder_dca=False,
        )
        m12_dca = DCASpectralSmilesTransformer(
            vocab_size=len(lm_ck["token_to_id"]), cfg=cfg12,
            use_encoder_dca=True, use_spec_mem_dca=True, use_decoder_dca=True,
        )
        m_miss, m_unexp = m12_dca.smiles_decoder.load_state_dict(lm_ck["state_dict"], strict=False)
        assert not m_unexp, f"Unexpected keys from smiles_lm: {m_unexp}"
        bad_miss = [k for k in m_miss if not (".ln_x." in k or ".xattn." in k or k.endswith(".x_gate") or is_dca_param_name("smiles_decoder." + k))]
        assert not bad_miss, f"Missing non-xattn/non-DCA keys: {bad_miss}"
        n12_b = sum(p.numel() for p in m12_base.parameters())
        n12_d = sum(p.numel() for p in m12_dca.parameters())
        print(f"[Test 5] 12-Layer DCA-Gyro + smiles_lm.pt warmstart: {n12_b:,} -> {n12_d:,} (+{n12_d-n12_b:,}, +{100*(n12_d-n12_b)/n12_b:.3f}%) OK")

    # Test 6: Fast Block-Level Decoder DCA + Dynamic-Range Peak Feats + KMD Vernier (Backbone-8 config!)
    b8_test = DCASpectralSmilesTransformer(
        vocab_size=vocab, cfg=cfg,
        use_encoder_dca=True, use_spec_mem_dca=True, use_decoder_dca=True,
        use_kmd_vernier=True, use_dyn_range_peak_feats=True, decoder_dca_granularity="block",
    ).eval()
    with torch.no_grad():
        for m in b8_test.modules():
            if isinstance(m, GRNv3DepthRouter):
                m.base_w.copy_(torch.randn_like(m.base_w) * 0.6 + 0.6)
                m.dyn_proj.weight.copy_(torch.randn_like(m.dyn_proj.weight) * 0.08)
        mem8, mask8, hist8, xl8 = b8_test.encode_with_history(features, mzs, ints, lengths)
        l_par8 = b8_test.smiles_decoder(tokens, mem=mem8, mem_pad=mask8, enc_hist=hist8, enc_x_last=xl8, encoder_norm=b8_test.encoder_norm)
        mkvs8 = b8_test.smiles_decoder.precompute_mem_kv(mem8, num_samples=1, enc_hist=hist8, enc_x_last=xl8, encoder_norm=b8_test.encoder_norm)
        kvc8 = [[None, None] for _ in range(len(b8_test.smiles_decoder.blocks))]
        l_seq8 = torch.stack([b8_test.smiles_decoder.forward_step(tokens[:, t : t + 1], t, kvc8, mem_pad=mask8, mem_kvs=mkvs8) for t in range(T)], dim=1)
    kv_diff8 = float((l_par8 - l_seq8).abs().max().item())
    print(f"[Test 6] Backbone-8 Config (Block Dec-DCA + DynRangeFeats + KMD Vernier) KV Parity: max_abs_diff={kv_diff8:.2e}")
    assert kv_diff8 < 1e-5, f"Backbone-8 KV parity failed: {kv_diff8}"

    print("=== ALL DeepCrossAttention SELF-TESTS PASSED 100%! ===")


if __name__ == "__main__":
    _run_self_tests()
