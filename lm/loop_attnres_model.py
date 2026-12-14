"""Looped Recurrent-Depth + Attention Residuals (InfiLoop / Block-AttnRes / DeepSeek mHC / Ouro)
for *De Novo* MS/MS-to-SMILES Structure Elucidation (`Backbone-11` Pilot).

Builds cleanly on top of `lm/dca_residual.py` (`DCASpectralSmilesTransformer`) keeping 100% identical:
  - Spectral physics front-end (`SplitMassDefectFourierV3`, 8-base float64 `MultiBaseKMDVernier`,
    `GyroContinuousMzRoPE`, dynamic-range peak features, `phys_regime_proj`)
  - Exact `evaluate_nll_and_mi` & `evaluate_pure_denovo_rollouts` interfaces (bit-exact `forward() == forward_step()`)

New Architectural Mechanisms (2025-2026):
  1. Looped Spectral Encoder `(1-3-1)` with **Recycled 3-Body Peak-Ladder Edge Updates** (`GyroThreeBodyCascadeUpdater`
     re-applied each loop like Evoformer/Pairformer recycling), **Sandwich RMSNorm** (Huginn/Ouro),
     **Zero-Init Residual Prelude Injection Adapter**, and **Multi-Loop Deep Formula Supervision** (every loop!).
  2. **InfiLoop Streaming Attention Residuals + Prelude Anchor** (Li et al. 2026 + ARLoop 2026):
     depth-agnostic softmax attention over arbitrary loop counts `R_test > R_train` with learned temporal decay `beta`
     curing both PreNorm dilution and latent overthinking at O(1) memory.
  3. **Depth-Agnostic `AttnRes-SpecMem`** (Kimi 2026): softmax attention over variable-length encoder loop bank
     `[b_0, b_1, ..., b_R, b_coda]` precomputed ONCE per spectrum (`0%` autoregressive decoding overhead).
  4. **Optional DeepSeek `mHC` (`n=4` Sinkhorn-Knopp doubly stochastic streams)** inside the looped encoder core.
  5. Two Decoder Modes (both warm-started cleanly from `smiles_lm.pt` `D=640`):
     - `block_attnres`: 10L decoder with Kimi `Block-AttnRes` cross-layer softmax residual links.
     - `loop_ouro`: Looped `(2-2-2)` decoder (warm-started from `smiles_lm.pt` layers `[0,1] / [4,5] / [8,9]`)
       with `InfiLoop` + **Ouro Entropy-Regularized Exit Head** + Multi-Loop Deep SMILES Supervision +
       bit-exact per-loop KV caching (`forward() == forward_step() < 1e-4`)!
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _grad_ckpt

from dca_residual import (
    DCACrossAttention,
    DCASpectralSmilesTransformer,
)
from model import DecoderConfig, MLP, SelfAttention, _rope_cache
from s2s_train import (
    GyroCascadeEncoderLayer,
    GyroContinuousMzRoPE,
    S2SConfig,
)


def _mark_no_wd(param: nn.Parameter) -> nn.Parameter:
    param._no_weight_decay = True  # type: ignore[attr-defined]
    return param


class _DCA_RMSNorm(nn.Module):
    """Exact fp32-variance RMSNorm (identical to Llama/Kimi/Ouro/Huginn) with weight decay disabled."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = _mark_no_wd(nn.Parameter(torch.ones(dim)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms).to(orig_dtype) * self.weight.to(orig_dtype)


class PreludeAdapter(nn.Module):
    """Zero-init residual adapter injecting prelude anchor `b0` into recurrent state `h`:
    `u = h + W_adp([RMSNorm(h) || RMSNorm(b0)])`, exact identity at Step 0.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.norm_h = _DCA_RMSNorm(d_model)
        self.norm_0 = _DCA_RMSNorm(d_model)
        self.proj = nn.Linear(2 * d_model, d_model, bias=False)
        nn.init.zeros_(self.proj.weight)

    def forward(self, h: torch.Tensor, b0: torch.Tensor) -> torch.Tensor:
        cat = torch.cat([self.norm_h(h), self.norm_0(b0)], dim=-1)
        return h + self.proj(cat)


class InfiLoopMixer(nn.Module):
    """Content-weighted streaming softmax across loop iterations + learned decay + prelude anchor
    (InfiLoop arXiv:2610.11570 + ARLoop arXiv:2611.05234). Depth-agnostic for arbitrary test-time R!
    """

    def __init__(self, d_model: int, init_beta_logit: float = 1.5, init_g0_logit: float = -2.2):
        super().__init__()
        self.norm = _DCA_RMSNorm(d_model)
        self.w = _mark_no_wd(nn.Parameter(torch.zeros(d_model, dtype=torch.float32)))
        self.beta_logit = _mark_no_wd(nn.Parameter(torch.tensor(init_beta_logit, dtype=torch.float32)))
        self.g0_logit = _mark_no_wd(nn.Parameter(torch.tensor(init_g0_logit, dtype=torch.float32)))

    def init_state(self, b0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # N_0 = b0 (float32 for overflow-safe streaming accumulation), D_0 = 1
        N0 = b0.float()
        D0 = torch.ones((*b0.shape[:-1], 1), dtype=torch.float32, device=b0.device)
        return N0, D0

    def step(
        self, z: torch.Tensor, b0: torch.Tensor, N_prev: torch.Tensor, D_prev: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        zn = self.norm(z).float()
        logit = torch.einsum("...d,d->...", zn, self.w.float()).clamp(-8.0, 8.0)
        e_r = torch.exp(logit).unsqueeze(-1)  # (..., 1)
        beta = torch.sigmoid(self.beta_logit.float())
        g0 = torch.sigmoid(self.g0_logit.float()) * 0.5  # cap anchor at <= 0.50
        N_cur = beta * N_prev + e_r * z.float()
        D_cur = beta * D_prev + e_r
        h_avg = N_cur / D_cur.clamp_min(1e-6)
        h = ((1.0 - g0) * h_avg + g0 * b0.float()).to(z.dtype)
        return h, N_cur, D_cur

    def diagnostics(self) -> Dict[str, float]:
        with torch.no_grad():
            return {
                "beta": round(float(torch.sigmoid(self.beta_logit).item()), 4),
                "g0": round(float((torch.sigmoid(self.g0_logit) * 0.5).item()), 4),
                "w_norm": round(float(self.w.norm().item()), 4),
            }


class DepthAttnResRouter(nn.Module):
    """Kimi Depth-Agnostic Attention Residual router (arXiv:2603.15031):
    `alpha_m = softmax_m(w^T RMSNorm(V_m) + b_last * 1[m == M-1])` over ANY variable-length stack `V`.
    When `init_latest_bias > 0` (used for pretrained `smiles_lm.pt` block links), Step-0 starts near the
    latest state (preserving pretrained LM perplexity) while letting gradients smoothly open earlier links!
    """

    def __init__(self, d_model: int, n_branches: int = 1, init_latest_bias: float = 0.0):
        super().__init__()
        self.n_branches = n_branches
        self.key_norm = _DCA_RMSNorm(d_model)
        self.queries = _mark_no_wd(nn.Parameter(torch.zeros(n_branches, d_model, dtype=torch.float32)))
        self.use_latest_bias = init_latest_bias != 0.0
        if self.use_latest_bias:
            self.latest_bias = _mark_no_wd(nn.Parameter(torch.full((n_branches,), float(init_latest_bias), dtype=torch.float32)))
        else:
            self.register_parameter("latest_bias", None)

    def forward(self, bank: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        """bank: `(B, T, M, D)` -> tuple of `n_branches` tensors `(B, T, D)`."""
        kn = self.key_norm(bank).float()  # (B, T, M, D)
        scores = torch.einsum("btmd,rd->btrm", kn, self.queries.float())  # (B, T, R, M)
        if self.latest_bias is not None:
            scores = scores.clone()
            scores[:, :, :, -1] = scores[:, :, :, -1] + self.latest_bias.float().view(1, 1, self.n_branches)
        alpha = torch.softmax(scores, dim=-1).to(bank.dtype)
        mixed = torch.einsum("btrm,btmd->btrd", alpha, bank)
        return tuple(mixed[:, :, r, :] for r in range(self.n_branches))


class SinkhornMHCMixer(nn.Module):
    """DeepSeek Manifold-Constrained Hyper-Connections (arXiv:2512.24880, n=4 streams).
    Projects `H_res` onto the Birkhoff polytope (doubly stochastic, spectral norm <= 1) via
    Sinkhorn-Knopp iterations, preserving exact identity at Step 0!
    """

    def __init__(self, d_model: int, n_streams: int = 4, sinkhorn_iters: int = 12):
        super().__init__()
        self.d_model = d_model
        self.n = n_streams
        self.sinkhorn_iters = sinkhorn_iters
        self.norm = _DCA_RMSNorm(d_model)
        # Dynamic projections from pooled stream summary (memory-efficient in pure PyTorch!)
        self.phi_pre = nn.Linear(n_streams * d_model, n_streams, bias=False)
        self.phi_post = nn.Linear(n_streams * d_model, n_streams, bias=False)
        self.phi_res = nn.Linear(n_streams * d_model, n_streams * n_streams, bias=False)
        nn.init.zeros_(self.phi_pre.weight)
        nn.init.zeros_(self.phi_post.weight)
        nn.init.zeros_(self.phi_res.weight)

        self.alpha_pre = _mark_no_wd(nn.Parameter(torch.tensor(0.01, dtype=torch.float32)))
        self.alpha_post = _mark_no_wd(nn.Parameter(torch.tensor(0.01, dtype=torch.float32)))
        self.alpha_res = _mark_no_wd(nn.Parameter(torch.tensor(0.01, dtype=torch.float32)))

        # Step-0 identity biases: pre puts weight 1 on stream 0 (or uniform), res ≈ I_n
        self.b_pre = _mark_no_wd(nn.Parameter(torch.zeros(n_streams, dtype=torch.float32)))
        self.b_post = _mark_no_wd(nn.Parameter(torch.zeros(n_streams, dtype=torch.float32)))
        eye_b = torch.full((n_streams, n_streams), -3.0, dtype=torch.float32)
        eye_b.fill_diagonal_(3.0)
        self.b_res = _mark_no_wd(nn.Parameter(eye_b))

    def _sinkhorn(self, logits: torch.Tensor) -> torch.Tensor:
        # logits: (..., n, n) float32 -> doubly stochastic Birkhoff matrix
        M = torch.exp(logits.clamp(-10.0, 10.0))
        for _ in range(self.sinkhorn_iters):
            M = M / M.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            M = M / M.sum(dim=-2, keepdim=True).clamp_min(1e-6)
        return M

    def pre_read(self, X: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """X: `(B, S, n, D)` -> `(h_in [B, S, D], H_post [B, S, n], H_res [B, S, n, n])`."""
        B, S, n, D = X.shape
        x_flat = self.norm(X).reshape(B, S, n * D)
        H_pre = torch.softmax(self.alpha_pre.float() * self.phi_pre(x_flat).float() + self.b_pre.float(), dim=-1)
        H_post = 2.0 * torch.sigmoid(self.alpha_post.float() * self.phi_post(x_flat).float() + self.b_post.float())
        res_log = self.alpha_res.float() * self.phi_res(x_flat).float().view(B, S, n, n) + self.b_res.float()
        H_res = self._sinkhorn(res_log)
        h_in = torch.einsum("bsn,bsnd->bsd", H_pre.to(X.dtype), X)
        return h_in, H_post.to(X.dtype), H_res.to(X.dtype)

    def post_write(self, X: torch.Tensor, y: torch.Tensor, H_post: torch.Tensor, H_res: torch.Tensor) -> torch.Tensor:
        """X: `(B, S, n, D)`, y: `(B, S, D)` -> updated `X_next [B, S, n, D]`."""
        mixed = torch.einsum("bsij,bsjd->bsid", H_res, X)
        return mixed + H_post.unsqueeze(-1) * y.unsqueeze(2)


class SandwichGyroEncoderLayer(GyroCascadeEncoderLayer):
    """GyroCascadeEncoderLayer upgraded with Huginn/Ouro Sandwich RMSNorm for deep-loop stability."""

    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, d_edge: int, dropout: float):
        super().__init__(d_model, nhead, dim_feedforward, d_edge, dropout)
        self.post_attn_norm = _DCA_RMSNorm(d_model)
        self.post_ff_norm = _DCA_RMSNorm(d_model)

    def forward_delta(
        self, x: torch.Tensor, E: torch.Tensor, cos_m: torch.Tensor, sin_m: torch.Tensor, pad_bias: torch.Tensor
    ) -> torch.Tensor:
        B, S, D = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).view(B, S, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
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
            y = y.float().clamp(-3e4, 3e4).to(x.dtype)
        y_attn = self.drop1(self.out_proj(y.transpose(1, 2).reshape(B, S, D)))
        x1 = self.post_attn_norm(x + y_attn)

        h2 = self.norm2(x1)
        ff = self.linear2(self.drop_ff(F.gelu(self.linear1(h2))))
        if ff.dtype == torch.float16:
            ff = ff.float().clamp(-3e4, 3e4).to(h2.dtype)
        y_ff = self.drop2(ff)
        return self.post_ff_norm(x1 + y_ff)


class AttnResDecBlock(nn.Module):
    """Exact `smiles_lm.pt`-compatible Decoder Block (100% key-for-key weight match with `model.Block`:
    `ln1`, `attn.qkv`, `attn.proj`, `ln2`, `mlp.fc`, `mlp.out`, `ln_x`, `xattn`, `x_gate`)
    with optional Huginn/Ouro Sandwich RMSNorm & bit-exact KV caching.
    """

    def __init__(self, c: DecoderConfig, sandwich: bool = False):
        super().__init__()
        self.c = c
        self.sandwich = sandwich
        self.ln1 = nn.LayerNorm(c.d_model)
        self.attn = SelfAttention(c)
        self.ln2 = nn.LayerNorm(c.d_model)
        self.mlp = MLP(c)
        self.drop = nn.Dropout(c.dropout)
        self.ln_x = nn.LayerNorm(c.d_model)
        self.xattn = DCACrossAttention(c)
        self.x_gate = _mark_no_wd(nn.Parameter(torch.full((1,), 0.25)))
        if sandwich:
            self.post_sa_norm = _DCA_RMSNorm(c.d_model)
            self.post_ff_norm = _DCA_RMSNorm(c.d_model)

    def forward(
        self,
        x_in: torch.Tensor,
        rope: Optional[Tuple[torch.Tensor, torch.Tensor]],
        mem: Optional[torch.Tensor] = None,
        mem_pad: Optional[torch.Tensor] = None,
        kv_cache: Optional[List[Optional[torch.Tensor]]] = None,
        mem_kv: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x_in + self.drop(self.attn(self.ln1(x_in), rope=rope, kv_cache=kv_cache))
        if self.sandwich:
            x = self.post_sa_norm(x)
        if mem is not None or mem_kv is not None:
            x = x + torch.tanh(self.x_gate) * self.drop(self.xattn(self.ln_x(x), mem, mem_pad, mem_kv=mem_kv))
        x = x + self.mlp(self.ln2(x))
        if self.sandwich:
            x = self.post_ff_norm(x)
        return x

    def forward_step(
        self,
        x_in: torch.Tensor,
        rope: Optional[Tuple[torch.Tensor, torch.Tensor]],
        kv_cache: List[Optional[torch.Tensor]],
        mem_pad: Optional[torch.Tensor] = None,
        mem_kv: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.forward(x_in, rope=rope, mem=None, mem_pad=mem_pad, kv_cache=kv_cache, mem_kv=mem_kv)


class LoopAttnResDecoder(nn.Module):
    """Unified `smiles_lm.pt`-compatible Decoder supporting:
      - `dec_mode='block_attnres'`: 10L warm-started decoder with Kimi `Block-AttnRes` + Depth-Agnostic `AttnRes-SpecMem`.
      - `dec_mode='loop_ouro'`: Looped `(2-2-2)` decoder (warm-started from `smiles_lm.pt` layers `[0,1]/[4,5]/[8,9]`)
        with `InfiLoop` streaming AttnRes, Zero-Init Prelude Adapter, Ouro Exit Head, Multi-Loop Deep Supervision,
        and bit-exact per-loop KV caching (`forward() == forward_step() < 1e-4`)!
    """

    def __init__(
        self,
        c: DecoderConfig,
        dec_mode: str = "block_attnres",
        default_dec_loops: int = 3,
    ):
        super().__init__()
        assert dec_mode in ("block_attnres", "loop_ouro")
        self.cfg = c
        self.dec_mode = dec_mode
        self.default_dec_loops = int(default_dec_loops)
        self.tok_emb = nn.Embedding(c.vocab_size, c.d_model)
        if c.pos == "learned":
            self.pos_emb = nn.Embedding(c.max_len, c.d_model)
        self.drop = nn.Dropout(c.dropout)

        if dec_mode == "block_attnres":
            # 10 physical layers grouped into 5 blocks of 2 for Kimi Block-AttnRes
            # Warm-start friendly latest_bias=3.5 preserves pretrained smiles_lm.pt residual stream at Step 0!
            self.blocks = nn.ModuleList([AttnResDecBlock(c, sandwich=False) for _ in range(c.n_layers)])
            self.block_routers = nn.ModuleList([
                DepthAttnResRouter(c.d_model, n_branches=1, init_latest_bias=3.5) for _ in range(c.n_layers - 1)
            ])
            self.out_router = DepthAttnResRouter(c.d_model, n_branches=1, init_latest_bias=3.5)
            self.spec_mem_routers = nn.ModuleList([DepthAttnResRouter(c.d_model, n_branches=2) for _ in range(c.n_layers)])
        else:
            # Looped (2 prelude + 2 shared core + 2 coda = 6 physical layers; R=3 -> 10L, R=5 -> 14L!)
            self.blocks = nn.ModuleList([
                AttnResDecBlock(c, sandwich=False),  # 0: pre 0
                AttnResDecBlock(c, sandwich=False),  # 1: pre 1
                AttnResDecBlock(c, sandwich=True),   # 2: core 0 (shared)
                AttnResDecBlock(c, sandwich=True),   # 3: core 1 (shared)
                AttnResDecBlock(c, sandwich=False),  # 4: coda 0
                AttnResDecBlock(c, sandwich=False),  # 5: coda 1
            ])
            self.prelude_adapter = PreludeAdapter(c.d_model)
            self.infiloop = InfiLoopMixer(c.d_model, init_beta_logit=0.5, init_g0_logit=-3.0)
            self.spec_mem_routers = nn.ModuleList([DepthAttnResRouter(c.d_model, n_branches=2) for _ in range(6)])
            # Ouro per-loop halting hazard head
            self.exit_norm = _DCA_RMSNorm(c.d_model)
            self.exit_head = nn.Linear(c.d_model, 1, bias=True)
            nn.init.zeros_(self.exit_head.weight)
            nn.init.constant_(self.exit_head.bias, -1.5)

        self.ln_f = nn.LayerNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight
        self._rope: Optional[Tuple[torch.Tensor, torch.Tensor]] = None

    def _get_rope(self, T: int, device: torch.device) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        if self.cfg.pos != "rope":
            return None
        if self._rope is None or self._rope[0].shape[2] < T or self._rope[0].device != device:
            self._rope = _rope_cache(max(T, self.cfg.max_len), self.cfg.d_model // self.cfg.n_heads, device)
        return self._rope[0][:, :, :T], self._rope[1][:, :, :T]

    def load_from_smiles_lm(self, lm_sd: Dict[str, torch.Tensor]) -> Tuple[int, set]:
        """Warm-start cleanly from pretrained 10L `smiles_lm.pt`; returns `(n_loaded, loaded_full_keys)`."""
        own = self.state_dict()
        loaded = 0
        loaded_keys: set = set()
        if self.dec_mode == "block_attnres":
            idx_map = {i: i for i in range(len(self.blocks))}
        else:
            # Prelude <- [0, 1], Core <- [4, 5], Coda <- [8, 9]
            idx_map = {0: 0, 1: 1, 2: 4, 3: 5, 4: 8, 5: 9}

        new_sd: Dict[str, torch.Tensor] = {}
        for k in ("tok_emb.weight", "pos_emb.weight", "ln_f.weight", "ln_f.bias"):
            if k in lm_sd and k in own and lm_sd[k].shape == own[k].shape:
                new_sd[k] = lm_sd[k]
                loaded_keys.add(f"smiles_decoder.{k}")
                loaded += 1
        for dst_i, src_i in idx_map.items():
            src_pref = f"blocks.{src_i}."
            dst_pref = f"blocks.{dst_i}."
            for k, v in lm_sd.items():
                if k.startswith(src_pref):
                    dk = dst_pref + k[len(src_pref) :]
                    if dk in own and v.shape == own[dk].shape:
                        new_sd[dk] = v
                        loaded_keys.add(f"smiles_decoder.{dk}")
                        loaded += 1
        self.load_state_dict(new_sd, strict=False)
        return loaded, loaded_keys

    def precompute_mem_kv(
        self,
        enc_bank: torch.Tensor,
        encoder_norm: nn.Module,
        num_samples: int = 1,
    ) -> List[torch.Tensor]:
        """Depth-agnostic `AttnRes-SpecMem` precomputation ONCE per spectrum for arbitrary `R_enc`!"""
        kvs: List[torch.Tensor] = []
        for i, blk in enumerate(self.blocks):
            m_k, m_v = self.spec_mem_routers[i](enc_bank)
            kv_t = blk.xattn.proj_kv_split(encoder_norm(m_k), encoder_norm(m_v))  # (2, B, H, S, hd)
            if num_samples > 1:
                kv_t = kv_t.repeat_interleave(num_samples, dim=1)
            kvs.append(kv_t)
        return kvs

    def _run_coda_full(self, h: torch.Tensor, rope, mem_kvs, mem_pad) -> torch.Tensor:
        x = self.blocks[4](h, rope, mem=None, mem_pad=mem_pad, mem_kv=mem_kvs[4])
        x = self.blocks[5](x, rope, mem=None, mem_pad=mem_pad, mem_kv=mem_kvs[5])
        return self.head(self.ln_f(x))

    def forward(
        self,
        ids: torch.Tensor,
        enc_bank: torch.Tensor,
        encoder_norm: nn.Module,
        mem_pad: Optional[torch.Tensor] = None,
        n_dec_loops: Optional[int] = None,
        return_ouro_all: bool = False,
        use_ckpt: bool = False,
    ):
        B, T = ids.shape
        mem_kvs = self.precompute_mem_kv(enc_bank, encoder_norm, num_samples=1)
        x = self.tok_emb(ids)
        if self.cfg.pos == "learned":
            x = x + self.pos_emb(torch.arange(T, device=ids.device))
        x = self.drop(x)
        rope = self._get_rope(T, ids.device)

        if self.dec_mode == "block_attnres":
            # Kimi Block-AttnRes: keep block summary every 2 layers + running partial block
            blocks_bank: List[torch.Tensor] = [x]
            cur_block = x
            for i, blk in enumerate(self.blocks):
                if i > 0:
                    bank_t = torch.stack(blocks_bank + [cur_block], dim=2)
                    x_in = self.block_routers[i - 1](bank_t)[0]
                else:
                    x_in = cur_block
                if use_ckpt and self.training:
                    def _blk_fn(xin, r0, r1, mkv, _blk=blk):
                        return _blk(xin, (r0, r1) if r0 is not None else None, mem=None, mem_pad=mem_pad, mem_kv=mkv)
                    r0, r1 = rope if rope is not None else (None, None)
                    y = _grad_ckpt(_blk_fn, x_in, r0, r1, mem_kvs[i], use_reentrant=False)
                else:
                    y = blk(x_in, rope, mem=None, mem_pad=mem_pad, mem_kv=mem_kvs[i])
                cur_block = y
                if (i % 2) == 1:
                    blocks_bank.append(cur_block)
            final_t = torch.stack(blocks_bank, dim=2)
            x_out = self.out_router(final_t)[0]
            return self.head(self.ln_f(x_out))

        # Looped (2-2-2) + InfiLoop + Ouro multi-loop deep supervision
        R = int(n_dec_loops if n_dec_loops is not None else self.default_dec_loops)
        x = self.blocks[0](x, rope, mem=None, mem_pad=mem_pad, mem_kv=mem_kvs[0])
        b0 = self.blocks[1](x, rope, mem=None, mem_pad=mem_pad, mem_kv=mem_kvs[1])
        N_st, D_st = self.infiloop.init_state(b0)
        h = b0

        def _core_fn(h_in: torch.Tensor, b0_in: torch.Tensor, kv2: torch.Tensor, kv3: torch.Tensor) -> torch.Tensor:
            u = self.prelude_adapter(h_in, b0_in)
            u = self.blocks[2](u, rope, mem=None, mem_pad=mem_pad, mem_kv=kv2)
            u = self.blocks[3](u, rope, mem=None, mem_pad=mem_pad, mem_kv=kv3)
            return u

        all_logits: List[torch.Tensor] = []
        hazards: List[torch.Tensor] = []
        for _ in range(R):
            if use_ckpt and self.training:
                z = _grad_ckpt(_core_fn, h, b0, mem_kvs[2], mem_kvs[3], use_reentrant=False)
            else:
                z = _core_fn(h, b0, mem_kvs[2], mem_kvs[3])
            h, N_st, D_st = self.infiloop.step(z, b0, N_st, D_st)
            if return_ouro_all:
                all_logits.append(self._run_coda_full(h, rope, mem_kvs, mem_pad))
                h_pool = self.exit_norm(h).float().mean(dim=1)  # (B, D)
                hazards.append(torch.sigmoid(self.exit_head(h_pool).squeeze(-1)))  # (B,)

        if return_ouro_all:
            surv = torch.ones_like(hazards[0])
            probs_list = []
            for r_i, lam in enumerate(hazards):
                if r_i < len(hazards) - 1:
                    pr = surv * lam
                    surv = surv * (1.0 - lam)
                else:
                    pr = surv
                probs_list.append(pr)
            exit_probs = torch.stack(probs_list, dim=-1).clamp_min(1e-6)  # (B, R)
            exit_probs = exit_probs / exit_probs.sum(dim=-1, keepdim=True)
            return all_logits[-1], all_logits, exit_probs
        return self._run_coda_full(h, rope, mem_kvs, mem_pad)

    def make_kv_caches(self, n_dec_loops: Optional[int] = None) -> List[List[Optional[torch.Tensor]]]:
        if self.dec_mode == "block_attnres":
            return [[None, None] for _ in range(len(self.blocks))]
        R = int(n_dec_loops if n_dec_loops is not None else self.default_dec_loops)
        return [[None, None] for _ in range(4 + 2 * R)]

    def forward_step(
        self,
        tok_id: torch.Tensor,
        kv_caches: List[List[Optional[torch.Tensor]]],
        pos: int,
        mem_pad: Optional[torch.Tensor],
        mem_kvs: List[torch.Tensor],
        n_dec_loops: Optional[int] = None,
    ) -> torch.Tensor:
        x = self.tok_emb(tok_id)
        if self.cfg.pos == "learned":
            x = x + self.pos_emb(torch.full((1,), pos, device=tok_id.device, dtype=torch.long))
        rope_full = self._get_rope(pos + 1, tok_id.device)
        rope = None if rope_full is None else (rope_full[0][:, :, pos : pos + 1], rope_full[1][:, :, pos : pos + 1])

        if self.dec_mode == "block_attnres":
            blocks_bank: List[torch.Tensor] = [x]
            cur_block = x
            for i, blk in enumerate(self.blocks):
                if i > 0:
                    bank_t = torch.stack(blocks_bank + [cur_block], dim=2)
                    x_in = self.block_routers[i - 1](bank_t)[0]
                else:
                    x_in = cur_block
                y = blk.forward_step(x_in, rope, kv_caches[i], mem_pad=mem_pad, mem_kv=mem_kvs[i])
                cur_block = y
                if (i % 2) == 1:
                    blocks_bank.append(cur_block)
            final_t = torch.stack(blocks_bank, dim=2)
            return self.head(self.ln_f(self.out_router(final_t)[0]))

        R = int(n_dec_loops if n_dec_loops is not None else self.default_dec_loops)
        x = self.blocks[0].forward_step(x, rope, kv_caches[0], mem_pad=mem_pad, mem_kv=mem_kvs[0])
        b0 = self.blocks[1].forward_step(x, rope, kv_caches[1], mem_pad=mem_pad, mem_kv=mem_kvs[1])
        N_st, D_st = self.infiloop.init_state(b0)
        h = b0
        for r in range(R):
            u = self.prelude_adapter(h, b0)
            u = self.blocks[2].forward_step(u, rope, kv_caches[2 + 2 * r], mem_pad=mem_pad, mem_kv=mem_kvs[2])
            z = self.blocks[3].forward_step(u, rope, kv_caches[3 + 2 * r], mem_pad=mem_pad, mem_kv=mem_kvs[3])
            h, N_st, D_st = self.infiloop.step(z, b0, N_st, D_st)
        c0 = 2 + 2 * R
        x = self.blocks[4].forward_step(h, rope, kv_caches[c0], mem_pad=mem_pad, mem_kv=mem_kvs[4])
        x = self.blocks[5].forward_step(x, rope, kv_caches[c0 + 1], mem_pad=mem_pad, mem_kv=mem_kvs[5])
        return self.head(self.ln_f(x))


def is_loop_router_param(name: str) -> bool:
    """Identify new loop/AttnRes/mHC/exit routing parameters for router LR & diagnostics."""
    markers = (
        "infiloop.",
        "block_routers.",
        "out_router.",
        "spec_mem_routers.",
        "prelude_adapter.",
        "enc_mhc.",
        "exit_head.",
        "exit_norm.",
        "edge_recycle_",
        "post_attn_norm.",
        "post_sa_norm.",
        "post_ff_norm.",
    )
    return any(m in name for m in markers)


class LoopAttnResSpectralSmilesTransformer(DCASpectralSmilesTransformer):
    """Drop-in Looped-AttnRes / mHC / Ouro *De Novo* MS/MS-to-SMILES Transformer (`Backbone-11`)."""

    def __init__(
        self,
        vocab_size: int,
        cfg: S2SConfig,
        pad_idx: int = 0,
        bos_idx: int = 1,
        eos_idx: int = 2,
        dec_mode: str = "block_attnres",
        use_enc_mhc: bool = False,
        enc_core_layers: int = 3,
        default_enc_loops: int = 4,
        default_dec_loops: int = 3,
        mhc_streams: int = 4,
        mhc_sinkhorn_iters: int = 12,
        use_kmd_vernier: bool = False,
        use_dyn_range_peak_feats: bool = False,
    ):
        import copy as _copy
        slim_cfg = _copy.copy(cfg)
        slim_cfg.num_encoder_layers = 1
        super().__init__(
            vocab_size=vocab_size,
            cfg=slim_cfg,
            pad_idx=pad_idx,
            bos_idx=bos_idx,
            eos_idx=eos_idx,
            use_encoder_dca=False,
            use_spec_mem_dca=False,
            use_decoder_dca=False,
            use_kmd_vernier=use_kmd_vernier,
            use_dyn_range_peak_feats=use_dyn_range_peak_feats,
        )
        self.dec_mode = dec_mode
        self.use_enc_mhc = bool(use_enc_mhc)
        self.enc_core_layers = int(enc_core_layers)
        self.default_enc_loops = int(default_enc_loops)
        self.default_dec_loops = int(default_dec_loops)
        self.eval_enc_loops: Optional[int] = None
        self.eval_dec_loops: Optional[int] = None

        d = cfg.d_model
        # Replace flat encoder with Looped (1 Prelude + enc_core_layers Shared Core + 1 Coda)
        del self.encoder_layers
        self.enc_prelude = SandwichGyroEncoderLayer(d, cfg.nhead, cfg.dim_feedforward, cfg.d_edge, cfg.dropout)
        self.enc_core = nn.ModuleList([
            SandwichGyroEncoderLayer(d, cfg.nhead, cfg.dim_feedforward, cfg.d_edge, cfg.dropout)
            for _ in range(enc_core_layers)
        ])
        self.enc_coda = SandwichGyroEncoderLayer(d, cfg.nhead, cfg.dim_feedforward, cfg.d_edge, cfg.dropout)
        self.encoder_layers = nn.ModuleList([self.enc_prelude, *self.enc_core, self.enc_coda])

        # Recycled 3-body edge update gate + norm
        self.edge_recycle_norm = _DCA_RMSNorm(cfg.d_edge)
        self.edge_recycle_gate = _mark_no_wd(nn.Parameter(torch.tensor(0.25, dtype=torch.float32)))

        # Prelude injection + InfiLoop streaming AttnRes
        self.enc_prelude_adapter = PreludeAdapter(d)
        self.enc_infiloop = InfiLoopMixer(d, init_beta_logit=1.5, init_g0_logit=-2.2)

        # Optional DeepSeek mHC (n=4 doubly stochastic streams) around looped encoder core!
        self.enc_mhc = SinkhornMHCMixer(d, n_streams=mhc_streams, sinkhorn_iters=mhc_sinkhorn_iters) if self.use_enc_mhc else None
        self.mhc_streams = mhc_streams

        # Replace decoder with LoopAttnResDecoder using exact parent DecoderConfig
        dec_cfg = self.smiles_decoder.cfg
        del self.smiles_decoder
        self.smiles_decoder = LoopAttnResDecoder(
            dec_cfg, dec_mode=dec_mode, default_dec_loops=default_dec_loops
        )

    def encode_loop_bank(
        self,
        features: torch.Tensor,
        mzs: torch.Tensor,
        ints: torch.Tensor,
        lengths: torch.Tensor,
        n_enc_loops: Optional[int] = None,
        use_ckpt: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        """Run Looped Spectral Encoder -> `(memory, src_key_padding_mask, enc_bank [B,S,M,D], loop_states)`.
        Bit-identical physics front-end to `DCASpectralSmilesTransformer.encode_with_history`.
        """
        B, K = mzs.shape
        S = self.n_prec_tokens + K
        R = int(
            n_enc_loops
            if n_enc_loops is not None
            else (self.eval_enc_loops if (not self.training and self.eval_enc_loops is not None) else self.default_enc_loops)
        )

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
                is_frag_2d = (torch.abs(mzs_f - prec_mz) > 1.5) & (valid_peak > 0.5)
                frag_max = torch.where(is_frag_2d, c_ints, torch.zeros_like(c_ints)).max(dim=1, keepdim=True).values
                frag_norm = torch.where(
                    frag_max > 1e-5,
                    (c_ints / frag_max.clamp(min=1e-5)).clamp(0.0, 1.0),
                    c_ints.clamp(0.0, 1.0),
                ) * valid_peak
                frag_norm_sqrt = torch.sqrt(frag_norm).unsqueeze(-1)
                less_cnt = ((c_ints.unsqueeze(1) < c_ints.unsqueeze(2)) & (valid_kk > 0.5)).float().sum(dim=2)
                spec_rank_pct = ((less_cnt / (n_val_pk - 1.0).clamp(min=1.0)).clamp(0.0, 1.0) * valid_peak).unsqueeze(-1)
                is_prec_win = (torch.exp(-0.5 * ((mzs_f - prec_mz) / 1.0) ** 2) * valid_peak).unsqueeze(-1)
                peak_int_feats_list.extend([frag_norm_sqrt, spec_rank_pct, is_prec_win])

            peak_int_feats = torch.cat(peak_int_feats_list, dim=-1)
            peak_in = torch.cat([
                self.fourier_v3(mzs_f),
                self.fourier_v3(loss_from_prec),
                0.5 * self.fourier_v3(loss_from_core),
                peak_int_feats,
            ], dim=-1) * valid_peak.unsqueeze(-1)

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
        E = self.edge_proj(edge_raw.to(p_dtype)) * valid_ss.unsqueeze(-1).to(p_dtype)
        E = self.tri_updater(E, prio, src_key_padding_mask)

        # Prelude (1L)
        b0 = self.enc_prelude.forward_delta(x, E, cos_m, sin_m, pad_bias)
        N_st, D_st = self.enc_infiloop.init_state(b0)
        h = b0
        X_mhc = b0.unsqueeze(2).expand(B, S, self.mhc_streams, self.d_model).clone() if self.enc_mhc is not None else None

        bank_list: List[torch.Tensor] = [b0]
        loop_states: List[torch.Tensor] = []

        def _enc_core_step(h_cur: torch.Tensor, b0_in: torch.Tensor, E_in: torch.Tensor):
            # Recycled 3-body peak-ladder triangle update!
            g_e = torch.tanh(self.edge_recycle_gate.to(E_in.dtype))
            E_new = self.edge_recycle_norm(E_in + g_e * (self.tri_updater(E_in, prio, src_key_padding_mask) - E_in))
            u = self.enc_prelude_adapter(h_cur, b0_in)
            for c_layer in self.enc_core:
                u = c_layer.forward_delta(u, E_new, cos_m, sin_m, pad_bias)
            return u, E_new

        for _ in range(R):
            if self.enc_mhc is not None:
                h_in, H_post, H_res = self.enc_mhc.pre_read(X_mhc)
            else:
                h_in = h
            if use_ckpt and self.training:
                z, E = _grad_ckpt(_enc_core_step, h_in, b0, E, use_reentrant=False)
            else:
                z, E = _enc_core_step(h_in, b0, E)
            if self.enc_mhc is not None:
                X_mhc = self.enc_mhc.post_write(X_mhc, z - h_in, H_post, H_res)
                z_out = X_mhc.mean(dim=2)
            else:
                z_out = z
            h, N_st, D_st = self.enc_infiloop.step(z_out, b0, N_st, D_st)
            bank_list.append(h)
            loop_states.append(h)

        # Coda (1L)
        b_coda = self.enc_coda.forward_delta(h, E, cos_m, sin_m, pad_bias)
        bank_list.append(b_coda)
        enc_bank = torch.stack(bank_list, dim=2)  # (B, S, R + 2, D)
        memory = self.encoder_norm(b_coda)
        return memory, src_key_padding_mask, enc_bank, loop_states

    def encode(self, features, mzs, ints, lengths):
        memory, mask, _, _ = self.encode_loop_bank(features, mzs, ints, lengths)
        return memory, mask

    def forward(
        self,
        features: torch.Tensor,
        mzs: torch.Tensor,
        ints: torch.Tensor,
        lengths: torch.Tensor,
        tgt_tokens: torch.Tensor,
        return_memory: bool = False,
        n_enc_loops: Optional[int] = None,
        n_dec_loops: Optional[int] = None,
        return_loop_aux: bool = False,
        use_ckpt: bool = False,
    ):
        memory, mask, enc_bank, loop_states = self.encode_loop_bank(
            features, mzs, ints, lengths, n_enc_loops=n_enc_loops, use_ckpt=use_ckpt
        )
        d_loops = n_dec_loops if n_dec_loops is not None else (
            self.eval_dec_loops if (not self.training and self.eval_dec_loops is not None) else self.default_dec_loops
        )
        if return_loop_aux and self.dec_mode == "loop_ouro":
            logits, all_logits, exit_probs = self.smiles_decoder(
                tgt_tokens, enc_bank, self.encoder_norm, mem_pad=mask,
                n_dec_loops=d_loops, return_ouro_all=True, use_ckpt=use_ckpt,
            )
            return logits, memory, loop_states, all_logits, exit_probs
        logits = self.smiles_decoder(
            tgt_tokens, enc_bank, self.encoder_norm, mem_pad=mask,
            n_dec_loops=d_loops, return_ouro_all=False, use_ckpt=use_ckpt,
        )
        if return_loop_aux:
            return logits, memory, loop_states, None, None
        return (logits, memory) if return_memory else logits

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
        top_p: float = 0.92,
        multi_temp_schedule: bool = True,
        return_logprobs: bool = False,
        n_enc_loops: Optional[int] = None,
        n_dec_loops: Optional[int] = None,
        **kwargs,
    ):
        self.eval()
        memory, mask_base, enc_bank, _ = self.encode_loop_bank(features, mzs, ints, lengths, n_enc_loops=n_enc_loops)
        B = memory.shape[0]
        device = memory.device
        d_loops = int(
            n_dec_loops
            if n_dec_loops is not None
            else (self.eval_dec_loops if self.eval_dec_loops is not None else self.default_dec_loops)
        )
        mem_kvs = self.smiles_decoder.precompute_mem_kv(enc_bank, self.encoder_norm, num_samples=num_samples)
        mask = mask_base.repeat_interleave(num_samples, dim=0) if num_samples > 1 else mask_base
        total_B = B * num_samples
        generated = torch.full((total_B, 1), self.bos_idx, dtype=torch.long, device=device)
        finished = torch.zeros(total_B, dtype=torch.bool, device=device)
        seq_lp = torch.zeros(total_B, dtype=torch.float32, device=device)
        kv_caches = self.smiles_decoder.make_kv_caches(n_dec_loops=d_loops)

        if multi_temp_schedule and num_samples >= 4:
            t_per_s = torch.empty(num_samples, dtype=torch.float32, device=device)
            p_per_s = torch.empty(num_samples, dtype=torch.float32, device=device)
            n_low = max(1, int(round(0.35 * (num_samples - 1))))
            n_mid = max(1, int(round(0.35 * (num_samples - 1))))
            t_per_s[0], p_per_s[0] = 0.0, 1.0
            t_per_s[1 : 1 + n_low], p_per_s[1 : 1 + n_low] = 0.55, 0.90
            t_per_s[1 + n_low : 1 + n_low + n_mid], p_per_s[1 + n_low : 1 + n_low + n_mid] = 0.80, 0.92
            t_per_s[1 + n_low + n_mid :], p_per_s[1 + n_low + n_mid :] = 1.00, 0.95
            t_vec = t_per_s.repeat(B).unsqueeze(1)
            p_vec = p_per_s.repeat(B).unsqueeze(1)
        else:
            t_vec = torch.full((total_B, 1), float(temperature), dtype=torch.float32, device=device)
            p_vec = torch.full((total_B, 1), float(top_p), dtype=torch.float32, device=device)
        is_greedy = (t_vec.squeeze(1) <= 1e-4)

        for step in range(max_len):
            logits = self.smiles_decoder.forward_step(
                generated[:, -1:], kv_caches, step, mem_pad=mask, mem_kvs=mem_kvs, n_dec_loops=d_loops
            )[:, -1, :].float()
            log_probs_raw = F.log_softmax(logits, dim=-1)
            greedy_tok = logits.argmax(dim=-1)
            scaled = logits / t_vec.clamp_min(1e-4)
            sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
            sorted_probs = F.softmax(sorted_logits, dim=-1)
            cum_probs = torch.cumsum(sorted_probs, dim=-1)
            remove = cum_probs > p_vec
            remove[:, 1:] = remove[:, :-1].clone()
            remove[:, 0] = False
            sorted_logits = sorted_logits.masked_fill(remove, -float("inf"))
            sample_probs = F.softmax(sorted_logits, dim=-1)
            sampled_pos = torch.multinomial(sample_probs, 1)
            sampled_tok = sorted_idx.gather(-1, sampled_pos).squeeze(-1)
            next_tok = torch.where(is_greedy, greedy_tok, sampled_tok)
            tok_lp = log_probs_raw.gather(-1, next_tok.unsqueeze(-1)).squeeze(-1)
            seq_lp = seq_lp + torch.where(finished, torch.zeros_like(tok_lp), tok_lp)
            next_tok = torch.where(finished, torch.full_like(next_tok, self.pad_idx), next_tok)
            generated = torch.cat([generated, next_tok.unsqueeze(1)], dim=1)
            finished = finished | (next_tok == self.eos_idx)
            if finished.all():
                break

        out_ids = generated[:, 1:].view(B, num_samples, -1)
        out_lps = seq_lp.view(B, num_samples)
        return (out_ids, out_lps) if return_logprobs else out_ids

    def dca_diagnostics(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "enc_infiloop": self.enc_infiloop.diagnostics(),
            "edge_recycle_gate": round(float(torch.tanh(self.edge_recycle_gate).item()), 4),
            "enc_adp_norm": round(float(self.enc_prelude_adapter.proj.weight.norm().item()), 4),
        }
        if self.enc_mhc is not None:
            d["enc_mhc_alpha_res"] = round(float(self.enc_mhc.alpha_res.item()), 4)
        if self.dec_mode == "loop_ouro":
            d["dec_infiloop"] = self.smiles_decoder.infiloop.diagnostics()
            d["dec_exit_bias"] = round(float(self.smiles_decoder.exit_head.bias.item()), 4)
        return d


if __name__ == "__main__":
    # Strict self-test: param count, smiles_lm.pt warm-start, KV-cache parity (< 1e-4), variable R_test, finite grads!
    from pathlib import Path
    lm_p = Path(__file__).resolve().parents[1] / "results/kaggle_smiles_lm/smiles_lm.pt"
    lm_ck = torch.load(lm_p, map_location="cpu", weights_only=False) if lm_p.exists() else None
    dc = lm_ck["decoder_config"] if lm_ck else {"d_model": 640, "n_heads": 10, "n_layers": 10, "ff_mult": 4.0, "mlp": "swiglu", "pos": "rope", "max_len": 160}
    vocab_sz = len(lm_ck["token_to_id"]) if lm_ck else 307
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
        dropout=0.0,
        max_smiles_len=int(dc["max_len"]),
        max_mz=2000.0,
        n_prec_tokens=4,
        encoder_arch="gyro_cascade_v3",
        d_edge=48,
        n_tri_peaks=32,
        use_phys_obs_encoder=True,
        use_formula_aux_head=True,
    )
    B, P, T = 2, 16, 12
    feats = torch.randn(B, 8)
    feats[:, 1] = 350.0; feats[:, 7] = 349.0
    mzs = torch.linspace(60.0, 340.0, P).unsqueeze(0).expand(B, P).clone()
    ints = torch.rand(B, P)
    lens = torch.tensor([P, P - 4])
    tgt = torch.randint(4, 100, (B, T))

    for mode, use_mhc in [("block_attnres", False), ("loop_ouro", True)]:
        net = LoopAttnResSpectralSmilesTransformer(
            vocab_size=vocab_sz, cfg=cfg, pad_idx=0, bos_idx=1, eos_idx=2, dec_mode=mode, use_enc_mhc=use_mhc
        )
        n_loaded = 0
        if lm_ck is not None:
            n_loaded, _ = net.smiles_decoder.load_from_smiles_lm(lm_ck["state_dict"])
        n_p = sum(p.numel() for p in net.parameters())
        net.eval()
        with torch.no_grad():
            mem, mask, bank, _ = net.encode_loop_bank(feats, mzs, ints, lens, n_enc_loops=5)
            logits_par = net.smiles_decoder(tgt, bank, net.encoder_norm, mem_pad=mask, n_dec_loops=4)
            mkvs = net.smiles_decoder.precompute_mem_kv(bank, net.encoder_norm, num_samples=1)
            kvc = net.smiles_decoder.make_kv_caches(n_dec_loops=4)
            step_outs = [
                net.smiles_decoder.forward_step(tgt[:, t : t + 1], kvc, t, mem_pad=mask, mem_kvs=mkvs, n_dec_loops=4)
                for t in range(T)
            ]
            logits_step = torch.cat(step_outs, dim=1)
            max_diff = (logits_par - logits_step).abs().max().item()
            assert max_diff < 1e-4, f"{mode}: KV-cache mismatch {max_diff}"
            gen_ids, gen_lps = net.generate(feats, mzs, ints, lens, max_len=6, num_samples=4, n_enc_loops=5, n_dec_loops=4, return_logprobs=True)
            assert gen_ids.shape[0] == B and gen_ids.shape[1] == 4 and gen_lps.shape == (B, 4)

        net.train()
        logits, mem_o, l_states, all_l, exit_p = net(feats, mzs, ints, lens, tgt, n_enc_loops=3, n_dec_loops=3, return_loop_aux=True, use_ckpt=True)
        loss = logits.pow(2).mean() + sum(net.predict_formula(net.encoder_norm(ls)).pow(2).mean() for ls in l_states) * 0.05
        if all_l is not None:
            loss = loss + sum(al.pow(2).mean() for al in all_l) * 0.1 + (exit_p * torch.log(exit_p.clamp_min(1e-6))).mean() * 0.05
        loss.backward()
        n_grad = sum(1 for p in net.parameters() if p.grad is not None and torch.isfinite(p.grad).all())
        n_tot = sum(1 for p in net.parameters())
        print(f"[PASS] mode={mode:14s} mhc={str(use_mhc):5s} | params={n_p/1e6:5.2f}M | lm_loaded={n_loaded:3d} | KV_diff={max_diff:.2e} | grads={n_grad}/{n_tot} | diag={net.dca_diagnostics()}")
