"""SMILES decoder used for (a) unconditional LM pretraining and (b) the spectrum->SMILES model.

Self-contained (torch only) so it can be pasted verbatim into the Kaggle notebooks.

Design notes
------------
* Pre-LN GPT blocks, causal self-attention through F.scaled_dot_product_attention(is_causal=True) so the
  flash kernel is used. Sequences are RIGHT-padded, so no key-padding mask is needed: with a causal mask a real
  token never attends to a later (pad) position, and pad positions are ignored by the loss.
* Optional cross-attention (for the spectrum encoder memory) is created with `cross_attention=True`. It is
  tanh-gated with the gate initialised to 0 (Flamingo-style), so a model initialised from LM weights behaves
  exactly like the pretrained LM at the start of fine-tuning. Load LM weights with `strict=False`; only the
  cross-attention parameters are then missing.
"""
import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DecoderConfig:
    vocab_size: int = 300
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 8
    ff_mult: float = 2.0          # hidden = ff_mult * d_model (for swiglu: 2/3 of that per branch, rounded to 64)
    mlp: str = "gelu"             # "gelu" | "swiglu"
    pos: str = "learned"          # "learned" | "rope"
    dropout: float = 0.1
    max_len: int = 160
    pad_id: int = 0
    cross_attention: bool = False

    def to_dict(self):
        return asdict(self)


def _rope_cache(T, hd, device, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, hd, 2, device=device, dtype=torch.float32) / hd))
    f = torch.outer(torch.arange(T, device=device, dtype=torch.float32), inv)
    return f.cos()[None, None], f.sin()[None, None]  # (1,1,T,hd/2)


def _apply_rope(x, cos, sin):
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class SelfAttention(nn.Module):
    def __init__(self, c: DecoderConfig):
        super().__init__()
        self.h, self.drop = c.n_heads, c.dropout
        self.qkv = nn.Linear(c.d_model, 3 * c.d_model, bias=False)
        self.proj = nn.Linear(c.d_model, c.d_model, bias=False)
        self.proj._residual = True

    def forward(self, x, rope=None, kv_cache=None):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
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


class CrossAttention(nn.Module):
    def __init__(self, c: DecoderConfig):
        super().__init__()
        self.h, self.drop = c.n_heads, c.dropout
        self.q = nn.Linear(c.d_model, c.d_model, bias=False)
        self.kv = nn.Linear(c.d_model, 2 * c.d_model, bias=False)
        self.proj = nn.Linear(c.d_model, c.d_model, bias=False)
        self.proj._residual = True

    def proj_kv(self, mem):
        B, S, D = mem.shape
        kv = self.kv(mem).view(B, S, 2, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        k = F.layer_norm(k.float(), (k.shape[-1],)).to(v.dtype)
        return torch.stack([k, v], dim=0)

    def forward(self, x, mem, mem_pad=None, mem_kv=None):
        B, T, D = x.shape
        q = self.q(x).view(B, T, self.h, D // self.h).transpose(1, 2)
        k, v = mem_kv if mem_kv is not None else self.proj_kv(mem)
        q = F.layer_norm(q.float(), (q.shape[-1],)).to(k.dtype)
        if mem_pad is not None:
            mask = torch.zeros((B, 1, 1, mem_pad.shape[1]), dtype=q.dtype, device=q.device).masked_fill(mem_pad[:, None, None, :], -1e4)
        else:
            mask = None
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.drop if self.training else 0.0)
        return self.proj(y.transpose(1, 2).reshape(B, T, D))


class MLP(nn.Module):
    def __init__(self, c: DecoderConfig):
        super().__init__()
        self.kind = c.mlp
        if c.mlp == "swiglu":
            hid = int(round(c.ff_mult * c.d_model * 2 / 3 / 64)) * 64
            self.fc = nn.Linear(c.d_model, 2 * hid, bias=False)
        else:
            hid = int(c.ff_mult * c.d_model)
            self.fc = nn.Linear(c.d_model, hid, bias=False)
        self.out = nn.Linear(hid, c.d_model, bias=False)
        self.out._residual = True
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x):
        h = self.fc(x)
        if self.kind == "swiglu":
            a, b = h.chunk(2, dim=-1)
            if h.dtype == torch.float16:
                h = (F.silu(a.float()) * b.float()).clamp(-3e4, 3e4).to(h.dtype)
            else:
                h = F.silu(a) * b
        else:
            h = F.gelu(h)
        return self.drop(self.out(h))


class Block(nn.Module):
    def __init__(self, c: DecoderConfig):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(c.d_model), SelfAttention(c)
        self.ln2, self.mlp = nn.LayerNorm(c.d_model), MLP(c)
        self.drop = nn.Dropout(c.dropout)
        if c.cross_attention:
            self.ln_x, self.xattn = nn.LayerNorm(c.d_model), CrossAttention(c)
            self.x_gate = nn.Parameter(torch.full((1,), 0.25))

    def forward(self, x, rope=None, mem=None, mem_pad=None, kv_cache=None, mem_kv=None):
        x = x + self.drop(self.attn(self.ln1(x), rope, kv_cache=kv_cache))
        if (mem is not None or mem_kv is not None) and hasattr(self, "xattn"):
            x = x + torch.tanh(self.x_gate) * self.drop(self.xattn(self.ln_x(x), mem, mem_pad, mem_kv=mem_kv))
        return x + self.mlp(self.ln2(x))


class SmilesDecoder(nn.Module):
    def __init__(self, c: DecoderConfig):
        super().__init__()
        assert c.d_model % c.n_heads == 0
        self.cfg = c
        self.tok_emb = nn.Embedding(c.vocab_size, c.d_model)
        if c.pos == "learned":
            self.pos_emb = nn.Embedding(c.max_len, c.d_model)
        self.drop = nn.Dropout(c.dropout)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layers)])
        self.ln_f = nn.LayerNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying
        self.apply(self._init)
        for m in self.modules():
            if getattr(m, "_residual", False):
                nn.init.normal_(m.weight, std=0.02 / math.sqrt(2 * c.n_layers))
        if c.cross_attention:
            for b in self.blocks:
                nn.init.normal_(b.xattn.q.weight, std=1.0 / math.sqrt(c.d_model))
                nn.init.normal_(b.xattn.kv.weight, std=1.0 / math.sqrt(c.d_model))
                nn.init.normal_(b.xattn.proj.weight, std=0.015)
        self._rope = None

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def _rope_for(self, T, device):
        hd = self.cfg.d_model // self.cfg.n_heads
        if self._rope is None or self._rope[0].shape[2] < T or self._rope[0].device != device:
            self._rope = _rope_cache(max(T, self.cfg.max_len), hd, device)
        return self._rope[0][:, :, :T], self._rope[1][:, :, :T]

    def forward(self, tokens, mem=None, mem_pad=None):
        """tokens: (B,T) right-padded ids starting with BOS -> logits (B,T,V)."""
        B, T = tokens.shape
        x = self.tok_emb(tokens)
        rope = None
        if self.cfg.pos == "learned":
            x = x + self.pos_emb(torch.arange(T, device=tokens.device))[None]
        else:
            rope = self._rope_for(T, tokens.device)
        x = self.drop(x)
        for b in self.blocks:
            x = b(x, rope, mem, mem_pad)
        return self.head(self.ln_f(x))

    def precompute_mem_kv(self, mem, num_samples: int = 1):
        """Precompute cross-attention (K, V) per layer once per spectrum before expanding across num_samples."""
        if mem is None or not self.cfg.cross_attention:
            return None
        kvs = []
        for b in self.blocks:
            k, v = b.xattn.proj_kv(mem)
            if num_samples > 1:
                k = k.repeat_interleave(num_samples, dim=0)
                v = v.repeat_interleave(num_samples, dim=0)
            kvs.append((k, v))
        return kvs

    def forward_step(self, tok_1, pos_idx: int, kv_caches, mem=None, mem_pad=None, mem_kvs=None):
        """Single-token KV-cached decoding step at position `pos_idx`. tok_1: (B, 1)."""
        x = self.tok_emb(tok_1)
        rope = None
        if self.cfg.pos == "learned":
            x = x + self.pos_emb(torch.full((1, 1), pos_idx, dtype=torch.long, device=tok_1.device))
        else:
            cos, sin = self._rope_for(pos_idx + 1, tok_1.device)
            rope = (cos[:, :, pos_idx:pos_idx + 1], sin[:, :, pos_idx:pos_idx + 1])
        for i, b in enumerate(self.blocks):
            mk = mem_kvs[i] if mem_kvs is not None else None
            x = b(x, rope, mem, mem_pad, kv_cache=kv_caches[i], mem_kv=mk)
        return self.head(self.ln_f(x))[:, 0, :]

    @torch.no_grad()
    def sample(self, n, bos_id, eos_id, temperature=1.0, max_len=None, mem=None, mem_pad=None):
        """KV-cached ancestral sampling. Returns list of token-id lists (without BOS/EOS)."""
        was = self.training
        self.eval()
        dev = self.tok_emb.weight.device
        max_len = max_len or self.cfg.max_len - 1
        seq = torch.full((n, 1), bos_id, dtype=torch.long, device=dev)
        done = torch.zeros(n, dtype=torch.bool, device=dev)
        kv_caches = [[None, None] for _ in range(len(self.blocks))]
        mem_kvs = self.precompute_mem_kv(mem) if mem is not None else None
        for step in range(max_len):
            logits = self.forward_step(seq[:, -1:], step, kv_caches, mem=mem, mem_pad=mem_pad, mem_kvs=mem_kvs).float() / temperature
            nxt = torch.multinomial(torch.softmax(logits, -1), 1).squeeze(1)
            nxt = torch.where(done, torch.full_like(nxt, self.cfg.pad_id), nxt)
            seq = torch.cat([seq, nxt[:, None]], 1)
            done |= nxt == eos_id
            if bool(done.all()):
                break
        self.train(was)
        out = []
        for row in seq[:, 1:].tolist():
            r = []
            for t in row:
                if t == eos_id or t == self.cfg.pad_id:
                    break
                r.append(t)
            out.append(r)
        return out


def count_params(m):
    return sum(p.numel() for p in m.parameters())

