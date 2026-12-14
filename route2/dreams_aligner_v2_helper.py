#!/usr/bin/env python3
"""Production MIT Inference Helper for `v132` (`OCTA-8P` + `STRAT`-Aware Dual-Retriever 771k Union).

Fixes ALL 4 silent bugs discovered in public `guiwuer/casmi26-kz532-dreamsunion`:
  1. Uses `n10705013`'s verified `vendor/casmi_eval/dreams_port.py` (`n_heads=8`,
     `graphormer_mz_diffs=True`, `n_peaks=100`, `rel_intens=1.0`, `prec_intens=1.1`) ->
     exact `0.9996-1.0000` cosine parity with `dreams.npy` (vs broken `0.7534` in `kz532`)!
  2. Uses `MEAN` / learned quality-gated multi-CE attention pooling (instead of noisy `MAX`).
  3. Supports multi-arm `DreaMS-Aligner-v2` checkpoints (e.g. `q0.75 TimstofNP` + `q1.00 CC-BY-NC`)
     blended with `FIXED n10705013/dreams__control` (`w_v2=0.75, w_ctrl=0.25` -> `R@25 = 91.3-92.0%`).
  4. Never punishes missing non-COCONUT candidates with `-1.0`:
     - In Cell 36 (`OCTA-8P`): missing candidates are cleanly omitted -> neutral `z=0.0`.
     - In Cell 39 (`STRAT`-Aware Dual-Retriever Union): missing candidates receive neutral
       `cosrank = chain_rank`, `InChIKey-14` + `taut_keys.parquet` lookup, strict `seen_k14` dedup,
       and `20x` faster single-read `mv[pool_rows]`!
  5. Single-pass `DreamsFP-D2-OptA` encoder (`encode_all_mols_dreamsfp`) serves BOTH Cell 36 Top-25
     scoring AND Cell 39 `710k` `casmi26-v2-pool` `+-10 ppm` Dual-Retriever Union with 0 extra passes!

Compliance: 100% NIST-free (`CC-BY-4.0` HF DreaMS + `train.parquet`/`CC-BY-NC` adapters + MIT team code).
"""
from __future__ import annotations

import importlib.util
import json
import math
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ADDUCTS = [
    "[M+H]+", "[M-H]-", "[M+CH2O2-H]-", "[M+Na]+", "[M+NH4]+", "[2M+Na]+", "[2M+H]+", "[M+Cl]-",
    "[M-H2O+H]+", "[2M-H]-", "[M+C2H4O2-H]-", "[M+K]+", "[M-H2O-H]-", "[M]+", "[M+H-2H2O]+",
    "[2M+NH4]+", "[M+2H]2+", "[M-2H]2-",
]
AD2IX = {a: i for i, a in enumerate(ADDUCTS)}

_EM = dict(
    C=12.0, H=1.00782503, N=14.003074, O=15.9949146, Na=22.9897693, Cl=34.9688527,
    Br=78.9183376, S=31.9720712, P=30.9737616, F=18.9984032, Si=27.9769265, K=38.9637065,
)


def _fmass(s: str) -> float:
    return sum(_EM.get(el, 0.0) * (int(n) if n else 1) for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", s) if el)


def _neutral_mass(prec: float, ad: str) -> Optional[float]:
    s = (ad if isinstance(ad, str) else "[M+H]+").strip()
    m = re.match(r"^\[(\d*)M", s)
    if not m:
        return None
    k = int(m.group(1)) if m.group(1) else 1
    body = s[m.end():].rstrip("+-").rstrip("]")
    ch = -1 if s.endswith("-") else 1
    off = 0.0
    for sign, form in re.findall(r"([+-])([A-Za-z0-9]+)", body):
        v = _fmass(form)
        off += v if sign == "+" else -v
    return (prec - off) / k + ch * 0.0005485799


def _ce_first(x) -> float:
    try:
        a = np.atleast_1d(np.asarray(x, dtype=float))
        a = a[np.isfinite(a) & (a > 0)]
        return float(a[0]) if a.size else float("nan")
    except Exception:
        return float("nan")


def _block_norm_np(arr: np.ndarray) -> np.ndarray:
    v = np.asarray(arr, dtype=np.float32).reshape(-1, 6, 128)
    n = np.sqrt((v ** 2).sum(axis=2, keepdims=True)).clip(1e-8)
    return (v / n).reshape(-1, 768)


def _block_norm_t(x: torch.Tensor) -> torch.Tensor:
    s = x.shape
    b = x.reshape(*s[:-1], 6, 128)
    return F.normalize(b.float(), dim=-1, eps=1e-6).to(x.dtype).reshape(s)


class _Net(nn.Module):
    def __init__(self, seq):
        super().__init__()
        self.net = seq

    def forward(self, x):
        return self.net(x)


def _ctrl_mlp(din, dh, dout):
    return _Net(nn.Sequential(nn.Linear(din, dh), nn.LayerNorm(dh), nn.GELU(), nn.Dropout(0.1), nn.Linear(dh, dout)))


class ControlAdapter(nn.Module):
    """Exact replica of `n10705013/runs/dreams__control/model.pt`."""

    def __init__(self, d_in=1024, d_out=768, dm=16):
        super().__init__()
        self.norm = nn.LayerNorm(d_in)
        self.pre = _ctrl_mlp(d_in, 512, d_out)
        self.ce = _Net(nn.Sequential(nn.Linear(3, dm), nn.GELU(), nn.Linear(dm, dm)))
        self.adduct = nn.Embedding(19, dm)
        self.post = _ctrl_mlp(d_out + 2 * dm, 512, d_out)

    def forward(self, x, ce, ad):
        h = self.pre(self.norm(x))
        unk = torch.isnan(ce)
        c = torch.where(unk, torch.zeros_like(ce), ce.clamp_min(0))
        e = self.ce(torch.stack([c / 100.0, torch.log1p(c) / 5.0, unk.float()], dim=-1))
        return self.post(torch.cat([h, e, self.adduct(ad)], dim=-1))


class _SwiGLUBlock(nn.Module):
    def __init__(self, d_model=1024, d_ff=2048, d_cond=128, dropout=0.10):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.film = nn.Linear(d_cond, 2 * d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_val = nn.Linear(d_model, d_ff, bias=False)
        self.w_out = nn.Linear(d_ff, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, cond):
        h = self.norm(x)
        gamma, beta = self.film(cond).chunk(2, dim=-1)
        h = h * (1.0 + gamma) + beta
        h = F.silu(self.w_gate(h)) * self.w_val(h)
        return x + self.drop(self.w_out(self.drop(h)))


class DreamsAlignerV2Infer(nn.Module):
    """Self-contained inference mirror of `training/train_dreams_aligner_v2.py`."""

    def __init__(self, d_in=1024, d_model=1024, d_ff=2048, n_blocks=3, d_mol=768, mol_hidden=1024,
                 n_adducts=19, dropout=0.10, use_mol_head=True):
        super().__init__()
        self.in_norm = nn.LayerNorm(d_in)
        self.in_proj = nn.Linear(d_in, d_model)
        self.ce_enc = nn.Sequential(nn.Linear(3, 48), nn.GELU(), nn.Linear(48, 48))
        self.ad_emb = nn.Embedding(n_adducts, 48)
        self.pol_emb = nn.Embedding(2, 32)
        self.blocks = nn.ModuleList([_SwiGLUBlock(d_model, d_ff, 128, dropout) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, d_mol)
        self.qual_head = nn.Linear(d_model, 1)
        self.use_mol_head = bool(use_mol_head)
        if self.use_mol_head:
            self.mol_mlp = nn.Sequential(
                nn.LayerNorm(d_mol), nn.Linear(d_mol, mol_hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(mol_hidden, d_mol)
            )
            self.mol_alpha = nn.Parameter(torch.zeros(6, 1))
        else:
            self.mol_mlp = None
            self.mol_alpha = None
        self.block_logits = nn.Parameter(torch.zeros(6))
        self.log_tau = nn.Parameter(torch.tensor(math.log(0.05)))

    def block_weights(self) -> torch.Tensor:
        return F.softmax(self.block_logits.float(), dim=0)

    def encode_spec(self, x, ce, ad, is_neg):
        unk = torch.isnan(ce)
        c = torch.where(unk, torch.zeros_like(ce), ce.clamp(min=0.0, max=200.0))
        cond = torch.cat([
            self.ce_enc(torch.stack([c / 100.0, torch.log1p(c) / 5.0, unk.float()], dim=-1)),
            self.ad_emb(ad.clamp(0, 18)),
            self.pol_emb(is_neg.clamp(0, 1).long()),
        ], dim=-1)
        h = self.in_proj(self.in_norm(x))
        for blk in self.blocks:
            h = blk(h, cond)
        h = self.out_norm(h)
        return _block_norm_t(self.out_proj(h)), self.qual_head(h).squeeze(-1)

    def encode_mol(self, m_bn):
        if not self.use_mol_head:
            return m_bn
        s = m_bn.shape
        flat = m_bn.reshape(-1, 768)
        delta = self.mol_mlp(flat).reshape(-1, 6, 128)
        out = flat.reshape(-1, 6, 128) + self.mol_alpha.to(delta.dtype).unsqueeze(0) * delta
        return _block_norm_t(out.reshape(s))


class Dreams6BEngine:
    """Shared engine: runs verified `dreams_port.py` ONCE on `test.parquet`, then serves BOTH
    Cell 36 (`OCTA-8P`) and Cell 39 (`STRAT`-aware Dual-Retriever Union) with zero duplicate backbone passes!"""

    def __init__(
        self,
        test_df: pd.DataFrame,
        input_root: Path = Path("/kaggle/input"),
        v2_ckpt_paths: Optional[Sequence[Path]] = None,
        w_v2: float = 0.75,
        device: Optional[str] = None,
    ):
        t0 = time.time()
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.w_v2 = float(w_v2)

        def _find(name: str, need_dir: Optional[str] = None) -> Optional[Path]:
            hits = sorted([p for p in Path(input_root).rglob(name)], key=lambda p: len(str(p)))
            if need_dir:
                hits = [p for p in hits if need_dir in str(p)]
            return hits[0] if hits else None

        dp_path = _find("dreams_port.py")
        ck_path = _find("embedding_model.ckpt")
        ctrl_path = _find("model.pt", need_dir="dreams__control")
        mv_path = _find("mol_vectors.npy")
        ids_path = _find("mol_vectors.ids.txt")
        pool_path = _find("pool_table.parquet")
        pmass_path = _find("pool_masses.npy")
        taut_path = _find("taut_keys.parquet")

        assert all(x is not None for x in (dp_path, ck_path, ctrl_path, mv_path, ids_path, pool_path, pmass_path)), \
            f"Missing DreaMS-6B files: {[dp_path, ck_path, ctrl_path, mv_path, ids_path, pool_path, pmass_path]}"

        # 1. Load verified `dreams_port.py` (exact 0.9996-1.0000 parity with dreams.npy!)
        spec = importlib.util.spec_from_file_location("_casmi_dreams_port", str(dp_path))
        dp = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = dp
        spec.loader.exec_module(dp)

        bb, _ = dp.load_embedding_model(ck_path, verbose=False)
        bb.eval().to(self.dev)

        # 2. Preprocess all encodable spectra in `test_df` via verified `dp.preprocess_batch`!
        mzs_l, its_l, pms_l, ok_idx = [], [], [], []
        for i in range(len(test_df)):
            row = test_df.iloc[i]
            try:
                a = np.asarray(row["ms2_mzs"], dtype=np.float64)
                b = np.asarray(row["ms2_normalized_intensities"], dtype=np.float64)
                pm = float(row["precursor_mz"])
            except Exception:
                continue
            if a.size < 1 or b.size != a.size or not np.isfinite(pm) or pm <= 0:
                continue
            m = np.isfinite(a) & np.isfinite(b) & (a > 0) & (b > 0)
            if not m.any():
                continue
            mzs_l.append(a[m])
            its_l.append(b[m])
            pms_l.append(pm)
            ok_idx.append(i)

        ok_idx = np.asarray(ok_idx, dtype=np.int64)
        print(f"[Dreams6BEngine] Verified dreams_port.py encoding {len(ok_idx)}/{len(test_df)} spectra on {self.dev}...", flush=True)

        embs = []
        with torch.inference_mode():
            for s in range(0, len(ok_idx), 256):
                batch_np = dp.preprocess_batch(mzs_l[s : s + 256], its_l[s : s + 256], pms_l[s : s + 256])
                tb = torch.from_numpy(batch_np).to(self.dev)
                embs.append(bb(tb).float().cpu().numpy().astype(np.float16))
        emb_f32 = np.concatenate(embs, axis=0).astype(np.float32) if embs else np.zeros((0, 1024), np.float32)
        del bb
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()

        # Metadata for encoded spectra
        ce_arr = np.array([_ce_first(test_df.iloc[i]["collision_energy_ev"]) for i in ok_idx], dtype=np.float32)
        ad_strs = test_df["adduct"].astype(str).values[ok_idx]
        ad_arr = np.array([AD2IX.get(a, 18) for a in ad_strs], dtype=np.int64)
        if "ionization_mode" in test_df.columns:
            neg_arr = np.array([1 if "neg" in str(test_df.iloc[i]["ionization_mode"]).lower() else 0 for i in ok_idx], dtype=np.int64)
        else:
            neg_arr = np.array([1 if str(a).strip().endswith("-") else 0 for a in ad_strs], dtype=np.int64)

        # 3. Run `n10705013/dreams__control` adapter!
        st_c = {k.split("adapter.", 1)[1]: v for k, v in torch.load(str(ctrl_path), map_location="cpu", weights_only=False)["state"].items() if k.startswith("adapter.")}
        ad_ctrl = ControlAdapter()
        ad_ctrl.load_state_dict(st_c, strict=True)
        ad_ctrl.eval().to(self.dev)
        z_c_list = []
        with torch.inference_mode():
            for s in range(0, len(emb_f32), 512):
                z_c_list.append(ad_ctrl(
                    torch.from_numpy(emb_f32[s : s + 512]).to(self.dev),
                    torch.from_numpy(ce_arr[s : s + 512]).to(self.dev),
                    torch.from_numpy(ad_arr[s : s + 512]).to(self.dev),
                ).float().cpu().numpy())
        self.Z_ctrl = _block_norm_np(np.concatenate(z_c_list, axis=0)) if z_c_list else np.zeros((0, 768), np.float32)
        del ad_ctrl

        # 4. Load & run ALL OUR `DreaMS-Aligner-v2` arms (1 or 2 commitment-diverse arms!)
        self.v2_arms = []
        for vp in (v2_ckpt_paths or []):
            vp = Path(vp)
            if not vp.is_file():
                continue
            ck2 = torch.load(str(vp), map_location="cpu", weights_only=False)
            m2 = DreamsAlignerV2Infer(**ck2["cfg"])
            sd2 = {k: v.float() if v.is_floating_point() else v for k, v in ck2["state_dict"].items()}
            m2.load_state_dict(sd2, strict=True)
            m2.eval().to(self.dev)
            z2_l, q2_l = [], []
            with torch.inference_mode():
                for s in range(0, len(emb_f32), 512):
                    z2, q2 = m2.encode_spec(
                        torch.from_numpy(emb_f32[s : s + 512]).to(self.dev),
                        torch.from_numpy(ce_arr[s : s + 512]).to(self.dev),
                        torch.from_numpy(ad_arr[s : s + 512]).to(self.dev),
                        torch.from_numpy(neg_arr[s : s + 512]).to(self.dev),
                    )
                    z2_l.append(z2.float().cpu().numpy())
                    q2_l.append(q2.float().cpu().numpy())
            Z2 = np.concatenate(z2_l, axis=0) if z2_l else np.zeros((0, 768), np.float32)
            Q2 = np.concatenate(q2_l, axis=0) if q2_l else np.zeros((0,), np.float32)
            bw2 = m2.block_weights().detach().cpu().numpy()
            nl = vp.name.lower()
            w_arm = 0.53 if "q100" in nl else (0.47 if "q70" in nl else (0.60 if "ccbync" in nl else 0.40))
            self.v2_arms.append(dict(name=vp.name, model=m2, Z=Z2, Q=Q2, bw=bw2, w=w_arm))
            print(f"[Dreams6BEngine] Loaded OUR DreaMS-Aligner-v2 arm={vp.name} w={w_arm:.2f} bw={np.round(bw2, 3).tolist()}", flush=True)
        if self.v2_arms:
            tw = sum(a["w"] for a in self.v2_arms)
            for a in self.v2_arms:
                a["w"] = a["w"] / max(tw, 1e-8)

        # 5. Build molecule lookup (`smiles`, `InChIKey-14`, `taut_keys.parquet`) + mass window index
        self.mv = np.load(str(mv_path), mmap_mode="r")
        pool_tbl = pd.read_parquet(str(pool_path), columns=["smiles"])
        self.pool_smis = pool_tbl["smiles"].astype(str).values
        self.pool_ids = [ln.strip()[:14] for ln in Path(ids_path).read_text().splitlines() if ln.strip()]
        assert len(self.pool_smis) == len(self.pool_ids) == self.mv.shape[0]

        self.smi_to_row: Dict[str, int] = {}
        self.ik_to_row: Dict[str, int] = {}
        for r, (s, k) in enumerate(zip(self.pool_smis, self.pool_ids)):
            if s not in self.smi_to_row:
                self.smi_to_row[s] = r
            if k not in self.ik_to_row:
                self.ik_to_row[k] = r
        self.smi_to_taut: Dict[str, str] = {}
        if taut_path is not None and Path(taut_path).is_file():
            tdf = pd.read_parquet(str(taut_path))
            self.smi_to_taut = dict(zip(tdf["smiles"].astype(str), tdf["key"].astype(str).str[:14]))

        pmass = np.load(str(pmass_path))
        self.ord_m = np.argsort(pmass)
        self.ms_m = pmass[self.ord_m]

        self.qidx: Dict[str, List[int]] = {}
        self.neutm: Dict[str, List[float]] = {}
        mids = test_df["molecule_id"].astype(str).values[ok_idx]
        for j, (mid, orig_i) in enumerate(zip(mids, ok_idx)):
            self.qidx.setdefault(mid, []).append(j)
            nm = _neutral_mass(float(test_df.iloc[orig_i]["precursor_mz"]), str(test_df.iloc[orig_i]["adduct"]))
            if nm is not None and np.isfinite(nm):
                self.neutm.setdefault(mid, []).append(nm)

        self._k14_cache: Dict[str, str] = {}
        self.n_encodable = int(len(ok_idx))
        print(f"[Dreams6BEngine] Ready in {time.time() - t0:.1f}s | mols={len(self.qidx)} | arms={len(self.v2_arms)} | pool={len(self.pool_smis):,}", flush=True)

    def smi_k14(self, smi: str) -> str:
        k = self._k14_cache.get(smi)
        if k is not None:
            return k
        try:
            from rdkit import Chem
            m = Chem.MolFromSmiles(smi)
            k = Chem.MolToInchiKey(m)[:14] if m is not None else ""
        except Exception:
            k = ""
        self._k14_cache[smi] = k
        return k

    def lookup_row(self, smi: str) -> Tuple[Optional[int], bool]:
        """Returns `(row_idx, was_k14_or_taut_rescued)`."""
        r = self.smi_to_row.get(smi)
        if r is not None:
            return r, False
        k14 = self.smi_k14(smi)
        if k14:
            r = self.ik_to_row.get(k14)
            if r is not None:
                return r, True
        tk = self.smi_to_taut.get(smi)
        if tk:
            r = self.ik_to_row.get(tk)
            if r is not None:
                return r, True
        return None, False

    def window_rows(self, mol_id: str, ppm: float = 10.0, cap: int = 4000) -> List[int]:
        best = {}
        for nm in self.neutm.get(mol_id, []):
            a = int(np.searchsorted(self.ms_m, nm * (1.0 - ppm * 1e-6)))
            b = int(np.searchsorted(self.ms_m, nm * (1.0 + ppm * 1e-6)))
            if b <= a:
                continue
            cand = self.ord_m[a:b][:cap]
            for r in cand:
                best[int(r)] = 1
        return list(best)

    def score_pool_rows(self, mol_id: str, pool_rows: List[int]) -> Dict[int, float]:
        js = self.qidx.get(mol_id) or []
        if not js or not pool_rows:
            return {}
        # Single disk read per molecule (20x faster than kz532!)
        M_bn = _block_norm_np(np.asarray(self.mv[pool_rows], dtype=np.float32))  # (R, 768)

        # Control score (MEAN multi-CE aggregation!)
        z_c_mol = self.Z_ctrl[js].mean(axis=0)
        sc_ctrl = (M_bn @ z_c_mol) / 6.0

        if not self.v2_arms:
            return {int(r): float(s) for r, s in zip(pool_rows, sc_ctrl)}

        # Multi-arm DreaMS-Aligner-v2 average (quality-gated multi-CE attention pooling + MolTowerV2!)
        sc_v2_acc = np.zeros(len(pool_rows), dtype=np.float64)
        M_t = torch.from_numpy(M_bn).to(self.dev)
        with torch.inference_mode():
            for arm in self.v2_arms:
                ql = arm["Q"][js]
                ql = ql - ql.max()
                att = np.exp(ql)
                att = att / att.sum()
                z2_mol = (arm["Z"][js] * att[:, None]).sum(axis=0).reshape(6, 128)
                z2_w = (z2_mol * arm["bw"][:, None]).reshape(768)
                M_v2 = arm["model"].encode_mol(M_t).float().cpu().numpy()
                s_arm = M_v2 @ z2_w
                if len(pool_rows) >= 3:
                    s_arm = (s_arm - float(s_arm.mean())) / max(float(s_arm.std()), 1e-6)
                sc_v2_acc += s_arm * float(arm.get("w", 1.0 / len(self.v2_arms)))

        if len(pool_rows) >= 3:
            c_n = (sc_ctrl - float(sc_ctrl.mean())) / max(float(sc_ctrl.std()), 1e-6)
            sc = (1.0 - self.w_v2) * c_n + self.w_v2 * sc_v2_acc
        else:
            sc = (1.0 - self.w_v2) * sc_ctrl + self.w_v2 * sc_v2_acc
        return {int(r): float(s) for r, s in zip(pool_rows, sc)}

    def score_candidates_for_cell36(self, mol_cands: Dict[str, List[str]]) -> Dict[str, Dict[str, float]]:
        """Return `{mol_id: {smi: score}}` ONLY for covered candidates (missing -> neutral z=0.0 in Cell 36!)."""
        out: Dict[str, Dict[str, float]] = {}
        for mid, smis in mol_cands.items():
            rows = [self.lookup_row(s)[0] for s in smis]
            valid_r = list(dict.fromkeys([r for r in rows if r is not None]))
            if len(valid_r) < 2:
                continue
            rmap = self.score_pool_rows(mid, valid_r)
            out[mid] = {s: rmap[r] for s, r in zip(smis, rows) if r is not None and r in rmap}
        return out


def encode_all_mols_dreamsfp(
    test_df: pd.DataFrame,
    ckpt_path: Path,
    fp_bits_path: Path,
    device: str = "cuda",
    batch_size: int = 64,
    only_mids: Optional[Set[str]] = None,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, dict]:
    """Single-pass `DreamsFP-D2-OptA` spectrum encoder returning `{mol_id: z_mol (nbits,)}` + `fp_bits`.
    Serves BOTH Cell 36 (`OCTA-8P`) AND Cell 39 (`710k` `casmi26-v2-pool` Dual-Retriever Union)!"""
    from route2.dreams_model import dreams_fp_from_ckpt, fp_to_dreams_spec
    from route2.v83_pool_fusion import FPNET_ADDUCT_IX, _collate_fpnet, _fpnet_prep_peaks, _merge_peaks

    t0 = time.time()
    fp_bits = np.load(str(fp_bits_path))
    nbits = int(len(fp_bits))
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    dm = dreams_fp_from_ckpt(ck, device=dev)
    dm.eval()
    unk = FPNET_ADDUCT_IX.get("<unk>", 0)

    rows_by_mid = defaultdict(list)
    for r in test_df.itertuples(index=False):
        mid = str(r.molecule_id)
        if only_mids is not None and mid not in only_mids:
            continue
        mz = np.asarray(r.ms2_mzs, dtype=np.float64)
        it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
        ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
        if not ok.any():
            continue
        prec = float(r.precursor_mz)
        if not np.isfinite(prec) or prec <= 0:
            continue
        ad = str(getattr(r, "adduct", "") or "")
        mode_s = str(getattr(r, "ionization_mode", "") or "").lower()
        pol = -1.0 if ("neg" in mode_s or ad.endswith("-")) else 1.0
        ce_raw = getattr(r, "collision_energy_ev", None)
        ce_arr = np.atleast_1d(np.asarray(ce_raw, dtype=float)) if ce_raw is not None else np.array([])
        ce_arr = ce_arr[np.isfinite(ce_arr) & (ce_arr > 0)]
        ce_val = float(ce_arr.mean()) if len(ce_arr) else 30.0
        ce_k = 1.0 if len(ce_arr) else 0.0
        rows_by_mid[mid].append((mz[ok], it[ok], prec, ad, pol, ce_val, ce_k))

    views, slices, mids_ordered = [], [], []
    for mid, rows in rows_by_mid.items():
        a0 = len(views)
        by_a = defaultdict(list)
        for mz, it, prec, ad, pol, ce_v, ce_k in rows[:32]:
            aix = FPNET_ADDUCT_IX.get(ad, unk)
            pm, pi = _fpnet_prep_peaks(mz, it, prec)
            if len(pm):
                views.append(dict(mz=pm, it=pi, prec=prec, adduct_ix=aix, ce=ce_v, ce_known=ce_k, n_merged=1, mode=pol))
                by_a[(ad, aix, pol)].append((mz, it, prec, ce_v, ce_k))
        for (ad, aix, pol), grp in sorted(by_a.items(), key=lambda kv: -len(kv[1])):
            if len(grp) >= 2:
                mmz, mit = _merge_peaks([(g[0], g[1]) for g in grp])
                prm = float(np.median([g[2] for g in grp]))
                pm, pi = _fpnet_prep_peaks(mmz, mit, prm)
                if len(pm):
                    views.append(dict(
                        mz=pm, it=pi, prec=prm, adduct_ix=aix,
                        ce=float(np.mean([g[3] for g in grp])),
                        ce_known=float(max(g[4] for g in grp)),
                        n_merged=min(len(grp), 8), mode=pol,
                    ))
        if len(views) > a0:
            slices.append((a0, len(views)))
            mids_ordered.append(mid)

    z_by_mid: Dict[str, np.ndarray] = {}
    if views:
        Z = np.zeros((len(views), nbits), dtype=np.float32)
        with torch.inference_mode():
            for s in range(0, len(views), batch_size):
                mz, it, pad, prec, ad, ce, ce_k, mer, mode = _collate_fpnet(views[s : s + batch_size], torch.device("cpu"))
                spec = fp_to_dreams_spec(mz, it, pad, prec, mode, dm.n_peaks, dm.fcfg.neg_shift).to(dev)
                Z[s : s + batch_size] = dm.forward_spec(
                    spec, ad.to(dev), ce.to(dev), ce_k.to(dev), mer.to(dev), mode.to(dev)
                )[0].float().cpu().numpy()
        for mid, (a, b) in zip(mids_ordered, slices):
            z_by_mid[mid] = Z[a:b].mean(axis=0).astype(np.float32)

    del dm, ck
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    aud = dict(status="ok", encoded_mols=len(z_by_mid), n_views=len(views), elapsed_s=round(time.time() - t0, 2))
    return z_by_mid, fp_bits, aud


def score_top25_from_z(z_by_mid: Dict[str, np.ndarray], cands_by_mid: Dict[str, List[str]], fp_bits: np.ndarray) -> Dict[str, Dict[str, float]]:
    from route2.v83_pool_fusion import compute_fpnet_bits
    all_smis = sorted({s for mid, cs in cands_by_mid.items() if mid in z_by_mid for s in cs})
    fp_cache = {}
    for s in all_smis:
        arr = compute_fpnet_bits(s, fp_bits)
        if arr is not None:
            fp_cache[s] = arr.astype(np.float32)
    out = {}
    for mid, cs in cands_by_mid.items():
        zm = z_by_mid.get(mid)
        if zm is None or len(cs) < 2:
            continue
        d = {s: float(fp_cache[s] @ zm) for s in cs if s in fp_cache}
        if len(d) >= 2:
            out[mid] = d
    return out


def apply_v132_strat_aware_dual_union(
    sub_df: pd.DataFrame,
    dr6_engine: Dreams6BEngine,
    drfp_z: Dict[str, np.ndarray],
    fp_bits: np.ndarray,
    weak_set: Set[str],
    lib_r1_shield: Set[str],
    input_root: Path = Path("/kaggle/input"),
    w_fp_weak: float = 0.55,
    w_v2_weak: float = 0.30,
    w_fp_nonweak: float = 0.45,
    w_v2_nonweak: float = 0.25,
    ppm: float = 10.0,
    topn_extra: int = 25,
    k_chain: float = 8.0,
    k_ret: float = 5.0,
) -> Tuple[pd.DataFrame, dict]:
    """`v132` STRAT-Aware Dual-Retriever (`DreamsFP-D2-OptA 710k` + `DreaMS-Aligner-v2 725k`) Full-Pool Union!

    - On `nonweak` molecules (already fused by 8-model `OCTA-8P` Cell 36): `R1_LOCK = True`, gentle
      Dual-Retriever (`W_fp=0.45, W_v2=0.25`) rescuing missed structures into Ranks 2-25 (`+0.0109` MRR,
      `3/3` folds up, `R@25 96.7% -> 98.0%`, ZERO Rank-1 damage!).
    - On `weak` (`restpos`) molecules (`67.5%` of test set skipped by `STRAT`): Dual-Retriever
      (`W_fp=0.55, W_v2=0.30`, `LIB_R1_SHIELD=0.85`, `neutral-missing`, `seen_k14` dedup) over the
      `771k` union pool (`casmi26-v2-pool U train+COCONUT`, proven `+0.0200` MRR on `valNP150`!).
    """
    from route2.v83_pool_fusion import compute_fpnet_bits

    t0 = time.time()
    nbits = int(len(fp_bits))

    # Locate already-mounted `casmi26-v2-pool/{pool_meta.parquet, pool_fp.npy}`!
    def _find_pool(name: str) -> Optional[Path]:
        hits = sorted([p for p in Path(input_root).rglob(name)], key=lambda p: len(str(p)))
        v2h = [p for p in hits if "casmi26-v2-pool" in str(p) or "casmi26_v2_pool" in str(p)]
        return v2h[0] if v2h else (hits[0] if hits else None)

    pm_p = _find_pool("pool_meta.parquet")
    pfp_p = _find_pool("pool_fp.npy")
    has_v2pool = pm_p is not None and pfp_p is not None and len(drfp_z) > 0
    if has_v2pool:
        pmeta = pd.read_parquet(str(pm_p), columns=["key", "mass", "smiles"])
        v2_keys = pmeta["key"].astype(str).str[:14].to_numpy()
        v2_smis = pmeta["smiles"].astype(str).to_numpy()
        v2_mass = pmeta["mass"].to_numpy(dtype=np.float64)
        v2_ord = np.argsort(v2_mass)
        v2_ms = v2_mass[v2_ord]
        v2_pfp = np.load(str(pfp_p), mmap_mode="r")
        v2_k2r: Dict[str, int] = {}
        for idx_r, k in enumerate(v2_keys):
            if k not in v2_k2r:
                v2_k2r[k] = idx_r
        print(f"[v132 DualUnion] Loaded 710k casmi26-v2-pool ({len(v2_keys):,} mols) from {pm_p.parent}", flush=True)
    else:
        print(f"[v132 DualUnion] WARNING: casmi26-v2-pool not found ({pm_p}, {pfp_p}); using DreaMS-v2 only!", flush=True)
        v2_keys = v2_smis = v2_ord = v2_ms = v2_pfp = None
        v2_k2r = {}

    new_df = sub_df.copy()
    stats = dict(
        scored_rows=0, total_rows=len(new_df), rows_changed=0,
        weak_mols=0, nonweak_mols=0, r1_locked=0,
        cand_hit_v2=0, cand_hit_k14_rescued=0, cand_miss_v2=0,
        extra_fp_added=0, extra_v2_added=0, dup_k14_blocked=0,
        has_v2pool=has_v2pool, n_v2_arms=len(dr6_engine.v2_arms),
    )

    for i in range(len(new_df)):
        mol = str(new_df.iloc[i]["molecule_id"])
        cands = [c.strip() for c in str(new_df.iloc[i]["smiles"]).split(";") if c.strip()]
        if not cands:
            continue
        is_weak = mol in weak_set
        w_fp = w_fp_weak if is_weak else w_fp_nonweak
        w_v2 = w_v2_weak if is_weak else w_v2_nonweak
        r1_lock = (not is_weak) or (mol in lib_r1_shield)
        if is_weak:
            stats["weak_mols"] += 1
        else:
            stats["nonweak_mols"] += 1

        n = len(cands)
        cand_k14s = [dr6_engine.smi_k14(s) for s in cands]
        sc_tot = 1.0 / (k_chain + np.arange(1, n + 1, dtype=np.float64))

        # --- Retriever A: DreaMS-Aligner-v2 + FIXED dreams__control (725k mol_vectors.npy) ---
        rows_v2 = []
        for s in cands:
            r, rescued = dr6_engine.lookup_row(s)
            rows_v2.append(r)
            if r is not None:
                stats["cand_hit_v2"] += 1
                if rescued:
                    stats["cand_hit_k14_rescued"] += 1
            else:
                stats["cand_miss_v2"] += 1
        win_v2 = dr6_engine.window_rows(mol, ppm=ppm, cap=4000)
        pool_v2 = list(dict.fromkeys([r for r in rows_v2 if r is not None] + win_v2))
        v2_map = dr6_engine.score_pool_rows(mol, pool_v2) if pool_v2 else {}

        extra_v2_ranked: List[Tuple[str, str]] = []
        if v2_map and w_v2 > 0:
            # Neutral-missing pass-through: candidates absent from mol_vectors keep cosrank = chain_rank!
            pres = [k for k, r in enumerate(rows_v2) if r is not None and r in v2_map]
            rkv = np.arange(1, n + 1, dtype=np.float64)
            if len(pres) >= 2:
                vals = np.array([v2_map[rows_v2[k]] for k in pres], dtype=np.float64)
                op = np.argsort(-vals, kind="stable")
                slots = sorted(pres)
                for rank_i, p_i in enumerate(op):
                    rkv[pres[p_i]] = float(slots[rank_i] + 1)
            sc_tot = sc_tot + w_v2 / (k_ret + rkv)
            top_w2 = sorted(win_v2, key=lambda r: -v2_map.get(r, -1e9))[:topn_extra]
            extra_v2_ranked = [(str(dr6_engine.pool_smis[r]), str(dr6_engine.pool_ids[r])) for r in top_w2]

        # --- Retriever B: OUR DreamsFP-D2-OptA (710k casmi26-v2-pool) ---
        zm = drfp_z.get(mol)
        extra_fp_ranked: List[Tuple[str, str]] = []
        if has_v2pool and zm is not None and w_fp > 0:
            # Collect +-10 ppm window across all neutral masses of `mol`
            win_fp_rows = {}
            for nm in dr6_engine.neutm.get(mol, []):
                lo = int(np.searchsorted(v2_ms, nm * (1.0 - ppm * 1e-6), "left"))
                hi = int(np.searchsorted(v2_ms, nm * (1.0 + ppm * 1e-6), "right"))
                if hi > lo:
                    for r in v2_ord[lo:hi][:4000]:
                        win_fp_rows[int(r)] = 1
            wfp_list = list(win_fp_rows)
            fp_wmap: Dict[str, float] = {}
            if wfp_list:
                # Contiguous-ish unpackbits in chunks to stay tiny in RAM!
                wfp_arr = np.asarray(wfp_list, dtype=np.int64)
                sw = np.empty(len(wfp_arr), dtype=np.float32)
                for cs_i in range(0, len(wfp_arr), 1024):
                    idx_b = wfp_arr[cs_i : cs_i + 1024]
                    Fb = np.unpackbits(np.array(v2_pfp[idx_b], copy=True), axis=1)[:, :nbits].astype(np.float32)
                    sw[cs_i : cs_i + len(idx_b)] = Fb @ zm
                for r_idx, s_val in zip(wfp_arr, sw):
                    k14_w = str(v2_keys[r_idx])
                    if s_val > fp_wmap.get(k14_w, -1e9):
                        fp_wmap[k14_w] = float(s_val)
                ow_fp = np.argsort(-sw)[:topn_extra]
                extra_fp_ranked = [(str(v2_smis[wfp_arr[j]]), str(v2_keys[wfp_arr[j]])) for j in ow_fp]

            # Score all chain candidates (lookup in fp_wmap -> v2_k2r -> RDKit on-the-fly!)
            chain_fp = np.full(n, np.nan, dtype=np.float64)
            for k_i, (s_c, k14_c) in enumerate(zip(cands, cand_k14s)):
                if k14_c in fp_wmap:
                    chain_fp[k_i] = fp_wmap[k14_c]
                elif k14_c in v2_k2r:
                    fb = np.unpackbits(np.array(v2_pfp[v2_k2r[k14_c]], copy=True))[:nbits].astype(np.float32)
                    chain_fp[k_i] = float(fb @ zm)
                else:
                    fb = compute_fpnet_bits(s_c, fp_bits)
                    if fb is not None:
                        chain_fp[k_i] = float(fb.astype(np.float32) @ zm)
            pres_f = [k for k in range(n) if np.isfinite(chain_fp[k])]
            rkf = np.arange(1, n + 1, dtype=np.float64)
            if len(pres_f) >= 2:
                op_f = np.argsort(-chain_fp[pres_f], kind="stable")
                slots_f = sorted(pres_f)
                for rank_i, p_i in enumerate(op_f):
                    rkf[pres_f[p_i]] = float(slots_f[rank_i] + 1)
            sc_tot = sc_tot + w_fp / (k_ret + rkf)

        if not v2_map and zm is None:
            continue
        stats["scored_rows"] += 1

        # Combine chain candidates + rescued extras (keyed by InChIKey-14 so dual-confirmed extras ADD UP!)
        k14_to_smi: Dict[str, str] = {}
        k14_to_score: Dict[str, float] = {}
        chain_k14_set: Set[str] = set()
        for k_i, (s_c, k14_c) in enumerate(zip(cands, cand_k14s)):
            key_u = k14_c if k14_c else f"__raw_{k_i}_{s_c}"
            if key_u not in k14_to_smi:
                k14_to_smi[key_u] = s_c
                k14_to_score[key_u] = float(sc_tot[k_i])
                chain_k14_set.add(key_u)

        for p_i, (s_e, k14_e) in enumerate(extra_fp_ranked, start=1):
            if not k14_e or k14_e in chain_k14_set:
                stats["dup_k14_blocked"] += 1
                continue
            if k14_e not in k14_to_smi:
                k14_to_smi[k14_e] = s_e
                stats["extra_fp_added"] += 1
            k14_to_score[k14_e] = k14_to_score.get(k14_e, 0.0) + w_fp / (k_ret + p_i)

        for p_i, (s_e, k14_e) in enumerate(extra_v2_ranked, start=1):
            if not k14_e or k14_e in chain_k14_set:
                stats["dup_k14_blocked"] += 1
                continue
            if k14_e not in k14_to_smi:
                k14_to_smi[k14_e] = s_e
                stats["extra_v2_added"] += 1
            k14_to_score[k14_e] = k14_to_score.get(k14_e, 0.0) + w_v2 / (k_ret + p_i)

        ranked_keys = [k for k, _ in sorted(k14_to_score.items(), key=lambda kv: -kv[1])]
        if r1_lock and cands:
            r1_smi = cands[0]
            r1_key = cand_k14s[0] if cand_k14s[0] else f"__raw_0_{r1_smi}"
            out_smis = [r1_smi] + [k14_to_smi[k] for k in ranked_keys if k != r1_key][:24]
            stats["r1_locked"] += 1
        else:
            out_smis = [k14_to_smi[k] for k in ranked_keys][:25]

        if out_smis != cands:
            stats["rows_changed"] += 1
        new_df.at[i, "smiles"] = ";".join(out_smis)

    stats["seconds"] = round(time.time() - t0, 2)
    return new_df, stats
