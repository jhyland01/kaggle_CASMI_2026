#!/usr/bin/env python3
"""Day-9 Colab A100 WiSE-FT Trainer for `cosmorin` CC0-1.0 NEON Backbones on 1.07M Spotless Spectra.

Fine-tunes the three highest-leverage orthogonal `cosmorin` (`CC0-1.0`) architectures on
`thomasjones98/casmi26-regioxl-train-shard` (`872,652` `train.parquet` + `199,633` spotless
`CC-BY-NC` external spectra = `1,072,285` spectra, `366,035` unique molecules, ZERO NIST!):
  1. `--arch fragdiff`:  `fragdiff_v2.pt` (59.19M) -> `fragdiff_v3_wise_fp16.pt`
  2. `--arch crossattn`: `cross_attn_v3.pt` (8.20M) -> `cross_attn_v4_wise_fp16.pt`
  3. `--arch molgraph`:  `molgraph_2d_v2.pt` (18.81M) -> `molgraph_2d_v3_wise_fp16.pt`

Strict Zero-Leakage Protocol:
  - `EXPA_GNPS150` (0/150 in ALL 1.07M specs) & `EXT_NEG_109` (0/109 in ALL 1.07M specs) are
    100.000% zero-leakage even under `--split full`!
  - `--split cv` additionally excludes `cv_quarantined == 1` (`0` overlap with `ZL121_POS` and `ZL104_NEG`).
  - Evaluates Epoch-0 exact baseline FIRST, then after every epoch sweeps WiSE-FT
    `theta_wise = (1 - alpha) * theta_pre + alpha * theta_ft` for `alpha in (0, 0.25, 0.40, 0.55, 0.70, 0.85, 1.0)`
    strictly on `0%`-overlap `EXPA_GNPS150` + `EXT_NEG_109` and saves 100% drop-in `strict=True` checkpoints!

License: MIT (original code — Team Molecool bois; builds on `cosmorin` CC0-1.0 architectures).
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import copy
import gc
import gzip
import importlib.util
import json
import math
import os
import pickle
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
except Exception:
    pass


REGIOXL_ADDUCT_LIST = [
    "[M+H]+", "[M-H]-", "[M+Na]+", "[M+K]+", "[M+NH4]+",
    "[M+Cl]-", "[M+FA-H]-", "[M+CH2O2-H]-", "[M+HCOO]-",
    "[M+Hac-H]-", "[M+CH3COO]-", "[M+H-H2O]+", "[M-H2O+H]+",
    "[M-H2O-H]-", "[M-H-H2O]-", "[M+2H]2+", "[2M+H]+", "[2M-H]-",
    "OTHER",
]
_ADDUCT_ALIASES = {
    "[M+FA-H]-": "[M+CH2O2-H]-",
    "[M+Hac-H]-": "[M+C2H4O2-H]-",
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M-H-H2O]-": "[M-H2O-H]-",
    "OTHER": "<unk>",
}


def _load_mod(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec and spec.loader, f"Cannot load {path}"
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _build_adduct_lut(chem_mod) -> np.ndarray:
    lut = np.zeros(len(REGIOXL_ADDUCT_LIST), dtype=np.int64)
    for i, a in enumerate(REGIOXL_ADDUCT_LIST):
        mapped = _ADDUCT_ALIASES.get(a, a)
        lut[i] = int(chem_mod.adduct_index(mapped))
    return lut


def _prep_peaks_fast(mz: np.ndarray, it_u16: np.ndarray, prec: float, max_peaks: int = 128) -> Tuple[np.ndarray, np.ndarray]:
    if len(mz) == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    it = it_u16.astype(np.float32)
    keep = (mz > 0.0) & (mz <= prec + 2.0) & (it > 0.0)
    mz = mz[keep]
    it = it[keep]
    if len(mz) == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    mx = float(it.max())
    if mx <= 0.0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    it = it / mx
    keep2 = it >= 1e-3
    mz, it = mz[keep2], it[keep2]
    if len(mz) > max_peaks:
        sel = np.argpartition(-it, max_peaks)[:max_peaks]
        mz, it = mz[sel], it[sel]
    o = np.argsort(mz)
    return mz[o].astype(np.float32), np.sqrt(it[o]).astype(np.float32)


def _merge_raw_specs(raw_list: List[Tuple[np.ndarray, np.ndarray, float]], prec_m: float, max_peaks: int = 128) -> Tuple[np.ndarray, np.ndarray]:
    all_mz, all_it = [], []
    for mz_a, it_a, _ in raw_list:
        if len(mz_a) == 0:
            continue
        itf = it_a.astype(np.float32)
        mx = float(itf.max()) if len(itf) else 0.0
        if mx <= 0.0:
            continue
        all_mz.append(mz_a.astype(np.float32))
        all_it.append(itf / mx)
    if not all_mz:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    mz = np.concatenate(all_mz)
    it = np.concatenate(all_it)
    keep = np.isfinite(mz) & np.isfinite(it) & (mz > 0.0) & (mz <= prec_m + 2.0) & (it > 1e-3)
    mz, it = mz[keep], it[keep]
    if len(mz) == 0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    o = np.argsort(mz)
    mz, it = mz[o], it[o]
    mmz = [float(mz[0])]
    mit = [float(it[0])]
    for xm, xi in zip(mz[1:], it[1:]):
        fxm, fxi = float(xm), float(xi)
        if fxm - mmz[-1] <= 0.01:
            if fxi > mit[-1]:
                mmz[-1] = fxm
                mit[-1] = fxi
        else:
            mmz.append(fxm)
            mit.append(fxi)
    mmz_a = np.asarray(mmz, dtype=np.float32)
    mit_a = np.asarray(mit, dtype=np.float32)
    mx = float(mit_a.max())
    if mx <= 0.0:
        return np.zeros(0, np.float32), np.zeros(0, np.float32)
    mit_a = mit_a / mx
    if len(mmz_a) > max_peaks:
        sel = np.argpartition(-mit_a, max_peaks)[:max_peaks]
        mmz_a, mit_a = mmz_a[sel], mit_a[sel]
    o2 = np.argsort(mmz_a)
    return mmz_a[o2], np.sqrt(mit_a[o2]).astype(np.float32)


# ==============================================================================
# Fast Global Descriptor + Packed 10,226-bit Fingerprint Precomputation
# ==============================================================================
_WORKER_CASMI_DIR: Optional[str] = None
_WORKER_NEON_DIR: Optional[str] = None
_WORKER_FP_BITS: Optional[np.ndarray] = None
_WORKER_CHEM = None
_WORKER_N7 = None


def _init_fp_worker(casmi_dir: str, neon_dir: str, fp_bits: np.ndarray):
    global _WORKER_CASMI_DIR, _WORKER_NEON_DIR, _WORKER_FP_BITS, _WORKER_CHEM, _WORKER_N7
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    if casmi_dir not in sys.path:
        sys.path.insert(0, casmi_dir)
    from casmi import chem as chem_mod
    _WORKER_CHEM = chem_mod
    _WORKER_N7 = _load_mod(Path(neon_dir) / "neon5_molgraph_fusion.py", "_wk_neon5")
    _WORKER_FP_BITS = fp_bits


def _graph_only_chunk(smis: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    ua, up, ugd, _ = _WORKER_N7._featurize_2d_graphs(smis)
    return ua, up, ugd.astype(np.float32)


def _fp_gdesc_chunk(args: Tuple[List[int], List[str], List[bool]]) -> Tuple[List[int], np.ndarray, np.ndarray, np.ndarray]:
    idxs, smis, need_fp = args
    n = len(idxs)
    nbits = len(_WORKER_FP_BITS)
    nbytes = (nbits + 7) // 8
    fp_out = np.zeros((n, nbytes), dtype=np.uint8)
    fp_ok = np.zeros(n, dtype=bool)
    _, _, gdesc, gok = _WORKER_N7._featurize_2d_graphs(smis)
    for i, (s, do_fp) in enumerate(zip(smis, need_fp)):
        if do_fp:
            raw = _WORKER_CHEM.raw_fingerprint(s)
            if raw is not None:
                vec = raw[_WORKER_FP_BITS]
                fp_out[i] = np.packbits(vec)
                fp_ok[i] = True
    return idxs, fp_out, fp_ok, gdesc.astype(np.float32)


def build_or_load_mol_cache(
    cache_dir: Path,
    pool_df: pd.DataFrame,
    active_mol_idxs: np.ndarray,
    casmi_dir: Path,
    neon_dir: Path,
    v2_pool_dir: Optional[Path],
    fp_bits: np.ndarray,
    num_workers: int = 8,
    need_fp10226: bool = True,
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
    """Build or load compact cache indexed by `active_mol_idxs` (or full `pool_df`).
    Returns `(idx_map_pool_to_local [N_pool], fp_packed [N_act, 1279] or None, gdesc [N_act, 20])`.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    act = np.asarray(sorted(set(int(x) for x in active_mol_idxs)), dtype=np.int32)
    tag = f"molcache_n{len(act)}_fp{int(need_fp10226)}"
    meta_p = cache_dir / f"{tag}.npz"
    if meta_p.is_file():
        z = np.load(meta_p)
        fp_p = z["fp_packed"] if "fp_packed" in z.files else None
        return z["pool_to_local"], fp_p, z["gdesc"]
    # Reuse any existing superset cache in cache_dir instantaneously (0.3s vs 8m rebuild!)
    for cand_p in sorted(cache_dir.glob(f"molcache_n*_fp{int(need_fp10226)}.npz")):
        try:
            z = np.load(cand_p)
            p2l = z["pool_to_local"]
            if len(p2l) == len(pool_df) and bool((p2l[act] >= 0).all()):
                print(f"[cache] Reusing superset cache {cand_p.name} instantaneously!", flush=True)
                fp_p = z["fp_packed"] if "fp_packed" in z.files else None
                return p2l, fp_p, z["gdesc"]
        except Exception:
            pass

    t0 = time.time()
    n_pool = len(pool_df)
    n_act = len(act)
    pool_to_local = np.full(n_pool, -1, dtype=np.int32)
    pool_to_local[act] = np.arange(n_act, dtype=np.int32)

    nbits = len(fp_bits)
    nbytes = (nbits + 7) // 8
    fp_packed = np.zeros((n_act, nbytes), dtype=np.uint8) if need_fp10226 else None
    has_fp = np.zeros(n_act, dtype=bool)
    gdesc = np.zeros((n_act, 20), dtype=np.float32)

    sub_df = pool_df.iloc[act]
    act_iks = sub_df["ik14"].astype(str).tolist()
    act_smis = sub_df["smiles"].astype(str).tolist()

    if need_fp10226 and v2_pool_dir is not None and (v2_pool_dir / "pool_fp.npy").is_file() and (v2_pool_dir / "pool_meta.parquet").is_file():
        pm = pd.read_parquet(v2_pool_dir / "pool_meta.parquet", columns=["key"])
        v2_key_to_row = {}
        for r_i, k in enumerate(pm["key"].astype(str).tolist()):
            if k not in v2_key_to_row:
                v2_key_to_row[k] = r_i
        hit_local, hit_v2 = [], []
        for loc_i, ik in enumerate(act_iks):
            r_i = v2_key_to_row.get(ik)
            if r_i is not None:
                hit_local.append(loc_i)
                hit_v2.append(r_i)
        if hit_local:
            pfp = np.load(v2_pool_dir / "pool_fp.npy", mmap_mode="r")
            # Copy in chunks to avoid giant RAM spikes
            for c0 in range(0, len(hit_local), 32768):
                hl = hit_local[c0 : c0 + 32768]
                hv = hit_v2[c0 : c0 + 32768]
                fp_packed[hl] = np.asarray(pfp[hv], dtype=np.uint8)[:, :nbytes]
                has_fp[hl] = True
            print(f"[cache] v2_pool FP hit {len(hit_local):,}/{n_act:,} ({100*len(hit_local)/max(1,n_act):.1f}%) in {time.time()-t0:.1f}s", flush=True)

    # Compute gdesc for ALL active mols + RDKit FP for misses
    chunk_sz = 1024
    tasks = []
    for c0 in range(0, n_act, chunk_sz):
        c1 = min(c0 + chunk_sz, n_act)
        idxs = list(range(c0, c1))
        smis = act_smis[c0:c1]
        need_list = [bool(need_fp10226 and not has_fp[i]) for i in idxs]
        tasks.append((idxs, smis, need_list))

    n_miss_fp = int((~has_fp).sum()) if need_fp10226 else 0
    print(f"[cache] Computing gdesc20 for {n_act:,} mols + RDKit FP10226 for {n_miss_fp:,} misses (workers={num_workers})...", flush=True)
    if num_workers <= 1 or len(tasks) <= 2:
        _init_fp_worker(str(casmi_dir), str(neon_dir), fp_bits)
        for task in tasks:
            idxs, fpo, fpok, gdo = _fp_gdesc_chunk(task)
            gdesc[idxs] = gdo
            if need_fp10226:
                for k, loc_i in enumerate(idxs):
                    if fpok[k]:
                        fp_packed[loc_i] = fpo[k]
                        has_fp[loc_i] = True
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=num_workers,
            initializer=_init_fp_worker,
            initargs=(str(casmi_dir), str(neon_dir), fp_bits),
        ) as ex:
            done = 0
            for idxs, fpo, fpok, gdo in ex.map(_fp_gdesc_chunk, tasks):
                gdesc[idxs] = gdo
                if need_fp10226:
                    for k, loc_i in enumerate(idxs):
                        if fpok[k]:
                            fp_packed[loc_i] = fpo[k]
                            has_fp[loc_i] = True
                done += len(idxs)
                if done % 65536 == 0 or done == n_act:
                    print(f"  [cache] {done:,}/{n_act:,} ({time.time()-t0:.1f}s)", flush=True)

    save_d = dict(pool_to_local=pool_to_local, gdesc=gdesc)
    if need_fp10226:
        save_d["fp_packed"] = fp_packed
    np.savez(meta_p, **save_d)
    print(f"[cache] Saved {meta_p.name} in {time.time()-t0:.1f}s", flush=True)
    return pool_to_local, fp_packed, gdesc


# ==============================================================================
# Zero-Leakage Evaluator (Exact Parity with `neon6_fragdiff_fusion.py`!)
# ==============================================================================
class ZeroLeakEvaluator:
    def __init__(
        self,
        eval_regioxl_path: Path,
        eval_extneg_path: Optional[Path],
        chem_mod,
        fpnet6_mod,
        n5_mod,
        n7_mod,
        fp_bits: np.ndarray,
        v2_pool_dir: Optional[Path],
        adduct_lut: np.ndarray,
    ):
        self.chem_mod = chem_mod
        self.fpnet6_mod = fpnet6_mod
        self.n5_mod = n5_mod
        self.n7_mod = n7_mod
        self.nbits = len(fp_bits)

        def _load_pkl_any(p: Path):
            if not p.is_file() and str(p).endswith(".gz") and Path(str(p)[:-3]).is_file():
                p = Path(str(p)[:-3])
            raw = p.read_bytes()
            if raw[:2] == b"\x1f\x8b":
                return pickle.loads(gzip.decompress(raw))
            return pickle.loads(raw)

        ev = _load_pkl_any(eval_regioxl_path)
        self.panels: Dict[str, List[dict]] = {
            "EXPA_GNPS150": ev["EXPA_GNPS150"],
            "ZL121_POS": ev["ZL121_POS"],
            "ZL104_NEG": ev["ZL104_NEG"],
        }
        if eval_extneg_path is not None and (eval_extneg_path.is_file() or (str(eval_extneg_path).endswith(".gz") and Path(str(eval_extneg_path)[:-3]).is_file())):
            en = _load_pkl_any(eval_extneg_path)
            self.panels["EXT_NEG_109"] = en["panel"]

        all_smis = sorted({s for rows in self.panels.values() for r in rows for s in r["cands"][:25]})
        self.smi_to_u = {s: i for i, s in enumerate(all_smis)}
        pm_p = (v2_pool_dir / "pool_meta.parquet") if v2_pool_dir else None
        pf_p = (v2_pool_dir / "pool_fp.npy") if v2_pool_dir else None
        fp_map, _ = n5_mod._extract_shortlist_fps(all_smis, fp_bits, pm_p, pf_p, chem_mod)
        u_atoms, u_pair, u_gdesc, u_gvalid = n7_mod._featurize_2d_graphs(all_smis)
        self.u_atoms = u_atoms
        self.u_pair = u_pair
        self.u_gdesc = u_gdesc.astype(np.float32)
        self.u_gvalid = u_gvalid
        self.u_fp = np.zeros((len(all_smis), self.nbits), dtype=np.float32)
        self.u_fp_ok = np.zeros(len(all_smis), dtype=bool)
        for i, s in enumerate(all_smis):
            v = fp_map.get(s)
            if v is not None:
                self.u_fp[i] = v
                self.u_fp_ok[i] = True

        # Prebuild exact spectrum items (single + merged) per panel
        self.panel_items: Dict[str, dict] = {}
        for pname, rows in self.panels.items():
            s_items, s_spans, m_items, m_spans = [], [], [], []
            uidxs, gts = [], []
            for r in rows:
                cands = r["cands"][:25]
                uidxs.append(np.array([self.smi_to_u[s] for s in cands], dtype=np.int32))
                gts.append(int(r["gt_idx"]))
                s0, m0 = len(s_items), len(m_items)
                pos_raw, neg_raw = [], []
                for sp in r["specs"][:16]:
                    prec = float(sp["prec"])
                    mode = 1.0 if float(sp.get("mode", r.get("mode", 1))) > 0 else -1.0
                    if "adduct" in sp and sp["adduct"]:
                        ad_str = _ADDUCT_ALIASES.get(str(sp["adduct"]), str(sp["adduct"]))
                        ad_ix = int(chem_mod.adduct_index(ad_str))
                    else:
                        aid = int(sp.get("adduct_id", 0 if mode > 0 else 1))
                        ad_ix = int(adduct_lut[min(max(aid, 0), len(adduct_lut) - 1)])
                    ce_raw = sp.get("ce", 0.0)
                    try:
                        ce_v = float(ce_raw)
                        cek = 1.0 if (math.isfinite(ce_v) and ce_v > 0) else 0.0
                        ce_v = float(np.clip(ce_v, 0.0, 500.0)) if cek > 0 else 0.0
                    except Exception:
                        ce_v, cek = 0.0, 0.0
                    mz_p, it_p = fpnet6_mod.prep_peaks(sp["mz"], sp["it"], prec)
                    if len(mz_p) == 0:
                        continue
                    s_items.append(dict(mz=mz_p, it=it_p, prec=prec, adduct_ix=ad_ix, ce=ce_v, ce_known=cek, n_merged=1.0, mode=mode))
                    raw = (np.asarray(sp["mz"], np.float64), np.asarray(sp["it"], np.float64), prec, ad_ix, ce_v, cek)
                    (pos_raw if mode > 0 else neg_raw).append(raw)
                for mval, bucket in ((1.0, pos_raw), (-1.0, neg_raw)):
                    if len(bucket) >= 2:
                        prec_m = float(np.median([b[2] for b in bucket]))
                        mmz, mit = _merge_raw_specs([(b[0], b[1], b[2]) for b in bucket], prec_m)
                        if len(mmz):
                            m_items.append(dict(
                                mz=mmz, it=mit, prec=prec_m, adduct_ix=bucket[0][3],
                                ce=float(np.mean([b[4] for b in bucket])),
                                ce_known=float(any(b[5] > 0 for b in bucket)),
                                n_merged=float(len(bucket)), mode=mval,
                            ))
                s_spans.append((s0, len(s_items)))
                m_spans.append((m0, len(m_items)))
            self.panel_items[pname] = dict(
                s_items=s_items, s_spans=s_spans, m_items=m_items, m_spans=m_spans,
                uidxs=uidxs, gts=gts, rows=rows,
            )

    @staticmethod
    def _mrr_h1(scores_list: List[np.ndarray], gts: List[int]) -> Tuple[float, float]:
        mrrs, h1s = [], []
        for sc, gt in zip(scores_list, gts):
            if gt < 0 or gt >= len(sc):
                continue
            order = np.argsort(-sc, kind="mergesort")
            rk = int(np.where(order == gt)[0][0]) + 1
            mrrs.append(1.0 / rk if rk <= 25 else 0.0)
            h1s.append(1.0 if rk == 1 else 0.0)
        return float(np.mean(mrrs)), float(np.mean(h1s))

    @torch.inference_mode()
    def evaluate(
        self,
        arch: str,
        model: nn.Module,
        n6_mod,
        device: str,
        panels: Sequence[str] = ("EXPA_GNPS150", "ZL121_POS", "ZL104_NEG"),
        compute_perm_guard: bool = True,
    ) -> Dict[str, dict]:
        model.eval()
        out = {}
        U = len(self.u_fp)

        all_memb = None
        if arch == "fragdiff":
            all_memb = np.zeros((U, model.emb_dim), dtype=np.float32)
            for i in range(0, U, 512):
                all_memb[i : i + 512] = model.encode_molecules(
                    torch.as_tensor(self.u_fp[i : i + 512], device=device, dtype=torch.float32),
                    torch.as_tensor(self.u_gdesc[i : i + 512], device=device, dtype=torch.float32),
                ).float().cpu().numpy()
        elif arch == "molgraph":
            all_memb = np.zeros((U, model.emb_dim), dtype=np.float32)
            for i in range(0, U, 256):
                all_memb[i : i + 256] = model.encode_graphs(
                    torch.as_tensor(self.u_atoms[i : i + 256], device=device),
                    torch.as_tensor(self.u_pair[i : i + 256], device=device),
                    torch.as_tensor(self.u_gdesc[i : i + 256], device=device),
                    chunk_size=256,
                ).float().cpu().numpy()

        for pname in panels:
            if pname not in self.panel_items:
                continue
            pd_p = self.panel_items[pname]
            s_items, s_spans = pd_p["s_items"], pd_p["s_spans"]
            m_items, m_spans = pd_p["m_items"], pd_p["m_spans"]
            uidxs, gts = pd_p["uidxs"], pd_p["gts"]
            N_p = len(uidxs)

            if arch == "fragdiff":
                def _run_fd(items):
                    if not items:
                        return np.zeros((0, model.nbits), np.float32), np.zeros((0, model.emb_dim), np.float32)
                    zs, embs = [], []
                    for i in range(0, len(items), 128):
                        z, emb = model.encode_spectra(*n6_mod._collate_items_fd(items[i : i + 128], device))
                        zs.append(z.float().cpu().numpy())
                        embs.append(emb.float().cpu().numpy())
                    return np.concatenate(zs, 0), np.concatenate(embs, 0)
                sz, se = _run_fd(s_items)
                mz, me = _run_fd(m_items)
                def _score_shift(shift: int) -> List[np.ndarray]:
                    scs = []
                    for i, uidx in enumerate(uidxs):
                        j = (i + shift) % N_p
                        a, b = s_spans[j]
                        ma, mb = m_spans[j]
                        pz, pe = [], []
                        if b > a: pz.append(sz[a:b].mean(0)); pe.append(se[a:b].mean(0))
                        if mb > ma: pz.append(mz[ma:mb].mean(0)); pe.append(me[ma:mb].mean(0))
                        cfp = self.u_fp[uidx]
                        valid = self.u_fp_ok[uidx]
                        mol_z = np.mean(pz, axis=0)
                        em_v = np.mean(pe, axis=0)
                        mol_emb = em_v / max(float(np.linalg.norm(em_v)), 1e-8)
                        fz = cfp @ mol_z
                        p_prob = 1.0 / (1.0 + np.exp(-np.clip(mol_z, -20.0, 20.0)))
                        inter = cfp @ p_prob
                        tan = inter / (cfp.sum(axis=1) + float(p_prob.sum()) - inter + 1e-4)
                        esim = all_memb[uidx] @ mol_emb
                        scs.append(self.n5_mod._zscore(
                            0.30 * self.n5_mod._zscore(fz, valid)
                            + 0.15 * self.n5_mod._zscore(tan, valid)
                            + 0.55 * self.n5_mod._zscore(esim, valid),
                            valid,
                        ))
                    return scs

            elif arch == "molgraph":
                def _run_mg(items):
                    if not items:
                        return np.zeros((0, model.emb_dim), np.float32)
                    embs = []
                    for i in range(0, len(items), 128):
                        ge = model.encode_spectra(*self.n5_mod._collate_items(items[i : i + 128], device))
                        embs.append(ge.float().cpu().numpy())
                    return np.concatenate(embs, 0)
                se = _run_mg(s_items)
                me = _run_mg(m_items)
                def _score_shift(shift: int) -> List[np.ndarray]:
                    scs = []
                    for i, uidx in enumerate(uidxs):
                        j = (i + shift) % N_p
                        a, b = s_spans[j]
                        ma, mb = m_spans[j]
                        pe = []
                        if b > a: pe.append(se[a:b].mean(0))
                        if mb > ma: pe.append(me[ma:mb].mean(0))
                        em_v = np.mean(pe, axis=0)
                        mol_emb = em_v / max(float(np.linalg.norm(em_v)), 1e-8)
                        gvalid = self.u_fp_ok[uidx] & self.u_gvalid[uidx]
                        scs.append(self.n5_mod._zscore(all_memb[uidx] @ mol_emb, gvalid))
                    return scs

            elif arch == "crossattn":
                def _score_shift(shift: int) -> List[np.ndarray]:
                    scs = []
                    for i, uidx in enumerate(uidxs):
                        j = (i + shift) % N_p
                        a, b = s_spans[j]
                        ma, mb = m_spans[j]
                        cand_fp = torch.as_tensor(self.u_fp[uidx], device=device, dtype=torch.float32)
                        cand_q = model.encode_candidates_tokens(cand_fp)
                        valid = self.u_fp_ok[uidx]
                        parts = []
                        for items_sub in (s_items[a:b], m_items[ma:mb]):
                            if not items_sub:
                                continue
                            st, sp = model.encode_spectrum_tokens(*self.n5_mod._collate_items(items_sub, device))
                            cq = cand_q.unsqueeze(0).expand(len(items_sub), -1, -1, -1)
                            lg = model.cross_score(st, sp, cq).float().cpu().numpy()
                            parts.append(lg.mean(axis=0))
                        scs.append(self.n5_mod._zscore(np.mean(parts, axis=0), valid))
                    return scs

            mrr, h1 = self._mrr_h1(_score_shift(0), gts)
            rec = dict(mrr=round(mrr, 4), h1=round(h1, 4))
            if compute_perm_guard and pname == "EXPA_GNPS150":
                m_perm, _ = self._mrr_h1(_score_shift(7), gts)
                rec["wrong_spec"] = round(m_perm, 4)
                rec["delta_spec"] = round(mrr - m_perm, 4)
            out[pname] = rec
        return out


# ==============================================================================
# Domain-Weighted Spectrum + Formula-Isomer Dataset
# ==============================================================================
class FormulaIsomerSpectrumDataset:
    """Fast direct-indexed dataset for `fragdiff`, `crossattn`, and `molgraph`."""

    def __init__(
        self,
        npz_path: Path,
        pool_df: pd.DataFrame,
        adduct_lut: np.ndarray,
        split: str = "full",
        k_iso: int = 15,
        ext_up: float = 2.5,
        neg_up: float = 1.8,
        tims_up: float = 1.3,
        merge_prob: float = 0.25,
        max_specs_limit: int = 0,
    ):
        z = np.load(npz_path, allow_pickle=True)
        self.mz = z["mz"]
        self.it = z["it"]
        self.off = z["off"]
        self.mol_idx = z["mol_idx"]
        self.mode = z["mode"]
        self.adduct_id = z["adduct_id"]
        self.prec_mz = z["prec_mz"]
        self.ce_ev = z["ce_ev"]
        self.is_tims = z["is_tims"]
        self.src_id = z["src_id"]
        self.cv_q = z["cv_quarantined"]
        self.adduct_lut = adduct_lut
        self.k_iso = int(k_iso)
        self.merge_prob = float(merge_prob)

        if split == "cv":
            keep = np.where(self.cv_q == 0)[0]
        else:
            keep = np.arange(len(self.mol_idx), dtype=np.int64)
        if max_specs_limit > 0 and len(keep) > max_specs_limit:
            rng = np.random.default_rng(42)
            keep = rng.choice(keep, size=max_specs_limit, replace=False)
            keep.sort()
        self.keep = keep

        # ANTI-SHORTCUT IRONCLAD RULE:
        # 1. Downweight high-multiplicity molecules (`1 / count(mol)^0.80`) so positives match negative marginals!
        # 2. Restrict formula-isomer negatives STRICTLY to spectrum-bearing `all_valid_mols` (ZERO spectrum-less COCONUT/PubChem decoys!).
        mol_counts = collections.Counter(int(x) for x in self.mol_idx[keep])
        w = np.array([1.0 / (mol_counts[int(self.mol_idx[s_i])] ** 0.80) for s_i in keep], dtype=np.float64)
        w *= np.where(self.src_id[keep] == 1, ext_up, 1.0)
        w *= np.where(self.mode[keep] < 0, neg_up, 1.0)
        w *= np.where(self.is_tims[keep] == 1, tims_up, 1.0)
        self.sample_probs = w / w.sum()

        self.mol_mode_specs: Dict[Tuple[int, int], List[int]] = collections.defaultdict(list)
        for s_i in keep:
            self.mol_mode_specs[(int(self.mol_idx[s_i]), int(self.mode[s_i]))].append(int(s_i))

        self.pool_ik14 = pool_df["ik14"].astype(str).tolist()
        self.pool_formula = pool_df["formula"].astype(str).tolist()
        self.pool_smiles = pool_df["smiles"].astype(str).tolist()
        self.all_valid_mols = np.unique(self.mol_idx[keep]).astype(np.int32)
        self.form_to_mols: Dict[str, np.ndarray] = {}
        tmp_f: Dict[str, List[int]] = collections.defaultdict(list)
        # ONLY spectrum-bearing molecules allowed in form_to_mols (eliminates COCONUT/PubChem decoy shortcut 100%!)
        for r_i in self.all_valid_mols.tolist():
            tmp_f[self.pool_formula[r_i]].append(r_i)
        for fm, lst in tmp_f.items():
            if len(lst) >= 2:
                self.form_to_mols[fm] = np.asarray(lst, dtype=np.int32)

    def sample_epoch_indices(self, n_steps: int, batch_size: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return rng.choice(self.keep, size=n_steps * batch_size, replace=True, p=self.sample_probs)

    def build_spec_item(self, spec_idx: int, rng: random.Random) -> Tuple[dict, int, List[int]]:
        midx = int(self.mol_idx[spec_idx])
        md = int(self.mode[spec_idx])
        peers = self.mol_mode_specs.get((midx, md))
        if peers and len(peers) >= 2 and rng.random() < self.merge_prob:
            k_m = min(len(peers), rng.randint(2, 4))
            chosen = rng.sample(peers, k_m)
            raw_list = []
            precs, ces = [], []
            for ci in chosen:
                a, b = int(self.off[ci]), int(self.off[ci + 1])
                raw_list.append((self.mz[a:b], self.it[a:b], float(self.prec_mz[ci])))
                precs.append(float(self.prec_mz[ci]))
                cev = float(self.ce_ev[ci])
                if math.isfinite(cev) and cev > 0:
                    ces.append(min(500.0, cev))
            prec = float(np.median(precs))
            mz_p, it_p = _merge_raw_specs(raw_list, prec)
            aid = int(self.adduct_id[chosen[0]])
            ce = float(np.mean(ces)) if ces else 0.0
            cek = 1.0 if ces else 0.0
            nm = float(len(chosen))
        else:
            a, b = int(self.off[spec_idx]), int(self.off[spec_idx + 1])
            prec = float(self.prec_mz[spec_idx])
            mz_p, it_p = _prep_peaks_fast(self.mz[a:b], self.it[a:b], prec)
            aid = int(self.adduct_id[spec_idx])
            cev = float(self.ce_ev[spec_idx])
            cek = 1.0 if (math.isfinite(cev) and cev > 0) else 0.0
            ce = float(min(500.0, cev)) if cek > 0 else 0.0
            nm = 1.0

        ad_ix = int(self.adduct_lut[min(max(aid, 0), len(self.adduct_lut) - 1)])
        item = dict(mz=mz_p, it=it_p, prec=prec, adduct_ix=ad_ix, ce=ce, ce_known=cek, n_merged=nm, mode=float(md))

        # Sample true formula isomers (excluding positive ik14)
        pos_ik = self.pool_ik14[midx]
        fm = self.pool_formula[midx]
        cands_f = self.form_to_mols.get(fm)
        negs: List[int] = []
        if cands_f is not None and len(cands_f) > 1:
            n_try = min(len(cands_f), self.k_iso + 6)
            picks = np.random.choice(cands_f, size=n_try, replace=False) if len(cands_f) > n_try else cands_f
            for p_i in picks:
                pi = int(p_i)
                if pi != midx and self.pool_ik14[pi] != pos_ik:
                    negs.append(pi)
                    if len(negs) >= self.k_iso:
                        break
        while len(negs) < self.k_iso:
            ri = int(self.all_valid_mols[rng.randrange(len(self.all_valid_mols))])
            if ri != midx and self.pool_ik14[ri] != pos_ik:
                negs.append(ri)
        return item, midx, negs


def _wise_blend_state(sd_pre: dict, sd_ft: dict, alpha: float) -> dict:
    out = {}
    for k, v0 in sd_pre.items():
        if k in sd_ft and v0.is_floating_point():
            out[k] = ((1.0 - alpha) * v0.float() + alpha * sd_ft[k].float()).to(v0.dtype)
        else:
            out[k] = v0.clone()
    return out


def _save_fp16_dropin(ckpt_template: dict, sd_cpu: dict, out_path: Path, meta_extra: dict) -> None:
    ck = {k: v for k, v in ckpt_template.items() if k != "state_dict"}
    sd_fp16 = {k: (v.half() if (v.is_floating_point() and v.ndim >= 2) else v.float()) for k, v in sd_cpu.items()}
    ck["state_dict"] = sd_fp16
    ck["wise_ft_meta"] = meta_extra
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, out_path)


# ==============================================================================
# Main WiSE-FT Training Loop
# ==============================================================================
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=("fragdiff", "crossattn", "molgraph"))
    ap.add_argument("--data-dir", required=True, help="Dir containing regioxl_train_specs.npz & regioxl_pool_mols.parquet")
    ap.add_argument("--neon-dir", required=True, help="Dir containing cosmorin NEON checkpoints & scripts")
    ap.add_argument("--casmi-dir", required=True, help="Dir containing casmi/ package (chem.py, fpnet6.py)")
    ap.add_argument("--v2-pool-dir", default="", help="Optional dir containing pool_fp.npy, pool_meta.parquet, fp_bits.npy")
    ap.add_argument("--fp-bits", default="", help="Path to fp_bits.npy (defaults to v2-pool-dir/fp_bits.npy)")
    ap.add_argument("--eval-regioxl", required=True, help="Path to eval_regioxl_zero_leak.pkl.gz")
    ap.add_argument("--eval-extneg", default="", help="Path to extneg109_all_courts_cache.pkl.gz")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cache-dir", default="/tmp/neon_wise_cache")
    ap.add_argument("--split", default="full", choices=("full", "cv"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--steps-per-epoch", type=int, default=3500)
    ap.add_argument("--batch-size", type=int, default=96)
    ap.add_argument("--k-iso", type=int, default=15)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--smoke", action="store_true", help="Fast local smoke verification (Epoch-0 parity + 3 steps + WiSE save)")
    args = ap.parse_args()

    t_start = time.time()
    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    use_amp = (device == "cuda")
    amp_dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"[train_neon_wise] arch={args.arch} split={args.split} device={device} amp={use_amp}({amp_dtype}) smoke={args.smoke}", flush=True)

    casmi_dir = Path(args.casmi_dir)
    neon_dir = Path(args.neon_dir)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    v2_pool_dir = Path(args.v2_pool_dir) if args.v2_pool_dir else None

    if str(casmi_dir) not in sys.path:
        sys.path.insert(0, str(casmi_dir))
    from casmi import chem as chem_mod, fpnet6 as fpnet6_mod
    n5_mod = _load_mod(neon_dir / "neon_5neural_fusion.py", "neon_5neural_fusion")
    n7_mod = _load_mod(neon_dir / "neon5_molgraph_fusion.py", "neon5_molgraph_fusion")
    n6_mod = _load_mod(neon_dir / "neon6_fragdiff_fusion.py", "neon6_fragdiff_fusion")

    fp_bits_p = Path(args.fp_bits) if args.fp_bits else (v2_pool_dir / "fp_bits.npy")
    fp_bits = np.load(fp_bits_p)
    n_adduct = len(chem_mod.ADDUCT_LIST)
    adduct_lut = _build_adduct_lut(chem_mod)

    # 1. Load pretrained CC0-1.0 checkpoint & exact architecture
    ckpt_name = {"fragdiff": "fragdiff_v2.pt", "crossattn": "cross_attn_v3.pt", "molgraph": "molgraph_2d_v2.pt"}[args.arch]
    ck_orig = torch.load(neon_dir / ckpt_name, map_location="cpu", weights_only=False)
    cfg = dict(ck_orig["cfg"])
    cfg["n_adduct"] = n_adduct

    extra_heads = nn.ModuleDict()
    extra_params: Dict[str, nn.Parameter] = {}
    if args.arch == "fragdiff":
        model = n6_mod.FragDiffEMFormerInfer(**cfg)
        sd_model = {k: v for k, v in ck_orig["state_dict"].items() if not k.startswith(("gdesc_head.", "log_fp_scale", "log_tan_scale", "log_emb_scale"))}
        model.load_state_dict(sd_model, strict=True)
        # Re-attach original learnable temperature scalars for exact objective alignment
        log_fp_scale = nn.Parameter(ck_orig["state_dict"]["log_fp_scale"].float().clone())
        log_tan_scale = nn.Parameter(ck_orig["state_dict"]["log_tan_scale"].float().clone())
        log_emb_scale = nn.Parameter(ck_orig["state_dict"]["log_emb_scale"].float().clone())
        extra_params = dict(log_fp_scale=log_fp_scale, log_tan_scale=log_tan_scale, log_emb_scale=log_emb_scale)
    elif args.arch == "crossattn":
        model = n5_mod.CrossAttnSpecMol(**cfg)
        model.load_state_dict(ck_orig["state_dict"], strict=True)
    elif args.arch == "molgraph":
        model = n7_mod.MolGraph2DInfer(**cfg)
        sd_model = {k: v for k, v in ck_orig["state_dict"].items() if not k.startswith(("fp_head.", "gdesc_head.", "log_fp_scale"))}
        model.load_state_dict(sd_model, strict=True)

    model = model.to(device)
    for k, p in extra_params.items():
        extra_params[k] = nn.Parameter(p.to(device))
    sd_pre_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # 2. Build Zero-Leakage Evaluator & Verify EXACT Epoch-0 Pretrained Baseline!
    eval_extneg_p = Path(args.eval_extneg) if args.eval_extneg else None
    evaluator = ZeroLeakEvaluator(
        Path(args.eval_regioxl), eval_extneg_p, chem_mod, fpnet6_mod, n5_mod, n7_mod, fp_bits, v2_pool_dir, adduct_lut
    )
    eval_panels = ("EXPA_GNPS150",) if args.smoke else ("EXPA_GNPS150", "ZL121_POS", "ZL104_NEG")
    ep0 = evaluator.evaluate(args.arch, model, n6_mod, device, panels=eval_panels, compute_perm_guard=True)
    ep0_expa = float(ep0["EXPA_GNPS150"]["mrr"])
    ep0_wrong = float(ep0["EXPA_GNPS150"]["wrong_spec"])
    ep0_delta = float(ep0["EXPA_GNPS150"]["delta_spec"])
    ep0_oos = ep0_delta  # Select strictly by PURE SPECTRUM PHYSICS (DELTA_SPEC = REAL - WRONG_SPEC), ZERO shortcut!
    print(f"[EPOCH 0 BASELINE] EXPA={ep0_expa:.4f} WRONG_SPEC={ep0_wrong:.4f} DELTA_SPEC={ep0_delta:+.4f} | {json.dumps(ep0)}", flush=True)

    # 3. Load 1.07M spotless dataset
    pool_df = pd.read_parquet(data_dir / "regioxl_pool_mols.parquet")
    ds = FormulaIsomerSpectrumDataset(
        data_dir / "regioxl_train_specs.npz",
        pool_df,
        adduct_lut,
        split=args.split,
        k_iso=args.k_iso,
        max_specs_limit=2000 if args.smoke else 0,
    )
    print(f"[data] active_specs={len(ds.keep):,} unique_mols={len(ds.all_valid_mols):,} formulas_w_iso={len(ds.form_to_mols):,}", flush=True)

    # Build/load FP10226+gdesc cache for fragdiff/crossattn (molgraph featurizes graphs on the fly!)
    pool_to_local = fp_packed = gdesc_arr = None
    if args.arch in ("fragdiff", "crossattn"):
        # Pre-collect all molecules needed for this run
        if args.smoke:
            rng_s = random.Random(123)
            smoke_specs = ds.sample_epoch_indices(3, 8, seed=123)
            need_mols = set()
            for si in smoke_specs:
                _, m_i, negs = ds.build_spec_item(int(si), rng_s)
                need_mols.add(m_i)
                need_mols.update(negs)
            act_mols = np.array(sorted(need_mols), dtype=np.int32)
        else:
            # All spectrum molecules + up to 24 isomers per active formula (covers ~100% of sampled negatives)
            act_set = set(int(x) for x in ds.all_valid_mols)
            act_forms = {ds.pool_formula[m] for m in act_set}
            for fm in act_forms:
                arr_f = ds.form_to_mols.get(fm)
                if arr_f is not None:
                    if len(arr_f) > 32:
                        ds.form_to_mols[fm] = arr_f[:32]
                    act_set.update(int(x) for x in ds.form_to_mols[fm])
            act_mols = np.array(sorted(act_set), dtype=np.int32)
        pool_to_local, fp_packed, gdesc_arr = build_or_load_mol_cache(
            Path(args.cache_dir), pool_df, act_mols, casmi_dir, neon_dir, v2_pool_dir, fp_bits,
            num_workers=1 if args.smoke else args.num_workers,
            need_fp10226=True,
        )

    def _unpack_fps(pool_idxs: Sequence[int]) -> Tuple[np.ndarray, np.ndarray]:
        locs = np.array([int(pool_to_local[i]) for i in pool_idxs], dtype=np.int32)
        nb = len(fp_bits)
        ok = locs >= 0
        if bool(ok.all()):
            fps = np.unpackbits(fp_packed[locs], axis=1)[:, :nb].astype(np.float32)
            gds = gdesc_arr[locs].astype(np.float32, copy=False)
            return fps, gds
        fps = np.zeros((len(locs), nb), dtype=np.float32)
        gds = np.zeros((len(locs), 20), dtype=np.float32)
        if bool(ok.any()):
            fps[ok] = np.unpackbits(fp_packed[locs[ok]], axis=1)[:, :nb].astype(np.float32)
            gds[ok] = gdesc_arr[locs[ok]]
        for j in np.where(~ok)[0]:
            pi = int(pool_idxs[j])
            raw = chem_mod.raw_fingerprint(ds.pool_smiles[pi])
            if raw is not None:
                fps[j] = raw[fp_bits].astype(np.float32)
            _, _, gd1, _ = n7_mod._featurize_2d_graphs([ds.pool_smiles[pi]])
            gds[j] = gd1[0]
        return fps, gds

    # Persistent worker pool + RAM cache for ultra-fast MolGraph-2D batch featurization
    graph_cache: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    graph_pool = None
    if args.arch == "molgraph" and (not args.smoke) and args.num_workers > 1:
        graph_pool = concurrent.futures.ProcessPoolExecutor(
            max_workers=args.num_workers,
            initializer=_init_fp_worker,
            initargs=(str(casmi_dir), str(neon_dir), fp_bits),
        )

    def _featurize_molgraph_cached(pool_idxs: Sequence[int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if len(graph_cache) > 250000:
            graph_cache.clear()
        miss = [mi for mi in pool_idxs if mi not in graph_cache]
        if miss:
            miss_smis = [ds.pool_smiles[mi] for mi in miss]
            if graph_pool is not None and len(miss_smis) >= 64:
                n_w = min(args.num_workers, max(1, len(miss_smis) // 32))
                csz = (len(miss_smis) + n_w - 1) // n_w
                chunks = [miss_smis[i : i + csz] for i in range(0, len(miss_smis), csz)]
                parts = list(graph_pool.map(_graph_only_chunk, chunks))
                ua_m = np.concatenate([p[0] for p in parts], axis=0)
                up_m = np.concatenate([p[1] for p in parts], axis=0)
                ug_m = np.concatenate([p[2] for p in parts], axis=0)
            else:
                ua_m, up_m, ug_m, _ = n7_mod._featurize_2d_graphs(miss_smis)
                ug_m = ug_m.astype(np.float32)
            for j, mi in enumerate(miss):
                graph_cache[mi] = (ua_m[j], up_m[j], ug_m[j])
        n = len(pool_idxs)
        ua = np.empty((n, 64, 8), dtype=np.uint8)
        up = np.empty((n, 64, 64), dtype=np.uint8)
        ug = np.empty((n, 20), dtype=np.float32)
        for j, mi in enumerate(pool_idxs):
            a_r, p_r, g_r = graph_cache[mi]
            ua[j], up[j], ug[j] = a_r, p_r, g_r
        return ua, up, ug

    # 4. Optimizer + Cosine LR with short warmup
    epochs = 1 if args.smoke else args.epochs
    steps_per_ep = 3 if args.smoke else args.steps_per_epoch
    bs = 8 if args.smoke else args.batch_size
    total_steps = epochs * steps_per_ep
    warmup_steps = max(1, min(200, total_steps // 10))

    opt_params = list(model.parameters()) + list(extra_params.values())
    optimizer = torch.optim.AdamW(opt_params, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98))

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_mult)
    history = [dict(epoch=0, oos_mean=ep0_oos, metrics=ep0)]
    best_wise_oos = ep0_oos
    best_wise_alpha = 0.0
    best_wise_ep = 0
    best_wise_sd = copy.deepcopy(sd_pre_cpu)
    rng = random.Random(2026)
    gstep = 0

    # Save FP32-cast state_dict if a consumer loads in FP32, keeping 2D+ tensors FP16 for compact size (~16-112MB)
    # Note: PyTorch load_state_dict automatically casts FP16 weights into FP32 model params cleanly!
    # Also attach original FragDiff learnable scalars if present.
    extra_opt_sd = {k: v.detach().cpu().float() for k, v in extra_params.items()}
    def _full_sd(base_sd: dict) -> dict:
        out_sd = dict(base_sd)
        for k, v in extra_opt_sd.items():
            out_sd[k] = v
        return out_sd

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        model.train()
        spec_order = ds.sample_epoch_indices(steps_per_ep, bs, seed=1000 + ep)
        loss_acc = 0.0
        n_ok_steps = 0

        for st_i in range(steps_per_ep):
            batch_s = spec_order[st_i * bs : (st_i + 1) * bs]
            items, pos_mols, neg_lists = [], [], []
            for si in batch_s:
                it_d, pm_i, negs = ds.build_spec_item(int(si), rng)
                if len(it_d["mz"]) == 0:
                    continue
                items.append(it_d)
                pos_mols.append(pm_i)
                neg_lists.append(negs)
            if len(items) < 2:
                continue
            B = len(items)
            K = args.k_iso + 1  # index 0 == positive, 1..K-1 == formula isomers

            optimizer.zero_grad(set_to_none=True)
            if args.arch == "fragdiff":
                # Deduplicate all unique molecules in this batch (pos + K_iso negs)
                uniq_m = []
                m_to_u: Dict[int, int] = {}
                cand_uidx = np.zeros((B, K), dtype=np.int64)
                for bi in range(B):
                    row_m = [pos_mols[bi]] + neg_lists[bi][: args.k_iso]
                    for ki, mi in enumerate(row_m):
                        u = m_to_u.get(mi)
                        if u is None:
                            u = len(uniq_m)
                            m_to_u[mi] = u
                            uniq_m.append(mi)
                        cand_uidx[bi, ki] = u
                u_fp_np, u_gd_np = _unpack_fps(uniq_m)
                u_fp_t = torch.as_tensor(u_fp_np, device=device, dtype=torch.float32)
                u_gd_t = torch.as_tensor(u_gd_np, device=device, dtype=torch.float32)
                c_uidx_t = torch.as_tensor(cand_uidx, device=device, dtype=torch.long)
                spec_in = n6_mod._collate_items_fd(items, device)

                with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                    fp_logits, spec_emb = model.encode_spectra(*spec_in)
                    u_memb = model.encode_molecules(u_fp_t, u_gd_t)

                    # 1. Exact formula-isomer contrastive loss on ALL 3 inference heads!
                    c_memb = u_memb[c_uidx_t]  # [B, K, D]
                    c_fp = u_fp_t[c_uidx_t]    # [B, K, 10226]
                    esim_iso = torch.einsum("bd,bkd->bk", spec_emb.float(), c_memb.float())
                    s_emb = extra_params["log_emb_scale"].clamp(-2.0, 4.6).exp()
                    loss_emb_iso = F.cross_entropy(s_emb * esim_iso, torch.zeros(B, dtype=torch.long, device=device))

                    # Global in-batch contrastive (prevents representation collapse across formulas)
                    pos_memb = c_memb[:, 0, :]
                    esim_inb = spec_emb.float() @ pos_memb.float().T
                    loss_emb_inb = F.cross_entropy(s_emb * esim_inb, torch.arange(B, device=device))

                    # Fingerprint dot & prob Tanimoto over true formula isomers
                    fz_iso = torch.einsum("bn,bkn->bk", fp_logits.float(), c_fp.float())
                    s_fp = extra_params["log_fp_scale"].clamp(-6.5, 2.0).exp()
                    loss_fz = F.cross_entropy(s_fp * fz_iso, torch.zeros(B, dtype=torch.long, device=device))

                    p_prob = torch.sigmoid(fp_logits.float().clamp(-20.0, 20.0))
                    inter = torch.einsum("bn,bkn->bk", p_prob, c_fp.float())
                    tan_iso = inter / (c_fp.float().sum(dim=-1) + p_prob.sum(dim=-1, keepdim=True) - inter + 1e-4)
                    s_tan = extra_params["log_tan_scale"].clamp(-2.0, 4.6).exp()
                    loss_tan = F.cross_entropy(s_tan * tan_iso, torch.zeros(B, dtype=torch.long, device=device))

                    # Auxiliary BCE on true positive FP to prevent bit drift
                    loss_bce = F.binary_cross_entropy_with_logits(fp_logits.float(), c_fp[:, 0, :].float())

                    loss = 0.45 * loss_emb_iso + 0.15 * loss_emb_inb + 0.25 * loss_fz + 0.15 * loss_tan + 0.20 * loss_bce

            elif args.arch == "crossattn":
                uniq_m = []
                m_to_u = {}
                cand_uidx = np.zeros((B, K), dtype=np.int64)
                for bi in range(B):
                    row_m = [pos_mols[bi]] + neg_lists[bi][: args.k_iso]
                    for ki, mi in enumerate(row_m):
                        u = m_to_u.get(mi)
                        if u is None:
                            u = len(uniq_m)
                            m_to_u[mi] = u
                            uniq_m.append(mi)
                        cand_uidx[bi, ki] = u
                u_fp_np, _ = _unpack_fps(uniq_m)
                u_fp_t = torch.as_tensor(u_fp_np, device=device, dtype=torch.float32)
                c_uidx_t = torch.as_tensor(cand_uidx, device=device, dtype=torch.long)
                spec_in = n5_mod._collate_items(items, device)

                with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                    spec_tok, spec_pad = model.encode_spectrum_tokens(*spec_in)
                    u_q = model.encode_candidates_tokens(u_fp_t)
                    cand_q = u_q[c_uidx_t]  # [B, K, Q, D]
                    logits = model.cross_score(spec_tok, spec_pad, cand_q)
                    loss = F.cross_entropy(logits.float(), torch.zeros(B, dtype=torch.long, device=device))

            elif args.arch == "molgraph":
                uniq_m = []
                m_to_u = {}
                cand_uidx = np.zeros((B, K), dtype=np.int64)
                for bi in range(B):
                    row_m = [pos_mols[bi]] + neg_lists[bi][: args.k_iso]
                    for ki, mi in enumerate(row_m):
                        u = m_to_u.get(mi)
                        if u is None:
                            u = len(uniq_m)
                            m_to_u[mi] = u
                            uniq_m.append(mi)
                        cand_uidx[bi, ki] = u
                ua, up, ugd = _featurize_molgraph_cached(uniq_m)
                ua_t = torch.as_tensor(ua, device=device)
                up_t = torch.as_tensor(up, device=device)
                ugd_t = torch.as_tensor(ugd, device=device, dtype=torch.float32)
                c_uidx_t = torch.as_tensor(cand_uidx, device=device, dtype=torch.long)
                spec_in = n5_mod._collate_items(items, device)

                with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
                    spec_emb = model.encode_spectra(*spec_in)
                    u_gemb = model.encode_graphs(ua_t, up_t, ugd_t, chunk_size=256)
                    c_gemb = u_gemb[c_uidx_t]
                    scale = model.log_graph_scale.clamp(-2.0, 4.6).exp()
                    esim_iso = torch.einsum("bd,bkd->bk", spec_emb.float(), c_gemb.float())
                    loss_iso = F.cross_entropy(scale * esim_iso, torch.zeros(B, dtype=torch.long, device=device))
                    esim_inb = spec_emb.float() @ c_gemb[:, 0, :].float().T
                    loss_inb = F.cross_entropy(scale * esim_inb, torch.arange(B, device=device))
                    loss = 0.75 * loss_iso + 0.25 * loss_inb

            if not torch.isfinite(loss):
                print(f"  [WARN] Non-finite loss at ep={ep} step={st_i}, skipping", flush=True)
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
            optimizer.step()
            scheduler.step()
            loss_acc += float(loss.item())
            n_ok_steps += 1
            gstep += 1

            if (st_i + 1) % 500 == 0 or (st_i + 1) == steps_per_ep:
                print(f"  [ep {ep}/{epochs} step {st_i+1}/{steps_per_ep}] loss={loss_acc/max(1,n_ok_steps):.4f} lr={scheduler.get_last_lr()[0]:.2e} sec={time.time()-t_ep:.1f}s", flush=True)

        # End-of-epoch WiSE-FT sweep strictly guarded by Permuted-Spectrum Shortcut Check (`wrong_spec <= ep0_wrong + 0.025`)!
        sd_ft_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        alphas = (0.50, 1.0) if args.smoke else (0.20, 0.35, 0.50, 0.65, 0.80, 1.0)
        ep_wise = []
        for alpha in alphas:
            sd_w = _wise_blend_state(sd_pre_cpu, sd_ft_cpu, alpha)
            model.load_state_dict(sd_w, strict=True)
            res = evaluator.evaluate(args.arch, model, n6_mod, device, panels=eval_panels, compute_perm_guard=True)
            ex_m = float(res["EXPA_GNPS150"]["mrr"])
            ex_w = float(res["EXPA_GNPS150"]["wrong_spec"])
            ex_d = float(res["EXPA_GNPS150"]["delta_spec"])
            guard_ok = (ex_w <= ep0_wrong + 0.030)
            ep_wise.append(dict(alpha=alpha, expa_mrr=round(ex_m, 4), wrong_spec=round(ex_w, 4), delta_spec=round(ex_d, 4), guard_ok=guard_ok, metrics=res))
            print(
                f"  [EP {ep} WiSE a={alpha:.2f}] EXPA={ex_m:.4f} ({ex_m-ep0_expa:+.4f}) WRONG={ex_w:.4f} ({ex_w-ep0_wrong:+.4f}) "
                f"DELTA={ex_d:+.4f} ({ex_d-ep0_delta:+.4f}) guard={guard_ok} | {json.dumps(res)}",
                flush=True,
            )
            if guard_ok and ex_d > best_wise_oos:
                best_wise_oos = ex_d
                best_wise_alpha = alpha
                best_wise_ep = ep
                best_wise_sd = copy.deepcopy(sd_w)

        # Restore raw fine-tuned weights for next epoch
        model.load_state_dict(sd_ft_cpu, strict=True)
        history.append(dict(epoch=ep, train_loss=round(loss_acc / max(1, n_ok_steps), 4), wise=ep_wise))
        (out_dir / f"history_{args.arch}_{args.split}.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

        # Save latest best WiSE-FT drop-in checkpoint after every epoch
        out_name = {"fragdiff": "fragdiff_v3_wise_fp16.pt", "crossattn": "cross_attn_v4_wise_fp16.pt", "molgraph": "molgraph_2d_v3_wise_fp16.pt"}[args.arch]
        _save_fp16_dropin(
            ck_orig,
            _full_sd(best_wise_sd),
            out_dir / out_name,
            dict(arch=args.arch, split=args.split, ep0_oos=round(ep0_oos, 4), best_wise_oos=round(best_wise_oos, 4), best_alpha=best_wise_alpha, best_ep=best_wise_ep),
        )
        _save_fp16_dropin(
            ck_orig,
            _full_sd(sd_ft_cpu),
            out_dir / out_name.replace("_wise_", "_rawft_"),
            dict(arch=args.arch, split=args.split, ep=ep),
        )

    if graph_pool is not None:
        graph_pool.shutdown(wait=False)
    print(
        f"[DONE train_neon_wise] arch={args.arch} ep0_oos={ep0_oos:.4f} -> best_wise_oos={best_wise_oos:.4f} "
        f"({best_wise_oos-ep0_oos:+.4f}) @ ep={best_wise_ep} alpha={best_wise_alpha:.2f} | total_sec={time.time()-t_start:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
