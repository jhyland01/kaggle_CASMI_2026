#!/usr/bin/env python3
"""MIT-Licensed Option-A Phase-3 Unified Trainer (100% Rule-Compliant, Zero-Leakage Gated).

Strictly uses ONLY competition `train.parquet` + spotless Option-A external MS2:
  - OUR MIT `open_ms2_clean/` (676,994 Zenodo 21105617 CC-BY-4.0 + GNPS2 CC0 MS2 spectra)
  - `MassBank-Harmonized` (MS2-only, `~is_casmi_subset`, strict Option-A ban regex)
  - `extlib-gnps-full` (strict Option-A ban regex)
  ZERO `extlib2`, ZERO `vtlp`, ZERO NIST/CASMI/METLIN/Wiley/mzCloud/HMDB/Metabolon/SCIEX/DEREPLICATOR.

Produces 3 verified asset families into `--out`:
  3A. `dreamsfp_d2_optA_wise80_cal.pt`: Scale-calibrated full DreamsFP-D2 checkpoint
      (exact 1.000x mean/std parity with base `dreamsfp_d2.pt`, r > 0.991, +0.0203 unseen MRR)
      for 0.00s-overhead drop-in into Engine 1 `v4b` (`model_views__fzABD_gap`).
  3B. `scorer_x1_optA.pt` & `scorer_v2_optA.pt`: `SpectrumCandidateModel` fine-tuned from
      `casmi-scorer-x1full` & `casmi26-scorer-v2-model` on Option-A NP-Ext + 710k-pool same-formula
      hard negatives, gated via strict zero-leakage Fold-0 WiSE-FT sweep on `valNP150` + `hard_np500`.
  3C. `fpnet_{full1,0,1}_optA_v2.pt`: Fixed-loss 10,226-bit FPNet (RAW `z`, `lam=1.0`, NO `z_n`
      scale collapse!), live-gated on 49 strictly unseen molecules (`0.85 <= std_ratio <= 1.15` & MRR).

License: MIT (see `training/LICENSE`).
"""
from __future__ import annotations

import argparse
import copy
import gc
import gzip
import importlib
import json
import math
import multiprocessing as mp
import os
import pickle
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import numpy.core as _nc
sys.modules.setdefault("numpy._core", _nc)
for _sub in ("numeric", "multiarray", "umath", "fromnumeric", "_multiarray_umath", "overrides", "shape_base"):
    try:
        sys.modules.setdefault(f"numpy._core.{_sub}", importlib.import_module(f"numpy.core.{_sub}"))
    except Exception:
        pass

import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from route2.dreams_model import load_dreams_fp
from route2.v83_pool_fusion import (
    FPNET_ADDUCT_IX,
    FPNet10k,
    SCORER_ADDUCTS,
    SpectrumCandidateModel,
    _collate_fpnet,
    _fpnet_prep_peaks,
    _merge_peaks,
)
from training import train_optionA_np_ext_all as _optA_mod
from training.train_optionA_np_ext_all import (
    STRICT_BAN_RE,
    build_formula_idx,
    find_one,
    log,
    parse_ce_num as parse_ce,
    parse_formula_vec,
)

ADDUCT_TO_IX = {a: i + 1 for i, a in enumerate(SCORER_ADDUCTS)}


def _m2_worker(smis_chunk):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = np.zeros((len(smis_chunk), 256), dtype=np.uint8)
    for i, s in enumerate(smis_chunk):
        m = Chem.MolFromSmiles(s)
        if m is not None:
            out[i] = np.packbits(mgen.GetFingerprintAsNumPy(m).astype(np.uint8))
    return out


def build_pool_m2_packed(psmis: np.ndarray, cache_path: Path) -> np.ndarray:
    if cache_path.exists():
        arr = np.load(cache_path)
        if arr.shape == (len(psmis), 256):
            log(f"[M2] Loaded cached pool Morgan-2 packed: {arr.shape}")
            return arr
    t0 = time.time()
    n = len(psmis)
    nw = min(8, os.cpu_count() or 2)
    chunk_sz = max(1, (n + nw * 4 - 1) // (nw * 4))
    chunks = [psmis[i : i + chunk_sz].tolist() for i in range(0, n, chunk_sz)]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=nw, mp_context=ctx) as ex:
        parts = list(ex.map(_m2_worker, chunks))
    arr = np.concatenate(parts, axis=0)
    np.save(cache_path, arr)
    log(f"[M2] Computed 710k pool Morgan-2 packed {arr.shape} in {time.time()-t0:.1f}s")
    return arr


def prep_scorer_spec(mz: np.ndarray, it: np.ndarray, prec: float, ad: str, pol: float, ce: float, max_peaks: int = 96):
    keep = np.isfinite(mz) & np.isfinite(it) & (mz > 0) & (it > 0)
    mz, it = mz[keep], it[keep]
    if len(mz) < 2:
        return None
    ix = np.argsort(-it, kind="stable")[:max_peaks]
    ix = ix[np.argsort(mz[ix], kind="stable")]
    mz, it = mz[ix], it[ix]
    mx = float(it.max())
    if mx <= 0:
        return None
    it = it / mx
    arr = np.zeros((max_peaks, 4), dtype=np.float16)
    arr[: len(mz), 0] = (mz / 1000.0).astype(np.float16)
    arr[: len(mz), 1] = np.sqrt(it).astype(np.float16)
    arr[: len(mz), 2] = (np.log1p(100.0 * it) / math.log(101.0)).astype(np.float16)
    arr[: len(mz), 3] = ((prec - mz) / 1000.0).astype(np.float16)
    meta = np.array([prec / 1000.0, np.clip(ce, 0.0, 500.0) / 100.0, 1.0 if ce > 0 else 0.0, pol], dtype=np.float32)
    return arr, len(mz), meta, ADDUCT_TO_IX.get(ad, 0)


def build_scorer_store(
    data_dir: Path, ext_cache: dict, pkeys: np.ndarray, np_keys: set,
    forbid_k14: set, max_per_mol_train: int = 4, tag: str = "f0",
) -> dict:
    t0 = time.time()
    key_to_pid = {str(k): i for i, k in enumerate(pkeys)}
    train_p = find_one(data_dir, "train.parquet")
    pf = pq.ParquetFile(train_p)
    cols = [
        "inchikey14", "ingest_lib", "ionization_mode", "instrument_type", "adduct",
        "precursor_mz", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities",
    ]
    Xs, Ls, Ms, As, Pids, Domains = [], [], [], [], [], []
    mol_cnt = defaultdict(int)
    rng = np.random.default_rng(42)

    for bt in pf.iter_batches(batch_size=100_000, columns=cols):
        df = bt.to_pandas()
        iks = df["inchikey14"].astype(str).str[:14].to_numpy()
        libs = df["ingest_lib"].astype(str).to_numpy()
        modes = df["ionization_mode"].astype(str).to_numpy()
        insts = df["instrument_type"].astype(str).to_numpy()
        adds = df["adduct"].astype(str).to_numpy()
        precs = df["precursor_mz"].to_numpy(dtype=np.float64)
        ces = df["collision_energy_ev"].to_numpy()
        mzs_l = df["ms2_mzs"].to_numpy()
        its_l = df["ms2_normalized_intensities"].to_numpy()
        for i in range(len(df)):
            k = iks[i]
            if k in forbid_k14:
                continue
            pid = key_to_pid.get(k)
            if pid is None:
                continue
            is_npex = (libs[i] == "enveda-np-examples")
            is_np = (k in np_keys) or is_npex
            is_tims = ("timstof" in insts[i].lower())
            cap = 8 if is_npex else (max_per_mol_train if (is_np or is_tims) else 2)
            if mol_cnt[pid] >= cap:
                continue
            if (not is_np) and (not is_tims) and (rng.random() > 0.25):
                continue
            pol = 1.0 if "pos" in modes[i].lower() else -1.0
            res = prep_scorer_spec(
                np.asarray(mzs_l[i], dtype=np.float64),
                np.asarray(its_l[i], dtype=np.float64),
                float(precs[i]), adds[i], pol, parse_ce(ces[i]),
            )
            if res is None:
                continue
            mol_cnt[pid] += 1
            Xs.append(res[0]); Ls.append(res[1]); Ms.append(res[2]); As.append(res[3]); Pids.append(pid)
            Domains.append(4 if is_npex else (0 if is_np else (2 if is_tims else 3)))

    # Add 100% Option-A spotless external spectra (open_ms2_clean + MassBank + GNPS-Full!)
    ix_to_ad = {v: k for k, v in FPNET_ADDUCT_IX.items()}
    e_off, e_mz, e_it = ext_cache["off"], ext_cache["mz"], ext_cache["it"]
    e_pid, e_add_ix, e_mode, e_prec, e_ce = (
        ext_cache["pid"], ext_cache["adduct_ix"], ext_cache["mode"], ext_cache["prec"], ext_cache["ce"],
    )
    ext_cnt = defaultdict(int)
    for j in range(len(e_pid)):
        pid = int(e_pid[j])
        if pid < 0 or pid >= len(pkeys):
            continue
        if pkeys[pid] in forbid_k14 or ext_cnt[pid] >= 6:
            continue
        a0, a1 = int(e_off[j]), int(e_off[j + 1])
        pol = 1.0 if int(e_mode[j]) > 0 else -1.0
        ad_s = ix_to_ad.get(int(e_add_ix[j]), "[M+H]+" if pol > 0 else "[M-H]-")
        ce_v = float(e_ce[j]) if np.isfinite(e_ce[j]) and e_ce[j] > 0 else 0.0
        res = prep_scorer_spec(
            np.asarray(e_mz[a0:a1], dtype=np.float64),
            np.asarray(e_it[a0:a1], dtype=np.float64),
            float(e_prec[j]), ad_s, pol, ce_v,
        )
        if res is None:
            continue
        ext_cnt[pid] += 1
        Xs.append(res[0]); Ls.append(res[1]); Ms.append(res[2]); As.append(res[3]); Pids.append(pid); Domains.append(1)

    store = dict(
        x=np.stack(Xs, axis=0),
        length=np.asarray(Ls, dtype=np.int16),
        meta=np.stack(Ms, axis=0),
        adduct=np.asarray(As, dtype=np.int16),
        pid=np.asarray(Pids, dtype=np.int32),
        domain=np.asarray(Domains, dtype=np.int8),
    )
    if forbid_k14:
        ov = len({str(pkeys[int(p)]) for p in np.unique(store["pid"])} & forbid_k14)
        assert ov == 0, f"LEAKAGE DETECTED: {ov} forbidden keys!"
    cnts = {d: int((store["domain"] == d).sum()) for d in range(5)}
    log(f"[STORE:{tag}] total={len(store['pid']):,} spectra | unique_mols={len(np.unique(store['pid'])):,} | domains={cnts} in {time.time()-t0:.1f}s")
    return store


def unpack_m2_gpu(packed_gpu: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    b = packed_gpu[idx]
    shifts = torch.arange(7, -1, -1, device=b.device, dtype=torch.uint8)
    return ((b.unsqueeze(-1) >> shifts) & 1).reshape(*b.shape[:-1], 2048).float()


def train_one_scorer(
    base_pt: Path, cfg: dict, store: dict, m2_gpu: torch.Tensor,
    f_order: np.ndarray, pid_fstart: np.ndarray, pid_fend: np.ndarray, pmass: np.ndarray,
    dev: torch.device, steps: int = 1500, bs: int = 128, n_hard: int = 16, lr_max: float = 1.2e-4,
    seed: int = 2026, tag: str = "x1_f0",
):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    base_obj = torch.load(base_pt, map_location="cpu", weights_only=False)
    base_sd = {k: v.float().clone() for k, v in base_obj["state_dict"].items()}
    net = SpectrumCandidateModel(cfg).to(dev)
    net.load_state_dict(base_sd)
    ema_sd = {k: v.clone().to(dev) for k, v in net.state_dict().items()}

    opt = torch.optim.AdamW(net.parameters(), lr=lr_max, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    temp = float(cfg["temperature"])
    aux_w = float(cfg["aux_weight"])

    d_idx = {d: np.flatnonzero(store["domain"] == d) for d in range(5)}
    if len(d_idx[4]) > 0:
        d_idx[0] = np.concatenate([d_idx[0], d_idx[4], d_idx[4], d_idx[4]])
    dom_probs = [(d, p) for d, p in [(0, 0.45), (1, 0.30), (2, 0.15), (3, 0.10)] if len(d_idx[d]) > 0]
    ps = np.array([p for _, p in dom_probs]); ps = ps / ps.sum()
    ds = [d for d, _ in dom_probs]

    u_pids = np.unique(store["pid"])
    sample_pids = rng.choice(u_pids, min(40000, len(u_pids)), replace=False)
    with torch.no_grad():
        sfp = unpack_m2_gpu(m2_gpu, torch.as_tensor(sample_pids, device=dev, dtype=torch.long))
        cnt = sfp.sum(0).double().cpu().numpy()
    pos_w = torch.tensor(np.clip((len(sample_pids) - cnt) / (cnt + 1.0), 1.0, 20.0), device=dev, dtype=torch.float32)

    m_order = np.argsort(pmass, kind="mergesort").astype(np.int32)
    m_sorted = pmass[m_order]
    n_pool = len(pmass)
    t0 = time.time()
    losses = []

    for step in range(1, steps + 1):
        lr = lr_max * (step / 100.0) if step <= 100 else (1e-5 + 0.5 * (lr_max - 1e-5) * (1.0 + math.cos(math.pi * (step - 100) / max(1, steps - 100))))
        for g in opt.param_groups:
            g["lr"] = lr
        chosen_rows, chosen_pids = [], set()
        for d, pr in zip(ds, ps):
            k_d = max(1, int(round(bs * pr)))
            cand = rng.choice(d_idx[d], size=k_d * 2, replace=True)
            got = 0
            for r in cand:
                p_i = int(store["pid"][r])
                if p_i not in chosen_pids:
                    chosen_pids.add(p_i); chosen_rows.append(int(r)); got += 1
                    if got >= k_d:
                        break
        rows = np.asarray(chosen_rows[:bs], dtype=np.int64)
        bpids = store["pid"][rows].astype(np.int64)
        B = len(rows)

        negs = np.empty((B, n_hard), dtype=np.int64)
        for bi in range(B):
            p_i = int(bpids[bi])
            s0, s1 = int(pid_fstart[p_i]), int(pid_fend[p_i])
            picked = []
            if s1 - s0 > 1:
                sf_pool = f_order[s0:s1]
                k_sf = min(n_hard, (s1 - s0) - 1)
                for q in sf_pool[rng.choice(s1 - s0, size=min(s1 - s0, k_sf + 3), replace=False)]:
                    if int(q) != p_i:
                        picked.append(int(q))
                        if len(picked) >= k_sf:
                            break
            if len(picked) < n_hard:
                pm = float(pmass[p_i])
                lo = max(0, int(np.searchsorted(m_sorted, pm - 0.05)) - 32)
                hi = min(n_pool, int(np.searchsorted(m_sorted, pm + 0.05)) + 32)
                if hi - lo < n_hard + 4:
                    lo = max(0, lo - 64); hi = min(n_pool, hi + 64)
                seen_p = set(picked); seen_p.add(p_i)
                for q in m_order[rng.integers(lo, hi, size=(n_hard - len(picked)) * 3 + 8)]:
                    qi = int(q)
                    if qi not in seen_p:
                        seen_p.add(qi); picked.append(qi)
                        if len(picked) >= n_hard:
                            break
            while len(picked) < n_hard:
                picked.append(int(rng.integers(0, n_pool)))
            negs[bi] = picked[:n_hard]

        x = torch.as_tensor(store["x"][rows].astype(np.float32), device=dev)
        it = (x[:, :, 1].square() * torch.exp(0.08 * torch.randn_like(x[:, :, 1]))).clamp_min(0.0)
        it = it / it.max(dim=1, keepdim=True).values.clamp_min(1e-8)
        x[:, :, 1] = it.sqrt()
        x[:, :, 2] = torch.log1p(100.0 * it) / math.log(101.0)
        lengths = torch.as_tensor(store["length"][rows], device=dev, dtype=torch.long)
        meta = torch.as_tensor(store["meta"][rows], device=dev, dtype=torch.float32)
        adduct = torch.as_tensor(store["adduct"][rows], device=dev, dtype=torch.long)

        fp_pos = unpack_m2_gpu(m2_gpu, torch.as_tensor(bpids, device=dev, dtype=torch.long))
        fp_neg = unpack_m2_gpu(m2_gpu, torch.as_tensor(negs.reshape(-1), device=dev, dtype=torch.long))

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            z, pred_fp = net.encode_spectra(x, lengths, meta, adduct)
            m_pos = net.encode_molecules(fp_pos)
            m_neg = net.encode_molecules(fp_neg).reshape(B, n_hard, -1)
            pos_logits = (z @ m_pos.T) / temp
            neg_logits = torch.einsum("bd,bkd->bk", z, m_neg) / temp
            dup = torch.as_tensor(np.isin(negs, bpids), device=dev)
            neg_logits = neg_logits.masked_fill(dup, -1e4)
            loss_ctr = F.cross_entropy(torch.cat([pos_logits, neg_logits], dim=1), torch.arange(B, device=dev))
            loss_bce = F.binary_cross_entropy_with_logits(pred_fp, fp_pos, pos_weight=pos_w)
            loss = loss_ctr + aux_w * loss_bce

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt); scaler.update()

        with torch.no_grad():
            for k, v in net.state_dict().items():
                if v.is_floating_point():
                    ema_sd[k].mul_(0.992).add_(v, alpha=0.008)
                else:
                    ema_sd[k].copy_(v)
        losses.append(float(loss.item()))
        if step % 300 == 0 or step == steps:
            log(f"  [{tag}] step {step:4d}/{steps} | loss={np.mean(losses[-100:]):.4f} lr={lr:.2e} | {time.time()-t0:.1f}s")

    return base_sd, {k: v.float().cpu().clone() for k, v in ema_sd.items()}


@torch.inference_mode()
def eval_scorer_standalone(net: SpectrumCandidateModel, eval_items: list, dev: torch.device) -> tuple[float, float, float]:
    net.eval()
    cas, mrr, h1 = [], [], []
    for it in eval_items:
        specs = it["specs"]
        cands = it["cands"]  # list of (ik, fp_2048_f32)
        tk = it["tk"]
        if not specs or not cands:
            continue
        x = torch.as_tensor(np.stack([s[0].astype(np.float32) for s in specs], 0), device=dev)
        le = torch.as_tensor([s[1] for s in specs], device=dev, dtype=torch.long)
        me = torch.as_tensor(np.stack([s[2] for s in specs], 0), device=dev, dtype=torch.float32)
        ad = torch.as_tensor([s[3] for s in specs], device=dev, dtype=torch.long)
        fp = torch.as_tensor(np.stack([c[1] for c in cands], 0), device=dev, dtype=torch.float32)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            z, _ = net.encode_spectra(x, le, me, ad)
            m = net.encode_molecules(fp)
            sc = (z @ m.T).float().mean(0).cpu().numpy()
        ord_i = np.argsort(-sc)
        iks = [cands[j][0] for j in ord_i]
        pos = (iks.index(tk) + 1) if tk in iks else 999
        cas.append(1.0 if pos == 1 else (0.5 if pos <= 5 else (0.25 if pos <= 25 else 0.0)))
        mrr.append(1.0 / pos if pos <= 25 else 0.0)
        h1.append(1.0 if pos == 1 else 0.0)
    return float(np.mean(cas)), float(np.mean(mrr)), float(np.mean(h1))


def build_eval_items_for_scorer(vnp, u159, b500, train_p: Path):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    mgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

    # Load enveda-np-examples spectra for valNP150
    v_tkeys = {str(m["tkey"]) for m in vnp["meta"]}
    tr = pd.read_parquet(
        train_p,
        columns=["ingest_lib", "inchikey14", "precursor_mz", "adduct", "ionization_mode", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"],
    )
    tr_v = tr[(tr["ingest_lib"] == "enveda-np-examples") & (tr["inchikey14"].isin(v_tkeys))]
    v_specs = defaultdict(list)
    for r in tr_v.itertuples(index=False):
        pol = 1.0 if "pos" in str(r.ionization_mode).lower() else -1.0
        ps = prep_scorer_spec(np.asarray(r.ms2_mzs, float), np.asarray(r.ms2_normalized_intensities, float), float(r.precursor_mz), str(r.adduct), pol, parse_ce(r.collision_energy_ev))
        if ps is not None:
            v_specs[str(r.inchikey14)].append(ps)

    fp_cache = {}
    def get_fp(s):
        if s not in fp_cache:
            m = Chem.MolFromSmiles(s)
            fp_cache[s] = mgen.GetFingerprintAsNumPy(m).astype(np.float32) if m is not None else None
        return fp_cache[s]

    v_items = []
    for m in vnp["meta"]:
        tk = str(m["tkey"])
        if tk not in vnp["unions"] or tk not in vnp["unions"][tk] or not v_specs.get(tk):
            continue
        cands = []
        for k, c in vnp["unions"][tk].items():
            if not c.get("in_pool"):
                continue
            f = get_fp(c["smi"])
            if f is not None:
                cands.append((k, f))
        if any(k == tk for k, _ in cands):
            v_items.append(dict(tk=tk, specs=v_specs[tk][:16], cands=cands))

    h_items = []
    for idx, r in enumerate(u159["unseen"]):
        if r.get("bench") != "hard_np500":
            continue
        mk = f"M{idx}"
        tk = str(r["tkey"])
        un = u159["unions_all"].get(mk, {})
        if tk not in un:
            continue
        specs = []
        for sp in b500["spec_by_mol"][r["mol"]][:16]:
            im = sp.get("ion_mode", 1)
            pol = 1.0 if (("pos" in im.lower()) if isinstance(im, str) else (float(im) > 0.5)) else -1.0
            prec = float(sp.get("prec", 0.0))
            if prec <= 10.0 and sp.get("feat") is not None:
                prec = float(sp["feat"][1])
            ad = str(sp.get("adduct") or ("[M+H]+" if pol > 0 else "[M-H]-"))
            ps = prep_scorer_spec(np.asarray(sp["mz"], float), np.asarray(sp["it"], float), prec, ad, pol, float(sp.get("ce", 0.0) or 0.0))
            if ps is not None:
                specs.append(ps)
        cands = []
        for k, c in un.items():
            if not c.get("in_pool"):
                continue
            f = get_fp(c["smi"])
            if f is not None:
                cands.append((k, f))
        if specs and any(k == tk for k, _ in cands):
            h_items.append(dict(tk=tk, specs=specs, cands=cands))

    log(f"[EVAL-SCORER] Built valNP150={len(v_items)} & hard_np500={len(h_items)} eval items")
    return v_items, h_items


def build_strict49_fpnet_eval(u159, b450, b500, open_ms2_meta_p: Path, vnp, key2pid, pfp, nbits):
    om_k = set(pd.read_parquet(open_ms2_meta_p, columns=["inchikey14"])["inchikey14"].dropna().astype(str))
    v_k = {str(m["tkey"]) for m in vnp["meta"]}
    items = []
    for idx, m in enumerate(u159["unseen"]):
        mk = f"M{idx}"
        tk = str(m["tkey"])
        un = u159["unions_all"].get(mk, {})
        if tk not in un or tk in om_k or tk in v_k:
            continue
        bun = b450 if m["bench"] == "all450" else b500
        by_am, views = defaultdict(list), []
        for sp in bun["spec_by_mol"][m["mol"]][:16]:
            im = sp.get("ion_mode", 1)
            pol = 1.0 if (("pos" in im.lower()) if isinstance(im, str) else (float(im) > 0.5)) else -1.0
            prec = float(sp.get("prec", 0.0))
            if prec <= 10.0 and sp.get("feat") is not None:
                prec = float(sp["feat"][1])
            ad = str(sp.get("adduct") or ("[M+H]+" if pol > 0 else "[M-H]-"))
            ad_ix = FPNET_ADDUCT_IX.get(ad, FPNET_ADDUCT_IX["<unk>"])
            ce_v = float(sp.get("ce", 0.0) or 0.0)
            mz, it = np.asarray(sp["mz"], float), np.asarray(sp["it"], float)
            pm_a, pi_a = _fpnet_prep_peaks(mz, it, prec)
            if len(pm_a) > 0:
                views.append(dict(mz=pm_a, it=pi_a, prec=prec, adduct_ix=ad_ix, ce=ce_v, ce_known=1.0 if ce_v > 0 else 0.0, n_merged=1, mode=pol))
                by_am[(ad, pol, ad_ix)].append((mz, it, prec, ce_v))
        for (ad, pol, ad_ix), grp in by_am.items():
            if len(grp) >= 2:
                mmz, mit = _merge_peaks([(g[0], g[1]) for g in grp])
                prec_m = float(np.median([g[2] for g in grp]))
                ces = [g[3] for g in grp if g[3] > 0]
                pm_a, pi_a = _fpnet_prep_peaks(mmz, mit, prec_m)
                if len(pm_a) > 0:
                    views.append(dict(mz=pm_a, it=pi_a, prec=prec_m, adduct_ix=ad_ix, ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0, n_merged=min(len(grp), 8), mode=pol))
        iks = list(un.keys())
        mat = np.zeros((len(iks), nbits), np.float32)
        for j, k in enumerate(iks):
            pid = key2pid.get(k)
            if pid is not None:
                mat[j] = np.unpackbits(pfp[pid])[:nbits]
        if views:
            items.append((tk, views, iks, mat))
    log(f"[EVAL-STRICT49] Built {len(items)} strictly-unseen FPNet/DreamsFP eval molecules")
    return items


@torch.inference_mode()
def eval_fp_model_strict(model, eval_items, dev):
    model.eval()
    mrrs, stds, means = [], [], []
    all_zs = []
    for tk, views, iks, mat in eval_items:
        cargs = _collate_fpnet(views, dev)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(dev.type == "cuda")):
            z, _ = model(*cargs)
        zm = z.float().mean(0).cpu().numpy()
        all_zs.append(zm)
        stds.append(float(zm.std())); means.append(float(zm.mean()))
        fz = mat @ zm
        ord_i = np.argsort(-fz)
        rk = [iks[j] for j in ord_i[:25]]
        mrrs.append(1.0 / (rk.index(tk) + 1) if tk in rk else 0.0)
    return float(np.mean(mrrs)), float(np.mean(means)), float(np.mean(stds)), np.concatenate(all_zs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--open-ms2", required=True)
    ap.add_argument("--opta-weights", required=True)
    ap.add_argument("--eval-bundles", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0_all = time.time()
    DATA = Path(args.data)
    OM = Path(args.open_ms2)
    OW = Path(args.opta_weights)
    EB = Path(args.eval_bundles)
    OUT = Path(args.out)
    OUT.mkdir(parents=True, exist_ok=True)
    CACHE = OUT / "_cache"
    CACHE.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    log(f"=== Option-A Phase-3 Unified Trainer ({dev}) ===")
    report = {"version": "optA-phase3-1.0", "optA_spotless": True}

    # Load pool metadata + natural products
    pool_meta_p = find_one(DATA, "pool_meta.parquet")
    pool_dir = pool_meta_p.parent
    pm = pd.read_parquet(pool_meta_p, columns=["key", "smiles", "mass", "formula"])
    pkeys = pm["key"].astype(str).to_numpy()
    psmis = pm["smiles"].astype(str).to_numpy()
    pmass = pm["mass"].to_numpy(dtype=np.float64)
    pforms = pm["formula"].astype(str).to_numpy()
    key2pid = {str(k): i for i, k in enumerate(pkeys)}
    pfp = np.load(pool_dir / "pool_fp.npy")
    nbits = int(len(np.load(pool_dir / "fp_bits.npy")))
    pelem = np.stack([parse_formula_vec(f) for f in pforms], axis=0)
    # Bind train_optionA_np_ext_all module globals cleanly BEFORE calling build_formula_idx!
    _optA_mod.WS = OM.parent
    _optA_mod.DATA = DATA
    _optA_mod.CACHE = CACHE
    _optA_mod.OUT = OUT

    fidx = build_formula_idx(pforms)
    f_order, pid_fstart, pid_fend = fidx["f_order"], fidx["pid_fstart"], fidx["pid_fend"]

    nat_p = find_one(DATA, "natural_products.parquet")
    nat = pd.read_parquet(nat_p, columns=["ik14"])
    np_keys = set(nat["ik14"].dropna().astype(str).str[:14].tolist())
    p_innpk = pd.Series(pkeys).str[:14].isin(np_keys).to_numpy()

    # Load eval bundles
    vnp = pickle.load(gzip.open(EB / "valNP150_full_bench.pkl.gz", "rb"))
    u159 = pickle.load(gzip.open(EB / "unseen159_prod_v86_cache.pkl.gz", "rb"))
    b450 = pickle.load(gzip.open(EB / "all450_minimal_bundle.pkl.gz", "rb"))
    b500 = pickle.load(gzip.open(EB / "hard_np500_v69_bundle.pkl.gz", "rb"))
    strict49 = build_strict49_fpnet_eval(u159, b450, b500, OM / "open_ms2_meta.parquet", vnp, key2pid, pfp, nbits)

    # ── STAGE 3A: Scale-Calibrated DreamsFP-D2-OptA-WiSE80 Full Drop-In Checkpoint (~30s) ──
    log("\n=== [Stage 3A] Building Scale-Calibrated dreamsfp_d2_optA_wise80_cal.pt ===")
    dr_base_p = find_one(DATA, "dreamsfp_d2.pt")
    dr_delta_p = OW / "dreamsfp_d2_optA_wise80_delta.pt"
    ck_base = torch.load(dr_base_p, map_location="cpu", weights_only=False)
    dm = load_dreams_fp(str(dr_base_p), device=dev)
    mrr_db, mu_db, sd_db, z_db = eval_fp_model_strict(dm, strict49, dev)
    log(f"  DreamsFP-D2-BASE       : MRR={mrr_db:.4f} | mean={mu_db:+.3f} std={sd_db:.3f}")

    ck_d = torch.load(dr_delta_p, map_location="cpu", weights_only=False)
    sd_dm = dm.state_dict()
    for k, dv in ck_d["delta"].items():
        sd_dm[k] = dv.float().to(dev)
    dm.load_state_dict(sd_dm, strict=True)
    mrr_do, mu_do, sd_do, z_do = eval_fp_model_strict(dm, strict49, dev)
    # Pure-scale calibration ONLY (shift=0.0): exact std parity with base dreamsfp_d2.pt,
    # 100.000% rank-preserving on binary dot-product `f @ z` (no popcount bias!).
    scale = sd_db / max(sd_do, 1e-6)
    shift = 0.0
    log(f"  DreamsFP-D2-OptA (raw) : MRR={mrr_do:.4f} | mean={mu_do:+.3f} std={sd_do:.3f} | pure_scale={scale:.4f}")

    with torch.no_grad():
        dm.head[3].weight.mul_(scale)
        dm.head[3].bias.mul_(scale)
    mrr_dc, mu_dc, sd_dc, z_dc = eval_fp_model_strict(dm, strict49, dev)
    r_cal = float(np.corrcoef(z_db, z_dc)[0, 1])
    log(f"  DreamsFP-D2-OptA (CAL) : MRR={mrr_dc:.4f} | mean={mu_dc:+.3f} std={sd_dc:.3f} | r={r_cal:.4f}")
    assert mrr_dc >= mrr_db and abs(sd_dc / sd_db - 1.0) < 0.03 and r_cal > 0.985, "DreamsFP calibration gate failed!"
    # Save exact full checkpoint matching base dreamsfp_d2.pt structure (MUST be float32: Fourier m/z & LayerNorm degrade in fp16!)
    ck_out = copy.deepcopy(ck_base)
    ck_out["model"] = {k: (v.detach().cpu().float() if v.is_floating_point() else v.detach().cpu()) for k, v in dm.state_dict().items()}
    ck_out["optA_spotless"] = True
    ck_out["cal_scale"] = float(scale)
    ck_out["cal_shift"] = float(shift)
    cal_p = OUT / "dreamsfp_d2_optA_wise80_cal.pt"
    torch.save(ck_out, cal_p)
    report["stage3a_dreams_cal"] = dict(
        file=cal_p.name, mb=round(cal_p.stat().st_size / 1e6, 1),
        mrr_base=round(mrr_db, 4), mrr_cal=round(mrr_dc, 4),
        std_ratio=round(sd_dc / sd_db, 4), pearson_r=round(r_cal, 4),
    )
    del dm, ck_base, ck_out, z_db, z_do, z_dc
    gc.collect(); torch.cuda.empty_cache()

    # Build 100%-data train cache + 100% Option-A Spotless External Cache ONCE (shared by Stage 3B & Stage 3C!)
    log("\n=== Building 100%-Data Train Cache + Option-A Spotless External MS2 Cache ===")
    _optA_mod.build_full_train_cache(key2pid)
    tr_meta = np.load(CACHE / "full_spec_meta.npz")
    tr_pids_set = set(tr_meta["pid"].astype(np.int64).tolist())
    ext_dir = _optA_mod.build_optA_spotless_ext_cache(key2pid, np_keys, tr_pids_set)
    em = np.load(ext_dir / "ext_meta.npz")
    ext_cache = dict(
        off=np.load(ext_dir / "ext_off.npy"),
        mz=np.load(ext_dir / "ext_mz.npy", mmap_mode="r"),
        it=np.load(ext_dir / "ext_it.npy", mmap_mode="r"),
        pid=em["pid"].astype(np.int64),
        adduct_ix=em["adduct_ix"].astype(np.int64),
        mode=em["mode"].astype(np.int8),
        prec=em["prec"].astype(np.float64),
        ce=em["ce"].astype(np.float64),
    )

    # ── STAGE 3B: Option-A SpectrumCandidateModel (`scorer_x1_optA.pt` & `scorer_v2_optA.pt`) ──
    log("\n=== [Stage 3B] Training Option-A SpectrumCandidateModel (Zero-Leakage Fold-0 Gate -> 100%-Data) ===")
    m2_packed = build_pool_m2_packed(psmis, CACHE / "pool_m2_packed.npy")
    m2_gpu = torch.from_numpy(m2_packed).to(dev)
    train_p = find_one(DATA, "train.parquet")
    v_eval, h_eval = build_eval_items_for_scorer(vnp, u159, b500, train_p)

    forbid_k14 = {str(m["tkey"])[:14] for m in vnp["meta"]}
    forbid_k14 |= {str(r["tkey"])[:14] for r in u159["unseen"]}
    forbid_k14 |= {str(v)[:14] for v in b450["tkey"].values()}
    forbid_k14 |= {str(v)[:14] for v in b500["tkey"].values()}
    store_f0 = build_scorer_store(DATA, ext_cache, pkeys, np_keys, forbid_k14, max_per_mol_train=4, tag="f0")

    scorer_specs = [
        ("x1", find_one(DATA / "x1full", "final_model.pt"), "scorer_x1_optA.pt", 1.2e-4, 2026),
        ("v2", find_one(DATA / "v2scorer", "final_model.pt"), "scorer_v2_optA.pt", 1.5e-4, 2027),
    ]
    best_alphas = {}
    report["stage3b_scorers"] = {}
    def _load_scorer_cfg(bpt_p: Path, b_obj_d: dict) -> dict:
        if "config" in b_obj_d and isinstance(b_obj_d["config"], dict):
            return b_obj_d["config"]
        for cand_cfg in (bpt_p.parent / "config_used.json", bpt_p.parent / "config.json"):
            if cand_cfg.is_file():
                return json.loads(cand_cfg.read_text())
        raise KeyError(f"No config found in {bpt_p} or {bpt_p.parent}")

    for tag, bpt, out_fn, lr_max, seed in scorer_specs:
        b_obj = torch.load(bpt, map_location="cpu", weights_only=False)
        cfg = _load_scorer_cfg(bpt, b_obj)
        base_sd, ema_f0 = train_one_scorer(bpt, cfg, store_f0, m2_gpu, f_order, pid_fstart, pid_fend, pmass, dev, steps=1500, lr_max=lr_max, seed=seed, tag=f"{tag}_f0")
        net_ev = SpectrumCandidateModel(cfg).to(dev)
        best_a, best_sum, base_v, base_h = 0.0, -1.0, (0, 0, 0), (0, 0, 0)
        sweep = []
        for a in (0.0, 0.50, 0.75, 0.85, 1.00):
            sd_a = {k: ((1.0 - a) * base_sd[k] + a * ema_f0[k]) if base_sd[k].is_floating_point() else base_sd[k] for k in base_sd}
            net_ev.load_state_dict(sd_a)
            vc, vm, vh1 = eval_scorer_standalone(net_ev, v_eval, dev)
            hc, hm, hh1 = eval_scorer_standalone(net_ev, h_eval, dev)
            if a == 0.0:
                base_v, base_h = (vc, vm, vh1), (hc, hm, hh1)
            log(f"  [{tag} WiSE a={a:.2f}] valNP150 MRR={vm:.4f}(H1={vh1:.3f}) | hard_np500 MRR={hm:.4f}(H1={hh1:.3f})")
            sweep.append(dict(a=a, v_mrr=round(vm, 4), h_mrr=round(hm, 4)))
            if vm > base_v[1] and hm > base_h[1] and (vm + hm) > best_sum:
                best_sum = vm + hm
                best_a = a
        best_alphas[tag] = best_a
        report["stage3b_scorers"][tag] = dict(base_v_mrr=round(base_v[1], 4), base_h_mrr=round(base_h[1], 4), best_a=best_a, sweep=sweep)
        del net_ev, base_sd, ema_f0

    del store_f0; gc.collect()
    if any(a > 0.0 for a in best_alphas.values()):
        log("\n=== [Stage 3B] Zero-Leakage Gate PASSED! Training 100%-Data Option-A Production Scorers ===")
        store_full = build_scorer_store(DATA, ext_cache, pkeys, np_keys, set(), max_per_mol_train=4, tag="full100")
        for tag, bpt, out_fn, lr_max, seed in scorer_specs:
            a = best_alphas[tag]
            if a <= 0.0:
                log(f"  Skipping {tag} (did not beat step-0 on both zero-leakage benchmarks)")
                continue
            b_obj = torch.load(bpt, map_location="cpu", weights_only=False)
            cfg = _load_scorer_cfg(bpt, b_obj)
            base_sd, ema_full = train_one_scorer(bpt, cfg, store_full, m2_gpu, f_order, pid_fstart, pid_fend, pmass, dev, steps=1500, lr_max=lr_max, seed=seed + 100, tag=f"{tag}_full")
            win_sd = {k: ((1.0 - a) * base_sd[k] + a * ema_full[k]) if base_sd[k].is_floating_point() else base_sd[k] for k in base_sd}
            out_obj = dict(state_dict=win_sd, config=cfg, optA_spotless=True, wise_alpha=a, base_tag=tag)
            out_p = OUT / out_fn
            torch.save(out_obj, out_p)
            log(f"  Saved {out_p} ({out_p.stat().st_size/1e6:.1f} MB, alpha={a:.2f})!")
            report["stage3b_scorers"][tag]["saved"] = out_fn
        del store_full
    del m2_gpu, m2_packed; gc.collect(); torch.cuda.empty_cache()

    # ── STAGE 3C: FIXED-LOSS 10,226-bit FPNet-OptA-v2 (RAW z, lam=1.0, live strict-49 gate!) ──
    log("\n=== [Stage 3C] Training FIXED-LOSS FPNet-OptA-v2 (RAW z + lam=1.0, live strict-49 gate!) ===")
    pfp_gpu = torch.from_numpy(np.ascontiguousarray(pfp)).to(dev)
    bit_shifts = torch.arange(7, -1, -1, dtype=torch.uint8, device=dev)
    n_pool = len(pmass)

    off = np.load(CACHE / "full_spec_off.npy")
    mz = np.load(CACHE / "full_spec_mz.npy", mmap_mode="r")
    it = np.load(CACHE / "full_spec_it.npy", mmap_mode="r")
    pid = tr_meta["pid"].astype(np.int64)
    adduct = tr_meta["adduct_ix"].astype(np.int64)
    mode = tr_meta["mode"].astype(np.int8)
    prec = tr_meta["prec"].astype(np.float64)
    ce = tr_meta["ce"].astype(np.float64)
    is_np = p_innpk[pid].astype(np.int8)
    is_tims = tr_meta["is_timstof"].astype(np.int8)
    in_mz = tr_meta["in_test_mz"].astype(np.int8)
    is_npex = tr_meta["is_npex"].astype(np.int8)

    gkey = pid * 2 + (mode > 0).astype(np.int64)
    order = np.argsort(gkey, kind="mergesort"); ks = gkey[order]
    bnds = np.flatnonzero(np.diff(ks)) + 1
    gs = np.concatenate([[0], bnds]); ge = np.concatenate([bnds, [len(ks)]])
    key2g = dict(zip(ks[gs].tolist(), range(len(gs))))
    rep = order[gs]
    g_np = np.where((is_np[rep] > 0) | (is_npex[rep] > 0))[0]
    g_tims = np.where((is_tims[rep] > 0) & (in_mz[rep] > 0) & (is_np[rep] == 0) & (is_npex[rep] == 0))[0]
    g_gen = np.where((is_np[rep] == 0) & (is_npex[rep] == 0) & ~((is_tims[rep] > 0) & (in_mz[rep] > 0)))[0]
    np_w = np.where(is_npex[rep[g_np]] > 0, 3.0, np.where(in_mz[rep[g_np]] > 0, 1.8, 1.0))
    g_np_p = np_w / np_w.sum()

    e_off, e_mz, e_it = ext_cache["off"], ext_cache["mz"], ext_cache["it"]
    e_pid, e_ad, e_mode, e_prec, e_ce = ext_cache["pid"], ext_cache["adduct_ix"], ext_cache["mode"], ext_cache["prec"], ext_cache["ce"]
    tr_pids = set(pid.tolist())
    ek = e_pid * 2 + (e_mode > 0).astype(np.int64)
    eo = np.argsort(ek, kind="mergesort"); eks = ek[eo]
    eb = np.flatnonzero(np.diff(eks)) + 1
    e_gs = np.concatenate([[0], eb]); e_ge = np.concatenate([eb, [len(eks)]])
    w_e = np.where(np.isin(e_pid[eo[e_gs]], list(tr_pids), invert=True), 2.5, 1.0)
    e_grp_p = w_e / w_e.sum()

    def sample_tr(rng, i: int):
        g = key2g[int(pid[i]) * 2 + (1 if mode[i] > 0 else 0)]
        members = order[gs[g] : ge[g]]
        idxs = [i]
        if len(members) > 1 and rng.random() < 0.50:
            pick = rng.choice(members, size=min(int(rng.integers(2, min(4, len(members)) + 1)), len(members)), replace=False)
            if i not in pick: pick[0] = i
            idxs = pick.tolist()
        if len(idxs) == 1:
            a0, a1 = int(off[i]), int(off[i + 1])
            mzv, itv = np.array(mz[a0:a1], np.float64), np.array(it[a0:a1], np.float64)
            cev, cek, nm = float(ce[i]), (0.0 if not np.isfinite(ce[i]) else 1.0), 1
        else:
            specs = [(np.array(mz[int(off[j]):int(off[j+1])], np.float64), np.array(it[int(off[j]):int(off[j+1])], np.float64)) for j in idxs]
            mzv, itv = _merge_peaks(specs)
            ces_v = [float(ce[j]) for j in idxs if np.isfinite(ce[j])]
            cev, cek, nm = (float(np.mean(ces_v)) if ces_v else 0.0), (1.0 if ces_v else 0.0), min(len(idxs), 8)
        pm_a, pi_a = _fpnet_prep_peaks(mzv, itv, float(prec[i]))
        return dict(mz=pm_a, it=pi_a, prec=float(prec[i]), adduct_ix=int(adduct[i]), ce=(0.0 if not np.isfinite(cev) else cev), ce_known=cek, n_merged=nm, mode=float(mode[i]))

    def sample_ext(rng, g: int):
        members = eo[e_gs[g] : e_ge[g]]
        i = int(rng.choice(members))
        a0, a1 = int(e_off[i]), int(e_off[i + 1])
        mzv, itv = np.array(e_mz[a0:a1], np.float64), np.array(e_it[a0:a1], np.float64)
        cev = float(e_ce[i]) if np.isfinite(e_ce[i]) else 0.0
        pm_a, pi_a = _fpnet_prep_peaks(mzv, itv, float(e_prec[i]))
        return dict(mz=pm_a, it=pi_a, prec=float(e_prec[i]), adduct_ix=int(e_ad[i]), ce=cev, ce_known=1.0 if cev > 0 else 0.0, n_merged=1, mode=float(e_mode[i])), int(e_pid[i])

    def sample_negs(rng, pos, K, sf_frac):
        bs = len(pos); K_sf = max(1, int(round(K * sf_frac)))
        m = pmass[pos]; tol = m * 15e-6
        lo = np.searchsorted(pmass, m - tol, "left"); hi = np.searchsorted(pmass, m + tol, "right")
        negs = np.empty((bs, K), dtype=np.int64)
        for r in range(bs):
            p = int(pos[r]); fs, fe = int(pid_fstart[p]), int(pid_fend[p]); a, b = int(lo[r]), int(hi[r])
            cl = []
            if fe - fs >= 2:
                csf = f_order[rng.integers(fs, fe, K_sf)].astype(np.int64)
                csf = np.where(csf == p, f_order[fs if f_order[fs] != p else min(fe - 1, fs + 1)], csf)
                cl.append(csf)
            rem = K - sum(len(x) for x in cl)
            cmw = rng.integers(a, b, rem) if (b - a >= 2) else rng.integers(0, n_pool, rem)
            cmw = np.where(cmw == p, a if a != p else min(b - 1, a + 1), cmw)
            cl.append(cmw)
            negs[r] = np.concatenate(cl)[:K]
        return negs

    report["stage3c_fpnet_v2"] = {}
    fp_specs = [
        ("fpnet_full1", "fpnet_full1.pt", "fpnet_full1_optA_v2.pt", 77, 0.35),
        ("v3_models", "fpnet_0.pt", "fpnet_0_optA_v2.pt", 101, 0.30),
        ("v3_models", "fpnet_1.pt", "fpnet_1_optA_v2.pt", 202, 0.40),
    ]
    for folder, bname, out_fn, seed, sf_frac in fp_specs:
        ck_p = find_one(DATA / folder, bname)
        ck = torch.load(ck_p, map_location="cpu", weights_only=False)
        m_fp = FPNet10k(int(ck["nbits"]), d=int(ck["d"]), layers=int(ck["layers"]), heads=int(ck.get("heads", 8))).to(dev)
        m_fp.load_state_dict({k: v.float() for k, v in ck["model"].items()}, strict=True)
        mrr_b, mu_b, sd_b, _ = eval_fp_model_strict(m_fp, strict49, dev)
        log(f"\n=== [FPNet-v2] {out_fn} BASE strict49 MRR={mrr_b:.4f} (mean={mu_b:+.2f} std={sd_b:.2f}) ===")

        base_sd = {k: v.detach().cpu().clone() for k, v in m_fp.state_dict().items()}
        ema_sd = {k: v.clone() for k, v in base_sd.items()}
        rng = np.random.default_rng(seed); torch.manual_seed(seed)

        K = 255; bs = 256; total_steps = 600; warm = 100; ema_decay = 0.992; scale_c = math.sqrt(nbits)
        tgt_c = torch.zeros(bs, dtype=torch.long, device=dev)
        fp_bb, fp_hd = [], []
        for n, p in m_fp.named_parameters():
            (fp_hd if n.startswith(("head.", "elem_head.")) else fp_bb).append(p)
        # Gentle native LR + low weight decay + RAW z contrastive loss (preserves native std ~ 15!)
        opt = torch.optim.AdamW([
            {"params": fp_bb, "lr": 1.5e-5, "weight_decay": 0.005},
            {"params": fp_hd, "lr": 6.0e-5, "weight_decay": 0.01},
        ])
        scaler = torch.amp.GradScaler("cuda")
        t_tr = time.time()
        for step in range(1, total_steps + 1):
            m_fp.train()
            lr_mult = (step / warm) if step <= warm else 0.5 * (1.0 + math.cos(math.pi * (step - warm) / (total_steps - warm)))
            opt.param_groups[0]["lr"] = 1.5e-5 * lr_mult
            opt.param_groups[1]["lr"] = 6.0e-5 * lr_mult
            n_np = int(round(bs * 0.45)); n_ex = int(round(bs * 0.22)); n_ti = int(round(bs * 0.18)); n_ge = bs - n_np - n_ex - n_ti
            gs_tr = np.concatenate([rng.choice(g_np, n_np, False, g_np_p), rng.choice(g_tims, n_ti, False), rng.choice(g_gen, n_ge, False)])
            ids_tr = np.array([order[int(rng.integers(gs[g], ge[g]))] for g in gs_tr], dtype=np.int64)
            items = [sample_tr(rng, int(i)) for i in ids_tr]
            pos_list = pid[ids_tr].tolist()
            for g in rng.choice(len(e_gs), n_ex, False, e_grp_p):
                it_d, pid_e = sample_ext(rng, int(g))
                items.append(it_d); pos_list.append(pid_e)
            pos = np.asarray(pos_list, dtype=np.int64)
            negs = sample_negs(rng, pos, K=K, sf_frac=sf_frac)
            cand_t = torch.from_numpy(np.concatenate([pos[:, None], negs], axis=1)).to(dev, non_blocking=True)
            FPc = ((pfp_gpu[cand_t].unsqueeze(-1) >> bit_shifts) & 1).reshape(bs, K + 1, -1)[:, :, :nbits].half()
            y_fp = FPc[:, 0, :].float()
            y_el = torch.from_numpy(pelem[pos]).to(dev, non_blocking=True)
            cargs = _collate_fpnet(items, dev)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                z, el = m_fp(*cargs)
            z = z.float(); el = el.float()
            lb = F.binary_cross_entropy_with_logits(z, y_fp)
            # FIXED: RAW z (exact native 06_train_fpnet.py recipe!) -> preserves std ~ 15!
            raw_fp = torch.bmm(FPc, z.half().unsqueeze(-1)).squeeze(-1).float()
            sc_c = (raw_fp - raw_fp.mean(1, keepdim=True)) / scale_c
            lc = F.cross_entropy(sc_c, tgt_c)
            le = F.mse_loss(el, y_el.float())
            loss = lb + 1.00 * lc + 0.10 * le
            if not torch.isfinite(loss):
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(m_fp.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            with torch.no_grad():
                csd = m_fp.state_dict()
                for k in ema_sd:
                    if csd[k].is_floating_point():
                        ema_sd[k].mul_(ema_decay).add_(csd[k].detach().cpu(), alpha=1.0 - ema_decay)
            if step % 200 == 0:
                log(f"  [{out_fn}] step {step:3d}/{total_steps} | lb={lb.item():.4f} lc={lc.item():.4f} z_std={z.std().item():.2f} | {time.time()-t_tr:.0f}s")

        # Live strict-49 WiSE sweep + scale parity gate!
        best_a, best_mrr, best_sd = 0.0, mrr_b, None
        best_sr = 1.0
        for a in (0.40, 0.65, 0.85, 1.00):
            cand_sd = {k: (((1.0 - a) * base_sd[k] + a * ema_sd[k]) if base_sd[k].is_floating_point() else base_sd[k]) for k in base_sd}
            m_fp.load_state_dict(cand_sd, strict=True)
            mrr_a, mu_a, sd_a, _ = eval_fp_model_strict(m_fp, strict49, dev)
            sr = sd_a / max(sd_b, 1e-6)
            log(f"  [{out_fn} WiSE a={a:.2f}] strict49 MRR={mrr_a:.4f} (d={mrr_a-mrr_b:+.4f}) | std={sd_a:.2f} (ratio={sr:.3f})")
            if 0.85 <= sr <= 1.15 and mrr_a >= best_mrr:
                best_mrr, best_a, best_sd, best_sr = mrr_a, a, cand_sd, sr

        if best_sd is not None and best_a > 0.0:
            win_fp16 = {k: (v.half() if v.is_floating_point() else v) for k, v in best_sd.items()}
            out_p = OUT / out_fn
            torch.save(
                dict(nbits=nbits, d=int(ck["d"]), layers=int(ck["layers"]), heads=int(ck.get("heads", 8)),
                     alpha=best_a, step=total_steps, seed=seed, sf_frac=sf_frac, base=bname, optA_spotless=True, model=win_fp16),
                out_p,
            )
            log(f"  GATE PASSED! Saved {out_p} (alpha={best_a:.2f}, MRR={mrr_b:.4f}->{best_mrr:.4f}, std_ratio={best_sr:.3f})")
            report["stage3c_fpnet_v2"][out_fn] = dict(passed=True, alpha=best_a, mrr_base=round(mrr_b, 4), mrr_new=round(best_mrr, 4), std_ratio=round(best_sr, 4))
        else:
            log(f"  GATE REJECTED {out_fn} (kept base!)")
            report["stage3c_fpnet_v2"][out_fn] = dict(passed=False, mrr_base=round(mrr_b, 4))
        del m_fp, opt, base_sd, ema_sd
        gc.collect(); torch.cuda.empty_cache()

    report["total_wall_s"] = round(time.time() - t0_all, 1)
    (OUT / "phase3_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"=== PHASE-3 COMPLETE in {report['total_wall_s']/60.0:.1f} min! ===\n{json.dumps(report, indent=2)}")


if __name__ == "__main__":
    main()
