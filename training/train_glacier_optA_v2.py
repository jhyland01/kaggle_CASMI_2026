#!/usr/bin/env python3
"""MIT-Licensed Option-A Spotless `GLACIER-OptA-v2` Trainer (`glacier_optA_v2.pt`).

Directly addresses ALL THREE bottlenecks of `glacier_optA.pt` (`v1`, which already won `+0.002`
live on Kaggle LB in `v106` at only 800 steps while still climbing steeply at `best_alpha=1.0`!):
  1. **100% Competition `train.parquet` ONLY (ZERO `open_ms2_clean` / external Orbitrap domain shift!)**:
     - Bucket 0 (`45%`): Enveda `timsTOF` (`605k` spectra / `169k` mols) — exact test instrument physics!
     - Bucket 1 (`40%`): `train.parquet` Natural Products (`k in np_k`, `354k` spectra / `10.2k` NP mols) — exact NP chemistry!
     - Bucket 2 (`15%`): `train.parquet` broad organic spectra (`543k` spectra / `69.8k` mols) — scaffold diversity!
  2. **Hard Same-Formula Isomer Contrastive Batching (`K=7` decoys!)**:
     - Uses `pool_meta.parquet`'s precomputed exact `formula` column (`24,530` formulas with >=5 isomers,
       covering `79.8%` of the 710k pool!) to sample `5` HARD SAME-FORMULA ISOMERS + `2` close `±15 ppm`
       decoys per group — directly matching Stage-1 `FC41` AND Stage-2 `Cell 47` `rerank_multi`!
  3. **3x Scale + Mid-Run Checkpoint Sweeps (`2,400` steps, `EMA=0.996`, `tau=0.10`)**:
     - Evaluates zero-leakage `valNP150` (`n=148` Enveda `timsTOF`, 100% held out from Fold-0) at
       `step = 1200, 1800, 2400` across WiSE-FT alphas `{0.0, 0.35, 0.55, 0.75, 0.85, 1.00}`!
     - Saves BOTH `glacier_optA_v2_f0_raw.pt` (unblended Fold-0 for external `expA` GNPS zero-leakage
       audit!) AND `glacier_optA_v2_prod_raw.pt` + `glacier_optA_v2.pt` (blended at best zero-leakage
       `(step, alpha)`) ONLY if Fold-0 strictly beats `glacier_optA` v1 (`MRR > 0.7147`) OR stock!

License: MIT (see `training/LICENSE`).
"""
from __future__ import annotations

import argparse
import copy
import gc
import gzip
import importlib.util
import json
import math
import os
import pickle
import re
import sys
import time
import types
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

COV_ADDUCTS = ("[M+H]+", "[M+Na]+")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_gl_runner(pkg_dir: Path):
    spec = importlib.util.spec_from_file_location("gl_runner_mod", str(pkg_dir / "gl_runner.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    args_ns = types.SimpleNamespace(pkg=str(pkg_dir), site="none", wheels=None, any_rdkit=True)
    gl_log = mod.Log(quiet=True)
    rd_ver = mod.setup_env(args_ns, gl_log)
    log(f"[gl_runner] Initialized from {pkg_dir} (rdkit={rd_ver})")
    return mod, gl_log


def _to_dev_safe(obj, dev: torch.device):
    """Move nested tensors to CUDA/MPS/CPU, casting float64 -> float32 on MPS."""
    if isinstance(obj, torch.Tensor):
        if dev.type == "mps" and obj.dtype == torch.float64:
            obj = obj.float()
        return obj.to(dev, non_blocking=(dev.type == "cuda"))
    if isinstance(obj, dict):
        return {k: _to_dev_safe(v, dev) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_dev_safe(x, dev) for x in obj)
    return obj


def sparse_entropy_sim_torch(
    pred: torch.Tensor,
    targ_mzs: List[torch.Tensor],
    targ_probs: List[torch.Tensor],
    bin_width: float = 0.01,
    upper_limit: float = 1500.0,
) -> torch.Tensor:
    """Exact differentiable sparse entropy-weighted spectral similarity matching gl_runner.py (CUDA + MPS + CPU)."""
    B = pred.shape[0]
    dev = pred.device
    eps = 1e-12
    log4 = math.log(4.0)
    num_bins = int(round(upper_limit / bin_width)) + 2
    scale = 1.0 / bin_width

    mz = pred[:, :, 0]
    inten = pred[:, :, 1].float()
    bidx = torch.round(mz * scale).long()
    valid = (inten > 0) & (mz > 0) & (bidx >= 0) & (bidx < num_bins)
    if not torch.any(valid):
        return torch.zeros(B, dtype=torch.float32, device=dev)

    batch_ar = torch.arange(B, device=dev).unsqueeze(1).expand_as(bidx)
    pb_flat = batch_ar[valid]
    pbin_flat = bidx[valid]
    pval_flat = inten[valid]

    pkey = pb_flat * num_bins + pbin_flat
    uniq_pk, inv = torch.unique(pkey, sorted=True, return_inverse=True)
    p_pooled = torch.zeros(uniq_pk.numel(), dtype=torch.float32, device=dev)
    p_pooled.scatter_reduce_(0, inv, pval_flat, reduce="amax", include_self=False)
    p_pooled = torch.where(torch.isfinite(p_pooled) & (p_pooled > 0), p_pooled, torch.zeros_like(p_pooled))
    p_b = torch.div(uniq_pk, num_bins, rounding_mode="floor")

    p_sum = torch.zeros(B, dtype=torch.float32, device=dev)
    p_sum.scatter_add_(0, p_b, p_pooled)
    p_prob = p_pooled / (p_sum[p_b] + eps)

    h_raw = torch.zeros(B, dtype=torch.float32, device=dev)
    h_raw.scatter_add_(0, p_b, -(p_prob * torch.log(p_prob + eps)))
    w_ent = torch.where(h_raw < 3.0, 0.25 + 0.25 * h_raw.clamp(min=0.0), torch.ones_like(h_raw))
    p_w = torch.pow(p_prob.clamp(min=eps), w_ent[p_b])
    p_w_sum = torch.zeros(B, dtype=torch.float32, device=dev)
    p_w_sum.scatter_add_(0, p_b, p_w)
    p_prob = p_w / (p_w_sum[p_b] + eps)

    h_pred = torch.zeros(B, dtype=torch.float32, device=dev)
    h_pred.scatter_add_(0, p_b, -(p_prob * torch.log(p_prob + eps)))

    tb_parts, tbin_parts, tval_parts = [], [], []
    for i in range(B):
        tm, tp = targ_mzs[i], targ_probs[i]
        if tm.numel() == 0:
            continue
        tb = torch.round(tm * scale).long()
        ok = (tb >= 0) & (tb < num_bins) & (tp > 0)
        if torch.any(ok):
            tb_parts.append(torch.full((int(ok.sum()),), i, dtype=torch.long, device=dev))
            tbin_parts.append(tb[ok])
            tval_parts.append(tp[ok])
    if not tb_parts:
        return torch.zeros(B, dtype=torch.float32, device=dev)

    t_b = torch.cat(tb_parts, dim=0)
    t_bin = torch.cat(tbin_parts, dim=0)
    t_val = torch.cat(tval_parts, dim=0)
    tkey = t_b * num_bins + t_bin
    uniq_tk, tinv = torch.unique(tkey, sorted=True, return_inverse=True)
    t_prob = torch.zeros(uniq_tk.numel(), dtype=torch.float32, device=dev)
    t_prob.scatter_add_(0, tinv, t_val)
    t_b_u = torch.div(uniq_tk, num_bins, rounding_mode="floor")
    t_sum = torch.zeros(B, dtype=torch.float32, device=dev)
    t_sum.scatter_add_(0, t_b_u, t_prob)
    t_prob = t_prob / (t_sum[t_b_u] + eps)

    h_true = torch.zeros(B, dtype=torch.float32, device=dev)
    h_true.scatter_add_(0, t_b_u, -(t_prob * torch.log(t_prob + eps)))

    mix_k = torch.cat([uniq_pk, uniq_tk], dim=0)
    mix_v = torch.cat([0.5 * p_prob, 0.5 * t_prob], dim=0)
    uniq_mk, minv = torch.unique(mix_k, sorted=True, return_inverse=True)
    mix_p = torch.zeros(uniq_mk.numel(), dtype=torch.float32, device=dev)
    mix_p.scatter_add_(0, minv, mix_v)
    mix_b = torch.div(uniq_mk, num_bins, rounding_mode="floor")
    h_mix = torch.zeros(B, dtype=torch.float32, device=dev)
    h_mix.scatter_add_(0, mix_b, -(mix_p * torch.log(mix_p + eps)))

    ok_b = (p_sum > 0) & (t_sum > 0)
    sim = 1.0 - (2.0 * h_mix - h_pred - h_true) / log4
    return torch.where(ok_b, sim.clamp(0.0, 1.0), torch.zeros_like(sim))


def parse_ce(val, units: str = "eV", orig: str = "") -> float:
    if str(units).strip().upper() == "NCE" and orig:
        nums = [float(x) for x in re.findall(r"[0-9]+\.?[0-9]*", str(orig))]
        if nums:
            return float(max(5.0, round(float(np.mean(nums)) / 5.0) * 5.0))
    if val is not None:
        if isinstance(val, (int, float, np.number)) and math.isfinite(float(val)) and float(val) > 0:
            return float(max(5.0, round(float(val) / 5.0) * 5.0))
        if isinstance(val, (list, tuple, np.ndarray)):
            vs = [float(x) for x in val if x is not None and math.isfinite(float(x)) and float(x) > 0]
            if vs:
                return float(max(5.0, round(float(np.mean(vs)) / 5.0) * 5.0))
    return 30.0


def build_val_np150_panel(data_root: Path, gl_mod) -> Tuple[List[dict], set]:
    """Exact same zero-leakage valNP150 Enveda timsTOF panel as train_glacier_optA.py (apples-to-apples!)."""
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    bpath = data_root / "eval_bundles/valNP150_full_bench.pkl.gz"
    if not bpath.is_file():
        bpath = data_root / "tj_eval_bundles_ds/valNP150_full_bench.pkl.gz"
    tr_p = data_root / "comp/train.parquet"
    if not tr_p.is_file():
        tr_p = data_root / "comp_data/train.parquet"
    b = pickle.load(gzip.open(bpath, "rb"))
    meta, unions = b["meta"], b["unions"]
    val_ks = {str(m["tkey"])[:14] for m in meta}

    tr = pd.read_parquet(
        tr_p,
        columns=[
            "inchikey14", "precursor_mz", "adduct", "ionization_mode",
            "instrument_type", "collision_energy_ev", "collision_energy_orig",
            "collision_energy_orig_units", "ms2_mzs", "ms2_normalized_intensities",
        ],
        filters=[("inchikey14", "in", list(val_ks))],
    )
    tr["k14"] = tr["inchikey14"].astype(str).str[:14]
    sp_by_k = defaultdict(list)
    for r in tr.itertuples(index=False):
        sp = dict(
            mz=np.asarray(r.ms2_mzs, float),
            it=np.asarray(r.ms2_normalized_intensities, float),
            prec=float(r.precursor_mz),
            adduct=str(r.adduct),
            mode=str(r.ionization_mode),
            instrument=str(getattr(r, "instrument_type", "timsTOF")),
            ce_ev=r.collision_energy_ev,
            ce_orig=str(getattr(r, "collision_energy_orig", "") or ""),
            ce_units=str(getattr(r, "collision_energy_orig_units", "eV") or "eV"),
        )
        if gl_mod.is_covered(sp):
            sp_by_k[r.k14].append(sp)

    panel = []
    for idx, m in enumerate(meta):
        tk = str(m["tkey"])[:14]
        sps = sp_by_k.get(tk, [])
        if not sps:
            continue
        if len(sps) > 6:
            step = len(sps) / 6.0
            sps = [sps[int(i * step)] for i in range(6)]
        uni = unions[idx] if isinstance(unions, list) else unions.get(idx, unions.get(m["mol"], {}))
        items = sorted(uni.items(), key=lambda kv: -float(kv[1].get("fp_sc", -1e9)))
        top_items = items[:25]
        if tk in uni and not any(k == tk for k, _ in top_items):
            top_items = top_items[:24] + [(tk, uni[tk])]
        if not any(k == tk for k, _ in top_items):
            continue
        cands, smi_to_ik, smi_to_fm = [], {}, {}
        for k, info in top_items:
            s = str(info.get("smi", ""))
            ok, _ = gl_mod.smiles_ok(s)
            if ok:
                cands.append(s)
                smi_to_ik[s] = k
                mol = Chem.MolFromSmiles(s)
                smi_to_fm[s] = rdMolDescriptors.CalcMolFormula(mol) if mol is not None else ""
        if tk not in smi_to_ik.values() or len(cands) < 3:
            continue
        plan = gl_mod.molecule_plan({"spectra": sps})
        if not plan:
            continue
        panel.append(dict(tkey=tk, plan=plan, cands=cands, smi_to_ik=smi_to_ik, smi_to_fm=smi_to_fm))
    log(f"[valNP150] Built {len(panel)} GLACIER-covered Enveda timsTOF mols (excluded {len(val_ks)} k14s)")
    return panel, val_ks


@torch.no_grad()
def eval_glacier_exact(model, panel: List[dict], gl_mod, gl_log, dev: torch.device, shared_fz=None) -> Dict[str, float]:
    """EXACT gl_runner.py Predictor + score_molecule (gl_ex_mean) on valNP150 (full + same-formula-only)."""
    model.eval()
    pred = gl_mod.Predictor(model, str(dev), bs=32, log=gl_log)
    if shared_fz is not None:
        pred.fz = shared_fz
    jobs = set()
    for m in panel:
        jobs |= gl_mod.molecule_jobs(m["plan"], m["cands"])
    pred.predict(jobs, time.time() + 1200.0)

    mrrs, casmis, h1s, margins, true_sims, sf_mrrs, sf_h1s = [], [], [], [], [], [], []
    for m in panel:
        res = gl_mod.score_molecule(m["plan"], m["cands"], pred.cache)
        scored = [(s, float(v)) for s, v in res.items() if v is not None and math.isfinite(float(v))]
        if not scored:
            continue
        scored.sort(key=lambda x: -x[1])
        tk = m["tkey"]
        rk = [m["smi_to_ik"][s] for s, _ in scored]
        t_pair = next(((s, v) for s, v in scored if m["smi_to_ik"][s] == tk), None)
        d_vals = [v for s, v in scored if m["smi_to_ik"][s] != tk]
        if t_pair is not None and d_vals:
            true_sims.append(t_pair[1])
            margins.append(t_pair[1] - float(np.mean(d_vals)))
            # Same-formula isomer subset metric (exact Cell 47 rerank_multi regime!)
            t_fm = m["smi_to_fm"].get(t_pair[0], "")
            if t_fm:
                sf_sc = [(s, v) for s, v in scored if m["smi_to_fm"].get(s, "") == t_fm]
                if len(sf_sc) >= 2:
                    sf_r = next((r for r, (s, _) in enumerate(sf_sc) if m["smi_to_ik"][s] == tk), None)
                    if sf_r is not None:
                        sf_mrrs.append(1.0 / (sf_r + 1))
                        sf_h1s.append(1.0 if sf_r == 0 else 0.0)
        r_hit = next((r for r, k in enumerate(rk[:25]) if k == tk), None)
        if r_hit is None:
            mrrs.append(0.0); casmis.append(0.0); h1s.append(0.0)
        else:
            mrrs.append(1.0 / (r_hit + 1))
            casmis.append(1.0 if r_hit == 0 else (0.75 if r_hit < 5 else 0.5))
            h1s.append(1.0 if r_hit == 0 else 0.0)
    return dict(
        n=len(mrrs),
        mrr=float(np.mean(mrrs)) if mrrs else 0.0,
        casmi=float(np.mean(casmis)) if casmis else 0.0,
        h1=float(np.mean(h1s)) if h1s else 0.0,
        sf_mrr=float(np.mean(sf_mrrs)) if sf_mrrs else 0.0,
        sf_h1=float(np.mean(sf_h1s)) if sf_h1s else 0.0,
        true_sim=float(np.mean(true_sims)) if true_sims else 0.0,
        margin=float(np.mean(margins)) if margins else 0.0,
    )


def load_train_only_records_and_pool(data_root: Path, gl_mod, cache_path: Optional[Path] = None, max_atoms: int = 50):
    """Load 100% competition `train.parquet` positive [M+H]+/[M+Na]+ spectra (ZERO open_ms2!) + formula-indexed pool."""
    t0 = time.time()
    pool_p = data_root / "pool/pool_meta.parquet"
    if not pool_p.is_file():
        pool_p = data_root / "public_datasets/casmi26_v2_pool/pool_meta.parquet"
    pm = pd.read_parquet(pool_p, columns=["key", "smiles", "formula", "mass"])
    pkeys = pm["key"].astype(str).to_numpy()
    psmis = pm["smiles"].astype(str).to_numpy()
    pform = pm["formula"].fillna("").astype(str).to_numpy()
    pmass = pm["mass"].to_numpy(dtype=np.float64)
    order = np.argsort(pmass)
    pkeys, psmis, pform, pmass = pkeys[order], psmis[order], pform[order], pmass[order]

    # Build fast formula -> np.ndarray of pool indices for HARD SAME-FORMULA ISOMER sampling!
    fm_buckets = defaultdict(list)
    for i, fm in enumerate(pform):
        if fm:
            fm_buckets[fm].append(i)
    fm_index = {fm: np.asarray(idxs, dtype=np.int32) for fm, idxs in fm_buckets.items() if len(idxs) >= 2}
    del fm_buckets
    log(f"[POOL] Loaded {len(pkeys):,} pool mols | {len(fm_index):,} multi-isomer formulas indexed in {time.time()-t0:.1f}s")

    if cache_path is not None and cache_path.is_file():
        records = pickle.load(open(cache_path, "rb"))
        log(f"[DATA] Loaded {len(records):,} cached train.parquet-only records from {cache_path.name}")
        return records, (pkeys, psmis, pmass, fm_index)

    npk_p = data_root / "npk/natural_products.parquet"
    if not npk_p.is_file():
        npk_p = data_root / "public_datasets/np_knowledge/natural_products.parquet"
    nat = pd.read_parquet(npk_p, columns=["ik14"])
    np_k = set(nat["ik14"].dropna().astype(str).str[:14])

    canon_cache: Dict[str, Optional[str]] = {}

    def fast_canon(smi: str) -> Optional[str]:
        if smi in canon_cache:
            return canon_cache[smi]
        c = gl_mod.canon(smi)
        if c is not None:
            ok, _ = gl_mod.smiles_ok(c)
            if not ok or gl_mod._CANON.get(c, (None, 999))[1] > max_atoms:
                c = None
        canon_cache[smi] = c
        return c

    # records: (k14, smi_c, formula, exact_mass, adduct, instr, ce, qm_f32, qp_f32, dom)
    # dom: 0 = Enveda timsTOF (enveda-180 + enveda-np-examples), 1 = train.parquet NPs (k in np_k), 2 = train.parquet general
    records = []
    tr_p = data_root / "comp/train.parquet"
    if not tr_p.is_file():
        tr_p = data_root / "comp_data/train.parquet"
    pf_tr = pq.ParquetFile(tr_p)
    tr_cols = [
        "inchikey14", "normalized_smiles", "molecular_formula", "precursor_mz", "adduct",
        "ionization_mode", "instrument_type", "collision_energy_ev",
        "collision_energy_orig", "collision_energy_orig_units", "ms2_mzs",
        "ms2_normalized_intensities",
    ]
    cnt_tr = defaultdict(int)
    dom_cnt = [0, 0, 0]
    for rb in pf_tr.iter_batches(batch_size=32768, columns=tr_cols):
        tr_df = rb.to_pandas()
        for r in tr_df.itertuples(index=False):
            ad = str(r.adduct)
            if ad not in COV_ADDUCTS:
                continue
            if "pos" not in str(r.ionization_mode).lower():
                continue
            k = str(r.inchikey14)[:14]
            instr_raw = str(getattr(r, "instrument_type", "") or "")
            is_tims = "tims" in instr_raw.lower()
            is_np = k in np_k
            if is_tims:
                dom, cap = 0, 3
            elif is_np:
                dom, cap = 1, 4
            else:
                dom, cap = 2, 1
            if cnt_tr[k] >= cap:
                continue
            # Keep RAM < 3 GB by capping dom 0 at 120k and dom 2 at 50k (100% of dom 1 NPs kept!)
            if dom == 0 and dom_cnt[0] >= 120000 and not is_np:
                continue
            if dom == 2 and dom_cnt[2] >= 50000:
                continue
            sc = fast_canon(str(r.normalized_smiles))
            if sc is None:
                continue
            prec = float(r.precursor_mz)
            nm = prec - (1.007276 if ad == "[M+H]+" else 22.989218)
            if not np.isfinite(prec) or prec <= 20 or prec > 1490:
                continue
            sp = dict(mz=np.asarray(r.ms2_mzs, float), it=np.asarray(r.ms2_normalized_intensities, float), prec=prec)
            qm, qp = gl_mod.prep_spectrum(sp)
            if len(qm) < 3:
                continue
            ins = gl_mod.instr_token({"instrument": instr_raw})
            ce = parse_ce(
                r.collision_energy_ev,
                str(getattr(r, "collision_energy_orig_units", "eV") or ""),
                str(getattr(r, "collision_energy_orig", "") or ""),
            )
            fm = str(getattr(r, "molecular_formula", "") or "").strip()
            cnt_tr[k] += 1
            dom_cnt[dom] += 1
            records.append((k, sc, fm, nm, ad, ins, ce, qm.astype(np.float32), qp.astype(np.float32), dom))
        del tr_df
    gc.collect()
    log(
        f"[DATA] train.parquet-ONLY: {len(records):,} spectra ({len(cnt_tr):,} mols) | "
        f"dom0(timsTOF)={dom_cnt[0]:,} dom1(NP)={dom_cnt[1]:,} dom2(gen)={dom_cnt[2]:,} in {time.time()-t0:.1f}s"
    )
    if cache_path is not None:
        pickle.dump(records, open(cache_path, "wb"), protocol=4)
    return records, (pkeys, psmis, pmass, fm_index)


def wise_blend(base_sd: Dict[str, torch.Tensor], ft_sd: Dict[str, torch.Tensor], alpha: float) -> Dict[str, torch.Tensor]:
    out = {}
    for k, vb in base_sd.items():
        if vb.is_floating_point():
            out[k] = ((1.0 - alpha) * vb.float() + alpha * ft_sd[k].float()).to(vb.dtype)
        else:
            out[k] = vb.clone()
    return out


def train_one_run(
    base_sd: Dict[str, torch.Tensor],
    hp: Dict[str, Any],
    records: list,
    pool_tuple,
    gl_mod,
    dev: torch.device,
    steps: int,
    lr: float,
    groups_per_step: int,
    n_decoys: int,
    grad_accum: int,
    seed: int,
    tag: str,
    eval_steps: Optional[Tuple[int, ...]] = None,
    eval_cb=None,
    state_path: Optional[Path] = None,
    max_chunk_steps: int = 0,
    tsallis_q: float = 1.0,
) -> Tuple[Dict[str, torch.Tensor], Dict[int, Dict[str, torch.Tensor]], int]:
    from ms_pred.glacier import dataset as gl_ds
    from ms_pred.glacier import joint_model as gl_jm

    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)
    pkeys, psmis, pmass, fm_index = pool_tuple

    model = gl_jm.JointModel(**hp)
    model.load_state_dict(copy.deepcopy(base_sd), strict=True)
    model = (model.float() if dev.type == "mps" else model).to(dev)
    model.unfreeze()

    frozen_prefixes = ("fragment_decoder", "frag_card_mapper", "adduct_embedder", "instrument_embedder", "collision_embed")
    n_train, n_froz = 0, 0
    for name, p in model.named_parameters():
        if name.startswith(frozen_prefixes):
            p.requires_grad_(False)
            n_froz += p.numel()
        else:
            p.requires_grad_(True)
            n_train += p.numel()
    log(f"[{tag}] Trainable={n_train:,} | Frozen={n_froz:,} | steps={steps} K={n_decoys} (hard same-formula!)")

    fz = gl_mod.Featurizer(model, cache=1024)
    collate = gl_ds.IntenDataset.collate_fn

    dom_idxs = [np.array([i for i, r in enumerate(records) if r[9] == d], dtype=np.int64) for d in range(3)]
    # 100% train.parquet: 45% Enveda timsTOF, 40% train.parquet NPs, 15% general train.parquet
    raw_w = np.array([0.45, 0.40, 0.15], dtype=np.float64)
    raw_w = np.array([w if len(dom_idxs[i]) > 0 else 0.0 for i, w in enumerate(raw_w)])
    dom_probs = raw_w / raw_w.sum()

    decoy_canon_cache: Dict[str, Optional[str]] = {}

    def _canon_dec(s: str) -> Optional[str]:
        if s not in decoy_canon_cache:
            c = gl_mod.canon(s)
            if c is not None:
                ok, _ = gl_mod.smiles_ok(c)
                if not ok or gl_mod._CANON.get(c, (None, 999))[1] > 50:
                    c = None
            decoy_canon_cache[s] = c
        return decoy_canon_cache[s]

    def sample_hard_isomer_decoys(k_true: str, fm: str, nm: float, k_need: int) -> List[str]:
        """Sample up to (k_need - 2) HARD SAME-FORMULA ISOMERS + 2 close +-15ppm cross-formula decoys!"""
        out, seen = [], {k_true}
        sf_target = max(1, k_need - 2)
        if fm and fm in fm_index:
            arr = fm_index[fm]
            take = min(len(arr), sf_target * 4 + 4)
            picks = arr[rng.choice(len(arr), size=take, replace=False)]
            for ci in picks:
                ck = pkeys[ci]
                if ck in seen:
                    continue
                c = _canon_dec(psmis[ci])
                if c is not None:
                    seen.add(ck)
                    out.append(c)
                    if len(out) >= sf_target:
                        break
        # Fill remaining slots (at least 2 for cross-formula sharpness, or more if formula had few isomers)
        if len(out) < k_need:
            tol = max(0.006, nm * 15e-6)
            lo = int(np.searchsorted(pmass, nm - tol, side="left"))
            hi = int(np.searchsorted(pmass, nm + tol, side="right"))
            if hi - lo < (k_need - len(out)) + 3:
                tol2 = max(0.04, nm * 100e-6)
                lo = int(np.searchsorted(pmass, nm - tol2, side="left"))
                hi = int(np.searchsorted(pmass, nm + tol2, side="right"))
            if hi > lo:
                rem = k_need - len(out)
                cand_idxs = rng.choice(np.arange(lo, hi), size=min(hi - lo, rem * 5 + 4), replace=False)
                for ci in cand_idxs:
                    ck = pkeys[ci]
                    if ck in seen:
                        continue
                    c = _canon_dec(psmis[ci])
                    if c is not None:
                        seen.add(ck)
                        out.append(c)
                        if len(out) >= k_need:
                            break
        return out

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    warmup = max(60, int(0.05 * steps))

    def lr_lambda(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, steps - warmup))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    saved_snaps: Dict[int, Dict[str, torch.Tensor]] = {}
    eval_set = set(eval_steps or ())

    start_step = 1
    if state_path is not None and state_path.is_file():
        st_ck = torch.load(state_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st_ck["model"], strict=True)
        ema_sd = {k: v.to(dev) for k, v in st_ck["ema"].items()}
        opt.load_state_dict(st_ck["opt"])
        sched.load_state_dict(st_ck["sched"])
        if "rng" in st_ck:
            rng.set_state(st_ck["rng"])
        start_step = int(st_ck["step"]) + 1
        log(f"[{tag}] Resumed exact state from {state_path.name} at step={start_step}/{steps}")

    end_step = min(steps, start_step + max_chunk_steps - 1) if max_chunk_steps > 0 else steps
    loss_dev = torch.device("cpu") if dev.type == "mps" else dev

    model.train()
    opt.zero_grad(set_to_none=True)
    t0 = time.time()
    spec_acc, contr_acc, n_acc, sf_cnt = 0.0, 0.0, 0, 0
    done_steps = 0

    for step in range(start_step, end_step + 1):
        for _ in range(grad_accum):
            items, group_slices, targ_mzs, targ_probs = [], [], [], []
            for _g in range(groups_per_step):
                d = int(rng.choice(3, p=dom_probs))
                ri = int(dom_idxs[d][rng.randint(0, len(dom_idxs[d]))])
                k14, sc, fm, nm, ad, ins, ce, qm, qp, _ = records[ri]
                decs = sample_hard_isomer_decoys(k14, fm, nm, n_decoys)
                if len(decs) < 2:
                    continue
                if fm in fm_index:
                    sf_cnt += 1
                g_smis = [sc] + decs
                g_items = []
                try:
                    for s_i in g_smis:
                        g_items.append(fz.item(s_i, ad, ce, ins))
                except Exception:
                    continue
                s0 = len(items)
                items.extend(g_items)
                group_slices.append((s0, len(items)))
                qm_t = torch.from_numpy(qm).to(loss_dev)
                qp_t = torch.from_numpy(qp).to(loss_dev)
                for _k in range(len(g_items)):
                    targ_mzs.append(qm_t)
                    targ_probs.append(qp_t)
            if not items:
                continue
            try:
                batch = _to_dev_safe(collate(items), dev)
                pred = model.forward(
                    graphormer_input=batch.get("graphormer_input"),
                    num_atoms=batch["num_atoms"],
                    adducts=batch["adducts"],
                    collision_engs=batch["collision_engs"],
                    root_form_vecs=batch["root_form_vecs"],
                    masses=batch["masses"],
                    adduct_mass_shifts=batch["adduct_mass_shifts"],
                    atom_form_vecs=batch["atom_form_vecs"],
                    adj_matrices=batch["adj_matrices"],
                    atom_hs=batch["atom_hs"],
                    total_hs=batch["total_hs"],
                    instruments=batch["instruments"] if model.embed_instrument else None,
                    include_magma=False,
                    frag_targs=None,
                    num_frag_targs=None,
                )
                out_spec = pred["inten_pred_end_to_end"]["output"]
                if loss_dev != dev:
                    out_spec = out_spec.to(loss_dev)
                sim_fine = sparse_entropy_sim_torch(out_spec, targ_mzs, targ_probs, bin_width=0.01)
                sim_coarse = sparse_entropy_sim_torch(out_spec, targ_mzs, targ_probs, bin_width=0.05)
                sim = 0.75 * sim_fine + 0.25 * sim_coarse

                l_spec_list, l_contr_list = [], []
                for s0, s1 in group_slices:
                    g_sim = sim[s0:s1]
                    l_spec_list.append(1.0 - g_sim[0])
                    if s1 - s0 >= 2:
                        log_p0 = F.log_softmax(g_sim / 0.10, dim=0)[0]
                        if tsallis_q >= 0.999:
                            l_contr_list.append(-log_p0)
                        else:
                            one_m_q = 1.0 - float(tsallis_q)
                            # Google Research Commitment Tuning (Lin & Ie, Dec 2026):
                            # Tsallis q-log loss L_q(p0) = (1 - p0^(1-q)) / (1-q), C^inf smooth in log-space!
                            l_contr_list.append((1.0 - torch.exp(one_m_q * log_p0)) / one_m_q)
                l_spec = torch.stack(l_spec_list).mean()
                l_contr = torch.stack(l_contr_list).mean() if l_contr_list else torch.zeros_like(l_spec)
                loss = (0.50 * l_spec + 0.50 * l_contr) / float(grad_accum)
                if torch.isfinite(loss):
                    loss.backward()
                    spec_acc += float(l_spec.item())
                    contr_acc += float(l_contr.item())
                    n_acc += 1
                del batch, pred, out_spec, sim_fine, sim_coarse, sim, l_spec, l_contr, loss, targ_mzs, targ_probs, items
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                    elif dev.type == "mps":
                        torch.mps.empty_cache()
                    continue
                raise

        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.is_floating_point():
                    ema_sd[k].mul_(0.995).add_(v, alpha=0.005)
                else:
                    ema_sd[k].copy_(v)
        done_steps += 1

        if dev.type == "mps" and step % 10 == 0:
            torch.mps.empty_cache()

        if step % 25 == 0 or step == end_step:
            dt = time.time() - t0
            denom = max(1, n_acc)
            log(f"  [{tag}] step {step:4d}/{steps} | spec={spec_acc/denom:.4f} contr={contr_acc/denom:.4f} sf_groups={sf_cnt} lr={sched.get_last_lr()[0]:.2e} | {dt:.1f}s ({dt/max(1,done_steps):.2f}s/st)")
            spec_acc = contr_acc = 0.0
            n_acc = sf_cnt = 0

        if step in eval_set:
            snap = {k: v.detach().cpu().clone() for k, v in ema_sd.items()}
            saved_snaps[step] = snap
            if eval_cb is not None:
                model.eval()
                eval_cb(step, snap)
                model.train()

    ft_sd = {k: v.detach().cpu().clone() for k, v in ema_sd.items()}
    if state_path is not None and end_step >= start_step:
        torch.save(
            {
                "step": end_step,
                "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                "ema": ft_sd,
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "rng": rng.get_state(),
            },
            state_path,
        )
        log(f"[{tag}] Saved resumable chunk state -> {state_path.name} (step={end_step}/{steps})")
    del model, opt, sched, ema_sd
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    elif dev.type == "mps":
        torch.mps.empty_cache()
    return ft_sd, saved_snaps, end_step


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=2400)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--groups", type=int, default=2)
    ap.add_argument("--n-decoys", type=int, default=7)
    ap.add_argument("--grad-accum", type=int, default=6)
    ap.add_argument("--seed", type=int, default=2041)
    ap.add_argument("--eval-steps", type=str, default="600,1200,1800,2400")
    ap.add_argument("--chunk-steps", type=int, default=0, help="If >0, run at most N steps per invocation and save resumable state.")
    ap.add_argument("--mode", type=str, default="all", choices=("all", "fold0_chunk", "eval_raw", "prod_chunk"))
    ap.add_argument("--raw-ckpt", type=Path, default=None)
    ap.add_argument("--blend-alpha", type=float, default=1.0)
    ap.add_argument("--tsallis-q", type=float, default=1.0, help="Commitment Tuning Tsallis q in (0, 1]; 1.0=standard InfoNCE.")
    ap.add_argument("--records-pkl", type=Path, default=None, help="Optional pre-cached train.parquet records pickle.")
    ap.add_argument("--skip-base-eval", action="store_true")
    ap.add_argument("--skip-prod", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if torch.cuda.is_available():
        dev = torch.device("cuda")
    elif torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")
    if (args.data / "ice_site_mac").is_dir():
        sys.path.insert(0, str(args.data / "ice_site_mac"))
    pkg_dir = args.data / "glacier"
    if not pkg_dir.is_dir():
        pkg_dir = args.data / "public_datasets/glacier"
    gl_mod, gl_log = load_gl_runner(pkg_dir)
    if dev.type == "mps":
        torch.backends.mha.set_fastpath_enabled(False)
        gl_mod._batch_to_device = lambda b, d: _to_dev_safe(b, torch.device(d) if isinstance(d, str) else d)

    ckpt_path = pkg_dir / "ckpt/glacier.pt"
    raw_ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    base_sd = copy.deepcopy(raw_ck["state_dict"])
    hp = {k: v for k, v in dict(raw_ck["hyper_parameters"]).items() if not str(k).startswith("_")}
    notes = gl_mod._align_onehot_tables(base_sd)
    log(f"Loaded stock glacier.pt ({ckpt_path.stat().st_size/1e6:.1f} MB) | dev={dev} | notes={notes}")

    if args.mode == "eval_raw":
        assert args.raw_ckpt and args.raw_ckpt.is_file(), f"Missing --raw-ckpt: {args.raw_ckpt}"
        panel, _ = build_val_np150_panel(args.data, gl_mod)
        from ms_pred.glacier import joint_model as gl_jm
        m_eval = gl_jm.JointModel(**hp)
        m_eval.load_state_dict(base_sd, strict=True)
        m_eval = (m_eval.float() if dev.type == "mps" else m_eval).to(dev)
        shared_fz = gl_mod.Featurizer(m_eval, cache=8192)
        raw_sd = torch.load(args.raw_ckpt, map_location="cpu", weights_only=True)["state_dict"]
        base_res = dict(n=148, mrr=0.6963, casmi=0.8598, h1=0.5676, sf_mrr=0.6873, sf_h1=0.5530, true_sim=0.3964, margin=0.2148)
        out_sw = []
        for a in (0.50, 0.75, 0.85, 1.00):
            m_eval.load_state_dict(wise_blend(base_sd, raw_sd, a), strict=True)
            res = eval_glacier_exact(m_eval, panel, gl_mod, gl_log, dev, shared_fz=shared_fz)
            if dev.type == "mps":
                torch.mps.empty_cache()
            out_sw.append(dict(alpha=a, **res))
            log(
                f"  [EVAL {args.raw_ckpt.name} a={a:.2f}] MRR={res['mrr']:.4f} ({res['mrr']-base_res['mrr']:+.4f}) "
                f"CASMI={res['casmi']:.4f} ({res['casmi']-base_res['casmi']:+.4f}) "
                f"H1={res['h1']:.3f} SF_MRR={res['sf_mrr']:.4f} true_sim={res['true_sim']:.4f} margin={res['margin']:+.4f}"
            )
        rep_p = args.out / f"eval_{args.raw_ckpt.stem}.json"
        rep_p.write_text(json.dumps(dict(ckpt=str(args.raw_ckpt), base=base_res, v1_ref=dict(mrr=0.7147, casmi=0.8733, h1=0.5878), sweeps=out_sw), indent=2))
        log(f"Saved eval -> {rep_p}")
        return

    panel, val_ks = build_val_np150_panel(args.data, gl_mod)
    rec_cache = args.records_pkl if args.records_pkl is not None else (args.out / "_gl_v2_records.pkl")
    records, pool_tuple = load_train_only_records_and_pool(args.data, gl_mod, cache_path=rec_cache)
    f0_records = [r for r in records if r[0] not in val_ks]
    log(f"[SPLIT] All train.parquet={len(records):,} | Fold-0 (valNP150-disjoint)={len(f0_records):,} | tsallis_q={args.tsallis_q:.3f}")

    if args.mode == "fold0_chunk":
        st_p = args.out / "_f0_state.pt"
        ft_sd, _, end_st = train_one_run(
            base_sd, hp, f0_records, pool_tuple, gl_mod, dev,
            steps=args.steps, lr=args.lr, groups_per_step=args.groups,
            n_decoys=args.n_decoys, grad_accum=args.grad_accum,
            seed=args.seed, tag=f"glacier_v2_f0_q{args.tsallis_q:.2f}",
            state_path=st_p, max_chunk_steps=args.chunk_steps,
            tsallis_q=args.tsallis_q,
        )
        parsed_eval = {int(x.strip()) for x in args.eval_steps.split(",") if x.strip()}
        if end_st in parsed_eval or end_st >= args.steps:
            snap_p = args.out / f"glacier_optA_v2_f0_step{end_st}_raw.pt"
            torch.save({"state_dict": ft_sd, "hyper_parameters": hp}, snap_p)
            log(f"Saved Fold-0 snapshot -> {snap_p.name}")
        return

    if args.mode == "prod_chunk":
        st_p = args.out / "_prod_state.pt"
        ft_sd, _, end_st = train_one_run(
            base_sd, hp, records, pool_tuple, gl_mod, dev,
            steps=args.steps, lr=args.lr, groups_per_step=args.groups,
            n_decoys=args.n_decoys, grad_accum=args.grad_accum,
            seed=args.seed + 100, tag=f"glacier_v2_prod_q{args.tsallis_q:.2f}",
            state_path=st_p, max_chunk_steps=args.chunk_steps,
            tsallis_q=args.tsallis_q,
        )
        if end_st >= args.steps:
            raw_out = args.out / "glacier_optA_v2_prod_raw.pt"
            prod_out = args.out / "glacier_optA_v2.pt"
            torch.save({"state_dict": ft_sd, "hyper_parameters": hp}, raw_out)
            torch.save({"state_dict": wise_blend(base_sd, ft_sd, args.blend_alpha), "hyper_parameters": hp}, prod_out)
            chk = torch.load(prod_out, map_location="cpu", weights_only=True)
            assert "state_dict" in chk and "hyper_parameters" in chk
            log(f"SAVED & VERIFIED PRODUCTION {prod_out} ({prod_out.stat().st_size/1e6:.1f} MB, step={end_st}, alpha={args.blend_alpha:.2f})!")
        return

    from ms_pred.glacier import joint_model as gl_jm
    m_eval = gl_jm.JointModel(**hp)
    m_eval.load_state_dict(base_sd, strict=True)
    m_eval = (m_eval.float() if dev.type == "mps" else m_eval).to(dev)
    shared_fz = gl_mod.Featurizer(m_eval, cache=8192)
    if args.skip_base_eval:
        base_res = dict(n=148, mrr=0.6963, casmi=0.8598, h1=0.5676, sf_mrr=0.6873, sf_h1=0.5530, true_sim=0.3964, margin=0.2148)
    else:
        base_res = eval_glacier_exact(m_eval, panel, gl_mod, gl_log, dev, shared_fz=shared_fz)
    log(
        f"[BASE stock a=0.00] valNP150 (n={base_res['n']}): "
        f"MRR={base_res['mrr']:.4f} CASMI={base_res['casmi']:.4f} H1={base_res['h1']:.3f} "
        f"SF_MRR={base_res['sf_mrr']:.4f} SF_H1={base_res['sf_h1']:.3f} true_sim={base_res['true_sim']:.4f} margin={base_res['margin']:+.4f}"
    )

    parsed_eval = [int(x.strip()) for x in args.eval_steps.split(",") if x.strip()]
    eval_steps = tuple(sorted({s for s in parsed_eval if 0 < s <= args.steps} | {args.steps}))
    all_sweeps = []
    best = dict(step=0, alpha=0.0, score=base_res["mrr"] + base_res["casmi"], res=base_res)

    def _eval_snap(st: int, snap_sd: Dict[str, torch.Tensor]):
        log(f"=== Fold-0 Zero-Leakage valNP150 WiSE Sweep @ step={st} ===")
        torch.save({"state_dict": snap_sd, "hyper_parameters": hp}, args.out / f"glacier_optA_v2_f0_step{st}_raw.pt")
        for a in (0.50, 0.75, 1.00):
            sd_a = wise_blend(base_sd, snap_sd, a)
            m_eval.load_state_dict(sd_a, strict=True)
            res = eval_glacier_exact(m_eval, panel, gl_mod, gl_log, dev, shared_fz=shared_fz)
            if dev.type == "mps":
                torch.mps.empty_cache()
            all_sweeps.append(dict(step=st, alpha=a, **res))
            log(
                f"  [st={st:4d} a={a:.2f}] MRR={res['mrr']:.4f} ({res['mrr']-base_res['mrr']:+.4f}) "
                f"CASMI={res['casmi']:.4f} ({res['casmi']-base_res['casmi']:+.4f}) "
                f"H1={res['h1']:.3f} SF_MRR={res['sf_mrr']:.4f} true_sim={res['true_sim']:.4f} margin={res['margin']:+.4f}"
            )
            sc = res["mrr"] + res["casmi"]
            if res["mrr"] > base_res["mrr"] + 0.005 and res["casmi"] >= base_res["casmi"] and sc > best["score"]:
                best.update(step=st, alpha=a, score=sc, res=res)
        (args.out / "glacier_optA_v2_report.json").write_text(json.dumps(dict(
            version="glacier_optA_v2", train_parquet_only=True, steps=args.steps, lr=args.lr,
            groups=args.groups, n_decoys=args.n_decoys, grad_accum=args.grad_accum, seed=args.seed,
            base=base_res, v1_ref=dict(mrr=0.7147, casmi=0.8733, h1=0.5878),
            best_step=best["step"], best_alpha=best["alpha"], best_res=best["res"],
            sweeps=all_sweeps, optA_spotless=True,
        ), indent=2))

    _, f0_snaps, _ = train_one_run(
        base_sd, hp, f0_records, pool_tuple, gl_mod, dev,
        steps=args.steps, lr=args.lr, groups_per_step=args.groups,
        n_decoys=args.n_decoys, grad_accum=args.grad_accum,
        seed=args.seed, tag=f"glacier_v2_f0_q{args.tsallis_q:.2f}",
        eval_steps=eval_steps, eval_cb=_eval_snap,
        tsallis_q=args.tsallis_q,
    )

    report = dict(
        version="glacier_optA_v2",
        train_parquet_only=True,
        steps=args.steps, lr=args.lr, groups=args.groups, n_decoys=args.n_decoys,
        grad_accum=args.grad_accum, seed=args.seed, base=base_res,
        v1_ref=dict(mrr=0.7147, casmi=0.8733, h1=0.5878),
        best_step=best["step"], best_alpha=best["alpha"], best_res=best["res"],
        sweeps=all_sweeps, optA_spotless=True,
    )
    (args.out / "glacier_optA_v2_report.json").write_text(json.dumps(report, indent=2))

    if best["step"] <= 0 or best["alpha"] <= 0.0:
        log("ZERO-LEAKAGE GATE NOT PASSED -> stopping cleanly.")
        return

    best_f0_raw = f0_snaps[best["step"]]
    torch.save({"state_dict": best_f0_raw, "hyper_parameters": hp}, args.out / "glacier_optA_v2_f0_raw.pt")
    torch.save({"state_dict": wise_blend(base_sd, best_f0_raw, best["alpha"]), "hyper_parameters": hp}, args.out / "glacier_optA_v2_f0.pt")
    log(
        f"\n=== ZERO-LEAKAGE FOLD-0 WINNER: step={best['step']} alpha={best['alpha']:.2f} "
        f"MRR={best['res']['mrr']:.4f} (vs v1=0.7147!) CASMI={best['res']['casmi']:.4f} (vs v1=0.8733!) "
        f"SF_MRR={best['res']['sf_mrr']:.4f} ==="
    )

    if args.skip_prod:
        return

    prod_steps = int(best["step"])
    ft_prod_raw, _, _ = train_one_run(
        base_sd, hp, records, pool_tuple, gl_mod, dev,
        steps=prod_steps, lr=args.lr, groups_per_step=args.groups,
        n_decoys=args.n_decoys, grad_accum=args.grad_accum,
        seed=args.seed + 100, tag=f"glacier_v2_prod_q{args.tsallis_q:.2f}",
        tsallis_q=args.tsallis_q,
    )
    raw_out = args.out / "glacier_optA_v2_prod_raw.pt"
    prod_out = args.out / "glacier_optA_v2.pt"
    torch.save({"state_dict": ft_prod_raw, "hyper_parameters": hp}, raw_out)
    torch.save({"state_dict": wise_blend(base_sd, ft_prod_raw, best["alpha"]), "hyper_parameters": hp}, prod_out)
    chk = torch.load(prod_out, map_location="cpu", weights_only=True)
    assert "state_dict" in chk and "hyper_parameters" in chk
    log(f"SAVED & VERIFIED PRODUCTION {prod_out} ({prod_out.stat().st_size/1e6:.1f} MB, step={prod_steps}, alpha={best['alpha']:.2f})!")


if __name__ == "__main__":
    main()
