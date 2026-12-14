#!/usr/bin/env python3
"""MIT-Licensed Option-A Spotless Fine-Tuner for GLACIER (`glacier_optA.pt`).

Fine-tunes `ms_pred.glacier.joint_model.JointModel` (15.1M params, MassSpecGym MIT checkpoint)
end-to-end WITHOUT MAGMA trees (`include_magma=False`) on 100% Option-A spotless positive-mode
`[M+H]+` & `[M+Na]+` MS/MS spectra:
  - Competition `train.parquet` (Enveda timsTOF + QTOF + Orbitrap)
  - OUR MIT `open_ms2_clean` (Zenodo 21105617 CC-BY-4.0 + GNPS2 CC0)
  - `MassBank-Harmonized` (MS2-only, `~is_casmi_subset`, Option-A ban regex)

Loss:
  1. Exact differentiable `0.01 Da` + `0.05 Da` sparse entropy-weighted spectral similarity
     matching `gl_runner.py::entropy_sim` (`TOL=0.01 Da`, `ent_weight=True`).
  2. Contrastive Isomer Ranking Loss (`InfoNCE` over `true` + `K=3` mass-matched `±15 ppm`
     isomeric pool decoys) directly maximizing `gl_ex_mean(true) - gl_ex_mean(decoy)`.
  3. Discrete breakpoint decoder (`fragment_decoder`, `frag_card_mapper`) kept frozen so
     fragment graph topology stays 100% intact while Graphormer `root_module` + intensity
     encoder/decoder/output heads adapt to Enveda timsTOF & Natural Product fragmentation.

Strict Zero-Leakage Gate (`valNP150`):
  Holds out ALL `valNP150` `inchikey14`s from Fold-0 training, runs EXACT `gl_runner.py`
  `Predictor` + `score_molecule` (`gl_ex_mean`) across WiSE-FT alphas `{0.0..1.0}`, and ONLY
  saves a 100%-data production `glacier_optA.pt` if best WiSE-FT alpha strictly beats base
  `glacier.pt` on zero-leakage `valNP150` `gl_ex_mean` MRR & CASMI!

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
import random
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

OPT_A_BAN = re.compile(
    r"(?i)(?:\bnist\b|nist14|nist17|nist20|nist23|casmi|metlin|wiley|mzcloud|hmdb|metabolon|sciex|dereplicator|massfrontier)"
)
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


def sparse_entropy_sim_torch(
    pred: torch.Tensor,
    targ_mzs: List[torch.Tensor],
    targ_probs: List[torch.Tensor],
    bin_width: float = 0.01,
    upper_limit: float = 1500.0,
) -> torch.Tensor:
    """Exact differentiable sparse entropy-weighted spectral similarity matching gl_runner.py.

    pred: [B, R, 2] where [:,:,0]=mz, [:,:,1]=predicted intensity (gradients flow here).
    targ_mzs, targ_probs: length-B lists of 1D float32 tensors on pred.device (already
        entropy-weighted via gl_runner.prep_query).
    Returns: [B] similarity in [0, 1].
    """
    import torch_scatter as ts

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
    p_pooled, _ = ts.scatter_max(pval_flat, inv, dim=0, dim_size=uniq_pk.numel())
    p_pooled = torch.where(torch.isfinite(p_pooled) & (p_pooled > 0), p_pooled, torch.zeros_like(p_pooled))
    p_b = torch.div(uniq_pk, num_bins, rounding_mode="floor")
    p_bin = uniq_pk % num_bins

    # Normalize & apply exact gl_runner entropy weighting (if S < 3: w = 0.25 + 0.25*S)
    p_sum = torch.zeros(B, dtype=torch.float32, device=dev)
    p_sum.scatter_add_(0, p_b, p_pooled)
    p_prob = p_pooled / (p_sum[p_b] + eps)

    # First-pass Shannon entropy for entropy weighting
    h_raw = torch.zeros(B, dtype=torch.float32, device=dev)
    h_raw.scatter_add_(0, p_b, -(p_prob * torch.log(p_prob + eps)))
    w_ent = torch.where(h_raw < 3.0, 0.25 + 0.25 * h_raw.clamp(min=0.0), torch.ones_like(h_raw))
    p_w = torch.pow(p_prob.clamp(min=eps), w_ent[p_b])
    p_w_sum = torch.zeros(B, dtype=torch.float32, device=dev)
    p_w_sum.scatter_add_(0, p_b, p_w)
    p_prob = p_w / (p_w_sum[p_b] + eps)

    h_pred = torch.zeros(B, dtype=torch.float32, device=dev)
    h_pred.scatter_add_(0, p_b, -(p_prob * torch.log(p_prob + eps)))

    # Concatenate target sparse peaks
    tb_parts, tbin_parts, tval_parts = [], [], []
    for i in range(B):
        tm = targ_mzs[i]
        tp = targ_probs[i]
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

    # Mixture entropy H(0.5 * p_pred + 0.5 * p_true)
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


def build_val_np150_panel(scr: Path, gl_mod) -> Tuple[List[dict], set]:
    """Load valNP150 Enveda timsTOF molecules with GLACIER-covered spectra & top-25 cands."""
    bpath = scr / "tj_eval_bundles_ds/valNP150_full_bench.pkl.gz"
    tr_p = scr / "comp_data/train.parquet"
    b = pickle.load(gzip.open(bpath, "rb"))
    meta = b["meta"]
    unions = b["unions"]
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
        # Cap to 6 representative spectra per mol for fast exact eval
        if len(sps) > 6:
            step = len(sps) / 6.0
            sps = [sps[int(i * step)] for i in range(6)]
        uni = unions[idx] if isinstance(unions, list) else unions.get(idx, unions.get(m["mol"], {}))
        # Take top-25 candidates sorted by fp_sc (ensuring true key is included if in union)
        items = list(uni.items())
        items.sort(key=lambda kv: -float(kv[1].get("fp_sc", -1e9)))
        top_items = items[:25]
        if tk in uni and not any(k == tk for k, _ in top_items):
            top_items = top_items[:24] + [(tk, uni[tk])]
        if not any(k == tk for k, _ in top_items):
            continue
        cands = []
        smi_to_ik = {}
        for k, info in top_items:
            s = str(info.get("smi", ""))
            ok, _ = gl_mod.smiles_ok(s)
            if ok:
                cands.append(s)
                smi_to_ik[s] = k
        if tk not in smi_to_ik.values() or len(cands) < 3:
            continue
        plan = gl_mod.molecule_plan({"spectra": sps})
        if not plan:
            continue
        panel.append(dict(tkey=tk, plan=plan, cands=cands, smi_to_ik=smi_to_ik))
    log(f"[valNP150] Built {len(panel)} GLACIER-covered Enveda timsTOF molecules (excluded {len(val_ks)} k14s)")
    return panel, val_ks


@torch.no_grad()
def eval_glacier_exact(model, panel: List[dict], gl_mod, gl_log, dev: torch.device, shared_fz=None) -> Dict[str, float]:
    """Run EXACT gl_runner.py Predictor + score_molecule (gl_ex_mean) on valNP150."""
    model.eval()
    pred = gl_mod.Predictor(model, str(dev), bs=24, log=gl_log)
    if shared_fz is not None:
        pred.fz = shared_fz
    jobs = set()
    for m in panel:
        jobs |= gl_mod.molecule_jobs(m["plan"], m["cands"])
    pred.predict(jobs, time.time() + 600.0)

    mrrs, casmis, h1s, margins, true_sims = [], [], [], [], []
    for m in panel:
        res = gl_mod.score_molecule(m["plan"], m["cands"], pred.cache)
        scored = [(s, float(v)) for s, v in res.items() if v is not None and math.isfinite(float(v))]
        if not scored:
            continue
        scored.sort(key=lambda x: -x[1])
        tk = m["tkey"]
        rk = [m["smi_to_ik"][s] for s, _ in scored]
        t_val = next((v for s, v in scored if m["smi_to_ik"][s] == tk), None)
        d_vals = [v for s, v in scored if m["smi_to_ik"][s] != tk]
        if t_val is not None and d_vals:
            true_sims.append(t_val)
            margins.append(t_val - float(np.mean(d_vals)))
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
        true_sim=float(np.mean(true_sims)) if true_sims else 0.0,
        margin=float(np.mean(margins)) if margins else 0.0,
    )


def load_training_records(scr: Path, gl_mod, cache_path: Optional[Path] = None, max_atoms: int = 50):
    """Load 100% Option-A spotless positive-mode [M+H]+/[M+Na]+ spectra + pool mass index."""
    t0 = time.time()
    pool_p = scr / "public_datasets/casmi26_v2_pool/pool_meta.parquet"
    pm = pd.read_parquet(pool_p, columns=["key", "smiles", "mass"])
    pkeys = pm["key"].astype(str).to_numpy()
    psmis = pm["smiles"].astype(str).to_numpy()
    pmass = pm["mass"].to_numpy(dtype=np.float64)
    order = np.argsort(pmass)
    pkeys, psmis, pmass = pkeys[order], psmis[order], pmass[order]

    if cache_path is not None and cache_path.is_file():
        records = pickle.load(open(cache_path, "rb"))
        log(f"[DATA] Loaded {len(records):,} cached GLACIER records from {cache_path.name} in {time.time()-t0:.1f}s")
        # Keep 100% of dom 0 (timsTOF/NP), 2 (open_ms2_clean), 3 (MassBank) + up to 50k dom 1 to stay <2 GB RAM!
        rng_sub = np.random.RandomState(42)
        d_other = [i for i, r in enumerate(records) if r[8] == 1]
        if len(d_other) > 50000:
            keep_d1 = set(rng_sub.choice(d_other, size=50000, replace=False).tolist())
            records = [r for i, r in enumerate(records) if r[8] != 1 or i in keep_d1]
            gc.collect()
            log(f"[DATA] Stratified down to {len(records):,} records (100% timsTOF/NP/Ext + 50k general) for low RAM")
        return records, (pkeys, psmis, pmass)

    nat = pd.read_parquet(scr / "public_datasets/np_knowledge/natural_products.parquet", columns=["ik14"])
    np_k = set(nat["ik14"].dropna().astype(str).str[:14])

    # Pre-canonicalize cache to avoid repeated RDKit calls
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

    records = []  # (k14, smi_c, exact_mass, adduct, instr, ce, qm_f32, qp_f32, dom)
    # dom: 0=train timsTOF/NP, 1=train other, 2=open_ms2_clean, 3=MassBank

    # 1) Competition train.parquet (streamed by row batch to stay <2 GB RAM on 12 GB Colab!)
    pf_tr = pq.ParquetFile(scr / "comp_data/train.parquet")
    tr_cols = [
        "inchikey14", "normalized_smiles", "precursor_mz", "adduct",
        "ionization_mode", "instrument_type", "collision_energy_ev",
        "collision_energy_orig", "collision_energy_orig_units", "ms2_mzs",
        "ms2_normalized_intensities",
    ]
    cnt_tr = defaultdict(int)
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
            is_tims_or_np = ("tims" in instr_raw.lower()) or (k in np_k)
            cap = 6 if is_tims_or_np else 1
            if cnt_tr[k] >= cap:
                continue
            sc = fast_canon(str(r.normalized_smiles))
            if sc is None:
                continue
            prec = float(r.precursor_mz)
            nm = prec - (1.007276 if ad == "[M+H]+" else 22.989218)
            if not np.isfinite(prec) or prec <= 20 or prec > 1490:
                continue
            sp = dict(
                mz=np.asarray(r.ms2_mzs, float),
                it=np.asarray(r.ms2_normalized_intensities, float),
                prec=prec,
            )
            qm, qp = gl_mod.prep_spectrum(sp)
            if len(qm) < 3:
                continue
            ins = gl_mod.instr_token({"instrument": instr_raw})
            ce = parse_ce(r.collision_energy_ev, str(getattr(r, "collision_energy_orig_units", "eV") or ""), str(getattr(r, "collision_energy_orig", "") or ""))
            cnt_tr[k] += 1
            records.append((k, sc, nm, ad, ins, ce, qm.astype(np.float32), qp.astype(np.float32), 0 if is_tims_or_np else 1))
        del tr_df
    gc.collect()
    log(f"[DATA-1] train.parquet: {len(records):,} spectra ({len(cnt_tr):,} mols) in {time.time()-t0:.1f}s")

    # 2) OUR MIT open_ms2_clean (CC0/CC-BY-4.0)
    om_dir = scr / "optA_phase1/open_ms2_clean"
    om = pd.read_parquet(om_dir / "open_ms2_meta.parquet", columns=["inchikey14", "normalized_smiles", "precursor_mz", "exact_mass", "adduct", "ionization_mode", "source"])
    om["row_id"] = np.arange(len(om), dtype=np.int64)
    om = om[
        ~om["source"].fillna("").astype(str).str.contains(OPT_A_BAN)
        & om["normalized_smiles"].notna()
        & om["adduct"].isin(COV_ADDUCTS)
        & om["ionization_mode"].fillna("").astype(str).str.lower().str.contains("pos")
    ]
    om_off = np.load(om_dir / "open_ms2_offsets.npy", mmap_mode="r")
    om_mz = np.load(om_dir / "open_ms2_mz_flat.npy", mmap_mode="r")
    om_in = np.load(om_dir / "open_ms2_in_flat.npy", mmap_mode="r")
    cnt_om = defaultdict(int)
    n0 = len(records)
    for r in om.itertuples(index=False):
        k = str(r.inchikey14)[:14]
        cap = 3 if k in np_k else 1
        if cnt_om[k] >= cap:
            continue
        if len(records) - n0 >= 45000:
            break
        s0, s1 = int(om_off[r.row_id]), int(om_off[r.row_id + 1])
        if s1 - s0 < 3:
            continue
        sc = fast_canon(str(r.normalized_smiles))
        if sc is None:
            continue
        prec = float(r.precursor_mz)
        nm = float(r.exact_mass) if np.isfinite(r.exact_mass) and r.exact_mass > 20 else (prec - 1.007276)
        if not np.isfinite(prec) or prec <= 20 or prec > 1490:
            continue
        qm, qp = gl_mod.prep_spectrum(dict(mz=np.asarray(om_mz[s0:s1], float), it=np.asarray(om_in[s0:s1], float), prec=prec))
        if len(qm) < 3:
            continue
        cnt_om[k] += 1
        records.append((k, sc, nm, str(r.adduct), "QTOF", 30.0, qm.astype(np.float32), qp.astype(np.float32), 2))
    del om; gc.collect()
    log(f"[DATA-2] open_ms2_clean added {len(records)-n0:,} spectra ({len(cnt_om):,} mols)")

    # 3) MassBank-Harmonized (MS2-only, Option-A spotless)
    mb_p = scr / "public_datasets/massbank_harmonized/spectra.parquet"
    avail = set(pq.ParquetFile(mb_p).schema_arrow.names)
    mb_cols = [c for c in ("inchikey", "smiles", "exact_mass", "precursor_mz", "adduct", "ion_mode", "mzs", "intensities", "is_casmi_subset", "ms_type", "source", "source_institution", "license") if c in avail]
    mb = pd.read_parquet(mb_p, columns=mb_cols)
    ok = (~mb["is_casmi_subset"].fillna(False).astype(bool)) & mb["smiles"].notna()
    if "ms_type" in mb.columns:
        ok &= (mb["ms_type"].astype(str).str.upper() == "MS2")
    if "adduct" in mb.columns:
        ok &= mb["adduct"].isin(COV_ADDUCTS)
    for bc in ("source", "source_institution", "license"):
        if bc in mb.columns:
            ok &= ~mb[bc].fillna("").astype(str).str.contains(OPT_A_BAN)
    mb = mb[ok]
    cnt_mb = defaultdict(int)
    n0 = len(records)
    for r in mb.itertuples(index=False):
        k = str(getattr(r, "inchikey", ""))[:14]
        if len(k) < 14 or cnt_mb[k] >= 2:
            continue
        if "pos" not in str(getattr(r, "ion_mode", "")).lower():
            continue
        sc = fast_canon(str(r.smiles))
        if sc is None:
            continue
        rp = float(getattr(r, "precursor_mz", float("nan")))
        nm = float(getattr(r, "exact_mass", float("nan")))
        prec = rp if (np.isfinite(rp) and rp > 20) else (nm + 1.007276)
        if not np.isfinite(nm) or nm <= 20:
            nm = prec - 1.007276
        if not np.isfinite(prec) or prec <= 20 or prec > 1490:
            continue
        qm, qp = gl_mod.prep_spectrum(dict(mz=np.asarray(r.mzs, float), it=np.asarray(r.intensities, float), prec=prec))
        if len(qm) < 3:
            continue
        cnt_mb[k] += 1
        records.append((k, sc, nm, str(getattr(r, "adduct", "[M+H]+")), "QTOF", 30.0, qm.astype(np.float32), qp.astype(np.float32), 3))
    del mb; gc.collect()
    log(f"[DATA-3] MassBank-Harmonized added {len(records)-n0:,} spectra ({len(cnt_mb):,} mols) | TOTAL={len(records):,}")
    if cache_path is not None:
        pickle.dump(records, open(cache_path, "wb"), protocol=4)
        log(f"[DATA] Cached {len(records):,} GLACIER records -> {cache_path}")
    return records, (pkeys, psmis, pmass)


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
):
    from ms_pred.glacier import dataset as gl_ds
    from ms_pred.glacier import joint_model as gl_jm

    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)
    pkeys, psmis, pmass = pool_tuple

    model = gl_jm.JointModel(**hp)
    model.load_state_dict(copy.deepcopy(base_sd), strict=True)
    model = model.to(dev)
    model.unfreeze()

    # Freeze discrete fragment-breakpoint decoder & fixed lookup tables so topology never breaks
    frozen_prefixes = ("fragment_decoder", "frag_card_mapper", "adduct_embedder", "instrument_embedder", "collision_embed")
    n_train, n_froz = 0, 0
    for name, p in model.named_parameters():
        if name.startswith(frozen_prefixes):
            p.requires_grad_(False)
            n_froz += p.numel()
        else:
            p.requires_grad_(True)
            n_train += p.numel()
    log(f"[{tag}] Trainable params={n_train:,} | Frozen topology params={n_froz:,}")

    fz = gl_mod.Featurizer(model, cache=512)
    collate = gl_ds.IntenDataset.collate_fn

    dom_idxs = [np.array([i for i, r in enumerate(records) if r[8] == d], dtype=np.int64) for d in range(4)]
    # Domain sampling: 45% train timsTOF/NP, 25% train other, 22% open_ms2_clean, 8% MassBank
    raw_w = np.array([0.45, 0.25, 0.22, 0.08], dtype=np.float64)
    raw_w = np.array([w if len(dom_idxs[i]) > 0 else 0.0 for i, w in enumerate(raw_w)])
    dom_probs = raw_w / raw_w.sum()

    decoy_canon_cache: Dict[str, Optional[str]] = {}

    def sample_decoys(k_true: str, nm: float, k_need: int) -> List[str]:
        tol = max(0.008, nm * 20e-6)
        lo = int(np.searchsorted(pmass, nm - tol, side="left"))
        hi = int(np.searchsorted(pmass, nm + tol, side="right"))
        if hi - lo < k_need + 2:
            tol2 = max(0.05, nm * 120e-6)
            lo = int(np.searchsorted(pmass, nm - tol2, side="left"))
            hi = int(np.searchsorted(pmass, nm + tol2, side="right"))
        if hi <= lo:
            return []
        cand_idxs = rng.choice(np.arange(lo, hi), size=min(hi - lo, k_need * 5 + 4), replace=False)
        out = []
        seen = {k_true}
        for ci in cand_idxs:
            ck = pkeys[ci]
            if ck in seen:
                continue
            s = psmis[ci]
            if s not in decoy_canon_cache:
                c = gl_mod.canon(s)
                if c is not None:
                    ok, _ = gl_mod.smiles_ok(c)
                    if not ok or gl_mod._CANON.get(c, (None, 999))[1] > 50:
                        c = None
                decoy_canon_cache[s] = c
            c = decoy_canon_cache[s]
            if c is not None:
                seen.add(ck)
                out.append(c)
                if len(out) >= k_need:
                    break
        return out

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    warmup = max(20, int(0.08 * steps))

    def lr_lambda(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, steps - warmup))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    ema_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.train()
    opt.zero_grad(set_to_none=True)

    t0 = time.time()
    loss_acc, spec_acc, contr_acc, n_acc = 0.0, 0.0, 0.0, 0
    for step in range(1, steps + 1):
        step_loss = 0.0
        for _ in range(grad_accum):
            items, group_slices, targ_mzs, targ_probs = [], [], [], []
            for _g in range(groups_per_step):
                d = int(rng.choice(4, p=dom_probs))
                ri = int(dom_idxs[d][rng.randint(0, len(dom_idxs[d]))])
                k14, sc, nm, ad, ins, ce, qm, qp, _ = records[ri]
                decs = sample_decoys(k14, nm, n_decoys)
                if len(decs) < 1:
                    continue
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
                qm_t = torch.from_numpy(qm).to(dev)
                qp_t = torch.from_numpy(qp).to(dev)
                for _k in range(len(g_items)):
                    targ_mzs.append(qm_t)
                    targ_probs.append(qp_t)
            if not items:
                continue
            try:
                batch = gl_mod._batch_to_device(collate(items), dev)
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
                sim_fine = sparse_entropy_sim_torch(out_spec, targ_mzs, targ_probs, bin_width=0.01)
                sim_coarse = sparse_entropy_sim_torch(out_spec, targ_mzs, targ_probs, bin_width=0.05)
                sim = 0.75 * sim_fine + 0.25 * sim_coarse

                # Separate true spectral accuracy + contrastive isomer ranking per group
                l_spec_list, l_contr_list = [], []
                for s0, s1 in group_slices:
                    g_sim = sim[s0:s1]
                    l_spec_list.append(1.0 - g_sim[0])
                    if s1 - s0 >= 2:
                        l_contr_list.append(F.cross_entropy((g_sim / 0.12).unsqueeze(0), torch.zeros(1, dtype=torch.long, device=dev)))
                l_spec = torch.stack(l_spec_list).mean()
                l_contr = torch.stack(l_contr_list).mean() if l_contr_list else torch.zeros_like(l_spec)
                loss = (0.55 * l_spec + 0.45 * l_contr) / float(grad_accum)
                if torch.isfinite(loss):
                    loss.backward()
                    step_loss += float(loss.item())
                    spec_acc += float(l_spec.item())
                    contr_acc += float(l_contr.item())
                    n_acc += 1
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    torch.cuda.empty_cache()
                    continue
                raise

        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.is_floating_point():
                    ema_sd[k].mul_(0.992).add_(v, alpha=0.008)
                else:
                    ema_sd[k].copy_(v)
        loss_acc += step_loss

        if step % 50 == 0 or step == steps:
            dt = time.time() - t0
            denom = max(1, n_acc)
            log(f"  [{tag}] step {step:4d}/{steps} | spec={spec_acc/denom:.4f} contr={contr_acc/denom:.4f} lr={sched.get_last_lr()[0]:.2e} | {dt:.1f}s")
            loss_acc = spec_acc = contr_acc = 0.0
            n_acc = 0

    ft_sd = {k: v.detach().cpu().clone() for k, v in ema_sd.items()}
    del model, opt, sched, ema_sd
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return ft_sd


def wise_blend(base_sd: Dict[str, torch.Tensor], ft_sd: Dict[str, torch.Tensor], alpha: float) -> Dict[str, torch.Tensor]:
    out = {}
    for k, vb in base_sd.items():
        if vb.is_floating_point():
            out[k] = ((1.0 - alpha) * vb.float() + alpha * ft_sd[k].float()).to(vb.dtype)
        else:
            out[k] = vb.clone()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=450)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--groups", type=int, default=3)
    ap.add_argument("--n-decoys", type=int, default=3)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2029)
    ap.add_argument("--skip-prod", action="store_true")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pkg_dir = args.scratch / "public_datasets/glacier"
    gl_mod, gl_log = load_gl_runner(pkg_dir)

    ckpt_path = pkg_dir / "ckpt/glacier.pt"
    raw_ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    base_sd = copy.deepcopy(raw_ck["state_dict"])
    hp = {k: v for k, v in dict(raw_ck["hyper_parameters"]).items() if not str(k).startswith("_")}
    notes = gl_mod._align_onehot_tables(base_sd)
    log(f"Loaded base glacier.pt ({ckpt_path.stat().st_size/1e6:.1f} MB) | notes={notes}")

    panel, val_ks = build_val_np150_panel(args.scratch, gl_mod)
    records, pool_tuple = load_training_records(args.scratch, gl_mod, cache_path=args.out / "_glacier_records_cache.pkl")
    f0_records = [r for r in records if r[0] not in val_ks]
    log(f"[SPLIT] All records={len(records):,} | Fold-0 (valNP150-disjoint)={len(f0_records):,}")

    # 1. Baseline EXACT gl_runner.py evaluation (cache=512 keeps RAM <4 GB on 12 GB Colab!)
    from ms_pred.glacier import joint_model as gl_jm
    m_eval = gl_jm.JointModel(**hp).to(dev)
    m_eval.load_state_dict(base_sd, strict=True)
    shared_fz = gl_mod.Featurizer(m_eval, cache=512)
    base_res = eval_glacier_exact(m_eval, panel, gl_mod, gl_log, dev, shared_fz=shared_fz)
    log(
        f"[BASE a=0.00] valNP150 (n={base_res['n']}): "
        f"MRR={base_res['mrr']:.4f} CASMI={base_res['casmi']:.4f} H1={base_res['h1']:.3f} "
        f"true_sim={base_res['true_sim']:.4f} margin={base_res['margin']:+.4f}"
    )

    # 2. Fold-0 zero-leakage training
    ft_f0_sd = train_one_run(
        base_sd, hp, f0_records, pool_tuple, gl_mod, dev,
        steps=args.steps, lr=args.lr, groups_per_step=args.groups,
        n_decoys=args.n_decoys, grad_accum=args.grad_accum,
        seed=args.seed, tag="glacier_optA_f0",
    )

    # 3. WiSE-FT zero-leakage sweep
    sweep = [dict(alpha=0.0, **base_res)]
    best_a, best_score = 0.0, base_res["mrr"] + base_res["casmi"]
    for a in (0.25, 0.50, 0.75, 1.00):
        sd_a = wise_blend(base_sd, ft_f0_sd, a)
        m_eval.load_state_dict(sd_a, strict=True)
        res = eval_glacier_exact(m_eval, panel, gl_mod, gl_log, dev, shared_fz=shared_fz)
        sweep.append(dict(alpha=a, **res))
        log(
            f"  [WiSE a={a:.2f}] MRR={res['mrr']:.4f} ({res['mrr']-base_res['mrr']:+.4f}) "
            f"CASMI={res['casmi']:.4f} ({res['casmi']-base_res['casmi']:+.4f}) "
            f"H1={res['h1']:.3f} true_sim={res['true_sim']:.4f} margin={res['margin']:+.4f}"
        )
        sc = res["mrr"] + res["casmi"]
        if res["mrr"] > base_res["mrr"] + 0.002 and res["casmi"] >= base_res["casmi"] and sc > best_score:
            best_score = sc
            best_a = a

    report = dict(
        steps=args.steps, lr=args.lr, groups=args.groups, n_decoys=args.n_decoys,
        grad_accum=args.grad_accum, seed=args.seed, base=base_res,
        best_alpha=best_a, sweep=sweep, optA_spotless=True,
    )
    (args.out / "glacier_optA_report.json").write_text(json.dumps(report, indent=2))

    if best_a <= 0.0:
        log("ZERO-LEAKAGE GATE NOT PASSED (best_alpha=0.00) -> NOT saving production checkpoint.")
        return

    log(f"\n=== ZERO-LEAKAGE GATE PASSED! best_alpha={best_a:.2f} ===")
    # Also save Fold-0 winning checkpoint for downstream zero-leakage ablation!
    f0_out = args.out / "glacier_optA_f0.pt"
    torch.save({"state_dict": wise_blend(base_sd, ft_f0_sd, best_a), "hyper_parameters": hp}, f0_out)
    log(f"Saved Fold-0 checkpoint: {f0_out} ({f0_out.stat().st_size/1e6:.1f} MB)")

    if args.skip_prod:
        return

    # 4. 100%-data production run
    ft_full_sd = train_one_run(
        base_sd, hp, records, pool_tuple, gl_mod, dev,
        steps=args.steps, lr=args.lr, groups_per_step=args.groups,
        n_decoys=args.n_decoys, grad_accum=args.grad_accum,
        seed=args.seed + 100, tag="glacier_optA_full",
    )
    prod_sd = wise_blend(base_sd, ft_full_sd, best_a)
    prod_out = args.out / "glacier_optA.pt"
    torch.save({"state_dict": prod_sd, "hyper_parameters": hp}, prod_out)
    # Verify weights_only=True load!
    chk = torch.load(prod_out, map_location="cpu", weights_only=True)
    assert "state_dict" in chk and "hyper_parameters" in chk
    log(f"Saved & verified production {prod_out} ({prod_out.stat().st_size/1e6:.1f} MB, alpha={best_a:.2f})!")


if __name__ == "__main__":
    main()
