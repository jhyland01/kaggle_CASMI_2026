#!/usr/bin/env python3
"""Production MIT Helper for `GLACIER-v6-NEG` Negative-Mode Forward MS/MS Simulation on Kaggle!

Wraps `gl_runner.py` cleanly in an isolated subprocess (reusing `/kaggle/working/ice_site`, zero pip reinstalls!)
to score ALL negative-mode spectra (`[M-H]-`, `[M+CH2O2-H]- -> [M+CHO2]-`, `[M+HCOO]- -> [M+CHO2]-`,
`[M+Cl]-`, `[M-H2O-H]-`, `[M-H-H2O]-`, `[M-H-CO2]-`) using our 100% NIST-free `CC-BY-NC` trained
`glacier_v6_neg_ccbync_q0.70.pt` (proven +0.0086 MRR / +0.0091 SF MRR / +3.0% H@1 on zero-leakage
Enveda timsTOF `valNP150_NEG n=133`, and `0.6566 MRR / +0.2132 vs zero-shot` on `extOOD_NEG n=100`!).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

NEG_ADDUCT_MAP: Dict[str, str] = {
    "[M-H]-": "[M-H]-",
    "[M+CH2O2-H]-": "[M+CHO2]-",
    "[M+HCOO]-": "[M+CHO2]-",
    "[M+CHO2]-": "[M+CHO2]-",
    "[M+Cl]-": "[M+Cl]-",
    "[M-H2O-H]-": "[M-H2O-H]-",
    "[M-H-H2O]-": "[M-H2O-H]-",
    "[M-H-CO2]-": "[M-H-CO2]-",
}

_SUBPROC_RUNNER = r'''
import importlib.util, json, os, sys, time, types
from pathlib import Path

pkg_dir, ckpt_path, site_dir, in_json, out_json, device, budget_s, bs = sys.argv[1:9]
budget_s = float(budget_s)
bs = int(bs)
if site_dir and os.path.isdir(site_dir) and site_dir not in sys.path:
    sys.path.insert(0, site_dir)

spec = importlib.util.spec_from_file_location("gl_runner_neg_mod", os.path.join(pkg_dir, "gl_runner.py"))
gl_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gl_mod)

# Override coverage strictly to our trained negative-mode adduct set!
NEG_SET = {"[M-H]-", "[M+CHO2]-", "[M+Cl]-", "[M-H2O-H]-", "[M-H-CO2]-"}
gl_mod.is_covered = lambda sp: bool(sp.get("adduct") in NEG_SET)

log = gl_mod.Log(quiet=False)
args_ns = types.SimpleNamespace(pkg=pkg_dir, site="none", wheels=None, any_rdkit=True)
rd_ver = gl_mod.setup_env(args_ns, log)

import torch
if device == "mps":
    torch.backends.mha.set_fastpath_enabled(False)
    def _to_dev_mps(b, d):
        if isinstance(b, torch.Tensor):
            return (b.float() if b.dtype == torch.float64 else b).to(d)
        if isinstance(b, dict):
            return {k: _to_dev_mps(v, d) for k, v in b.items()}
        if isinstance(b, list):
            return [_to_dev_mps(x, d) for x in b]
        if isinstance(b, tuple):
            return tuple(_to_dev_mps(x, d) for x in b)
        if hasattr(b, "to"):
            try:
                return b.to(d)
            except Exception:
                return b
        return b
    gl_mod._batch_to_device = lambda b, d: _to_dev_mps(b, torch.device(d) if isinstance(d, str) else d)

t0 = time.time()
stock_ck = torch.load(os.path.join(pkg_dir, "ckpt", "glacier.pt"), map_location="cpu", weights_only=True)
hp = {k: v for k, v in dict(stock_ck["hyper_parameters"]).items() if not str(k).startswith("_")}
neg_ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
sd = dict(neg_ck["state_dict"])
gl_mod._align_onehot_tables(sd)

from ms_pred.glacier import joint_model as gl_jm
model = gl_jm.JointModel(**hp)
model.load_state_dict(sd, strict=True)
dev = torch.device(device)
model = (model.float() if dev.type == "mps" else model).to(dev).eval()
pred = gl_mod.Predictor(model, str(dev), bs=bs, log=log)

items = json.loads(Path(in_json).read_text(encoding="utf-8"))
plans = {}
jobs = set()
for it in items:
    mid = str(it["mol_id"])
    plan = gl_mod.molecule_plan({"spectra": it["spectra"]})
    cands_ok = [s for s in it["cands"] if gl_mod.smiles_ok(s)[0]]
    if plan and cands_ok:
        plans[mid] = (plan, cands_ok)
        jobs |= gl_mod.molecule_jobs(plan, cands_ok)

deadline = t0 + budget_s
if jobs:
    pred.predict(jobs, deadline)

out = {}
n_scored = 0
for mid, (plan, cands) in plans.items():
    res = gl_mod.score_molecule(plan, cands, pred.cache)
    if any(v is not None for v in res.values()):
        n_scored += 1
    out[mid] = res

Path(out_json).write_text(json.dumps(out), encoding="utf-8")
print(f"[gl_neg] ok: covered={len(plans)}/{len(items)} scored={n_scored} jobs={len(jobs)} dev={device} rdkit={rd_ver} s={time.time()-t0:.1f}", flush=True)
'''


def build_neg_gl_items(test_df: pd.DataFrame, cands_by_mid: Dict[str, List[str]], max_spectra_per_mol: int = 6) -> List[dict]:
    """Build negative-mode GLACIER input items mapping `[M+CH2O2-H]-`/`[M+HCOO]-` -> `[M+CHO2]-`."""
    sp_by_mid: Dict[str, List[dict]] = defaultdict(list)
    target = set(cands_by_mid.keys())
    for r in test_df.itertuples(index=False):
        mid = str(r.molecule_id)
        if mid not in target:
            continue
        ad_m = NEG_ADDUCT_MAP.get(str(getattr(r, "adduct", "") or "").strip())
        if ad_m is None:
            continue
        mz = np.asarray(r.ms2_mzs, dtype=np.float64)
        it = np.asarray(r.ms2_normalized_intensities, dtype=np.float64)
        ok = np.isfinite(mz) & np.isfinite(it) & (it > 0)
        if ok.sum() < 2:
            continue
        prec = float(r.precursor_mz)
        if not np.isfinite(prec) or prec <= 0:
            continue
        ce_raw = getattr(r, "collision_energy_ev", None)
        ce_list = []
        if ce_raw is not None:
            try:
                arr = np.atleast_1d(np.asarray(ce_raw, dtype=float))
                ce_list = [float(x) for x in arr if np.isfinite(x) and x > 0]
            except Exception:
                pass
        sp_by_mid[mid].append(dict(
            mz=mz[ok].tolist(),
            it=it[ok].tolist(),
            prec=prec,
            adduct=ad_m,
            mode="negative",
            instrument=str(getattr(r, "instrument_type", "timsTOF") or "timsTOF"),
            ce_ev=ce_list if ce_list else [30.0],
            ce_orig=str(getattr(r, "collision_energy_orig", "") or ""),
            ce_units=str(getattr(r, "collision_energy_orig_units", "eV") or "eV"),
        ))

    items = []
    for mid, cands in cands_by_mid.items():
        sps = sp_by_mid.get(mid)
        if not sps or len(cands) < 2:
            continue
        if len(sps) > max_spectra_per_mol:
            step = len(sps) / float(max_spectra_per_mol)
            sps = [sps[int(i * step)] for i in range(max_spectra_per_mol)]
        items.append(dict(mol_id=mid, spectra=sps, cands=list(cands)))
    return items


def run_gl_neg(
    gl_pkg_dir: str,
    neg_ckpt_path: str,
    test_df: pd.DataFrame,
    cands_by_mid: Dict[str, List[str]],
    site_dir: str = "/kaggle/working/ice_site",
    device: str = "cuda:0",
    budget_s: float = 600.0,
    bs: int = 32,
) -> Dict[str, Dict[str, Optional[float]]]:
    """Run `GLACIER-v6-NEG` cleanly in an isolated subprocess and return `{mid: {smi: score}}`."""
    items = build_neg_gl_items(test_df, cands_by_mid)
    if not items:
        return {}
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="gl_neg_") as td:
        in_p = os.path.join(td, "in.json")
        out_p = os.path.join(td, "out.json")
        sc_p = os.path.join(td, "run.py")
        Path(in_p).write_text(json.dumps(items), encoding="utf-8")
        Path(sc_p).write_text(_SUBPROC_RUNNER, encoding="utf-8")
        env = os.environ.copy()
        if device.startswith("cuda:"):
            env["CUDA_VISIBLE_DEVICES"] = device.split(":", 1)[1]
            sub_dev = "cuda"
        else:
            sub_dev = device
        res = subprocess.run(
            [sys.executable, sc_p, str(gl_pkg_dir), str(neg_ckpt_path), str(site_dir), in_p, out_p, sub_dev, str(budget_s), str(bs)],
            env=env,
            capture_output=True,
            text=True,
            timeout=int(budget_s) + 180,
        )
        if res.stdout:
            for l in res.stdout.strip().splitlines()[-4:]:
                print(l, flush=True)
        if res.returncode != 0:
            raise RuntimeError(f"gl_neg subprocess failed (rc={res.returncode}): {res.stderr[-500:]}")
        out = json.loads(Path(out_p).read_text(encoding="utf-8"))
        print(f"[glacier_neg_helper] Finished {len(out)}/{len(items)} mols in {time.time()-t0:.1f}s", flush=True)
        return out
