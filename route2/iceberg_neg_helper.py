#!/usr/bin/env python3
"""Production Subprocess-Isolated Decoupled `ICEBERG-v4-NEG` Negative-Mode Forward MS/MS Helper (MIT).

Runs in a completely isolated subprocess (exact parity with `glacier_neg_helper.py` which scored 6/6 in 26.2s
on Kaggle T4!) so `ice_site` (`rdkit 2025.03.6`, `einops`, `dgl` shim, `ms_pred`) loads cleanly with zero
Python-3.13 / `rdkit-2026` in-process collision — AND enables true Dual-T4 parallel execution alongside
`GLACIER-v6-NEG` (`cuda:0 || cuda:1`)!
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
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

NEG_ADDUCT_MAP: Dict[str, str] = {
    "[M-H]-": "[M-H]-",
    "[M+Cl]-": "[M+Cl]-",
    "[M-H2O-H]-": "[M-H2O-H]-",
    "[M-H-H2O]-": "[M-H2O-H]-",
    "[M+CHO2]-": "[M+CHO2]-",
    "[M+CH2O2-H]-": "[M+CHO2]-",
    "[M+HCOO]-": "[M+CHO2]-",
    "[M+FA-H]-": "[M+CHO2]-",
    "[M+HCOOH-H]-": "[M+CHO2]-",
    "[M-H-CO2]-": "[M-H-CO2]-",
    "[M-CO2-H]-": "[M-H-CO2]-",
}

_ICE_NEG_SUBPROC = r'''
import importlib.util, json, os, sys, time, types
from pathlib import Path
import numpy as np

pkg_dir, ckpt_path, site_dir, in_json, out_json, device, budget_s, max_nodes, gen_bs, inten_bs = sys.argv[1:11]
budget_s = float(budget_s); max_nodes = int(max_nodes); gen_bs = int(gen_bs); inten_bs = int(inten_bs)
if site_dir and os.path.isdir(site_dir) and site_dir not in sys.path:
    sys.path.insert(0, site_dir)

spec = importlib.util.spec_from_file_location("ice_runner_neg_sub", os.path.join(pkg_dir, "ice_runner.py"))
ice_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ice_mod)

log = ice_mod.Log(quiet=True)
args_ns = types.SimpleNamespace(pkg=pkg_dir, site="none", any_rdkit=True)
rd_ver = ice_mod.setup_env(args_ns, log)
ice_mod._speed_patches()

import torch, dgl
import ms_pred.common as common
from ms_pred import nn_utils
from ms_pred.iceberg import gen_model as gm_mod, inten_model as im_mod
from ms_pred.magma.fragmentation import FRAGMENT_ENGINE_PARAMS

t0 = time.time()
deadline = t0 + budget_s if budget_s > 0 else float("inf")
dev = torch.device(device if (device.startswith("cuda") and torch.cuda.is_available()) else "cpu")
max_broken = FRAGMENT_ENGINE_PARAMS["max_broken_bonds"]
h_mass = float(common.CHEM_MASSES[common.element_to_ind["H"]].item())

items = json.loads(Path(in_json).read_text(encoding="utf-8"))
out = {str(it["mol_id"]): {s: None for s in it["cands"]} for it in items}

plans = {}
smi_to_cs = {}
uniq_cs = set()
for it in items:
    mid = str(it["mol_id"])
    pl = []
    for sp in it["spectra"]:
        qm, qp = ice_mod.prep_spectrum(sp)
        if len(qm) == 0:
            continue
        ceb = ice_mod.ce_bucket(ice_mod.spectrum_ce(sp))
        pl.append((qm, qp, sp["adduct"], ice_mod.instr_token(sp), ceb))
    plans[mid] = pl
    if not pl:
        continue
    for s in it["cands"]:
        if s not in smi_to_cs:
            ok, _ = ice_mod.smiles_ok(s)
            if ok:
                cs = common.smiles_from_inchi(common.inchi_from_smiles(common.rm_stereo(s)))
                smi_to_cs[s] = cs if cs else None
                if cs:
                    uniq_cs.add(cs)
            else:
                smi_to_cs[s] = None

if not uniq_cs:
    Path(out_json).write_text(json.dumps(out), encoding="utf-8")
    print(f"[ice_neg] empty uniq_cs covered={sum(bool(v) for v in plans.values())}/{len(items)}", flush=True)
    raise SystemExit(0)

# 1. Compute frozen gen.pt neutral DAGs ONCE per unique canonical SMILES
gen_ck = torch.load(os.path.join(pkg_dir, "ckpt", "gen.pt"), map_location="cpu", weights_only=True)
gen_net = gm_mod.FragGNN(**gen_ck["hyper_parameters"])
gen_net.load_state_dict(gen_ck["state_dict"], strict=True)
gen_net = gen_net.to(dev).eval()

dag_map = {}
cs_list = sorted(uniq_cs, key=lambda x: (len(x), x))
gen_errs = 0
first_gen_err = ""

def _gen_safe(sub):
    global gen_errs, first_gen_err
    nb = len(sub)
    try:
        with torch.no_grad():
            fp, root_reprs = gen_net.predict_mol(
                root_smi=sub, collision_eng=[40.0] * nb, precursor_mz=[0.0] * nb,
                instrument=["QTOF"] * nb, adduct=["[M+H]+"] * nb, threshold=0.0,
                device=str(dev), max_nodes=max_nodes, canonical_root_smi=True,
            )
        rlist = dgl.unbatch(root_reprs.to("cpu"))
        nf_c, na_c = fp["nfrags"].cpu(), fp["natoms"].cpu()
        fr_c, br_c = fp["frags"].cpu(), fp["brokens"].cpu()
        ms_c, ff_c, rf_c = fp["masses_no_adduct"].cpu(), fp["frag_form_vecs"].cpu(), fp["root_form_vec"].cpu()
        for j, cs in enumerate(sub):
            nf, na = int(nf_c[j].item()), int(na_c[j].item())
            if nf > 0 and na > 0:
                rg = rlist[j]
                rg_own = dgl.DGLGraph(rg._src.clone(), rg._dst.clone(), rg.num_nodes())
                rg_own.ndata = {k: v.clone() for k, v in rg.ndata.items()}
                rg_own.edata = {k: v.clone() for k, v in rg.edata.items()}
                dag_map[cs] = {
                    "root_graph": rg_own,
                    "frags": fr_c[j, :nf, :na].bool().clone(),
                    "brokens": br_c[j, :nf].to(torch.uint8).clone(),
                    "masses_no_adduct": ms_c[j, :nf].float().clone(),
                    "frag_form_vecs": ff_c[j, :nf].to(torch.uint8).clone(),
                    "root_form_vec": rf_c[j].to(torch.uint8).clone(),
                    "natoms": na, "nfrags": nf,
                }
    except Exception as _eg:
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        if len(sub) > 1:
            m = len(sub) // 2
            _gen_safe(sub[:m]); _gen_safe(sub[m:])
        else:
            gen_errs += 1
            if not first_gen_err:
                first_gen_err = repr(_eg)

i = 0
while i < len(cs_list) and time.time() < deadline - 20.0:
    L = len(cs_list[min(i + gen_bs, len(cs_list)) - 1])
    bs = gen_bs if L <= 65 else (max(4, gen_bs // 2) if L <= 95 else max(2, gen_bs // 4))
    _gen_safe(cs_list[i : i + bs])
    i += bs

del gen_net
if dev.type == "cuda":
    torch.cuda.empty_cache()

# 2. Load fine-tuned ICEBERG-v4-NEG IntenGNN and score all negative jobs
ick = torch.load(ckpt_path, map_location="cpu", weights_only=True)
inten_net = im_mod.IntenGNN(**ick["hyper_parameters"])
inten_net.load_state_dict(ick["state_dict"], strict=True)
inten_net = inten_net.to(dev).eval()

jobs = set()
for it in items:
    mid = str(it["mol_id"])
    for _, _, ad_m, ins, ceb in plans.get(mid, []):
        for s in it["cands"]:
            cs = smi_to_cs.get(s)
            if cs not in dag_map:
                continue
            if np.isfinite(ceb):
                jobs.add((cs, ad_m, float(ceb), ins))
            else:
                for ce_v in ice_mod.SUM_CE:
                    jobs.add((cs, ad_m, float(ce_v), ins))

jobs_list = sorted(jobs)
pred_cache = {}
inten_errs = 0
first_inten_err = ""
with torch.no_grad():
    for st in range(0, len(jobs_list), inten_bs):
        if time.time() > deadline:
            break
        chunk = jobs_list[st : st + inten_bs]
        try:
            B = len(chunk)
            dags = [dag_map[x[0]] for x in chunk]
            ads = [x[1] for x in chunk]
            ces = torch.tensor([x[2] for x in chunk], device=dev, dtype=torch.float32)
            ins_t = torch.tensor([common.instrument2onehot_pos[x[3]] for x in chunk], device=dev, dtype=torch.float32)
            nf_t = torch.tensor([d["nfrags"] for d in dags], device=dev, dtype=torch.long)
            na_t = torch.tensor([d["natoms"] for d in dags], device=dev, dtype=torch.long)
            mnf, mna = int(nf_t.max().item()), int(na_t.max().item())
            rb = dgl.batch([d["root_graph"] for d in dags]).to(dev)
            im_idx = torch.arange(B, device=dev, dtype=torch.long).repeat_interleave(nf_t)
            rr, _, _ = nn_utils.slice_batched_graph(rb, im_idx)
            fp_p = torch.zeros((B, mnf, mna), dtype=torch.bool)
            br_p = torch.zeros((B, mnf), dtype=torch.float32)
            ms_p = torch.zeros((B, mnf), dtype=torch.float32)
            ff_p = torch.zeros((B, mnf, 18), dtype=torch.float32)
            rf_t = torch.stack([d["root_form_vec"].float() for d in dags], dim=0).to(dev)
            for k, d in enumerate(dags):
                nf, na = d["nfrags"], d["natoms"]
                fp_p[k, :nf, :na] = d["frags"]; br_p[k, :nf] = d["brokens"].float()
                ms_p[k, :nf] = d["masses_no_adduct"]; ff_p[k, :nf] = d["frag_form_vecs"].float()
            fp_p, br_p, ms_p, ff_p = fp_p.to(dev), br_p.to(dev), ms_p.to(dev), ff_p.to(dev)
            fm = nn_utils.pack_padded_tensor(fp_p, nf_t)
            fg = nn_utils.batched_mask_subgraph(rr, nn_utils.pack_padded_tensor(fm, na_t.repeat_interleave(nf_t)), fm.sum(dim=-1))
            nhs = ff_p[:, :, common.element_to_ind["H"]]
            mo = torch.tensor(
                [(common.ion2mass[ad], common.ELECTRON_MASS) for ad in ads], device=dev, dtype=torch.float32
            )[:, :, None] + (torch.arange(max_broken * 2 + 1, device=dev, dtype=torch.float32)[None, None, :] - max_broken) * h_mass
            masses = ms_p[:, :, None, None] + mo[:, None, :, :]
            ad_t = torch.tensor([common.ion2onehot_pos[ad] for ad in ads], device=dev, dtype=torch.float32)
            res = inten_net.forward(
                graphs=fg, root_repr=rb, ind_maps=im_idx, num_frags=nf_t,
                broken=br_p, collision_engs=ces, precursor_mzs=torch.zeros(B, device=dev, dtype=torch.float32),
                adducts=ad_t, instruments=ins_t if inten_net.embed_instrument else None,
                max_add_hs=br_p, max_remove_hs=torch.minimum(br_p, nhs),
                masses=masses, root_forms=rf_t, frag_forms=ff_p,
            )
            pit = res["output"][:, :, 0, :].reshape(B, -1).float().cpu().numpy()
            pmz = masses.reshape(B, -1).float().cpu().numpy()
            nshift = pmz.shape[1] // mnf
            for k, job in enumerate(chunk):
                nf = dags[k]["nfrags"]
                sp = np.stack([pmz[k, : nf * nshift], pit[k, : nf * nshift]], axis=1)
                mz_p, it_p = ice_mod.post(sp, k=100)
                if len(mz_p) > 0:
                    pred_cache[job] = (mz_p.astype(np.float64), it_p.astype(np.float64))
        except Exception as _ei:
            inten_errs += 1
            if not first_inten_err:
                first_inten_err = repr(_ei)
            if dev.type == "cuda":
                torch.cuda.empty_cache()

n_scored = 0
for it in items:
    mid = str(it["mol_id"])
    pl = plans.get(mid, [])
    if not pl:
        continue
    sum_c = {}
    any_ok = False
    for s in it["cands"]:
        cs = smi_to_cs.get(s)
        if not cs:
            continue
        sims = []
        for qm, qp, ad_m, ins, ceb in pl:
            if np.isfinite(ceb):
                pr = pred_cache.get((cs, ad_m, float(ceb), ins))
            else:
                sk = (cs, ad_m, ins)
                if sk not in sum_c:
                    parts = [pred_cache.get((cs, ad_m, float(ce_v), ins)) for ce_v in ice_mod.SUM_CE]
                    parts = [p for p in parts if p is not None]
                    sum_c[sk] = ice_mod.merge(parts) if len(parts) == len(ice_mod.SUM_CE) else None
                pr = sum_c[sk]
            if pr is None:
                continue
            pm, pp = ice_mod.prep_query(pr[0], pr[1], ice_mod.FLOOR, ice_mod.TOPK, ice_mod.POWER, ice_mod.ENTW)
            sv = ice_mod.entropy_sim(qm, qp, pm, pp, ice_mod.TOL, ice_mod.PPM)
            if np.isfinite(sv):
                sims.append(float(sv))
        if sims:
            out[mid][s] = float(np.mean(sims))
            any_ok = True
    if any_ok:
        n_scored += 1

Path(out_json).write_text(json.dumps(out), encoding="utf-8")
print(
    f"[ice_neg] ok: covered={sum(bool(v) for v in plans.values())}/{len(items)} scored={n_scored} "
    f"dags={len(dag_map)}/{len(cs_list)} preds={len(pred_cache)}/{len(jobs_list)} "
    f"errs=({gen_errs},{inten_errs}) dev={dev} rdkit={rd_ver} s={time.time()-t0:.1f}"
    + (f" first_err={first_gen_err or first_inten_err}" if (first_gen_err or first_inten_err) else ""),
    flush=True,
)
'''


def build_neg_ice_items(test_df: pd.DataFrame, cands_by_mid: Dict[str, List[str]], max_specs_per_mol: int = 4) -> List[dict]:
    sp_by_mid: Dict[str, List[dict]] = defaultdict(list)
    target = {str(k) for k in cands_by_mid.keys()}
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
        if int(ok.sum()) < 2:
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
            mz=mz[ok].tolist(), it=it[ok].tolist(), prec=prec,
            adduct=ad_m, mode="negative",
            instrument=str(getattr(r, "instrument_type", "timsTOF") or "timsTOF"),
            ce_ev=ce_list if ce_list else [30.0],
            ce_orig=str(getattr(r, "collision_energy_orig", "") or ""),
            ce_units=str(getattr(r, "collision_energy_orig_units", "eV") or "eV"),
        ))

    items = []
    for mid, cands in cands_by_mid.items():
        sps = sp_by_mid.get(str(mid), [])
        if not sps or len(cands) < 2:
            continue
        if len(sps) > max_specs_per_mol:
            step = len(sps) / float(max_specs_per_mol)
            sps = [sps[int(i * step)] for i in range(max_specs_per_mol)]
        items.append(dict(mol_id=str(mid), spectra=sps, cands=list(cands)))
    return items


def run_ice_neg(
    ice_pkg_dir: str,
    inten_neg_ckpt: str,
    test_df: pd.DataFrame,
    cands_by_mid: Dict[str, List[str]],
    site_dir: str = "/kaggle/working/ice_site",
    device: str = "cuda:0",
    budget_s: float = 600.0,
    max_nodes: int = 80,
    gen_bs: int = 32,
    inten_bs: int = 64,
    max_specs_per_mol: int = 4,
) -> Dict[str, Dict[str, Optional[float]]]:
    """Run decoupled `ICEBERG-v4-NEG` cleanly in an isolated subprocess (exact `glacier_neg_helper` pattern!)."""
    items = build_neg_ice_items(test_df, cands_by_mid, max_specs_per_mol=max_specs_per_mol)
    if not items:
        return {}
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="ice_neg_") as td:
        in_p = os.path.join(td, "in.json")
        out_p = os.path.join(td, "out.json")
        sc_p = os.path.join(td, "run.py")
        Path(in_p).write_text(json.dumps(items), encoding="utf-8")
        Path(sc_p).write_text(_ICE_NEG_SUBPROC, encoding="utf-8")
        env = os.environ.copy()
        if device.startswith("cuda:"):
            env["CUDA_VISIBLE_DEVICES"] = device.split(":", 1)[1]
            sub_dev = "cuda"
        else:
            sub_dev = device
        res = subprocess.run(
            [
                sys.executable, sc_p,
                str(ice_pkg_dir), str(inten_neg_ckpt), str(site_dir),
                in_p, out_p, sub_dev, str(budget_s), str(max_nodes), str(gen_bs), str(inten_bs),
            ],
            env=env, capture_output=True, text=True, timeout=int(budget_s) + 180,
        )
        if res.stdout:
            for l in res.stdout.strip().splitlines()[-4:]:
                print(l, flush=True)
        if res.returncode != 0:
            raise RuntimeError(f"ice_neg subprocess failed (rc={res.returncode}): {res.stderr[-600:]}")
        out = json.loads(Path(out_p).read_text(encoding="utf-8"))
        print(f"[iceberg_neg_helper] Finished {len(out)}/{len(items)} mols in {time.time()-t0:.1f}s", flush=True)
        return out
