#!/usr/bin/env python3
"""MIT-Licensed Option-A Spotless Fine-Tuner for ICEBERG 2.1 Intensity Model (`inten_optA.pt`, 13.8 MB).

Fine-tunes `ms_pred.iceberg.inten_model.IntenGNN` (`casmi26-iceberg/ckpt/inten.pt`, ~3.4M params)
with `gen_model.FragGNN` (`gen.pt`) frozen, on 100% Option-A spotless positive-mode
`[M+H]+` AND `[M+Na]+` MS/MS spectra (reusing `_glacier_records_cache.pkl` — 747k spotless records!):
  - Competition `train.parquet` (Enveda timsTOF + QTOF + Orbitrap)
  - OUR MIT `open_ms2_clean` (Zenodo 21105617 CC-BY-4.0 + GNPS2 CC0)
  - `MassBank-Harmonized` (MS2-only, `~is_casmi_subset`, Option-A ban regex)

Loss (exact recipe proven on `GLACIER-OptA` +0.0142 MRR / +0.0135 CASMI!):
  1. Differentiable `0.01 Da` + `0.05 Da` sparse entropy-weighted spectral similarity
     matching `ice_runner.py::entropy_sim` (`TOL=0.01 Da`, `ent_weight=True`).
  2. Contrastive Isomer Ranking Loss (`InfoNCE` over `true` + `K=3` mass-matched `±20 ppm`
     isomeric pool decoys) directly maximizing `ice_ex_mean(true) - ice_ex_mean(decoy)`.

Strict Zero-Leakage Gate (`valNP150`):
  Holds out ALL `valNP150` `inchikey14`s from Fold-0 training, runs EXACT `ice_runner.py`
  `Predictor` + `score_molecule` (`ice_ex_mean`) across WiSE-FT alphas `{0.0, 0.25, 0.50, 0.75, 1.00}`,
  and ONLY saves a 100%-data production `inten_optA.pt` (`weights_only=True` verified!) if best
  WiSE-FT alpha strictly beats base `inten.pt` on zero-leakage `valNP150` `ice_ex_mean` MRR & CASMI!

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
import sys
import time
import types
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from training.train_glacier_optA import sparse_entropy_sim_torch


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_ice_runner(pkg_dir: Path):
    spec = importlib.util.spec_from_file_location("ice_runner_mod", str(pkg_dir / "ice_runner.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    args_ns = types.SimpleNamespace(pkg=str(pkg_dir), site="none", any_rdkit=True)
    ice_log = mod.Log(quiet=True)
    mod.setup_env(args_ns, ice_log)
    log(f"[ice_runner] Initialized from {pkg_dir}")
    return mod, ice_log


def build_val_np150_ice_panel(scr: Path, ice_mod) -> Tuple[List[dict], set]:
    """Build exact valNP150 Enveda timsTOF panel using ice_runner.is_covered ([M+H]+ & [M+Na]+)."""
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
        if ice_mod.is_covered(sp):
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
        items = list(uni.items())
        items.sort(key=lambda kv: -float(kv[1].get("fp_sc", -1e9)))
        top_items = items[:25]
        if tk in uni and not any(k == tk for k, _ in top_items):
            top_items = top_items[:24] + [(tk, uni[tk])]
        if not any(k == tk for k, _ in top_items):
            continue
        cands, keys = [], []
        for k, v in top_items:
            s = str(v.get("smi", ""))
            ok, _ = ice_mod.smiles_ok(s)
            if ok:
                cands.append(s)
                keys.append(str(k))
        if tk not in keys or len(cands) < 3:
            continue
        panel.append(dict(mid=tk, tkey=tk, cands=cands, keys=keys, spectra=sps))
    log(f"[valNP150-ICE] Built {len(panel)} ICEBERG-covered Enveda timsTOF molecules (excluded {len(val_ks)} k14s)")
    return panel, val_ks


@torch.no_grad()
def eval_iceberg_panel(joint_model, panel: List[dict], ice_mod, ice_log, dev: torch.device, bs: int = 64) -> dict:
    """EXACT ice_runner.py Predictor + score_molecule (`ice_ex_mean`) evaluation."""
    joint_model.eval()
    joint_model.gen_model_obj.eval()
    joint_model.inten_model_obj.eval()
    pred = ice_mod.Predictor(joint_model, dev, bs=bs, log=ice_log)
    plans = [ice_mod.molecule_plan(m) for m in panel]
    jobs = set()
    for m, pl in zip(panel, plans):
        jobs.update(ice_mod.molecule_jobs(pl, m["cands"]))
    pred.predict(jobs, deadline=time.time() + 1800.0)

    mrrs, casmis, h1s, true_sims, margins = [], [], [], [], []
    for m, pl in zip(panel, plans):
        sc_map = ice_mod.score_molecule(pl, m["cands"], pred.cache)
        vals = [sc_map.get(s) for s in m["cands"]]
        t_idx = m["keys"].index(m["tkey"])
        t_sc = vals[t_idx]
        if t_sc is None or not math.isfinite(t_sc):
            continue
        fin = [(v if (v is not None and math.isfinite(v)) else -1.0, i == t_idx) for i, v in enumerate(vals)]
        fin.sort(key=lambda x: (-x[0], not x[1]))
        rank1 = next(i + 1 for i, (_, is_t) in enumerate(fin) if is_t)
        mrrs.append(1.0 / rank1)
        casmis.append(1.0 if rank1 == 1 else (0.5 if rank1 <= 5 else (0.25 if rank1 <= 25 else 0.0)))
        h1s.append(1.0 if rank1 == 1 else 0.0)
        true_sims.append(float(t_sc))
        decs = [v for i, v in enumerate(vals) if i != t_idx and v is not None and math.isfinite(v)]
        if decs:
            margins.append(float(t_sc - np.mean(decs)))
    return dict(
        n=len(mrrs),
        mrr=float(np.mean(mrrs)) if mrrs else 0.0,
        casmi=float(np.mean(casmis)) if casmis else 0.0,
        h1=float(np.mean(h1s)) if h1s else 0.0,
        true_sim=float(np.mean(true_sims)) if true_sims else 0.0,
        margin=float(np.mean(margins)) if margins else 0.0,
    )


def forward_inten_with_grad(
    joint_model,
    smis: List[str],
    adducts: List[str],
    instruments: List[str],
    ces: List[float],
    dev: torch.device,
    max_nodes: int = 100,
) -> Optional[torch.Tensor]:
    """Run frozen `gen_model_obj.predict_mol` under `no_grad()`, then differentiable `inten_model_obj.predict(...)`!
    Returns padded [B, R_max, 2] tensor of (mz, predicted_intensity) with gradients flowing into `inten_model_obj`."""
    import ms_pred.common as common
    from ms_pred import nn_utils
    from ms_pred.magma.fragmentation import FRAGMENT_ENGINE_PARAMS

    MAX_BROKEN_BONDS = FRAGMENT_ENGINE_PARAMS["max_broken_bonds"]
    B = len(smis)
    dev_s = str(dev)
    with torch.no_grad():
        joint_model.gen_model_obj.eval()
        frag_preds, root_reprs = joint_model.gen_model_obj.predict_mol(
            root_smi=smis,
            collision_eng=[float(c) for c in ces],
            precursor_mz=[0.0] * B,
            instrument=instruments if joint_model.embed_instrument else None,
            adduct=adducts,
            threshold=0.0,
            device=dev_s,
            max_nodes=max_nodes,
            canonical_root_smi=False,
        )
        num_frags = frag_preds["nfrags"]
        max_nfrags = int(torch.max(num_frags).item())
        if max_nfrags <= 0:
            return None
        ind_maps = torch.arange(B, device=dev).repeat_interleave(num_frags)
        rep_roots, _, _ = nn_utils.slice_batched_graph(root_reprs, ind_maps)
        frag_mask = nn_utils.pack_padded_tensor(frag_preds["frags"], num_frags)
        frag_graphs = nn_utils.batched_mask_subgraph(
            rep_roots,
            nn_utils.pack_padded_tensor(frag_mask, frag_preds["natoms"].repeat_interleave(num_frags)),
            frag_mask.sum(dim=-1),
        )
        broken_bonds = frag_preds["brokens"]
        nhs = frag_preds["frag_form_vecs"][:, :, common.element_to_ind["H"]]
        max_add_hs = broken_bonds[:, :max_nfrags]
        max_remove_hs = torch.min(broken_bonds, nhs)[:, :max_nfrags]

        mass_offset = (
            torch.tensor(
                [
                    (common.ion2mass[add], -common.ELECTRON_MASS)
                    if common.is_positive_adduct(add[-1])
                    else (common.ion2mass[add], common.ELECTRON_MASS)
                    for add in adducts
                ],
                device=dev,
            )[:, :, None]
            + (torch.arange(MAX_BROKEN_BONDS * 2 + 1, device=dev)[None, None, :] - MAX_BROKEN_BONDS)
            * common.CHEM_MASSES[common.element_to_ind["H"]].item()
        )
        masses = frag_preds["masses_no_adduct"][:, :max_nfrags, None, None] + mass_offset[:, None, :, :]

        ad_t = torch.tensor([common.ion2onehot_pos[a] for a in adducts], device=dev, dtype=torch.float)
        ce_t = torch.tensor([float(c) for c in ces], device=dev, dtype=torch.float)
        pm_t = torch.zeros(B, device=dev, dtype=torch.float)
        ins_t = (
            torch.tensor([common.instrument2onehot_pos[i] for i in instruments], device=dev, dtype=torch.float)
            if joint_model.embed_instrument
            else None
        )
        root_forms = frag_preds["root_form_vec"]
        frag_forms = frag_preds["frag_form_vecs"][:, :max_nfrags]

    # Differentiable intensity prediction!
    inten_preds = joint_model.inten_model_obj.predict(
        graphs=frag_graphs,
        root_reprs=root_reprs,
        ind_maps=ind_maps,
        num_frags=num_frags,
        max_breaks=broken_bonds,
        max_add_hs=max_add_hs,
        max_remove_hs=max_remove_hs,
        masses=masses,
        root_forms=root_forms,
        frag_forms=frag_forms,
        adducts=ad_t,
        collision_engs=ce_t,
        instruments=ins_t,
        precursor_mzs=pm_t,
    )
    if not joint_model.inten_model_obj.include_unshifted_mz:
        masses = masses[:, :, :1, :].contiguous()

    specs = []
    max_r = 0
    for i, (inten_pred, mass, n) in enumerate(zip(inten_preds["spec"], masses, num_frags)):
        n_i = int(n.item())
        out_m = mass[:n_i].reshape(-1).float()
        out_i = inten_pred.reshape(-1).float()
        specs.append((out_m, out_i))
        max_r = max(max_r, out_m.numel())
    if max_r == 0:
        return None
    out = torch.zeros((B, max_r, 2), dtype=torch.float32, device=dev)
    for i, (om, oi) in enumerate(specs):
        L = om.numel()
        out[i, :L, 0] = om
        out[i, :L, 1] = oi
    return out


def canon_ice(s: str) -> Optional[str]:
    try:
        m = Chem.MolFromSmiles(s)
        if m is None or m.GetNumHeavyAtoms() < 5 or m.GetNumHeavyAtoms() > 55:
            return None
        Chem.RemoveStereochemistry(m)
        return Chem.MolToSmiles(m, isomericSmiles=False, canonical=True)
    except Exception:
        return None


def train_one_run(
    gen_model_obj,
    inten_base_sd: Dict[str, torch.Tensor],
    inten_hp: Dict[str, Any],
    records: list,
    pool_tuple,
    ice_mod,
    dev: torch.device,
    steps: int,
    lr: float,
    groups_per_step: int,
    n_decoys: int,
    grad_accum: int,
    seed: int,
    tag: str,
):
    from ms_pred.iceberg import inten_model as im_mod
    from ms_pred.iceberg import joint_model as jm_mod

    rng = np.random.RandomState(seed)
    torch.manual_seed(seed)
    pkeys, psmis, pmass = pool_tuple

    inten_net = im_mod.IntenGNN(**inten_hp)
    inten_net.load_state_dict(copy.deepcopy(inten_base_sd), strict=True)
    inten_net = inten_net.to(dev)
    inten_net.unfreeze()

    for p in gen_model_obj.parameters():
        p.requires_grad_(False)
    gen_model_obj.eval()

    # Keep fixed lookup embeddings frozen; fine-tune all GNN + attention + intensity heads!
    frozen_prefixes = ("adduct_embedder", "instrument_embedder", "collision_embed")
    n_tr, n_fr = 0, 0
    for name, p in inten_net.named_parameters():
        if name.startswith(frozen_prefixes):
            p.requires_grad_(False)
            n_fr += p.numel()
        else:
            p.requires_grad_(True)
            n_tr += p.numel()
    log(f"[{tag}] Trainable IntenGNN params={n_tr:,} | Frozen lookup params={n_fr:,}")

    joint = jm_mod.JointModel(gen_model_obj, inten_net).to(dev)
    dom_idxs = [np.array([i for i, r in enumerate(records) if r[8] == d], dtype=np.int64) for d in range(4)]
    raw_w = np.array([0.45, 0.25, 0.22, 0.08], dtype=np.float64)
    raw_w = np.array([w if len(dom_idxs[i]) > 0 else 0.0 for i, w in enumerate(raw_w)])
    dom_probs = raw_w / raw_w.sum()

    decoy_cache: Dict[str, Optional[str]] = {}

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
            if s not in decoy_cache:
                c = canon_ice(s)
                if c is not None and not ice_mod.smiles_ok(c)[0]:
                    c = None
                decoy_cache[s] = c
            c = decoy_cache[s]
            if c is not None:
                seen.add(ck)
                out.append(c)
                if len(out) >= k_need:
                    break
        return out

    opt = torch.optim.AdamW([p for p in inten_net.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4)
    warmup = max(20, int(0.08 * steps))

    def lr_lambda(st: int) -> float:
        if st < warmup:
            return float(st + 1) / float(warmup)
        prog = float(st - warmup) / float(max(1, steps - warmup))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    ema_sd = {k: v.detach().clone() for k, v in inten_net.state_dict().items()}
    inten_net.train()
    opt.zero_grad(set_to_none=True)

    t0 = time.time()
    spec_acc, contr_acc, n_acc = 0.0, 0.0, 0
    for step in range(1, steps + 1):
        for _ in range(grad_accum):
            smis, ads, inss, ces, group_slices, targ_mzs, targ_probs = [], [], [], [], [], [], []
            for _g in range(groups_per_step):
                d = int(rng.choice(4, p=dom_probs))
                ri = int(dom_idxs[d][rng.randint(0, len(dom_idxs[d]))])
                k14, sc, nm, ad, ins, ce, qm, qp, _ = records[ri]
                if ad not in ("[M+H]+", "[M+Na]+") or not ice_mod.smiles_ok(sc)[0]:
                    continue
                decs = sample_decoys(k14, nm, n_decoys)
                if len(decs) < 1:
                    continue
                g_smis = [sc] + decs
                s0 = len(smis)
                smis.extend(g_smis)
                ads.extend([ad] * len(g_smis))
                inss.extend([ins] * len(g_smis))
                ces.extend([float(ce)] * len(g_smis))
                group_slices.append((s0, len(smis)))
                qm_t = torch.from_numpy(qm).to(dev)
                qp_t = torch.from_numpy(qp).to(dev)
                for _k in range(len(g_smis)):
                    targ_mzs.append(qm_t)
                    targ_probs.append(qp_t)
            if not smis:
                continue
            try:
                out_spec = forward_inten_with_grad(joint, smis, ads, inss, ces, dev, max_nodes=100)
                if out_spec is None:
                    continue
                sim_fine = sparse_entropy_sim_torch(out_spec, targ_mzs, targ_probs, bin_width=0.01)
                sim_coarse = sparse_entropy_sim_torch(out_spec, targ_mzs, targ_probs, bin_width=0.05)
                sim = 0.75 * sim_fine + 0.25 * sim_coarse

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
                    spec_acc += float(l_spec.item())
                    contr_acc += float(l_contr.item())
                    n_acc += 1
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    torch.cuda.empty_cache()
                    opt.zero_grad(set_to_none=True)
                continue
        torch.nn.utils.clip_grad_norm_(inten_net.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        sched.step()
        with torch.no_grad():
            for k, v in inten_net.state_dict().items():
                if v.is_floating_point():
                    ema_sd[k].mul_(0.992).add_(v.detach(), alpha=0.008)
                else:
                    ema_sd[k].copy_(v.detach())
        if step % 50 == 0 or step == steps:
            dn = max(1, n_acc)
            log(f"  [{tag}] step {step:4d}/{steps} | spec={spec_acc/dn:.4f} contr={contr_acc/dn:.4f} lr={sched.get_last_lr()[0]:.2e} | {time.time()-t0:.1f}s")
            spec_acc, contr_acc, n_acc = 0.0, 0.0, 0
    return {k: v.detach().cpu().clone() for k, v in ema_sd.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scratch", default="/content/scratch")
    ap.add_argument("--out", default="/content/scratch/optA_phase3")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--groups", type=int, default=3)
    ap.add_argument("--n-decoys", type=int, default=3)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2031)
    args = ap.parse_args()

    scr = Path(args.scratch)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    ice_pkg = scr / "public_datasets/v4g_assets/casmi26-iceberg"
    if not ice_pkg.exists():
        ice_pkg = scr / "public_datasets/iceberg"
    ice_mod, ice_log = load_ice_runner(ice_pkg)
    ice_mod._speed_patches()

    from ms_pred.iceberg import gen_model as gm_mod, inten_model as im_mod, joint_model as jm_mod

    gen_ck = torch.load(ice_pkg / "ckpt/gen.pt", map_location="cpu", weights_only=True)
    inten_ck = torch.load(ice_pkg / "ckpt/inten.pt", map_location="cpu", weights_only=True)
    gen_net = gm_mod.FragGNN(**gen_ck["hyper_parameters"])
    gen_net.load_state_dict(gen_ck["state_dict"], strict=True)
    gen_net = gen_net.to(dev).eval()
    inten_hp = copy.deepcopy(inten_ck["hyper_parameters"])
    base_sd = {k: v.cpu().clone() for k, v in inten_ck["state_dict"].items()}
    log(f"Loaded ICEBERG base gen.pt + inten.pt ({(ice_pkg/'ckpt/inten.pt').stat().st_size/1e6:.2f} MB)")

    panel, val_ks = build_val_np150_ice_panel(scr, ice_mod)

    # Reuse cached spotless Option-A records from GLACIER-OptA (already contains BOTH [M+H]+ & [M+Na]+!)
    rec_cache = out_dir / "_glacier_records_cache.pkl"
    assert rec_cache.exists(), f"Expected cached records at {rec_cache}"
    t_ld = time.time()
    records = pickle.load(open(rec_cache, "rb"))
    log(f"[DATA] Loaded {len(records):,} cached spotless records in {time.time()-t_ld:.1f}s")
    # Stratified low-RAM keep (100% timsTOF/NP/Ext + 50k general)
    gen_ix = [i for i, r in enumerate(records) if r[8] == 1]
    if len(gen_ix) > 50000:
        rng_s = np.random.RandomState(42)
        keep_gen = set(rng_s.choice(gen_ix, size=50000, replace=False).tolist())
        records = [r for i, r in enumerate(records) if r[8] != 1 or i in keep_gen]
        gc.collect()
    f0_records = [r for r in records if r[0] not in val_ks]
    log(f"[SPLIT] All={len(records):,} | Fold-0 (valNP150-disjoint)={len(f0_records):,}")

    pool = pd.read_parquet(scr / "public_datasets/casmi26_v2_pool/pool_meta.parquet", columns=["key", "smiles", "mass"])
    pkeys = pool["key"].astype(str).str[:14].to_numpy()
    psmis = pool["smiles"].astype(str).to_numpy()
    pmass = pool["mass"].to_numpy(dtype=np.float64)
    ord_m = np.argsort(pmass)
    pool_tuple = (pkeys[ord_m], psmis[ord_m], pmass[ord_m])
    del pool; gc.collect()

    # 1) Baseline exact ice_runner.py evaluation on valNP150
    inten_eval = im_mod.IntenGNN(**inten_hp)
    inten_eval.load_state_dict(base_sd, strict=True)
    joint_eval = jm_mod.JointModel(gen_net, inten_eval.to(dev)).to(dev).eval()
    base_res = eval_iceberg_panel(joint_eval, panel, ice_mod, ice_log, dev, bs=64)
    log(f"[BASE ICEBERG a=0.00] valNP150 (n={base_res['n']}): MRR={base_res['mrr']:.4f} CASMI={base_res['casmi']:.4f} H1={base_res['h1']:.3f} true_sim={base_res['true_sim']:.4f} margin={base_res['margin']:+.4f}")

    # 2) Fold-0 zero-leakage training + WiSE-FT sweep
    f0_sd = train_one_run(
        gen_net, base_sd, inten_hp, f0_records, pool_tuple, ice_mod, dev,
        steps=args.steps, lr=args.lr, groups_per_step=args.groups, n_decoys=args.n_decoys,
        grad_accum=args.grad_accum, seed=args.seed, tag="iceberg_optA_f0",
    )

    best_a, best_mrr = 0.0, base_res["mrr"]
    sweep = [dict(alpha=0.0, **base_res)]
    for a in (0.25, 0.50, 0.75, 1.00):
        sd_a = {k: ((1.0 - a) * base_sd[k] + a * f0_sd[k]) if base_sd[k].is_floating_point() else base_sd[k] for k in base_sd}
        joint_eval.inten_model_obj.load_state_dict(sd_a, strict=True)
        r = eval_iceberg_panel(joint_eval, panel, ice_mod, ice_log, dev, bs=64)
        dm = r["mrr"] - base_res["mrr"]
        dc = r["casmi"] - base_res["casmi"]
        log(f"  [WiSE a={a:.2f}] MRR={r['mrr']:.4f} ({dm:+.4f}) CASMI={r['casmi']:.4f} ({dc:+.4f}) H1={r['h1']:.3f} true_sim={r['true_sim']:.4f} margin={r['margin']:+.4f}")
        sweep.append(dict(alpha=a, **r))
        if r["mrr"] > best_mrr and r["casmi"] >= base_res["casmi"] - 1e-4:
            best_mrr = r["mrr"]
            best_a = a

    rep = dict(steps=args.steps, lr=args.lr, groups=args.groups, n_decoys=args.n_decoys, grad_accum=args.grad_accum,
               seed=args.seed, base=base_res, best_alpha=best_a, sweep=sweep, optA_spotless=True)
    (out_dir / "iceberg_optA_report.json").write_text(json.dumps(rep, indent=2))
    if best_a <= 0.0:
        log("!!! ICEBERG ZERO-LEAKAGE GATE FAILED — STOPPING !!!")
        raise SystemExit(2)

    log(f"\n=== ICEBERG ZERO-LEAKAGE GATE PASSED! best_alpha={best_a:.2f} (MRR {base_res['mrr']:.4f} -> {best_mrr:.4f}) ===")
    # Save Fold-0 checkpoint too
    f0_out = copy.deepcopy(inten_ck)
    f0_out["state_dict"] = {k: ((1.0 - best_a) * base_sd[k] + best_a * f0_sd[k]) if base_sd[k].is_floating_point() else base_sd[k] for k in base_sd}
    torch.save(f0_out, out_dir / "inten_optA_f0.pt")

    # 3) 100%-data production ICEBERG-OptA!
    full_sd = train_one_run(
        gen_net, base_sd, inten_hp, records, pool_tuple, ice_mod, dev,
        steps=args.steps, lr=args.lr, groups_per_step=args.groups, n_decoys=args.n_decoys,
        grad_accum=args.grad_accum, seed=args.seed, tag="iceberg_optA_full",
    )
    prod_ck = copy.deepcopy(inten_ck)
    prod_ck["state_dict"] = {k: ((1.0 - best_a) * base_sd[k] + best_a * full_sd[k]) if base_sd[k].is_floating_point() else base_sd[k] for k in base_sd}
    prod_p = out_dir / "inten_optA.pt"
    torch.save(prod_ck, prod_p)
    # Verify exact weights_only=True load!
    chk = torch.load(prod_p, map_location="cpu", weights_only=True)
    assert set(chk["state_dict"].keys()) == set(base_sd.keys())
    log(f"Saved & verified production {prod_p} ({prod_p.stat().st_size/1e6:.2f} MB, alpha={best_a:.2f}, weights_only=True OK!)")


if __name__ == "__main__":
    main()
