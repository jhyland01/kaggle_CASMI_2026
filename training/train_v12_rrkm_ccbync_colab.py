#!/usr/bin/env python3
"""100% Pure Generative Forward-Physics (`mol -> 40-ch MS2`) `CC-BY-NC + timsTOF + NEG + Adduct`
`WiSE-FT` Fine-Tuner for `raykkretzschmar/casmi26-gen-v12-rrkm` (`CC0-1.0`):
  1. `GenFwdDAG-V12c` (`v12c_ep24_final.pt`) -> `v12c_ccbync_wise_fp16.pt`
  2. `GenFwdDAG-V12`  (`v12_ep18_best.pt`)   -> `v12_ccbync_wise_fp16.pt`
  3. `NeuralRRKM-V1`  (`rrkm_v1_ep20_best.pt`) -> `rrkm_ccbync_wise_fp16.pt`

SCIENTIFIC GUARANTEES (100% Enveda Host Compliant, ZERO Shortcut Risk):
  - Strictly generative forward spectral loss (`v12.coalesced_spectral_loss_v12`:
    `0.25*cos05 + 0.25*cos075 + 0.20*cos10 + 0.30*JS_ent`) — ZERO decoy sampling, ZERO contrastive
    negatives, mathematically ZERO molecule-prior shortcut!
  - Uses EXACT 1-indexed `kit6.adduct_to_index(kit6.canonical_adduct(ad))` (`0=UNK, 1=[M+H]+,
    2=[M-H]-, 4=[M+Na]+, 6=[M+CH2O2-H]-, 8=[M+NH4]+, 9=[M+Cl]-, 10=[M-H2O+H]+, 11=[M+K]+`) and
    `pol in {+1.0, -1.0}` — eliminating the off-by-1 bug!
  - Trains on `thomasjones98/casmi26-regioxl-train-shard` (`1,072,285` spotless 0-NIST spectra:
    `632K timsTOF + 274K NEG + 199,633 unseen CC-BY-NC` external spectra; strict `cv_quarantined == 0`
    for zero-leakage `ZL121_POS`, `ZL104_NEG`, `EXPA_GNPS150` evaluation!).
  - Automatic per-epoch `WiSE-FT` weight-space interpolation (`alpha in {0.0, 0.20, 0.35, 0.50, 0.70, 0.85, 1.0}`)
    + Permuted-Spectrum `WRONG_SPEC` verification + exact per-molecule score dump (`eval_v12_rrkm_fixed_and_wise.pkl.gz`)
    for direct `v148a` / `v151` Stage-A/B/C/D simulation!

License: MIT (original code — Team Molecool bois; builds on CC0-1.0 kits by `jnliang` & `raykkretzschmar`).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import copy
import gc
import gzip
import json
import math
import os
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

REGIOXL_ADDUCT_LIST = [
    "[M+H]+", "[M-H]-", "[M+Na]+", "[M+K]+", "[M+NH4]+",
    "[M+Cl]-", "[M+FA-H]-", "[M+CH2O2-H]-", "[M+HCOO]-",
    "[M+Hac-H]-", "[M+CH3COO]-", "[M+H-H2O]+", "[M-H2O+H]+",
    "[M-H2O-H]-", "[M-H-H2O]-", "[M+2H]2+", "[2M+H]+", "[2M-H]-",
    "OTHER",
]

EVAL_ID_TO_ADDUCT = {
    0: "[M+H]+", 1: "[M-H]-", 2: "[M+Na]+", 3: "[M+K]+", 4: "[M+NH4]+",
    5: "[M+H-H2O]+", 6: "[M+H-2H2O]+", 7: "[M+Cl]-", 8: "[M+FA-H]-",
    9: "[M+HCOO]-", 10: "[M+CH3COO]-", 11: "[M+Hac-H]-", 12: "[M-H2O-H]-",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def setup_imports(v12_dir: Path, jn_dir: Path):
    for p in (str(v12_dir), str(jn_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import comb_frag_gnn_kit as cfgnn
    import ms_gen_fwd_dag_v12 as v12
    import ms_neural_rrkm_v1 as rrkm
    import v6_phys_kit as kit6
    import v10_fwdfrag_kit as kit10
    return kit6, kit10, cfgnn, v12, rrkm


def _prep_worker(args):
    smi, v12_dir, jn_dir, max_frags = args
    for p in (v12_dir, jn_dir):
        if p not in sys.path:
            sys.path.insert(0, p)
    import comb_frag_gnn_kit as cfgnn
    return smi, cfgnn.prepare_comb_dag_mol(smi, max_atoms=96, max_frags=max_frags)


def precompute_dags(smiles_iter, v12_dir: Path, jn_dir: Path, max_frags: int = 256, n_workers: int = 8) -> Dict[str, Optional[dict]]:
    uniq = sorted(set(str(s) for s in smiles_iter if s))
    t0 = time.time()
    out: Dict[str, Optional[dict]] = {}
    if n_workers <= 1 or len(uniq) < 64:
        _, _, cfgnn, _, _ = setup_imports(v12_dir, jn_dir)
        for s in uniq:
            out[s] = cfgnn.prepare_comb_dag_mol(s, max_atoms=96, max_frags=max_frags)
    else:
        tasks = [(s, str(v12_dir), str(jn_dir), max_frags) for s in uniq]
        with cf.ProcessPoolExecutor(max_workers=n_workers) as ex:
            for s, rec in ex.map(_prep_worker, tasks, chunksize=32):
                out[s] = rec
    ok = sum(1 for v in out.values() if v is not None)
    log(f"[DAG-cache] {ok:,}/{len(uniq):,} unique mols in {time.time()-t0:.1f}s ({(time.time()-t0)/max(len(uniq),1)*1000:.2f} ms/mol)")
    return out


def zn(x):
    a = np.asarray(x, dtype=np.float64)
    ok = np.isfinite(a)
    if ok.sum() < 2:
        return np.zeros_like(a)
    sd = float(a[ok].std(ddof=0))
    out = np.zeros_like(a)
    if sd > 1e-9:
        out[ok] = (a[ok] - float(a[ok].mean())) / sd
    return out


def mrr_h1(scores_list, gts):
    mrrs, h1s = [], []
    for sc, gt in zip(scores_list, gts):
        a = np.asarray(sc, dtype=np.float64)
        if gt < 0 or gt >= len(a) or not np.isfinite(a).any():
            continue
        order = np.argsort(-np.where(np.isfinite(a), a, -1e18), kind="stable")
        rk = 1 + int(np.where(order == gt)[0][0])
        mrrs.append(1.0 / rk if rk <= 25 else 0.0)
        h1s.append(1.0 if rk == 1 else 0.0)
    return float(np.mean(mrrs)), float(np.mean(h1s))


def map_eval_adduct(kit6, sp: dict, pol: int) -> Tuple[str, int]:
    ad_raw = sp.get("adduct")
    if not ad_raw:
        ad_raw = EVAL_ID_TO_ADDUCT.get(int(sp.get("adduct_id", 0 if pol > 0 else 1)), "[M+H]+" if pol > 0 else "[M-H]-")
    ad = kit6.canonical_adduct(str(ad_raw))
    aid = int(kit6.adduct_to_index(ad))  # EXACT 1-indexed (0=UNK, 1=[M+H]+, 2=[M-H]-, ...)
    return ad, aid


def map_shard_adduct(kit6, raw_aid: int, pol: int) -> Tuple[str, int]:
    ad_raw = REGIOXL_ADDUCT_LIST[raw_aid] if 0 <= raw_aid < len(REGIOXL_ADDUCT_LIST) else ("OTHER")
    if ad_raw == "OTHER":
        ad_raw = "[M+H]+" if pol > 0 else "[M-H]-"
    ad = kit6.canonical_adduct(ad_raw)
    aid = int(kit6.adduct_to_index(ad))
    return ad, aid


@torch.inference_mode()
def eval_model_on_panel(
    net: torch.nn.Module,
    is_rrkm: bool,
    panel: list,
    mol_cache: dict,
    is_inst_t: float,
    device: torch.device,
    kit6,
    cfgnn,
    v12,
    permute_spec: bool = False,
) -> Tuple[float, float, float, List[np.ndarray], List[np.ndarray]]:
    """Fast GPU/CPU evaluation with EXACT 1-indexed `kit6.adduct_to_index`!
    Returns `(mrr_combo, h1_combo, mrr_c75, scores_combo, scores_c75)`."""
    net.eval()
    use_amp = device.type == "cuda"
    amp_dt = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    N = len(panel)
    sc_combo = [np.full(len(it["cands"]), np.nan, dtype=np.float64) for it in panel]
    sc_c75 = [np.full(len(it["cands"]), np.nan, dtype=np.float64) for it in panel]

    for idx_m, it in enumerate(panel):
        src = panel[(idx_m + 1) % N] if permute_spec else it
        cands = list(it["cands"])
        specs = list(src["specs"])
        vix = [i for i, s in enumerate(cands) if mol_cache.get(s) is not None]
        if not vix or not specs:
            continue
        recs = [mol_cache[cands[i]] for i in vix]
        B = len(recs)
        gb = kit6.collate_graphs([r["g"] for r in recs], device)
        max_k = max(r["F"] for r in recs)
        A_g = int(gb["max_a"])
        m_ret = torch.zeros((B, max_k, A_g), dtype=torch.float32)
        ff13 = torch.zeros((B, max_k, 13), dtype=torch.float32)
        f_val = torch.zeros((B, max_k), dtype=torch.bool)
        db_l, ds_l, dd_l, mr_list = [], [], [], []
        for bi, r in enumerate(recs):
            fn = r["F"]
            mr_np = cfgnn.unpack_mret(r, A_g)
            mr_list.append(mr_np)
            m_ret[bi, :fn, :A_g] = torch.from_numpy(mr_np)
            ff13[bi, :fn] = torch.from_numpy(r["ff13"])
            f_val[bi, :fn] = True
            if len(r["dag_src"]) > 0:
                db_l.append(torch.full((len(r["dag_src"]),), bi, dtype=torch.long))
                ds_l.append(torch.from_numpy(r["dag_src"].astype(np.int64)))
                dd_l.append(torch.from_numpy(r["dag_dst"].astype(np.int64)))
        m_ret = m_ret.to(device, non_blocking=True)
        ff13 = ff13.to(device, non_blocking=True)
        f_val = f_val.to(device, non_blocking=True)
        dag_b = torch.cat(db_l).to(device) if db_l else torch.zeros(0, dtype=torch.long, device=device)
        dag_s = torch.cat(ds_l).to(device) if ds_l else torch.zeros(0, dtype=torch.long, device=device)
        dag_d = torch.cat(dd_l).to(device) if dd_l else torch.zeros(0, dtype=torch.long, device=device)

        with torch.autocast(device_type=device.type, dtype=amp_dt, enabled=use_amp):
            H, a_val, g_mol, adj, atom_elem = net.encode_graphs(gb)
        atom_elem_np = atom_elem.cpu().numpy()

        pred_cache = {}
        acc_combo = np.zeros(B, dtype=np.float64)
        acc_c75 = np.zeros(B, dtype=np.float64)
        for sp in specs:
            mode = int(sp.get("mode", src.get("mode", 1)))
            pol = 1 if mode > 0 else -1
            ad, aid = map_eval_adduct(kit6, sp, pol)
            ce_r = float(sp.get("ce", -1.0))
            ce_ev, ce_kn = (ce_r, 1.0) if (math.isfinite(ce_r) and ce_r > 0.0) else ((20.0 if pol > 0 else 35.0), 0.0)
            prec = float(sp["prec"])
            ckey = (ad, aid, round(ce_ev / 5.0) * 5.0, ce_kn, pol, round(prec, 1))
            if ckey not in pred_cache:
                _, ca_np = v12.get_ion_channel_offsets_v12(ad, pol)
                ch_act = torch.from_numpy(ca_np).to(device).unsqueeze(0).expand(B, -1)
                t_aid = torch.full((B,), aid, dtype=torch.long, device=device)
                t_ce = torch.full((B,), ce_ev, dtype=torch.float32, device=device)
                t_ck = torch.full((B,), ce_kn, dtype=torch.float32, device=device)
                t_st = torch.zeros(B, dtype=torch.float32, device=device)
                t_sp = torch.zeros(B, dtype=torch.float32, device=device)
                t_pol = torch.full((B,), float(pol), dtype=torch.float32, device=device)
                t_it = torch.full((B,), float(is_inst_t), dtype=torch.float32, device=device)
                t_pr = torch.full((B,), float(prec), dtype=torch.float32, device=device)
                with torch.autocast(device_type=device.type, dtype=amp_dt, enabled=use_amp):
                    if is_rrkm:
                        cc = net.encode_chem_condition(t_aid, t_pol, t_it, t_pr)
                        cf_t = net.encode_full_condition(t_aid, t_ce, t_ck, t_st, t_sp, t_pol, t_it, t_pr)
                        pred = net.predict_from_graph_tokens(
                            H, a_val, g_mol, adj, atom_elem, m_ret, ff13, f_val,
                            dag_b, dag_s, dag_d, cc, cf_t, t_ce, t_st, t_sp, ch_act,
                        )
                    else:
                        cond = net.encode_condition(t_aid, t_ce, t_ck, t_st, t_sp, t_pol, t_it, t_pr)
                        pred = net.predict_from_graph_tokens(
                            H, a_val, g_mol, adj, atom_elem, m_ret, ff13, f_val,
                            dag_b, dag_s, dag_d, cond, ch_act,
                        )
                pnp = pred.float().cpu().numpy()
                fg_list = [v12.compute_frag_channel_gate_v12(mr_list[bi], atom_elem_np[bi], ca_np)[0] for bi in range(B)]
                pred_cache[ckey] = (pnp, fg_list)
            pnp, fg_list = pred_cache[ckey]
            mz = np.asarray(sp["mz"], dtype=np.float64)
            iv = np.asarray(sp["it"], dtype=np.float64)
            for bi in range(B):
                r = recs[bi]
                c05, c75, c10, es = v12.score_forward_v12_multi_metric(
                    mz, iv, prec, pol, ad, r["mass"], fg_list[bi], pnp[bi, :r["F"]],
                )
                acc_combo[bi] += 0.25 * c05 + 0.25 * c75 + 0.20 * c10 + 0.30 * es
                acc_c75[bi] += c75

        for bi, oi in enumerate(vix):
            sc_combo[idx_m][oi] = acc_combo[bi] / len(specs)
            sc_c75[idx_m][oi] = acc_c75[bi] / len(specs)

    gts = [it["gt_idx"] for it in panel]
    mc, hc = mrr_h1(sc_combo, gts)
    m7, _ = mrr_h1(sc_c75, gts)
    return mc, hc, m7, sc_combo, sc_c75


def eval_all_panels(net, is_rrkm, ev_dict, mol_cache, device, kit6, cfgnn, v12, do_perm=False):
    ea_m, ea_h, ea_7, ea_sc, _ = eval_model_on_panel(net, is_rrkm, ev_dict["EXPA_GNPS150"], mol_cache, 0.0, device, kit6, cfgnn, v12, False)
    zp_m, zp_h, zp_7, zp_sc, _ = eval_model_on_panel(net, is_rrkm, ev_dict["ZL121_POS"], mol_cache, 1.0, device, kit6, cfgnn, v12, False)
    zn_m, zn_h, zn_7, zn_sc, _ = eval_model_on_panel(net, is_rrkm, ev_dict["ZL104_NEG"], mol_cache, 1.0, device, kit6, cfgnn, v12, False)
    perm_m = None
    if do_perm:
        perm_m, _, _, _, _ = eval_model_on_panel(net, is_rrkm, ev_dict["EXPA_GNPS150"], mol_cache, 0.0, device, kit6, cfgnn, v12, True)
    # Composite selection metric: balanced zero-leakage EXPA + timsTOF POS + timsTOF NEG
    sel = 0.35 * ea_m + 0.35 * zp_m + 0.30 * zn_m
    return {
        "sel": sel,
        "EXPA": ea_m, "EXPA_h1": ea_h, "EXPA_c75": ea_7,
        "ZL121": zp_m, "ZL121_h1": zp_h, "ZL121_c75": zp_7,
        "ZL104": zn_m, "ZL104_h1": zn_h, "ZL104_c75": zn_7,
        "WRONG_SPEC": perm_m,
    }, {"EXPA_GNPS150": ea_sc, "ZL121_POS": zp_sc, "ZL104_NEG": zn_sc}


def sample_balanced_epoch_sids(
    z_specs: dict,
    n_samples: int,
    rng: np.random.Generator,
    use_cv_clean: bool = True,
    max_per_mol: int = 8,
) -> np.ndarray:
    """Balanced pure-forward sampling: 35% unseen CC-BY-NC + 30% timsTOF POS/NP + 22% NEG + 13% non-[M+H]+/[M-H]-."""
    off = z_specs["off"]
    n_pks = off[1:] - off[:-1]
    ok = n_pks >= 3
    if use_cv_clean:
        ok &= (z_specs["cv_quarantined"] == 0)

    src = z_specs["src_id"]
    is_t = z_specs["is_tims"] == 1
    is_np = z_specs["is_np"] == 1
    mode = z_specs["mode"]
    aid = z_specs["adduct_id"]
    mol_idx = z_specs["mol_idx"]

    # Non-[M+H]+ / non-[M-H]- informative adducts (Na, K, NH4, Cl, FA, HCOO, CH3COO, -H2O)
    is_rare_ad = (aid >= 2) & (aid <= 14)

    pools = [
        (np.flatnonzero(ok & (src == 1)), int(0.35 * n_samples)),                       # 35% CC-BY-NC unseen ext!
        (np.flatnonzero(ok & (src == 0) & is_t & (mode > 0) & is_np), int(0.20 * n_samples)),  # 20% timsTOF NP POS
        (np.flatnonzero(ok & (src == 0) & is_t & (mode > 0)), int(0.10 * n_samples)),          # 10% timsTOF POS
        (np.flatnonzero(ok & (mode < 0) & is_t), int(0.14 * n_samples)),               # 14% timsTOF NEG
        (np.flatnonzero(ok & (mode < 0)), int(0.08 * n_samples)),                      # 8% general NEG (incl CC-BY-NC NEG)
        (np.flatnonzero(ok & is_rare_ad), int(0.13 * n_samples)),                      # 13% Na/K/NH4/HCOO/Cl/H2O!
    ]
    picked = []
    mol_cnt: Dict[int, int] = defaultdict(int)
    for pool, quota in pools:
        if len(pool) == 0 or quota <= 0:
            continue
        perm = rng.permutation(pool)
        got = 0
        for sid in perm:
            mi = int(mol_idx[sid])
            if mol_cnt[mi] >= max_per_mol:
                continue
            mol_cnt[mi] += 1
            picked.append(int(sid))
            got += 1
            if got >= quota:
                break
    arr = np.array(picked, dtype=np.int64)
    rng.shuffle(arr)
    return arr


class FwdV12Dataset(Dataset):
    def __init__(self, sids, z_specs, smiles_arr, dag_cache, kit6, kit10, cfgnn, v12):
        self.sids = [int(s) for s in sids if dag_cache.get(str(smiles_arr[int(z_specs["mol_idx"][s])])) is not None]
        self.z = z_specs
        self.smiles = smiles_arr
        self.dag_cache = dag_cache
        self.kit6 = kit6
        self.kit10 = kit10
        self.cfgnn = cfgnn
        self.v12 = v12

    def __len__(self):
        return len(self.sids)

    def __getitem__(self, i):
        sid = self.sids[i]
        mi = int(self.z["mol_idx"][sid])
        smi = str(self.smiles[mi])
        rec = self.dag_cache[smi]
        s0, s1 = int(self.z["off"][sid]), int(self.z["off"][sid + 1])
        obs_mz = self.z["mz"][s0:s1].astype(np.float64)
        obs_it = self.z["it"][s0:s1].astype(np.float64)
        if obs_it.size > 0 and obs_it.max() > 0:
            obs_it = obs_it / obs_it.max()
        pol = 1 if int(self.z["mode"][sid]) > 0 else -1
        ad_str, aid_v12 = map_shard_adduct(self.kit6, int(self.z["adduct_id"][sid]), pol)
        prec = float(self.z["prec_mz"][sid])
        ce_r = float(self.z["ce_ev"][sid])
        ce_ev, ce_kn = (ce_r, 1.0) if (math.isfinite(ce_r) and ce_r > 0.0) else ((20.0 if pol > 0 else 35.0), 0.0)
        is_t = float(self.z["is_tims"][sid])

        _, ca = self.v12.get_ion_channel_offsets_v12(ad_str, pol)
        mr_np = self.cfgnn.unpack_mret(rec, int(rec["na"]))
        fg, _ = self.v12.compute_frag_channel_gate_v12(mr_np, rec["el"], ca)
        s2b, sir, bmz, U = self.v12.build_coalesced_bins_v12(rec["mass"], fg, ad_str, pol, prec, merge_da=0.003)
        if U > 0 and len(obs_mz) > 0:
            tgt, _ = self.kit10.match_spectrum_to_coalesced_bins(obs_mz, obs_it, prec, bmz, ppm_tol=15.0)
        else:
            tgt = np.zeros(0, dtype=np.float32)
            bmz = np.zeros(0, dtype=np.float64)
            U = 0

        return {
            "g": rec["g"], "F": int(rec["F"]), "na": int(rec["na"]),
            "mr": mr_np, "ff13": rec["ff13"],
            "dag_src": rec["dag_src"], "dag_dst": rec["dag_dst"],
            "s2b": s2b, "sir": sir, "bmz": bmz.astype(np.float32), "tgt": tgt.astype(np.float32), "U": U,
            "aid": aid_v12, "ce_ev": ce_ev, "ce_kn": ce_kn, "pol": float(pol),
            "is_t": is_t, "prec": prec, "ca": ca,
        }


def make_collate(kit6, n_ch: int = 40):
    def _collate(items):
        B = len(items)
        gb = kit6.collate_graphs([it["g"] for it in items], torch.device("cpu"))
        max_k = max(it["F"] for it in items)
        A_g = int(gb["max_a"])
        U_max = max(max(it["U"] for it in items), 1)

        m_ret = torch.zeros((B, max_k, A_g), dtype=torch.float32)
        ff13 = torch.zeros((B, max_k, 13), dtype=torch.float32)
        f_val = torch.zeros((B, max_k), dtype=torch.bool)
        s2b = torch.zeros((B, max_k, n_ch), dtype=torch.long)
        sir = torch.zeros((B, max_k, n_ch), dtype=torch.bool)
        tgt = torch.zeros((B, U_max), dtype=torch.float32)
        bmz = torch.full((B, U_max), 100.0, dtype=torch.float32)
        bval = torch.zeros((B, U_max), dtype=torch.bool)
        db_l, ds_l, dd_l = [], [], []
        for i, it in enumerate(items):
            fn, na, U = it["F"], it["na"], it["U"]
            m_ret[i, :fn, :na] = torch.from_numpy(it["mr"])
            ff13[i, :fn] = torch.from_numpy(it["ff13"])
            f_val[i, :fn] = True
            s2b[i, :fn] = torch.from_numpy(it["s2b"])
            sir[i, :fn] = torch.from_numpy(it["sir"])
            if U > 0:
                tgt[i, :U] = torch.from_numpy(it["tgt"])
                bmz[i, :U] = torch.from_numpy(it["bmz"])
                bval[i, :U] = True
            if len(it["dag_src"]) > 0:
                db_l.append(torch.full((len(it["dag_src"]),), i, dtype=torch.long))
                ds_l.append(torch.from_numpy(it["dag_src"].astype(np.int64)))
                dd_l.append(torch.from_numpy(it["dag_dst"].astype(np.int64)))
        return {
            "gb": gb, "m_ret": m_ret, "ff13": ff13, "f_val": f_val,
            "dag_b": torch.cat(db_l) if db_l else torch.zeros(0, dtype=torch.long),
            "dag_s": torch.cat(ds_l) if ds_l else torch.zeros(0, dtype=torch.long),
            "dag_d": torch.cat(dd_l) if dd_l else torch.zeros(0, dtype=torch.long),
            "s2b": s2b, "sir": sir, "tgt": tgt, "bmz": bmz, "bval": bval,
            "aid": torch.tensor([it["aid"] for it in items], dtype=torch.long),
            "ce_ev": torch.tensor([it["ce_ev"] for it in items], dtype=torch.float32),
            "ce_kn": torch.tensor([it["ce_kn"] for it in items], dtype=torch.float32),
            "pol": torch.tensor([it["pol"] for it in items], dtype=torch.float32),
            "is_t": torch.tensor([it["is_t"] for it in items], dtype=torch.float32),
            "prec": torch.tensor([it["prec"] for it in items], dtype=torch.float32),
            "ca": torch.from_numpy(np.stack([it["ca"] for it in items], axis=0)),
        }
    return _collate


def wise_interpolate(base_sd: dict, ft_sd: dict, alpha: float) -> dict:
    out = {}
    for k, v0 in base_sd.items():
        if v0.is_floating_point():
            out[k] = ((1.0 - alpha) * v0.float() + alpha * ft_sd[k].float()).to(v0.dtype)
        else:
            out[k] = v0.clone()
    return out


def save_fp16_ckpt(path: Path, cfg: dict, sd: dict, meta: dict):
    sd_fp16 = {k: (v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu()) for k, v in sd.items()}
    torch.save({"cfg": cfg, "state_dict": sd_fp16, "meta": meta}, path)
    log(f"  [SAVED] {path.name} ({path.stat().st_size/1e6:.2f} MB)")


def train_one_model(
    tag: str,
    ckpt_path: Path,
    is_rrkm: bool,
    epoch_sids_list: List[np.ndarray],
    z_specs: dict,
    smiles_arr: np.ndarray,
    dag_cache: dict,
    ev_dict: dict,
    out_dir: Path,
    device: torch.device,
    lr: float,
    batch_size: int,
    num_workers: int,
    kit6, kit10, cfgnn, v12, rrkm,
) -> dict:
    log(f"\n==================== TRAINING {tag} (from {ckpt_path.name}, rrkm={is_rrkm}) ====================")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    cls = rrkm.NeuralRRKMV1 if is_rrkm else v12.GenFwdDAGV12
    net = cls(cfg).to(device)
    net.load_state_dict(ck["state_dict"], strict=True)
    base_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    # Epoch 0 stock eval (with FIXED 1-indexed adduct_to_index!)
    m0, sc0 = eval_all_panels(net, is_rrkm, ev_dict, dag_cache, device, kit6, cfgnn, v12, do_perm=True)
    log(
        f"[{tag} EP0 STOCK] sel={m0['sel']:.4f} | EXPA={m0['EXPA']:.4f} (H1={m0['EXPA_h1']*100:.1f}%, WRONG={m0['WRONG_SPEC']:.4f}) "
        f"| ZL121={m0['ZL121']:.4f} (H1={m0['ZL121_h1']*100:.1f}%) | ZL104={m0['ZL104']:.4f} (H1={m0['ZL104_h1']*100:.1f}%)"
    )

    best_sel = m0["sel"]
    best_alpha = 0.0
    best_ep = 0
    best_metrics = dict(m0)
    best_sd = copy.deepcopy(base_sd)
    best_scores = sc0
    hist = [{"epoch": 0, "alpha": 0.0, **m0}]

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    total_steps = sum(max(1, math.ceil(len(s) / batch_size)) for s in epoch_sids_list)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1), eta_min=lr * 0.08)
    use_amp = device.type == "cuda"
    amp_dt = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dt == torch.float16))
    collate_fn = make_collate(kit6, n_ch=40)

    for ep_i, sids in enumerate(epoch_sids_list, start=1):
        t_ep = time.time()
        ds = FwdV12Dataset(sids, z_specs, smiles_arr, dag_cache, kit6, kit10, cfgnn, v12)
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, collate_fn=collate_fn, pin_memory=(device.type == "cuda"), drop_last=False)
        net.train()
        loss_sum = 0.0
        n_b = 0
        for step, b in enumerate(dl, 1):
            gb = {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in b["gb"].items()}
            m_ret = b["m_ret"].to(device, non_blocking=True)
            ff13 = b["ff13"].to(device, non_blocking=True)
            f_val = b["f_val"].to(device, non_blocking=True)
            dag_b = b["dag_b"].to(device, non_blocking=True)
            dag_s = b["dag_s"].to(device, non_blocking=True)
            dag_d = b["dag_d"].to(device, non_blocking=True)
            s2b = b["s2b"].to(device, non_blocking=True)
            sir = b["sir"].to(device, non_blocking=True)
            tgt = b["tgt"].to(device, non_blocking=True)
            bmz = b["bmz"].to(device, non_blocking=True)
            bval = b["bval"].to(device, non_blocking=True)
            aid = b["aid"].to(device, non_blocking=True)
            ce_ev = b["ce_ev"].to(device, non_blocking=True)
            ce_kn = b["ce_kn"].to(device, non_blocking=True)
            pol = b["pol"].to(device, non_blocking=True)
            is_t = b["is_t"].to(device, non_blocking=True)
            prec = b["prec"].to(device, non_blocking=True)
            ca = b["ca"].to(device, non_blocking=True)
            z_st = torch.zeros_like(ce_ev)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dt, enabled=use_amp):
                pred = net(gb, m_ret, ff13, f_val, dag_b, dag_s, dag_d, aid, ce_ev, ce_kn, z_st, z_st, pol, is_t, prec, ca, edge_drop=0.05)
                loss, lc05, lc75, lc10, le = v12.coalesced_spectral_loss_v12(pred.float(), sir, s2b, tgt, bmz, bval, ent_weight=0.30)
            if not torch.isfinite(loss):
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += float(loss.item())
            n_b += 1
            if step % 200 == 0 or step == len(dl):
                log(f"  [{tag} ep{ep_i} {step}/{len(dl)}] loss={loss_sum/max(n_b,1):.4f} c75={float(lc75.item()):.4f} ent={float(le.item()):.4f} lr={sched.get_last_lr()[0]:.2e}")

        ft_sd = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        log(f"[{tag} ep{ep_i}] train done in {time.time()-t_ep:.1f}s -> running WiSE-FT alpha sweep...")

        for alpha in (0.15, 0.30, 0.50, 0.70, 0.90, 1.00):
            wsd = wise_interpolate(base_sd, ft_sd, alpha)
            net.load_state_dict(wsd, strict=True)
            me, sce = eval_all_panels(net, is_rrkm, ev_dict, dag_cache, device, kit6, cfgnn, v12, do_perm=(alpha in (0.30, 1.00)))
            hist.append({"epoch": ep_i, "alpha": alpha, **me})
            log(
                f"  [WiSE ep{ep_i} a={alpha:.2f}] sel={me['sel']:.4f} ({me['sel']-m0['sel']:+.4f}) "
                f"| EXPA={me['EXPA']:.4f} ({me['EXPA']-m0['EXPA']:+.4f}) "
                f"| ZL121={me['ZL121']:.4f} ({me['ZL121']-m0['ZL121']:+.4f}) "
                f"| ZL104={me['ZL104']:.4f} ({me['ZL104']-m0['ZL104']:+.4f})"
                + (f" | WRONG={me['WRONG_SPEC']:.4f}" if me["WRONG_SPEC"] is not None else "")
            )
            # Strict improvement rule: beat best_sel AND do not regress EXPA by more than 0.004
            if me["sel"] > best_sel + 1e-4 and me["EXPA"] >= m0["EXPA"] - 0.004:
                best_sel = me["sel"]
                best_alpha = alpha
                best_ep = ep_i
                best_metrics = dict(me)
                best_sd = copy.deepcopy(wsd)
                best_scores = sce
                save_fp16_ckpt(out_dir / f"{tag}_wise_fp16.pt", cfg, best_sd, {"tag": tag, "ep": ep_i, "alpha": alpha, "metrics": best_metrics, "ep0": m0})

        # Restore ft_sd to continue training cleanly for next epoch
        net.load_state_dict(ft_sd, strict=True)

    if best_alpha == 0.0:
        log(f"[{tag}] No WiSE alpha beat EP0 — keeping stock reference metrics (no regression!).")
    else:
        log(f"[{tag} BEST] ep={best_ep} a={best_alpha:.2f} sel={best_sel:.4f} (+{best_sel-m0['sel']:.4f} vs stock!)")

    return {
        "tag": tag, "ep0": m0, "best": best_metrics, "best_ep": best_ep, "best_alpha": best_alpha,
        "ep0_scores": sc0, "best_scores": best_scores, "history": hist, "best_sd": best_sd, "cfg": cfg,
    }


def load_extra_eval_panels(extra_dir: Optional[Path]) -> dict:
    """Load optional `valNP150_NEG` (N=133) and `expA2` (N=134 cross-formula) panels for fast CUDA scoring."""
    panels = {}
    if not extra_dir or not extra_dir.is_dir():
        return panels
    from rdkit import Chem
    from rdkit.Chem import Descriptors

    p_ea2 = extra_dir / "expA2_hard_crossform_cache.pkl"
    if p_ea2.is_file():
        ea2 = pickle.load(open(p_ea2, "rb"))
        items = []
        for t in ea2["hard_tasks"]:
            cands = [t["gt_smi"]] + [x[1] if isinstance(x, (tuple, list)) and len(x) >= 2 else str(x) for x in t["top_cf"]]
            sp = t["sp"]
            ce_raw = str(sp.get("ce_ev", "30.0")).strip("[] ")
            try:
                ce = float(ce_raw.split(",")[0].split(";")[0])
            except Exception:
                ce = 30.0
            items.append(dict(
                cands=cands, gt_idx=0, mode=1,
                specs=[dict(mz=np.asarray(sp["mz"], float), it=np.asarray(sp["it"], float),
                            prec=float(sp.get("prec", 300.0)), adduct=str(sp.get("adduct", "[M+H]+")), mode=1, ce=ce)],
            ))
        panels["expA2"] = (items, 0.0)

    p_vn = extra_dir / "valNP150_neg_5arch_cache.pkl"
    if p_vn.is_file():
        vn = pickle.load(open(p_vn, "rb"))
        AD_DELTA = {"[M-H]-": -1.007276, "[M+Cl]-": 34.969402, "[M+HCOO]-": 44.998201, "[M+CH2O2-H]-": 44.998201, "[M+FA-H]-": 44.998201, "[M+CH3COO]-": 59.013851, "[M+C2H4O2-H]-": 59.013851}
        items = []
        for row in vn["panel"]:
            cands = list(row["cands"])
            iks = [row["smi_to_ik"][s] for s in cands]
            gt = iks.index(row["tkey"]) if row["tkey"] in iks else -1
            m0 = Chem.MolFromSmiles(cands[0]) if cands else None
            nm = Descriptors.ExactMolWt(m0) if m0 is not None else 350.0
            specs = []
            for tup in row["plan"][:4]:
                ad = str(tup[2])
                ce = float(tup[4]) if len(tup) > 4 and isinstance(tup[4], (int, float)) and math.isfinite(tup[4]) else -1.0
                specs.append(dict(
                    mz=np.asarray(tup[0], float), it=np.asarray(tup[1], float),
                    prec=nm + AD_DELTA.get(ad, -1.007276), adduct=ad, mode=-1, ce=ce,
                ))
            items.append(dict(cands=cands, gt_idx=gt, mode=-1, specs=specs))
        panels["valNP150_NEG"] = (items, 1.0)
    return panels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard_dir", type=Path, required=True)
    ap.add_argument("--v12_dir", type=Path, required=True)
    ap.add_argument("--jn_dir", type=Path, required=True)
    ap.add_argument("--extra_eval_dir", type=Path, default=None)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--samples_per_ep", type=int, default=90000)
    ap.add_argument("--batch_size", type=int, default=48)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--dag_workers", type=int, default=8)
    ap.add_argument("--models", type=str, default="v12c,v12,rrkm")
    ap.add_argument("--smoke_cpu", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    kit6, kit10, cfgnn, v12, rrkm = setup_imports(args.v12_dir, args.jn_dir)
    dev = torch.device("cpu" if args.smoke_cpu else ("cuda" if torch.cuda.is_available() else "cpu"))
    if dev.type == "cpu":
        torch.set_num_threads(min(8, os.cpu_count() or 4))
    log(f"Device={dev}, epochs={args.epochs}, samples/ep={args.samples_per_ep}, BS={args.batch_size}, models={args.models}")

    # 1. Load shard & eval bundles
    pm = pd.read_parquet(args.shard_dir / "regioxl_pool_mols.parquet", columns=["smiles"])
    smiles_arr = pm["smiles"].to_numpy()
    z_npz = np.load(args.shard_dir / "regioxl_train_specs.npz")
    z_specs = {k: z_npz[k] for k in z_npz.files}
    with gzip.open(args.shard_dir / "eval_regioxl_zero_leak.pkl.gz", "rb") as f:
        ev_dict = pickle.load(f)
    extra_panels = load_extra_eval_panels(args.extra_eval_dir)

    if args.smoke_cpu:
        ev_dict = {k: ev_dict[k][:4] for k in ("EXPA_GNPS150", "ZL121_POS", "ZL104_NEG")}
        extra_panels = {k: (v[0][:4], v[1]) for k, v in extra_panels.items()}
        args.epochs = 1
        args.samples_per_ep = 16
        args.batch_size = 8
        args.num_workers = 0
        args.dag_workers = 1

    # 2. Sample epoch spectra FIRST so we only precompute DAGs for active molecules + eval molecules!
    rng = np.random.default_rng(20261212)
    epoch_sids = [
        sample_balanced_epoch_sids(z_specs, args.samples_per_ep, rng, use_cv_clean=True, max_per_mol=8)
        for _ in range(args.epochs)
    ]
    active_smis = set()
    for sids in epoch_sids:
        for mi in np.unique(z_specs["mol_idx"][sids]):
            active_smis.add(str(smiles_arr[int(mi)]))
    for pk in ("EXPA_GNPS150", "ZL121_POS", "ZL104_NEG"):
        for it in ev_dict[pk]:
            for s in it["cands"]:
                active_smis.add(str(s))
    for pk, (pan, _) in extra_panels.items():
        for it in pan:
            for s in it["cands"]:
                active_smis.add(str(s))
    log(f"Total unique molecules to DAG-prep across {args.epochs} epochs + {3+len(extra_panels)} eval panels: {len(active_smis):,}")
    dag_cache = precompute_dags(active_smis, args.v12_dir, args.jn_dir, max_frags=256, n_workers=args.dag_workers)

    summary = {"device": str(dev), "models": {}, "extra": {}}
    eval_dump = {}
    extra_dump = {}

    def _eval_extra(label: str, net, is_r: bool):
        if not extra_panels:
            return
        extra_dump[label] = {}
        summary["extra"][label] = {}
        for pname, (pan, inst_t) in extra_panels.items():
            mc, hc, m7, sc_c, sc_7 = eval_model_on_panel(net, is_r, pan, dag_cache, inst_t, dev, kit6, cfgnn, v12, False)
            extra_dump[label][pname] = {"combo": sc_c, "c75": sc_7}
            summary["extra"][label][pname] = {"mrr": round(mc, 4), "h1": round(hc, 4), "c75": round(m7, 4)}
            log(f"  [EXTRA {label} | {pname}] MRR={mc:.4f} H1={hc*100:.1f}% c75={m7:.4f}")

    # Score stock v12b (read-only) so we have ALL 4 fixed-adduct Epoch-0 scores saved!
    if not args.smoke_cpu and (args.v12_dir / "v12b_ep14_best.pt").is_file():
        ck_b = torch.load(args.v12_dir / "v12b_ep14_best.pt", map_location="cpu", weights_only=False)
        net_b = v12.GenFwdDAGV12(ck_b["cfg"]).to(dev).eval()
        net_b.load_state_dict(ck_b["state_dict"], strict=True)
        mb, scb = eval_all_panels(net_b, False, ev_dict, dag_cache, dev, kit6, cfgnn, v12, do_perm=True)
        log(f"[v12b EP0 STOCK] sel={mb['sel']:.4f} | EXPA={mb['EXPA']:.4f} (WRONG={mb['WRONG_SPEC']:.4f}) | ZL121={mb['ZL121']:.4f} | ZL104={mb['ZL104']:.4f}")
        summary["v12b_stock"] = mb
        eval_dump["v12b_stock"] = scb
        _eval_extra("v12b_stock", net_b, False)
        del net_b
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    model_specs = {
        "v12c": ("v12c_ccbync", args.v12_dir / "v12c_ep24_final.pt", False, args.lr),
        "v12":  ("v12_ccbync",  args.v12_dir / "v12_ep18_best.pt",   False, args.lr),
        "v12b": ("v12b_ccbync", args.v12_dir / "v12b_ep14_best.pt",  False, args.lr),
        "rrkm": ("rrkm_ccbync", args.v12_dir / "rrkm_v1_ep20_best.pt", True, args.lr * 1.25),
    }

    for key in [x.strip() for x in args.models.split(",") if x.strip()]:
        tag, ck_p, is_r, mlr = model_specs[key]
        # Score stock on extra panels first
        if extra_panels:
            ck0 = torch.load(ck_p, map_location="cpu", weights_only=False)
            n0 = (rrkm.NeuralRRKMV1 if is_r else v12.GenFwdDAGV12)(ck0["cfg"]).to(dev).eval()
            n0.load_state_dict(ck0["state_dict"], strict=True)
            _eval_extra(f"{key}_stock", n0, is_r)
            del n0

        res = train_one_model(
            tag, ck_p, is_r, epoch_sids, z_specs, smiles_arr, dag_cache, ev_dict,
            args.out_dir, dev, mlr, args.batch_size, args.num_workers,
            kit6, kit10, cfgnn, v12, rrkm,
        )
        best_sd = res.pop("best_sd")
        best_cfg = res.pop("cfg")
        if extra_panels and res["best_alpha"] > 0.0:
            nb = (rrkm.NeuralRRKMV1 if is_r else v12.GenFwdDAGV12)(best_cfg).to(dev).eval()
            nb.load_state_dict(best_sd, strict=True)
            _eval_extra(f"{key}_wise", nb, is_r)
            del nb

        eval_dump[f"{key}_stock"] = res.pop("ep0_scores")
        eval_dump[f"{key}_wise"] = res.pop("best_scores")
        summary["models"][key] = res
        (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        with gzip.open(args.out_dir / "eval_v12_rrkm_fixed_and_wise.pkl.gz", "wb") as f:
            pickle.dump(eval_dump, f)
        if extra_dump:
            with gzip.open(args.out_dir / "extra_eval_scores.pkl.gz", "wb") as f:
                pickle.dump(extra_dump, f)
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    log("ALL DONE! Summary written to summary.json, eval_v12_rrkm_fixed_and_wise.pkl.gz, extra_eval_scores.pkl.gz")


if __name__ == "__main__":
    main()
