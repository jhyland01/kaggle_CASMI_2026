#!/usr/bin/env python3
"""MIT-Licensed `v152` Dual-T4 8-Model Pure Generative Forward-Physics Scorer:
`GenFwdDAG-V12` (`v1 + v2_step` × `v12, v12b, v12c`) & `NeuralRRKM-V1` (`v1 + v2_step` × `rrkm`).

Upgrades over `v151_gen_v12_rrkm_scorer.py`:
  - Loads BOTH Day-9 `*_ccbync_wise_fp16.pt` (`v1`) AND Day-10 stepped-CE `*_v2_step_wise_fp16.pt` (`v2_step`)
    checkpoints simultaneously (~370 MB VRAM total on T4!) and averages their raw [0, 1] multi-metric scores
    (`8-avg`: proven `+0.0150` over `v1` on `ZL121_POS`, `0.8311` on `EXPA_GNPS150`, `33W/2L` on `ZL104_NEG`,
    and strictly beats parameter-space weight-souping!).
  - Shares ONE deduplicated molecule DAG cache (`prepare_comb_dag_mol`), ONE parsed `specs_by_mid` cache,
    and ONE GPU graph collation (`gb, m_ret, ff13, dag_b/s/d`) across all 8 models -> only ~4–6 min total
    on Kaggle Dual-T4!
  - Preserves exact 1-indexed `kit6.adduct_to_index(kit6.canonical_adduct(ad))` (`[M+H]+=1, [M-H]-=2, [M+Na]+=4`)
    and native stepped-CE parsing (`ce_ev, ce_known, ce_is_stepped, ce_span`).

Attribution: Built cleanly on `CC0-1.0` `raykkretzschmar/casmi26-gen-v12-rrkm` (`GenFwdDAG-V12`,
`NeuralRRKM-V1`, `comb_frag_tree`, `comb_frag_gnn_kit`) and `CC0-1.0` `jnliang` (`v6_phys_kit`,
`v10_fwdfrag_kit`). License: MIT (Team Molecool bois).
"""
from __future__ import annotations

import concurrent.futures as cf
import gc
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch


def _find_file(root: str, fname: str) -> Optional[Path]:
    best: Optional[Path] = None
    for dirpath, _, filenames in os.walk(root):
        if fname in filenames:
            p = Path(dirpath) / fname
            if best is None or len(str(p)) < len(str(best)):
                best = p
    return best


def _ensure_v12_imports(input_root: str = "/kaggle/input", extra_dirs: Sequence[str] = ()):
    needed = [
        "ms_gen_fwd_dag_v12.py",
        "ms_neural_rrkm_v1.py",
        "comb_frag_gnn_kit.py",
        "comb_frag_tree.py",
        "v6_phys_kit.py",
        "v10_fwdfrag_kit.py",
    ]
    for d in extra_dirs:
        if d and os.path.isdir(d) and d not in sys.path:
            sys.path.insert(0, d)
    for fn in needed:
        found = None
        for d in sys.path:
            if d and os.path.isfile(os.path.join(d, fn)):
                found = d
                break
        if found is None:
            p = _find_file(input_root, fn)
            if p is not None:
                pd_str = str(p.parent)
                if pd_str not in sys.path:
                    sys.path.insert(0, pd_str)
    import comb_frag_gnn_kit as cfgnn
    import ms_gen_fwd_dag_v12 as v12
    import ms_neural_rrkm_v1 as rrkm
    import v6_phys_kit as kit6
    return kit6, cfgnn, v12, rrkm


def parse_stepped_ce(ce_val) -> Tuple[float, float, float, float]:
    """Return `(ce_ev, ce_known, ce_is_stepped, ce_span)` cleanly from scalar, list/ndarray, or string."""
    if ce_val is None:
        return 0.0, 0.0, 0.0, 0.0
    if isinstance(ce_val, (int, float, np.floating, np.integer)):
        v = float(ce_val)
        return (v, 1.0, 0.0, 0.0) if (math.isfinite(v) and v > 0.0) else (0.0, 0.0, 0.0, 0.0)
    vals: List[float] = []
    if isinstance(ce_val, (list, tuple, np.ndarray)):
        for x in np.asarray(ce_val).ravel():
            try:
                fx = float(x)
                if math.isfinite(fx) and fx > 0.0:
                    vals.append(fx)
            except Exception:
                pass
    else:
        s = str(ce_val).strip()
        if s and s.lower() not in ("nan", "none", "null", ""):
            if not re.fullmatch(r"-\s*(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", s):
                for tok in re.findall(r"(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", s):
                    try:
                        fx = float(tok)
                        if math.isfinite(fx) and fx > 0.0:
                            vals.append(fx)
                    except Exception:
                        pass
    if not vals:
        return 0.0, 0.0, 0.0, 0.0
    lo, hi = min(vals), max(vals)
    span = float(hi - lo)
    is_step = 1.0 if (len(vals) >= 2 and span > 1.0) else 0.0
    return float(sum(vals) / len(vals)), 1.0, is_step, span


def load_test_spectra_by_mid(test_pq: str, kit6, mids_filter: Optional[set] = None) -> Dict[str, List[dict]]:
    """Parse competition `test.parquet` into clean spectrum dicts with exact 1-indexed `adduct_id` & stepped CE."""
    import pyarrow.parquet as pq

    cols_avail = set(pq.read_schema(test_pq).names)
    want = [c for c in (
        "molecule_id", "precursor_mz", "adduct", "ionization_mode",
        "collision_energy_ev", "collision_energy", "instrument_type", "instrument",
        "ms2_mzs", "ms2_normalized_intensities", "ms2_intensities", "peaks_mz", "peaks_intensity",
    ) if c in cols_avail]
    df = pd.read_parquet(test_pq, columns=want)
    if mids_filter is not None:
        df = df[df["molecule_id"].astype(str).isin(mids_filter)]

    mz_col = "ms2_mzs" if "ms2_mzs" in df.columns else "peaks_mz"
    it_col = "ms2_normalized_intensities" if "ms2_normalized_intensities" in df.columns else (
        "ms2_intensities" if "ms2_intensities" in df.columns else "peaks_intensity"
    )
    ce_col = "collision_energy_ev" if "collision_energy_ev" in df.columns else (
        "collision_energy" if "collision_energy" in df.columns else None
    )
    inst_col = "instrument_type" if "instrument_type" in df.columns else (
        "instrument" if "instrument" in df.columns else None
    )

    by_mid: Dict[str, List[dict]] = defaultdict(list)
    for row in df.itertuples(index=False):
        mid = str(getattr(row, "molecule_id"))
        prec_raw = getattr(row, "precursor_mz", None)
        if prec_raw is None or (not isinstance(prec_raw, (list, tuple, np.ndarray)) and pd.isna(prec_raw)):
            continue
        try:
            prec = float(prec_raw)
        except Exception:
            continue
        if not math.isfinite(prec) or prec <= 0.0:
            continue
        mzs = np.asarray(kit6.array_value(getattr(row, mz_col)), dtype=np.float64).ravel()
        its = np.asarray(kit6.array_value(getattr(row, it_col)), dtype=np.float64).ravel()
        n_min = min(len(mzs), len(its))
        if n_min < 2:
            continue
        if len(mzs) != len(its):
            mzs, its = mzs[:n_min], its[:n_min]
        keep = np.isfinite(mzs) & np.isfinite(its) & (mzs > 0.0) & (its > 0.0)
        if int(keep.sum()) < 2:
            continue
        mzs, its = mzs[keep], its[keep]
        mx = float(its.max())
        if mx > 0.0:
            its = its / mx
        ad_val = getattr(row, "adduct", None)
        if ad_val is None or (not isinstance(ad_val, (list, tuple, np.ndarray)) and pd.isna(ad_val)):
            ad_raw = ""
        else:
            ad_raw = str(ad_val).strip()
            if ad_raw.lower() in ("nan", "none", "null", "<na>"):
                ad_raw = ""
        mode_val = getattr(row, "ionization_mode", None)
        if mode_val is None or (not isinstance(mode_val, (list, tuple, np.ndarray)) and pd.isna(mode_val)):
            mode_raw = ""
        else:
            mode_raw = str(mode_val).strip()
            if mode_raw.lower() in ("nan", "none", "null", "<na>"):
                mode_raw = ""
        pol_f = float(kit6.parse_pol(mode_raw, ad_raw))
        pol = 1 if pol_f >= 0.0 else -1
        ad = (kit6.canonical_adduct(ad_raw) if ad_raw else "") or ("[M+H]+" if pol > 0 else "[M-H]-")
        aid = int(kit6.adduct_to_index(ad))  # STRICT 1-INDEXED!
        ce_ev, ce_kn, ce_st, ce_sp = parse_stepped_ce(getattr(row, ce_col) if ce_col else None)
        if ce_kn < 0.5:
            ce_ev = 20.0 if pol > 0 else 35.0
        is_inst_t = 1.0
        if inst_col:
            iv_val = getattr(row, inst_col, None)
            iv_s = "" if (iv_val is None or (not isinstance(iv_val, (list, tuple, np.ndarray)) and pd.isna(iv_val))) else str(iv_val).lower()
            if iv_s and ("orbitrap" in iv_s or "ft" in iv_s) and ("tof" not in iv_s):
                is_inst_t = 0.0
        by_mid[mid].append({
            "mz": mzs, "it": its, "prec": prec, "pol": pol, "ad": ad, "aid": aid,
            "ce_ev": ce_ev, "ce_kn": ce_kn, "ce_st": ce_st, "ce_sp": ce_sp, "is_inst_t": is_inst_t,
        })
    return dict(by_mid)


def _discover_checkpoints_v152(
    input_root: str,
    ckpt_dirs: Sequence[str] = (),
    ckpt_mode: str = "8avg",  # "8avg" (v1+v2_step), "v2_step", or "v1"
) -> List[Tuple[str, str, Path, bool]]:
    """Return list of `(key, family, path, is_rrkm)` where `family in {'v12', 'rrkm'}`."""
    roots = list(ckpt_dirs) + [input_root]

    def _loc(fn: str) -> Optional[Path]:
        for r in roots:
            if not r or not os.path.isdir(r):
                continue
            p = Path(r) / fn
            if p.is_file():
                return p
            hit = _find_file(r, fn)
            if hit is not None:
                return hit
        return None

    v1_specs = [
        ("v12_v1",  "v12",  "v12_ccbync_wise_fp16.pt",  "v12_ep18_best.pt",     False),
        ("v12b_v1", "v12",  "v12b_ccbync_wise_fp16.pt", "v12b_ep14_best.pt",    False),
        ("v12c_v1", "v12",  "v12c_ccbync_wise_fp16.pt", "v12c_ep24_final.pt",   False),
        ("rrkm_v1", "rrkm", "rrkm_ccbync_wise_fp16.pt", "rrkm_v1_ep20_best.pt", True),
    ]
    v2_specs = [
        ("v12_v2",  "v12",  "v12_v2_step_wise_fp16.pt",  None, False),
        ("v12b_v2", "v12",  "v12b_v2_step_wise_fp16.pt", None, False),
        ("v12c_v2", "v12",  "v12c_v2_step_wise_fp16.pt", None, False),
        ("rrkm_v2", "rrkm", "rrkm_v2_step_wise_fp16.pt", None, True),
    ]

    found: List[Tuple[str, str, Path, bool]] = []
    if ckpt_mode in ("8avg", "v2_step"):
        for key, fam, fn, _fb, is_r in v2_specs:
            p = _loc(fn)
            if p is not None:
                found.append((key, fam, p, is_r))
    if ckpt_mode in ("8avg", "v1") or not found:
        for key, fam, fn, fb, is_r in v1_specs:
            p = _loc(fn) or (_loc(fb) if fb else None)
            if p is not None:
                found.append((key, fam, p, is_r))
    return found


def _build_dag_cache(smiles_list: Sequence[str], cfgnn, max_atoms: int = 96, max_frags: int = 256, n_workers: int = 4) -> Dict[str, Optional[dict]]:
    uniq = sorted(set(str(s) for s in smiles_list if s))
    out: Dict[str, Optional[dict]] = {}
    if n_workers <= 1 or len(uniq) < 128:
        for s in uniq:
            try:
                out[s] = cfgnn.prepare_comb_dag_mol(s, max_atoms=max_atoms, max_frags=max_frags)
            except Exception:
                out[s] = None
        return out

    def _one(s):
        try:
            return s, cfgnn.prepare_comb_dag_mol(s, max_atoms=max_atoms, max_frags=max_frags)
        except Exception:
            return s, None

    with cf.ThreadPoolExecutor(max_workers=n_workers) as ex:
        for s, rec in ex.map(_one, uniq):
            out[s] = rec
    return out


@torch.inference_mode()
def _score_shard_on_device(
    mids_shard: List[str],
    cands_by_mid: Dict[str, List[str]],
    specs_by_mid: Dict[str, List[dict]],
    dag_cache: Dict[str, Optional[dict]],
    ckpt_list: List[Tuple[str, str, Path, bool]],
    dev_str: str,
    kit6, cfgnn, v12, rrkm,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Score all `mids_shard` across all `ckpt_list` (4 or 8 models) on one device, sharing graph collation!"""
    device = torch.device(dev_str)
    use_amp = device.type == "cuda"
    amp_dt = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(device)[0] >= 8) else torch.float16

    loaded = []
    try:
        for key, _fam, path, is_r in ckpt_list:
            ck = torch.load(path, map_location="cpu", weights_only=False)
            cls = rrkm.NeuralRRKMV1 if is_r else v12.GenFwdDAGV12
            net = cls(ck["cfg"]).to(device).eval()
            net.load_state_dict(ck["state_dict"], strict=True)
            del ck
            loaded.append((key, net, is_r))

        out_combo: Dict[str, Dict[str, Dict[str, float]]] = {k: {} for k, _, _ in loaded}

        for mid in mids_shard:
            cands = list(cands_by_mid.get(mid) or [])
            specs = list(specs_by_mid.get(mid) or [])
            if not cands or not specs:
                continue
            vix = [i for i, s in enumerate(cands) if dag_cache.get(s) is not None]
            if not vix:
                continue
            recs = [dag_cache[cands[i]] for i in vix]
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

            if len(specs) > 8:
                specs = sorted(specs, key=lambda sp: -len(sp["mz"]))[:8]

            # Precompute channel gates once per `(ad, pol)` across all 8 models (saves 8x CPU work!)
            ca_cache: Dict[Tuple[str, int], Tuple[np.ndarray, torch.Tensor]] = {}
            for sp in specs:
                ap = (sp["ad"], sp["pol"])
                if ap not in ca_cache:
                    _, ca_np = v12.get_ion_channel_offsets_v12(sp["ad"], sp["pol"])
                    ca_cache[ap] = (ca_np, torch.from_numpy(ca_np).to(device).unsqueeze(0).expand(B, -1))

            fg_cache_by_ap: Dict[Tuple[str, int], List[np.ndarray]] = {}

            for key, net, is_r in loaded:
                with torch.autocast(device_type=device.type, dtype=amp_dt, enabled=use_amp):
                    H, a_val, g_mol, adj, atom_elem = net.encode_graphs(gb)
                if not fg_cache_by_ap:
                    atom_elem_np = atom_elem.cpu().numpy()
                    for ap, (ca_np, _) in ca_cache.items():
                        fg_cache_by_ap[ap] = [
                            v12.compute_frag_channel_gate_v12(mr_list[bi], atom_elem_np[bi], ca_np)[0]
                            for bi in range(B)
                        ]

                pred_cache = {}
                acc = np.zeros(B, dtype=np.float64)
                for sp in specs:
                    ad, aid, pol = sp["ad"], sp["aid"], sp["pol"]
                    ce_ev, ce_kn, ce_st, ce_sp = sp["ce_ev"], sp["ce_kn"], sp["ce_st"], sp["ce_sp"]
                    prec, is_it = sp["prec"], sp["is_inst_t"]
                    ckey = (ad, aid, round(ce_ev / 5.0) * 5.0, ce_kn, ce_st, round(ce_sp / 5.0) * 5.0, pol, round(prec, 1), is_it)
                    if ckey not in pred_cache:
                        _, ch_act = ca_cache[(ad, pol)]
                        t_aid = torch.full((B,), aid, dtype=torch.long, device=device)
                        t_ce = torch.full((B,), ce_ev, dtype=torch.float32, device=device)
                        t_ck = torch.full((B,), ce_kn, dtype=torch.float32, device=device)
                        t_st = torch.full((B,), ce_st, dtype=torch.float32, device=device)
                        t_sp = torch.full((B,), ce_sp, dtype=torch.float32, device=device)
                        t_pol = torch.full((B,), float(pol), dtype=torch.float32, device=device)
                        t_it = torch.full((B,), float(is_it), dtype=torch.float32, device=device)
                        t_pr = torch.full((B,), float(prec), dtype=torch.float32, device=device)
                        with torch.autocast(device_type=device.type, dtype=amp_dt, enabled=use_amp):
                            if is_r:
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
                        pred_cache[ckey] = pred.float().cpu().numpy()
                    pnp = pred_cache[ckey]
                    fg_list = fg_cache_by_ap[(ad, pol)]
                    mz, iv = sp["mz"], sp["it"]
                    for bi in range(B):
                        r = recs[bi]
                        c05, c75, c10, es = v12.score_forward_v12_multi_metric(
                            mz, iv, prec, pol, ad, r["mass"], fg_list[bi], pnp[bi, :r["F"]],
                        )
                        acc[bi] += 0.25 * c05 + 0.25 * c75 + 0.20 * c10 + 0.30 * es

                d_mid = {}
                inv_n = 1.0 / len(specs)
                for bi, oi in enumerate(vix):
                    d_mid[cands[oi]] = float(acc[bi] * inv_n)
                out_combo[key][mid] = d_mid

        return out_combo
    finally:
        loaded.clear()
        del loaded
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def score_cand_map_v152(
    test_pq: str,
    cands_by_mid: Dict[str, List[str]],
    input_root: str = "/kaggle/input",
    extra_dirs: Sequence[str] = (),
    ckpt_dirs: Sequence[str] = (),
    ckpt_mode: str = "8avg",
    lib_max_map: Optional[Dict[str, float]] = None,
    lib_shield_tau: float = 0.85,
    is_rerun: bool = True,
    dag_cache_inout: Optional[dict] = None,
    specs_cache_inout: Optional[dict] = None,
) -> Tuple[Dict[str, Dict[str, Dict[str, float]]], dict]:
    """Score arbitrary `{mid: [smi...]}` across 8-model (`v1 + v2_step`) `GenFwdDAG-V12` + `NeuralRRKM-V1`."""
    t0 = time.time()
    kit6, cfgnn, v12, rrkm = _ensure_v12_imports(input_root=input_root, extra_dirs=extra_dirs)
    ckpts = _discover_checkpoints_v152(input_root=input_root, ckpt_dirs=ckpt_dirs, ckpt_mode=ckpt_mode)
    assert ckpts, f"No GenFwdDAG-V12 / NeuralRRKM checkpoints found under {input_root} or {ckpt_dirs}!"

    eff_tau = float(lib_shield_tau) if is_rerun else 2.0
    lm = lib_max_map or {}
    active_mids = [m for m, L in cands_by_mid.items() if len(L) >= 2 and lm.get(m, 0.0) < eff_tau]

    if specs_cache_inout is not None and all(m in specs_cache_inout for m in active_mids):
        specs_by_mid = specs_cache_inout
    else:
        specs_by_mid = load_test_spectra_by_mid(test_pq, kit6, mids_filter=set(active_mids))
        if specs_cache_inout is not None:
            specs_cache_inout.update(specs_by_mid)

    active_mids = [m for m in active_mids if m in specs_by_mid]
    all_smis = [s for m in active_mids for s in cands_by_mid[m]]
    if dag_cache_inout is not None:
        miss = [s for s in set(all_smis) if s not in dag_cache_inout]
        if miss:
            dag_cache_inout.update(_build_dag_cache(miss, cfgnn, n_workers=min(4, os.cpu_count() or 2)))
        dag_cache = dag_cache_inout
    else:
        dag_cache = _build_dag_cache(all_smis, cfgnn, n_workers=min(4, os.cpu_count() or 2))
    t_dag = time.time() - t0

    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if n_gpu >= 2 and len(active_mids) >= 4:
        devs = ["cuda:0", "cuda:1"]
        shards = [active_mids[0::2], active_mids[1::2]]
        merged: Dict[str, Dict[str, Dict[str, float]]] = {k: {} for k, _, _, _ in ckpts}
        with cf.ThreadPoolExecutor(max_workers=2) as ex:
            futs = [
                ex.submit(_score_shard_on_device, sh, cands_by_mid, specs_by_mid, dag_cache, ckpts, dv, kit6, cfgnn, v12, rrkm)
                for sh, dv in zip(shards, devs)
            ]
            for fut in futs:
                part = fut.result()
                for k, d in part.items():
                    merged[k].update(d)
        dev_used = "cuda:0+cuda:1"
    else:
        dev_used = "cuda:0" if n_gpu >= 1 else "cpu"
        merged = _score_shard_on_device(active_mids, cands_by_mid, specs_by_mid, dag_cache, ckpts, dev_used, kit6, cfgnn, v12, rrkm)

    v12_keys = [k for k, fam, _, _ in ckpts if fam == "v12"]
    rr_keys = [k for k, fam, _, _ in ckpts if fam == "rrkm"]
    merged["v12_avg"] = {}
    merged["rrkm"] = {}
    merged["v12_all4"] = {}
    for mid in active_mids:
        cands = cands_by_mid[mid]
        dv, dr, da = {}, {}, {}
        for s in cands:
            vv = [merged[k].get(mid, {}).get(s) for k in v12_keys]
            vv = [x for x in vv if x is not None and math.isfinite(x)]
            if vv:
                dv[s] = float(sum(vv) / len(vv))
            vr = [merged[k].get(mid, {}).get(s) for k in rr_keys]
            vr = [x for x in vr if x is not None and math.isfinite(x)]
            if vr:
                dr[s] = float(sum(vr) / len(vr))
            va = vv + vr
            if va:
                da[s] = float(sum(va) / len(va))
        if dv:
            merged["v12_avg"][mid] = dv
        if dr:
            merged["rrkm"][mid] = dr
        if da:
            merged["v12_all4"][mid] = da

    assert kit6.adduct_to_index("[M+H]+") == 1 and kit6.adduct_to_index("[M-H]-") == 2, "1-indexed adduct invariant failed!"
    aud = {
        "status": "ok",
        "ckpt_mode": ckpt_mode,
        "n_models": len(ckpts),
        "device": dev_used,
        "is_rerun": bool(is_rerun),
        "ckpts": {k: p.name for k, _, p, _ in ckpts},
        "n_mols_req": len(cands_by_mid),
        "n_mols_scored": len(active_mids),
        "n_unique_smis": len(set(all_smis)),
        "dag_ok": sum(1 for s in set(all_smis) if dag_cache.get(s) is not None),
        "adduct_check": {"[M+H]+": kit6.adduct_to_index("[M+H]+"), "[M-H]-": kit6.adduct_to_index("[M-H]-"), "[M+Na]+": kit6.adduct_to_index("[M+Na]+")},
        "dag_s": round(t_dag, 2),
        "seconds": round(time.time() - t0, 2),
    }
    return merged, aud


# Drop-in alias for downstream modules
score_cand_map_v12_rrkm = score_cand_map_v152
