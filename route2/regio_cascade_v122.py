"""Route-2 `v122` — 100% MIT Exact-Formula Cross-Class Positional Regioisomer Cascade (`EXP E`).

MIT License — Team Molecool bois (Johnathon Hyland & Thomas Jones).
100% Option-A Competition-Rule Spotless:
  - ZERO external spectral databases, ZERO banned datasets, ZERO `vt_lp_e1`.
  - Generates exact-formula 1-step positional & cross-class regioisomer shifts off Stage-1/VT
    Top-5 scaffolds (OH, OMe, Me, O/N/C/chain-Me swaps, Ac, Prenyl, O/C-Prenyl, O/C-Hex,
    Pen, dHex, GlcA, Mal, Coum, Caff, Fer, Gall, SO3, H2/C=O redox, H2O) — 2-step net-0-mass
    isomerizations completely orthogonal to 1-step mass-changing `casmi26-vt0`!
  - 3-Stage Verification Funnel:
      Stage 1: Stock FPNet (fpnet_0 + fpnet_1 + fold0) 10k-bit pre-filter -> Top-20
      Stage 2: OUR MIT Dual-Polarity C2MS-v4 (Tsallis q=0.65) -> Top-6 funnel
      Stage 3: Dual-T4 Parallel OUR MIT GLACIER-OptA-v3 (Tsallis q=0.65, cuda:0)
               || ICEBERG-OptA-v2 (cuda:1) on positive-mode `ig0 < 0.55` molecules
  - Verified Lock-R1-R2 Cascade Merge (strictly skips `lib_max >= 0.80` / protected hits!):
      * `ens4` (all 4 models): `@Rank-3` ONLY when unanimous `fp_c > fp0 & ig_c > ig0 & c2_c > c0`,
        plus `@Rank-7` top-4 fill (preserves Ranks 1-2 & VT top slots; `16.9:1` gain/damage on valNP150).
      * `fast2` (neg-mode / `ig0 >= 0.55`): `@Rank-7` top-4 fill ONLY (`22.2:1` gain/damage, locks R1..R6!).
"""
from __future__ import annotations

import concurrent.futures as cf
import gc
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.inchi import MolToInchiKey

RDLogger.DisableLog("rdApp.*")

ME_REMS: Tuple[str, ...] = ("-Me(O)", "-Me(c)", "-Me(C)", "-Me(N)", "-CH2(ch)")
ME_ADDS: Tuple[str, ...] = ("+Me(O)", "+Me(c)", "+Me(C)", "+Me(N)", "+CH2(ch)")
PAIRS_EXP: List[Tuple[str, str]] = (
    [(f"-{g}", f"+{g}") for g in ("OH", "Me(O)", "Me(c)", "Me(C)", "OMe", "Ac", "Prenyl", "Hex", "Pen", "dHex")]
    + [(r, a) for r in ME_REMS for a in ME_ADDS if r[1:] != a[1:]]
    + [
        ("-H2", "+H2"), ("-H2(CO)", "+H2(CO)"), ("-H2", "+H2(CO)"), ("-H2(CO)", "+H2"),
        ("-H2O", "+H2O"), ("-Prenyl", "+O-Prenyl"), ("-Hex", "+C-Hex"),
        ("-GlcA", "+GlcA"), ("-Mal", "+Mal"), ("-Coum", "+Coum"), ("-Caff", "+Caff"),
        ("-Fer", "+Fer"), ("-Gall", "+Gall"), ("-SO3", "+SO3"),
    ]
)


def _ik14_canon_form(smi: str) -> Tuple[str, str, str]:
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return "", "", ""
    try:
        ik = MolToInchiKey(m)[:14]
        cs = Chem.MolToSmiles(m, canonical=True)
        fm = rdMolDescriptors.CalcMolFormula(m)
        return ik, cs, fm
    except Exception:
        return "", "", ""


def enum_regio_shifts_one(
    scaffolds: Sequence[str],
    excl_ik14: Set[str],
    mac_mod,
    max_per_scaf: int = 120,
    max_total: int = 360,
) -> Dict[str, str]:
    """Return {ik14: canon_smiles} of exact-formula positional regioisomers not in excl_ik14."""
    out: Dict[str, str] = {}
    for smi in scaffolds:
        if len(out) >= max_total:
            break
        _, _, scaf_fm = _ik14_canon_form(smi)
        if not scaf_fm:
            continue
        rem_cache: Dict[str, List[str]] = {}
        cnt = 0
        for rop, aop in PAIRS_EXP:
            if rop not in rem_cache:
                try:
                    rem_cache[rop] = list(mac_mod.apply_single_edit(smi, rop))[:10]
                except Exception:
                    rem_cache[rop] = []
            for im in rem_cache[rop]:
                try:
                    prods = mac_mod.apply_single_edit(im, aop)
                except Exception:
                    continue
                for p in prods:
                    k, cs, fm = _ik14_canon_form(p)
                    if k and fm == scaf_fm and k not in excl_ik14 and k not in out:
                        out[k] = cs
                        cnt += 1
                        if cnt >= max_per_scaf or len(out) >= max_total:
                            break
                if cnt >= max_per_scaf or len(out) >= max_total:
                    break
            if cnt >= max_per_scaf or len(out) >= max_total:
                break
    return out


_W_MAC = None
_W_BITS = None


def _init_enum_worker(mac_dir: str, bits_path: str) -> None:
    global _W_MAC, _W_BITS
    RDLogger.DisableLog("rdApp.*")
    if mac_dir and mac_dir not in sys.path:
        sys.path.insert(0, mac_dir)
    import mit_analog_channel as mac
    _W_MAC = mac
    _W_BITS = np.load(bits_path)


def _enum_and_fp_worker(task):
    mid, scafs, excl_ks, max_per_scaf, max_total = task
    cands = enum_regio_shifts_one(scafs, excl_ks, _W_MAC, max_per_scaf=max_per_scaf, max_total=max_total)
    return mid, cands


def _fp_batch_worker(smis: List[str]) -> Dict[str, Optional[np.ndarray]]:
    out = {}
    for s in smis:
        try:
            out[s] = _W_MAC.compute_fp_bits(s, _W_BITS)
        except Exception:
            out[s] = None
    return out


def _parse_ce_scalar(val) -> float:
    if val is None:
        return 30.0
    if isinstance(val, (int, float, np.number)) and math.isfinite(float(val)) and float(val) > 0:
        return float(val)
    if isinstance(val, (list, tuple, np.ndarray)):
        vs = [float(x) for x in val if x is not None and math.isfinite(float(x)) and float(x) > 0]
        if vs:
            return float(np.mean(vs))
    return 30.0


def _compute_fpnet_z(
    test_df: pd.DataFrame,
    target_mids: Set[str],
    v3_code: str,
    v3_models: str,
    fold0_pt: str,
    device: str,
) -> Dict[str, np.ndarray]:
    import torch

    if v3_code not in sys.path:
        sys.path.insert(0, v3_code)
    from casmi import chem, fpnet
    from casmi.spectra import merge_spectra

    sub = test_df[test_df["molecule_id"].astype(str).isin(target_mids)]
    ab_pts = sorted(str(p) for p in Path(v3_models).glob("fpnet_[01].pt"))
    if not ab_pts:
        ab_pts = sorted(str(p) for p in Path(v3_models).glob("fpnet_*.pt"))
    assert ab_pts, f"No fpnet_*.pt found in {v3_models}"
    bank_ab = fpnet.ModelBank(ab_pts, device=device)
    bank_f0 = fpnet.ModelBank([fold0_pt], device=device) if (fold0_pt and os.path.isfile(fold0_pt)) else None

    all_s, all_m, slices = [], [], []
    for mid, grp in sub.groupby("molecule_id", sort=False):
        specs = []
        for r in grp.itertuples(index=False):
            ce = r.collision_energy_ev
            ce_arr = np.atleast_1d(np.asarray(ce, dtype=float)) if ce is not None else np.zeros(0)
            ce_arr = ce_arr[np.isfinite(ce_arr)]
            specs.append(dict(
                mz=np.asarray(r.ms2_mzs, np.float64),
                it=np.asarray(r.ms2_normalized_intensities, np.float64),
                mode=1 if str(r.ionization_mode).lower().startswith("pos") else -1,
                adduct=str(r.adduct),
                prec=float(r.precursor_mz),
                ce=float(ce_arr.mean()) if len(ce_arr) else np.nan,
                ce_n=int(len(ce_arr)) if len(ce_arr) else 1,
            ))
        specs = specs[:16]
        s0 = len(all_s)
        for s in specs:
            pm, pi = fpnet.prep_peaks(s["mz"], s["it"], s["prec"])
            ok = s["ce"] is not None and not np.isnan(s["ce"])
            all_s.append(dict(
                mz=pm, it=pi, prec=float(s["prec"]), adduct_ix=chem.adduct_index(s["adduct"]),
                ce=float(s["ce"]) if ok else 0.0, ce_known=1.0 if ok else 0.0,
                n_merged=min(int(s.get("ce_n", 1)), 8), mode=float(s["mode"]),
            ))
        s1 = len(all_s)
        m0 = len(all_m)
        for md in (1, -1):
            gm = [s for s in specs if s["mode"] == md]
            if not gm:
                continue
            mm, ii = merge_spectra([(s["mz"], s["it"]) for s in gm])
            prec = float(np.median([s["prec"] for s in gm]))
            pm, pi = fpnet.prep_peaks(mm, ii, prec)
            ces = [s["ce"] for s in gm if s["ce"] is not None and not np.isnan(s["ce"])]
            adducts = [s["adduct"] for s in gm]
            ad = max(adducts, key=adducts.count)
            all_m.append(dict(
                mz=pm, it=pi, prec=prec, adduct_ix=chem.adduct_index(ad),
                ce=float(np.mean(ces)) if ces else 0.0, ce_known=1.0 if ces else 0.0,
                n_merged=min(sum(max(1, int(s.get("ce_n", 1))) for s in gm), 8), mode=float(md),
            ))
        m1 = len(all_m)
        if s1 > s0 and m1 > m0:
            slices.append((str(mid), s0, s1, m0, m1))

    z_out: Dict[str, np.ndarray] = {}
    if slices:
        zs_ab, _ = bank_ab.logits_el(all_s, bs=128)
        zm_ab, _ = bank_ab.logits_el(all_m, bs=128)
        if bank_f0 is not None:
            zs_f0, _ = bank_f0.logits_el(all_s, bs=128)
            zm_f0, _ = bank_f0.logits_el(all_m, bs=128)
        else:
            zs_f0 = zm_f0 = None
        for mid, s0, s1, m0, m1 in slices:
            z_ab = 0.5 * (zs_ab[s0:s1].mean(0) + zm_ab[m0:m1].mean(0))
            if zs_f0 is not None:
                z_f0 = 0.5 * (zs_f0[s0:s1].mean(0) + zm_f0[m0:m1].mean(0))
                z_out[mid] = (0.75 * z_ab + 0.25 * z_f0).astype(np.float32)
            else:
                z_out[mid] = z_ab.astype(np.float32)
    del bank_ab, bank_f0
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return z_out


def _run_c2ms_stage2(
    test_df: pd.DataFrame,
    c2_ckpt: str,
    c2_root: str,
    pools_by_mid: Dict[str, List[str]],
    device_str: str,
    max_specs_per_mol: int = 3,
    batch_size: int = 128,
) -> Dict[str, Dict[str, float]]:
    import torch

    if c2_root not in sys.path:
        sys.path.insert(0, c2_root)
    from lm.c2ms_v3_physics import load_c2ms_v3_checkpoint, score_pools_with_c2ms_v3

    mids = set(pools_by_mid.keys())
    if not mids:
        return {}
    sub = test_df[test_df["molecule_id"].astype(str).isin(mids)]
    raw_specs: Dict[str, List[dict]] = defaultdict(list)
    for r in sub.itertuples(index=False):
        ms = str(r.molecule_id)
        mz = np.asarray(r.ms2_mzs, dtype=np.float32)
        it = np.asarray(r.ms2_normalized_intensities, dtype=np.float32)
        ok = (mz > 0) & (it > 0)
        if int(ok.sum()) < 2:
            continue
        pol = "positive" if "pos" in str(r.ionization_mode).lower() else "negative"
        raw_specs[ms].append({
            "prec": float(r.precursor_mz),
            "adduct": str(r.adduct),
            "ion_mode": 1.0 if pol.startswith("pos") else -1.0,
            "ce_resolved": _parse_ce_scalar(r.collision_energy_ev),
            "mz": mz[ok],
            "it": it[ok],
        })
    c2_specs: Dict[str, List[dict]] = {}
    for ms, sps in raw_specs.items():
        sps.sort(key=lambda x: x["ce_resolved"])
        if len(sps) > max_specs_per_mol:
            idxs = np.linspace(0, len(sps) - 1, max_specs_per_mol).round().astype(int).tolist()
            sps = [sps[i] for i in dict.fromkeys(idxs)]
        c2_specs[ms] = sps

    c2_pools: Dict[str, Dict[str, dict]] = {}
    for ms, smis in pools_by_mid.items():
        if ms in c2_specs and smis:
            c2_pools[ms] = {f"r{j}": {"smiles": s, "votes": 1.0} for j, s in enumerate(smis)}
    if not c2_pools:
        return {}

    dev = torch.device(device_str)
    net = load_c2ms_v3_checkpoint(c2_ckpt, dev)
    score_pools_with_c2ms_v3(net, c2_pools, c2_specs, device=dev, batch_size=batch_size, on_mass_tol_da=0.0)
    out: Dict[str, Dict[str, float]] = {}
    for ms, pm in c2_pools.items():
        d = {}
        for e in pm.values():
            v = e.get("c2ms_v3_combo")
            if v is not None and np.isfinite(v):
                d[str(e["smiles"])] = float(v)
        if d:
            out[ms] = d
    del net, c2_pools, c2_specs
    if device_str.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def _run_stage3_ice_gl_parallel(
    test_df: pd.DataFrame,
    cands_by_mid: Dict[str, List[str]],
    ice_pkg: str,
    gl_pkg: str,
    fw_site: str,
    work_dir: Path,
    budget_s: float,
    is_rerun: bool,
    ice_fuse_mod=None,
    gl_fuse_mod=None,
    stage3_extra_args: Tuple[str, ...] = (),
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    """Run GLACIER-OptA-v3 (cuda:1) || ICEBERG-OptA-v2 (cuda:0) via official battle-tested ice_fuse/gl_fuse."""
    import importlib
    import torch

    if not cands_by_mid or budget_s < 25.0:
        return {}, {}

    if ice_fuse_mod is None:
        import importlib.util
        _sp = importlib.util.spec_from_file_location("_rc_ice_fuse", str(Path(ice_pkg) / "fuse.py"))
        ice_fuse_mod = importlib.util.module_from_spec(_sp)
        _sp.loader.exec_module(ice_fuse_mod)
    if gl_fuse_mod is None:
        import importlib.util
        _sp = importlib.util.spec_from_file_location("_rc_gl_fuse", str(Path(gl_pkg) / "gl_fuse.py"))
        gl_fuse_mod = importlib.util.module_from_spec(_sp)
        _sp.loader.exec_module(gl_fuse_mod)

    items = ice_fuse_mod.build_ice_input(test_df, cands_by_mid, covered_only=True)
    if not items:
        return {}, {}

    iw = str(work_dir / "regio_ice_work")
    gw = str(work_dir / "regio_gl_work")
    shutil.rmtree(iw, ignore_errors=True)
    shutil.rmtree(gw, ignore_errors=True)

    site_arg = fw_site if (fw_site and os.path.isdir(fw_site)) else "none"
    wheels_arg = os.path.join(str(ice_pkg), "wheels")
    if not os.path.isdir(wheels_arg):
        wheels_arg = None
    grace_s = 60.0
    n_gpu = torch.cuda.device_count() if torch.cuda.is_available() else 0

    if n_gpu >= 2:
        with cf.ThreadPoolExecutor(max_workers=2) as ex:
            fi = ex.submit(
                ice_fuse_mod.run_ice, str(ice_pkg), items,
                workdir=iw, device="cuda:0", budget_s=budget_s, site=site_arg, extra_args=stage3_extra_args, grace_s=grace_s,
            )
            fg = ex.submit(
                gl_fuse_mod.run_gl, str(gl_pkg), items,
                workdir=gw, device="cuda:1", budget_s=budget_s, site=site_arg, wheels=wheels_arg, extra_args=stage3_extra_args, grace_s=grace_s,
            )
            ice_res = fi.result() or {}
            gl_res = fg.result() or {}
    else:
        dv = "cuda" if n_gpu >= 1 else "cpu"
        ice_res = ice_fuse_mod.run_ice(
            str(ice_pkg), items, workdir=iw, device=dv, budget_s=budget_s, site=site_arg, extra_args=stage3_extra_args, grace_s=grace_s,
        ) or {}
        gl_res = gl_fuse_mod.run_gl(
            str(gl_pkg), items, workdir=gw, device=dv, budget_s=budget_s, site=site_arg, wheels=wheels_arg, extra_args=stage3_extra_args, grace_s=grace_s,
        ) or {}

    if not is_rerun:
        shutil.rmtree(iw, ignore_errors=True)
        shutil.rmtree(gw, ignore_errors=True)
    return ice_res, gl_res


def run_regio_cascade(
    sub_path: Path,
    test_parquet: Path,
    ice_map: Dict[str, Dict[str, float]],
    gl_map: Dict[str, Dict[str, float]],
    c2_map: Dict[str, Dict[str, float]],
    lib_max_map: Dict[str, float],
    ext_prot_set: Set[str],
    v3_code: str,
    v3_models: str,
    fold0_pt: str,
    fp_bits_path: str,
    c2_ckpt: str,
    c2_root: str,
    mac_dir: str,
    ice_pkg: str,
    gl_pkg: str,
    fw_site: str,
    work_dir: Path,
    is_rerun: bool,
    nb_t0: Optional[float] = None,
    max_wall_s: float = 900.0,
    max_stage3_mols: int = 1200,
    ig_stage3_cap: float = 0.55,
    lib_skip_thr: float = 0.80,
    top_scaffolds: int = 5,
    max_per_scaf: int = 120,
    max_total_cands: int = 360,
    stage1_top_k: int = 20,
    stage2_top_k: int = 6,
    r7_fill_k: int = 4,
    workers: int = 4,
    smoke_max_mols: int = 12,
    ice_fuse_mod=None,
    gl_fuse_mod=None,
    stage3_extra_args: Tuple[str, ...] = (),
) -> dict:
    """Execute full EXP E Exact-Formula Positional Regioisomer Cascade & atomically update submission.csv."""
    import torch

    t0 = time.time()
    audit: dict = dict(
        status="init",
        is_rerun=bool(is_rerun),
        eligible_mols=0,
        enum_mols=0,
        total_novel=0,
        fp_scored_mols=0,
        c2_scored_mols=0,
        stage3_mols=0,
        gl_scored_mols=0,
        ice_scored_mols=0,
        r3_promoted=0,
        r7_filled_mols=0,
        modified_mols=0,
        seconds=0.0,
    )

    def _left_s() -> float:
        wall_left = max_wall_s - (time.time() - t0)
        if nb_t0 is not None:
            # Reserve >= 25 min before Kaggle's 9h hard session cap
            sess_left = (8.55 * 3600.0) - (time.time() - float(nb_t0))
            return min(wall_left, sess_left)
        return wall_left

    sub_df = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    col_smi = "smiles" if "smiles" in sub_df.columns else sub_df.columns[1]
    assert list(sub_df.columns[:2]) == ["molecule_id", col_smi], f"Unexpected columns: {sub_df.columns}"

    # 1. Identify eligible non-library molecules
    rows_info = {}
    elig_mids: List[str] = []
    for row in sub_df.itertuples(index=False):
        mid = str(row.molecule_id)
        raw = str(getattr(row, col_smi))
        sep = ";" if ";" in raw else ("," if "," in raw else ";")
        cands = [s.strip() for s in raw.split(sep) if s.strip()]
        if not cands:
            continue
        top25 = cands[:25]
        tail = cands[25:]
        rows_info[mid] = (sep, top25, tail)
        is_prot = (mid in ext_prot_set) or (float(lib_max_map.get(mid, 0.0)) >= lib_skip_thr)
        if not is_prot:
            elig_mids.append(mid)

    if not is_rerun:
        # In smoke mode, prioritize molecules already scored by Cell 47 (ice/gl/c2) so smoke exercises full 4-model path!
        scored_elig = [m for m in elig_mids if (m in ice_map or m in gl_map or m in c2_map)]
        other_elig = [m for m in elig_mids if m not in set(scored_elig)]
        elig_mids = (scored_elig + other_elig)[:smoke_max_mols]

    audit["eligible_mols"] = len(elig_mids)
    if not elig_mids or _left_s() < 30.0:
        audit["status"] = "skipped_empty_or_budget"
        audit["seconds"] = round(time.time() - t0, 1)
        return audit

    # 2. Stage 0: Enumerate exact-formula positional regioisomers off Top-5 unique scaffolds
    t_s0 = time.time()
    tasks_s0 = []
    excl_by_mid: Dict[str, Set[str]] = {}
    for mid in elig_mids:
        _, top25, _ = rows_info[mid]
        excl = set()
        scafs = []
        for s in top25:
            k, cs, _ = _ik14_canon_form(s)
            if k:
                excl.add(k)
                if len(scafs) < top_scaffolds:
                    scafs.append(cs)
        excl_by_mid[mid] = excl
        if scafs:
            tasks_s0.append((mid, scafs, excl, max_per_scaf, max_total_cands))

    novel_by_mid: Dict[str, Dict[str, str]] = {}
    if len(tasks_s0) <= 24 or workers <= 1:
        if mac_dir and mac_dir not in sys.path:
            sys.path.insert(0, mac_dir)
        import mit_analog_channel as mac
        for mid, scafs, excl, mps, mt in tasks_s0:
            cands = enum_regio_shifts_one(scafs, excl, mac, max_per_scaf=mps, max_total=mt)
            if cands:
                novel_by_mid[mid] = cands
    else:
        with cf.ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_enum_worker,
            initargs=(mac_dir, fp_bits_path),
        ) as ex:
            for mid, cands in ex.map(_enum_and_fp_worker, tasks_s0, chunksize=8):
                if cands:
                    novel_by_mid[mid] = cands

    audit["enum_mols"] = len(novel_by_mid)
    audit["total_novel"] = sum(len(v) for v in novel_by_mid.values())
    print(
        f"[v122-regio] Stage 0 enumerated {audit['total_novel']:,} exact-formula novel regioisomers "
        f"across {audit['enum_mols']}/{len(elig_mids)} mols in {time.time()-t_s0:.1f}s",
        flush=True,
    )
    if not novel_by_mid:
        audit["status"] = "no_novel_regioisomers"
        audit["seconds"] = round(time.time() - t0, 1)
        return audit

    # 3. Load test.parquet spectra for eligible molecules with novel regioisomers
    need_mids = set(novel_by_mid.keys())
    te_cols = [
        "molecule_id", "adduct", "ionization_mode", "precursor_mz",
        "ms2_mzs", "ms2_normalized_intensities", "collision_energy_ev",
    ]
    all_cols = pd.read_parquet(test_parquet, columns=["molecule_id"]).columns
    try:
        import pyarrow.parquet as pq
        avail = set(pq.ParquetFile(test_parquet).schema.names)
        for opt_c in ("instrument_type", "collision_energy_orig", "collision_energy_orig_units"):
            if opt_c in avail:
                te_cols.append(opt_c)
    except Exception:
        pass
    test_df = pd.read_parquet(test_parquet, columns=te_cols)
    test_df = test_df[test_df["molecule_id"].astype(str).isin(need_mids)].copy()

    # 4. Stage 1: Stock FPNet 10k-bit fast scoring (Rank-1 + all novel regioisomers -> Top-20)
    t_s1 = time.time()
    fp_dev = "cuda:0" if torch.cuda.is_available() else ("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    z_mols = _compute_fpnet_z(test_df, need_mids, v3_code, v3_models, fold0_pt, fp_dev)
    audit["fp_scored_mols"] = len(z_mols)

    # Extract unique SMILES for 10k-bit Morgan/RDKit FP calculation (R1 + novel)
    uniq_smis: Set[str] = set()
    for mid in z_mols:
        uniq_smis.add(rows_info[mid][1][0])
        uniq_smis.update(novel_by_mid[mid].values())
    uniq_list = sorted(uniq_smis)

    fp_map: Dict[str, Optional[np.ndarray]] = {}
    if len(uniq_list) <= 2000 or workers <= 1:
        if mac_dir and mac_dir not in sys.path:
            sys.path.insert(0, mac_dir)
        import mit_analog_channel as mac
        fp_bits = np.load(fp_bits_path)
        for s in uniq_list:
            try:
                fp_map[s] = mac.compute_fp_bits(s, fp_bits)
            except Exception:
                fp_map[s] = None
    else:
        chunk_sz = max(500, (len(uniq_list) + workers * 4 - 1) // (workers * 4))
        chunks = [uniq_list[i:i + chunk_sz] for i in range(0, len(uniq_list), chunk_sz)]
        with cf.ProcessPoolExecutor(
            max_workers=workers,
            initializer=_init_enum_worker,
            initargs=(mac_dir, fp_bits_path),
        ) as ex:
            for part in ex.map(_fp_batch_worker, chunks):
                fp_map.update(part)

    fp0_by_mid: Dict[str, float] = {}
    stage1_by_mid: Dict[str, List[Tuple[float, str, str]]] = {}
    for mid, zm in z_mols.items():
        s0 = rows_info[mid][1][0]
        fb0 = fp_map.get(s0)
        if fb0 is not None:
            fp0_by_mid[mid] = float(fb0.astype(np.float32) @ zm)
        scored = []
        for ik, s in novel_by_mid[mid].items():
            fb = fp_map.get(s)
            if fb is None:
                continue
            scored.append((float(fb.astype(np.float32) @ zm), ik, s))
        scored.sort(key=lambda x: -x[0])
        if scored:
            stage1_by_mid[mid] = scored[:stage1_top_k]
    del fp_map, z_mols
    gc.collect()
    print(
        f"[v122-regio] Stage 1 FPNet scored {len(stage1_by_mid)} mols ({len(uniq_list):,} unique FPs) in {time.time()-t_s1:.1f}s",
        flush=True,
    )

    # 5. Stage 2: OUR MIT Dual-Polarity C2MS-v4 (Tsallis q=0.65) on Top-20 novel regioisomers (+ R1 if missing)
    t_s2 = time.time()
    c2_req: Dict[str, List[str]] = {}
    for mid, s1_list in stage1_by_mid.items():
        smis = [s for _, _, s in s1_list]
        s0 = rows_info[mid][1][0]
        if s0 not in (c2_map.get(mid) or {}):
            smis = [s0] + smis
        c2_req[mid] = list(dict.fromkeys(smis))

    c2_dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    c2_new = _run_c2ms_stage2(test_df, c2_ckpt, c2_root, c2_req, c2_dev, max_specs_per_mol=3, batch_size=128)
    audit["c2_scored_mols"] = len(c2_new)
    print(f"[v122-regio] Stage 2 C2MS-v4 scored {len(c2_new)}/{len(c2_req)} mols in {time.time()-t_s2:.1f}s", flush=True)

    # Select Stage-2 funnel Top-6 per molecule
    stage2_by_mid: Dict[str, List[Tuple[str, str, float, Optional[float]]]] = {}
    for mid, s1_list in stage1_by_mid.items():
        cm_m = c2_new.get(mid, {})
        fps = np.array([x[0] for x in s1_list], dtype=np.float64)
        c2s = np.array([cm_m.get(x[2], np.nan) for x in s1_list], dtype=np.float64)
        zf = (fps - fps.mean()) / (fps.std() + 1e-6)
        if np.isfinite(c2s).sum() >= 2:
            c2_fill = np.where(np.isfinite(c2s), c2s, np.nanmedian(c2s))
            zc = (c2_fill - c2_fill.mean()) / (c2_fill.std() + 1e-6)
            comb = zf + 1.2 * zc
            orders = (np.argsort(-comb), np.argsort(-c2_fill), np.argsort(-fps))
        else:
            orders = (np.argsort(-fps),)
        idxs: List[int] = []
        for ord_arr in orders:
            for j in ord_arr[:stage2_top_k]:
                jj = int(j)
                if jj not in idxs:
                    idxs.append(jj)
                    if len(idxs) >= stage2_top_k:
                        break
            if len(idxs) >= stage2_top_k:
                break
        stage2_by_mid[mid] = [
            (s1_list[j][1], s1_list[j][2], float(s1_list[j][0]), (float(c2s[j]) if np.isfinite(c2s[j]) else None))
            for j in idxs
        ]

    # 6. Stage 3: Dual-T4 Parallel GLACIER-OptA-v3 (cuda:0) || ICEBERG-OptA-v2 (cuda:1) on positive ig0 < 0.55 mols
    ig0_by_mid: Dict[str, float] = {}
    s3_prioritized: List[Tuple[float, str]] = []
    for mid, s2_list in stage2_by_mid.items():
        s0 = rows_info[mid][1][0]
        i0 = (ice_map.get(mid) or {}).get(s0)
        g0 = (gl_map.get(mid) or {}).get(s0)
        if i0 is not None and g0 is not None and math.isfinite(float(i0)) and math.isfinite(float(g0)):
            ig0 = 0.35 * float(i0) + 0.65 * float(g0)
            ig0_by_mid[mid] = ig0
            if (not is_rerun) or (ig0 < ig_stage3_cap):
                s3_prioritized.append((ig0, mid))
    s3_prioritized.sort(key=lambda x: x[0])
    s3_mids = [m for _, m in s3_prioritized[:max_stage3_mols]]
    s3_cands = {m: [x[1] for x in stage2_by_mid[m]] for m in s3_mids}
    audit["stage3_mols"] = len(s3_cands)

    ice_new, gl_new = {}, {}
    left_s3 = _left_s()
    if s3_cands and left_s3 >= 35.0:
        t_s3 = time.time()
        ice_new, gl_new = _run_stage3_ice_gl_parallel(
            test_df=test_df,
            cands_by_mid=s3_cands,
            ice_pkg=ice_pkg,
            gl_pkg=gl_pkg,
            fw_site=fw_site,
            work_dir=work_dir,
            budget_s=max(45.0, left_s3 - 20.0),
            is_rerun=is_rerun,
            ice_fuse_mod=ice_fuse_mod,
            gl_fuse_mod=gl_fuse_mod,
            stage3_extra_args=stage3_extra_args,
        )
        audit["ice_scored_mols"] = sum(
            1 for v in ice_new.values()
            if isinstance(v, dict) and any(x is not None and math.isfinite(float(x)) for x in v.values())
        )
        audit["gl_scored_mols"] = sum(
            1 for v in gl_new.values()
            if isinstance(v, dict) and any(x is not None and math.isfinite(float(x)) for x in v.values())
        )
        print(
            f"[v122-regio] Stage 3 Dual-T4 scored ice={audit['ice_scored_mols']}, gl={audit['gl_scored_mols']} / {len(s3_cands)} mols "
            f"in {time.time()-t_s3:.1f}s",
            flush=True,
        )

    # 7. Verified Lock-R1-R2 Cascade Merge!
    updated: Dict[str, str] = {}
    n_r3 = n_r7 = 0
    for mid, s2_list in stage2_by_mid.items():
        if not s2_list:
            continue
        sep, top25, tail = rows_info[mid]
        if len(top25) < 2:
            continue
        s0 = top25[0]
        fp0 = fp0_by_mid.get(mid)
        c0_raw = (c2_map.get(mid) or {}).get(s0)
        if c0_raw is None:
            c0_raw = (c2_new.get(mid) or {}).get(s0)
        c0 = float(c0_raw) if (c0_raw is not None and math.isfinite(float(c0_raw))) else None
        ig0 = ig0_by_mid.get(mid)

        im_m = ice_new.get(mid) or {}
        gm_m = gl_new.get(mid) or {}

        fps = np.array([x[2] for x in s2_list], dtype=np.float64)
        c2v = np.array([x[3] if x[3] is not None else np.nan for x in s2_list], dtype=np.float64)
        igv = np.array([
            (0.35 * float(im_m[x[1]]) + 0.65 * float(gm_m[x[1]]))
            if (x[1] in im_m and x[1] in gm_m and im_m[x[1]] is not None and gm_m[x[1]] is not None
                and math.isfinite(float(im_m[x[1]])) and math.isfinite(float(gm_m[x[1]])))
            else np.nan
            for x in s2_list
        ], dtype=np.float64)

        zf = (fps - fps.mean()) / (fps.std() + 1e-6)
        has_c2 = int(np.isfinite(c2v).sum()) >= 2
        has_ig = (ig0 is not None) and (int(np.isfinite(igv).sum()) >= 2)
        if has_c2:
            c2_f = np.where(np.isfinite(c2v), c2v, np.nanmedian(c2v))
            zc = (c2_f - c2_f.mean()) / (c2_f.std() + 1e-6)
        else:
            zc = np.zeros_like(zf)

        if has_ig:
            ig_f = np.where(np.isfinite(igv), igv, np.nanmedian(igv))
            zig = (ig_f - ig_f.mean()) / (ig_f.std() + 1e-6)
            sc = 1.0 * zf + 0.7 * zc + 1.3 * zig
        else:
            sc = 1.0 * zf + 0.8 * zc

        ord_c = np.argsort(-sc)
        ranked = [(s2_list[int(j)], float(igv[int(j)]) if np.isfinite(igv[int(j)]) else None) for j in ord_c]

        new_top = list(top25)
        used_ks = set(excl_by_mid.get(mid, set()))
        inserted_any = False

        # (A) Optional @Rank-3 promotion (index 2; locks R1-R2!): ONLY for ens4 when ALL 3 beat Rank-1!
        if has_ig and fp0 is not None and c0 is not None and ranked:
            (k_c, s_c, fp_c, c_c), ig_c = ranked[0]
            if (
                k_c not in used_ks
                and c_c is not None and ig_c is not None
                and (fp_c > fp0) and (ig_c > ig0) and (c_c > c0)
                and Chem.MolFromSmiles(s_c) is not None
            ):
                new_top = new_top[:2] + [s_c] + new_top[2:24]
                used_ks.add(k_c)
                n_r3 += 1
                inserted_any = True

        # (B) @Rank-7 fill (index 6; locks R1..R6!): top r7_fill_k unused exact-formula regioisomers
        fill_smis: List[str] = []
        for (k_c, s_c, _, _), _ in ranked:
            if k_c in used_ks:
                continue
            if Chem.MolFromSmiles(s_c) is None:
                continue
            fill_smis.append(s_c)
            used_ks.add(k_c)
            if len(fill_smis) >= r7_fill_k:
                break

        if fill_smis:
            ins_idx = min(6, len(new_top))
            new_top = (new_top[:ins_idx] + fill_smis + new_top[ins_idx:])[:25]
            n_r7 += 1
            inserted_any = True

        if inserted_any and new_top != top25:
            # Strict invariant: Rank 1 & Rank 2 MUST remain identical!
            assert new_top[0] == top25[0] and new_top[1] == top25[1], f"v122 violated R1/R2 lock for {mid}"
            updated[mid] = sep.join(new_top + tail)

    audit.update(r3_promoted=n_r3, r7_filled_mols=n_r7, modified_mols=len(updated))
    if updated:
        new_df = sub_df.copy()
        new_df[col_smi] = [updated.get(str(m), s) for m, s in zip(sub_df["molecule_id"], sub_df[col_smi])]
        assert new_df["molecule_id"].tolist() == sub_df["molecule_id"].tolist()
        for m, ns in updated.items():
            sep_m = rows_info[m][0]
            toks = ns.split(sep_m)[:25]
            assert len(toks) <= 25 and Chem.MolFromSmiles(toks[0]) is not None, f"Invalid top1 for {m}"
        tmp_p = sub_path.with_name("submission.v122regio.tmp.csv")
        new_df.to_csv(tmp_p, index=False)
        assert pd.read_csv(tmp_p, dtype=str, keep_default_na=False).equals(new_df), "v122 round-trip mismatch"
        shutil.copyfile(sub_path, sub_path.with_name("submission_pre_v122_regio.csv"))
        os.replace(tmp_p, sub_path)
        audit["status"] = "written"
    else:
        audit["status"] = "no_updates"

    audit["seconds"] = round(time.time() - t0, 1)
    print(f"[v122-regio] {json.dumps(audit, default=str)}", flush=True)
    return audit
