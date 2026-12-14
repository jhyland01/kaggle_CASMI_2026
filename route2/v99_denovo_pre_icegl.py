"""Route-2 v99 Targeted Dark-Matter De Novo Rescue (B8-v2 + B9-MR5) Placed BEFORE Full-Coverage Post-VT ICE+GL.

100% MIT-licensed & Option-A spotless (backbones trained strictly on competition train.parquet):
  - Targets ONLY the ~320 hardest unsolved Class-3 Dark-Matter molecules where:
      1. library_max < 0.80 and not ext_protected
      2. v97-congener did NOT already find a strong 1-step analog (top_pred < 0.50)
      3. Lowest current Rank-1 confidence across stock 3-model FPNet (`vt_fpnet_logits.npz`)
         and Option-A DreamsFP-D2 (`dreams_optA_logits.npz`).
  - Decodes novel mass-matched (<= 12 ppm) candidates via `B8-v2 WiSE-50` + `B9 Multi-Root SWA`
    (our 0.240 pure de novo LB ensemble).
  - Verifies every candidate with Tri-Modal Verification (`Stock FPNet` + `DreamsFP-D2-OptA` +
    `C2MS-v3 SWA`) using `verify_and_insert_denovo(..., allow_r1_override=False)` (strictly
    Rank-1 locked during insertion -> ZERO In-Pool Rank-1 risk!).
  - Because this runs RIGHT BEFORE `Cell 47` (`Protected, Prioritized Full-Coverage Post-VT ICE+GL`),
    every molecule modified here automatically enters Tier-1 priority for `ICEBERG 2.1 + GLACIER`
    forward-MS/MS verification!
"""
from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

ADDUCT_MASS = {
    "[M+H]+": 1.007276467, "[M-H]-": -1.007276467, "[M+Na]+": 22.989218,
    "[M+K]+": 38.963158, "[M+NH4]+": 18.033823, "[M+Cl]-": 34.969402,
    "[M+CH2O2-H]-": 44.998201, "[M+FA-H]-": 44.998201, "[M+H-H2O]+": -17.003288,
}


def run_v99_denovo_pre_icegl(cfg: dict) -> dict:
    """Execute v99 Targeted Pre-ICE+GL Dark-Matter De Novo Rescue inside an isolated subprocess or directly."""
    t0 = time.time()
    work = Path(cfg["work"])
    sub_csv = Path(cfg["sub_csv"])
    is_rerun = bool(cfg.get("is_rerun", False))
    budget_s = float(cfg.get("budget_s", 1500.0 if is_rerun else 180.0))
    max_mols = int(cfg.get("max_mols", 320 if is_rerun else 3))
    deadline = t0 + budget_s

    for p in (cfg["v93_root"], cfg["c2_root"], os.path.join(cfg["v93_root"], "lm")):
        if p and os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)

    # Merge split route2 / lm package paths across datasets
    import importlib
    import route2 as _r2_pkg
    import lm as _lm_pkg
    for root_d in (cfg["v93_root"], cfg["c2_root"]):
        for pkg, sub_n in ((_r2_pkg, "route2"), (_lm_pkg, "lm")):
            sd = os.path.join(root_d, sub_n)
            if os.path.isdir(sd) and sd not in pkg.__path__:
                pkg.__path__.append(sd)
    importlib.invalidate_caches()

    from lm.backbone8_eval_950 import load_backbone8_checkpoint
    from lm.c2ms_v3_physics import load_c2ms_v3_checkpoint, score_pools_with_c2ms_v3
    from route2.v83_pool_fusion import compute_fpnet_bits
    from route2.v93_dark_matter_denovo import ensure_spec_feat, generate_denovo_for_molecule, verify_and_insert_denovo

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    sub_df = pd.read_csv(sub_csv, dtype=str, keep_default_na=False)
    fp_bits = np.load(cfg["fp_bits"])

    # Load precomputed Stock FPNet (`vt_fpnet_logits.npz`) & Option-A DreamsFP-D2 (`dreams_optA_logits.npz`) -> 0s GPU!
    fp_map: Dict[str, np.ndarray] = {}
    if cfg.get("fp_npz") and os.path.isfile(cfg["fp_npz"]):
        z = np.load(cfg["fp_npz"], allow_pickle=False)
        for m, v in zip(z["mids"].tolist(), z["Z"]):
            fp_map[str(m)] = v.astype(np.float32)

    dr_map: Dict[str, np.ndarray] = {}
    if cfg.get("dr_npz") and os.path.isfile(cfg["dr_npz"]):
        z = np.load(cfg["dr_npz"], allow_pickle=False)
        for m, v in zip(z["mids"].tolist(), z["Z"]):
            dr_map[str(m)] = v.astype(np.float32)

    # Identify protected molecules (Class-1 library hits, ExtLib overrides, or strong v97 congeners!)
    lib_max: Dict[str, float] = {}
    ev_p = work / "frozen_candidate_evidence.parquet"
    if ev_p.is_file():
        try:
            lib_max = pd.read_parquet(ev_p, columns=["molecule_id", "library_max"]).groupby("molecule_id").library_max.max().to_dict()
        except Exception:
            pass

    ext_prot = set()
    pe_p = work / "submission_pre_apex_extlib.csv"
    bv_p = work / "submission_before_vt.csv"
    if pe_p.is_file() and bv_p.is_file():
        pe = dict(pd.read_csv(pe_p, dtype=str, keep_default_na=False).values)
        bv = dict(pd.read_csv(bv_p, dtype=str, keep_default_na=False).values)
        for m, x in bv.items():
            if x.split(";")[0] != pe.get(m, x).split(";")[0]:
                ext_prot.add(str(m))

    v97_strong = set()
    v97_p = work / "v97_congener_cands.json"
    if v97_p.is_file():
        try:
            vc = json.loads(v97_p.read_text(encoding="utf-8"))
            for m, d in vc.items():
                top = d.get("top") or []
                if top and float(top[0][1]) >= 0.50:
                    v97_strong.add(str(m))
        except Exception:
            pass

    def _score_vec(vec_map: Dict[str, np.ndarray], mid: str, smis: List[str]) -> np.ndarray:
        zvec = vec_map.get(mid)
        if zvec is None or not smis:
            return np.full(len(smis), np.nan, dtype=np.float64)
        rms = float(np.sqrt(np.mean(np.square(zvec.astype(np.float64))))) + 1e-6
        zu = zvec.astype(np.float64) / rms
        out = np.full(len(smis), np.nan, dtype=np.float64)
        for i, s in enumerate(smis):
            b = compute_fpnet_bits(s, fp_bits)
            if b is not None:
                nb = float(b.sum())
                out[i] = float(b @ zu) / (math.sqrt(max(nb, 1.0)) + 1e-6)
        return out

    # Load test spectra for candidate molecules
    sub_map = dict(zip(sub_df["molecule_id"].astype(str), sub_df["smiles"].astype(str)))
    te = pd.read_parquet(
        cfg["test_pq"],
        columns=["molecule_id", "precursor_mz", "adduct", "ionization_mode", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities"],
    )
    te["mid_s"] = te["molecule_id"].astype(str)
    sp_by_mid: Dict[str, List[dict]] = defaultdict(list)
    c2_sp_by_mid: Dict[str, List[dict]] = defaultdict(list)
    neut_by_mid: Dict[str, float] = {}
    for mid, grp in te.groupby("mid_s", sort=False):
        nms = []
        for r in list(grp.itertuples(index=False))[:10]:
            add = str(r.adduct)
            pos = "pos" in str(r.ionization_mode).lower()
            prec = float(r.precursor_mz)
            ce_arr = np.atleast_1d(np.asarray(r.collision_energy_ev, dtype=float)) if r.collision_energy_ev is not None else np.zeros(0)
            ce_arr = ce_arr[np.isfinite(ce_arr)]
            ce_v = float(ce_arr.mean()) if len(ce_arr) else 20.0
            mz = np.asarray(r.ms2_mzs, dtype=np.float32)
            it = np.asarray(r.ms2_normalized_intensities, dtype=np.float32)
            if len(mz) < 3:
                continue
            nms.append(prec - ADDUCT_MASS.get(add, 1.007276467 if pos else -1.007276467))
            sp_by_mid[mid].append(ensure_spec_feat({
                "mz": mz, "it": it, "prec": prec, "mode": 1 if pos else -1,
                "ionization_mode": str(r.ionization_mode), "adduct": add, "ce_ev": ce_v, "ce_resolved": ce_v,
            }))
            c2_sp_by_mid[mid].append({
                "mz": mz, "it": it, "prec": prec, "ion_mode": 1.0 if pos else 0.0,
                "adduct": add, "ce_resolved": ce_v,
                "feat": np.array([1.0 if pos else 0.0, prec, ce_v], dtype=np.float32),
            })
        if nms:
            neut_by_mid[mid] = float(np.median(nms))
    del te
    gc.collect()

    # Select lowest-confidence Dark-Matter molecules (in smoke mode, run selftest on 3 active fp_map mols without writing!)
    elig_mids, r1_fp, r1_dr = [], [], []
    for mid, sstr in sub_map.items():
        if mid not in sp_by_mid or mid not in neut_by_mid:
            continue
        smis = [s for s in sstr.split(";") if s][:25]
        if not smis or not (100.0 <= neut_by_mid[mid] <= 900.0):
            continue
        if is_rerun:
            if (mid in ext_prot) or (mid in v97_strong) or float(lib_max.get(mid, 0.0)) >= 0.80:
                continue
        else:
            if mid not in fp_map:
                continue
        elig_mids.append(mid)
        r1_fp.append(float(_score_vec(fp_map, mid, [smis[0]])[0]))
        r1_dr.append(float(_score_vec(dr_map, mid, [smis[0]])[0]))

    def _z(arr):
        a = np.asarray(arr, dtype=np.float64)
        ok = np.isfinite(a)
        out = np.zeros_like(a)
        if ok.sum() >= 2 and a[ok].std() > 1e-6:
            out[ok] = np.clip((a[ok] - a[ok].mean()) / a[ok].std(), -3.5, 3.5)
        return out

    conf = 0.55 * _z(r1_fp) + 0.45 * _z(r1_dr)
    order = np.argsort(conf)
    target_mids = [elig_mids[i] for i in order[:max_mols]]
    print(
        f"[v99-denovo] is_rerun={is_rerun} eligible={len(elig_mids)} (v97_strong_skipped={len(v97_strong)}) "
        f"-> targeting {len(target_mids)} lowest-conf Dark-Matter mols (budget={budget_s:.0f}s)",
        flush=True,
    )

    m_b8, tok_b8, sc_b8, _ = load_backbone8_checkpoint(Path(cfg["b8_pt"]), dev)
    m_b9, tok_b9, sc_b9, _ = load_backbone8_checkpoint(Path(cfg["b9_pt"]), dev)
    models_and_toks = [("B8-v2", m_b8, tok_b8, sc_b8), ("B9", m_b9, tok_b9, sc_b9)]
    c2_net = load_c2ms_v3_checkpoint(Path(cfg["c2_pt"]), dev)

    n_done = n_with_novel = n_modified = 0
    tot_stats: Dict[str, int] = defaultdict(int)
    updated_rows: Dict[str, str] = {}

    for mid in target_mids:
        if time.time() > deadline:
            print(f"[v99-denovo] Budget reached cleanly after {n_done}/{len(target_mids)} mols ({time.time()-t0:.1f}s)", flush=True)
            break
        db_smis = [s for s in sub_map[mid].split(";") if s][:25]
        existing_keys = set()
        for s in db_smis:
            m = Chem.MolFromSmiles(s)
            if m is not None:
                ik = Chem.MolToInchiKey(m)
                if ik and len(ik) >= 14:
                    existing_keys.add(ik[:14])
        dn_cands = generate_denovo_for_molecule(
            models_and_toks, sp_by_mid[mid], neut_by_mid[mid], existing_keys, dev,
            n_cons=24, n_merged=24, ppm_tol=12.0,
        )
        n_done += 1
        if not dn_cands:
            continue
        n_with_novel += 1
        dn_smis = [x[0] for x in dn_cands[:16]]
        all_smis = db_smis + dn_smis

        fp_all = _score_vec(fp_map, mid, all_smis)
        dr_all = _score_vec(dr_map, mid, all_smis)
        pool_m = {}
        for j, smi in enumerate(all_smis):
            m = Chem.MolFromSmiles(smi)
            mw = float(rdMolDescriptors.CalcExactMolWt(m)) if m is not None else neut_by_mid[mid]
            pool_m[f"C{j}"] = {"smiles": smi, "mass": mw, "votes": 1.0, "is_repaired": False}
        c2_pools = {mid: pool_m}
        score_pools_with_c2ms_v3(
            c2_net, c2_pools, {mid: c2_sp_by_mid[mid]}, dev,
            batch_size=64, neutral_by_mol={mid: neut_by_mid[mid]}, on_mass_tol_da=0.5,
            top_fallback=len(all_smis), prefix="c2ms_v3", n_cpu_workers=0,
        )
        c2_all = np.array([float(pool_m[f"C{j}"].get("c2ms_v3_combo", np.nan)) for j in range(len(all_smis))], dtype=np.float64)

        new_smis, st = verify_and_insert_denovo(
            db_smis, dn_smis, dr_all, fp_all, c2_all,
            max_insert=5, allow_tier_a=True, allow_r1_override=False,
        )
        for k_s, v_s in st.items():
            tot_stats[k_s] += int(v_s)
        if st["inserted"] > 0 and new_smis != db_smis:
            assert new_smis[0] == db_smis[0], "Rank-1 lock violated!"
            updated_rows[mid] = ";".join(new_smis[:25])
            n_modified += 1

    # In rerun mode write atomically; in smoke mode keep submission untouched (selftest-only) while asserting decode worked!
    if is_rerun and updated_rows:
        sub_df.to_csv(work / "submission_before_v99_denovo.csv", index=False)
        sub_df["smiles"] = [updated_rows.get(str(m), s) for m, s in zip(sub_df["molecule_id"], sub_df["smiles"])]
        tmp_p = str(sub_csv) + ".v99tmp"
        sub_df.to_csv(tmp_p, index=False)
        assert pd.read_csv(tmp_p, dtype=str, keep_default_na=False).equals(sub_df)
        os.replace(tmp_p, str(sub_csv))

    res = dict(
        version="v99-denovo-pre-icegl-1.0",
        status="applied",
        is_rerun=is_rerun,
        device=str(dev),
        eligible=len(elig_mids),
        targeted=len(target_mids),
        processed=n_done,
        with_novel_mass_match=n_with_novel,
        modified_mols=n_modified,
        inserts=dict(tot_stats),
        elapsed_s=round(time.time() - t0, 1),
    )
    if not is_rerun:
        assert n_done > 0, f"v99 smoke selftest processed 0 mols: {res}"
    Path(cfg["out_audit"]).write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("[v99-denovo]", json.dumps(res), flush=True)
    return res


if __name__ == "__main__":
    run_v99_denovo_pre_icegl(json.loads(Path(sys.argv[1]).read_text(encoding="utf-8")))
