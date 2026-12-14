"""Production Kaggle overlay for Route-2 v97 Multi-Source 76-SMARTS Biosynthetic Congener Engine.

100% MIT-licensed original implementation, inspired by mass-shifted spectral analog discovery
and `VT x Analog Agreement` (josepedrosolano / casmi26-v66ag).

Runs AFTER `vt0` (Cell 44) and BEFORE `Corroborated-Challenger` / `Post-VT ICE+GL` / `SDR` / `C2MS-v3`:
  - ZERO extra GPU time: reuses `vt_fpnet_logits.npz` (saved by `vt_runner.py` in Cell 44) and
    `dreams_optA_logits.npz` (saved in Cell 14)!
  - Uses BOTH `train.parquet` AND spotless Option-A `extlib-gnps-full` (excluding `GNPS-NIH-*`).
  - Parallelizes per-molecule neighbor search + 76-SMARTS congener generation + 22-feature GBDT
    scoring across available CPU cores (~30s smoke, ~3.5-4.5 min for 4,000 rerun mols).
  - Stage A: `VT x Congener Agreement` (+ `AGREE_TOWER=True`) via exact `vt_core.merge(L, d2, VT_RULE)`.
  - Stage B: Rank-1-locked Class-3 Dark-Matter Insertion (`slots=(2,4,6)`, `pred >= 0.0`,
    strictly deduplicated by `InChIKey14`, zero In-Pool Rank-1 risk).
"""
from __future__ import annotations

import collections
import glob
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

try:
    from .v97_congener_engine import (
        ADDUCT_CANON,
        FEATURE_NAMES,
        build_multisource_spectral_index,
        generate_and_featurize_congeners,
        predict_json_gbdt,
        prep_consensus,
        query_direct_and_neighbors,
    )
except ImportError:
    from v97_congener_engine import (
        ADDUCT_CANON,
        FEATURE_NAMES,
        build_multisource_spectral_index,
        generate_and_featurize_congeners,
        predict_json_gbdt,
        prep_consensus,
        query_direct_and_neighbors,
    )


# Compact self-contained FPNet 10,226-bit generator (matches casmi26-v2-pool/fp_bits.npy exactly!)
_FP_GENS = None


def _compute_fp_bits_standalone(smi: str, fp_bits: np.ndarray) -> Optional[np.ndarray]:
    """Compute exact 10,226-bit FPNet binary vector (bit-for-bit identical to casmi26-v2-pool/fp_bits.npy)."""
    global _FP_GENS
    from rdkit import Chem
    from rdkit.Chem import MACCSkeys, rdFingerprintGenerator

    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    if _FP_GENS is None:
        g = rdFingerprintGenerator
        _FP_GENS = (
            g.GetMorganGenerator(radius=2, fpSize=4096),
            g.GetMorganGenerator(radius=3, fpSize=4096),
            g.GetMorganGenerator(radius=2, fpSize=2048, atomInvariantsGenerator=g.GetMorganFeatureAtomInvGen()),
            g.GetRDKitFPGenerator(fpSize=2048, maxPath=6),
            g.GetAtomPairGenerator(fpSize=2048),
            g.GetTopologicalTorsionGenerator(fpSize=2048),
        )
    parts = [gen.GetFingerprintAsNumPy(mol).astype(np.uint8) for gen in _FP_GENS]
    parts.append(np.array(list(MACCSkeys.GenMACCSKeys(mol)), dtype=np.uint8))
    return np.concatenate(parts)[fp_bits].astype(np.float32)


# Global worker state populated via ProcessPoolExecutor initializer (fork-friendly on Linux!)
_W_LIB = None
_W_FP_BITS = None
_W_MODEL = None
_W_RXN_PRIORS = None
_W_FEAT_IDX = None


def _init_worker(lib, fp_bits, model):
    global _W_LIB, _W_FP_BITS, _W_MODEL, _W_RXN_PRIORS, _W_FEAT_IDX
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    _W_LIB = lib
    _W_FP_BITS = fp_bits
    _W_MODEL = model
    _W_RXN_PRIORS = model.get("rxn_priors", {})
    _W_FEAT_IDX = [FEATURE_NAMES.index(n) for n in model["feature_names"]]


def _score_one_mol(task: Tuple[str, dict, Optional[np.ndarray], Optional[np.ndarray]]) -> Tuple[str, float, List[Tuple[str, str, float, float]]]:
    mid, ad_map, z_fp, z_dm = task
    try:
        q_nm, dm_max, ancs = query_direct_and_neighbors(
            _W_LIB, ad_map, exclude_ik14=None, min_modcos=0.50, min_peaks=5, max_anchors=20,
        )
        if not ancs:
            return mid, float(dm_max), []
        cands = generate_and_featurize_congeners(
            ancs, q_nm, dm_max, ad_map,
            fp_bits=_W_FP_BITS,
            z_fp=z_fp,
            z_dm=z_dm,
            rxn_priors=_W_RXN_PRIORS,
            ppm_tol=20.0,
            max_prods_per_rxn=18,
            max_total_cands=120,
            fp_bit_fn=_compute_fp_bits_standalone,
        )
        if not cands:
            return mid, float(dm_max), []
        X = np.asarray([[c["feats"][i] for i in _W_FEAT_IDX] for c in cands], dtype=np.float64)
        preds = predict_json_gbdt(_W_MODEL, X)
        order = np.argsort(-preds)
        out = [
            (cands[i]["k14"], cands[i]["smi"], float(preds[i]), float(cands[i]["max_modcos"]))
            for i in order[:80]
        ]
        return mid, float(dm_max), out
    except Exception:
        return mid, 0.0, []


def _find_input(pattern: str) -> Optional[Path]:
    hits = sorted(glob.glob(f"/kaggle/input/**/{pattern}", recursive=True), key=len)
    return Path(hits[0]) if hits else None


def run_v97_congener_overlay(
    work: Path,
    comp: Path,
    vt_rule: dict,
    is_rerun: bool,
    agree_w: float = 0.65,
    agree_min_pred: float = -1.0,
    agree_tower: bool = True,
    insert_slots: Tuple[int, ...] = (2, 4, 6),
    insert_min_pred: float = 0.0,
    direct_lib_tau: float = 0.80,
    model_path: Optional[Path] = None,
    extlib_dir: Optional[Path] = None,
    fp_bits_path: Optional[Path] = None,
    n_workers: Optional[int] = None,
    nb_t0: Optional[float] = None,
    max_session_hours: float = 7.4,
) -> dict:
    """Run full v97 Multi-Source 76-SMARTS Congener Engine + VT Agreement + Class-3 Insertion."""
    from rdkit import Chem, RDLogger
    from rdkit.Chem.inchi import MolToInchiKey
    RDLogger.DisableLog("rdApp.*")

    t0 = time.time()
    work = Path(work)
    comp = Path(comp)
    rep: Dict[str, Any] = dict(
        version="v97-congener-gbdt-1.0",
        status="skipped",
        agree_w=float(agree_w),
        agree_min_pred=float(agree_min_pred),
        agree_tower=bool(agree_tower),
        insert_slots=list(insert_slots),
        insert_min_pred=float(insert_min_pred),
        direct_lib_tau=float(direct_lib_tau),
    )

    if nb_t0 is not None and (t0 - nb_t0) / 3600.0 > max_session_hours:
        rep["status"] = "skipped_time_guard"
        print("[v97-congener]", json.dumps(rep), flush=True)
        return rep

    sub_path = work / "submission.csv"
    vt_json = work / "vt_lists.json"
    before_vt_csv = work / "submission_before_vt.csv"
    vdir = work / "vt_channel"

    if model_path is None:
        model_path = _find_input("v97_congener_ranker_v2.json") or _find_input("v97_congener_ranker.json")
    if extlib_dir is None:
        em_p = _find_input("ext_meta.parquet")
        extlib_dir = em_p.parent if em_p is not None else None
    if fp_bits_path is None:
        fp_bits_path = _find_input("casmi26-v2-pool/fp_bits.npy") or _find_input("fp_bits.npy")

    if not (sub_path.is_file() and model_path is not None and Path(model_path).is_file() and fp_bits_path is not None):
        rep["status"] = f"missing_inputs(sub={sub_path.is_file()},mod={model_path},bits={fp_bits_path})"
        print("[v97-congener]", json.dumps(rep), flush=True)
        return rep

    rep["model_file"] = Path(model_path).name
    model = json.loads(Path(model_path).read_text(encoding="utf-8"))
    fp_bits = np.load(str(fp_bits_path))
    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    assert list(sub.columns) == ["molecule_id", "smiles"]

    # Load precomputed FPNet logits (from Cell 44 vt_runner.py) + DreamsFP-D2-OptA logits (from Cell 14) -> 0s GPU!
    fp_map: Dict[str, np.ndarray] = {}
    fp_npz = work / "vt_fpnet_logits.npz"
    if fp_npz.is_file():
        z = np.load(fp_npz, allow_pickle=False)
        for m, v in zip(z["mids"].tolist(), z["Z"]):
            fp_map[str(m)] = v.astype(np.float32)
    dm_map: Dict[str, np.ndarray] = {}
    dm_npz = work / "dreams_optA_logits.npz"
    if dm_npz.is_file():
        z = np.load(dm_npz, allow_pickle=False)
        for m, v in zip(z["mids"].tolist(), z["Z"]):
            dm_map[str(m)] = v.astype(np.float32)
    rep["fp_logits_loaded"] = len(fp_map)
    rep["dm_logits_loaded"] = len(dm_map)

    # Identify protected molecules (high-confidence library hits or ExtLib overrides)
    lib_max: Dict[str, float] = {}
    ev_p = work / "frozen_candidate_evidence.parquet"
    if ev_p.is_file():
        lib_max = (
            pd.read_parquet(ev_p, columns=["molecule_id", "library_max"])
            .groupby("molecule_id")
            .library_max.max()
            .to_dict()
        )
    before_vt = (
        dict(pd.read_csv(before_vt_csv, dtype=str, keep_default_na=False).values)
        if before_vt_csv.is_file()
        else {}
    )
    ext_protected = set()
    pre_ext = work / "submission_pre_apex_extlib.csv"
    if pre_ext.is_file() and before_vt:
        pe = dict(pd.read_csv(pre_ext, dtype=str, keep_default_na=False).values)
        for m, x in before_vt.items():
            if x.split(";")[0] != pe.get(m, x).split(";")[0]:
                ext_protected.add(str(m))

    # Build test query consensus spectra per (molecule_id, canonical_adduct)
    te = pd.read_parquet(
        comp / "test.parquet",
        columns=["molecule_id", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"],
    )
    raw_by_mol: Dict[str, Dict[str, List[Tuple[float, Any, Any]]]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in te.itertuples(index=False):
        cad = ADDUCT_CANON.get(str(r.adduct))
        if cad is None:
            continue
        raw_by_mol[str(r.molecule_id)][cad[0]].append((float(r.precursor_mz), r.ms2_mzs, r.ms2_normalized_intensities))

    q_ad_by_mol: Dict[str, Dict[str, Tuple[float, np.ndarray, np.ndarray]]] = {}
    for mid, am in raw_by_mol.items():
        ad_map = {}
        for ad_c, rws in am.items():
            cs = prep_consensus(rws, topk=44)
            if cs is not None:
                ad_map[ad_c] = cs
        if ad_map:
            q_ad_by_mol[mid] = ad_map

    # In smoke mode (IS_RERUN=False), focus on molecules with vt_lists OR first 12 mols so smoke stays fast!
    R = json.loads(vt_json.read_text(encoding="utf-8")) if vt_json.is_file() else {}
    target_mids = []
    for mid in sub.molecule_id.astype(str).tolist():
        if mid not in q_ad_by_mol:
            continue
        if mid in ext_protected or float(lib_max.get(mid, 0.0)) >= direct_lib_tau:
            continue
        if (not is_rerun) and (mid not in R) and (len(target_mids) >= 12):
            continue
        target_mids.append(mid)

    # Build multi-source spotless spectral index (train.parquet + extlib-gnps-full excl NIH)
    lib = build_multisource_spectral_index(
        comp / "train.parquet",
        extlib_dir=extlib_dir,
        max_spec_per_key_train=2,
        max_spec_per_key_ext=2,
        topk_peaks=44,
    )
    t_idx = time.time()
    rep["index_sec"] = round(t_idx - t0, 1)
    rep["target_mols"] = len(target_mids)

    # Parallel search + 76-SMARTS generation + 22-feature GBDT scoring
    tasks = [(mid, q_ad_by_mol[mid], fp_map.get(mid), dm_map.get(mid)) for mid in target_mids]
    nw = int(n_workers if n_workers is not None else min(4, max(1, (os.cpu_count() or 2))))
    preds_by_mid: Dict[str, dict] = {}
    if nw > 1 and len(tasks) >= 24 and sys.platform != "darwin":
        # Linux (Kaggle) uses fork -> zero-copy shared memory for `lib`!
        with ProcessPoolExecutor(max_workers=nw, initializer=_init_worker, initargs=(lib, fp_bits, model)) as ex:
            for mid, dm_max, cands in ex.map(_score_one_mol, tasks, chunksize=8):
                if cands:
                    preds_by_mid[mid] = dict(direct=dm_max, cands=cands)
    else:
        _init_worker(lib, fp_bits, model)
        for tk in tasks:
            mid, dm_max, cands = _score_one_mol(tk)
            if cands:
                preds_by_mid[mid] = dict(direct=dm_max, cands=cands)

    rep["gen_mols"] = len(preds_by_mid)
    rep["search_sec"] = round(time.time() - t_idx, 1)

    # Save candidate dump (incl. SMILES for Stage B post-Corrob insertion!) for audit/diagnostics
    dump_compact = {
        m: dict(
            direct=round(v["direct"], 4),
            top=[(k, round(p, 3), round(mc, 3)) for k, _, p, mc in v["cands"][:15]],
            top_smi=[(k, s, round(p, 4), round(mc, 4)) for k, s, p, mc in v["cands"][:10]],
        )
        for m, v in preds_by_mid.items()
    }
    (work / "v97_congener_cands.json").write_text(json.dumps(dump_compact), encoding="utf-8")

    # Import vt_core if VT ran
    vt_core = None
    if R and before_vt and vdir.is_dir():
        if str(vdir) not in sys.path:
            sys.path.insert(0, str(vdir))
        import vt_core as _vtc
        vt_core = _vtc

    ik_cache: Dict[str, Optional[str]] = {}
    def _ik14(s: str) -> Optional[str]:
        if s not in ik_cache:
            try:
                m = Chem.MolFromSmiles(s)
                ik_cache[s] = MolToInchiKey(m)[:14] if m is not None else None
            except Exception:
                ik_cache[s] = None
        return ik_cache[s]

    audit = collections.Counter()
    new_smiles: List[str] = []

    for mid, cur in zip(sub.molecule_id.astype(str), sub.smiles):
        entry = preds_by_mid.get(mid)
        if entry is None or entry["direct"] >= direct_lib_tau or mid in ext_protected or float(lib_max.get(mid, 0.0)) >= direct_lib_tau:
            new_smiles.append(cur)
            continue

        cur_out = cur
        pred_map = {k: p for k, _, p, _ in entry["cands"]}

        # --- Stage A: VT x Congener Agreement (+ optional Tower Agreement) ---
        d = R.get(mid) if vt_core is not None else None
        b = before_vt.get(mid) if vt_core is not None else None
        if d is not None and b is not None and d.get("smiles"):
            try:
                L = [t for t in b.split(";") if t][:25]
                if ";".join(vt_core.merge(L, d, vt_rule)) == cur:
                    def _bonus(k: Optional[str]) -> float:
                        if not k:
                            return 0.0
                        p = pred_map.get(k)
                        if p is None or p < agree_min_pred:
                            return 0.0
                        return float(agree_w) * (1.0 + max(-3.0, min(3.0, float(p))) / 3.0)

                    bonus = [_bonus(k) for k in d["keys"]]
                    tb = [_bonus(k) for k in (d.get("tower_keys") or [])] if agree_tower else []
                    if any(bonus) or any(tb):
                        s2 = [s + x for s, x in zip(d["s"], bonus)]
                        order = sorted(range(len(s2)), key=lambda i: -s2[i])
                        d2 = dict(
                            d,
                            smiles=[d["smiles"][i] for i in order],
                            keys=[d["keys"][i] for i in order],
                            s=[s2[i] for i in order],
                        )
                        if any(tb):
                            sd = float(d.get("fz_sd") or 1.0)
                            d2["tower_fz"] = [
                                (f + x * sd) if (f is not None) else f
                                for f, x in zip(d["tower_fz"], tb)
                            ]
                            audit["tower_boosted"] += sum(1 for x in tb if x > 0.0)
                        M = vt_core.merge(L, d2, vt_rule)
                        if 1 <= len(M) <= 25 and all(isinstance(t, str) and t and ";" not in t for t in M):
                            cand_out = ";".join(M)
                            audit["vt_agree"] += 1
                            audit["vt_changed"] += int(cand_out != cur)
                            audit["vt_top1_changed"] += int(M[0] != cur.split(";")[0])
                            cur_out = cand_out
                else:
                    audit["vt_outside"] += 1
            except Exception:
                if not is_rerun:
                    raise
                audit["vt_error"] += 1

        # --- Stage B: Rank-1-Locked Class-3 Dark-Matter Insertion (slots=(2,4,6), pred >= insert_min_pred) ---
        if insert_slots:
            try:
                lst = [t for t in cur_out.split(";") if t][:25]
                keys = [_ik14(s) for s in lst]
                key_set = {k for k in keys if k}
                top_novel = [
                    (k, smi, p)
                    for k, smi, p, _ in entry["cands"]
                    if p >= insert_min_pred and k not in key_set
                ]
                if top_novel and lst:
                    out_l = list(lst)
                    out_k = list(keys)
                    n_ins = 0
                    for slot, (ck, csmi, cp) in zip(insert_slots, top_novel):
                        if slot <= 1:
                            continue  # Hard Rank-1 lock!
                        pos = min(slot - 1, len(out_l))
                        if ck in out_k:
                            continue
                        if Chem.MolFromSmiles(csmi) is None:
                            continue
                        out_l.insert(pos, csmi)
                        out_k.insert(pos, ck)
                        n_ins += 1
                    if n_ins > 0:
                        out_l = out_l[:25]
                        assert out_l[0] == lst[0], "Rank-1 lock violated!"
                        cur_out = ";".join(out_l)
                        audit["dm_mols_inserted"] += 1
                        audit["dm_cands_inserted"] += n_ins
            except Exception:
                if not is_rerun:
                    raise
                audit["dm_error"] += 1

        new_smiles.append(cur_out)

    res = sub.copy()
    res["smiles"] = new_smiles
    assert len(res) == len(sub) and res.smiles.str.split(";").map(len).max() <= 25
    sub.to_csv(work / "submission_before_v97_congener.csv", index=False)
    tmp = work / "submission.v97_cong_tmp.csv"
    res.to_csv(tmp, index=False)
    assert pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(res)
    os.replace(tmp, sub_path)

    rep["status"] = "applied"
    rep.update(dict(audit))

    # In smoke mode (IS_RERUN=False), visible dummy test molecules all have direct_lib_max ~ 1.0,
    # so run an in-memory self-test (ZERO writes to submission.csv!) exercising BOTH Stage A (vt_core.merge
    # with bonus + tower_fz) and Stage B (Rank-1-locked slots=(2,4,6) insertion) on active vt_lists mols!
    if not is_rerun:
        st_ok = st_vt = st_dm = 0
        test_mids_st = [m for m in sub.molecule_id.astype(str).tolist() if m in R and m in q_ad_by_mol][:6]
        if test_mids_st:
            _init_worker(lib, fp_bits, model)
            for sm in test_mids_st:
                _, _, scands = _score_one_mol((sm, q_ad_by_mol[sm], fp_map.get(sm), dm_map.get(sm)))
                if not scands:
                    continue
                st_ok += 1
                # Exercise Stage A vt_core.merge with synthetic +0.5 bonus on first VT key + first tower key
                d = R.get(sm); b = before_vt.get(sm)
                if vt_core is not None and d is not None and b is not None and d.get("smiles"):
                    L = [t for t in b.split(";") if t][:25]
                    s2 = [s + (0.5 if i == 0 else 0.0) for i, s in enumerate(d["s"])]
                    order = sorted(range(len(s2)), key=lambda i: -s2[i])
                    d2 = dict(d, smiles=[d["smiles"][i] for i in order], keys=[d["keys"][i] for i in order], s=[s2[i] for i in order])
                    if d.get("tower_fz"):
                        sd = float(d.get("fz_sd") or 1.0)
                        d2["tower_fz"] = [(f + 0.5 * sd) if (i == 0 and f is not None) else f for i, f in enumerate(d["tower_fz"])]
                    M = vt_core.merge(L, d2, vt_rule)
                    assert 1 <= len(M) <= 25 and all(isinstance(t, str) and t and ";" not in t for t in M)
                    st_vt += 1
                    # Exercise Stage B Rank-1-locked insertion
                    top_c = scands[0]
                    assert Chem.MolFromSmiles(top_c[1]) is not None
                    M2 = list(M)
                    M2.insert(min(1, len(M2)), top_c[1])
                    M2 = M2[:25]
                    assert M2[0] == M[0] and len(M2) <= 25
                    st_dm += 1
        rep["smoke_selftest"] = dict(tested=len(test_mids_st), scored=st_ok, vt_merge_ok=st_vt, dm_insert_ok=st_dm)
        assert (len(test_mids_st) == 0) or (st_ok > 0 and st_vt > 0 and st_dm > 0), f"v97 smoke selftest failed: {rep['smoke_selftest']}"

    rep["total_sec"] = round(time.time() - t0, 1)
    (work / "v97_congener_audit.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("[v97-congener]", json.dumps(rep), flush=True)
    return rep


def run_v97_post_corrob_insert(
    work: Path,
    is_rerun: bool,
    insert_slots: Tuple[int, ...] = (2, 4),
    insert_min_pred: float = 1.2,
    direct_lib_tau: float = 0.80,
) -> dict:
    """Stage B: Ultra-high-precision Rank-1-locked Class-3 Congener Insertion AFTER Corroborated-Challenger
    and RIGHT BEFORE Post-VT ICE+GL (0.2s CPU — reads `v97_congener_cands.json` saved by Stage A!).
    """
    from rdkit import Chem, RDLogger
    from rdkit.Chem.inchi import MolToInchiKey
    RDLogger.DisableLog("rdApp.*")

    t0 = time.time()
    work = Path(work)
    sub_path = work / "submission.csv"
    cands_p = work / "v97_congener_cands.json"
    rep: Dict[str, Any] = dict(
        version="v99-congener-stageb-1.0",
        status="skipped",
        insert_slots=list(insert_slots),
        insert_min_pred=float(insert_min_pred),
        direct_lib_tau=float(direct_lib_tau),
    )
    if not (sub_path.is_file() and cands_p.is_file() and insert_slots):
        print("[v99-congener-stageb]", json.dumps(rep), flush=True)
        return rep

    sub = pd.read_csv(sub_path, dtype=str, keep_default_na=False)
    dump = json.loads(cands_p.read_text(encoding="utf-8"))

    lib_max: Dict[str, float] = {}
    ev_p = work / "frozen_candidate_evidence.parquet"
    if ev_p.is_file():
        lib_max = (
            pd.read_parquet(ev_p, columns=["molecule_id", "library_max"])
            .groupby("molecule_id")
            .library_max.max()
            .to_dict()
        )
    ext_protected = set()
    pre_ext = work / "submission_pre_apex_extlib.csv"
    before_vt_csv = work / "submission_before_vt.csv"
    if pre_ext.is_file() and before_vt_csv.is_file():
        pe = dict(pd.read_csv(pre_ext, dtype=str, keep_default_na=False).values)
        bv = dict(pd.read_csv(before_vt_csv, dtype=str, keep_default_na=False).values)
        for m, x in bv.items():
            if x.split(";")[0] != pe.get(m, x).split(";")[0]:
                ext_protected.add(str(m))

    ik_cache: Dict[str, Optional[str]] = {}
    def _ik14(s: str) -> Optional[str]:
        if s not in ik_cache:
            try:
                m = Chem.MolFromSmiles(s)
                ik_cache[s] = MolToInchiKey(m)[:14] if m is not None else None
            except Exception:
                ik_cache[s] = None
        return ik_cache[s]

    mols_ins = cands_ins = errs = 0
    new_smiles: List[str] = []
    for mid, cur in zip(sub.molecule_id.astype(str), sub.smiles):
        entry = dump.get(mid)
        if (
            entry is None
            or float(entry.get("direct", 0.0)) >= direct_lib_tau
            or mid in ext_protected
            or float(lib_max.get(mid, 0.0)) >= direct_lib_tau
        ):
            new_smiles.append(cur)
            continue
        top_smi = entry.get("top_smi") or []
        if not top_smi:
            new_smiles.append(cur)
            continue
        try:
            lst = [t for t in cur.split(";") if t][:25]
            keys = [_ik14(s) for s in lst]
            key_set = {k for k in keys if k}
            novel = [
                (str(k), str(smi), float(p))
                for k, smi, p, _ in top_smi
                if float(p) >= insert_min_pred and str(k) not in key_set
            ]
            if novel and lst:
                out_l, out_k = list(lst), list(keys)
                n_ins = 0
                for slot, (ck, csmi, _) in zip(insert_slots, novel):
                    if slot <= 1:
                        continue
                    pos = min(slot - 1, len(out_l))
                    if ck in out_k or Chem.MolFromSmiles(csmi) is None:
                        continue
                    out_l.insert(pos, csmi)
                    out_k.insert(pos, ck)
                    n_ins += 1
                if n_ins > 0:
                    out_l = out_l[:25]
                    assert out_l[0] == lst[0], "Rank-1 lock violated!"
                    new_smiles.append(";".join(out_l))
                    mols_ins += 1
                    cands_ins += n_ins
                    continue
        except Exception:
            if not is_rerun:
                raise
            errs += 1
        new_smiles.append(cur)

    res = sub.copy()
    res["smiles"] = new_smiles
    assert len(res) == len(sub) and res.smiles.str.split(";").map(len).max() <= 25
    sub.to_csv(work / "submission_before_stageb_congener.csv", index=False)
    tmp = work / "submission.stageb_tmp.csv"
    res.to_csv(tmp, index=False)
    assert pd.read_csv(tmp, dtype=str, keep_default_na=False).equals(res)
    os.replace(tmp, sub_path)
    rep.update(status="applied", mols_inserted=mols_ins, cands_inserted=cands_ins, errors=errs, seconds=round(time.time() - t0, 2))
    (work / "v99_congener_stageb_audit.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("[v99-congener-stageb]", json.dumps(rep), flush=True)
    return rep
