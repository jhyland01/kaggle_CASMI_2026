#!/usr/bin/env python3
"""Build 100% Zero-Leakage, 0-NIST / 0-CASMI `CC-BY-NC` + Competition `train.parquet`
Spectral-to-SMILES Training & Eval Bundle for `B8-v4-CCBYNC-PAFT` & `B10-v2-CCBYNC-PAFT`.

Compliance (Enveda Host David's 2026-12-06 ruling):
  - PERMITTED: Competition `train.parquet` + MIT / Apache / CC0 / CC-BY / CC-BY-NC / CC-BY-NC-SA.
  - STRICTLY EXCLUDED (ZERO TOLERANCE): NIST (all versions), Wiley, METLIN, mzCloud, Metabolon,
    SCIEX, MassFrontier, proprietary/in-silico libraries, `is_casmi_subset == True`, `extlib2`.
  - ZERO-LEAKAGE EVAL EXCLUSION: Strictly excludes EVERY `inchikey14` in `forbidden_keys.json`
    (`all450`, `hard_np500`), `valNP150`, `UNSEEN_159`, `expA`, `DM-200`, and Fold-0 parquets.
  - DESALTING & MASS VERIFICATION: Every SMILES is desalted (`LargestFragmentChooser`), uncharged
    (`Uncharger`), stripped of stereochemistry, and precursor-mass verified (`<= 25 ppm`).

Outputs under `SCR/b8_v4_ccbync_data/`:
  - `b8_v4_train_shard.npz` (flat float32 `mz`, float16 `it`, int64 `off`, float32 `feat` [N,8], int8 `grp` [N])
  - `b8_v4_train_smiles.parquet` (`smiles`, `ik14`, `grp`, `mw`, `mode`, `source`)
  - `eval_zero_leak_bundle.pkl.gz` (`unseen159` n=129 + `dm200_fails` n=58 for automatic Colab A100 eval)
  - `manifest.json` (counts, overlap audit == 0, source breakdown)
"""
from __future__ import annotations
import os

import gzip
import importlib
import json
import math
import pickle
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import numpy.core as _nc
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

sys.modules.setdefault("numpy._core", _nc)
for _s in ("numeric", "multiarray", "umath", "fromnumeric", "_multiarray_umath", "overrides", "shape_base"):
    sys.modules.setdefault(f"numpy._core.{_s}", importlib.import_module(f"numpy.core.{_s}"))

RDLogger.DisableLog("rdApp.*")

ROOT = Path(os.environ.get("CASMI_ROOT", Path(__file__).resolve().parents[1]))
SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
PUB = SCR / "public_datasets"
OUT = SCR / "b8_v4_ccbync_data"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT))
from lm.s2s_prep import parse_adduct  # noqa: E402
from route2.v93_dark_matter_denovo import ensure_spec_feat  # noqa: E402

BAD_RE = re.compile(
    r"nist|wiley|metlin|mzcloud|metabolon|sciex|massfrontier|casmi|in[\s_-]?silico|lipidblast|cfm-id",
    re.I,
)

MONO_ADDUCTS = {
    "[M+H]+": (1, 1.007276467),
    "[M+Na]+": (1, 22.989218),
    "[M+K]+": (1, 38.963158),
    "[M+NH4]+": (1, 18.033823),
    "[M-H2O+H]+": (1, -17.003288),
    "[M+H-H2O]+": (1, -17.003288),
    "[M-2H2O+H]+": (1, -35.013853),
    "[M-H]-": (-1, -1.007276467),
    "[M+Cl]-": (-1, 34.969402),
    "[M+CH2O2-H]-": (-1, 44.998201),
    "[M+FA-H]-": (-1, 44.998201),
    "[M-H2O-H]-": (-1, -19.017841),
}

ADDUCT_CANON = {
    "[M+H-H2O]+": "[M-H2O+H]+",
    "[M+FA-H]-": "[M+CH2O2-H]-",
}

_LFC = rdMolStandardize.LargestFragmentChooser()
_UNCH = rdMolStandardize.Uncharger()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def collect_strict_forbidden_keys() -> Set[str]:
    forbid: Set[str] = set()
    # 1. forbidden_keys.json (all450_unseen, all450_seen, hard_np500)
    fk_p = SCR / "forbidden_keys.json"
    if fk_p.exists():
        fk = json.loads(fk_p.read_text())
        for v in fk.values():
            if isinstance(v, list):
                forbid |= {str(x)[:14] for x in v if x}
    # 2. valNP150
    vp = SCR / "tj_eval_bundles_ds/valNP150_full_bench.pkl.gz"
    if vp.exists():
        obj = pickle.load(gzip.open(vp, "rb"))
        for m in obj.get("meta", []):
            forbid.add(str(m["tkey"])[:14])
    # 3. UNSEEN_159
    up = SCR / "unseen159_prod_v86_cache.pkl.gz"
    if up.exists():
        obj = pickle.load(gzip.open(up, "rb"))
        for u in obj.get("unseen", []):
            forbid.add(str(u["tkey"])[:14])
    # 4. expA GNPS 150
    ep = SCR / "expA_gnps150_3fw_cache.pkl"
    if ep.exists():
        obj = pickle.load(open(ep, "rb"))
        for p in obj.get("panel", []):
            forbid.add(str(p.get("ik", p.get("tkey", "")))[:14])
        for m in obj.get("meta", []):
            forbid.add(str(m.get("tkey", m.get("ik", "")))[:14])
    # 5. DM-200 (all 200!)
    dp = SCR / "dm200_vt_stage2_scores_cache.pkl"
    if dp.exists():
        obj = pickle.load(open(dp, "rb"))
        for m in obj.get("mols", []):
            if m.get("ik14"):
                forbid.add(str(m["ik14"])[:14])
    dc = SCR / "dm200_multibackbone_denovo_cache.pkl"
    if dc.exists():
        obj = pickle.load(open(dc, "rb"))
        for v in obj.values():
            if v.get("tk"):
                forbid.add(str(v["tk"])[:14])
    # 6. Fold-0 identity-disjoint keys if available
    for fp in sorted(PUB.rglob("*fold*.parquet")):
        try:
            fdf = pd.read_parquet(fp)
            fcol = next((c for c in fdf.columns if "fold" in c.lower()), None)
            kcol = next((c for c in fdf.columns if "key" in c.lower() or "ik" in c.lower()), None)
            if fcol and kcol:
                forbid |= set(fdf[fdf[fcol] == 0][kcol].dropna().astype(str).str[:14].unique())
                log(f"Added Fold-0 exclusions from {fp.name}")
                break
        except Exception:
            pass
    forbid.discard("")
    return forbid


def make_smi_resolver():
    cache: Dict[str, Optional[Tuple[str, str, float]]] = {}

    def resolve(smi: str) -> Optional[Tuple[str, str, float]]:
        if not smi or len(smi) > 220 or smi in ("None", "nan", "NA", "N/A"):
            return None
        if smi in cache:
            return cache[smi]
        out = None
        try:
            m = Chem.MolFromSmiles(smi)
            if m is not None:
                if "." in smi:
                    m = _LFC.choose(m)
                m = _UNCH.uncharge(m)
                Chem.RemoveStereochemistry(m)
                if m is not None and 5 <= m.GetNumHeavyAtoms() <= 75:
                    cs = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
                    if cs and "." not in cs and len(cs) <= 152:
                        m2 = Chem.MolFromSmiles(cs)
                        if m2 is not None:
                            mw = float(rdMolDescriptors.CalcExactMolWt(m2))
                            if 80.0 <= mw <= 950.0:
                                ik = Chem.MolToInchiKey(m2)
                                if ik and len(ik) >= 14:
                                    out = (cs, ik[:14], mw)
        except Exception:
            out = None
        cache[smi] = out
        return out

    return resolve


def prep_peaks(mz: np.ndarray, it: np.ndarray, prec: float, max_peaks: int = 96) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    ok = np.isfinite(mz) & np.isfinite(it) & (mz > 10.0) & (mz <= prec + 2.5) & (it > 0.0)
    if int(ok.sum()) < 4:
        return None
    mz = mz[ok].astype(np.float32)
    it = it[ok].astype(np.float32)
    imax = float(it.max())
    if imax <= 0.0:
        return None
    it = it / imax
    km = it >= 0.002
    if int(km.sum()) >= 8:
        mz, it = mz[km], it[km]
    if len(mz) < 4:
        return None
    if len(mz) > max_peaks:
        ti = np.argpartition(-it, max_peaks)[:max_peaks]
        mz, it = mz[ti], it[ti]
    o = np.argsort(mz)
    return mz[o].astype(np.float32), it[o].astype(np.float16)


def make_feat8(adduct_canon: str, prec: float, ce: float, mode: int) -> np.ndarray:
    p = parse_adduct(adduct_canon)
    mult = float(p["adduct_mult"])
    chg = float(p["adduct_charge"])
    z = float(p["adduct_z"])
    delta = float(p["adduct_delta_mass"])
    nm = (z * prec - delta) / mult
    pos_f = 1.0 if mode > 0 else 0.0
    ce_f = float(ce) if (ce is not None and math.isfinite(ce) and ce > 0.0) else 0.0
    return np.array([pos_f, prec, ce_f, mult, chg, z, delta, nm], dtype=np.float32)


def parse_ce(val) -> float:
    if val is None:
        return 0.0
    if isinstance(val, (int, float, np.number)):
        v = float(val)
        return v if (math.isfinite(v) and 0.0 < v < 300.0) else 0.0
    if isinstance(val, (list, tuple, np.ndarray)):
        vs = [float(x) for x in val if x is not None and math.isfinite(float(x)) and 0.0 < float(x) < 300.0]
        return float(np.mean(vs)) if vs else 0.0
    nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", str(val))]
    nums = [x for x in nums if 0.0 < x < 300.0]
    return float(np.mean(nums)) if nums else 0.0


def build_eval_zero_leak_bundle() -> dict:
    """Pack exact UNSEEN_159 (n=129+) and DM-200 DB+VT Failures (n=58) spectra for Colab A100 eval."""
    # 1. UNSEEN_159 from train.parquet
    u_raw = pickle.load(gzip.open(SCR / "unseen159_prod_v86_cache.pkl.gz", "rb"))["unseen"]
    u_ks = {str(u["tkey"])[:14] for u in u_raw}
    pf = pq.ParquetFile(SCR / "comp_data/train.parquet")
    cols = [
        "inchikey14", "normalized_smiles", "adduct", "ionization_mode",
        "precursor_mz", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities",
    ]
    sp_by_k = defaultdict(list)
    gt_by_k = {}
    for rg in range(pf.num_row_groups):
        df = pf.read_row_group(rg, columns=cols).to_pandas()
        df["k14"] = df["inchikey14"].astype(str).str[:14]
        sub = df[df["k14"].isin(u_ks)]
        if sub.empty:
            continue
        for r in sub.itertuples(index=False):
            k = r.k14
            if k not in gt_by_k and r.normalized_smiles:
                gt_by_k[k] = str(r.normalized_smiles)
            if len(sp_by_k[k]) >= 6:
                continue
            mz = np.asarray(r.ms2_mzs, np.float32)
            it = np.asarray(r.ms2_normalized_intensities, np.float32)
            ok = (mz > 0) & (it > 0)
            if int(ok.sum()) < 3:
                continue
            ce_v = parse_ce(r.collision_energy_ev)
            if ce_v <= 0.0:
                ce_v = 30.0
            sp_by_k[k].append(ensure_spec_feat(dict(
                mz=mz[ok], it=it[ok], prec=float(r.precursor_mz),
                adduct=str(r.adduct), ionization_mode=str(r.ionization_mode),
                ce_ev=ce_v, ce_resolved=ce_v,
            )))
    unseen_items = []
    for u in u_raw:
        tk = str(u["tkey"])[:14]
        sps = sp_by_k.get(tk, [])
        gsmi = gt_by_k.get(tk, "")
        if not sps or not gsmi:
            continue
        m = Chem.MolFromSmiles(gsmi)
        if m is None:
            continue
        Chem.RemoveStereochemistry(m)
        cs = Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
        unseen_items.append(dict(
            tkey=tk,
            gt_smi=cs,
            target_mass=float(rdMolDescriptors.CalcExactMolWt(m)),
            subset=str(u.get("subset", u.get("src", "unk"))),
            sps=sps,
        ))

    # 2. DM-200 DB+VT Double-Failures (n=58)
    dm_c = pickle.load(open(SCR / "dm200_multibackbone_denovo_cache.pkl", "rb"))
    dm_s2 = pickle.load(open(SCR / "dm200_vt_stage2_scores_cache.pkl", "rb"))["mols"]
    dm_gt_smi = {}
    for m in dm_s2:
        tp = int(m.get("true_pos", -1))
        if tp >= 0 and tp < len(m["cands"]):
            dm_gt_smi[str(m["mid"])] = str(m["cands"][tp])
    df_dm = pd.read_parquet(SCR / "_tmp_dm200_vt_test.parquet")
    dm_rows = {str(r.molecule_id): r for r in df_dm.itertuples(index=False)}
    dm_fails = []
    for mid, v in dm_c.items():
        if "FAIL" not in str(v.get("group", "")):
            continue
        r = dm_rows.get(mid)
        if r is None:
            continue
        mz = np.asarray(r.ms2_mzs, np.float32)
        it = np.asarray(r.ms2_normalized_intensities, np.float32)
        ok = (mz > 0) & (it > 0)
        if int(ok.sum()) < 3:
            continue
        prec = float(r.precursor_mz)
        nm = float(v["nm"])
        sp = ensure_spec_feat(dict(
            mz=mz[ok], it=it[ok], prec=prec, adduct=str(r.adduct),
            ionization_mode=str(r.ionization_mode), ce_ev=20.0, ce_resolved=20.0,
        ))
        dm_fails.append(dict(
            mid=mid,
            tkey=str(v["tk"])[:14],
            gt_smi=dm_gt_smi.get(mid, str(v.get("tsmi", ""))),
            target_mass=nm,
            rk_vt=int(v.get("rk_vt", 999)),
            sps=[sp],
        ))
    return dict(unseen159=unseen_items, dm200_fails=dm_fails)


def main():
    t0 = time.time()
    rng = np.random.default_rng(20261208)
    forbid = collect_strict_forbidden_keys()
    log(f"STRICT forbidden holdout exclusion set: {len(forbid):,} unique IK14 keys")
    assert len(forbid) >= 1200, f"Unexpectedly small forbidden set: {len(forbid)}"

    resolve_smi = make_smi_resolver()

    mzs_flat: List[np.ndarray] = []
    its_flat: List[np.ndarray] = []
    offs: List[int] = [0]
    feats_all: List[np.ndarray] = []
    grps_all: List[int] = []
    meta_rows: List[Tuple[str, str, int, float, int, str]] = []
    off_cur = 0
    seen_ik_by_grp: Dict[int, Set[str]] = defaultdict(set)

    def add_record(smi: str, adduct: str, prec: float, ce: float, mz: np.ndarray, it: np.ndarray, grp: int, src: str, ppm_max: float = 25.0) -> bool:
        nonlocal off_cur
        if adduct not in MONO_ADDUCTS:
            return False
        mode, delta = MONO_ADDUCTS[adduct]
        if not np.isfinite(prec) or prec < 60.0 or prec > 1100.0:
            return False
        info = resolve_smi(smi)
        if info is None:
            return False
        cs, ik14, mw = info
        if ik14 in forbid:
            return False
        err_ppm = abs(prec - (mw + delta)) / max(prec, 100.0) * 1e6
        if err_ppm > ppm_max:
            return False
        pks = prep_peaks(mz, it, prec, max_peaks=96)
        if pks is None:
            return False
        ad_c = ADDUCT_CANON.get(adduct, adduct)
        f8 = make_feat8(ad_c, prec, ce, mode)
        pmz, pit = pks
        mzs_flat.append(pmz)
        its_flat.append(pit)
        off_cur += len(pmz)
        offs.append(off_cur)
        feats_all.append(f8)
        grps_all.append(grp)
        meta_rows.append((cs, ik14, grp, mw, mode, src))
        seen_ik_by_grp[grp].add(ik14)
        return True

    # === GROUP 0 & 1: Competition train.parquet (upweighting timsTOF + NEG + heavy NPs) ===
    log("Scanning competition train.parquet (strictly excluding forbidden keys)...")
    pf = pq.ParquetFile(SCR / "comp_data/train.parquet")
    cols_tr = [
        "inchikey14", "normalized_smiles", "adduct", "ionization_mode", "instrument_type",
        "precursor_mz", "collision_energy_ev", "ms2_mzs", "ms2_normalized_intensities",
    ]
    rg_order = rng.permutation(pf.num_row_groups).tolist()
    per_km_tr = Counter()
    cnt_g0 = cnt_g1 = 0
    TARGET_G0 = 60000  # timsTOF / Enveda
    TARGET_G1 = 60000  # other instruments (diverse POS+NEG)
    for rg in rg_order:
        if cnt_g0 >= TARGET_G0 and cnt_g1 >= TARGET_G1:
            break
        df = pf.read_row_group(rg, columns=cols_tr).to_pandas()
        df["k14"] = df["inchikey14"].astype(str).str[:14]
        df = df[df["adduct"].isin(MONO_ADDUCTS) & (~df["k14"].isin(forbid))]
        if df.empty:
            continue
        perm = rng.permutation(len(df))
        for ii in perm:
            if cnt_g0 >= TARGET_G0 and cnt_g1 >= TARGET_G1:
                break
            r = df.iloc[ii]
            inst = str(r["instrument_type"] or "").lower()
            is_tims = ("tims" in inst) or ("bruker" in inst)
            grp = 0 if is_tims else 1
            if grp == 0 and cnt_g0 >= TARGET_G0:
                continue
            if grp == 1 and cnt_g1 >= TARGET_G1:
                continue
            k14 = str(r["k14"])
            ad = str(r["adduct"])
            mode = MONO_ADDUCTS[ad][0]
            lim = 3 if (grp == 0 or mode < 0) else 2
            if per_km_tr[(k14, mode)] >= lim:
                continue
            mz = np.asarray(r["ms2_mzs"], np.float32)
            it = np.asarray(r["ms2_normalized_intensities"], np.float32)
            if add_record(str(r["normalized_smiles"] or ""), ad, float(r["precursor_mz"]), parse_ce(r["collision_energy_ev"]), mz, it, grp, "train_tims" if grp == 0 else "train_other"):
                per_km_tr[(k14, mode)] += 1
                if grp == 0:
                    cnt_g0 += 1
                else:
                    cnt_g1 += 1
    log(f"train.parquet done: grp0(tims)={cnt_g0:,} ({len(seen_ik_by_grp[0]):,} mols) | grp1(other)={cnt_g1:,} ({len(seen_ik_by_grp[1]):,} mols) [{time.time()-t0:.1f}s]")

    # === GROUP 2: Spotless 0-NIST / 0-CASMI Diverse External (MassBank + OpenMS2 + MassSpecGym1.5) ===
    # 2a. MassBankHarmonized (is_casmi_subset == False, ban regex)
    log("Ingesting MassBankHarmonized (0-NIST, is_casmi_subset==False)...")
    mb = pd.read_parquet(
        PUB / "massbank_harmonized/spectra.parquet",
        columns=["smiles", "inchikey", "precursor_mz", "adduct", "ion_mode", "collision_energy", "mzs", "intensities", "source", "license", "source_institution", "is_casmi_subset"],
    )
    mb_ok = (~mb["is_casmi_subset"].astype(bool))
    for col in ("source", "license", "source_institution"):
        mb_ok &= ~mb[col].astype(str).str.contains(BAD_RE, na=False)
    mb = mb[mb_ok & mb["adduct"].isin(MONO_ADDUCTS)]
    per_km_mb = Counter()
    cnt_mb = 0
    for ii in rng.permutation(len(mb)):
        r = mb.iloc[ii]
        k_fast = str(r["inchikey"] or "")[:14]
        if k_fast in forbid:
            continue
        ad = str(r["adduct"])
        mode = MONO_ADDUCTS[ad][0]
        if per_km_mb[(k_fast, mode)] >= 3:
            continue
        if add_record(str(r["smiles"] or ""), ad, float(r["precursor_mz"] or 0.0), parse_ce(r["collision_energy"]), np.asarray(r["mzs"], np.float32), np.asarray(r["intensities"], np.float32), 2, "massbank"):
            per_km_mb[(k_fast, mode)] += 1
            cnt_mb += 1
    log(f"MassBankHarmonized kept: {cnt_mb:,} [{time.time()-t0:.1f}s]")

    # 2b. ds_open_ms2_clean (CC0 / CC-BY-4.0, 0-NIST; Pluskal MSnLib + BMDMS-NP + NEG!)
    log("Ingesting ds_open_ms2_clean (CC0/CC-BY-4.0, 0-NIST)...")
    om_meta = pd.read_parquet(SCR / "ds_open_ms2_clean/open_ms2_meta.parquet")
    om_mz = np.load(SCR / "ds_open_ms2_clean/open_ms2_mz_flat.npy", mmap_mode="r")
    om_in = np.load(SCR / "ds_open_ms2_clean/open_ms2_in_flat.npy", mmap_mode="r")
    om_off = np.load(SCR / "ds_open_ms2_clean/open_ms2_offsets.npy", mmap_mode="r")
    per_km_om = Counter()
    cnt_om = 0
    TARGET_OM = 75000
    for ii in rng.permutation(len(om_meta)):
        if cnt_om >= TARGET_OM:
            break
        r = om_meta.iloc[ii]
        if BAD_RE.search(f"{r['source']} {r['licence']}"):
            continue
        k_fast = str(r["inchikey14"] or "")[:14]
        if k_fast in forbid:
            continue
        ad = str(r["adduct"] or "")
        if ad not in MONO_ADDUCTS:
            continue
        mode = MONO_ADDUCTS[ad][0]
        lim = 3 if mode < 0 else 2
        if per_km_om[(k_fast, mode)] >= lim:
            continue
        a, b = int(om_off[ii]), int(om_off[ii + 1])
        if b - a < 4:
            continue
        if add_record(str(r["normalized_smiles"] or ""), ad, float(r["precursor_mz"] or 0.0), 0.0, np.array(om_mz[a:b], np.float32), np.array(om_in[a:b], np.float32), 2, "open_ms2"):
            per_km_om[(k_fast, mode)] += 1
            cnt_om += 1
    log(f"ds_open_ms2_clean kept: {cnt_om:,} [{time.time()-t0:.1f}s]")

    # 2c. MassSpecGym1.5 (MIT, 0-NIST)
    log("Ingesting MassSpecGym1.5 (MIT, 0-NIST)...")
    msg = pd.read_csv(SCR / "ccbync_extlibs_2026/MassSpecGym1.5.tsv", sep="\t", usecols=["smiles", "inchikey", "adduct", "precursor_mz", "collision_energy", "mzs", "intensities"])
    per_km_msg = Counter()
    cnt_msg = 0
    TARGET_MSG = 35000
    for ii in rng.permutation(len(msg)):
        if cnt_msg >= TARGET_MSG:
            break
        r = msg.iloc[ii]
        k_fast = str(r["inchikey"] or "")[:14]
        if k_fast in forbid:
            continue
        ad = str(r["adduct"] or "")
        if ad not in MONO_ADDUCTS:
            continue
        if per_km_msg[k_fast] >= 2:
            continue
        try:
            mz = np.fromstring(str(r["mzs"]), sep=",", dtype=np.float32)
            it = np.fromstring(str(r["intensities"]), sep=",", dtype=np.float32)
        except Exception:
            continue
        if len(mz) != len(it) or len(mz) < 4:
            continue
        if add_record(str(r["smiles"] or ""), ad, float(r["precursor_mz"] or 0.0), parse_ce(r["collision_energy"]), mz, it, 2, "massspecgym"):
            per_km_msg[k_fast] += 1
            cnt_msg += 1
    log(f"MassSpecGym1.5 kept: {cnt_msg:,} | grp2 total={cnt_mb+cnt_om+cnt_msg:,} ({len(seen_ik_by_grp[2]):,} mols) [{time.time()-t0:.1f}s]")

    # === GROUP 3: Spotless 0-NIST extlib_gnps_full (142,524 BRAND-NEW heavy NP conjugates!) ===
    log("Ingesting extlib_gnps_full (strict 0-NIST filter, 142k brand-new molecules)...")
    gn_meta = pd.read_parquet(PUB / "extlib_gnps_full/ext_meta.parquet")
    gn_mz = np.load(PUB / "extlib_gnps_full/ext_mz.npy", mmap_mode="r")
    gn_in = np.load(PUB / "extlib_gnps_full/ext_in.npy", mmap_mode="r")
    gn_bad = np.zeros(len(gn_meta), dtype=bool)
    for col in ("source_library", "licence", "source_id"):
        gn_bad |= gn_meta[col].astype(str).str.contains(BAD_RE, na=False).to_numpy()
    log(f"extlib_gnps_full banned drops: {int(gn_bad.sum()):,} / {len(gn_meta):,}")
    per_km_gn = Counter()
    cnt_gn = 0
    TARGET_GN = 110000
    for ii in rng.permutation(len(gn_meta)):
        if cnt_gn >= TARGET_GN:
            break
        if gn_bad[ii]:
            continue
        r = gn_meta.iloc[ii]
        k_fast = str(r["inchikey14"] or "")[:14]
        if k_fast in forbid:
            continue
        ad = str(r["adduct"] or "")
        if ad not in MONO_ADDUCTS:
            continue
        mode = MONO_ADDUCTS[ad][0]
        if per_km_gn[(k_fast, mode)] >= 2:
            continue
        mz = np.array(gn_mz[ii], dtype=np.float32)
        it_sq = np.array(gn_in[ii], dtype=np.float32)
        it = (it_sq ** 2).astype(np.float32)  # ext_in stores sqrt(norm_it)
        if add_record(str(r["normalized_smiles"] or ""), ad, float(r["precursor_mz"] or 0.0), 0.0, mz, it, 3, "gnps_extlib"):
            per_km_gn[(k_fast, mode)] += 1
            cnt_gn += 1
    log(f"extlib_gnps_full kept: {cnt_gn:,} ({len(seen_ik_by_grp[3]):,} unique mols) [{time.time()-t0:.1f}s]")

    # === STRICT FINAL ZERO-LEAKAGE ASSERTION ===
    meta_df = pd.DataFrame(meta_rows, columns=["smiles", "ik14", "grp", "mw", "mode", "source"])
    all_tr_ik = set(meta_df["ik14"].unique())
    overlap = all_tr_ik & forbid
    assert len(overlap) == 0, f"FATAL LEAKAGE DETECTED: {len(overlap)} overlapping IK14!"
    log(f"ZERO-LEAKAGE ASSERTION PASSED: {len(meta_df):,} spectra | {len(all_tr_ik):,} unique IK14 | overlap w/ eval = 0!")

    # Save training shard
    mz_cat = np.concatenate(mzs_flat).astype(np.float32)
    it_cat = np.concatenate(its_flat).astype(np.float16)
    off_arr = np.asarray(offs, dtype=np.int64)
    feat_arr = np.stack(feats_all, axis=0).astype(np.float32)
    grp_arr = np.asarray(grps_all, dtype=np.int8)

    np.savez(
        OUT / "b8_v4_train_shard.npz",
        mz=mz_cat,
        it=it_cat,
        off=off_arr,
        feat=feat_arr,
        grp=grp_arr,
    )
    meta_df.to_parquet(OUT / "b8_v4_train_smiles.parquet", index=False)

    # Build & verify zero-leakage eval bundle (UNSEEN_159 + DM-200 DB+VT Failures)
    eval_bundle = build_eval_zero_leak_bundle()
    eval_ks = {x["tkey"] for x in eval_bundle["unseen159"]} | {x["tkey"] for x in eval_bundle["dm200_fails"]}
    assert len(eval_ks & all_tr_ik) == 0, "FATAL: eval_bundle overlaps training shard!"
    with gzip.open(OUT / "eval_zero_leak_bundle.pkl.gz", "wb") as f:
        pickle.dump(eval_bundle, f, protocol=pickle.HIGHEST_PROTOCOL)

    tr_ik = set(meta_df.loc[meta_df["grp"].isin([0, 1]), "ik14"].unique())
    ext_ik = set(meta_df.loc[meta_df["grp"].isin([2, 3]), "ik14"].unique())
    manifest = dict(
        total_spectra=len(meta_df),
        total_unique_ik14=len(all_tr_ik),
        train_unique_ik14=len(tr_ik),
        ext_unique_ik14=len(ext_ik),
        ext_brand_new_vs_train_shard=len(ext_ik - tr_ik),
        by_group=meta_df["grp"].value_counts().sort_index().to_dict(),
        by_source=meta_df["source"].value_counts().to_dict(),
        neg_spectra=int((meta_df["mode"] < 0).sum()),
        forbidden_excluded=len(forbid),
        eval_overlap=0,
        eval_unseen159=len(eval_bundle["unseen159"]),
        eval_dm200_fails=len(eval_bundle["dm200_fails"]),
        npz_mb=round((OUT / "b8_v4_train_shard.npz").stat().st_size / 1e6, 2),
        pq_mb=round((OUT / "b8_v4_train_smiles.parquet").stat().st_size / 1e6, 2),
        eval_mb=round((OUT / "eval_zero_leak_bundle.pkl.gz").stat().st_size / 1e6, 2),
    )
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log(f"DONE in {(time.time()-t0)/60:.1f} min! Manifest:\n{json.dumps(manifest, indent=2)}")


if __name__ == "__main__":
    main()
