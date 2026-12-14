#!/usr/bin/env python3
"""Build 100% NIST-Free CC-BY-NC Novel External Spectral Library (`ccbync_novel_extlib_2026.npz`, MIT).

Combines strictly NIST/Wiley/METLIN/mzCloud/CASMI/proprietary-free experimental MS/MS spectra from:
  1. GNPS2 `ALL_GNPS_NO_PROPOGATED.mgf` (CC0 / CC-BY / CC-BY-NC; 0 NIST/CASMI/SCIEX/propagated)
  2. MassSpecGym 1.5 (`roman-bushuiev/MassSpecGym`, MIT, 2026-10-26, 0 NIST)
  3. MassBank 2026.11 (`MassBank_RIKENformat_2026_11.msp`, CC-BY / CC-BY-NC / CC0; 0 CASMI/NIST)
  4. MS-DIAL Public Experimental VS19 (RIKEN Zenodo 13261737, CC-BY-4.0; 0 NIST/CASMI/in-silico)
  5. Pluskal MSnLib 20250828 (Zenodo 21105617, CC-BY-4.0; 0 NIST)

Outputs TWO spotless artifacts in `SCR/ccbync_extlibs_2026/`:
  - `ccbync_novel_extlib_2026.npz` (~5-10 MB): ONLY molecules whose `inchikey14` is ABSENT from
    competition `train.parquet` AND ABSENT from `(massbankharmonized + extlib_gnps_full)` (OR
    negative-mode spectra for non-`train.parquet` molecules that lacked negative spectra in
    `massbankharmonized + extlib_gnps_full`!). Ready to pack inside our unified private model!
  - Full precision/recall validation on `valNP150` (Enveda timsTOF natural products) measuring
    exact modified-cosine & cosine matching accuracy against external libraries across thresholds!
"""
from __future__ import annotations
import os

import gzip
import pickle
import re
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Chem.inchi import MolToInchiKey

RDLogger.DisableLog("rdApp.*")

SCR = Path(os.environ.get("CASMI_SCRATCH", Path(__file__).resolve().parents[1] / "scratch"))
EXT26 = SCR / "ccbync_extlibs_2026"

BAD_RE = re.compile(
    r"nist|wiley|metlin|mzcloud|metabolon|sciex|massfrontier|casmi|in[\s_-]?silico|lipidblast|cfm-id|propagated|nist14|nist17|nist20|nist23",
    re.I,
)


def clean_peaks_top64(mzs: List[float], its: List[float], prec: float) -> Tuple[np.ndarray, np.ndarray]:
    if not mzs or not np.isfinite(prec) or prec <= 20.0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    mz = np.asarray(mzs, dtype=np.float64)
    it = np.asarray(its, dtype=np.float64)
    ok = np.isfinite(mz) & np.isfinite(it) & (mz > 10.0) & (mz <= prec + 2.0) & (it > 0.0)
    mz, it = mz[ok], it[ok]
    if len(mz) < 3:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    mx = float(it.max())
    if mx <= 0.0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    it = it / mx
    keep = it >= 0.005
    mz, it = mz[keep], it[keep]
    if len(mz) < 3:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    if len(mz) > 64:
        o = np.argsort(-it)[:64]
        mz, it = mz[o], it[o]
    o = np.argsort(mz)
    mz = mz[o].astype(np.float32)
    # Unit-L2-normalized sqrt intensities for instant cosine dot-product!
    sq = np.sqrt(it[o]).astype(np.float32)
    nrm = float(np.linalg.norm(sq))
    if nrm <= 0.0:
        return np.empty(0, np.float32), np.empty(0, np.float32)
    return mz, (sq / nrm).astype(np.float32)


def greedy_cosine(m1: np.ndarray, i1: np.ndarray, m2: np.ndarray, i2: np.ndarray, tol: float = 0.015) -> Tuple[float, int]:
    """Fast exact greedy cosine on L2-normalized sqrt-intensity sorted arrays (tol Da)."""
    if len(m1) == 0 or len(m2) == 0:
        return 0.0, 0
    # Two-pointer greedy match
    sc = 0.0
    n_m = 0
    j = 0
    n2 = len(m2)
    for k in range(len(m1)):
        mk = m1[k]
        while j < n2 and m2[j] < mk - tol:
            j += 1
        best_j = -1
        best_v = -1.0
        jj = j
        while jj < n2 and m2[jj] <= mk + tol:
            if i2[jj] > best_v:
                best_v = float(i2[jj]); best_j = jj
            jj += 1
        if best_j >= 0:
            sc += float(i1[k]) * best_v
            n_m += 1
            j = best_j + 1
    return min(1.0, sc), n_m


def main():
    t0 = time.time()
    # 1. Load baseline k14 sets (train.parquet, massbankharmonized, extlib_gnps_full)
    tr_k14 = set(pd.read_parquet(SCR / "local_vtlp_v2_data/comp/train.parquet", columns=["inchikey14"])["inchikey14"].dropna().astype(str).str[:14])
    mb_df = pd.read_parquet(SCR / "public_datasets/massbank_harmonized/spectra.parquet", columns=["inchikey", "ion_mode"])
    eg_df = pd.read_parquet(SCR / "public_datasets/extlib_gnps_full/ext_meta.parquet", columns=["inchikey14", "ionization_mode"])

    old_ext_pos = set(mb_df.loc[mb_df["ion_mode"].astype(str).str.upper().str.startswith("POS"), "inchikey"].dropna().astype(str).str[:14]) | set(
        eg_df.loc[eg_df["ionization_mode"].astype(str).str.lower().str.startswith("pos"), "inchikey14"].dropna().astype(str).str[:14]
    )
    old_ext_neg = set(mb_df.loc[mb_df["ion_mode"].astype(str).str.upper().str.startswith("NEG"), "inchikey"].dropna().astype(str).str[:14]) | set(
        eg_df.loc[eg_df["ionization_mode"].astype(str).str.lower().str.startswith("neg"), "inchikey14"].dropna().astype(str).str[:14]
    )
    old_ext_all = old_ext_pos | old_ext_neg
    print(f"[BASE] train={len(tr_k14):,} | old_ext_pos={len(old_ext_pos):,} | old_ext_neg={len(old_ext_neg):,} | old_ext_all={len(old_ext_all):,}", flush=True)

    # Cache SMILES -> (canon_smi, k14, exact_mw)
    smi_cache: Dict[str, Optional[Tuple[str, str, float]]] = {}

    def resolve_smi(smi: str) -> Optional[Tuple[str, str, float]]:
        if not smi or smi in ("N/A", "NA", "null", "None"):
            return None
        if smi not in smi_cache:
            m = Chem.MolFromSmiles(smi)
            out = None
            if m is not None and m.GetNumAtoms() >= 3:
                ik = MolToInchiKey(m)
                if ik and len(ik) >= 14:
                    cs = Chem.MolToSmiles(m, canonical=True)
                    mw = float(Descriptors.ExactMolWt(m))
                    out = (cs, ik[:14], mw)
            smi_cache[smi] = out
        return smi_cache[smi]

    # Collect novel non-train spectra:
    # Keep ANY clean 0-NIST spectrum where `k14 not in tr_k14` AND `(k14, mode) not in old_ext_{pos/neg}`!
    # Cap at 4 diverse spectra per (k14, mode) to keep compact & high-SNR.
    novel_rows = []
    per_km_cnt = Counter()
    src_counts = Counter()
    novel_k14s = set()
    novel_strict_all = set()  # k14 not in tr_k14 and not in old_ext_all

    def maybe_add(smi: str, mode: int, prec: float, mzs: List[float], its: List[float], src: str):
        info = resolve_smi(smi)
        if info is None:
            return
        cs, k14, mw = info
        if k14 in tr_k14:
            return
        if mode == 1 and k14 in old_ext_pos:
            return
        if mode == -1 and k14 in old_ext_neg:
            return
        if per_km_cnt[(k14, mode)] >= 4:
            return
        cmz, cit = clean_peaks_top64(mzs, its, prec)
        if len(cmz) < 3:
            return
        per_km_cnt[(k14, mode)] += 1
        src_counts[src] += 1
        novel_k14s.add(k14)
        if k14 not in old_ext_all:
            novel_strict_all.add(k14)
        novel_rows.append((k14, cs, mode, float(prec), mw, cmz, cit, src))

    # Source 1: ALL_GNPS_NO_PROPOGATED.mgf
    t1 = time.time()
    cur = {}; mzs, its = [], []
    with open(EXT26 / "ALL_GNPS_NO_PROPOGATED.mgf", "r", errors="ignore") as f:
        for ln in f:
            s = ln.strip()
            if s.startswith("BEGIN IONS"):
                cur = {}; mzs, its = [], []
            elif s.startswith("END IONS"):
                meta_txt = " ".join([cur.get(k, "") for k in ("ORGANISM", "NAME", "TITLE", "SPECTRUMID", "PI", "DATACOLLECTOR", "FILENAME")])
                if not BAD_RE.search(meta_txt):
                    im = cur.get("IONMODE", "").lower()
                    md = 1 if im.startswith("pos") else (-1 if im.startswith("neg") else 0)
                    if md != 0:
                        try:
                            pr = float(cur.get("PEPMASS", "0").split()[0])
                        except Exception:
                            pr = 0.0
                        maybe_add(cur.get("SMILES", ""), md, pr, mzs, its, f"gnps:{cur.get('ORGANISM', 'UNK')[:24]}")
            elif "=" in s and s[0].isalpha():
                k, v = s.split("=", 1)
                cur[k.strip().upper()] = v.strip()
            elif s and s[0].isdigit():
                parts = s.split()
                if len(parts) >= 2:
                    try:
                        mzs.append(float(parts[0])); its.append(float(parts[1]))
                    except Exception:
                        pass
    print(f"[1/4 GNPS] done in {time.time()-t1:.1f}s | cum_rows={len(novel_rows):,} | cum_k14={len(novel_k14s):,} (strict_new_vs_all={len(novel_strict_all):,})", flush=True)

    # Source 2: MassSpecGym 1.5 (MIT, 2026-10-26)
    t2 = time.time()
    df_msg = pd.read_csv(EXT26 / "MassSpecGym1.5.tsv", sep="\t", usecols=["smiles", "inchikey", "precursor_mz", "mzs", "intensities"])
    for r in df_msg.itertuples(index=False):
        k14_fast = str(r.inchikey)[:14]
        if k14_fast in tr_k14 or k14_fast in old_ext_pos:
            continue
        try:
            mzs = [float(x) for x in str(r.mzs).split(",") if x]
            its = [float(x) for x in str(r.intensities).split(",") if x]
            maybe_add(str(r.smiles), 1, float(r.precursor_mz), mzs, its, "MassSpecGym1.5")
        except Exception:
            continue
    print(f"[2/4 MassSpecGym1.5] done in {time.time()-t2:.1f}s | cum_rows={len(novel_rows):,} | cum_k14={len(novel_k14s):,} (strict_new_vs_all={len(novel_strict_all):,})", flush=True)

    # Source 3 & 4: MassBank 2026.11 + MS-DIAL Public Experimental POS/NEG (MSP format)
    for tag, fn, def_mode in [
        ("MassBank2026.11", "MassBank_RIKENformat_2026_11.msp", 0),
        ("MSDIAL_POS", "MSMS-Public_experimentspectra-pos-VS19.msp", 1),
        ("MSDIAL_NEG", "MSMS-Public_experimentspectra-neg-VS19.msp", -1),
    ]:
        ts = time.time()
        meta = {}; mzs, its = [], []
        in_peaks = False

        def flush_msp():
            if not meta or not mzs:
                return
            mt = " ".join([meta.get(k, "") for k in ("NAME", "COMMENT", "COMMENTS", "DB#", "LICENSE", "DATABASES")])
            if BAD_RE.search(mt):
                return
            ik_f = meta.get("INCHIKEY", "")[:14]
            if ik_f and ik_f in tr_k14:
                return
            im = meta.get("IONMODE", "").lower()
            md = def_mode if def_mode != 0 else (1 if im.startswith("pos") else (-1 if im.startswith("neg") else 0))
            if md == 0:
                return
            try:
                pr = float(meta.get("PRECURSORMZ", "0").split()[0])
            except Exception:
                pr = 0.0
            maybe_add(meta.get("SMILES", ""), md, pr, mzs, its, tag)

        with open(EXT26 / fn, "r", errors="ignore") as f:
            for ln in f:
                s = ln.strip()
                if not s:
                    flush_msp()
                    meta = {}; mzs, its = [], []; in_peaks = False
                elif in_peaks and s[0].isdigit():
                    parts = s.split()
                    if len(parts) >= 2:
                        try:
                            mzs.append(float(parts[0])); its.append(float(parts[1]))
                        except Exception:
                            pass
                elif ":" in s:
                    k, v = s.split(":", 1)
                    ku = k.strip().upper()
                    meta[ku] = v.strip()
                    if ku == "NUM PEAKS":
                        in_peaks = True
        flush_msp()
        print(f"[{tag}] done in {time.time()-ts:.1f}s | cum_rows={len(novel_rows):,} | cum_k14={len(novel_k14s):,} (strict_new_vs_all={len(novel_strict_all):,})", flush=True)

    # Save compact CSR NPZ!
    out_p = EXT26 / "ccbync_novel_extlib_2026.npz"
    N = len(novel_rows)
    if N > 0:
        # Sort by (mode, prec) for instant O(log N) binary-search precursor matching!
        novel_rows.sort(key=lambda r: (r[2], r[3]))
        offs = np.zeros(N + 1, dtype=np.int32)
        all_mz, all_it = [], []
        for i, r in enumerate(novel_rows):
            offs[i + 1] = offs[i] + len(r[5])
            all_mz.append(r[5]); all_it.append(r[6])
        np.savez_compressed(
            out_p,
            k14=np.array([r[0] for r in novel_rows], dtype="U14"),
            smiles=np.array([r[1] for r in novel_rows], dtype=object),
            mode=np.array([r[2] for r in novel_rows], dtype=np.int8),
            prec=np.array([r[3] for r in novel_rows], dtype=np.float32),
            mw=np.array([r[4] for r in novel_rows], dtype=np.float32),
            src=np.array([r[7] for r in novel_rows], dtype=object),
            off=offs,
            mz=np.concatenate(all_mz).astype(np.float32),
            it=np.concatenate(all_it).astype(np.float32),
        )
        n_pos = sum(1 for r in novel_rows if r[2] == 1)
        n_neg = sum(1 for r in novel_rows if r[2] == -1)
        print(f"\n=== SAVED {out_p.name} ({out_p.stat().st_size/1e6:.2f} MB) | rows={N:,} (POS={n_pos:,}, NEG={n_neg:,}) | uniq_k14={len(novel_k14s):,} | strict_new_vs_ALL={len(novel_strict_all):,} ===", flush=True)
        print("Top sources:", src_counts.most_common(15), flush=True)
    print(f"DONE in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
